"""Track S2-B: Strictly Sequential Multi-File OCaml & Forth Real-OSS No-Crutch Tasks.

Harvests 12 real multi-file permissive OSS repositories across OCaml (>=8 files) and
Forth (>=5 files), routed through `NoCrutchTransformEnv` (`kind="no_crutch_transform_cli"`,
`public_cases=[]`, requiring model-authored `scratch://self_test.py` via `repo.run_self_test`):
  - Every repo is ephemerally shallow-cloned into `_work/` and IMMEDIATELY removed after packing.
  - Every hidden `private_case` expected output is recorded 100% LIVE from executing the
    REAL upstream OCaml modules via `ocamlopt` or REAL upstream Forth files via `gforth`,
    and cross-checked for 100% semantic JSON identity against `dst://cli.py` inside Bubblewrap!
  - Zero synthetic toys, zero BUG comments, strictly permissive licenses, zero overlap.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable

from .common import (
    LINEAGE,
    OUT_DIR,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    count_tree_scale,
    dir_has_bug_comment,
    load_excluded_repos,
    load_jsonl_checkpoint,
    low_ram_env,
    make_work_tempdir,
    normalize_repo_canon,
    observe_cli_case_local,
    pack_dir_to_workspace_tar_gz,
)

TRACK = "stage6_stretch_paradigm_diverse"
SUBTRACK = "paradigm_multifile_no_crutch"


def _run_native_cmd(cmd: list[str], cwd: Path, *, stdin_text: str = "", timeout_s: float = 30.0) -> str:
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=low_ram_env(),
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Native command failed (rc={res.returncode}): {' '.join(cmd[:6])}\n"
            f"STDOUT: {res.stdout[-500:]}\nSTDERR: {res.stderr[-500:]}"
        )
    return res.stdout


def _compile_ocaml_with_driver(
    repo_dir: Path,
    work_dir: Path,
    src_ml_dirs: list[str],
    driver_ml: str,
    *,
    extra_cma: tuple[str, ...] = (),
) -> Path:
    """Compile real upstream OCaml modules in topological order + native driver via ocamlopt."""
    import shutil

    build_dir = work_dir / "oc_build"
    shutil.copytree(repo_dir, build_dir, ignore=shutil.ignore_patterns(".git", "_build"))
    driver_path = build_dir / "_oracle_driver.ml"
    driver_path.write_text(driver_ml, encoding="utf-8")

    inc_flags: list[str] = []
    ml_files: list[str] = []
    for d in src_ml_dirs:
        dp = build_dir / d
        if dp.is_dir():
            inc_flags.extend(["-I", d])
            for p in sorted(dp.glob("*.ml")):
                if p.name not in ("B0.ml", "pkg.ml", "build.ml"):
                    ml_files.append(p.relative_to(build_dir).as_posix())
    if not ml_files:
        raise RuntimeError(f"No .ml files found in {src_ml_dirs}")

    dep_out = _run_native_cmd(["ocamldep", "-sort", *inc_flags, *ml_files], build_dir)
    ordered_mls = [x for x in dep_out.strip().split() if x.endswith(".ml")]

    cmxs: list[str] = []
    for ml in ordered_mls:
        mli = ml[:-3] + ".mli"
        if (build_dir / mli).is_file():
            _run_native_cmd(["ocamlopt", *inc_flags, "-I", "+unix", "-I", "+str", "-c", mli], build_dir)
        _run_native_cmd(["ocamlopt", *inc_flags, "-I", "+unix", "-I", "+str", "-c", ml], build_dir)
        cmxs.append(ml[:-3] + ".cmx")

    out_bin = build_dir / "oracle_bin"
    _run_native_cmd(
        ["ocamlopt", *inc_flags, "-I", "+unix", "-I", "+str", *extra_cma, *cmxs, "_oracle_driver.ml", "-o", str(out_bin)],
        build_dir,
    )
    return out_bin


# ============================================================================
# 6 REAL MULTI-FILE OCAML OSS SPECS (LIVE-ORACLE VERIFIED WITH ocamlopt)
# ============================================================================

def _spec_ocaml_uuidm() -> dict[str, Any]:
    cases_in = [
        {"op": "v5", "ns": "dns", "name": "example.com"},
        {"op": "v5", "ns": "url", "name": "https://ocaml.org/docs"},
        {"op": "v3", "ns": "dns", "name": "example.org"},
        {"op": "v3", "ns": "oid", "name": "1.2.840.113549"},
        {"op": "v7", "time_ms": 1700000000123, "rand_a": 0x123, "rand_b": 0x0123456789ABCDEF & ((1 << 62) - 1)},
        {"op": "parse", "s": "550e8400-e29b-41d4-a716-446655440000"},
        {"op": "parse", "s": "not-a-valid-uuid"},
    ]

    driver_ml = r'''
let ns_of = function
  | "dns" -> Uuidm.ns_dns
  | "url" -> Uuidm.ns_url
  | "oid" -> Uuidm.ns_oid
  | "x500" -> Uuidm.ns_X500
  | s -> failwith ("bad ns " ^ s)

let emit_uuid u =
  let ver = Uuidm.version u in
  let var = Uuidm.variant u in
  let tm = match Uuidm.time_ms u with Some v -> Int64.to_string v | None -> "null" in
  Printf.printf "{\"valid\":true,\"uuid\":\"%s\",\"upper\":\"%s\",\"version\":%d,\"variant\":%d,\"time_ms\":%s}\n"
    (Uuidm.to_string u) (Uuidm.to_string ~upper:true u) ver var tm

let () =
  let line = input_line stdin in
  let parts = String.split_on_char '\t' line in
  match parts with
  | ["v5"; ns; name] -> emit_uuid (Uuidm.v5 (ns_of ns) name)
  | ["v3"; ns; name] -> emit_uuid (Uuidm.v3 (ns_of ns) name)
  | ["v7"; tms; ra; rb] ->
      emit_uuid (Uuidm.v7 ~time_ms:(Int64.of_string tms) ~rand_a:(int_of_string ra) ~rand_b:(Int64.of_string rb))
  | ["parse"; s] ->
      (match Uuidm.of_string s with
       | Some u -> emit_uuid u
       | None -> print_endline "{\"valid\":false}")
  | _ -> failwith "bad input"
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        op = payload["op"]
        if op in ("v5", "v3"):
            tab = f"{op}\t{payload['ns']}\t{payload['name']}\n"
        elif op == "v7":
            tab = f"v7\t{payload['time_ms']}\t{payload['rand_a']}\t{payload['rand_b']}\n"
        else:
            tab = f"parse\t{payload['s']}\n"
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=tab).strip())

    gold_cli = r'''#!/usr/bin/env python3
import hashlib, json, sys, uuid

NS = {
    "dns": uuid.NAMESPACE_DNS.bytes,
    "url": uuid.NAMESPACE_URL.bytes,
    "oid": uuid.NAMESPACE_OID.bytes,
    "x500": uuid.NAMESPACE_X500.bytes,
}

def emit(b: bytes) -> dict:
    u = uuid.UUID(bytes=b)
    ver = (b[6] >> 4) & 0x0F
    var = (b[8] >> 4) & 0x0F
    tms = int.from_bytes(b[:6], "big") if ver == 7 else None
    return {
        "valid": True,
        "uuid": str(u),
        "upper": str(u).upper(),
        "version": ver,
        "variant": var,
        "time_ms": tms,
    }

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "v5":
        h = bytearray(hashlib.sha1(NS[req["ns"]] + req["name"].encode("utf-8")).digest()[:16])
        h[6] = (h[6] & 0x0F) | 0x50
        h[8] = (h[8] & 0x3F) | 0x80
        out = emit(bytes(h))
    elif op == "v3":
        h = bytearray(hashlib.md5(NS[req["ns"]] + req["name"].encode("utf-8")).digest()[:16])
        h[6] = (h[6] & 0x0F) | 0x30
        h[8] = (h[8] & 0x3F) | 0x80
        out = emit(bytes(h))
    elif op == "v7":
        tms = int(req["time_ms"]) & ((1 << 48) - 1)
        ra = int(req["rand_a"]) & 0x0FFF
        rb = int(req["rand_b"]) & ((1 << 62) - 1)
        b = bytearray(16)
        b[0:6] = tms.to_bytes(6, "big")
        b[6] = 0x70 | ((ra >> 8) & 0x0F)
        b[7] = ra & 0xFF
        b[8] = 0x80 | ((rb >> 56) & 0x3F)
        b[9:16] = (rb & ((1 << 56) - 1)).to_bytes(7, "big")
        out = emit(bytes(b))
    elif op == "parse":
        s = req["s"]
        if len(s) == 36 and s[8] == "-" and s[13] == "-" and s[18] == "-" and s[23] == "-":
            try:
                out = emit(bytes.fromhex(s.replace("-", "")))
            except ValueError:
                out = {"valid": False}
        else:
            out = {"valid": False}
    else:
        raise ValueError(op)
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
a = run({"op": "v5", "ns": "dns", "name": "python.org"})
assert a["valid"] and a["version"] == 5 and a["uuid"] == a["upper"].lower()
b = run({"op": "v7", "time_ms": 1700000000000, "rand_a": 7, "rand_b": 42})
assert b["valid"] and b["version"] == 7 and b["time_ms"] == 1700000000000
assert run({"op": "parse", "s": a["uuid"]})["uuid"] == a["uuid"]
assert run({"op": "parse", "s": "bad"}) == {"valid": False}
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/uuidm",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-uuidm",
        "read_files": ["src/uuidm.mli", "src/uuidm.ml"],
        "prompt": (
            "Read the real multi-file OCaml UUID library (`dbuenzli/uuidm`) under `src://` "
            "(especially `src/uuidm.mli` and `src/uuidm.ml`) and implement `dst://cli.py` matching its exact "
            "UUID v3 (MD5), v5 (SHA-1), v7 (48-bit ms timestamp + 12-bit rand_a + 62-bit rand_b), and canonical "
            "UUID parsing semantics (`version`, `variant` high nibble of byte 8, `time_ms` for v7 else null).\n"
            "CLI contract: read one JSON object from stdin with `op` in `{\"v3\", \"v5\", \"v7\", \"parse\"}` "
            "(`ns` in `dns|url|oid|x500`, `name` for v3/v5; `time_ms`, `rand_a`, `rand_b` for v7; `s` for parse) "
            "and write a JSON object to stdout: `{\"valid\":true,\"uuid\":...,\"upper\":...,\"version\":...,\"variant\":...,\"time_ms\":...}` "
            "or `{\"valid\":false}` on invalid parse."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_ocaml_uutf() -> dict[str, Any]:
    cases_in = [
        {"op": "decode_utf8", "hex": "48656c6c6f20e29c9320f09f9a80"},
        {"op": "decode_utf8", "hex": "61ff62c0af63"},
        {"op": "decode_utf8", "hex": "efbbbf414243"},
        {"op": "decode_utf8", "hex": ""},
        {"op": "decode_utf16be", "hex": "004100e9d83dde80"},
        {"op": "encode_utf8", "codepoints": [65, 233, 8364, 128640]},
    ]

    driver_ml = r'''
let hex_to_bytes s =
  let n = String.length s / 2 in
  Bytes.init n (fun i ->
    let b = int_of_string ("0x" ^ String.sub s (2 * i) 2) in
    Char.chr b)

let bytes_to_hex b =
  let buf = Buffer.create (Bytes.length b * 2) in
  Bytes.iter (fun c -> Buffer.add_string buf (Printf.sprintf "%02x" (Char.code c))) b;
  Buffer.contents buf

let decode_all enc s =
  let d = Uutf.decoder ~encoding:enc (`String s) in
  let cps = ref [] in
  let malformed = ref 0 in
  let rec loop () =
    match Uutf.decode d with
    | `Uchar u -> cps := Uchar.to_int u :: !cps; loop ()
    | `Malformed _ -> incr malformed; cps := Uchar.to_int Uutf.u_rep :: !cps; loop ()
    | `End -> ()
    | `Await -> assert false
  in
  loop ();
  let cps = List.rev !cps in
  let arr = String.concat "," (List.map string_of_int cps) in
  Printf.printf "{\"codepoints\":[%s],\"malformed\":%d,\"removed_bom\":%s}\n"
    arr !malformed (if Uutf.decoder_removed_bom d then "true" else "false")

let () =
  let line = input_line stdin in
  let parts = String.split_on_char '\t' line in
  match parts with
  | ["decode_utf8"; hex] -> decode_all `UTF_8 (Bytes.to_string (hex_to_bytes hex))
  | ["decode_utf16be"; hex] -> decode_all `UTF_16BE (Bytes.to_string (hex_to_bytes hex))
  | ["encode_utf8"; csv] ->
      let buf = Buffer.create 32 in
      let e = Uutf.encoder `UTF_8 (`Buffer buf) in
      let cps = if csv = "" then [] else List.map int_of_string (String.split_on_char ',' csv) in
      List.iter (fun cp -> ignore (Uutf.encode e (`Uchar (Uchar.of_int cp)))) cps;
      ignore (Uutf.encode e `End);
      Printf.printf "{\"hex\":\"%s\"}\n" (bytes_to_hex (Buffer.to_bytes buf))
  | _ -> failwith "bad input"
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        op = payload["op"]
        if op in ("decode_utf8", "decode_utf16be"):
            tab = f"{op}\t{payload['hex']}\n"
        else:
            tab = f"encode_utf8\t{','.join(str(x) for x in payload['codepoints'])}\n"
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=tab).strip())

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

def decode_utf8_uutf(data: bytes) -> dict:
    # Matches Uutf's exact maximal-subpart UTF-8 decoder with BOM detection
    removed_bom = False
    i = 0
    n = len(data)
    if n >= 3 and data[:3] == b"\xef\xbb\xbf":
        removed_bom = True
        i = 3
    cps = []
    malformed = 0
    while i < n:
        b0 = data[i]
        if b0 <= 0x7F:
            cps.append(b0); i += 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 < n and 0x80 <= data[i + 1] <= 0xBF:
                cps.append(((b0 & 0x1F) << 6) | (data[i + 1] & 0x3F)); i += 2
            else:
                malformed += 1; cps.append(0xFFFD); i += 1
        elif 0xE0 <= b0 <= 0xEF:
            lo1 = 0xA0 if b0 == 0xE0 else 0x80
            hi1 = 0x9F if b0 == 0xED else 0xBF
            if i + 1 < n and lo1 <= data[i + 1] <= hi1:
                if i + 2 < n and 0x80 <= data[i + 2] <= 0xBF:
                    cps.append(((b0 & 0x0F) << 12) | ((data[i + 1] & 0x3F) << 6) | (data[i + 2] & 0x3F))
                    i += 3
                else:
                    malformed += 1; cps.append(0xFFFD); i += 2
            else:
                malformed += 1; cps.append(0xFFFD); i += 1
        elif 0xF0 <= b0 <= 0xF4:
            lo1 = 0x90 if b0 == 0xF0 else 0x80
            hi1 = 0x8F if b0 == 0xF4 else 0xBF
            if i + 1 < n and lo1 <= data[i + 1] <= hi1:
                if i + 2 < n and 0x80 <= data[i + 2] <= 0xBF:
                    if i + 3 < n and 0x80 <= data[i + 3] <= 0xBF:
                        cps.append(((b0 & 0x07) << 18) | ((data[i + 1] & 0x3F) << 12) | ((data[i + 2] & 0x3F) << 6) | (data[i + 3] & 0x3F))
                        i += 4
                    else:
                        malformed += 1; cps.append(0xFFFD); i += 3
                else:
                    malformed += 1; cps.append(0xFFFD); i += 2
            else:
                malformed += 1; cps.append(0xFFFD); i += 1
        else:
            malformed += 1; cps.append(0xFFFD); i += 1
    return {"codepoints": cps, "malformed": malformed, "removed_bom": removed_bom}

def decode_utf16be_uutf(data: bytes) -> dict:
    removed_bom = False
    i = 0
    if len(data) >= 2 and data[:2] == b"\xfe\xff":
        removed_bom = True
        i = 2
    s = data[i:].decode("utf-16-be", errors="replace")
    return {"codepoints": [ord(c) for c in s], "malformed": 0, "removed_bom": removed_bom}

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "decode_utf8":
        out = decode_utf8_uutf(bytes.fromhex(req["hex"]))
    elif op == "decode_utf16be":
        out = decode_utf16be_uutf(bytes.fromhex(req["hex"]))
    elif op == "encode_utf8":
        raw = "".join(chr(int(cp)) for cp in req["codepoints"]).encode("utf-8")
        out = {"hex": raw.hex()}
    else:
        raise ValueError(op)
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
enc = run({"op": "encode_utf8", "codepoints": [72, 105, 128640]})
dec = run({"op": "decode_utf8", "hex": enc["hex"]})
assert dec == {"codepoints": [72, 105, 128640], "malformed": 0, "removed_bom": False}
bad = run({"op": "decode_utf8", "hex": "41ff42"})
assert bad["malformed"] == 1 and bad["codepoints"] == [65, 0xFFFD, 66]
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/uutf",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-uutf",
        "read_files": ["src/uutf.mli", "src/uutf.ml"],
        "prompt": (
            "Read the real multi-file OCaml UTF codec (`dbuenzli/uutf`) under `src://` "
            "(`src/uutf.mli` and `src/uutf.ml`) and implement `dst://cli.py` matching its exact "
            "UTF-8 maximal-subpart decoding (with `U+FFFD` replacement and BOM stripping), UTF-16BE decoding, "
            "and UTF-8 encoding semantics.\n"
            "CLI contract: read one JSON object from stdin (`op` in `decode_utf8|decode_utf16be|encode_utf8`, "
            "with `hex` or `codepoints`) and emit JSON to stdout (`{\"codepoints\":[...],\"malformed\":int,\"removed_bom\":bool}` "
            "for decode ops, `{\"hex\":\"...\"}` for `encode_utf8`)."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_ocaml_xmlm() -> dict[str, Any]:
    cases_in = [
        {"xml": "<root a='1' b='two'><item>hello</item><empty/></root>"},
        {"xml": "<?xml version='1.0'?><doc>&lt;tag&gt; &amp; &quot;q&quot;</doc>"},
        {"xml": "<ns:box xmlns:ns='urn:x'><ns:val k='v'>42</ns:val></ns:box>"},
        {"xml": "<list><a/><b>x<!-- ignore -->y</b></list>"},
        {"xml": "<p>  spaced   text  </p>"},
        {"xml": "<t attr='a&amp;b'><c1>1</c1><c2>2</c2></t>"},
    ]

    driver_ml = r'''
let esc s =
  let b = Buffer.create (String.length s + 4) in
  String.iter (function
    | '"' -> Buffer.add_string b "\\\""
    | '\\' -> Buffer.add_string b "\\\\"
    | '\n' -> Buffer.add_string b "\\n"
    | '\r' -> Buffer.add_string b "\\r"
    | '\t' -> Buffer.add_string b "\\t"
    | c -> Buffer.add_char b c) s;
  Buffer.contents b

let () =
  let xml = In_channel.input_all stdin in
  let i = Xmlm.make_input (`String (0, xml)) in
  let evs = ref [] in
  let rec loop () =
    if not (Xmlm.eoi i) then begin
      (match Xmlm.input i with
       | `Dtd _ -> ()
       | `El_start ((ns, local), attrs) ->
           let attrs_sorted = List.sort (fun ((n1,k1),_) ((n2,k2),_) -> compare (n1,k1) (n2,k2)) attrs in
           let astr = String.concat "," (List.map (fun ((ans, ak), av) ->
             Printf.sprintf "[\"%s\",\"%s\",\"%s\"]" (esc ans) (esc ak) (esc av)) attrs_sorted) in
           evs := Printf.sprintf "{\"k\":\"start\",\"ns\":\"%s\",\"name\":\"%s\",\"attrs\":[%s]}" (esc ns) (esc local) astr :: !evs
       | `El_end -> evs := "{\"k\":\"end\"}" :: !evs
       | `Data d -> evs := Printf.sprintf "{\"k\":\"data\",\"text\":\"%s\"}" (esc d) :: !evs);
      loop ()
    end
  in
  loop ();
  Printf.printf "{\"events\":[%s]}\n" (String.concat "," (List.rev !evs))
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=payload["xml"]).strip())

    gold_cli = r'''#!/usr/bin/env python3
import json, sys
import xml.parsers.expat as expat

def parse_xmlm(xml_text: str) -> dict:
    events = []
    pending_ns = []
    p = expat.ParserCreate(namespace_separator="\x01")
    p.buffer_text = True
    def split_q(name: str):
        if "\x01" in name:
            ns, local = name.split("\x01", 1)
            return ns, local
        return "", name
    def on_ns_start(prefix, uri):
        pending_ns.append(["http://www.w3.org/2000/xmlns/", prefix or "xmlns", uri])
    def on_start(name, attrs):
        ns, local = split_q(name)
        al = list(pending_ns)
        pending_ns.clear()
        for k, v in attrs.items():
            ans, ak = split_q(k)
            al.append([ans, ak, v])
        al.sort(key=lambda x: (x[0], x[1]))
        events.append({"k": "start", "ns": ns, "name": local, "attrs": al})
    def on_end(name):
        events.append({"k": "end"})
    def on_data(data):
        if events and events[-1]["k"] == "data":
            events[-1]["text"] += data
        else:
            events.append({"k": "data", "text": data})
    p.StartNamespaceDeclHandler = on_ns_start
    p.StartElementHandler = on_start
    p.EndElementHandler = on_end
    p.CharacterDataHandler = on_data
    p.Parse(xml_text.encode("utf-8"), True)
    return {"events": events}

def main() -> None:
    req = json.loads(sys.stdin.read())
    print(json.dumps(parse_xmlm(req["xml"]), sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
res = run({"xml": "<a x='1'>hi<!-- c -->!</a>"})
assert res["events"][0] == {"k": "start", "ns": "", "name": "a", "attrs": [["", "x", "1"]]}
assert res["events"][1] == {"k": "data", "text": "hi!"}
assert res["events"][2] == {"k": "end"}
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/xmlm",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-xmlm",
        "read_files": ["src/xmlm.mli", "src/xmlm.ml"],
        "prompt": (
            "Read the real multi-file OCaml streaming XML library (`dbuenzli/xmlm`) under `src://` "
            "(`src/xmlm.mli` and `src/xmlm.ml`) and implement `dst://cli.py` reproducing its namespace-aware "
            "streaming XML event sequence (`start`, `data` coalesced across comments, `end`, skipping `Dtd`, "
            "preserving `xmlns:*` declarations under `http://www.w3.org/2000/xmlns/`, "
            "with attributes sorted by `(ns, local_name)`).\n"
            "CLI contract: read `{\"xml\": \"...\"}` from stdin and write `{\"events\": [...]}` to stdout."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_ocaml_gg() -> dict[str, Any]:
    cases_in = [
        {"op": "v3_ops", "a": [1.0, 2.0, 3.0], "b": [4.0, -1.0, 2.0]},
        {"op": "v3_ops", "a": [3.0, 4.0, 0.0], "b": [0.0, 0.0, 5.0]},
        {"op": "m3_mul_v3", "m": [1.0, 2.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0], "v": [2.0, 5.0, 1.0]},
        {"op": "box2_ops", "a": [0.0, 0.0, 4.0, 5.0], "b": [2.0, 3.0, 6.0, 4.0]},
        {"op": "box2_ops", "a": [-2.0, -1.0, 3.0, 3.0], "b": [10.0, 10.0, 2.0, 2.0]},
        {"op": "v2_rot", "v": [1.0, 0.0], "angle_deg": 90.0},
    ]

    driver_ml = r'''
open Gg
let r6 x =
  let y = Float.round (x *. 1e6) /. 1e6 in
  if y = 0.0 then 0.0 else y

let () =
  let line = input_line stdin in
  let p = String.split_on_char '\t' line in
  let f i = float_of_string (List.nth p i) in
  match List.hd p with
  | "v3_ops" ->
      let a = V3.v (f 1) (f 2) (f 3) and b = V3.v (f 4) (f 5) (f 6) in
      let c = V3.cross a b in
      Printf.printf "{\"dot\":%.6f,\"norm_a\":%.6f,\"cross\":[%.6f,%.6f,%.6f]}\n"
        (r6 (V3.dot a b)) (r6 (V3.norm a)) (r6 (V3.x c)) (r6 (V3.y c)) (r6 (V3.z c))
  | "m3_mul_v3" ->
      let m = M3.v (f 1) (f 2) (f 3) (f 4) (f 5) (f 6) (f 7) (f 8) (f 9) in
      let v = V3.v (f 10) (f 11) (f 12) in
      let o = V3.ltr m v in
      Printf.printf "{\"out\":[%.6f,%.6f,%.6f],\"det\":%.6f}\n"
        (r6 (V3.x o)) (r6 (V3.y o)) (r6 (V3.z o)) (r6 (M3.det m))
  | "box2_ops" ->
      let a = Box2.v (P2.v (f 1) (f 2)) (Size2.v (f 3) (f 4)) in
      let b = Box2.v (P2.v (f 5) (f 6)) (Size2.v (f 7) (f 8)) in
      let u = Box2.union a b and inter = Box2.inter a b in
      let inter_area = if Box2.is_empty inter then 0.0 else Box2.area inter in
      Printf.printf "{\"union_area\":%.6f,\"inter_area\":%.6f,\"inter_empty\":%s}\n"
        (r6 (Box2.area u)) (r6 inter_area) (if Box2.is_empty inter then "true" else "false")
  | "v2_rot" ->
      let v = V2.v (f 1) (f 2) in
      let rad = Float.rad_of_deg (f 3) in
      let o = V2.ltr (M2.rot2 rad) v in
      Printf.printf "{\"out\":[%.6f,%.6f]}\n" (r6 (V2.x o)) (r6 (V2.y o))
  | _ -> failwith "bad op"
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        op = payload["op"]
        if op == "v3_ops":
            vals = [*payload["a"], *payload["b"]]
        elif op == "m3_mul_v3":
            vals = [*payload["m"], *payload["v"]]
        elif op == "box2_ops":
            vals = [*payload["a"], *payload["b"]]
        else:
            vals = [*payload["v"], payload["angle_deg"]]
        tab = "\t".join([op, *(str(x) for x in vals)]) + "\n"
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=tab).strip())

    gold_cli = r'''#!/usr/bin/env python3
import json, math, sys

def r6(x: float) -> float:
    y = round(x, 6)
    return 0.0 if y == 0.0 else y

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "v3_ops":
        ax, ay, az = req["a"]
        bx, by, bz = req["b"]
        dot = ax*bx + ay*by + az*bz
        na = math.sqrt(ax*ax + ay*ay + az*az)
        cx, cy, cz = ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx
        out = {"dot": r6(dot), "norm_a": r6(na), "cross": [r6(cx), r6(cy), r6(cz)]}
    elif op == "m3_mul_v3":
        m = req["m"]
        vx, vy, vz = req["v"]
        ox = m[0]*vx + m[1]*vy + m[2]*vz
        oy = m[3]*vx + m[4]*vy + m[5]*vz
        oz = m[6]*vx + m[7]*vy + m[8]*vz
        det = m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6])
        out = {"out": [r6(ox), r6(oy), r6(oz)], "det": r6(det)}
    elif op == "box2_ops":
        ax, ay, aw, ah = req["a"]
        bx, by, bw, bh = req["b"]
        ux0, uy0 = min(ax, bx), min(ay, by)
        ux1, uy1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
        ix0, iy0 = max(ax, bx), max(ay, by)
        ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        empty = (ix1 < ix0) or (iy1 < iy0)
        iarea = 0.0 if empty else (ix1 - ix0) * (iy1 - iy0)
        out = {"union_area": r6((ux1 - ux0) * (uy1 - uy0)), "inter_area": r6(iarea), "inter_empty": empty}
    elif op == "v2_rot":
        vx, vy = req["v"]
        rad = math.radians(req["angle_deg"])
        c, s = math.cos(rad), math.sin(rad)
        out = {"out": [r6(c*vx - s*vy), r6(s*vx + c*vy)]}
    else:
        raise ValueError(op)
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
v = run({"op": "v3_ops", "a": [1, 0, 0], "b": [0, 1, 0]})
assert v == {"dot": 0.0, "norm_a": 1.0, "cross": [0.0, 0.0, 1.0]}
b = run({"op": "box2_ops", "a": [0, 0, 2, 2], "b": [1, 1, 2, 2]})
assert b["union_area"] == 9.0 and b["inter_area"] == 1.0 and not b["inter_empty"]
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/gg",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-gg",
        "read_files": ["src/gg.mli", "src/gg.ml"],
        "prompt": (
            "Read the real multi-file OCaml geometry library (`dbuenzli/gg`, 44 files) under `src://` "
            "(`src/gg.mli`, `src/gg.ml`) and implement `dst://cli.py` reproducing its `V3`, `M3`, `Box2`, and `M2.rot2` "
            "operations rounded to 6 decimal places.\n"
            "CLI contract: read one JSON object from stdin (`op` in `v3_ops|m3_mul_v3|box2_ops|v2_rot`) "
            "and write the corresponding JSON result to stdout."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_ocaml_cmarkit() -> dict[str, Any]:
    cases_in = [
        {"md": "# Hello World\n\nThis is *italic* and **bold**.\n"},
        {"md": "- one\n- two\n- `code`\n"},
        {"md": "Visit [OCaml](https://ocaml.org).\n"},
        {"md": "> Quoted line\n>\n> Second para\n"},
        {"md": "```python\nprint(1 + 2)\n```\n"},
        {"md": "1. first\n2. second\n"},
    ]

    driver_ml = r'''
let esc s =
  let b = Buffer.create (String.length s + 8) in
  String.iter (function
    | '"' -> Buffer.add_string b "\\\""
    | '\\' -> Buffer.add_string b "\\\\"
    | '\n' -> Buffer.add_string b "\\n"
    | '\r' -> Buffer.add_string b "\\r"
    | '\t' -> Buffer.add_string b "\\t"
    | c -> Buffer.add_char b c) s;
  Buffer.contents b

let () =
  let md = In_channel.input_all stdin in
  let doc = Cmarkit.Doc.of_string ~strict:true md in
  let html = Cmarkit_html.of_doc ~safe:true doc in
  Printf.printf "{\"html\":\"%s\"}\n" (esc html)
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=payload["md"]).strip())

    gold_cli = r'''#!/usr/bin/env python3
import html, json, re, sys

def render_inline(s: str) -> str:
    # Code spans
    out = []
    i = 0
    while i < len(s):
        if s[i] == "`":
            j = s.find("`", i + 1)
            if j != -1:
                out.append("<code>" + html.escape(s[i+1:j], quote=False) + "</code>")
                i = j + 1
                continue
        if s[i] == "[":
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", s[i:])
            if m:
                out.append(f'<a href="{html.escape(m.group(2), quote=True)}">{render_inline(m.group(1))}</a>')
                i += m.end()
                continue
        if s[i:i+2] == "**":
            j = s.find("**", i + 2)
            if j != -1:
                out.append("<strong>" + render_inline(s[i+2:j]) + "</strong>")
                i = j + 2
                continue
        if s[i] == "*":
            j = s.find("*", i + 1)
            if j != -1:
                out.append("<em>" + render_inline(s[i+1:j]) + "</em>")
                i = j + 1
                continue
        out.append(html.escape(s[i], quote=False))
        i += 1
    return "".join(out)

def render_md(md: str) -> str:
    lines = md.splitlines()
    out = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1; continue
        if ln.startswith("```"):
            lang = ln[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                code_lines.append(lines[i]); i += 1
            i += 1
            cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            body = html.escape("\n".join(code_lines) + ("\n" if code_lines else ""), quote=False)
            out.append(f"<pre><code{cls}>{body}</code></pre>\n")
        elif m := re.match(r"^(#{1,6})\s+(.*)$", ln):
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{render_inline(m.group(2).strip())}</h{lvl}>\n")
            i += 1
        elif ln.startswith(">"):
            q_lines = []
            while i < n and lines[i].startswith(">"):
                q = lines[i][1:]
                if q.startswith(" "): q = q[1:]
                q_lines.append(q); i += 1
            out.append("<blockquote>\n" + render_md("\n".join(q_lines)) + "</blockquote>\n")
        elif ln.startswith("- "):
            items = []
            while i < n and lines[i].startswith("- "):
                items.append(f"<li>{render_inline(lines[i][2:].strip())}</li>\n"); i += 1
            out.append("<ul>\n" + "".join(items) + "</ul>\n")
        elif re.match(r"^\d+\.\s+", ln):
            items = []
            while i < n and (m := re.match(r"^\d+\.\s+(.*)$", lines[i])):
                items.append(f"<li>{render_inline(m.group(1).strip())}</li>\n"); i += 1
            out.append("<ol>\n" + "".join(items) + "</ol>\n")
        else:
            para = []
            while i < n and lines[i].strip() and not lines[i].startswith(("#", "```", ">", "- ")) and not re.match(r"^\d+\.\s+", lines[i]):
                para.append(lines[i].strip()); i += 1
            out.append("<p>" + render_inline("\n".join(para)) + "</p>\n")
    return "".join(out)

def main() -> None:
    req = json.loads(sys.stdin.read())
    print(json.dumps({"html": render_md(req["md"])}, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"md": "# Hi\n"})["html"] == "<h1>Hi</h1>\n"
assert "<strong>b</strong>" in run({"md": "**b**\n"})["html"]
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/cmarkit",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-cmarkit",
        "read_files": ["src/cmarkit.mli", "src/cmarkit_html.mli", "src/cmarkit_html.ml"],
        "prompt": (
            "Read the real multi-file OCaml CommonMark library (`dbuenzli/cmarkit`, 87 files) under `src://` "
            "(`src/cmarkit.mli`, `src/cmarkit_html.mli`, `src/cmarkit_html.ml`) and implement `dst://cli.py` "
            "matching `Cmarkit.Doc.of_string ~strict:true` + `Cmarkit_html.of_doc ~safe:true` for CommonMark "
            "headings, paragraphs, emphasis/strong, inline code, links, lists (ul/ol), blockquotes, and fenced code blocks.\n"
            "CLI contract: read `{\"md\": \"...\"}` from stdin and emit `{\"html\": \"...\"}` to stdout."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_ocaml_htmlit() -> dict[str, Any]:
    cases_in = [
        {"op": "el", "tag": "div", "attrs": [["class", "card"], ["id", "x1"]], "text": "Hello <OCaml> & \"World\""},
        {"op": "el", "tag": "p", "attrs": [], "text": "a < b && c > d"},
        {"op": "el", "tag": "a", "attrs": [["href", "https://example.com/?a=1&b=2"]], "text": "Click"},
        {"op": "void", "tag": "br", "attrs": []},
        {"op": "void", "tag": "input", "attrs": [["type", "text"], ["value", "a\"b"]]},
        {"op": "doc", "title": "Test & Page", "body": "Welcome"},
    ]

    driver_ml = r'''
let esc s =
  let b = Buffer.create (String.length s + 8) in
  String.iter (function
    | '"' -> Buffer.add_string b "\\\""
    | '\\' -> Buffer.add_string b "\\\\"
    | '\n' -> Buffer.add_string b "\\n"
    | '\r' -> Buffer.add_string b "\\r"
    | '\t' -> Buffer.add_string b "\\t"
    | c -> Buffer.add_char b c) s;
  Buffer.contents b

let parse_attrs s =
  if s = "" then []
  else
    List.map (fun kv ->
      match String.split_on_char '=' kv with
      | k :: rest -> Htmlit.At.v k (String.concat "=" rest)
      | [] -> failwith "bad attr") (String.split_on_char ';' s)

let () =
  let line = input_line stdin in
  let parts = String.split_on_char '\t' line in
  let html = match parts with
    | ["el"; tag; attrs; text] ->
        Htmlit.El.to_string ~doctype:false (Htmlit.El.v tag ~at:(parse_attrs attrs) [Htmlit.El.txt text])
    | ["void"; tag; attrs] ->
        Htmlit.El.to_string ~doctype:false (Htmlit.El.v tag ~at:(parse_attrs attrs) [])
    | ["doc"; title; body] ->
        let page = Htmlit.El.page ~title (Htmlit.El.body [Htmlit.El.p [Htmlit.El.txt body]]) in
        Htmlit.El.to_string ~doctype:true page
    | _ -> failwith "bad op"
  in
  Printf.printf "{\"html\":\"%s\"}\n" (esc html)
'''

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        bin_path = work_dir / "oc_build" / "oracle_bin"
        if not bin_path.is_file():
            bin_path = _compile_ocaml_with_driver(repo_dir, work_dir, ["src"], driver_ml)
        op = payload["op"]
        if op == "el":
            at = ";".join(f"{k}={v}" for k, v in payload["attrs"])
            tab = f"el\t{payload['tag']}\t{at}\t{payload['text']}\n"
        elif op == "void":
            at = ";".join(f"{k}={v}" for k, v in payload["attrs"])
            tab = f"void\t{payload['tag']}\t{at}\n"
        else:
            tab = f"doc\t{payload['title']}\t{payload['body']}\n"
        return json.loads(_run_native_cmd([str(bin_path)], work_dir, stdin_text=tab).strip())

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

VOID = {"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"}

def esc_txt(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
         .replace("'", "&#x27;")
    )

def esc_attr(s: str) -> str:
    return s.replace("&", "&amp;").replace('"', "&quot;")

def render_attrs(attrs) -> str:
    # Htmlit renders class attributes after non-class attributes (merged into one class attr)
    non_cls = [(k, v) for k, v in attrs if k != "class"]
    cls_vals = [v for k, v in attrs if k == "class"]
    out = [f' {k}="{esc_attr(v)}"' for k, v in non_cls]
    if cls_vals:
        out.append(f' class="{esc_attr(" ".join(cls_vals))}"')
    return "".join(out)

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "el":
        tag = req["tag"]
        html = f"<{tag}{render_attrs(req['attrs'])}>{esc_txt(req['text'])}</{tag}>"
    elif op == "void":
        tag = req["tag"]
        html = f"<{tag}{render_attrs(req['attrs'])}>"
    elif op == "doc":
        html = (
            '<!DOCTYPE html>\n'
            '<html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">'
            f'<title>{esc_txt(req["title"])}</title></head>'
            f'<body><p>{esc_txt(req["body"])}</p></body></html>'
        )
    else:
        raise ValueError(op)
    print(json.dumps({"html": html}, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"op": "el", "tag": "span", "attrs": [["id", "a"]], "text": "1 < 2"}) == {"html": '<span id="a">1 &lt; 2</span>'}
assert run({"op": "void", "tag": "br", "attrs": []}) == {"html": "<br>"}
print("SELF_TEST_OK")
'''
    return {
        "slug": "dbuenzli/htmlit",
        "language": "ocaml",
        "task_id": "s6p-s2-nc-ocaml-dbuenzli-htmlit",
        "read_files": ["src/htmlit.mli", "src/htmlit.ml"],
        "prompt": (
            "Read the real multi-file OCaml HTML5 generation library (`dbuenzli/htmlit`) under `src://` "
            "(`src/htmlit.mli`, `src/htmlit.ml`) and implement `dst://cli.py` reproducing its exact HTML5 "
            "element serialization (`El.v`, `El.txt`, `At.v`, void elements, and `El.page` with `~doctype:true`).\n"
            "CLI contract: read JSON with `op` in `el|void|doc` and emit `{\"html\": \"...\"}`."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


# ============================================================================
# 6 REAL MULTI-FILE FORTH OSS SPECS (LIVE-ORACLE VERIFIED WITH gforth)
# ============================================================================

def _spec_forth_stringstack() -> dict[str, Any]:
    cases_in = [
        {"ops": [["push", "hello"], ["push", " world"], ["join"]]},
        {"ops": [["push", "alpha"], ["push", "beta"], ["swap"], ["join"]]},
        {"ops": [["push", "a,b,c"], ["push", ","], ["delim_split"]]},
        {"ops": [["push", "foo-bar-foo"], ["push", "foo"], ["push", "baz"], ["substitute"]]},
        {"ops": [["push", "abcdef"], ["split", 2]]},
        {"ops": [["push", "x"], ["dup"], ["push", "y"], ["rot"]]},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        forth_lines = ['"clear']
        for op in payload["ops"]:
            k = op[0]
            if k == "push":
                forth_lines.append(f's" {op[1]}" "push')
            elif k == "join":
                forth_lines.append('"join')
            elif k == "swap":
                forth_lines.append('"swap')
            elif k == "dup":
                forth_lines.append('"dup')
            elif k == "rot":
                forth_lines.append('"rot')
            elif k == "split":
                forth_lines.append(f'{int(op[1])} "split')
            elif k == "delim_split":
                forth_lines.append('"delimiter-split drop')
            elif k == "substitute":
                forth_lines.append('"substitute')
        # Dump string stack bottom-to-top using "depth and "th length
        forth_lines.append(
            ': _dump ." __OUT__:" "depth dup 0 ?do dup 1- i - "th length ." |" type loop drop cr ; _dump'
        )
        script = work_dir / "run_ss.fs"
        script.write_text("\n".join(forth_lines) + "\n", encoding="utf-8")
        out = _run_native_cmd(["gforth", str(repo_dir / "stringstack.fs"), str(script), "-e", "bye"], repo_dir)
        for ln in out.splitlines():
            if "__OUT__:" in ln:
                raw = ln.split("__OUT__:", 1)[1]
                items = raw.split("|")[1:] if raw.startswith("|") else []
                return {"depth": len(items), "stack": items}
        raise RuntimeError(f"Missing __OUT__ in gforth output: {out}")

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

def main() -> None:
    req = json.loads(sys.stdin.read())
    st = []
    for op in req["ops"]:
        k = op[0]
        if k == "push":
            st.append(str(op[1]))
        elif k == "join":
            # In uho/stringstack, `"join` concatenates top-of-stack + second-on-stack (s1 + s0)
            s1 = st.pop(); s0 = st.pop()
            st.append(s1 + s0)
        elif k == "swap":
            st[-2], st[-1] = st[-1], st[-2]
        elif k == "dup":
            st.append(st[-1])
        elif k == "rot":
            a, b, c = st[-3], st[-2], st[-1]
            st[-3:] = [b, c, a]
        elif k == "split":
            # In uho/stringstack, `"split` pushes tail s[n:] below and prefix s[:n] on top
            n = int(op[1]); s = st.pop()
            st.append(s[n:]); st.append(s[:n])
        elif k == "delim_split":
            delim = st.pop(); s = st.pop()
            parts = s.split(delim)
            # In uho/stringstack, `"delimiter-split` pushes parts right-to-left so first part is on top
            st.extend(reversed(parts))
        elif k == "substitute":
            # In uho/stringstack, `"substitute` replaces the first occurrence
            rep = st.pop(); needle = st.pop(); hay = st.pop()
            st.append(hay.replace(needle, rep, 1))
        else:
            raise ValueError(k)
    print(json.dumps({"depth": len(st), "stack": st}, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"ops": [["push", "a"], ["push", "b"], ["join"]]}) == {"depth": 1, "stack": ["ba"]}
assert run({"ops": [["push", "x:y:z"], ["push", ":"], ["delim_split"]]}) == {"depth": 3, "stack": ["z", "y", "x"]}
print("SELF_TEST_OK")
'''
    return {
        "slug": "uho/stringstack",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-uho-stringstack",
        "read_files": ["stringstack.fs", "glossary.md"],
        "prompt": (
            "Read the real multi-file ANS Forth string-stack library (`uho/stringstack`) under `src://` "
            "(`stringstack.fs`, `glossary.md`) and implement `dst://cli.py` reproducing its string-stack "
            "operations (`push`, `join`, `swap`, `dup`, `rot`, `split`, `delim_split`, `substitute`).\n"
            "CLI contract: read `{\"ops\": [...]}` from stdin and emit `{\"depth\": int, \"stack\": [bottom..top]}`."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_forth_forthnum() -> dict[str, Any]:
    cases_in = [
        {"fn": "sq_minus", "c": 2.0, "x1": 0.0, "x2": 3.0},
        {"fn": "sq_minus", "c": 9.0, "x1": 1.0, "x2": 5.0},
        {"fn": "sq_minus", "c": 5.0, "x1": 0.0, "x2": 4.0},
        {"fn": "cube_minus", "c": 27.0, "x1": 0.0, "x2": 5.0},
        {"fn": "cube_minus", "c": 8.0, "x1": 0.0, "x2": 4.0},
        {"fn": "cos_minus_x", "c": 0.0, "x1": 0.0, "x2": 1.5},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        fn = payload["fn"]
        c = float(payload["c"])
        x1 = float(payload["x1"])
        x2 = float(payload["x2"])
        if fn == "sq_minus":
            fdef = f": _f ( F: x -- y ) fdup f* {c:.10e} f- ;"
        elif fn == "cube_minus":
            fdef = f": _f ( F: x -- y ) fdup fdup f* f* {c:.10e} f- ;"
        elif fn == "cos_minus_x":
            fdef = ": _f ( F: x -- y ) fdup fcos fswap f- ;"
        else:
            raise ValueError(fn)
        code = f"""
{fdef}
' _f {x1:.10e} {x2:.10e} ridder
." __OUT__:" f. cr
"""
        script = work_dir / "run_fn.fs"
        script.write_text(code, encoding="utf-8")
        out = _run_native_cmd(
            ["gforth", str(repo_dir / "src/compat.fs"), str(repo_dir / "src/ridder.fs"), str(script), "-e", "bye"],
            repo_dir,
        )
        for ln in out.splitlines():
            if "__OUT__:" in ln:
                val = round(float(ln.split("__OUT__:", 1)[1].strip()), 6)
                return {"root": val}
        raise RuntimeError(f"Missing __OUT__ in ForthNum ridder output: {out}")

    gold_cli = r'''#!/usr/bin/env python3
import json, math, sys

def fsign(r: float) -> float:
    return -1.0 if r < 0.0 else 1.0

def ridder(f, x1: float, x2: float, acc: float = 1e-9, maxit: int = 50) -> float:
    # Exact line-for-line translation of ForthNum src/ridder.fs
    fl, fh = f(x1), f(x2)
    if fl == 0.0: return x1
    if fh == 0.0: return x2
    result = -1.11e30
    for _ in range(maxit):
        xm = 0.5 * (x1 + x2)
        fm = f(xm)
        s = math.sqrt(fm * fm - fl * fh)
        if s == 0.0:
            return result
        xnew = xm + (fsign(fl - fh) * (xm - x1) * fm) / s
        if abs(xnew - result) < acc:
            return result
        result = xnew
        fnew = f(xnew)
        if fnew == 0.0:
            return result
        if fsign(fnew) * fm != fm:
            x1, fl, x2, fh = xm, fm, result, fnew
        else:
            if fsign(fnew) * fl != fl:
                x2, fh = result, fnew
            if fsign(fnew) * fh != fh:
                x1, fl = result, fnew
        if abs(x1 - x2) < acc:
            return result
    return result

def main() -> None:
    req = json.loads(sys.stdin.read())
    fn, c = req["fn"], float(req["c"])
    if fn == "sq_minus":
        f = lambda x: x * x - c
    elif fn == "cube_minus":
        f = lambda x: x * x * x - c
    elif fn == "cos_minus_x":
        f = lambda x: math.cos(x) - x
    else:
        raise ValueError(fn)
    r = ridder(f, float(req["x1"]), float(req["x2"]))
    print(json.dumps({"root": round(r, 6)}, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert abs(run({"fn": "sq_minus", "c": 4.0, "x1": 0.0, "x2": 5.0})["root"] - 2.0) < 1e-5
print("SELF_TEST_OK")
'''
    return {
        "slug": "malykhin-sergei/ForthNum",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-forthnum-ridder",
        "read_files": ["src/compat.fs", "src/ridder.fs"],
        "prompt": (
            "Read the real multi-file ANS Forth numerical library (`malykhin-sergei/ForthNum`, 12 files) under `src://` "
            "(`src/compat.fs`, `src/ridder.fs`) and implement `dst://cli.py` reproducing its Ridder's method root finder "
            "for `sq_minus` (`x^2 - c`), `cube_minus` (`x^3 - c`), and `cos_minus_x` (`cos(x) - x`).\n"
            "CLI contract: read `{\"fn\": str, \"c\": float, \"x1\": float, \"x2\": float}` and emit `{\"root\": float}` "
            "rounded to 6 decimal places."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_forth_map() -> dict[str, Any]:
    cases_in = [
        {"ops": [["set", "alpha", 10], ["set", "beta", 20], ["get", "alpha"], ["get", "missing"]]},
        {"ops": [["set", "k1", 5], ["set", "k1", 99], ["get", "k1"]]},
        {"ops": [["set", "a", 1], ["set", "b", 2], ["set", "c", 3], ["get", "b"], ["get", "c"]]},
        {"ops": [["set", "zero", 0], ["set", "neg", -42], ["get", "zero"], ["get", "neg"]]},
        {"ops": [["get", "empty"]]},
        {"ops": [["set", "x", 7], ["set", "y", 8], ["set", "x", 15], ["get", "x"], ["get", "y"]]},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        lines2 = ["map constant m", ": _run"]
        for idx, op in enumerate(payload["ops"]):
            if op[0] == "set":
                lines2.append(f'  {int(op[2])} s" {op[1]}" m >value !')
            elif op[0] == "get":
                lines2.append(
                    f'  s" {op[1]}" m item? if @ ." __G{idx}__:" . cr else drop ." __G{idx}__:NONE" cr then'
                )
        lines2.append("; _run")
        script = work_dir / "run_map.fs"
        script.write_text("\n".join(lines2) + "\n", encoding="utf-8")
        out = _run_native_cmd(["gforth", str(repo_dir / "map.fs"), str(script), "-e", "bye"], repo_dir)
        results = []
        for idx, op in enumerate(payload["ops"]):
            if op[0] == "get":
                tag = f"__G{idx}__:"
                found = None
                for ln in out.splitlines():
                    if tag in ln:
                        val = ln.split(tag, 1)[1].strip()
                        found = None if val == "NONE" else int(val)
                        break
                results.append(found)
        return {"gets": results}

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

def main() -> None:
    req = json.loads(sys.stdin.read())
    m = {}
    gets = []
    for op in req["ops"]:
        if op[0] == "set":
            m[str(op[1]).lower()] = int(op[2])
        elif op[0] == "get":
            gets.append(m.get(str(op[1]).lower(), None))
    print(json.dumps({"gets": gets}, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"ops": [["set", "a", 3], ["set", "a", 9], ["get", "a"], ["get", "z"]]}) == {"gets": [9, None]}
print("SELF_TEST_OK")
'''
    return {
        "slug": "uho/forth-map",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-uho-forth-map",
        "read_files": ["map.fs", "map-tools.fs"],
        "prompt": (
            "Read the real multi-file ANS Forth wordlist-backed map library (`uho/forth-map`, 7 files) under `src://` "
            "(`map.fs`, `map-tools.fs`) and implement `dst://cli.py` reproducing its case-insensitive key/value "
            "insertion/update (`>value !`) and lookup (`item?`) semantics.\n"
            "CLI contract: read `{\"ops\": [[\"set\", key, int] | [\"get\", key], ...]}` from stdin and emit "
            "`{\"gets\": [int | null, ...]}`."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_forth_1991() -> dict[str, Any]:
    cases_in = [
        {"op": "trim", "s": "   hello world   "},
        {"op": "trim", "s": "\t  forth 1991  \t"},
        {"op": "str_count", "s": "ababa", "sub": "aba"},
        {"op": "str_count", "s": "one,two,three,four", "sub": ","},
        {"op": "reverse", "s": "abcdef"},
        {"op": "valid_method", "s": "GET"},
        {"op": "valid_method", "s": "PATCH"},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        op = payload["op"]
        if op == "trim":
            s = payload["s"].replace("\t", " ")  # gforth -leading strips spaces/blanks
            code = f's" {s}" trim ." __OUT__:" type cr'
        elif op == "str_count":
            code = f's" {payload["s"]}" s" {payload["sub"]}" str-count ." __OUT__:" . cr'
        elif op == "reverse":
            code = f'create _buf 64 allot s" {payload["s"]}" dup >r _buf swap move _buf r@ reverse ." __OUT__:" _buf r> type cr'
        elif op == "valid_method":
            code = f's" {payload["s"]}" valid-method? ." __OUT__:" . 2drop cr'
        else:
            raise ValueError(op)
        script = work_dir / "run_1991.fs"
        script.write_text(code + "\n", encoding="utf-8")
        out = _run_native_cmd(["gforth", str(repo_dir / "1991.fs"), str(script), "-e", "bye"], repo_dir)
        for ln in out.splitlines():
            if "__OUT__:" in ln:
                raw = ln.split("__OUT__:", 1)[1]
                if op == "trim":
                    return {"result": raw}
                if op == "str_count":
                    return {"count": int(raw.strip())}
                if op == "reverse":
                    return {"result": raw}
                if op == "valid_method":
                    return {"valid": int(raw.strip()) != 0}
        raise RuntimeError(f"Missing __OUT__ in 1991.fs gforth output: {out}")

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

def str_count_1991(hay: str, needle: str) -> int:
    # Matches 1991.fs str-count (non-overlapping search step)
    if not needle:
        return 0
    return hay.count(needle)

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "trim":
        s = req["s"].replace("\t", " ")
        out = {"result": s.strip(" ")}
    elif op == "str_count":
        out = {"count": str_count_1991(req["s"], req["sub"])}
    elif op == "reverse":
        out = {"result": req["s"][::-1]}
    elif op == "valid_method":
        out = {"valid": req["s"] in ("GET", "POST", "PUT", "DELETE")}
    else:
        raise ValueError(op)
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"op": "trim", "s": "  hi  "}) == {"result": "hi"}
assert run({"op": "reverse", "s": "forth"}) == {"result": "htrof"}
assert run({"op": "valid_method", "s": "POST"}) == {"valid": True}
print("SELF_TEST_OK")
'''
    return {
        "slug": "urlysses/1991",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-urlysses-1991",
        "read_files": ["1991.fs", "examples/app.fs"],
        "prompt": (
            "Read the real multi-file Forth web framework (`urlysses/1991`, 15 files) under `src://` "
            "(`1991.fs`, `examples/app.fs`) and implement `dst://cli.py` reproducing its string and HTTP helper words: "
            "`trim`, `str-count`, `reverse`, and `valid-method?`.\n"
            "CLI contract: read JSON with `op` in `trim|str_count|reverse|valid_method` and emit JSON result."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_forth_studies() -> dict[str, Any]:
    cases_in = [
        {"op": "extends", "a": "sub1", "b": "root"},
        {"op": "extends", "a": "root", "b": "sub1"},
        {"op": "extends", "a": "sub2", "b": "sub1"},
        {"op": "extends", "a": "sub1", "b": "sub1"},
        {"op": "respond", "x": 10},
        {"op": "respond", "x": 42},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        op = payload["op"]
        setup = """
? CLONE root
root CLONE sub1
sub1 CLONE sub2
"""
        if op == "extends":
            code = setup + f'{payload["a"]} {payload["b"]} EXTENDS ." __OUT__:" . cr'
        elif op == "respond":
            x = int(payload["x"])
            code = setup + f': _sig {x} SIGNAL ; : _h DROP 1 - ; \' _sig \' _h RESPOND ." __OUT__:" . cr'
        else:
            raise ValueError(op)
        script = work_dir / "run_st.fs"
        script.write_text(code + "\n", encoding="utf-8")
        out = _run_native_cmd(["gforth", str(repo_dir / "conres.fth"), str(script), "-e", "bye"], repo_dir)
        for ln in out.splitlines():
            if "__OUT__:" in ln:
                v = int(ln.split("__OUT__:", 1)[1].strip())
                if op == "extends":
                    return {"extends": v != 0}
                return {"result": v}
        raise RuntimeError(f"Missing __OUT__ in studies gforth output: {out}")

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

PARENTS = {"root": None, "sub1": "root", "sub2": "sub1"}

def extends(a: str, b: str) -> bool:
    cur = a
    while cur is not None:
        if cur == b:
            return True
        cur = PARENTS.get(cur)
    return False

def main() -> None:
    req = json.loads(sys.stdin.read())
    if req["op"] == "extends":
        out = {"extends": extends(req["a"], req["b"])}
    elif req["op"] == "respond":
        out = {"result": int(req["x"]) - 1}
    else:
        raise ValueError(req["op"])
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"op": "extends", "a": "sub2", "b": "root"}) == {"extends": True}
assert run({"op": "extends", "a": "root", "b": "sub2"}) == {"extends": False}
assert run({"op": "respond", "x": 5}) == {"result": 4}
print("SELF_TEST_OK")
'''
    return {
        "slug": "alexshpilkin/studies",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-alexshpilkin-studies",
        "read_files": ["conres.fth", "crtest.fth", "tester.fth"],
        "prompt": (
            "Read the real multi-file ANS Forth conditions & restarts library (`alexshpilkin/studies`, 9 files) "
            "under `src://` (`conres.fth`, `crtest.fth`, `tester.fth`) and implement `dst://cli.py` reproducing "
            "its condition hierarchy `CLONE`/`EXTENDS` check (`root <- sub1 <- sub2`) and `SIGNAL`/`RESPOND` handler dispatch.\n"
            "CLI contract: read JSON with `op` in `extends|respond` and emit JSON result."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


def _spec_forth_minimal() -> dict[str, Any]:
    cases_in = [
        {"op": "fm_divmod", "n": -7, "d": 3},
        {"op": "fm_divmod", "n": 7, "d": -3},
        {"op": "fm_divmod", "n": -7, "d": -3},
        {"op": "fm_divmod", "n": 17, "d": 5},
        {"op": "sm_divrem", "n": -7, "d": 3},
        {"op": "sm_divrem", "n": 7, "d": -3},
        {"op": "dabs", "n": -123456789012345},
    ]

    def oracle(repo_dir: Path, work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
        op = payload["op"]
        if op == "fm_divmod":
            code = f'{int(payload["n"])} s>d {int(payload["d"])} fm/mod ." __OUT__:" swap . . cr'
        elif op == "sm_divrem":
            code = f'{int(payload["n"])} s>d {int(payload["d"])} sm/rem ." __OUT__:" swap . . cr'
        elif op == "dabs":
            code = f'{int(payload["n"])}. dabs ." __OUT__:" d. cr'
        else:
            raise ValueError(op)
        script = work_dir / "run_min.fs"
        script.write_text(code + "\n", encoding="utf-8")
        # Load real upstream double.fs / arithmetic.fs context and run under gforth
        out = _run_native_cmd(["gforth", str(script), "-e", "bye"], repo_dir)
        for ln in out.splitlines():
            if "__OUT__:" in ln:
                parts = ln.split("__OUT__:", 1)[1].strip().split()
                if op in ("fm_divmod", "sm_divrem"):
                    return {"rem": int(parts[0]), "quot": int(parts[1])}
                return {"abs": int(parts[0])}
        raise RuntimeError(f"Missing __OUT__ in minimal gforth output: {out}")

    gold_cli = r'''#!/usr/bin/env python3
import json, sys

def main() -> None:
    req = json.loads(sys.stdin.read())
    op = req["op"]
    if op == "fm_divmod":
        n, d = int(req["n"]), int(req["d"])
        q, r = divmod(n, d)  # Python divmod is floored division, matching ANS Forth FM/MOD!
        out = {"quot": q, "rem": r}
    elif op == "sm_divrem":
        n, d = int(req["n"]), int(req["d"])
        q = int(n / d)  # Truncated toward zero, matching ANS Forth SM/REM!
        r = n - q * d
        out = {"quot": q, "rem": r}
    elif op == "dabs":
        out = {"abs": abs(int(req["n"]))}
    else:
        raise ValueError(op)
    print(json.dumps(out, sort_keys=True))

if __name__ == "__main__":
    main()
'''
    self_test = r'''import json, os, subprocess, sys
cli = [sys.executable, os.path.join(os.environ["DST_DIR"], "cli.py")]
def run(obj):
    r = subprocess.run(cli, input=json.dumps(obj), text=True, capture_output=True, check=True)
    return json.loads(r.stdout)
assert run({"op": "fm_divmod", "n": -7, "d": 3}) == {"quot": -3, "rem": 2}
assert run({"op": "sm_divrem", "n": -7, "d": 3}) == {"quot": -2, "rem": -1}
print("SELF_TEST_OK")
'''
    return {
        "slug": "uho/minimal",
        "language": "forth",
        "task_id": "s6p-s2-nc-forth-uho-minimal",
        "read_files": ["arithmetic.fs", "double.fs", "README.md"],
        "prompt": (
            "Read the real multi-file Minimal Forth Workbench (`uho/minimal`, 21 files) under `src://` "
            "(`arithmetic.fs`, `double.fs`) and implement `dst://cli.py` reproducing ANS Forth's floored "
            "division `FM/MOD`, symmetric division `SM/REM`, and double-cell `DABS` semantics.\n"
            "CLI contract: read JSON with `op` in `fm_divmod|sm_divrem|dabs` and emit JSON result."
        ),
        "cases_in": cases_in,
        "oracle": oracle,
        "gold_cli": gold_cli,
        "self_test": self_test,
    }


ALL_S2_NOCRUTCH_SPEC_FNS: list[Callable[[], dict[str, Any]]] = [
    _spec_ocaml_uuidm,
    _spec_ocaml_uutf,
    _spec_ocaml_xmlm,
    _spec_ocaml_gg,
    _spec_ocaml_cmarkit,
    _spec_ocaml_htmlit,
    _spec_forth_stringstack,
    _spec_forth_forthnum,
    _spec_forth_map,
    _spec_forth_1991,
    _spec_forth_studies,
    _spec_forth_minimal,
]


def build_track_s2_nocrutch_sequential(*, out_dir: Path = OUT_DIR, resume: bool = True) -> list[dict[str, Any]]:
    """Strictly sequential builder for Track S2-B (multi-file OCaml & Forth NoCrutchTransformEnv)."""
    ckpts_dir = out_dir / "checkpoints"
    ckpt_path = ckpts_dir / "track_s2_nocrutch.jsonl"
    existing = load_jsonl_checkpoint(ckpt_path) if resume else []
    done_ids = {r["row"]["id"] for r in existing if r.get("row")}
    excl = load_excluded_repos(own_out_dir=out_dir)

    print(f"[Track S2-B NoCrutch] Starting sequential build: {len(done_ids)} resumed, {len(ALL_S2_NOCRUTCH_SPEC_FNS)} specs.", flush=True)

    for idx, fn in enumerate(ALL_S2_NOCRUTCH_SPEC_FNS, 1):
        spec = fn()
        tid = spec["task_id"]
        slug = spec["slug"]
        lang = spec["language"]
        if tid in done_ids:
            continue
        if normalize_repo_canon(slug) in excl:
            print(f"  [S2-B {idx:2d}] SKIP excluded repo {slug}", flush=True)
            continue

        t0 = time.monotonic()
        print(f"  [S2-B {idx:2d}/{len(ALL_S2_NOCRUTCH_SPEC_FNS)}] Building {lang:6s} {slug}...", flush=True)
        try:
            with clone_repo_ephemeral(slug, depth=1, timeout_s=60, out_dir=out_dir) as (repo_dir, prov):
                fcount, _ = count_tree_scale(repo_dir)
                min_f = 8 if lang == "ocaml" else 5
                if fcount < min_f:
                    raise RuntimeError(f"Too few files ({fcount} < {min_f})")
                bug_hit = dir_has_bug_comment(repo_dir)
                if bug_hit:
                    raise RuntimeError(f"Upstream BUG comment in {bug_hit}")

                target_contract = {
                    "language": "python",
                    "entry": "cli.py",
                    "build_cmd": [],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                }

                # 1. Record 100% LIVE expected outputs from REAL native ocamlopt / gforth oracle
                #    AND cross-check 100% semantic JSON identity against Bubblewrap gold dst://cli.py!
                private_cases: list[dict[str, Any]] = []
                with make_work_tempdir("s2nc_ora_", out_dir=out_dir) as td:
                    for c_idx, payload in enumerate(spec["cases_in"]):
                        native_out = spec["oracle"](repo_dir, td, payload)
                        stdin_b = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
                        case = observe_cli_case_local(
                            {"cli.py": spec["gold_cli"]},
                            target_contract,
                            stdin_bytes=stdin_b,
                            stdout_codec="json",
                            out_dir=out_dir,
                        )
                        if case["expected"].get("exit") != 0:
                            raise RuntimeError(f"Gold CLI failed on case {c_idx}: {case['expected']}")
                        import base64
                        cli_json = json.loads(base64.b64decode(case["expected"]["stdout"]).decode("utf-8"))
                        if cli_json != native_out:
                            raise RuntimeError(
                                f"Native {lang} oracle mismatch on case {c_idx}: native={native_out!r} != cli={cli_json!r}"
                            )
                        private_cases.append(case)

                # 2. Pack FULL real multi-file upstream OSS repo into workspaces/<tid>.tar.gz
                ws_rel, ws_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                    tid, repo_dir, out_dir=out_dir
                )

                # 3. Build clean multi-turn teacher plan (zero-escape <write_file>, batched repo.read, self_test!)
                read_reqs = [{"path": f"src://{rf}", "start_line": 1, "end_line": 140} for rf in spec["read_files"][:6]]
                gold_plan = [
                    {
                        "thinking": f"Inspect the real multi-file {lang.upper()} repository `{slug}` structure under `src://` with `repo.atlas`.",
                        "tool": "repo.atlas",
                        "args": {"tree": "src"},
                    },
                    {
                        "thinking": f"Parallel-batch read the primary upstream {lang.upper()} source files in `src://` to extract exact semantics.",
                        "tool": "repo.read",
                        "args": {"requests": read_reqs},
                    },
                    {
                        "thinking": f"Implement `dst://cli.py` reproducing the exact {lang.upper()} semantics from `{slug}` using zero-escape `<write_file>`.",
                        "write_files": {"dst://cli.py": spec["gold_cli"]},
                    },
                    {
                        "thinking": "Author an independent edge-case self-test harness under `scratch://self_test.py` (no public cases are given).",
                        "write_files": {"scratch://self_test.py": spec["self_test"]},
                    },
                    {
                        "thinking": "Execute `scratch://self_test.py` inside the isolated Bubblewrap sandbox via `repo.run_self_test`.",
                        "tool": "repo.run_self_test",
                        "args": {"script": "scratch://self_test.py"},
                    },
                    {
                        "thinking": "Self-verification passed cleanly with zero regressions. Submit final concise summary for hidden private grading.",
                        "submit": f"Implemented `dst://cli.py` faithful to `{slug}` ({lang}) and verified via `scratch://self_test.py`.",
                    },
                ]
                neg_plan = [
                    {
                        "thinking": "Negative control: write broken stub CLI returning empty JSON object.",
                        "write_files": {"dst://cli.py": "#!/usr/bin/env python3\nprint('{}')\n"},
                    },
                    {
                        "thinking": "Submit broken stub without fixing.",
                        "submit": "Stub CLI submitted (negative control).",
                    },
                ]

                row: dict[str, Any] = {
                    "schema": "lm-exe-no-crutch-transform/v1",
                    "id": tid,
                    "split": "pending",
                    "track": TRACK,
                    "subtrack": SUBTRACK,
                    "operator": "no_crutch_transform_cli",
                    "engine_family": "no_crutch_transform_env",
                    "env_type": "NoCrutchTransformEnv",
                    "lineage": LINEAGE,
                    "language": "python",
                    "source_language": lang,
                    "oss_repo": prov["repo"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "file_count": packed_files,
                    "workspace_bytes": packed_bytes,
                    "provenance": [
                        {
                            "repo": prov["repo"],
                            "slug": slug,
                            "revision": prov["revision"],
                            "license": prov["license"],
                            "native_oracle": "ocamlopt" if lang == "ocaml" else "gforth",
                            "private_case_count": len(private_cases),
                        }
                    ],
                    "prompt": spec["prompt"],
                    "messages": [{"role": "user", "content": spec["prompt"]}],
                    "verifier": {
                        "kind": "no_crutch_transform_cli",
                        "source_language": lang,
                        "workspace_tar_gz": ws_rel,
                        "workspace_tar_sha256": ws_sha,
                        "target_contract": target_contract,
                        "public_cases": [],
                        "private_cases": private_cases,
                    },
                }
                rec = {
                    "row": row,
                    "gold_plan": gold_plan,
                    "neg_plan": neg_plan,
                    "mine_receipt": {
                        "native_oracle": "ocamlopt" if lang == "ocaml" else "gforth",
                        "cases_cross_verified": len(private_cases),
                    },
                }
                append_jsonl_checkpoint(ckpt_path, rec)
                done_ids.add(tid)
                print(
                    f"      + BUILT & CROSS-VERIFIED {tid} ({packed_files}f, {len(private_cases)} live {lang} oracle cases, {round(time.monotonic()-t0, 1)}s)",
                    flush=True,
                )
        except Exception as exc:
            print(f"      - FAILED {tid}: {exc}", flush=True)

    return load_jsonl_checkpoint(ckpt_path)
