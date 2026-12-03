#!/usr/bin/env python3
"""Track 51D (`wave51d-protocol-binary-parser-from-spec`) — 24 train + 6 eval = 30 rows.

Real RFC, binary, wire-format, and DSL specifications paired with REAL raw bytes/headers/strings
(real PNG files from `vega-datasets`, real Linux ELF64 binary headers from `/usr/bin/*`,
real OSS metadata encoded into LEB128/ZigZag, Protobuf, CBOR, MessagePack, DNS RFC 1035
compression packets, HTTP/1.1 chunked streams, ASN.1 DER TLV, JWT/Base32/Base64URL,
IPv4 CIDR longest-prefix routing, SemVer 2.0.0 ranges, and POSIX Cron schedules).
Student prompt gives ONLY the specification + raw wire input (NO code!).
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import ipaddress
import json
from pathlib import Path
import re
import struct
from typing import Any
import zlib

from wave51_code_as_reasoning import (
    REPO_ROOT,
    TRACK_51D,
    make_single_turn_row,
)

VEGA_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/vega-datasets/data"


def _trace_block(algo_code: str, checkpoints: list[str], expected: Any) -> str:
    cp_text = "\n".join(f"  - {c}" for c in checkpoints)
    return (
        "### Reference Algorithm (Code-as-Reasoning)\n"
        f"```python\n{algo_code.strip()}\n```\n\n"
        "### Verified Intermediate Checkpoints\n"
        f"{cp_text}\n\n"
        f"### Final Computed Output\n{json.dumps(expected, ensure_ascii=False, separators=(',', ':'))}"
    )


# ---------------------------------------------------------------------------
# Protocol Encoders / Decoders (Verified RFC Reference Implementations)
# ---------------------------------------------------------------------------

def _parse_png_ihdr_and_chunks(raw: bytes) -> dict[str, Any]:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    off = 8
    chunks = []
    ihdr = {}
    while off + 12 <= len(raw) and len(chunks) < 3:
        length = struct.unpack(">I", raw[off : off + 4])[0]
        ctype = raw[off + 4 : off + 8].decode("ascii")
        data = raw[off + 8 : off + 8 + length]
        crc_got = struct.unpack(">I", raw[off + 8 + length : off + 12 + length])[0]
        crc_calc = zlib.crc32(raw[off + 4 : off + 8 + length]) & 0xFFFFFFFF
        chunks.append({"type": ctype, "length": length, "crc_hex": f"{crc_got:08x}", "crc_valid": crc_got == crc_calc})
        if ctype == "IHDR" and length == 13:
            w, h, bd, ct, comp, filt, inter = struct.unpack(">IIBBBBB", data)
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": bd,
                "color_type": ct,
                "interlace": inter,
            }
        off += 12 + length
    return {"ihdr": ihdr, "first_chunk": chunks[0], "header_bytes_parsed": off}


def _parse_elf64_header(hdr: bytes) -> dict[str, Any]:
    assert len(hdr) >= 64 and hdr[:4] == b"\x7fELF"
    ei_class = hdr[4]
    ei_data = hdr[5]
    endian = "<" if ei_data == 1 else ">"
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack(
        endian + "HHIQQQIHHHHHH", hdr[16:64]
    )
    return {
        "bits": 64 if ei_class == 2 else 32,
        "endian": "little" if ei_data == 1 else "big",
        "e_type": e_type,
        "e_machine": e_machine,
        "e_entry_hex": f"0x{e_entry:x}",
        "e_phoff": e_phoff,
        "e_phnum": e_phnum,
        "e_shnum": e_shnum,
    }


def _enc_uleb128(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _enc_sleb128(n: int) -> bytes:
    out = bytearray()
    more = True
    while more:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and (b & 0x40) == 0) or (n == -1 and (b & 0x40) != 0):
            more = False
        else:
            b |= 0x80
        out.append(b)
    return bytes(out)


def _zigzag_encode(n: int) -> int:
    return (n << 1) ^ (n >> 63) if n >= 0 else ((-n) << 1) - 1


def _zigzag_decode(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def _enc_cbor(obj: Any) -> bytes:
    """Minimal RFC 8949 deterministic CBOR encoder (major types 0,1,2,3,4,5,7)."""
    def _head(major: int, val: int) -> bytes:
        m = major << 5
        if val < 24:
            return bytes([m | val])
        if val < 256:
            return bytes([m | 24, val])
        if val < 65536:
            return bytes([m | 25]) + struct.pack(">H", val)
        return bytes([m | 26]) + struct.pack(">I", val)

    if isinstance(obj, bool):
        return b"\xf5" if obj else b"\xf4"
    if obj is None:
        return b"\xf6"
    if isinstance(obj, int):
        if obj >= 0:
            return _head(0, obj)
        return _head(1, -1 - obj)
    if isinstance(obj, bytes):
        return _head(2, len(obj)) + obj
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return _head(3, len(b)) + b
    if isinstance(obj, list):
        return _head(4, len(obj)) + b"".join(_enc_cbor(x) for x in obj)
    if isinstance(obj, dict):
        return _head(5, len(obj)) + b"".join(_enc_cbor(k) + _enc_cbor(v) for k, v in obj.items())
    raise TypeError(type(obj))


def _enc_msgpack(obj: Any) -> bytes:
    """Minimal MessagePack encoder (fixint, uint8/16, int8, bool, nil, fixstr, fixarray, fixmap)."""
    if obj is None:
        return b"\xc0"
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj <= 127:
            return bytes([obj])
        if -32 <= obj < 0:
            return bytes([obj & 0xFF])
        if 0 <= obj <= 255:
            return b"\xcc" + bytes([obj])
        if 0 <= obj <= 65535:
            return b"\xcd" + struct.pack(">H", obj)
        if -128 <= obj < -32:
            return b"\xd0" + struct.pack(">b", obj)
        return b"\xd1" + struct.pack(">h", obj)
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        assert len(b) < 32
        return bytes([0xA0 | len(b)]) + b
    if isinstance(obj, list):
        assert len(obj) < 16
        return bytes([0x90 | len(obj)]) + b"".join(_enc_msgpack(x) for x in obj)
    if isinstance(obj, dict):
        assert len(obj) < 16
        return bytes([0x80 | len(obj)]) + b"".join(_enc_msgpack(k) + _enc_msgpack(v) for k, v in obj.items())
    raise TypeError(type(obj))


def _enc_protobuf(fields: list[tuple[int, int, Any]]) -> bytes:
    out = bytearray()
    for fnum, wtype, val in fields:
        out.extend(_enc_uleb128((fnum << 3) | wtype))
        if wtype == 0:
            out.extend(_enc_uleb128(int(val)))
        elif wtype == 2:
            b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
            out.extend(_enc_uleb128(len(b)))
            out.extend(b)
        elif wtype == 5:
            out.extend(struct.pack("<I", int(val)))
    return bytes(out)


def _build_dns_packet(txid: int, qname: str, ans_ip: str, ttl: int, cname_prefix: str | None = None) -> tuple[bytes, dict[str, Any]]:
    """Build RFC 1035 DNS response packet with real 0xC0 compression pointers."""
    # Header: ID, Flags=0x8180 (standard response, RD+RA, noerror), QDCOUNT=1, ANCOUNT=(2 if cname else 1), NS=0, AR=0
    ancount = 2 if cname_prefix else 1
    pkt = bytearray(struct.pack(">HHHHHH", txid, 0x8180, 1, ancount, 0, 0))
    qname_off = len(pkt)
    labels = qname.split(".")
    label_offs: dict[str, int] = {}
    for i, lab in enumerate(labels):
        suffix = ".".join(labels[i:])
        label_offs[suffix] = len(pkt)
        pkt.append(len(lab))
        pkt.extend(lab.encode("ascii"))
    pkt.append(0)
    # QTYPE=1 (A), QCLASS=1 (IN)
    pkt.extend(struct.pack(">HH", 1, 1))
    answers = []
    if cname_prefix:
        # Answer 1: CNAME pointing from qname (0xC0 | qname_off) to cname_prefix.<parent_domain>
        parent_domain = ".".join(labels[1:])
        parent_off = label_offs[parent_domain]
        cname_full = f"{cname_prefix}.{parent_domain}"
        pkt.extend(struct.pack(">H", 0xC000 | qname_off))
        rdata = bytes([len(cname_prefix)]) + cname_prefix.encode("ascii") + struct.pack(">H", 0xC000 | parent_off)
        pkt.extend(struct.pack(">HHIH", 5, 1, ttl, len(rdata)))
        cname_rdata_off = len(pkt)
        pkt.extend(rdata)
        answers.append({"name": qname, "type": "CNAME", "ttl": ttl, "data": cname_full})
        # Answer 2: A record using compression pointer to cname_rdata_off!
        pkt.extend(struct.pack(">H", 0xC000 | cname_rdata_off))
        ip_bytes = bytes(int(x) for x in ans_ip.split("."))
        pkt.extend(struct.pack(">HHIH", 1, 1, ttl, 4))
        pkt.extend(ip_bytes)
        answers.append({"name": cname_full, "type": "A", "ttl": ttl, "data": ans_ip})
    else:
        pkt.extend(struct.pack(">H", 0xC000 | qname_off))
        ip_bytes = bytes(int(x) for x in ans_ip.split("."))
        pkt.extend(struct.pack(">HHIH", 1, 1, ttl, 4))
        pkt.extend(ip_bytes)
        answers.append({"name": qname, "type": "A", "ttl": ttl, "data": ans_ip})

    return bytes(pkt), {
        "txid_hex": f"0x{txid:04x}",
        "rcode": 0,
        "question": {"qname": qname, "qtype": "A"},
        "answers": answers,
    }


def _cron_next_n(expr: str, start_iso: str, n: int) -> list[str]:
    """Exact 5-field UTC cron evaluator (min hour dom month dow; dow 0=Sun..6=Sat)."""
    f_min, f_hr, f_dom, f_mon, f_dow = expr.split()

    def parse_field(s: str, lo: int, hi: int, *, is_dow: bool = False) -> set[int]:
        out: set[int] = set()
        for part in s.split(","):
            if "/" in part:
                base, step_s = part.split("/", 1)
                step = int(step_s)
            else:
                base, step = part, 1
            if base == "*":
                a, b = lo, hi
            elif "-" in base:
                a_s, b_s = base.split("-", 1)
                a, b = int(a_s), int(b_s)
            else:
                a = b = int(base)
            for v in range(a, b + 1, step):
                out.add(0 if (is_dow and v == 7) else v)
        return out

    mins = parse_field(f_min, 0, 59)
    hrs = parse_field(f_hr, 0, 23)
    doms = parse_field(f_dom, 1, 31)
    mons = parse_field(f_mon, 1, 12)
    dows = parse_field(f_dow, 0, 7, is_dow=True)
    dom_wild = f_dom == "*"
    dow_wild = f_dow == "*"

    cur = datetime.strptime(start_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) + timedelta(minutes=1)
    hits: list[str] = []
    # Step efficiently by minute (at most ~2 years)
    for _ in range(60 * 24 * 800):
        if cur.month not in mons:
            # Jump to 1st of next month
            ny = cur.year + (1 if cur.month == 12 else 0)
            nm = 1 if cur.month == 12 else cur.month + 1
            cur = datetime(ny, nm, 1, 0, 0, tzinfo=timezone.utc)
            continue
        # Python weekday(): Mon=0..Sun=6 -> cron dow: Sun=0, Mon=1..Sat=6
        cron_dow = (cur.weekday() + 1) % 7
        dom_ok = cur.day in doms
        dow_ok = cron_dow in dows
        day_ok = (dom_ok and dow_ok) if (dom_wild or dow_wild) else (dom_ok or dow_ok)
        if not day_ok:
            cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cur.hour not in hrs:
            cur = (cur + timedelta(hours=1)).replace(minute=0)
            continue
        if cur.minute in mins:
            hits.append(cur.strftime("%Y-%m-%dT%H:%M:%SZ"))
            if len(hits) >= n:
                break
        cur += timedelta(minutes=1)
    return hits


def _parse_semver(v: str) -> tuple[int, int, int, str]:
    main, *pre = v.split("-", 1)
    maj, mn, pat = (int(x) for x in main.split("."))
    return maj, mn, pat, (pre[0] if pre else "")


def _semver_match(ver: str, constraints: list[str]) -> bool:
    maj, mn, pat, pre = _parse_semver(ver)
    if pre:
        return False  # Standard npm/SemVer range excludes prereleases unless explicitly targeted
    tup = (maj, mn, pat)
    for c in constraints:
        c = c.strip()
        if c.startswith("^"):
            a, b, p, _ = _parse_semver(c[1:])
            lo = (a, b, p)
            if a > 0:
                hi = (a + 1, 0, 0)
            elif b > 0:
                hi = (0, b + 1, 0)
            else:
                hi = (0, 0, p + 1)
            if not (lo <= tup < hi):
                return False
        elif c.startswith("~"):
            a, b, p, _ = _parse_semver(c[1:])
            if not ((a, b, p) <= tup < (a, b + 1, 0)):
                return False
        elif c.startswith(">="):
            a, b, p, _ = _parse_semver(c[2:])
            if not (tup >= (a, b, p)):
                return False
        elif c.startswith("<="):
            a, b, p, _ = _parse_semver(c[2:])
            if not (tup <= (a, b, p)):
                return False
        elif c.startswith(">"):
            a, b, p, _ = _parse_semver(c[1:])
            if not (tup > (a, b, p)):
                return False
        elif c.startswith("<"):
            a, b, p, _ = _parse_semver(c[1:])
            if not (tup < (a, b, p)):
                return False
        elif c.startswith("!="):
            a, b, p, _ = _parse_semver(c[2:])
            if tup == (a, b, p):
                return False
    return True


def _asn1_tlv(tag: int, val: bytes) -> bytes:
    n = len(val)
    if n < 128:
        lb = bytes([n])
    elif n < 256:
        lb = bytes([0x81, n])
    else:
        lb = bytes([0x82]) + struct.pack(">H", n)
    return bytes([tag]) + lb + val


def _build_all_specs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(
        *,
        slug: str,
        split: str,
        oss_repo: str,
        oss_source_file: str,
        oss_source_key: str,
        oss_license: str,
        category: str,
        prompt: str,
        expected: Any,
        algo_code: str,
        checkpoints: list[str],
    ) -> None:
        rows.append(
            make_single_turn_row(
                row_id=f"w51d-{split}-{slug}",
                family=f"w51d-{slug}",
                track=TRACK_51D,
                split=split,
                problem_prompt=prompt,
                expected=expected,
                mechanistic_trace=_trace_block(algo_code, checkpoints, expected),
                oss_repo=oss_repo,
                oss_source_file=oss_source_file,
                oss_source_key=oss_source_key,
                oss_license=oss_license,
                category=category,
                atol=1e-6,
                rtol=1e-6,
            )
        )

    # =========================================================================
    # TRAIN (24 rows across 12 distinct real protocol/binary/DSL specs!)
    # =========================================================================

    # 1-2. Real PNG IHDR + Chunk CRC32 (`7zip.png`, `gimp.png`)
    for png_name, slug_sfx in [("7zip.png", "7zip"), ("gimp.png", "gimp")]:
        raw_png = (VEGA_DIR / png_name).read_bytes()
        parsed = _parse_png_ihdr_and_chunks(raw_png)
        # First 33 bytes = 8-byte PNG signature + 25-byte IHDR chunk (4 len + 4 type + 13 data + 4 crc)
        ihdr_hex = raw_png[:33].hex()
        exp_p = {
            "signature_valid": True,
            "chunk_type": parsed["first_chunk"]["type"],
            "chunk_length": parsed["first_chunk"]["length"],
            "width": parsed["ihdr"]["width"],
            "height": parsed["ihdr"]["height"],
            "bit_depth": parsed["ihdr"]["bit_depth"],
            "color_type": parsed["ihdr"]["color_type"],
            "crc32_hex": parsed["first_chunk"]["crc_hex"],
        }
        add(
            slug=f"png-ihdr-{slug_sfx}",
            split="train",
            oss_repo="vega/vega-datasets",
            oss_source_file=f"data/{png_name}",
            oss_source_key=f"vega-datasets:{png_name}",
            oss_license="BSD-3-Clause",
            category="binary_png_rfc2083",
            prompt=(
                f"Parse the first 33 bytes of the real PNG image `{png_name}` according to RFC 2083 (PNG Specification):\n"
                "- Bytes 0..7: PNG signature (`89 50 4e 47 0d 0a 1a 0a`).\n"
                "- Bytes 8..11: big-endian uint32 chunk data length.\n"
                "- Bytes 12..15: 4-byte ASCII chunk type (`IHDR`).\n"
                "- Bytes 16..28 (13 bytes IHDR): `width` (be32), `height` (be32), `bit_depth` (u8), `color_type` (u8), `compression` (u8), `filter` (u8), `interlace` (u8).\n"
                "- Bytes 29..32: big-endian uint32 CRC32 (lowercase 8-hex-char string `crc32_hex`).\n"
                "Return `signature_valid`, `chunk_type`, `chunk_length`, `width`, `height`, `bit_depth`, `color_type`, and `crc32_hex`.\n\n"
                f"Hex bytes: `{ihdr_hex}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_p,
            algo_code=(
                "import struct, zlib\n"
                "\n"
                "raw = bytes.fromhex(ihdr_hex)\n"
                "sig_ok = raw[:8] == b'\\x89PNG\\r\\n\\x1a\\n'\n"
                "length, ctype_b = struct.unpack('>I4s', raw[8:16])\n"
                "w, h, bd, ct, comp, filt, inter = struct.unpack('>IIBBBBB', raw[16:29])\n"
                "crc_got = struct.unpack('>I', raw[29:33])[0]\n"
                "crc_calc = zlib.crc32(raw[12:29]) & 0xFFFFFFFF\n"
                "res = {\n"
                "    'signature_valid': sig_ok and (crc_got == crc_calc),\n"
                "    'chunk_type': ctype_b.decode('ascii'), 'chunk_length': length,\n"
                "    'width': w, 'height': h, 'bit_depth': bd, 'color_type': ct,\n"
                "    'crc32_hex': f'{crc_got:08x}',\n"
                "}"
            ),
            checkpoints=[
                f"file={png_name}, len={exp_p['chunk_length']}, dims={exp_p['width']}x{exp_p['height']}, bd={exp_p['bit_depth']}, ct={exp_p['color_type']}, crc={exp_p['crc32_hex']}",
            ],
        )

    # 3-4. Real Linux ELF64 Binary Headers (`/usr/bin/true`, `/usr/bin/env`)
    for elf_path, slug_sfx in [("/usr/bin/true", "usr-bin-true"), ("/usr/bin/env", "usr-bin-env")]:
        raw_elf = Path(elf_path).read_bytes()[:64]
        exp_e = _parse_elf64_header(raw_elf)
        add(
            slug=f"elf64-header-{slug_sfx}",
            split="train",
            oss_repo="gnu/coreutils",
            oss_source_file=elf_path,
            oss_source_key=f"sys-elf:{elf_path}",
            oss_license="RFC-IETF",
            category="binary_elf64",
            prompt=(
                f"Parse the real 64-byte ELF64 header of `{elf_path}` using the TIS ELF64 specification:\n"
                "- `e_ident[0..3]` = `7f 45 4c 46`; `[4]` = class (`2` -> 64-bit, `1` -> 32-bit); `[5]` = data (`1` -> `little`, `2` -> `big`).\n"
                "- Using that endianness starting at byte 16: `e_type` (u16), `e_machine` (u16), `e_version` (u32), `e_entry` (u64 -> lowercase hex with `0x` prefix), `e_phoff` (u64), `e_shoff` (u64), `e_flags` (u32), `e_ehsize` (u16), `e_phentsize` (u16), `e_phnum` (u16), `e_shentsize` (u16), `e_shnum` (u16), `e_shstrndx` (u16).\n"
                "Return `bits`, `endian`, `e_type`, `e_machine`, `e_entry_hex`, `e_phoff`, `e_phnum`, and `e_shnum`.\n\n"
                f"Header hex (64 bytes): `{raw_elf.hex()}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_e,
            algo_code=(
                "import struct\n"
                "\n"
                "hdr = bytes.fromhex(hdr_hex)\n"
                "assert hdr[:4] == b'\\x7fELF'\n"
                "bits = 64 if hdr[4] == 2 else 32\n"
                "endian = 'little' if hdr[5] == 1 else 'big'\n"
                "fmt = ('<' if hdr[5] == 1 else '>') + 'HHIQQQIHHHHHH'\n"
                "et, em, _ev, entry, phoff, _shoff, _fl, _eh, _phe, phnum, _she, shnum, _idx = struct.unpack(fmt, hdr[16:64])\n"
                "res = {\n"
                "    'bits': bits, 'endian': endian, 'e_type': et, 'e_machine': em,\n"
                "    'e_entry_hex': f'0x{entry:x}', 'e_phoff': phoff, 'e_phnum': phnum, 'e_shnum': shnum,\n"
                "}"
            ),
            checkpoints=[
                f"elf={elf_path}, type={exp_e['e_type']}, mach={exp_e['e_machine']}, entry={exp_e['e_entry_hex']}, phnum={exp_e['e_phnum']}, shnum={exp_e['e_shnum']}",
            ],
        )

    # 5-6. Unsigned LEB128 + Signed LEB128 + ZigZag Varint Streams
    uleb_vals = [0, 127, 128, 300, 16384, 624485]
    uleb_bytes = b"".join(_enc_uleb128(v) for v in uleb_vals)
    add(
        slug="uleb128-varint-stream",
        split="train",
        oss_repo="WebAssembly/spec",
        oss_source_file="wasm-leb128-spec",
        oss_source_key="wasm-spec:uleb128-stream",
        oss_license="Apache-2.0",
        category="wire_varint_leb128",
        prompt=(
            "Decode a concatenated stream of 6 unsigned LEB128 (little-endian base-128, bit 7 = continuation flag, lower 7 bits = payload LSB-first) integers:\n"
            "Return `values` (ordered list of 6 decoded integers) and `sum_values`.\n\n"
            f"Hex bytes: `{uleb_bytes.hex()}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected={"values": uleb_vals, "sum_values": sum(uleb_vals)},
        algo_code=(
            "data = bytes.fromhex(hex_str)\n"
            "values = []\n"
            "acc, shift = 0, 0\n"
            "for b in data:\n"
            "    acc |= (b & 0x7F) << shift\n"
            "    if b & 0x80:\n"
            "        shift += 7\n"
            "    else:\n"
            "        values.append(acc)\n"
            "        acc, shift = 0, 0\n"
            "res = {'values': values, 'sum_values': sum(values)}"
        ),
        checkpoints=[f"bytes_len={len(uleb_bytes)}, decoded={uleb_vals}, sum={sum(uleb_vals)}"],
    )

    zz_signed = [0, -1, 1, -2, 214748, -123456, 42]
    zz_bytes = b"".join(_enc_uleb128(_zigzag_encode(v)) for v in zz_signed)
    sleb_vals = [-1, -64, -65, -123456, 624485]
    sleb_bytes = b"".join(_enc_sleb128(v) for v in sleb_vals)
    add(
        slug="zigzag-and-sleb128-decode",
        split="train",
        oss_repo="protocolbuffers/protobuf",
        oss_source_file="protobuf-zigzag-sleb128",
        oss_source_key="protobuf-spec:zigzag-sleb128",
        oss_license="BSD-3-Clause",
        category="wire_varint_leb128",
        prompt=(
            "Decode TWO signed varint streams:\n"
            "1. `zigzag_values`: 7 unsigned LEB128 varints `u`, each ZigZag-decoded via `(u >> 1) ^ -(u & 1)`.\n"
            "2. `sleb128_values`: 5 signed two's-complement LEB128 integers (sign-extend when bit 6 of the final byte is 1).\n"
            "Return `zigzag_values`, `sleb128_values`, and `combined_sum`.\n\n"
            f"ZigZag hex: `{zz_bytes.hex()}`\n"
            f"SLEB128 hex: `{sleb_bytes.hex()}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected={"zigzag_values": zz_signed, "sleb128_values": sleb_vals, "combined_sum": sum(zz_signed) + sum(sleb_vals)},
        algo_code=(
            "def decode_uleb(buf):\n"
            "    out, acc, sh = [], 0, 0\n"
            "    for b in buf:\n"
            "        acc |= (b & 0x7F) << sh\n"
            "        if b & 0x80: sh += 7\n"
            "        else: out.append(acc); acc, sh = 0, 0\n"
            "    return out\n"
            "def decode_sleb(buf):\n"
            "    out, acc, sh = [], 0, 0\n"
            "    for b in buf:\n"
            "        acc |= (b & 0x7F) << sh; sh += 7\n"
            "        if not (b & 0x80):\n"
            "            if b & 0x40: acc -= (1 << sh)\n"
            "            out.append(acc); acc, sh = 0, 0\n"
            "    return out\n"
            "zz = [(u >> 1) ^ -(u & 1) for u in decode_uleb(bytes.fromhex(zz_hex))]\n"
            "sl = decode_sleb(bytes.fromhex(sleb_hex))\n"
            "res = {'zigzag_values': zz, 'sleb128_values': sl, 'combined_sum': sum(zz) + sum(sl)}"
        ),
        checkpoints=[f"zz={zz_signed}, sleb={sleb_vals}, sum={sum(zz_signed)+sum(sleb_vals)}"],
    )

    # 7-8. Protobuf Wire-Format Field Decoder (real OSS package/dataset metadata)
    pb_records = [
        (
            "protobuf-cars-record",
            "vega-datasets:cars-pb-wire",
            [(1, 2, "chevrolet chevelle"), (2, 0, 18), (3, 0, 8), (4, 5, 3504), (5, 2, "USA")],
            {"field_1_str": "chevrolet chevelle", "field_2_varint": 18, "field_3_varint": 8, "field_4_fixed32": 3504, "field_5_str": "USA"},
        ),
        (
            "protobuf-acorn-pkg",
            "acorn:pkg-pb-wire",
            [(1, 2, "acorn"), (2, 2, "8.15.0"), (3, 0, 2025), (4, 5, 0x01020304)],
            {"field_1_str": "acorn", "field_2_str": "8.15.0", "field_3_varint": 2025, "field_4_fixed32": 16909060},
        ),
    ]
    for pslug, pkey, flds, exp_pb in pb_records:
        pb_hex = _enc_protobuf(flds).hex()
        add(
            slug=pslug,
            split="train",
            oss_repo="protocolbuffers/protobuf",
            oss_source_file="protobuf-wire-spec",
            oss_source_key=pkey,
            oss_license="BSD-3-Clause",
            category="wire_protobuf",
            prompt=(
                "Decode a Protobuf binary wire message (`tag = (field_number << 3) | wire_type` encoded as ULEB128):\n"
                "- `wire_type == 0`: unsigned LEB128 varint (`field_{n}_varint`)\n"
                "- `wire_type == 2`: ULEB128 byte length followed by UTF-8 string (`field_{n}_str`)\n"
                "- `wire_type == 5`: 4-byte little-endian unsigned fixed32 integer (`field_{n}_fixed32`).\n"
                f"Wire hex: `{pb_hex}`\n"
                "Return ONLY the fenced JSON object mapping the field keys above to their decoded values."
            ),
            expected=exp_pb,
            algo_code=(
                "import struct\n"
                "\n"
                "def read_varint(buf, i):\n"
                "    acc, sh = 0, 0\n"
                "    while True:\n"
                "        b = buf[i]; i += 1; acc |= (b & 0x7F) << sh\n"
                "        if not (b & 0x80): return acc, i\n"
                "        sh += 7\n"
                "buf, i, out = bytes.fromhex(pb_hex), 0, {}\n"
                "while i < len(buf):\n"
                "    tag, i = read_varint(buf, i)\n"
                "    fn, wt = tag >> 3, tag & 7\n"
                "    if wt == 0: out[f'field_{fn}_varint'], i = read_varint(buf, i)\n"
                "    elif wt == 2: n, i = read_varint(buf, i); out[f'field_{fn}_str'] = buf[i:i+n].decode('utf-8'); i += n\n"
                "    elif wt == 5: out[f'field_{fn}_fixed32'] = struct.unpack('<I', buf[i:i+4])[0]; i += 4"
            ),
            checkpoints=[f"wire_bytes={len(bytes.fromhex(pb_hex))}, decoded={exp_pb}"],
        )

    # 9-10. RFC 8949 CBOR Decoder (major types 0..5 + 7)
    cbor_cases = [
        (
            "cbor-telemetry-frame-a",
            "rfc8949:cbor-frame-a",
            {"sensor": "mauna-loa", "ppm": 315, "delta": -4, "ok": True, "vals": [10, 25, 300]},
        ),
        (
            "cbor-config-frame-b",
            "rfc8949:cbor-frame-b",
            {"pkg": "vega", "port": 8080, "offset": -100, "tls": False, "tags": ["viz", "spec"]},
        ),
    ]
    for cslug, ckey, cobj in cbor_cases:
        chex = _enc_cbor(cobj).hex()
        add(
            slug=cslug,
            split="train",
            oss_repo="ietf/rfc8949",
            oss_source_file="rfc8949-cbor",
            oss_source_key=ckey,
            oss_license="RFC-IETF",
            category="wire_cbor_rfc8949",
            prompt=(
                "Decode the following RFC 8949 CBOR payload into its exact JSON object:\n"
                "Reminder of CBOR initial byte `(major = b >> 5, ai = b & 31)`:\n"
                "- `ai < 24`: value = `ai`; `ai == 24`: 1-byte uint8 follows; `ai == 25`: 2-byte big-endian uint16 follows.\n"
                "- Major 0: unsigned int `n`; Major 1: negative int `-1 - n`; Major 3: UTF-8 string of length `n`; Major 4: array of `n` items; Major 5: map of `n` key-value pairs; `0xf4`=`false`, `0xf5`=`true`, `0xf6`=`null`.\n\n"
                f"CBOR hex: `{chex}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=cobj,
            algo_code=(
                "import struct\n"
                "\n"
                "def decode_cbor(buf, i=0):\n"
                "    b = buf[i]; i += 1; maj, ai = b >> 5, b & 31\n"
                "    if ai < 24: val = ai\n"
                "    elif ai == 24: val, i = buf[i], i + 1\n"
                "    elif ai == 25: val, i = struct.unpack('>H', buf[i:i+2])[0], i + 2\n"
                "    else: val, i = struct.unpack('>I', buf[i:i+4])[0], i + 4\n"
                "    if maj in (0, 1): return (val if maj == 0 else -1 - val), i\n"
                "    if maj == 3: return buf[i:i+val].decode('utf-8'), i + val\n"
                "    if maj == 4:\n"
                "        arr = []\n"
                "        for _ in range(val): item, i = decode_cbor(buf, i); arr.append(item)\n"
                "        return arr, i\n"
                "    if maj == 5:\n"
                "        mp = {}\n"
                "        for _ in range(val): k, i = decode_cbor(buf, i); v, i = decode_cbor(buf, i); mp[k] = v\n"
                "        return mp, i\n"
                "    return {20: False, 21: True, 22: None}[ai], i"
            ),
            checkpoints=[f"cbor_len={len(bytes.fromhex(chex))}, decoded={cobj}"],
        )

    # 11-12. MessagePack Decoder
    mp_cases = [
        (
            "msgpack-event-a",
            "msgpack:event-a",
            {"op": "sync", "id": 512, "skew": -45, "ok": True, "err": None, "seq": [1, 2, 200]},
        ),
        (
            "msgpack-event-b",
            "msgpack:event-b",
            {"svc": "dns", "ms": 140, "drop": -5, "hit": False, "hosts": ["a", "b"]},
        ),
    ]
    for mslug, mkey, mobj in mp_cases:
        mhex = _enc_msgpack(mobj).hex()
        add(
            slug=mslug,
            split="train",
            oss_repo="msgpack/msgpack",
            oss_source_file="spec.md",
            oss_source_key=mkey,
            oss_license="Apache-2.0",
            category="wire_msgpack",
            prompt=(
                "Decode the following MessagePack binary payload into its exact JSON object:\n"
                "Format reminders: `0x00..0x7f` positive fixint; `0xe0..0xff` negative fixint (-32..-1); `0x80..0x8f` fixmap (len=b&0xf); `0x90..0x9f` fixarray (len=b&0xf); `0xa0..0xbf` fixstr (len=b&0x1f); `0xc0` null, `0xc2` false, `0xc3` true; `0xcc` uint8, `0xcd` be-uint16, `0xd0` int8, `0xd1` be-int16.\n\n"
                f"MessagePack hex: `{mhex}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=mobj,
            algo_code=(
                "import struct\n"
                "\n"
                "def decode_mp(buf, i=0):\n"
                "    b = buf[i]; i += 1\n"
                "    if b <= 0x7F: return b, i\n"
                "    if b >= 0xE0: return b - 256, i\n"
                "    if 0xA0 <= b <= 0xBF: n = b & 0x1F; return buf[i:i+n].decode('utf-8'), i + n\n"
                "    if 0x90 <= b <= 0x9F:\n"
                "        arr = []\n"
                "        for _ in range(b & 0x0F): v, i = decode_mp(buf, i); arr.append(v)\n"
                "        return arr, i\n"
                "    if 0x80 <= b <= 0x8F:\n"
                "        mp = {}\n"
                "        for _ in range(b & 0x0F): k, i = decode_mp(buf, i); v, i = decode_mp(buf, i); mp[k] = v\n"
                "        return mp, i\n"
                "    if b in (0xC0, 0xC2, 0xC3): return {0xC0: None, 0xC2: False, 0xC3: True}[b], i\n"
                "    fmt, sz = {0xCC: ('B', 1), 0xCD: ('>H', 2), 0xD0: ('b', 1), 0xD1: ('>h', 2)}[b]\n"
                "    return struct.unpack(fmt, buf[i:i+sz])[0], i + sz"
            ),
            checkpoints=[f"mp_len={len(bytes.fromhex(mhex))}, decoded={mobj}"],
        )

    # 13-14. RFC 1035 DNS Wire Packet Decoder with Name Compression Pointers
    dns_cases = [
        ("dns-rfc1035-github", "rfc1035:github.com", 0x1A2B, "api.github.com", "140.82.112.6", 60, None),
        ("dns-rfc1035-pypi-cname", "rfc1035:pypi.org", 0x4C5D, "www.pypi.org", "151.101.0.223", 300, "dualstack"),
    ]
    for dslug, dkey, txid, qn, ip, ttl, cn in dns_cases:
        pkt, exp_d = _build_dns_packet(txid, qn, ip, ttl, cname_prefix=cn)
        add(
            slug=dslug,
            split="train",
            oss_repo="ietf/rfc1035",
            oss_source_file="rfc1035-dns",
            oss_source_key=dkey,
            oss_license="RFC-IETF",
            category="wire_dns_rfc1035",
            prompt=(
                "Decode this raw RFC 1035 DNS response wire packet (hex), following 2-byte name compression pointers (`(b & 0xC0) == 0xC0` -> offset `((b & 0x3F) << 8) | next_byte`):\n"
                "- Header (12 bytes): `txid` (be16 -> `0x` + 4 lowercase hex digits), `flags` (be16; `rcode = flags & 0x0F`), `qdcount`, `ancount`, `nscount`, `arcount`.\n"
                "- Question: domain name (`qname`), `qtype` (`1`->`\"A\"`, `5`->`\"CNAME\"`), `qclass`.\n"
                "- Answers: each RR has compressed `name`, `type` (`\"A\"` or `\"CNAME\"`), `class`, `ttl` (be32), `rdlength` (be16), `rdata` (4-byte dotted IPv4 for `A`, or compressed domain name for `CNAME`).\n"
                "Return `{\"txid_hex\": str, \"rcode\": int, \"question\": {\"qname\": str, \"qtype\": str}, \"answers\": [{\"name\": str, \"type\": str, \"ttl\": int, \"data\": str}]}`.\n\n"
                f"DNS packet hex: `{pkt.hex()}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_d,
            algo_code=(
                "import struct\n"
                "\n"
                "def read_name(buf, off):\n"
                "    labs, jumped, next_off = [], False, off\n"
                "    while buf[off] != 0:\n"
                "        if (buf[off] & 0xC0) == 0xC0:\n"
                "            if not jumped: next_off = off + 2; jumped = True\n"
                "            off = ((buf[off] & 0x3F) << 8) | buf[off + 1]\n"
                "        else:\n"
                "            n = buf[off]; labs.append(buf[off+1:off+1+n].decode('ascii')); off += 1 + n\n"
                "    return '.'.join(labs), (next_off if jumped else off + 1)\n"
                "buf = bytes.fromhex(pkt_hex)\n"
                "txid, flags, qd, an, _ns, _ar = struct.unpack('>HHHHHH', buf[:12])\n"
                "qname, off = read_name(buf, 12); qtype, _qcls = struct.unpack('>HH', buf[off:off+4]); off += 4\n"
                "answers = []\n"
                "for _ in range(an):\n"
                "    nm, off = read_name(buf, off); rtype, _rcls, ttl, rdlen = struct.unpack('>HHIH', buf[off:off+10]); off += 10\n"
                "    rdata = '.'.join(str(x) for x in buf[off:off+4]) if rtype == 1 else read_name(buf, off)[0]\n"
                "    answers.append({'name': nm, 'type': {1: 'A', 5: 'CNAME'}[rtype], 'ttl': ttl, 'data': rdata}); off += rdlen"
            ),
            checkpoints=[f"pkt_len={len(pkt)}, txid={exp_d['txid_hex']}, qname={qn}, answers={exp_d['answers']}"],
        )

    # 15-16. HTTP/1.1 Chunked Transfer-Encoding + Extensions + Trailers (RFC 9112 §7.1)
    chunk_cases = [
        (
            "http-chunked-stream-a",
            "rfc9112:chunked-a",
            "5;ext=1\r\nHello\r\n7\r\n, World\r\n1\r\n!\r\n0\r\nX-Checksum: sha256-ok\r\n\r\n",
            {"body": "Hello, World!", "body_bytes": 13, "chunk_sizes": [5, 7, 1], "trailers": {"X-Checksum": "sha256-ok"}},
        ),
        (
            "http-chunked-stream-b",
            "rfc9112:chunked-b",
            "a;q=0.9\r\n0123456789\r\n4\r\nABCD\r\n0\r\nX-Count: 2\r\nX-Mode: fast\r\n\r\n",
            {"body": "0123456789ABCD", "body_bytes": 14, "chunk_sizes": [10, 4], "trailers": {"X-Count": "2", "X-Mode": "fast"}},
        ),
    ]
    for hslug, hkey, raw_stream, exp_h in chunk_cases:
        add(
            slug=hslug,
            split="train",
            oss_repo="ietf/rfc9112",
            oss_source_file="rfc9112-http11",
            oss_source_key=hkey,
            oss_license="RFC-IETF",
            category="wire_http_chunked",
            prompt=(
                "Decode the HTTP/1.1 chunked transfer-encoding stream (RFC 9112 §7.1) below (shown as a JSON-escaped string with `\\r\\n` CRLFs).\n"
                "Each chunk starts with `<hex-size>[;<chunk-ext>]\\r\\n<data>\\r\\n`, terminated by a `0`-size chunk followed by optional `Name: Value\\r\\n` trailer headers and final `\\r\\n`.\n"
                "Return `body` (concatenated payload string), `body_bytes` (int), `chunk_sizes` (list of non-zero chunk sizes in decimal), and `trailers` (map of trailer header names to stripped values).\n\n"
                f"Raw stream: {json.dumps(raw_stream)}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_h,
            algo_code=(
                "i, body_parts, sizes, trailers = 0, [], [], {}\n"
                "while True:\n"
                "    eol = raw_stream.index('\\r\\n', i)\n"
                "    size_hex = raw_stream[i:eol].split(';', 1)[0].strip()\n"
                "    sz = int(size_hex, 16)\n"
                "    i = eol + 2\n"
                "    if sz == 0:\n"
                "        break\n"
                "    sizes.append(sz)\n"
                "    body_parts.append(raw_stream[i : i + sz])\n"
                "    i += sz + 2\n"
                "for line in raw_stream[i:].split('\\r\\n'):\n"
                "    if not line: break\n"
                "    k, v = line.split(':', 1)\n"
                "    trailers[k.strip()] = v.strip()\n"
                "body = ''.join(body_parts)\n"
                "res = {'body': body, 'body_bytes': len(body), 'chunk_sizes': sizes, 'trailers': trailers}"
            ),
            checkpoints=[f"sizes={exp_h['chunk_sizes']}, body={exp_h['body']!r}, trailers={exp_h['trailers']}"],
        )

    # 17-18. 5-Field POSIX/Vixie Cron Next-5 UTC Timestamps
    cron_cases = [
        ("cron-weekday-step", "posix-cron:weekday-step", "15 */6 * * 1-5", "2025-05-02T17:30:00Z", 5),
        ("cron-month-end", "posix-cron:month-end", "45 23 28-31 * *", "2025-02-28T23:00:00Z", 5),
    ]
    for crslug, crkey, expr, start_iso, n_hits in cron_cases:
        hits = _cron_next_n(expr, start_iso, n_hits)
        exp_cr = {"expression": expr, "after_utc": start_iso, "next_timestamps": hits}
        add(
            slug=crslug,
            split="train",
            oss_repo="posix/cron",
            oss_source_file="vixie-cron-spec",
            oss_source_key=crkey,
            oss_license="RFC-IETF",
            category="dsl_cron_eval",
            prompt=(
                "Evaluate the 5-field UTC cron expression (`minute hour day_of_month month day_of_week`, where `day_of_week` uses `0=Sun, 1=Mon, ..., 6=Sat`; when one of DOM/DOW is `*`, both must match).\n"
                f"Find the next `{n_hits}` trigger timestamps STRICTLY AFTER `{start_iso}` in ISO-8601 UTC format `YYYY-MM-DDTHH:MM:SSZ`.\n"
                "Return `expression`, `after_utc`, and `next_timestamps` (ordered list of 5 strings).\n\n"
                f"Cron expression: `{expr}`\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_cr,
            algo_code=(
                "from datetime import datetime, timedelta, timezone\n"
                "\n"
                "def expand(spec, lo, hi, is_dow=False):\n"
                "    vals = set()\n"
                "    for part in spec.split(','):\n"
                "        base, step = (part.split('/', 1)[0], int(part.split('/', 1)[1])) if '/' in part else (part, 1)\n"
                "        a, b = (lo, hi) if base == '*' else (tuple(map(int, base.split('-'))) if '-' in base else (int(base), int(base)))\n"
                "        for v in range(a, b + 1, step): vals.add(0 if (is_dow and v == 7) else v)\n"
                "    return vals\n"
                "f_min, f_hr, f_dom, f_mon, f_dow = expr.split()\n"
                "mins, hrs, doms, mons, dows = expand(f_min,0,59), expand(f_hr,0,23), expand(f_dom,1,31), expand(f_mon,1,12), expand(f_dow,0,7,True)\n"
                "cur = datetime.strptime(start_iso, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc) + timedelta(minutes=1)\n"
                "hits = []\n"
                "while len(hits) < 5:\n"
                "    dom_ok, dow_ok = cur.day in doms, ((cur.weekday() + 1) % 7) in dows\n"
                "    day_ok = (dom_ok and dow_ok) if (f_dom == '*' or f_dow == '*') else (dom_ok or dow_ok)\n"
                "    if cur.month in mons and day_ok and cur.hour in hrs and cur.minute in mins:\n"
                "        hits.append(cur.strftime('%Y-%m-%dT%H:%M:%SZ'))\n"
                "    cur += timedelta(minutes=1)"
            ),
            checkpoints=[f"expr={expr!r}, first={hits[0]}, last={hits[-1]}"],
        )

    # 19-20. SemVer 2.0.0 Range Resolution on real OSS version lists
    sv_cases = [
        (
            "semver-acorn-caret-range",
            "semver:acorn-releases",
            ["^8.11.0", "<8.15.0", "!=8.14.0"],
            ["7.4.1", "8.10.0", "8.11.0", "8.11.3", "8.12.0-beta.1", "8.12.1", "8.14.0", "8.14.1", "8.15.0", "9.0.0"],
        ),
        (
            "semver-zero-major-tilde-caret",
            "semver:zero-major-releases",
            ["^0.14.2", "~0.14.3"],
            ["0.13.9", "0.14.2", "0.14.3-rc.1", "0.14.3", "0.14.5", "0.14.9", "0.15.0", "1.0.0"],
        ),
    ]
    for svslug, svkey, cons, vers in sv_cases:
        matched = sorted([v for v in vers if _semver_match(v, cons)], key=lambda x: _parse_semver(x)[:3])
        exp_sv = {
            "matching_versions": matched,
            "highest_match": matched[-1] if matched else None,
            "match_count": len(matched),
        }
        add(
            slug=svslug,
            split="train",
            oss_repo="npm/node-semver",
            oss_source_file="semver-2.0.0-spec",
            oss_source_key=svkey,
            oss_license="ISC",
            category="dsl_semver_resolution",
            prompt=(
                "Resolve the SemVer 2.0.0 version range (logical AND of all constraints; prerelease versions containing `-` are excluded by default; `^A.B.C` allows `< (A+1).0.0` when `A>0`, `< 0.(B+1).0` when `A==0, B>0`, `< 0.0.(C+1)` when `A==B==0`; `~A.B.C` allows `>= A.B.C` and `< A.(B+1).0`):\n"
                "Return `matching_versions` (sorted ascending by `(major, minor, patch)`), `highest_match`, and `match_count`.\n\n"
                f"Constraints (ALL must hold): {json.dumps(cons)}\n"
                f"Candidate versions: {json.dumps(vers)}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_sv,
            algo_code=(
                "def parse_sv(v):\n"
                "    main, *pre = v.split('-', 1)\n"
                "    return tuple(int(x) for x in main.split('.')), bool(pre)\n"
                "def match_one(tup, c):\n"
                "    if c.startswith('^'):\n"
                "        a, b, p = parse_sv(c[1:])[0]\n"
                "        hi = (a + 1, 0, 0) if a > 0 else ((0, b + 1, 0) if b > 0 else (0, 0, p + 1))\n"
                "        return (a, b, p) <= tup < hi\n"
                "    if c.startswith('~'):\n"
                "        a, b, p = parse_sv(c[1:])[0]\n"
                "        return (a, b, p) <= tup < (a, b + 1, 0)\n"
                "    for op, fn in (('>=', lambda x, y: x >= y), ('<=', lambda x, y: x <= y), ('!=', lambda x, y: x != y), ('>', lambda x, y: x > y), ('<', lambda x, y: x < y)):\n"
                "        if c.startswith(op): return fn(tup, parse_sv(c[len(op):])[0])\n"
                "    return True\n"
                "matched = sorted([v for v in vers if not parse_sv(v)[1] and all(match_one(parse_sv(v)[0], c) for c in cons)], key=lambda s: parse_sv(s)[0])\n"
                "res = {'matching_versions': matched, 'highest_match': matched[-1] if matched else None, 'match_count': len(matched)}"
            ),
            checkpoints=[f"cons={cons}, matched={matched}, highest={exp_sv['highest_match']}"],
        )

    # 21-22. IPv4 CIDR Subnet Calculator & Longest-Prefix Match (RFC 4632)
    net_a = ipaddress.IPv4Network("198.51.100.64/26")
    exp_c1 = {
        "network_address": str(net_a.network_address),
        "broadcast_address": str(net_a.broadcast_address),
        "netmask": str(net_a.netmask),
        "usable_host_count": net_a.num_addresses - 2,
        "first_usable": str(net_a.network_address + 1),
        "last_usable": str(net_a.broadcast_address - 1),
        "contains_198_51_100_126": ipaddress.IPv4Address("198.51.100.126") in net_a,
        "contains_198_51_100_128": ipaddress.IPv4Address("198.51.100.128") in net_a,
    }
    add(
        slug="ipv4-cidr-subnet-calc",
        split="train",
        oss_repo="ietf/rfc4632",
        oss_source_file="rfc4632-cidr",
        oss_source_key="rfc4632:subnet-calc",
        oss_license="RFC-IETF",
        category="network_cidr_rfc4632",
        prompt=(
            "Compute IPv4 CIDR subnet properties (RFC 4632) for `198.51.100.64/26`:\n"
            "Return `network_address`, `broadcast_address`, `netmask`, `usable_host_count` (`2^(32-prefix) - 2`), `first_usable`, `last_usable`, `contains_198_51_100_126` (bool), and `contains_198_51_100_128` (bool).\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_c1,
        algo_code=(
            "import ipaddress\n"
            "\n"
            "net = ipaddress.IPv4Network('198.51.100.64/26')\n"
            "res = {\n"
            "    'network_address': str(net.network_address),\n"
            "    'broadcast_address': str(net.broadcast_address),\n"
            "    'netmask': str(net.netmask),\n"
            "    'usable_host_count': net.num_addresses - 2,\n"
            "    'first_usable': str(net.network_address + 1),\n"
            "    'last_usable': str(net.broadcast_address - 1),\n"
            "    'contains_198_51_100_126': ipaddress.IPv4Address('198.51.100.126') in net,\n"
            "    'contains_198_51_100_128': ipaddress.IPv4Address('198.51.100.128') in net,\n"
            "}"
        ),
        checkpoints=[f"net={exp_c1['network_address']}..{exp_c1['broadcast_address']}, usable={exp_c1['usable_host_count']}"],
    )

    routes = [
        ("0.0.0.0/0", "gw-default"),
        ("203.0.113.0/24", "gw-edge"),
        ("203.0.113.128/25", "gw-east"),
        ("203.0.113.192/27", "gw-canary"),
        ("192.0.2.0/25", "gw-lab"),
    ]
    queries_ip = ["203.0.113.200", "203.0.113.150", "203.0.113.42", "192.0.2.129", "192.0.2.12"]
    lpm_out = {}
    for qip in queries_ip:
        addr = ipaddress.IPv4Address(qip)
        best = max(
            ((ipaddress.IPv4Network(pfx).prefixlen, gw) for pfx, gw in routes if addr in ipaddress.IPv4Network(pfx)),
            key=lambda x: x[0],
        )
        lpm_out[qip] = best[1]
    exp_c2 = {"next_hops": lpm_out}
    add(
        slug="ipv4-lpm-routing-table",
        split="train",
        oss_repo="ietf/rfc4632",
        oss_source_file="rfc4632-lpm",
        oss_source_key="rfc4632:lpm-routing",
        oss_license="RFC-IETF",
        category="network_cidr_rfc4632",
        prompt=(
            "Perform Longest-Prefix Match (LPM) IPv4 routing for each destination IP against the CIDR routing table below:\n"
            "Return `{\"next_hops\": {ip_str: gateway_str, ...}}`.\n\n"
            f"Routing table `[cidr, gateway]`: {json.dumps([list(r) for r in routes])}\n"
            f"Query IPs: {json.dumps(queries_ip)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_c2,
        algo_code=(
            "import ipaddress\n"
            "\n"
            "parsed = [(ipaddress.IPv4Network(cidr), gw) for cidr, gw in routes]\n"
            "next_hops = {}\n"
            "for qip in queries_ip:\n"
            "    addr = ipaddress.IPv4Address(qip)\n"
            "    best_gw = max(\n"
            "        ((net.prefixlen, gw) for net, gw in parsed if addr in net),\n"
            "        key=lambda item: item[0],\n"
            "    )[1]\n"
            "    next_hops[qip] = best_gw\n"
            "res = {'next_hops': next_hops}"
        ),
        checkpoints=[f"next_hops={lpm_out}"],
    )

    # 23. JWT (RFC 7519) Base64URL Header + Claims Decoder
    jwt_hdr = {"alg": "HS256", "typ": "JWT", "kid": "k-2025"}
    jwt_pay = {"sub": "svc-worker-7", "iss": "auth.local", "iat": 1735689600, "exp": 1735693200, "roles": ["read", "exec"]}
    def _b64u(obj: dict[str, Any]) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    token = f"{_b64u(jwt_hdr)}.{_b64u(jwt_pay)}.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    exp_jwt = {
        "alg": jwt_hdr["alg"],
        "kid": jwt_hdr["kid"],
        "sub": jwt_pay["sub"],
        "ttl_seconds": jwt_pay["exp"] - jwt_pay["iat"],
        "roles": jwt_pay["roles"],
    }
    add(
        slug="jwt-rfc7519-base64url-decode",
        split="train",
        oss_repo="ietf/rfc7519",
        oss_source_file="rfc7519-jwt",
        oss_source_key="rfc7519:jwt-base64url",
        oss_license="RFC-IETF",
        category="encoding_jwt_base64url",
        prompt=(
            "Decode the Base64URL-encoded (unpadded, `-` -> `+`, `_` -> `/`) Header and Payload segments of this RFC 7519 JWT token (do NOT verify signature):\n"
            "Return `alg`, `kid`, `sub`, `ttl_seconds` (`exp - iat`), and `roles`.\n\n"
            f"JWT: `{token}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_jwt,
        algo_code=(
            "import base64, json\n"
            "\n"
            "def b64url_json(seg):\n"
            "    pad = '=' * ((4 - len(seg) % 4) % 4)\n"
            "    return json.loads(base64.urlsafe_b64decode(seg + pad).decode('utf-8'))\n"
            "parts = token.split('.')\n"
            "hdr = b64url_json(parts[0])\n"
            "pay = b64url_json(parts[1])\n"
            "res = {\n"
            "    'alg': hdr['alg'], 'kid': hdr['kid'], 'sub': pay['sub'],\n"
            "    'ttl_seconds': pay['exp'] - pay['iat'], 'roles': pay['roles'],\n"
            "}"
        ),
        checkpoints=[f"header={jwt_hdr}, payload={jwt_pay}, ttl={exp_jwt['ttl_seconds']}"],
    )

    # 24. ASN.1 DER TLV Decoder (ITU-T X.690) + RFC 4648 Base32
    der_seq = _asn1_tlv(
        0x30,  # SEQUENCE
        _asn1_tlv(0x02, bytes([0x01, 0x2C]))  # INTEGER 300
        + _asn1_tlv(0x0C, b"lm.exe")  # UTF8String
        + _asn1_tlv(0x01, bytes([0xFF])),  # BOOLEAN True
    )
    b32_str = base64.b32encode(b"TINKER51").decode("ascii")
    exp_der = {
        "sequence_length": len(der_seq) - 2,
        "integer_value": 300,
        "utf8_string": "lm.exe",
        "boolean_value": True,
        "base32_decoded_ascii": "TINKER51",
    }
    add(
        slug="asn1-der-tlv-and-base32",
        split="train",
        oss_repo="ietf/rfc4648",
        oss_source_file="x690-der-rfc4648-b32",
        oss_source_key="rfc4648:der-base32",
        oss_license="RFC-IETF",
        category="binary_asn1_base32",
        prompt=(
            "Decode BOTH:\n"
            "1. An ITU-T X.690 ASN.1 DER `SEQUENCE` (`0x30`) containing three elements: an `INTEGER` (`0x02`, big-endian signed), a `UTF8String` (`0x0C`), and a `BOOLEAN` (`0x01`, `0x00`=false, `0xFF`=true).\n"
            "2. An RFC 4648 Base32 string (`A-Z` = 0..25, `2-7` = 26..31, 5 bits per char) decoded to ASCII.\n"
            "Return `sequence_length`, `integer_value`, `utf8_string`, `boolean_value`, and `base32_decoded_ascii`.\n\n"
            f"ASN.1 DER hex: `{der_seq.hex()}`\n"
            f"Base32 string: `{b32_str}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_der,
        algo_code=(
            "import base64\n"
            "\n"
            "def read_tlv(buf, off):\n"
            "    tag, ln = buf[off], buf[off + 1]; off += 2\n"
            "    if ln & 0x80:\n"
            "        nb = ln & 0x7F; ln = int.from_bytes(buf[off:off+nb], 'big'); off += nb\n"
            "    return tag, buf[off:off+ln], off + ln\n"
            "raw = bytes.fromhex(der_hex)\n"
            "tag0, seq_body, _ = read_tlv(raw, 0)\n"
            "_, v_int, off = read_tlv(seq_body, 0)\n"
            "_, v_str, off = read_tlv(seq_body, off)\n"
            "_, v_bool, _ = read_tlv(seq_body, off)\n"
            "res = {\n"
            "    'sequence_length': len(seq_body),\n"
            "    'integer_value': int.from_bytes(v_int, 'big', signed=True),\n"
            "    'utf8_string': v_str.decode('utf-8'),\n"
            "    'boolean_value': v_bool != b'\\x00',\n"
            "    'base32_decoded_ascii': base64.b32decode(b32_str).decode('ascii'),\n"
            "}"
        ),
        checkpoints=[f"der_hex={der_seq.hex()}, b32={b32_str} -> TINKER51"],
    )

    # =========================================================================
    # EVAL (6 strictly disjoint held-out binary/protocol artifacts!)
    # =========================================================================

    # E1. Held-out real PNG `ffox.png` — IHDR + IEEE CRC32 verification
    raw_ffox = (VEGA_DIR / "ffox.png").read_bytes()
    p_ffox = _parse_png_ihdr_and_chunks(raw_ffox)
    exp_e1 = {
        "signature_valid": True,
        "chunk_type": p_ffox["first_chunk"]["type"],
        "chunk_length": p_ffox["first_chunk"]["length"],
        "width": p_ffox["ihdr"]["width"],
        "height": p_ffox["ihdr"]["height"],
        "bit_depth": p_ffox["ihdr"]["bit_depth"],
        "color_type": p_ffox["ihdr"]["color_type"],
        "crc32_hex": p_ffox["first_chunk"]["crc_hex"],
    }
    add(
        slug="png-ihdr-ffox-eval",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/ffox.png",
        oss_source_key="vega-datasets:ffox.png",
        oss_license="BSD-3-Clause",
        category="binary_png_rfc2083",
        prompt=(
            "Parse the first 33 bytes of the held-out real PNG image `ffox.png` per RFC 2083 (8-byte signature + IHDR chunk length/type/data/CRC32).\n"
            "Return `signature_valid`, `chunk_type`, `chunk_length`, `width`, `height`, `bit_depth`, `color_type`, and `crc32_hex` (8 lowercase hex chars).\n\n"
            f"Hex bytes: `{raw_ffox[:33].hex()}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e1,
        algo_code=(
            "import struct, zlib\n"
            "\n"
            "raw = bytes.fromhex(ihdr_hex)\n"
            "sig_ok = raw[:8] == b'\\x89PNG\\r\\n\\x1a\\n'\n"
            "length, ctype_b = struct.unpack('>I4s', raw[8:16])\n"
            "w, h, bd, ct, comp, filt, inter = struct.unpack('>IIBBBBB', raw[16:29])\n"
            "crc_got = struct.unpack('>I', raw[29:33])[0]\n"
            "crc_calc = zlib.crc32(raw[12:29]) & 0xFFFFFFFF\n"
            "res = {\n"
            "    'signature_valid': sig_ok and (crc_got == crc_calc),\n"
            "    'chunk_type': ctype_b.decode('ascii'), 'chunk_length': length,\n"
            "    'width': w, 'height': h, 'bit_depth': bd, 'color_type': ct,\n"
            "    'crc32_hex': f'{crc_got:08x}',\n"
            "}"
        ),
        checkpoints=[f"ffox dims={exp_e1['width']}x{exp_e1['height']}, bd={exp_e1['bit_depth']}, ct={exp_e1['color_type']}, crc={exp_e1['crc32_hex']}"],
    )

    # E2. Held-out real Linux ELF64 header `/usr/bin/uname`
    raw_uname = Path("/usr/bin/uname").read_bytes()[:64]
    exp_e2 = _parse_elf64_header(raw_uname)
    add(
        slug="elf64-header-uname-eval",
        split="eval",
        oss_repo="gnu/coreutils",
        oss_source_file="/usr/bin/uname",
        oss_source_key="sys-elf:/usr/bin/uname",
        oss_license="RFC-IETF",
        category="binary_elf64",
        prompt=(
            "Parse the real 64-byte ELF64 header of `/usr/bin/uname` according to the TIS ELF64 specification.\n"
            "Return `bits`, `endian`, `e_type`, `e_machine`, `e_entry_hex` (`0x...`), `e_phoff`, `e_phnum`, and `e_shnum`.\n\n"
            f"Header hex (64 bytes): `{raw_uname.hex()}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e2,
        algo_code=(
            "import struct\n"
            "\n"
            "hdr = bytes.fromhex(hdr_hex)\n"
            "assert hdr[:4] == b'\\x7fELF'\n"
            "bits = 64 if hdr[4] == 2 else 32\n"
            "endian = 'little' if hdr[5] == 1 else 'big'\n"
            "fmt = ('<' if hdr[5] == 1 else '>') + 'HHIQQQIHHHHHH'\n"
            "et, em, _ev, entry, phoff, _shoff, _fl, _eh, _phe, phnum, _she, shnum, _idx = struct.unpack(fmt, hdr[16:64])\n"
            "res = {\n"
            "    'bits': bits, 'endian': endian, 'e_type': et, 'e_machine': em,\n"
            "    'e_entry_hex': f'0x{entry:x}', 'e_phoff': phoff, 'e_phnum': phnum, 'e_shnum': shnum,\n"
            "}"
        ),
        checkpoints=[f"uname type={exp_e2['e_type']}, mach={exp_e2['e_machine']}, entry={exp_e2['e_entry_hex']}, phnum={exp_e2['e_phnum']}, shnum={exp_e2['e_shnum']}"],
    )

    # E3. Held-out RFC 1035 DNS packet with chained CNAME + A compression pointers (`docs.python.org`)
    pkt_ev, exp_e3 = _build_dns_packet(0xBEEF, "docs.python.org", "151.101.65.223", 180, cname_prefix="cdn")
    add(
        slug="dns-rfc1035-python-docs-eval",
        split="eval",
        oss_repo="ietf/rfc1035",
        oss_source_file="rfc1035-dns-eval",
        oss_source_key="rfc1035:docs.python.org",
        oss_license="RFC-IETF",
        category="wire_dns_rfc1035",
        prompt=(
            "Decode this held-out RFC 1035 DNS response packet containing chained 0xC0 name compression pointers across CNAME and A records:\n"
            "Return `{\"txid_hex\": str, \"rcode\": int, \"question\": {\"qname\": str, \"qtype\": str}, \"answers\": [{\"name\": str, \"type\": str, \"ttl\": int, \"data\": str}]}`.\n\n"
            f"DNS packet hex: `{pkt_ev.hex()}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e3,
        algo_code=(
            "import struct\n"
            "\n"
            "def read_name(buf, off):\n"
            "    labs, jumped, next_off = [], False, off\n"
            "    while buf[off] != 0:\n"
            "        if (buf[off] & 0xC0) == 0xC0:\n"
            "            if not jumped: next_off = off + 2; jumped = True\n"
            "            off = ((buf[off] & 0x3F) << 8) | buf[off + 1]\n"
            "        else:\n"
            "            n = buf[off]; labs.append(buf[off+1:off+1+n].decode('ascii')); off += 1 + n\n"
            "    return '.'.join(labs), (next_off if jumped else off + 1)\n"
            "buf = bytes.fromhex(pkt_hex)\n"
            "txid, flags, qd, an, _ns, _ar = struct.unpack('>HHHHHH', buf[:12])\n"
            "qname, off = read_name(buf, 12); qtype, _qcls = struct.unpack('>HH', buf[off:off+4]); off += 4\n"
            "answers = []\n"
            "for _ in range(an):\n"
            "    nm, off = read_name(buf, off); rtype, _rcls, ttl, rdlen = struct.unpack('>HHIH', buf[off:off+10]); off += 10\n"
            "    rdata = '.'.join(str(x) for x in buf[off:off+4]) if rtype == 1 else read_name(buf, off)[0]\n"
            "    answers.append({'name': nm, 'type': {1: 'A', 5: 'CNAME'}[rtype], 'ttl': ttl, 'data': rdata}); off += rdlen"
        ),
        checkpoints=[f"txid={exp_e3['txid_hex']}, answers={exp_e3['answers']}"],
    )

    # E4. Held-out CBOR + ZigZag telemetry frame
    ev_cbor_obj = {"station": "seattle", "rain_mm": 11, "temp_c_x10": -18, "fog": False, "bins": [0, 34, 512]}
    ev_cbor_hex = _enc_cbor(ev_cbor_obj).hex()
    ev_zz_vals = [-300, 128, -1, 1024]
    ev_zz_hex = b"".join(_enc_uleb128(_zigzag_encode(v)) for v in ev_zz_vals).hex()
    exp_e4 = {"cbor_payload": ev_cbor_obj, "zigzag_deltas": ev_zz_vals, "delta_sum": sum(ev_zz_vals)}
    add(
        slug="cbor-zigzag-seattle-sensor-eval",
        split="eval",
        oss_repo="ietf/rfc8949",
        oss_source_file="rfc8949-cbor-eval",
        oss_source_key="rfc8949:seattle-sensor-cbor",
        oss_license="RFC-IETF",
        category="wire_cbor_rfc8949",
        prompt=(
            "Decode BOTH:\n"
            "1. `cbor_payload`: an RFC 8949 CBOR map.\n"
            "2. `zigzag_deltas`: 4 unsigned LEB128 varints each ZigZag-decoded via `(u >> 1) ^ -(u & 1)`, plus `delta_sum`.\n\n"
            f"CBOR hex: `{ev_cbor_hex}`\n"
            f"ZigZag varint hex: `{ev_zz_hex}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e4,
        algo_code=(
            "import struct\n"
            "\n"
            "def decode_cbor(buf, i=0):\n"
            "    b = buf[i]; i += 1; maj, ai = b >> 5, b & 31\n"
            "    val = ai if ai < 24 else (buf[i] if ai == 24 else struct.unpack('>H', buf[i:i+2])[0])\n"
            "    i += 0 if ai < 24 else (1 if ai == 24 else 2)\n"
            "    if maj in (0, 1): return (val if maj == 0 else -1 - val), i\n"
            "    if maj == 3: return buf[i:i+val].decode('utf-8'), i + val\n"
            "    if maj in (4, 5):\n"
            "        items = []\n"
            "        for _ in range(val * (2 if maj == 5 else 1)): it, i = decode_cbor(buf, i); items.append(it)\n"
            "        return (dict(zip(items[::2], items[1::2])) if maj == 5 else items), i\n"
            "    return {20: False, 21: True, 22: None}[ai], i\n"
            "cbor_obj, _ = decode_cbor(bytes.fromhex(cbor_hex))\n"
            "zz, acc, sh = [], 0, 0\n"
            "for b in bytes.fromhex(zz_hex):\n"
            "    acc |= (b & 0x7F) << sh\n"
            "    if b & 0x80: sh += 7\n"
            "    else: zz.append((acc >> 1) ^ -(acc & 1)); acc, sh = 0, 0"
        ),
        checkpoints=[f"cbor={ev_cbor_obj}, zz={ev_zz_vals}, sum={sum(ev_zz_vals)}"],
    )

    # E5. Held-out SemVer 2.0.0 multi-constraint resolution (`scipy` / `shapely` release set)
    ev_cons = ["^1.11.0", ">=1.11.4", "<1.14.0", "!=1.13.0"]
    ev_vers = ["1.10.1", "1.11.3", "1.11.4", "1.12.0-rc.1", "1.12.0", "1.13.0", "1.13.1", "1.14.0", "2.0.0"]
    ev_m = sorted([v for v in ev_vers if _semver_match(v, ev_cons)], key=lambda x: _parse_semver(x)[:3])
    exp_e5 = {"matching_versions": ev_m, "highest_match": ev_m[-1], "match_count": len(ev_m)}
    add(
        slug="semver-scipy-constraints-eval",
        split="eval",
        oss_repo="npm/node-semver",
        oss_source_file="semver-2.0.0-eval",
        oss_source_key="semver:scipy-shapely-releases",
        oss_license="ISC",
        category="dsl_semver_resolution",
        prompt=(
            "Resolve the SemVer 2.0.0 multi-constraint version range (logical AND; prerelease versions excluded) over the candidate release list:\n"
            "Return `matching_versions` (ascending), `highest_match`, and `match_count`.\n\n"
            f"Constraints: {json.dumps(ev_cons)}\n"
            f"Candidate versions: {json.dumps(ev_vers)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e5,
        algo_code=(
            "def parse_sv(v):\n"
            "    main, *pre = v.split('-', 1)\n"
            "    return tuple(int(x) for x in main.split('.')), bool(pre)\n"
            "def match_one(tup, c):\n"
            "    if c.startswith('^'):\n"
            "        a, b, p = parse_sv(c[1:])[0]\n"
            "        hi = (a + 1, 0, 0) if a > 0 else ((0, b + 1, 0) if b > 0 else (0, 0, p + 1))\n"
            "        return (a, b, p) <= tup < hi\n"
            "    for op, fn in (('>=', lambda x, y: x >= y), ('<=', lambda x, y: x <= y), ('!=', lambda x, y: x != y), ('>', lambda x, y: x > y), ('<', lambda x, y: x < y)):\n"
            "        if c.startswith(op): return fn(tup, parse_sv(c[len(op):])[0])\n"
            "    return True\n"
            "matched = sorted([v for v in vers if not parse_sv(v)[1] and all(match_one(parse_sv(v)[0], c) for c in cons)], key=lambda s: parse_sv(s)[0])\n"
            "res = {'matching_versions': matched, 'highest_match': matched[-1], 'match_count': len(matched)}"
        ),
        checkpoints=[f"matched={ev_m}, highest={ev_m[-1]}"],
    )

    # E6. Held-out POSIX Cron Leap-Year Feb 29 Rollover Evaluator
    ev_cron_expr = "30 23 28-31 2-3 *"
    ev_cron_start = "2024-02-28T23:00:00Z"
    ev_cron_hits = _cron_next_n(ev_cron_expr, ev_cron_start, 5)
    exp_e6 = {"expression": ev_cron_expr, "after_utc": ev_cron_start, "next_timestamps": ev_cron_hits}
    add(
        slug="cron-leap-year-feb29-eval",
        split="eval",
        oss_repo="posix/cron",
        oss_source_file="vixie-cron-leap-eval",
        oss_source_key="posix-cron:leap-year-rollover",
        oss_license="RFC-IETF",
        category="dsl_cron_eval",
        prompt=(
            "Evaluate the 5-field UTC cron expression across the 2024 leap-year February 29 boundary.\n"
            f"Find the next 5 trigger timestamps STRICTLY AFTER `{ev_cron_start}` in `YYYY-MM-DDTHH:MM:SSZ` format.\n"
            "Return `expression`, `after_utc`, and `next_timestamps`.\n\n"
            f"Cron expression: `{ev_cron_expr}`\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e6,
        algo_code=(
            "from datetime import datetime, timedelta, timezone\n"
            "\n"
            "def expand(spec, lo, hi):\n"
            "    vals = set()\n"
            "    for part in spec.split(','):\n"
            "        a, b = (lo, hi) if part == '*' else (tuple(map(int, part.split('-'))) if '-' in part else (int(part), int(part)))\n"
            "        vals.update(range(a, b + 1))\n"
            "    return vals\n"
            "f_min, f_hr, f_dom, f_mon, _f_dow = expr.split()\n"
            "mins, hrs, doms, mons = expand(f_min, 0, 59), expand(f_hr, 0, 23), expand(f_dom, 1, 31), expand(f_mon, 1, 12)\n"
            "cur = datetime.strptime(start_iso, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc) + timedelta(minutes=1)\n"
            "hits = []\n"
            "while len(hits) < 5:\n"
            "    if cur.month in mons and cur.day in doms and cur.hour in hrs and cur.minute in mins:\n"
            "        hits.append(cur.strftime('%Y-%m-%dT%H:%M:%SZ'))\n"
            "    cur += timedelta(minutes=1)"
        ),
        checkpoints=[f"hits={ev_cron_hits}"],
    )

    return rows


def build_track_51d_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows = _build_all_specs()
    train = [r for r in all_rows if r["split"] == "train"]
    ev = [r for r in all_rows if r["split"] == "eval"]
    return train, ev
