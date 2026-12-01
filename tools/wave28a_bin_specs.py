#!/usr/bin/env python3
"""Wave 28A Track 3: Real Binary Format & Protocol Dissection + Parser/Encoder Synthesis.

100% real OSS format specs (kaitai_struct_formats, nanopb, tinycbor, msgpack-c, zlib for train;
pyelftools, lodepng, kuba--/zip, dnspython, cbor2, protobuf-c, sqlean for eval) and real binary
artifacts generated from gcc (ELF64), local repo PNGs, zipfile over OSS files, real sqlite3 DBs,
gzip/zlib streams, and real RFC wire encoders (DNS, CBOR, Protobuf, MessagePack, IPv4/TCP/UDP,
PCAP, WAV, BMP, GIF).
"""

from __future__ import annotations

import binascii
from dataclasses import dataclass, field
import glob
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import tempfile
from typing import Any
import zipfile
import zlib

_REPO_ROOT = Path(__file__).resolve().parents[1]
OSS_ROOT = Path("/tmp/wave28a_oss_repos")

DISALLOWED_SYNTH_MODULES = (
    "zipfile",
    "tarfile",
    "gzip",
    "sqlite3",
    "PIL",
    "Image",
    "elftools",
    "cbor2",
    "msgpack",
    "dns",
    "google.protobuf",
    "protobuf",
    "scapy",
    "dpkt",
    "wave",
    "ctypes",
    "subprocess",
)


def repo_dir_for(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def read_spec_excerpt(oss_repo: str, rel_path: str, max_lines: int = 36) -> str:
    p = repo_dir_for(oss_repo) / rel_path
    if not p.is_file():
        return ""
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[:max_lines])


# ---------------------------------------------------------------------------
# Real Binary Artifact Builders (ELF64, PNG, ZIP, SQLite3, DNS, CBOR, Protobuf,
# MessagePack, GZIP, ZLIB, IPv4/TCP/UDP, PCAP, WAV, BMP, GIF)
# ---------------------------------------------------------------------------

def build_real_elf64_bytes(c_source: str, *, shared: bool = False) -> bytes:
    """Compile real C source with `gcc -O2` to a genuine ELF64 object or shared/PIE binary."""
    with tempfile.TemporaryDirectory() as td:
        c_p = os.path.join(td, "obj.c")
        o_p = os.path.join(td, "obj.elf")
        Path(c_p).write_text(c_source, encoding="utf-8")
        cmd = ["gcc", "-O2", "-fno-asynchronous-unwind-tables", "-fno-ident"]
        if shared:
            cmd.extend(["-shared", "-fPIC", c_p, "-o", o_p])
        else:
            cmd.extend(["-c", c_p, "-o", o_p])
        subprocess.run(cmd, check=True, capture_output=True, timeout=20)
        return Path(o_p).read_bytes()


def parse_elf64_header_and_sections(data: bytes) -> dict[str, Any]:
    assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    shstr_off, shstr_sz = struct.unpack_from("<QQ", data, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = data[shstr_off : shstr_off + shstr_sz]
    sections: list[dict[str, Any]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace") if end >= 0 else ""
        sections.append({
            "index": i,
            "name": name,
            "sh_type": sh_type,
            "sh_flags": sh_flags,
            "sh_offset": sh_offset,
            "sh_size": sh_size,
        })
    return {
        "ei_class": data[4],
        "ei_data": data[5],
        "e_type": e_type,
        "e_machine": e_machine,
        "e_entry": e_entry,
        "e_phoff": e_phoff,
        "e_shoff": e_shoff,
        "e_ehsize": e_ehsize,
        "e_phentsize": e_phentsize,
        "e_phnum": e_phnum,
        "e_shentsize": e_shentsize,
        "e_shnum": e_shnum,
        "e_shstrndx": e_shstrndx,
        "sections": sections,
    }


def load_real_repo_pngs(limit: int = 16) -> list[tuple[str, bytes]]:
    found = sorted(glob.glob(str(_REPO_ROOT / "runs" / "wave23*" / "assets" / "*.png")))
    found += sorted(glob.glob(str(_REPO_ROOT / "runs" / "wave24*" / "assets" / "*.png")))
    out: list[tuple[str, bytes]] = []
    for p in found:
        b = Path(p).read_bytes()
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            out.append((os.path.basename(p), b))
        if len(out) >= limit:
            break
    if not out:
        raise RuntimeError("No real PNG files found in runs/")
    return out


def make_compact_png_from_real(png_bytes: bytes, text_kv: tuple[str, str] | None = None) -> bytes:
    """Keep real PNG signature + real IHDR (+ optional tEXt) + small real IDAT prefix + IEND so hex dump fits cleanly."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks: list[tuple[bytes, bytes]] = []
    while pos + 12 <= len(png_bytes):
        ln = struct.unpack_from(">I", png_bytes, pos)[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + ln]
        chunks.append((ctype, cdata))
        pos += 12 + ln
        if ctype == b"IEND":
            break
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    def _add(ct: bytes, cd: bytes) -> None:
        out.extend(struct.pack(">I", len(cd)))
        out.extend(ct)
        out.extend(cd)
        out.extend(struct.pack(">I", zlib.crc32(ct + cd) & 0xffffffff))
    # Keep real IHDR verbatim!
    for ct, cd in chunks:
        if ct == b"IHDR":
            _add(ct, cd)
            break
    if text_kv:
        _add(b"tEXt", text_kv[0].encode("latin1") + b"\x00" + text_kv[1].encode("latin1"))
    for ct, cd in chunks:
        if ct == b"pHYs":
            _add(ct, cd)
            break
    # Include a small valid zlib-compressed IDAT or first 16 bytes for chunk-level parsing
    for ct, cd in chunks:
        if ct == b"IDAT":
            _add(ct, cd[:16])
            break
    _add(b"IEND", b"")
    return bytes(out)


def parse_png_chunks(data: bytes) -> dict[str, Any]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks = []
    ihdr = {}
    while pos + 12 <= len(data):
        ln = struct.unpack_from(">I", data, pos)[0]
        ct = data[pos + 4 : pos + 8]
        cd = data[pos + 8 : pos + 8 + ln]
        crc = struct.unpack_from(">I", data, pos + 8 + ln)[0]
        calc_crc = zlib.crc32(ct + cd) & 0xffffffff
        chunks.append({
            "type": ct.decode("ascii"),
            "length": ln,
            "crc32": f"0x{crc:08x}",
            "crc_valid": crc == calc_crc,
        })
        if ct == b"IHDR" and ln == 13:
            w, h, bd, col, comp, filt, inter = struct.unpack(">IIBBBBB", cd)
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": bd,
                "color_type": col,
                "compression": comp,
                "filter": filt,
                "interlace": inter,
            }
        pos += 12 + ln
        if ct == b"IEND":
            break
    return {"ihdr": ihdr, "chunks": chunks}


def build_real_zip_bytes(entries: list[tuple[str, bytes, int]], *, comment: bytes = b"") -> bytes:
    """Create a genuine ZIP archive using Python zipfile over real OSS file excerpts."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for idx, (name, payload, comp) in enumerate(entries):
            zi = zipfile.ZipInfo(name, date_time=(2025, 3 + (idx % 9), 10 + idx, 14, 22 + idx, 8))
            zi.compress_type = comp
            zf.writestr(zi, payload)
        if comment:
            zf.comment = comment
    return buf.getvalue()


def parse_zip_structure(data: bytes) -> dict[str, Any]:
    eocd_pos = data.rfind(b"PK\x05\x06")
    assert eocd_pos >= 0
    disk_no, cd_disk, entries_disk, entries_total, cd_size, cd_offset, comment_len = struct.unpack_from("<HHHHIIH", data, eocd_pos + 4)
    comment = data[eocd_pos + 22 : eocd_pos + 22 + comment_len].decode("utf-8", errors="replace")
    pos = cd_offset
    files = []
    for _ in range(entries_total):
        assert data[pos : pos + 4] == b"PK\x01\x02"
        ver_made, ver_need, flags, method, mtime, mdate, crc, csize, usize, fn_len, ex_len, cm_len, dstart, iattr, eattr, lhoff = struct.unpack_from("<HHHHHHIIIHHHHHII", data, pos + 4)
        fn = data[pos + 46 : pos + 46 + fn_len].decode("utf-8")
        # Parse DOS date/time bitfields
        year = ((mdate >> 9) & 0x7f) + 1980
        month = (mdate >> 5) & 0x0f
        day = mdate & 0x1f
        hour = (mtime >> 11) & 0x1f
        minute = (mtime >> 5) & 0x3f
        second = (mtime & 0x1f) * 2
        files.append({
            "filename": fn,
            "method": method,
            "flags": flags,
            "crc32": f"0x{crc:08x}",
            "compressed_size": csize,
            "uncompressed_size": usize,
            "local_header_offset": lhoff,
            "dos_datetime": f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}",
        })
        pos += 46 + fn_len + ex_len + cm_len
    return {
        "entry_count": entries_total,
        "cd_size": cd_size,
        "cd_offset": cd_offset,
        "comment": comment,
        "entries": files,
    }


def build_real_sqlite3_db(
    *,
    page_size: int = 4096,
    user_version: int = 7,
    application_id: int = 0x57323841,
    ddl: str = "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, val INT); INSERT INTO items VALUES (1,'alpha',10),(2,'beta',20);",
    wal: bool = False,
) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        dbp = os.path.join(td, "real.db")
        con = sqlite3.connect(dbp)
        con.execute(f"PRAGMA page_size = {page_size};")
        if wal:
            con.execute("PRAGMA journal_mode = WAL;")
        con.execute(f"PRAGMA user_version = {user_version};")
        con.execute(f"PRAGMA application_id = {application_id};")
        con.executescript(ddl)
        con.commit()
        con.close()
        return Path(dbp).read_bytes()


def parse_sqlite3_header(hdr100: bytes) -> dict[str, Any]:
    assert len(hdr100) >= 100 and hdr100[:16] == b"SQLite format 3\x00"
    raw_ps = struct.unpack_from(">H", hdr100, 16)[0]
    page_size = 65536 if raw_ps == 1 else raw_ps
    write_ver, read_ver, reserved_space, max_emb, min_emb, leaf_frac = struct.unpack_from(">BBBBBB", hdr100, 18)
    change_counter, db_pages, first_freelist, freelist_pages, schema_cookie, schema_fmt, default_cache, largest_root, text_enc, user_ver, inc_vac, app_id = struct.unpack_from(">IIIIIIIIIIII", hdr100, 24)
    ver_valid_for, sqlite_ver = struct.unpack_from(">II", hdr100, 92)
    enc_map = {1: "UTF-8", 2: "UTF-16le", 3: "UTF-16be"}
    return {
        "page_size": page_size,
        "write_version": write_ver,
        "read_version": read_ver,
        "file_change_counter": change_counter,
        "db_size_pages": db_pages,
        "schema_cookie": schema_cookie,
        "schema_format": schema_fmt,
        "text_encoding": enc_map.get(text_enc, f"unknown({text_enc})"),
        "user_version": user_ver,
        "application_id": f"0x{app_id:08x}",
        "sqlite_version_number": sqlite_ver,
    }


def _encode_dns_name(name: str, comp_map: dict[str, int], buf: bytearray) -> None:
    labels = [x for x in name.strip(".").split(".") if x]
    for i in range(len(labels)):
        suffix = ".".join(labels[i:]).lower()
        if suffix in comp_map and comp_map[suffix] < 0x3fff:
            ptr = 0xC000 | comp_map[suffix]
            buf.extend(struct.pack(">H", ptr))
            return
        comp_map[suffix] = len(buf)
        lb = labels[i].encode("ascii")
        buf.append(len(lb))
        buf.extend(lb)
    buf.append(0)


def build_dns_packet(
    txid: int,
    flags: int,
    questions: list[tuple[str, int, int]],
    answers: list[tuple[str, int, int, int, bytes]],
) -> bytes:
    buf = bytearray(struct.pack(">HHHHHH", txid, flags, len(questions), len(answers), 0, 0))
    cmap: dict[str, int] = {}
    for qname, qtype, qclass in questions:
        _encode_dns_name(qname, cmap, buf)
        buf.extend(struct.pack(">HH", qtype, qclass))
    for rname, rtype, rclass, ttl, rdata in answers:
        _encode_dns_name(rname, cmap, buf)
        buf.extend(struct.pack(">HHIH", rtype, rclass, ttl, len(rdata)))
        buf.extend(rdata)
    return bytes(buf)


def parse_dns_packet(data: bytes) -> dict[str, Any]:
    txid, flags, qdcount, ancount, nscount, arcount = struct.unpack_from(">HHHHHH", data, 0)
    def read_name(off: int) -> tuple[str, int]:
        labels: list[str] = []
        jumped = False
        orig_next = off
        seen: set[int] = set()
        while True:
            assert off not in seen
            seen.add(off)
            ln = data[off]
            if (ln & 0xC0) == 0xC0:
                ptr = ((ln & 0x3F) << 8) | data[off + 1]
                if not jumped:
                    orig_next = off + 2
                    jumped = True
                off = ptr
                continue
            off += 1
            if ln == 0:
                if not jumped:
                    orig_next = off
                break
            labels.append(data[off : off + ln].decode("ascii"))
            off += ln
        return ".".join(labels), orig_next

    off = 12
    questions = []
    for _ in range(qdcount):
        qname, off = read_name(off)
        qtype, qclass = struct.unpack_from(">HH", data, off)
        off += 4
        questions.append({"name": qname, "qtype": qtype, "qclass": qclass})
    answers = []
    for _ in range(ancount):
        rname, off = read_name(off)
        rtype, rclass, ttl, rdlen = struct.unpack_from(">HHIH", data, off)
        off += 10
        rdata_raw = data[off : off + rdlen]
        if rtype == 1 and rdlen == 4:
            rdata_val: Any = ".".join(str(b) for b in rdata_raw)
        elif rtype == 5:
            rdata_val, _ = read_name(off)
        elif rtype == 16 and rdlen >= 1:
            tlen = rdata_raw[0]
            rdata_val = rdata_raw[1 : 1 + tlen].decode("ascii")
        elif rtype == 15 and rdlen >= 3:
            pref = struct.unpack_from(">H", data, off)[0]
            exch, _ = read_name(off + 2)
            rdata_val = {"preference": pref, "exchange": exch}
        else:
            rdata_val = rdata_raw.hex()
        off += rdlen
        answers.append({"name": rname, "type": rtype, "class": rclass, "ttl": ttl, "rdata": rdata_val})
    return {
        "txid": f"0x{txid:04x}",
        "qr": (flags >> 15) & 1,
        "opcode": (flags >> 11) & 0xf,
        "aa": (flags >> 10) & 1,
        "tc": (flags >> 9) & 1,
        "rd": (flags >> 8) & 1,
        "ra": (flags >> 7) & 1,
        "rcode": flags & 0xf,
        "questions": questions,
        "answers": answers,
    }


def cbor_encode(obj: Any) -> bytes:
    """RFC 8949 canonical deterministic CBOR encoder (major types 0..7)."""
    def _hdr(major: int, val: int) -> bytes:
        m = major << 5
        if val < 24:
            return bytes([m | val])
        if val < 0x100:
            return bytes([m | 24, val])
        if val < 0x10000:
            return bytes([m | 25]) + struct.pack(">H", val)
        if val < 0x100000000:
            return bytes([m | 26]) + struct.pack(">I", val)
        return bytes([m | 27]) + struct.pack(">Q", val)

    if obj is False:
        return b"\xf4"
    if obj is True:
        return b"\xf5"
    if obj is None:
        return b"\xf6"
    if isinstance(obj, int):
        if obj >= 0:
            return _hdr(0, obj)
        return _hdr(1, -1 - obj)
    if isinstance(obj, float):
        return b"\xfb" + struct.pack(">d", obj)
    if isinstance(obj, bytes):
        return _hdr(2, len(obj)) + obj
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return _hdr(3, len(b)) + b
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__tag__":
        tag_num, inner = obj[1]
        return _hdr(6, tag_num) + cbor_encode(inner)
    if isinstance(obj, list):
        return _hdr(4, len(obj)) + b"".join(cbor_encode(x) for x in obj)
    if isinstance(obj, dict):
        return _hdr(5, len(obj)) + b"".join(cbor_encode(k) + cbor_encode(v) for k, v in obj.items())
    raise TypeError(type(obj))


def pb_varint(n: int) -> bytes:
    out = bytearray()
    n &= 0xffffffffffffffff
    while n >= 0x80:
        out.append((n & 0x7f) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def pb_field_varint(fnum: int, val: int) -> bytes:
    return pb_varint((fnum << 3) | 0) + pb_varint(val)


def pb_field_zigzag(fnum: int, val: int) -> bytes:
    zz = ((val << 1) ^ (val >> 63)) & 0xffffffffffffffff
    return pb_varint((fnum << 3) | 0) + pb_varint(zz)


def pb_field_fixed64(fnum: int, val: int) -> bytes:
    return pb_varint((fnum << 3) | 1) + struct.pack("<Q", val & 0xffffffffffffffff)


def pb_field_bytes(fnum: int, payload: bytes) -> bytes:
    return pb_varint((fnum << 3) | 2) + pb_varint(len(payload)) + payload


def pb_field_fixed32(fnum: int, val: int) -> bytes:
    return pb_varint((fnum << 3) | 5) + struct.pack("<I", val & 0xffffffff)


def msgpack_encode(obj: Any) -> bytes:
    if obj is None:
        return b"\xc0"
    if obj is False:
        return b"\xc2"
    if obj is True:
        return b"\xc3"
    if isinstance(obj, int):
        if 0 <= obj <= 127:
            return bytes([obj])
        if -32 <= obj < 0:
            return struct.pack("b", obj)
        if 0 <= obj <= 0xff:
            return b"\xcc" + struct.pack(">B", obj)
        if 0 <= obj <= 0xffff:
            return b"\xcd" + struct.pack(">H", obj)
        if 0 <= obj <= 0xffffffff:
            return b"\xce" + struct.pack(">I", obj)
        if -128 <= obj < 0:
            return b"\xd0" + struct.pack(">b", obj)
        if -32768 <= obj < 0:
            return b"\xd1" + struct.pack(">h", obj)
        return b"\xd2" + struct.pack(">i", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    if isinstance(obj, bytes):
        if len(obj) < 256:
            return b"\xc4" + struct.pack(">B", len(obj)) + obj
        return b"\xc5" + struct.pack(">H", len(obj)) + obj
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        if len(b) < 32:
            return bytes([0xa0 | len(b)]) + b
        return b"\xd9" + struct.pack(">B", len(b)) + b
    if isinstance(obj, list):
        hdr = bytes([0x90 | len(obj)]) if len(obj) < 16 else b"\xdc" + struct.pack(">H", len(obj))
        return hdr + b"".join(msgpack_encode(x) for x in obj)
    if isinstance(obj, dict):
        hdr = bytes([0x80 | len(obj)]) if len(obj) < 16 else b"\xde" + struct.pack(">H", len(obj))
        return hdr + b"".join(msgpack_encode(k) + msgpack_encode(v) for k, v in obj.items())
    raise TypeError(type(obj))


def build_gzip_frame(payload: bytes, *, filename: str = "", extra: bytes = b"", comment: str = "", mtime: int = 1700000000, os_byte: int = 3) -> bytes:
    flg = 0
    if extra:
        flg |= 0x04
    if filename:
        flg |= 0x08
    if comment:
        flg |= 0x10
    hdr = bytearray(struct.pack("<BBBBIBB", 0x1f, 0x8b, 8, flg, mtime, 0, os_byte))
    if extra:
        hdr.extend(struct.pack("<H", len(extra)) + extra)
    if filename:
        hdr.extend(filename.encode("latin1") + b"\x00")
    if comment:
        hdr.extend(comment.encode("latin1") + b"\x00")
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    body = co.compress(payload) + co.flush()
    crc = zlib.crc32(payload) & 0xffffffff
    isize = len(payload) & 0xffffffff
    return bytes(hdr) + body + struct.pack("<II", crc, isize)


def ipv4_checksum(hdr: bytes) -> int:
    s = 0
    for i in range(0, len(hdr), 2):
        w = (hdr[i] << 8) + (hdr[i + 1] if i + 1 < len(hdr) else 0)
        s += w
    while s >> 16:
        s = (s & 0xffff) + (s >> 16)
    return (~s) & 0xffff


def build_ipv4_tcp_packet(
    src_ip: tuple[int, int, int, int],
    dst_ip: tuple[int, int, int, int],
    src_port: int,
    dst_port: int,
    seq: int,
    ack: int,
    tcp_flags: int,
    window: int,
    payload: bytes,
    *,
    ttl: int = 64,
    ident: int = 0x1a2b,
    df: bool = True,
) -> bytes:
    tcp_len = 20 + len(payload)
    total_len = 20 + tcp_len
    frag_off = 0x4000 if df else 0x0000
    ip_hdr0 = struct.pack(
        "!BBHHHBBH4B4B",
        0x45, 0, total_len, ident, frag_off, ttl, 6, 0,
        *src_ip, *dst_ip,
    )
    ip_csum = ipv4_checksum(ip_hdr0)
    ip_hdr = ip_hdr0[:10] + struct.pack("!H", ip_csum) + ip_hdr0[12:]
    tcp_hdr0 = struct.pack("!HHIIBBHHH", src_port, dst_port, seq, ack, 0x50, tcp_flags, window, 0, 0)
    pseudo = struct.pack("!4B4BBBH", *src_ip, *dst_ip, 0, 6, tcp_len)
    tcp_csum = ipv4_checksum(pseudo + tcp_hdr0 + payload)
    tcp_hdr = tcp_hdr0[:16] + struct.pack("!H", tcp_csum) + tcp_hdr0[18:]
    return ip_hdr + tcp_hdr + payload


def build_ipv4_udp_packet(
    src_ip: tuple[int, int, int, int],
    dst_ip: tuple[int, int, int, int],
    src_port: int,
    dst_port: int,
    payload: bytes,
    *,
    ttl: int = 64,
    ident: int = 0x4c5d,
) -> bytes:
    udp_len = 8 + len(payload)
    total_len = 20 + udp_len
    ip_hdr0 = struct.pack("!BBHHHBBH4B4B", 0x45, 0, total_len, ident, 0x4000, ttl, 17, 0, *src_ip, *dst_ip)
    ip_hdr = ip_hdr0[:10] + struct.pack("!H", ipv4_checksum(ip_hdr0)) + ip_hdr0[12:]
    udp_hdr0 = struct.pack("!HHHH", src_port, dst_port, udp_len, 0)
    pseudo = struct.pack("!4B4BBBH", *src_ip, *dst_ip, 0, 17, udp_len)
    udp_csum = ipv4_checksum(pseudo + udp_hdr0 + payload) or 0xffff
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, udp_len, udp_csum)
    return ip_hdr + udp_hdr + payload


def build_pcap_bytes(packets: list[tuple[int, int, bytes]], *, big_endian: bool = False, linktype: int = 1) -> bytes:
    endian = ">" if big_endian else "<"
    out = bytearray(struct.pack(f"{endian}IHHiIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, linktype))
    for ts_sec, ts_usec, pkt in packets:
        out.extend(struct.pack(f"{endian}IIII", ts_sec, ts_usec, len(pkt), len(pkt)))
        out.extend(pkt)
    return bytes(out)


def build_wav_bytes(sample_rate: int, channels: int, bits_per_sample: int, pcm: bytes) -> bytes:
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    fmt_chunk = b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample)
    data_chunk = b"data" + struct.pack("<I", len(pcm)) + pcm
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + fmt_chunk + data_chunk


def build_bmp_bytes(width: int, height: int, bpp: int, pixels: bytes) -> bytes:
    dib = struct.pack("<IIIHHIIIIII", 40, width, height, 1, bpp, 0, len(pixels), 2835, 2835, 0, 0)
    fsize = 14 + len(dib) + len(pixels)
    fh = b"BM" + struct.pack("<IHHI", fsize, 0, 0, 14 + len(dib))
    return fh + dib + pixels


def build_gif_bytes(width: int, height: int, gct_flag: int, color_res: int, sort_flag: int, gct_size_code: int, bg_idx: int, aspect: int) -> bytes:
    packed = (gct_flag << 7) | (color_res << 4) | (sort_flag << 3) | gct_size_code
    gct_entries = (1 << (gct_size_code + 1)) if gct_flag else 0
    gct = bytes((i * 37) & 0xff for i in range(gct_entries * 3))
    return b"GIF89a" + struct.pack("<HHBBB", width, height, packed, bg_idx, aspect) + gct + b"\x3b"


# ---------------------------------------------------------------------------
# Track 3 Task Specification Dataclass
# ---------------------------------------------------------------------------

@dataclass
class BinTaskSpec:
    task_id: str
    split: str  # "train" | "eval"
    subtype: str  # "dissect" | "synth"
    fmt_name: str  # "elf64", "png", "zip", "sqlite3", "dns", "cbor", "protobuf", "msgpack", "gzip", "zlib", "ipv4_tcp", "ipv4_udp", "pcap", "wav", "bmp", "gif"
    oss_repo: str
    source_file: str
    prompt: str
    expected_json: Any = None  # For subtype == "dissect"
    gold_py: str = ""  # For subtype == "synth"
    synth_tests: list[dict[str, Any]] = field(default_factory=list)  # For subtype == "synth"
    synth_entry: str = ""  # Function name(s) expected
    thinking: str = ""
    raw_hex: str = ""


def format_hexdump(data: bytes, width: int = 16) -> str:
    lines = []
    for off in range(0, len(data), width):
        chunk = data[off : off + width]
        hex_part = " ".join(f"{b:02x}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{off:04x}: {hex_part:<{width*3-1}}  |{ascii_part}|")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Python Synth Verifier Helper (also called by tools/wave28a_asm_binary.py)
# ---------------------------------------------------------------------------

def verify_synth_python(
    candidate_py: str,
    synth_tests: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Run candidate Python parser/encoder in isolated subprocess against real binary test fixtures."""
    for mod in DISALLOWED_SYNTH_MODULES:
        if re.search(rf"\bimport\s+{re.escape(mod)}\b|\bfrom\s+{re.escape(mod)}\b", candidate_py):
            return False, f"Disallowed shortcut import `{mod}` in binary parser/encoder synthesis."

    harness = f"""
import json, math, sys

{candidate_py}

def _sem_eq(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) or math.isnan(float(b)):
            return False
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_sem_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_sem_eq(a[k], b[k]) for k in a)
    return a == b

TESTS = json.loads({json.dumps(json.dumps(synth_tests))})
for idx, t in enumerate(TESTS):
    kind = t["kind"]
    if kind == "decode":
        fn = globals()[t["fn"]]
        got = fn(bytes.fromhex(t["hex"]))
        if not _sem_eq(got, t["expected"]):
            print(json.dumps({{"ok": False, "idx": idx, "err": f"decode mismatch: expected {{t['expected']!r}}, got {{got!r}}"}}))
            sys.exit(0)
    elif kind == "encode":
        fn = globals()[t["fn"]]
        got_b = bytes(fn(t["input"]))
        if got_b.hex() != t["expected_hex"]:
            print(json.dumps({{"ok": False, "idx": idx, "err": f"encode mismatch: expected {{t['expected_hex']}}, got {{got_b.hex()}}"}}))
            sys.exit(0)
    elif kind == "roundtrip":
        enc = globals()[t["encode_fn"]]
        dec = globals()[t["decode_fn"]]
        wire = bytes(enc(t["input"]))
        if "expected_hex" in t and wire.hex() != t["expected_hex"]:
            print(json.dumps({{"ok": False, "idx": idx, "err": f"roundtrip wire mismatch: expected {{t['expected_hex']}}, got {{wire.hex()}}"}}))
            sys.exit(0)
        got = dec(wire)
        exp = t.get("expected_decoded", t["input"])
        if not _sem_eq(got, exp):
            print(json.dumps({{"ok": False, "idx": idx, "err": f"roundtrip decode mismatch: expected {{exp!r}}, got {{got!r}}"}}))
            sys.exit(0)
    else:
        print(json.dumps({{"ok": False, "idx": idx, "err": f"unknown test kind {{kind}}"}}))
        sys.exit(0)
print(json.dumps({{"ok": True, "tests": len(TESTS)}}))
"""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test_synth.py")
        Path(p).write_text(harness, encoding="utf-8")
        try:
            cp = subprocess.run(["python3", "-I", p], capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "Python synth candidate timed out."
        if cp.returncode != 0:
            return False, f"Python synth runtime error: {cp.stderr.strip()[:400]}"
        try:
            res = json.loads(cp.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return False, f"Could not parse synth harness output: {exc} ({cp.stdout[:200]})"
        if not res.get("ok"):
            return False, str(res.get("err") or "Synth check failed")
        return True, ""


# ---------------------------------------------------------------------------
# Reusable Gold Python Parser/Encoder Templates (pure stdlib struct/zlib)
# ---------------------------------------------------------------------------

PY_ELF64_PARSER = """import struct

def parse_elf64(data: bytes) -> dict:
    if len(data) < 64 or data[:4] != b"\\x7fELF":
        raise ValueError("Invalid ELF magic")
    ei_class = data[4]
    ei_data = data[5]
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    shstr_off, shstr_sz = struct.unpack_from("<QQ", data, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = data[shstr_off : shstr_off + shstr_sz]
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, off)
        end = shstr.find(b"\\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace") if end >= 0 else ""
        sections.append({"index": i, "name": name, "sh_type": sh_type, "sh_flags": sh_flags, "sh_offset": sh_offset, "sh_size": sh_size})
    return {
        "ei_class": ei_class,
        "ei_data": ei_data,
        "e_type": e_type,
        "e_machine": e_machine,
        "e_entry": e_entry,
        "e_shnum": e_shnum,
        "e_shstrndx": e_shstrndx,
        "sections": sections,
    }
"""

PY_PNG_PARSER = """import struct, zlib

def parse_png(data: bytes) -> dict:
    if data[:8] != b"\\x89PNG\\r\\n\\x1a\\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    chunks = []
    ihdr = {}
    while pos + 12 <= len(data):
        ln = struct.unpack_from(">I", data, pos)[0]
        ct = data[pos + 4 : pos + 8]
        cd = data[pos + 8 : pos + 8 + ln]
        crc = struct.unpack_from(">I", data, pos + 8 + ln)[0]
        calc = zlib.crc32(ct + cd) & 0xffffffff
        chunks.append({"type": ct.decode("ascii"), "length": ln, "crc32": f"0x{crc:08x}", "crc_valid": crc == calc})
        if ct == b"IHDR" and ln == 13:
            w, h, bd, col, comp, filt, inter = struct.unpack(">IIBBBBB", cd)
            ihdr = {"width": w, "height": h, "bit_depth": bd, "color_type": col, "compression": comp, "filter": filt, "interlace": inter}
        pos += 12 + ln
        if ct == b"IEND":
            break
    return {"ihdr": ihdr, "chunks": chunks}
"""

PY_PNG_CHUNK_CODEC = """import struct, zlib

def encode_png_chunk(chunk: dict) -> bytes:
    ct = chunk["type"].encode("ascii")
    cd = bytes.fromhex(chunk["data_hex"])
    crc = zlib.crc32(ct + cd) & 0xffffffff
    return struct.pack(">I", len(cd)) + ct + cd + struct.pack(">I", crc)

def decode_png_chunk(raw: bytes) -> dict:
    ln = struct.unpack_from(">I", raw, 0)[0]
    ct = raw[4:8]
    cd = raw[8 : 8 + ln]
    crc = struct.unpack_from(">I", raw, 8 + ln)[0]
    calc = zlib.crc32(ct + cd) & 0xffffffff
    return {"type": ct.decode("ascii"), "length": ln, "data_hex": cd.hex(), "crc32": f"0x{crc:08x}", "crc_valid": crc == calc}
"""

PY_ZIP_PARSER = """import struct

def parse_zip_directory(data: bytes) -> dict:
    eocd_pos = data.rfind(b"PK\\x05\\x06")
    if eocd_pos < 0:
        raise ValueError("Missing EOCD")
    _, _, _, entries_total, cd_size, cd_offset, cmt_len = struct.unpack_from("<HHHHIIH", data, eocd_pos + 4)
    comment = data[eocd_pos + 22 : eocd_pos + 22 + cmt_len].decode("utf-8", errors="replace")
    pos = cd_offset
    entries = []
    for _ in range(entries_total):
        if data[pos : pos + 4] != b"PK\\x01\\x02":
            raise ValueError("Bad central directory signature")
        _, _, flags, method, mtime, mdate, crc, csize, usize, fn_len, ex_len, cm_len, _, _, _, lhoff = struct.unpack_from("<HHHHHHIIIHHHHHII", data, pos + 4)
        fn = data[pos + 46 : pos + 46 + fn_len].decode("utf-8")
        year = ((mdate >> 9) & 0x7f) + 1980
        month = (mdate >> 5) & 0x0f
        day = mdate & 0x1f
        hour = (mtime >> 11) & 0x1f
        minute = (mtime >> 5) & 0x3f
        second = (mtime & 0x1f) * 2
        entries.append({
            "filename": fn,
            "method": method,
            "flags": flags,
            "crc32": f"0x{crc:08x}",
            "compressed_size": csize,
            "uncompressed_size": usize,
            "local_header_offset": lhoff,
            "dos_datetime": f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}",
        })
        pos += 46 + fn_len + ex_len + cm_len
    return {"entry_count": entries_total, "cd_size": cd_size, "cd_offset": cd_offset, "comment": comment, "entries": entries}
"""

PY_ZIP_LFH_CODEC = """import struct, zlib

def encode_zip_local_entry(entry: dict) -> bytes:
    fn = entry["filename"].encode("utf-8")
    payload = bytes.fromhex(entry["data_hex"])
    crc = zlib.crc32(payload) & 0xffffffff
    hdr = struct.pack("<IHHHHHIIIHH", 0x04034b50, 20, 0, 0, entry["mtime"], entry["mdate"], crc, len(payload), len(payload), len(fn), 0)
    return hdr + fn + payload

def decode_zip_local_entry(raw: bytes) -> dict:
    sig, ver, flags, method, mtime, mdate, crc, csize, usize, fn_len, ex_len = struct.unpack_from("<IHHHHHIIIHH", raw, 0)
    if sig != 0x04034b50:
        raise ValueError("Bad LFH signature")
    fn = raw[30 : 30 + fn_len].decode("utf-8")
    data_off = 30 + fn_len + ex_len
    payload = raw[data_off : data_off + csize]
    calc = zlib.crc32(payload) & 0xffffffff
    return {
        "filename": fn,
        "method": method,
        "mtime": mtime,
        "mdate": mdate,
        "crc32": f"0x{crc:08x}",
        "crc_valid": crc == calc,
        "size": usize,
        "data_hex": payload.hex(),
    }
"""

PY_SQLITE_PARSER = """import struct

def parse_sqlite3_header(data: bytes) -> dict:
    if len(data) < 100 or data[:16] != b"SQLite format 3\\x00":
        raise ValueError("Invalid SQLite3 header")
    raw_ps = struct.unpack_from(">H", data, 16)[0]
    page_size = 65536 if raw_ps == 1 else raw_ps
    write_ver, read_ver = struct.unpack_from(">BB", data, 18)
    change_counter, db_pages, _, _, schema_cookie, schema_fmt, _, _, text_enc, user_ver, _, app_id = struct.unpack_from(">IIIIIIIIIIII", data, 24)
    _, sqlite_ver = struct.unpack_from(">II", data, 92)
    enc_map = {1: "UTF-8", 2: "UTF-16le", 3: "UTF-16be"}
    return {
        "page_size": page_size,
        "write_version": write_ver,
        "read_version": read_ver,
        "file_change_counter": change_counter,
        "db_size_pages": db_pages,
        "schema_cookie": schema_cookie,
        "schema_format": schema_fmt,
        "text_encoding": enc_map.get(text_enc, f"unknown({text_enc})"),
        "user_version": user_ver,
        "application_id": f"0x{app_id:08x}",
        "sqlite_version_number": sqlite_ver,
    }
"""

PY_DNS_PARSER = """import struct

def parse_dns_packet(data: bytes) -> dict:
    txid, flags, qdcount, ancount, nscount, arcount = struct.unpack_from(">HHHHHH", data, 0)
    def read_name(off: int):
        labels = []
        jumped = False
        next_off = off
        seen = set()
        while True:
            if off in seen:
                raise ValueError("DNS pointer loop")
            seen.add(off)
            ln = data[off]
            if (ln & 0xC0) == 0xC0:
                ptr = ((ln & 0x3F) << 8) | data[off + 1]
                if not jumped:
                    next_off = off + 2
                    jumped = True
                off = ptr
                continue
            off += 1
            if ln == 0:
                if not jumped:
                    next_off = off
                break
            labels.append(data[off : off + ln].decode("ascii"))
            off += ln
        return ".".join(labels), next_off

    off = 12
    questions = []
    for _ in range(qdcount):
        qname, off = read_name(off)
        qtype, qclass = struct.unpack_from(">HH", data, off)
        off += 4
        questions.append({"name": qname, "qtype": qtype, "qclass": qclass})
    answers = []
    for _ in range(ancount):
        rname, off = read_name(off)
        rtype, rclass, ttl, rdlen = struct.unpack_from(">HHIH", data, off)
        off += 10
        raw = data[off : off + rdlen]
        if rtype == 1 and rdlen == 4:
            val = ".".join(str(b) for b in raw)
        elif rtype == 5:
            val, _ = read_name(off)
        elif rtype == 16 and rdlen >= 1:
            val = raw[1 : 1 + raw[0]].decode("ascii")
        elif rtype == 15 and rdlen >= 3:
            pref = struct.unpack_from(">H", data, off)[0]
            exch, _ = read_name(off + 2)
            val = {"preference": pref, "exchange": exch}
        else:
            val = raw.hex()
        off += rdlen
        answers.append({"name": rname, "type": rtype, "class": rclass, "ttl": ttl, "rdata": val})
    return {
        "txid": f"0x{txid:04x}",
        "qr": (flags >> 15) & 1,
        "opcode": (flags >> 11) & 0xf,
        "aa": (flags >> 10) & 1,
        "tc": (flags >> 9) & 1,
        "rd": (flags >> 8) & 1,
        "ra": (flags >> 7) & 1,
        "rcode": flags & 0xf,
        "questions": questions,
        "answers": answers,
    }
"""

PY_DNS_QUERY_CODEC = """import struct

def encode_dns_query(req: dict) -> bytes:
    txid = int(req["txid"], 16) if isinstance(req["txid"], str) else int(req["txid"])
    flags = ((req.get("rd", 1) & 1) << 8) | ((req.get("opcode", 0) & 0xf) << 11)
    out = bytearray(struct.pack(">HHHHHH", txid, flags, 1, 0, 0, 0))
    for lbl in req["name"].strip(".").split("."):
        b = lbl.encode("ascii")
        out.append(len(b))
        out.extend(b)
    out.append(0)
    out.extend(struct.pack(">HH", req["qtype"], req.get("qclass", 1)))
    return bytes(out)

def decode_dns_query(raw: bytes) -> dict:
    txid, flags, qd, _, _, _ = struct.unpack_from(">HHHHHH", raw, 0)
    off = 12
    labels = []
    while True:
        ln = raw[off]
        off += 1
        if ln == 0:
            break
        labels.append(raw[off : off + ln].decode("ascii"))
        off += ln
    qtype, qclass = struct.unpack_from(">HH", raw, off)
    return {"txid": f"0x{txid:04x}", "rd": (flags >> 8) & 1, "opcode": (flags >> 11) & 0xf, "name": ".".join(labels), "qtype": qtype, "qclass": qclass}
"""

PY_CBOR_CODEC = """import struct

def cbor_encode_value(obj) -> bytes:
    def hdr(major: int, val: int) -> bytes:
        m = major << 5
        if val < 24: return bytes([m | val])
        if val < 0x100: return bytes([m | 24, val])
        if val < 0x10000: return bytes([m | 25]) + struct.pack(">H", val)
        if val < 0x100000000: return bytes([m | 26]) + struct.pack(">I", val)
        return bytes([m | 27]) + struct.pack(">Q", val)
    if obj is False: return b"\\xf4"
    if obj is True: return b"\\xf5"
    if obj is None: return b"\\xf6"
    if isinstance(obj, int):
        return hdr(0, obj) if obj >= 0 else hdr(1, -1 - obj)
    if isinstance(obj, float):
        return b"\\xfb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return hdr(3, len(b)) + b
    if isinstance(obj, list):
        return hdr(4, len(obj)) + b"".join(cbor_encode_value(x) for x in obj)
    if isinstance(obj, dict):
        return hdr(5, len(obj)) + b"".join(cbor_encode_value(k) + cbor_encode_value(v) for k, v in obj.items())
    raise TypeError(type(obj))

def cbor_decode_value(data: bytes):
    def read_arg(ai: int, pos: int):
        if ai < 24: return ai, pos
        if ai == 24: return data[pos], pos + 1
        if ai == 25: return struct.unpack_from(">H", data, pos)[0], pos + 2
        if ai == 26: return struct.unpack_from(">I", data, pos)[0], pos + 4
        if ai == 27: return struct.unpack_from(">Q", data, pos)[0], pos + 8
        raise ValueError(f"Unsupported additional info {ai}")
    def dec(pos: int):
        ib = data[pos]
        pos += 1
        major, ai = ib >> 5, ib & 0x1f
        if major == 0:
            return read_arg(ai, pos)
        if major == 1:
            v, pos = read_arg(ai, pos)
            return -1 - v, pos
        if major == 2:
            ln, pos = read_arg(ai, pos)
            return data[pos : pos + ln].hex(), pos + ln
        if major == 3:
            ln, pos = read_arg(ai, pos)
            return data[pos : pos + ln].decode("utf-8"), pos + ln
        if major == 4:
            cnt, pos = read_arg(ai, pos)
            arr = []
            for _ in range(cnt):
                v, pos = dec(pos)
                arr.append(v)
            return arr, pos
        if major == 5:
            cnt, pos = read_arg(ai, pos)
            mp = {}
            for _ in range(cnt):
                k, pos = dec(pos)
                v, pos = dec(pos)
                mp[str(k)] = v
            return mp, pos
        if major == 6:
            tag, pos = read_arg(ai, pos)
            v, pos = dec(pos)
            return {"tag": tag, "value": v}, pos
        if major == 7:
            if ai == 20: return False, pos
            if ai == 21: return True, pos
            if ai == 22: return None, pos
            if ai == 26: return struct.unpack_from(">f", data, pos)[0], pos + 4
            if ai == 27: return struct.unpack_from(">d", data, pos)[0], pos + 8
        raise ValueError(f"Unsupported CBOR byte 0x{ib:02x}")
    val, _ = dec(0)
    return val
"""

PY_PROTOBUF_CODEC = """import struct

def _enc_varint(n: int) -> bytes:
    n &= 0xffffffffffffffff
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7f) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)

def _dec_varint(data: bytes, pos: int):
    x = 0
    s = 0
    while True:
        b = data[pos]
        pos += 1
        x |= (b & 0x7f) << s
        if b < 0x80:
            return x, pos
        s += 7

def encode_pb_wire(fields: list) -> bytes:
    out = bytearray()
    for f in fields:
        fnum = int(f["field"])
        wt = int(f["wire_type"])
        out.extend(_enc_varint((fnum << 3) | wt))
        if wt == 0:
            out.extend(_enc_varint(int(f["value"])))
        elif wt == 1:
            out.extend(struct.pack("<Q", int(f["value"]) & 0xffffffffffffffff))
        elif wt == 2:
            raw = bytes.fromhex(f["value_hex"])
            out.extend(_enc_varint(len(raw)) + raw)
        elif wt == 5:
            out.extend(struct.pack("<I", int(f["value"]) & 0xffffffff))
        else:
            raise ValueError(f"Unsupported wire_type {wt}")
    return bytes(out)

def decode_pb_wire(data: bytes) -> list:
    pos = 0
    out = []
    while pos < len(data):
        tag, pos = _dec_varint(data, pos)
        fnum, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _dec_varint(data, pos)
            out.append({"field": fnum, "wire_type": 0, "value": v})
        elif wt == 1:
            v = struct.unpack_from("<Q", data, pos)[0]
            pos += 8
            out.append({"field": fnum, "wire_type": 1, "value": v})
        elif wt == 2:
            ln, pos = _dec_varint(data, pos)
            raw = data[pos : pos + ln]
            pos += ln
            out.append({"field": fnum, "wire_type": 2, "value_hex": raw.hex()})
        elif wt == 5:
            v = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            out.append({"field": fnum, "wire_type": 5, "value": v})
        else:
            raise ValueError(f"Bad wire type {wt}")
    return out
"""

PY_MSGPACK_CODEC = """import struct

def msgpack_encode_value(obj) -> bytes:
    if obj is None: return b"\\xc0"
    if obj is False: return b"\\xc2"
    if obj is True: return b"\\xc3"
    if isinstance(obj, int):
        if 0 <= obj <= 127: return bytes([obj])
        if -32 <= obj < 0: return struct.pack("b", obj)
        if 0 <= obj <= 0xff: return b"\\xcc" + struct.pack(">B", obj)
        if 0 <= obj <= 0xffff: return b"\\xcd" + struct.pack(">H", obj)
        if 0 <= obj <= 0xffffffff: return b"\\xce" + struct.pack(">I", obj)
        if -128 <= obj < 0: return b"\\xd0" + struct.pack(">b", obj)
        if -32768 <= obj < 0: return b"\\xd1" + struct.pack(">h", obj)
        return b"\\xd2" + struct.pack(">i", obj)
    if isinstance(obj, float):
        return b"\\xcb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return (bytes([0xa0 | len(b)]) if len(b) < 32 else b"\\xd9" + bytes([len(b)])) + b
    if isinstance(obj, list):
        hdr = bytes([0x90 | len(obj)]) if len(obj) < 16 else b"\\xdc" + struct.pack(">H", len(obj))
        return hdr + b"".join(msgpack_encode_value(x) for x in obj)
    if isinstance(obj, dict):
        hdr = bytes([0x80 | len(obj)]) if len(obj) < 16 else b"\\xde" + struct.pack(">H", len(obj))
        return hdr + b"".join(msgpack_encode_value(k) + msgpack_encode_value(v) for k, v in obj.items())
    raise TypeError(type(obj))

def msgpack_decode_value(data: bytes):
    def dec(pos: int):
        b = data[pos]
        pos += 1
        if b <= 0x7f: return b, pos
        if b >= 0xe0: return b - 256, pos
        if 0x80 <= b <= 0x8f:
            cnt = b & 0xf
            mp = {}
            for _ in range(cnt):
                k, pos = dec(pos); v, pos = dec(pos); mp[str(k)] = v
            return mp, pos
        if 0x90 <= b <= 0x9f:
            cnt = b & 0xf
            arr = []
            for _ in range(cnt):
                v, pos = dec(pos); arr.append(v)
            return arr, pos
        if 0xa0 <= b <= 0xbf:
            ln = b & 0x1f
            return data[pos : pos + ln].decode("utf-8"), pos + ln
        if b == 0xc0: return None, pos
        if b == 0xc2: return False, pos
        if b == 0xc3: return True, pos
        if b == 0xc4:
            ln = data[pos]; pos += 1
            return data[pos : pos + ln].hex(), pos + ln
        if b == 0xcb: return struct.unpack_from(">d", data, pos)[0], pos + 8
        if b == 0xcc: return data[pos], pos + 1
        if b == 0xcd: return struct.unpack_from(">H", data, pos)[0], pos + 2
        if b == 0xce: return struct.unpack_from(">I", data, pos)[0], pos + 4
        if b == 0xd0: return struct.unpack_from(">b", data, pos)[0], pos + 1
        if b == 0xd1: return struct.unpack_from(">h", data, pos)[0], pos + 2
        if b == 0xd2: return struct.unpack_from(">i", data, pos)[0], pos + 4
        if b == 0xd9:
            ln = data[pos]; pos += 1
            return data[pos : pos + ln].decode("utf-8"), pos + ln
        if b == 0xdc:
            cnt = struct.unpack_from(">H", data, pos)[0]; pos += 2
            arr = []
            for _ in range(cnt):
                v, pos = dec(pos); arr.append(v)
            return arr, pos
        if b == 0xde:
            cnt = struct.unpack_from(">H", data, pos)[0]; pos += 2
            mp = {}
            for _ in range(cnt):
                k, pos = dec(pos); v, pos = dec(pos); mp[str(k)] = v
            return mp, pos
        raise ValueError(f"Unsupported msgpack byte 0x{b:02x}")
    v, _ = dec(0)
    return v
"""

PY_GZIP_PARSER = """import struct, zlib

def parse_gzip_frame(data: bytes) -> dict:
    if len(data) < 18 or data[0] != 0x1f or data[1] != 0x8b:
        raise ValueError("Invalid GZIP magic")
    cm, flg, mtime, xfl, os_byte = struct.unpack_from("<BBIBB", data, 2)
    pos = 10
    extra_hex = ""
    filename = ""
    comment = ""
    if flg & 0x04:
        xlen = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        extra_hex = data[pos : pos + xlen].hex()
        pos += xlen
    if flg & 0x08:
        end = data.index(b"\\x00", pos)
        filename = data[pos:end].decode("latin1")
        pos = end + 1
    if flg & 0x10:
        end = data.index(b"\\x00", pos)
        comment = data[pos:end].decode("latin1")
        pos = end + 1
    if flg & 0x02:
        pos += 2
    payload = zlib.decompress(data[pos:-8], -15)
    crc, isize = struct.unpack_from("<II", data, len(data) - 8)
    calc_crc = zlib.crc32(payload) & 0xffffffff
    return {
        "method": cm,
        "flags": flg,
        "mtime": mtime,
        "os": os_byte,
        "extra_hex": extra_hex,
        "filename": filename,
        "comment": comment,
        "crc32": f"0x{crc:08x}",
        "crc_valid": crc == calc_crc,
        "isize": isize,
        "payload_hex": payload.hex(),
    }
"""

PY_ZLIB_CODEC = """import struct, zlib

def parse_zlib_stream(data: bytes) -> dict:
    if len(data) < 6:
        raise ValueError("Truncated zlib stream")
    cmf, flg = data[0], data[1]
    fcheck_ok = ((cmf * 256 + flg) % 31) == 0
    cm = cmf & 0x0f
    cinfo = (cmf >> 4) & 0x0f
    fdict = (flg >> 5) & 1
    flevel = (flg >> 6) & 3
    payload = zlib.decompress(data)
    adler = struct.unpack_from(">I", data, len(data) - 4)[0]
    calc = zlib.adler32(payload) & 0xffffffff
    return {
        "cm": cm,
        "cinfo": cinfo,
        "fdict": fdict,
        "flevel": flevel,
        "fcheck_valid": fcheck_ok,
        "adler32": f"0x{adler:08x}",
        "adler_valid": adler == calc,
        "payload_len": len(payload),
    }
"""

PY_IPV4_TCP_PARSER = """import struct

def _csum(buf: bytes) -> int:
    s = 0
    for i in range(0, len(buf), 2):
        w = (buf[i] << 8) + (buf[i + 1] if i + 1 < len(buf) else 0)
        s += w
    while s >> 16:
        s = (s & 0xffff) + (s >> 16)
    return (~s) & 0xffff

def parse_ipv4_tcp(data: bytes) -> dict:
    v_ihl, dscp_ecn, tot_len, ident, flg_frag, ttl, proto, hdr_csum = struct.unpack_from("!BBHHHBBH", data, 0)
    ihl = (v_ihl & 0x0f) * 4
    ip_valid = _csum(data[:ihl]) == 0
    src_ip = ".".join(str(b) for b in data[12:16])
    dst_ip = ".".join(str(b) for b in data[16:20])
    sport, dport, seq, ack, off_rsv, flags, win, tcp_csum, urg = struct.unpack_from("!HHIIBBHHH", data, ihl)
    data_off = ((off_rsv >> 4) & 0x0f) * 4
    payload = data[ihl + data_off : tot_len]
    pseudo = data[12:20] + struct.pack("!BBH", 0, proto, tot_len - ihl)
    tcp_valid = _csum(pseudo + data[ihl:tot_len]) == 0
    return {
        "version": v_ihl >> 4,
        "ihl_bytes": ihl,
        "total_length": tot_len,
        "df": (flg_frag >> 14) & 1,
        "ttl": ttl,
        "protocol": proto,
        "ip_checksum_valid": ip_valid,
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "src_port": sport,
        "dst_port": dport,
        "seq": seq,
        "ack": ack,
        "tcp_flags": flags,
        "window": win,
        "tcp_checksum_valid": tcp_valid,
        "payload_hex": payload.hex(),
    }
"""

PY_PCAP_PARSER = """import struct

def parse_pcap(data: bytes) -> dict:
    magic_le = struct.unpack_from("<I", data, 0)[0]
    if magic_le == 0xa1b2c3d4:
        e = "<"
        endian = "little"
    elif magic_le == 0xd4c3b2a1:
        e = ">"
        endian = "big"
    else:
        raise ValueError("Bad PCAP magic")
    _, vmaj, vmin, _, _, snaplen, linktype = struct.unpack_from(f"{e}IHHiIII", data, 0)
    pos = 24
    packets = []
    while pos + 16 <= len(data):
        sec, usec, incl_len, orig_len = struct.unpack_from(f"{e}IIII", data, pos)
        pos += 16
        pkt = data[pos : pos + incl_len]
        pos += incl_len
        packets.append({"ts_sec": sec, "ts_usec": usec, "incl_len": incl_len, "orig_len": orig_len, "data_hex": pkt.hex()})
    return {"endian": endian, "version": f"{vmaj}.{vmin}", "snaplen": snaplen, "linktype": linktype, "packets": packets}
"""

PY_WAV_PARSER = """import struct

def parse_wav(data: bytes) -> dict:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Bad WAV header")
    riff_size = struct.unpack_from("<I", data, 4)[0]
    pos = 12
    fmt = {}
    data_size = 0
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4].decode("ascii")
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        cd = data[pos + 8 : pos + 8 + csz]
        if cid == "fmt ":
            afmt, ch, sr, br, ba, bps = struct.unpack_from("<HHIIHH", cd, 0)
            fmt = {"audio_format": afmt, "channels": ch, "sample_rate": sr, "byte_rate": br, "block_align": ba, "bits_per_sample": bps}
        elif cid == "data":
            data_size = csz
        pos += 8 + csz + (csz & 1)
    return {"riff_size": riff_size, **fmt, "data_size": data_size}
"""

PY_BMP_PARSER = """import struct

def parse_bmp(data: bytes) -> dict:
    if data[:2] != b"BM":
        raise ValueError("Bad BMP magic")
    fsize, _, _, pix_off = struct.unpack_from("<IHHI", data, 2)
    dib_sz, width, height, planes, bpp, comp, img_sz = struct.unpack_from("<IIIHHII", data, 14)
    return {
        "file_size": fsize,
        "pixel_offset": pix_off,
        "dib_size": dib_sz,
        "width": width,
        "height": height,
        "planes": planes,
        "bpp": bpp,
        "compression": comp,
        "image_size": img_sz,
    }
"""

PY_GIF_PARSER = """import struct

def parse_gif_header(data: bytes) -> dict:
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("Bad GIF signature")
    width, height, packed, bg_idx, aspect = struct.unpack_from("<HHBBB", data, 6)
    gct_flag = (packed >> 7) & 1
    color_res = ((packed >> 4) & 7) + 1
    sort_flag = (packed >> 3) & 1
    gct_size_code = packed & 7
    gct_colors = (1 << (gct_size_code + 1)) if gct_flag else 0
    return {
        "version": data[:6].decode("ascii"),
        "width": width,
        "height": height,
        "gct_flag": gct_flag,
        "color_resolution_bits": color_res,
        "sort_flag": sort_flag,
        "gct_colors": gct_colors,
        "bg_color_index": bg_idx,
        "pixel_aspect_ratio": aspect,
    }
"""


# ---------------------------------------------------------------------------
# Builders for Track 3 Train (80 tasks) & Eval (18 tasks)
# ---------------------------------------------------------------------------

def _make_dissect_task(
    *,
    task_id: str,
    split: str,
    fmt_name: str,
    oss_repo: str,
    source_file: str,
    title: str,
    raw_bytes: bytes,
    expected_json: Any,
    spec_notes: str,
    thinking: str,
) -> BinTaskSpec:
    hd = format_hexdump(raw_bytes)
    prompt = (
        f"Dissect the following real **{title}** binary artifact ({len(raw_bytes)} bytes) "
        f"according to the format specification.\n\n"
        f"{spec_notes}\n\n"
        f"### Hex Dump\n```\n{hd}\n```\n\n"
        f"Output ONLY a ```json ... ``` code block matching the exact requested schema."
    )
    return BinTaskSpec(
        task_id=task_id,
        split=split,
        subtype="dissect",
        fmt_name=fmt_name,
        oss_repo=oss_repo,
        source_file=source_file,
        prompt=prompt,
        expected_json=expected_json,
        thinking=thinking,
        raw_hex=raw_bytes.hex(),
    )


def _make_synth_task(
    *,
    task_id: str,
    split: str,
    fmt_name: str,
    oss_repo: str,
    source_file: str,
    title: str,
    spec_excerpt: str,
    requirements: str,
    gold_py: str,
    synth_tests: list[dict[str, Any]],
    synth_entry: str,
    thinking: str,
) -> BinTaskSpec:
    prompt = (
        f"Implement a pure-Python stdlib binary parser/encoder for **{title}**.\n\n"
        f"### Format Reference\n```\n{spec_excerpt}\n```\n\n"
        f"### Requirements\n{requirements}\n\n"
        f"Use only low-level Python stdlib primitives (`struct`, `zlib`, `math`, `typing`); "
        f"do NOT import high-level format libraries (`zipfile`, `sqlite3`, `cbor2`, `msgpack`, `elftools`, `dns`, `PIL`, `gzip`, `protobuf`).\n"
        f"Output ONLY a ```python ... ``` code block implementing `{synth_entry}`."
    )
    return BinTaskSpec(
        task_id=task_id,
        split=split,
        subtype="synth",
        fmt_name=fmt_name,
        oss_repo=oss_repo,
        source_file=source_file,
        prompt=prompt,
        gold_py=gold_py,
        synth_tests=synth_tests,
        synth_entry=synth_entry,
        thinking=thinking,
    )


def build_track3_train_specs() -> list[BinTaskSpec]:
    """Build 80 Track 3 Train tasks (40 dissect + 40 synth) across 5 strictly train-only OSS repos."""
    tasks: list[BinTaskSpec] = []
    real_pngs = load_real_repo_pngs(14)

    # ---- 1. kaitai-io/kaitai_struct_formats (20 dissect + 20 synth = 40 tasks) ----
    ks = "kaitai-io/kaitai_struct_formats"

    # 1A. Real ELF64 (3 dissect + 3 synth)
    elf_programs = [
        ("int add_mul(int a, int b) { return a * 7 + b; }\nconst unsigned char tag_buf[4] = {1,2,3,4};\n", False),
        ("unsigned long mix64(unsigned long x) { return (x ^ (x >> 33)) * 0xff51afd7ed558ccdULL; }\n", False),
        ("int dot4(const int *a, const int *b) { int s=0; for(int i=0;i<4;i++) s+=a[i]*b[i]; return s; }\nstatic const int k_tbl[4] = {3,5,7,11};\nint get_k(int i){return k_tbl[i&3];}\n", False),
        ("unsigned int rot_xor(unsigned int x, unsigned int y) { return ((x<<5)|(x>>27)) ^ y; }\n", False),
        ("int clamp_i(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }\n", False),
        ("unsigned int sum_u8(const unsigned char *p, unsigned long n) { unsigned int s=0; for(unsigned long i=0;i<n;i++) s+=p[i]; return s; }\n", False),
    ]
    elf_artifacts = [build_real_elf64_bytes(src, shared=sh) for src, sh in elf_programs]
    elf_parsed = [parse_elf64_header_and_sections(b) for b in elf_artifacts]
    elf_ksy = read_spec_excerpt(ks, "executable/elf.ksy", 32)

    for idx in range(3):
        hdr64 = elf_artifacts[idx][:64]
        ep = elf_parsed[idx]
        exp = {
            "ei_class": ep["ei_class"],
            "ei_data": ep["ei_data"],
            "e_type": ep["e_type"],
            "e_machine": ep["e_machine"],
            "e_entry": ep["e_entry"],
            "e_phoff": ep["e_phoff"],
            "e_shoff": ep["e_shoff"],
            "e_ehsize": ep["e_ehsize"],
            "e_shentsize": ep["e_shentsize"],
            "e_shnum": ep["e_shnum"],
            "e_shstrndx": ep["e_shstrndx"],
        }
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-elf64-dissect-{idx:02d}",
            split="train", fmt_name="elf64", oss_repo=ks, source_file="executable/elf.ksy",
            title=f"ELF64 File Header (gcc -O2 object #{idx+1})",
            raw_bytes=hdr64, expected_json=exp,
            spec_notes="Extract the 64-byte ELF64 `Ehdr` fields (little-endian `ELFDATA2LSB`): `ei_class`, `ei_data`, `e_type`, `e_machine`, `e_entry`, `e_phoff`, `e_shoff`, `e_ehsize`, `e_shentsize`, `e_shnum`, `e_shstrndx`.",
            thinking=f"Offset 0..3 is `7f 45 4c 46` (ELF magic). Byte 4 is `ei_class={ep['ei_class']}` (ELFCLASS64), byte 5 is `ei_data={ep['ei_data']}` (little-endian). Unpacking `<HHIQQQIHHHHHH` starting at offset 16 yields `e_type={ep['e_type']}`, `e_machine={ep['e_machine']}` (x86-64=62), `e_shoff={ep['e_shoff']}`, `e_shnum={ep['e_shnum']}`, `e_shstrndx={ep['e_shstrndx']}`.",
        ))

    for idx in range(3):
        sub_idxs = [(idx + k) % len(elf_artifacts) for k in range(4)]
        tests = []
        for si in sub_idxs:
            ep = elf_parsed[si]
            tests.append({
                "kind": "decode", "fn": "parse_elf64", "hex": elf_artifacts[si].hex(),
                "expected": {k: ep[k] for k in ("ei_class", "ei_data", "e_type", "e_machine", "e_entry", "e_shnum", "e_shstrndx", "sections")},
            })
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-elf64-synth-{idx:02d}",
            split="train", fmt_name="elf64", oss_repo=ks, source_file="executable/elf.ksy",
            title=f"ELF64 Header & Section Table Parser (variant {idx+1})",
            spec_excerpt=elf_ksy,
            requirements="Implement `parse_elf64(data: bytes) -> dict` returning `ei_class`, `ei_data`, `e_type`, `e_machine`, `e_entry`, `e_shnum`, `e_shstrndx`, and `sections` (list of `{index, name, sh_type, sh_flags, sh_offset, sh_size}` with section names resolved from `.shstrtab`).",
            gold_py=PY_ELF64_PARSER, synth_tests=tests, synth_entry="parse_elf64",
            thinking="Validate `\\x7fELF` magic at offset 0, unpack little-endian ELF64 Ehdr at offset 16 (`<HHIQQQIHHHHHH`), locate `.shstrtab` via `e_shoff + e_shstrndx * e_shentsize`, and iterate all `e_shnum` section headers unpacking `<IIQQQQ` and decoding NUL-terminated ASCII section names.",
        ))

    # 1B. Real PNG from repo PNGs (3 dissect + 3 synth)
    png_ksy = read_spec_excerpt(ks, "image/png.ksy", 32)
    compact_pngs = [
        make_compact_png_from_real(real_pngs[i][1], ("Software", f"wave28a-{i}") if i % 2 == 0 else None)
        for i in range(6)
    ]
    png_parsed = [parse_png_chunks(b) for b in compact_pngs]

    for idx in range(3):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-png-dissect-{idx:02d}",
            split="train", fmt_name="png", oss_repo=ks, source_file="image/png.ksy",
            title=f"PNG Image Header & Chunk Stream ({real_pngs[idx][0]})",
            raw_bytes=compact_pngs[idx], expected_json=png_parsed[idx],
            spec_notes="Decode the PNG signature, big-endian `IHDR` fields (`width`, `height`, `bit_depth`, `color_type`, `compression`, `filter`, `interlace`), and every chunk (`type`, `length`, lowercase `0x...` `crc32`, boolean `crc_valid` checked against IEEE CRC-32 of `type + data`). Return `{\"ihdr\": {...}, \"chunks\": [...]}`.",
            thinking=f"Verify 8-byte PNG signature `89 50 4e 47 0d 0a 1a 0a`. Walk big-endian chunks (`>I` length, 4-byte ASCII type, payload, `>I` CRC32). Decode 13-byte IHDR `{png_parsed[idx]['ihdr']}` and validate each chunk CRC32 over `type || data` across {len(png_parsed[idx]['chunks'])} chunks.",
        ))

    for idx in range(3):
        if idx < 2:
            tests = [{"kind": "decode", "fn": "parse_png", "hex": compact_pngs[(idx + k) % 6].hex(), "expected": png_parsed[(idx + k) % 6]} for k in range(5)]
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-png-synth-{idx:02d}",
                split="train", fmt_name="png", oss_repo=ks, source_file="image/png.ksy",
                title=f"PNG IHDR & Chunk CRC32 Parser (variant {idx+1})",
                spec_excerpt=png_ksy,
                requirements="Implement `parse_png(data: bytes) -> dict` returning `{\"ihdr\": {width, height, bit_depth, color_type, compression, filter, interlace}, \"chunks\": [{type, length, crc32, crc_valid}, ...]}`.",
                gold_py=PY_PNG_PARSER, synth_tests=tests, synth_entry="parse_png",
                thinking="Verify PNG magic, loop over big-endian chunks reading 4-byte length, 4-byte type, data, and 4-byte CRC32. Unpack IHDR with `>IIBBBBB` and compute `zlib.crc32(type + data) & 0xffffffff` for `crc_valid`.",
            ))
        else:
            chunk_inputs = [
                {"type": "IHDR", "data_hex": struct.pack(">IIBBBBB", 320, 240, 8, 6, 0, 0, 0).hex()},
                {"type": "tEXt", "data_hex": b"Author\x00Wave28A".hex()},
                {"type": "pHYs", "data_hex": struct.pack(">IIB", 2835, 2835, 1).hex()},
                {"type": "IEND", "data_hex": ""},
                {"type": "gAMA", "data_hex": struct.pack(">I", 45455).hex()},
            ]
            tests = []
            for ci in chunk_inputs:
                ct = ci["type"].encode("ascii")
                cd = bytes.fromhex(ci["data_hex"])
                crc = zlib.crc32(ct + cd) & 0xffffffff
                wire = struct.pack(">I", len(cd)) + ct + cd + struct.pack(">I", crc)
                tests.append({
                    "kind": "roundtrip", "encode_fn": "encode_png_chunk", "decode_fn": "decode_png_chunk",
                    "input": ci, "expected_hex": wire.hex(),
                    "expected_decoded": {"type": ci["type"], "length": len(cd), "data_hex": ci["data_hex"], "crc32": f"0x{crc:08x}", "crc_valid": True},
                })
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-png-synth-{idx:02d}",
                split="train", fmt_name="png", oss_repo=ks, source_file="image/png.ksy",
                title="PNG Chunk Encoder & Decoder Round-Trip",
                spec_excerpt=png_ksy,
                requirements="Implement `encode_png_chunk(chunk: dict) -> bytes` (given `{type, data_hex}`) and `decode_png_chunk(raw: bytes) -> dict` returning `{type, length, data_hex, crc32, crc_valid}`.",
                gold_py=PY_PNG_CHUNK_CODEC, synth_tests=tests, synth_entry="encode_png_chunk, decode_png_chunk",
                thinking="Encode big-endian 4-byte length + 4-byte ASCII type + raw payload + big-endian IEEE CRC32 over `type + payload`; decode inversely and validate CRC32.",
            ))

    # 1C. Real ZIP over real OSS files (3 dissect + 3 synth)
    zip_ksy = read_spec_excerpt(ks, "archive/zip.ksy", 32)
    z_samples = [
        build_real_zip_bytes([("varint.h", b"int varint_write_u64(void*,unsigned long);\n", zipfile.ZIP_STORED)], comment=b"oss-1"),
        build_real_zip_bytes([("a.txt", b"hello-zip-oss!", zipfile.ZIP_DEFLATED), ("b.c", b"int f(){return 7;}\n", zipfile.ZIP_STORED)], comment=b"w28a"),
        build_real_zip_bytes([("ini.h", b"#define INI_MAX 200\n", zipfile.ZIP_STORED), ("s.bin", bytes(range(16)), zipfile.ZIP_DEFLATED)], comment=b""),
        build_real_zip_bytes([("m.c", b"return 42;", zipfile.ZIP_STORED), ("n.c", b"return 99;", zipfile.ZIP_STORED), ("k.txt", b"abc123", zipfile.ZIP_DEFLATED)], comment=b"three"),
        build_real_zip_bytes([("empty.dat", b"", zipfile.ZIP_STORED), ("crc.txt", b"123456789", zipfile.ZIP_STORED)], comment=b"check"),
    ]
    z_parsed = [parse_zip_structure(b) for b in z_samples]

    for idx in range(3):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-zip-dissect-{idx:02d}",
            split="train", fmt_name="zip", oss_repo=ks, source_file="archive/zip.ksy",
            title=f"ZIP Archive Central Directory & EOCD (#{idx+1})",
            raw_bytes=z_samples[idx], expected_json=z_parsed[idx],
            spec_notes="Locate EOCD (`PK\\x05\\x06`) and parse all Central Directory entries (`PK\\x01\\x02`): `entry_count`, `cd_size`, `cd_offset`, `comment`, and `entries` (`filename`, `method`, `flags`, lowercase `0x...` `crc32`, `compressed_size`, `uncompressed_size`, `local_header_offset`, and unpacked MS-DOS `dos_datetime` `YYYY-MM-DD HH:MM:SS`).",
            thinking=f"Locate EOCD signature `50 4b 05 06` near end of archive, read `cd_offset={z_parsed[idx]['cd_offset']}`, `cd_size={z_parsed[idx]['cd_size']}`, `entry_count={z_parsed[idx]['entry_count']}`. Walk each `50 4b 01 02` central directory header unpacking `<HHHHHHIIIHHHHHII` and decoding MS-DOS date/time bitfields.",
        ))

    for idx in range(3):
        if idx < 2:
            tests = [{"kind": "decode", "fn": "parse_zip_directory", "hex": z_samples[(idx + k) % 5].hex(), "expected": z_parsed[(idx + k) % 5]} for k in range(5)]
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-zip-synth-{idx:02d}",
                split="train", fmt_name="zip", oss_repo=ks, source_file="archive/zip.ksy",
                title=f"ZIP Central Directory & DOS Timestamp Parser (variant {idx+1})",
                spec_excerpt=zip_ksy,
                requirements="Implement `parse_zip_directory(data: bytes) -> dict` returning `{entry_count, cd_size, cd_offset, comment, entries}` matching the ZIP central directory schema.",
                gold_py=PY_ZIP_PARSER, synth_tests=tests, synth_entry="parse_zip_directory",
                thinking="Find EOCD `PK\\x05\\x06` from the end, unpack central directory offset/count, walk `PK\\x01\\x02` headers unpacking little-endian sizes, CRC32, and MS-DOS bitfield timestamps.",
            ))
        else:
            lfh_in = [
                {"filename": "hello.txt", "mtime": 0x72c4, "mdate": 0x5a6a, "data_hex": b"hello world".hex()},
                {"filename": "empty.bin", "mtime": 0x0000, "mdate": 0x5421, "data_hex": ""},
                {"filename": "dir/test.c", "mtime": 0x8120, "mdate": 0x5845, "data_hex": b"int main(){return 0;}".hex()},
                {"filename": "crc.dat", "mtime": 0x4321, "mdate": 0x5678, "data_hex": b"123456789".hex()},
                {"filename": "raw.bin", "mtime": 0x1234, "mdate": 0x5999, "data_hex": "00ffaa551122"},
            ]
            tests = []
            for ent in lfh_in:
                raw = b""
                fn = ent["filename"].encode("utf-8")
                pl = bytes.fromhex(ent["data_hex"])
                crc = zlib.crc32(pl) & 0xffffffff
                raw = struct.pack("<IHHHHHIIIHH", 0x04034b50, 20, 0, 0, ent["mtime"], ent["mdate"], crc, len(pl), len(pl), len(fn), 0) + fn + pl
                tests.append({
                    "kind": "roundtrip", "encode_fn": "encode_zip_local_entry", "decode_fn": "decode_zip_local_entry",
                    "input": ent, "expected_hex": raw.hex(),
                    "expected_decoded": {"filename": ent["filename"], "method": 0, "mtime": ent["mtime"], "mdate": ent["mdate"], "crc32": f"0x{crc:08x}", "crc_valid": True, "size": len(pl), "data_hex": ent["data_hex"]},
                })
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-zip-synth-{idx:02d}",
                split="train", fmt_name="zip", oss_repo=ks, source_file="archive/zip.ksy",
                title="ZIP Local File Header (STORED) Encoder & Decoder",
                spec_excerpt=zip_ksy,
                requirements="Implement `encode_zip_local_entry(entry: dict) -> bytes` (signature `0x04034b50`, version 20, flags 0, method 0, CRC32) and `decode_zip_local_entry(raw: bytes) -> dict` returning `{filename, method, mtime, mdate, crc32, crc_valid, size, data_hex}`.",
                gold_py=PY_ZIP_LFH_CODEC, synth_tests=tests, synth_entry="encode_zip_local_entry, decode_zip_local_entry",
                thinking="Pack 30-byte little-endian local file header `<IHHHHHIIIHH` with `zlib.crc32` followed by UTF-8 filename and payload bytes; decode inversely and verify CRC32.",
            ))

    # 1D. Real SQLite3 100-byte DB headers (2 dissect + 2 synth)
    sql_ksy = read_spec_excerpt(ks, "database/sqlite3.ksy", 32)
    sq_dbs = [
        build_real_sqlite3_db(page_size=4096, user_version=12, application_id=0x4c4d4558),
        build_real_sqlite3_db(page_size=1024, user_version=3, application_id=0x11223344, wal=True),
        build_real_sqlite3_db(page_size=2048, user_version=99, application_id=0xdeadbeef),
        build_real_sqlite3_db(page_size=512, user_version=1, application_id=0x0000cafe),
        build_real_sqlite3_db(page_size=8192, user_version=42, application_id=0x53514c33),
    ]
    sq_parsed = [parse_sqlite3_header(b[:100]) for b in sq_dbs]

    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-sqlite-dissect-{idx:02d}",
            split="train", fmt_name="sqlite3", oss_repo=ks, source_file="database/sqlite3.ksy",
            title=f"SQLite3 100-Byte Database Header (#{idx+1})",
            raw_bytes=sq_dbs[idx][:100], expected_json=sq_parsed[idx],
            spec_notes="Decode the big-endian 100-byte SQLite3 database header fields: `page_size` (note: raw 1 means 65536), `write_version`, `read_version`, `file_change_counter`, `db_size_pages`, `schema_cookie`, `schema_format`, `text_encoding` (`UTF-8`/`UTF-16le`/`UTF-16be`), `user_version`, `application_id` (`0x........`), `sqlite_version_number`.",
            thinking=f"Verify 16-byte magic `SQLite format 3\\x00`. Offset 16..17 big-endian uint16 gives `page_size={sq_parsed[idx]['page_size']}`. Bytes 18..19 give `write_version={sq_parsed[idx]['write_version']}`, `read_version={sq_parsed[idx]['read_version']}` (2=WAL, 1=rollback). Unpack big-endian uint32 fields at offsets 24..71 and 92..99.",
        ))

    for idx in range(2):
        tests = [{"kind": "decode", "fn": "parse_sqlite3_header", "hex": sq_dbs[(idx + k) % 5][:100].hex(), "expected": sq_parsed[(idx + k) % 5]} for k in range(5)]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-sqlite-synth-{idx:02d}",
            split="train", fmt_name="sqlite3", oss_repo=ks, source_file="database/sqlite3.ksy",
            title=f"SQLite3 100-Byte Database Header Parser (variant {idx+1})",
            spec_excerpt=sql_ksy,
            requirements="Implement `parse_sqlite3_header(data: bytes) -> dict` returning `{page_size, write_version, read_version, file_change_counter, db_size_pages, schema_cookie, schema_format, text_encoding, user_version, application_id, sqlite_version_number}`.",
            gold_py=PY_SQLITE_PARSER, synth_tests=tests, synth_entry="parse_sqlite3_header",
            thinking="Check `SQLite format 3\\x00` magic, decode big-endian page size (special-casing 1 -> 65536), read format versions at 18..19, unpack big-endian uint32 metadata fields at offsets 24..71 and sqlite version at 96..99.",
        ))

    # 1E. Real DNS wire packets with compression pointers (2 dissect + 2 synth)
    dns_ksy = read_spec_excerpt(ks, "network/dns_packet.ksy", 32)
    dns_pkts = [
        build_dns_packet(0x1a2b, 0x8180, [("api.example.com", 1, 1)], [("api.example.com", 1, 1, 300, bytes([93, 184, 216, 34]))]),
        build_dns_packet(0x4c5d, 0x8580, [("www.oss.org", 1, 1)], [
            ("www.oss.org", 5, 1, 120, b"\x03cdn\xc0\x10"),
            ("cdn.oss.org", 1, 1, 60, bytes([198, 51, 100, 7])),
        ]),
        build_dns_packet(0x00ef, 0x8180, [("txt.demo.net", 16, 1)], [("txt.demo.net", 16, 1, 600, b"\x0bv=spf1 -all")]),
        build_dns_packet(0x7788, 0x8183, [("missing.test.io", 1, 1)], []),
        build_dns_packet(0xabcd, 0x8180, [("mail.lab.dev", 15, 1)], [("mail.lab.dev", 15, 1, 3600, struct.pack(">H", 10) + b"\x02mx\xc0\x11")]),
    ]
    dns_parsed = [parse_dns_packet(p) for p in dns_pkts]

    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-dns-dissect-{idx:02d}",
            split="train", fmt_name="dns", oss_repo=ks, source_file="network/dns_packet.ksy",
            title=f"DNS RFC 1035 Wire Packet with Name Compression (#{idx+1})",
            raw_bytes=dns_pkts[idx], expected_json=dns_parsed[idx],
            spec_notes="Decode the 12-byte DNS header (`txid` as `0x....`, bitfields `qr`, `opcode`, `aa`, `tc`, `rd`, `ra`, `rcode`), `questions` (`name`, `qtype`, `qclass`), and `answers` (`name`, `type`, `class`, `ttl`, `rdata` — dotted IPv4 for A=1, decompressed name for CNAME=5, ASCII string for TXT=16, `{preference, exchange}` for MX=15).",
            thinking=f"Unpack 12-byte big-endian header `>HHHHHH`: `txid={dns_parsed[idx]['txid']}`, extract QR/Opcode/AA/TC/RD/RA/RCODE bitfields from flags. Parse length-prefixed labels and follow `0xC0xx` compression pointers for questions and answers.",
        ))

    for idx in range(2):
        if idx == 0:
            tests = [{"kind": "decode", "fn": "parse_dns_packet", "hex": dns_pkts[k].hex(), "expected": dns_parsed[k]} for k in range(5)]
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-dns-synth-{idx:02d}",
                split="train", fmt_name="dns", oss_repo=ks, source_file="network/dns_packet.ksy",
                title="DNS RFC 1035 Packet & Compression Pointer Parser",
                spec_excerpt=dns_ksy,
                requirements="Implement `parse_dns_packet(data: bytes) -> dict` decoding header bitfields, questions, and answers (handling `0xC0xx` name compression pointers, A/CNAME/TXT/MX RDATA).",
                gold_py=PY_DNS_PARSER, synth_tests=tests, synth_entry="parse_dns_packet",
                thinking="Unpack 12-byte big-endian header, implement recursive/iterative `read_name(off)` handling `0xC0` 14-bit offset pointers without advancing past the first pointer, then parse question and answer resource records.",
            ))
        else:
            q_reqs = [
                {"txid": "0x1234", "rd": 1, "opcode": 0, "name": "example.com", "qtype": 1, "qclass": 1},
                {"txid": "0xabcd", "rd": 0, "opcode": 0, "name": "a.b.c.org", "qtype": 28, "qclass": 1},
                {"txid": "0x0042", "rd": 1, "opcode": 0, "name": "mx.demo.net", "qtype": 15, "qclass": 1},
                {"txid": "0xffff", "rd": 1, "opcode": 0, "name": "txt.test.io", "qtype": 16, "qclass": 1},
                {"txid": "0x55aa", "rd": 1, "opcode": 0, "name": "localhost", "qtype": 1, "qclass": 1},
            ]
            tests = [{"kind": "roundtrip", "encode_fn": "encode_dns_query", "decode_fn": "decode_dns_query", "input": q} for q in q_reqs]
            tasks.append(_make_synth_task(
                task_id=f"w28a-bin-tr-dns-synth-{idx:02d}",
                split="train", fmt_name="dns", oss_repo=ks, source_file="network/dns_packet.ksy",
                title="DNS Standard Query Encoder & Decoder Round-Trip",
                spec_excerpt=dns_ksy,
                requirements="Implement `encode_dns_query(req: dict) -> bytes` and `decode_dns_query(raw: bytes) -> dict` for single-question DNS packets (`{txid, rd, opcode, name, qtype, qclass}`).",
                gold_py=PY_DNS_QUERY_CODEC, synth_tests=tests, synth_entry="encode_dns_query, decode_dns_query",
                thinking="Pack big-endian 12-byte header with `qdcount=1`, encode dot-separated domain labels prefixed by 1-byte lengths terminated with `0x00`, append `>HH` for `qtype`/`qclass`; decode inversely.",
            ))

    # 1F. IPv4 + TCP/UDP, PCAP, WAV, BMP, GIF (7 dissect + 7 synth = 14 tasks -> total 40 for kaitai!)
    ip_pkts = [
        build_ipv4_tcp_packet((192, 168, 1, 10), (10, 0, 0, 5), 54321, 443, 0x11223344, 0x55667788, 0x18, 65535, b"PING"),
        build_ipv4_tcp_packet((10, 1, 2, 3), (172, 16, 0, 9), 12345, 80, 1000, 0, 0x02, 29200, b""),
        build_ipv4_tcp_packet((127, 0, 0, 1), (127, 0, 0, 1), 8080, 50001, 42, 99, 0x11, 4096, b"OK"),
        build_ipv4_tcp_packet((198, 51, 100, 1), (203, 0, 113, 9), 22, 44123, 0xabcdef01, 0x10203040, 0x10, 16384, b"SSH-2.0"),
        build_ipv4_tcp_packet((10, 20, 30, 40), (10, 20, 30, 41), 5000, 6000, 7, 8, 0x18, 8192, b"DATA!"),
    ]
    # Execute PY_IPV4_TCP_PARSER in local namespace to get exact ground truth
    ns: dict[str, Any] = {}
    exec(PY_IPV4_TCP_PARSER, ns)
    ip_parsed = [ns["parse_ipv4_tcp"](p) for p in ip_pkts]
    ip_ksy = read_spec_excerpt(ks, "network/ipv4_packet.ksy", 30)

    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-ipv4tcp-dissect-{idx:02d}",
            split="train", fmt_name="ipv4_tcp", oss_repo=ks, source_file="network/ipv4_packet.ksy",
            title=f"IPv4 + TCP Segment with RFC 1071 Checksum Verification (#{idx+1})",
            raw_bytes=ip_pkts[idx], expected_json=ip_parsed[idx],
            spec_notes="Decode IPv4 + TCP headers and verify both IPv4 header checksum and TCP pseudo-header checksum. Output `{version, ihl_bytes, total_length, df, ttl, protocol, ip_checksum_valid, src_ip, dst_ip, src_port, dst_port, seq, ack, tcp_flags, window, tcp_checksum_valid, payload_hex}`.",
            thinking=f"Byte 0 is `0x45` (IPv4, IHL=20 bytes). Verify IPv4 1's-complement checksum over bytes 0..19 -> valid. Extract src/dst IPv4 addresses, unpack TCP header at offset 20 (`!HHIIBBHHH`), verify TCP checksum including 12-byte IPv4 pseudo-header, and extract payload `{ip_parsed[idx]['payload_hex']}`.",
        ))
    for idx in range(2):
        tests = [{"kind": "decode", "fn": "parse_ipv4_tcp", "hex": ip_pkts[(idx + k) % 5].hex(), "expected": ip_parsed[(idx + k) % 5]} for k in range(5)]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-ipv4tcp-synth-{idx:02d}",
            split="train", fmt_name="ipv4_tcp", oss_repo=ks, source_file="network/tcp_segment.ksy",
            title=f"IPv4 + TCP Header & Pseudo-Header Checksum Parser (variant {idx+1})",
            spec_excerpt=ip_ksy,
            requirements="Implement `parse_ipv4_tcp(data: bytes) -> dict` returning `{version, ihl_bytes, total_length, df, ttl, protocol, ip_checksum_valid, src_ip, dst_ip, src_port, dst_port, seq, ack, tcp_flags, window, tcp_checksum_valid, payload_hex}`.",
            gold_py=PY_IPV4_TCP_PARSER, synth_tests=tests, synth_entry="parse_ipv4_tcp",
            thinking="Unpack network-order IPv4 header, compute 16-bit one's-complement checksum over IHL bytes, unpack TCP header at offset IHL, validate TCP checksum over pseudo-header + segment, and slice payload.",
        ))

    # PCAP (2 dissect + 2 synth)
    pcap_ksy = read_spec_excerpt(ks, "network/pcap.ksy", 30)
    pcap_bins = [
        build_pcap_bytes([(1700000001, 123456, b"\x45\x00\x00\x14\xde\xad"), (1700000002, 654321, b"\xaa\xbb\xcc\xdd")], big_endian=False, linktype=1),
        build_pcap_bytes([(1710000010, 500, b"\x01\x02\x03\x04\x05")], big_endian=True, linktype=101),
        build_pcap_bytes([(1690000000, 0, b"\xff\xee"), (1690000005, 999999, b"\x10\x20\x30")], big_endian=False, linktype=1),
        build_pcap_bytes([(1720000100, 42, b"\xca\xfe\xba\xbe")], big_endian=True, linktype=1),
    ]
    ns_p: dict[str, Any] = {}
    exec(PY_PCAP_PARSER, ns_p)
    pcap_parsed = [ns_p["parse_pcap"](b) for b in pcap_bins]
    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-pcap-dissect-{idx:02d}",
            split="train", fmt_name="pcap", oss_repo=ks, source_file="network/pcap.ksy",
            title=f"PCAP Capture File ({pcap_parsed[idx]['endian']}-endian)",
            raw_bytes=pcap_bins[idx], expected_json=pcap_parsed[idx],
            spec_notes="Detect PCAP magic byte-order (`a1b2c3d4` -> little or big endian), decode 24-byte global header (`endian`, `version`, `snaplen`, `linktype`) and all packet records (`ts_sec`, `ts_usec`, `incl_len`, `orig_len`, `data_hex`).",
            thinking=f"Inspect 4-byte magic to determine `{pcap_parsed[idx]['endian']}`-endianness, unpack 24-byte global header (`version={pcap_parsed[idx]['version']}`, `linktype={pcap_parsed[idx]['linktype']}`), then iterate 16-byte packet headers + raw packet bytes.",
        ))
    for idx in range(2):
        tests = [{"kind": "decode", "fn": "parse_pcap", "hex": pcap_bins[(idx + k) % 4].hex(), "expected": pcap_parsed[(idx + k) % 4]} for k in range(4)]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-pcap-synth-{idx:02d}",
            split="train", fmt_name="pcap", oss_repo=ks, source_file="network/pcap.ksy",
            title=f"PCAP Dual-Endian Global & Packet Record Parser (variant {idx+1})",
            spec_excerpt=pcap_ksy,
            requirements="Implement `parse_pcap(data: bytes) -> dict` supporting both little-endian (`d4 c3 b2 a1`) and big-endian (`a1 b2 c3 d4`) PCAP files, returning `{endian, version, snaplen, linktype, packets}`.",
            gold_py=PY_PCAP_PARSER, synth_tests=tests, synth_entry="parse_pcap",
            thinking="Inspect magic uint32 to select `<` or `>` byte order, unpack global header, and loop over packet record headers + payloads until EOF.",
        ))

    # WAV, BMP, GIF (1 dissect + 1 synth each = 6 tasks -> brings kaitai total to 40!)
    wav_bins = [
        build_wav_bytes(44100, 2, 16, b"\x00\x01\xfe\xff\x10\x20\x30\x40"),
        build_wav_bytes(16000, 1, 8, b"\x80\x81\x7f\x80"),
        build_wav_bytes(48000, 2, 24, b"\x01\x02\x03\x04\x05\x06"),
        build_wav_bytes(8000, 1, 16, b"\x11\x22\x33\x44"),
    ]
    ns_w: dict[str, Any] = {}
    exec(PY_WAV_PARSER, ns_w)
    wav_parsed = [ns_w["parse_wav"](b) for b in wav_bins]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-tr-wav-dissect-00",
        split="train", fmt_name="wav", oss_repo=ks, source_file="media/wav.ksy",
        title="RIFF/WAVE PCM Audio Header & Chunk Table",
        raw_bytes=wav_bins[0], expected_json=wav_parsed[0],
        spec_notes="Decode little-endian RIFF/WAVE header, `fmt ` chunk, and `data` chunk size: `{riff_size, audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample, data_size}`.",
        thinking="Verify `RIFF` + little-endian size + `WAVE`. Walk subchunks (`fmt ` unpacking `<HHIIHH`, then `data` reading 4-byte PCM byte count).",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-tr-wav-synth-00",
        split="train", fmt_name="wav", oss_repo=ks, source_file="media/wav.ksy",
        title="RIFF/WAVE Header & Subchunk Parser",
        spec_excerpt=read_spec_excerpt(ks, "media/wav.ksy", 30),
        requirements="Implement `parse_wav(data: bytes) -> dict` returning `{riff_size, audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample, data_size}`.",
        gold_py=PY_WAV_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_wav", "hex": wav_bins[k].hex(), "expected": wav_parsed[k]} for k in range(4)],
        synth_entry="parse_wav",
        thinking="Validate RIFF/WAVE magic, iterate 8-byte chunk headers honoring even-byte padding (`csz & 1`), unpack `fmt ` PCM fields and record `data` length.",
    ))

    bmp_bins = [
        build_bmp_bytes(4, 2, 24, b"\xff\x00\x00" * 8),
        build_bmp_bytes(16, 16, 32, b"\x00\x11\x22\xff" * 4),
        build_bmp_bytes(8, 4, 8, b"\x00" * 32),
        build_bmp_bytes(32, 12, 24, b"\xaa\xbb\xcc" * 4),
    ]
    ns_b: dict[str, Any] = {}
    exec(PY_BMP_PARSER, ns_b)
    bmp_parsed = [ns_b["parse_bmp"](b) for b in bmp_bins]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-tr-bmp-dissect-00",
        split="train", fmt_name="bmp", oss_repo=ks, source_file="image/bmp.ksy",
        title="BMP BITMAPFILEHEADER + BITMAPINFOHEADER",
        raw_bytes=bmp_bins[0][:54], expected_json=bmp_parsed[0],
        spec_notes="Decode little-endian 14-byte BMP file header and 40-byte DIB header: `{file_size, pixel_offset, dib_size, width, height, planes, bpp, compression, image_size}`.",
        thinking="Verify `42 4d` (`BM`), unpack `<IHHI` at offset 2 for `file_size`/`pixel_offset`, then unpack `<IIIHHII` at offset 14 for DIB dimensions and color depth.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-tr-bmp-synth-00",
        split="train", fmt_name="bmp", oss_repo=ks, source_file="image/bmp.ksy",
        title="BMP File & DIB Header Parser",
        spec_excerpt=read_spec_excerpt(ks, "image/bmp.ksy", 30),
        requirements="Implement `parse_bmp(data: bytes) -> dict` returning `{file_size, pixel_offset, dib_size, width, height, planes, bpp, compression, image_size}`.",
        gold_py=PY_BMP_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_bmp", "hex": bmp_bins[k].hex(), "expected": bmp_parsed[k]} for k in range(4)],
        synth_entry="parse_bmp",
        thinking="Verify `BM` magic and unpack little-endian BITMAPFILEHEADER (offset 2) and BITMAPINFOHEADER (offset 14).",
    ))

    gif_bins = [
        build_gif_bytes(320, 200, 1, 7, 0, 1, 0, 0),
        build_gif_bytes(64, 64, 1, 5, 1, 2, 3, 15),
        build_gif_bytes(128, 96, 0, 7, 0, 0, 0, 0),
        build_gif_bytes(16, 16, 1, 3, 0, 0, 1, 49),
    ]
    ns_g: dict[str, Any] = {}
    exec(PY_GIF_PARSER, ns_g)
    gif_parsed = [ns_g["parse_gif_header"](b) for b in gif_bins]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-tr-gif-dissect-00",
        split="train", fmt_name="gif", oss_repo=ks, source_file="image/gif.ksy",
        title="GIF89a Logical Screen Descriptor & Packed Bitfields",
        raw_bytes=gif_bins[0], expected_json=gif_parsed[0],
        spec_notes="Decode GIF header & logical screen descriptor packed byte (bit7=`gct_flag`, bits6..4=`color_resolution_bits - 1`, bit3=`sort_flag`, bits2..0=`gct_size_code` where `gct_colors = 2^(code+1)` if `gct_flag` else 0). Output `{version, width, height, gct_flag, color_resolution_bits, sort_flag, gct_colors, bg_color_index, pixel_aspect_ratio}`.",
        thinking="Verify 6-byte `GIF89a`, unpack `<HHBBB` at offset 6, and split packed byte bitfields `(b>>7)&1`, `((b>>4)&7)+1`, `(b>>3)&1`, `b&7`.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-tr-gif-synth-00",
        split="train", fmt_name="gif", oss_repo=ks, source_file="image/gif.ksy",
        title="GIF87a/GIF89a Logical Screen Descriptor Parser",
        spec_excerpt=read_spec_excerpt(ks, "image/gif.ksy", 30),
        requirements="Implement `parse_gif_header(data: bytes) -> dict` returning `{version, width, height, gct_flag, color_resolution_bits, sort_flag, gct_colors, bg_color_index, pixel_aspect_ratio}`.",
        gold_py=PY_GIF_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_gif_header", "hex": gif_bins[k].hex(), "expected": gif_parsed[k]} for k in range(4)],
        synth_entry="parse_gif_header",
        thinking="Check `GIF87a`/`GIF89a` magic, unpack little-endian width/height/packed/bg/aspect, and decode the 4 bitfields inside `packed`.",
    ))

    # ---- 2. nanopb/nanopb (6 dissect + 6 synth = 12 Protobuf tasks) ----
    npb = "nanopb/nanopb"
    npb_spec = read_spec_excerpt(npb, "pb.h", 34)
    pb_cases: list[list[dict[str, Any]]] = [
        [{"field": 1, "wire_type": 0, "value": 150}, {"field": 2, "wire_type": 2, "value_hex": b"testing".hex()}],
        [{"field": 1, "wire_type": 0, "value": 300}, {"field": 3, "wire_type": 5, "value": 0xdeadbeef}, {"field": 4, "wire_type": 1, "value": 0x0102030405060708}],
        [{"field": 2, "wire_type": 2, "value_hex": b"wave28a".hex()}, {"field": 16, "wire_type": 0, "value": 16384}],
        [{"field": 1, "wire_type": 2, "value_hex": (pb_field_varint(1, 42) + pb_field_bytes(2, b"sub")).hex()}, {"field": 2, "wire_type": 0, "value": 1}],
        [{"field": 5, "wire_type": 2, "value_hex": (pb_varint(3) + pb_varint(270) + pb_varint(86942)).hex()}, {"field": 6, "wire_type": 5, "value": 42}],
        [{"field": 1, "wire_type": 0, "value": 0}, {"field": 2, "wire_type": 0, "value": 0xffffffff}, {"field": 3, "wire_type": 2, "value_hex": ""}],
    ]
    ns_pb: dict[str, Any] = {}
    exec(PY_PROTOBUF_CODEC, ns_pb)
    pb_wires = [ns_pb["encode_pb_wire"](c) for c in pb_cases]

    for idx in range(6):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-pb-dissect-{idx:02d}",
            split="train", fmt_name="protobuf", oss_repo=npb, source_file="pb_decode.c",
            title=f"Protobuf Wire Frame (#{idx+1})",
            raw_bytes=pb_wires[idx], expected_json=pb_cases[idx],
            spec_notes="Decode every Protobuf tag `(field << 3) | wire_type` (LEB128 varint). Output a JSON list of field objects: `{field, wire_type, value}` for wire_type 0 (varint), 1 (little-endian uint64), 5 (little-endian uint32), and `{field, wire_type: 2, value_hex}` for length-delimited bytes.",
            thinking=f"Scan Protobuf wire stream decoding LEB128 tag `(field << 3) | wire_type` and payload per wire type across {len(pb_cases[idx])} fields.",
        ))

    for idx in range(6):
        rot = [pb_cases[(idx + k) % 6] for k in range(5)]
        tests = [{"kind": "roundtrip", "encode_fn": "encode_pb_wire", "decode_fn": "decode_pb_wire", "input": c, "expected_hex": ns_pb["encode_pb_wire"](c).hex()} for c in rot]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-pb-synth-{idx:02d}",
            split="train", fmt_name="protobuf", oss_repo=npb, source_file="pb_encode.c",
            title=f"Protobuf Wire Frame Encoder & Decoder (variant {idx+1})",
            spec_excerpt=npb_spec,
            requirements="Implement `encode_pb_wire(fields: list) -> bytes` and `decode_pb_wire(data: bytes) -> list` supporting wire types 0 (LEB128 varint), 1 (fixed64 LE), 2 (length-delimited `value_hex`), and 5 (fixed32 LE).",
            gold_py=PY_PROTOBUF_CODEC, synth_tests=tests, synth_entry="encode_pb_wire, decode_pb_wire",
            thinking="Implement LEB128 varint encode/decode, pack `(field<<3)|wire_type`, and dispatch wire types 0/1/2/5 cleanly with exact little-endian fixed widths.",
        ))

    # ---- 3. intel/tinycbor (5 dissect + 5 synth = 10 CBOR tasks) ----
    tc = "intel/tinycbor"
    tc_spec = read_spec_excerpt(tc, "src/cbor.h", 34)
    cbor_cases = [
        {"id": 42, "ok": True, "tags": ["a", "bb"], "neg": -100},
        [0, 23, 24, 256, 65536, -1, -24, -1000],
        {"ver": 1, "meta": {"host": "node-1", "port": 8080}, "empty": None},
        {"ratio": 1.5, "flags": [True, False, None], "n": -500},
        {"k": "cbor", "arr": [[1, 2], [3, -4]], "big": 1000000},
    ]
    cbor_wires = [cbor_encode(x) for x in cbor_cases]
    for idx in range(5):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-cbor-dissect-{idx:02d}",
            split="train", fmt_name="cbor", oss_repo=tc, source_file="src/cborparser.c",
            title=f"CBOR RFC 8949 Encoded Data Item (#{idx+1})",
            raw_bytes=cbor_wires[idx], expected_json=cbor_cases[idx],
            spec_notes="Decode the RFC 8949 CBOR byte stream (major types 0=uint, 1=negint `-1-n`, 3=tstr, 4=array, 5=map, 7=simple/float64) directly to its equivalent JSON value.",
            thinking="Read initial byte `(major<<5)|ai` recursively: decode additional info 0..23 inline, 24/25/26/27 as 1/2/4/8-byte big-endian integers, major 1 as `-1-v`, `0xf4/f5/f6` as false/true/null, `0xfb` as IEEE float64.",
        ))
    for idx in range(5):
        rot = [cbor_cases[(idx + k) % 5] for k in range(5)]
        tests = [{"kind": "roundtrip", "encode_fn": "cbor_encode_value", "decode_fn": "cbor_decode_value", "input": x, "expected_hex": cbor_encode(x).hex()} for x in rot]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-cbor-synth-{idx:02d}",
            split="train", fmt_name="cbor", oss_repo=tc, source_file="src/cborencoder.c",
            title=f"CBOR RFC 8949 Encoder & Decoder (variant {idx+1})",
            spec_excerpt=tc_spec,
            requirements="Implement `cbor_encode_value(obj) -> bytes` and `cbor_decode_value(data: bytes)` handling ints (pos/neg), floats (float64 `0xfb`), bools, None, UTF-8 strings, lists, and dicts.",
            gold_py=PY_CBOR_CODEC, synth_tests=tests, synth_entry="cbor_encode_value, cbor_decode_value",
            thinking="Implement RFC 8949 canonical major-type header encoding (ai<24 inline, 24/25/26/27 big-endian) and recursive decoder for major types 0..7.",
        ))

    # ---- 4. msgpack/msgpack-c (5 dissect + 5 synth = 10 MessagePack tasks) ----
    mp = "msgpack/msgpack-c"
    mp_spec = read_spec_excerpt(mp, "include/msgpack/pack_template.h", 34)
    mp_cases = [
        {"ok": True, "n": 42, "neg": -12, "s": "hi"},
        [0, 127, 128, 300, -1, -32, -33, -1000],
        {"a": [1, 2, 3], "b": None, "c": False, "d": 2.5},
        {"msg": "msgpack-wave28a", "code": 70000, "err": -40000},
        [{"k": "v1"}, {"k": "v2", "x": 255}],
    ]
    mp_wires = [msgpack_encode(x) for x in mp_cases]
    for idx in range(5):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-msgpack-dissect-{idx:02d}",
            split="train", fmt_name="msgpack", oss_repo=mp, source_file="include/msgpack/unpack_template.h",
            title=f"MessagePack Wire Frame (#{idx+1})",
            raw_bytes=mp_wires[idx], expected_json=mp_cases[idx],
            spec_notes="Decode the MessagePack binary stream (fixint, fixmap, fixarray, fixstr, nil/bool, uint8/16/32, int8/16/32, float64, str8) to its exact JSON value.",
            thinking="Decode MessagePack type tag bytes: `0x00..0x7f` positive fixint, `0xe0..0xff` negative fixint, `0x80..0x8f` fixmap, `0x90..0x9f` fixarray, `0xa0..0xbf` fixstr, `0xc0/c2/c3` nil/false/true, `0xcb` float64, `0xcc..0xd2` big-endian integers.",
        ))
    for idx in range(5):
        rot = [mp_cases[(idx + k) % 5] for k in range(5)]
        tests = [{"kind": "roundtrip", "encode_fn": "msgpack_encode_value", "decode_fn": "msgpack_decode_value", "input": x, "expected_hex": msgpack_encode(x).hex()} for x in rot]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-msgpack-synth-{idx:02d}",
            split="train", fmt_name="msgpack", oss_repo=mp, source_file="include/msgpack/pack_template.h",
            title=f"MessagePack Encoder & Decoder (variant {idx+1})",
            spec_excerpt=mp_spec,
            requirements="Implement `msgpack_encode_value(obj) -> bytes` and `msgpack_decode_value(data: bytes)` supporting None, bool, int, float64, UTF-8 str, list, and dict.",
            gold_py=PY_MSGPACK_CODEC, synth_tests=tests, synth_entry="msgpack_encode_value, msgpack_decode_value",
            thinking="Emit shortest canonical MessagePack tag bytes (fixint/fixstr/fixarray/fixmap and big-endian numeric tags) and parse recursively.",
        ))

    # ---- 5. madler/zlib (4 dissect + 4 synth = 8 GZIP & ZLIB tasks) ----
    zl = "madler/zlib"
    zl_spec = read_spec_excerpt(zl, "zlib.h", 34)
    gz_frames = [
        build_gzip_frame(b"hello zlib oss!", filename="hello.txt", mtime=1700000100, os_byte=3),
        build_gzip_frame(b"wave28a-gzip-extra", filename="data.bin", extra=b"AB\x02\x00\xca\xfe", comment="oss-test", mtime=1700000200, os_byte=3),
        build_gzip_frame(b"0123456789" * 2, filename="nums.log", mtime=0, os_byte=0),
        build_gzip_frame(b"compressed-payload", comment="c1", mtime=1711111111, os_byte=19),
    ]
    ns_gz: dict[str, Any] = {}
    exec(PY_GZIP_PARSER, ns_gz)
    gz_parsed = [ns_gz["parse_gzip_frame"](b) for b in gz_frames]

    zl_streams = [
        zlib.compress(b"zlib header adler32 check!", level=6),
        zlib.compress(b"fast-level-1-payload", level=1),
        zlib.compress(b"best-level-9-payload-0123456789", level=9),
        zlib.compress(b"", level=6),
    ]
    ns_zl: dict[str, Any] = {}
    exec(PY_ZLIB_CODEC, ns_zl)
    zl_parsed = [ns_zl["parse_zlib_stream"](b) for b in zl_streams]

    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-gzip-dissect-{idx:02d}",
            split="train", fmt_name="gzip", oss_repo=zl, source_file="gzread.c",
            title=f"GZIP RFC 1952 Frame with Optional Header Fields & CRC32 Trailer (#{idx+1})",
            raw_bytes=gz_frames[idx], expected_json=gz_parsed[idx],
            spec_notes="Decode GZIP RFC 1952 header (`method`, `flags`, `mtime`, `os`, `extra_hex`, `filename`, `comment`), inflate raw DEFLATE payload (`payload_hex`), and verify trailer (`crc32` as `0x........`, `crc_valid`, `isize`).",
            thinking=f"Verify `1f 8b` magic, CM=8, flags=`0x{gz_parsed[idx]['flags']:02x}`. Parse optional FEXTRA/FNAME/FCOMMENT fields, decompress raw DEFLATE payload, and check little-endian 8-byte CRC32+ISIZE trailer.",
        ))
    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-tr-zlib-dissect-{idx:02d}",
            split="train", fmt_name="zlib", oss_repo=zl, source_file="inflate.c",
            title=f"ZLIB RFC 1950 Stream Header & Adler-32 Trailer (#{idx+1})",
            raw_bytes=zl_streams[idx], expected_json=zl_parsed[idx],
            spec_notes="Decode 2-byte RFC 1950 header (`cm`, `cinfo`, `fdict`, `flevel`, `fcheck_valid` where `(cmf*256+flg)%31 == 0`) and big-endian 4-byte `adler32` (`0x........`), `adler_valid`, `payload_len`.",
            thinking=f"Split byte 0 (`cm={zl_parsed[idx]['cm']}`, `cinfo={zl_parsed[idx]['cinfo']}`) and byte 1 (`fdict`, `flevel`, FCHECK mod-31). Check big-endian trailing Adler-32 checksum `{zl_parsed[idx]['adler32']}`.",
        ))
    for idx in range(2):
        tests = [{"kind": "decode", "fn": "parse_gzip_frame", "hex": gz_frames[(idx + k) % 4].hex(), "expected": gz_parsed[(idx + k) % 4]} for k in range(4)]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-gzip-synth-{idx:02d}",
            split="train", fmt_name="gzip", oss_repo=zl, source_file="gzwrite.c",
            title=f"GZIP RFC 1952 Frame Parser & CRC32 Verifier (variant {idx+1})",
            spec_excerpt=zl_spec,
            requirements="Implement `parse_gzip_frame(data: bytes) -> dict` (using raw `zlib.decompress(body, -15)` and `zlib.crc32`, NOT the `gzip` module) returning `{method, flags, mtime, os, extra_hex, filename, comment, crc32, crc_valid, isize, payload_hex}`.",
            gold_py=PY_GZIP_PARSER, synth_tests=tests, synth_entry="parse_gzip_frame",
            thinking="Validate `1f 8b` magic, unpack 10-byte header `<BBIBB`, conditionally parse FEXTRA/FNAME/FCOMMENT/FHCRC, inflate with `wbits=-15`, and verify `<II` CRC32 and ISIZE.",
        ))
    for idx in range(2):
        tests = [{"kind": "decode", "fn": "parse_zlib_stream", "hex": zl_streams[(idx + k) % 4].hex(), "expected": zl_parsed[(idx + k) % 4]} for k in range(4)]
        tasks.append(_make_synth_task(
            task_id=f"w28a-bin-tr-zlib-synth-{idx:02d}",
            split="train", fmt_name="zlib", oss_repo=zl, source_file="adler32.c",
            title=f"ZLIB RFC 1950 Header & Adler-32 Verifier (variant {idx+1})",
            spec_excerpt=zl_spec,
            requirements="Implement `parse_zlib_stream(data: bytes) -> dict` returning `{cm, cinfo, fdict, flevel, fcheck_valid, adler32, adler_valid, payload_len}`.",
            gold_py=PY_ZLIB_CODEC, synth_tests=tests, synth_entry="parse_zlib_stream",
            thinking="Unpack CMF/FLG nibbles and bitfields, check `(cmf*256+flg)%31 == 0`, decompress payload, and verify big-endian trailing `zlib.adler32`.",
        ))

    assert len(tasks) == 80, f"Expected 80 Track 3 train tasks, got {len(tasks)}"
    return tasks


def build_track3_eval_specs() -> list[BinTaskSpec]:
    """Build 18 Track 3 Eval tasks (9 dissect + 9 synth) across 7 strictly eval-only OSS repos."""
    tasks: list[BinTaskSpec] = []
    real_pngs = load_real_repo_pngs(14)

    # 1. eliben/pyelftools (ELF64: 2 dissect + 1 synth = 3)
    pe = "eliben/pyelftools"
    pe_spec = read_spec_excerpt(pe, "elftools/elf/structs.py", 32)
    ev_elfs = [
        build_real_elf64_bytes("unsigned long hash_ev(unsigned long x) { return (x * 11400714819323198485ULL) >> 32; }\nconst int ro_vals[3] = {10,20,30};\n"),
        build_real_elf64_bytes("int eval_poly(int x) { return ((3*x + 2)*x + 1); }\n"),
        build_real_elf64_bytes("unsigned int swap_pair(unsigned int x) { return ((x & 0xff00ff00U) >> 8) | ((x & 0x00ff00ffU) << 8); }\n"),
        build_real_elf64_bytes("long abs_diff(long a, long b) { return a > b ? a - b : b - a; }\n"),
    ]
    ev_ep = [parse_elf64_header_and_sections(b) for b in ev_elfs]
    for idx in range(2):
        ep = ev_ep[idx]
        exp = {k: ep[k] for k in ("ei_class", "ei_data", "e_type", "e_machine", "e_entry", "e_phoff", "e_shoff", "e_ehsize", "e_shentsize", "e_shnum", "e_shstrndx")}
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-ev-elf64-dissect-{idx:02d}",
            split="eval", fmt_name="elf64", oss_repo=pe, source_file="elftools/elf/structs.py",
            title=f"ELF64 Header Dissection (eval gcc -O2 object #{idx+1})",
            raw_bytes=ev_elfs[idx][:64], expected_json=exp,
            spec_notes="Extract the 64-byte ELF64 `Ehdr` fields: `ei_class`, `ei_data`, `e_type`, `e_machine`, `e_entry`, `e_phoff`, `e_shoff`, `e_ehsize`, `e_shentsize`, `e_shnum`, `e_shstrndx`.",
            thinking=f"Verify `7f 45 4c 46`, class=2, data=1 (LE), unpack `<HHIQQQIHHHHHH` at offset 16 -> `e_machine={ep['e_machine']}`, `e_shoff={ep['e_shoff']}`, `e_shnum={ep['e_shnum']}`, `e_shstrndx={ep['e_shstrndx']}`.",
        ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-elf64-synth-00",
        split="eval", fmt_name="elf64", oss_repo=pe, source_file="elftools/elf/elffile.py",
        title="ELF64 Header & Section Table Parser (Eval)",
        spec_excerpt=pe_spec,
        requirements="Implement `parse_elf64(data: bytes) -> dict` returning `{ei_class, ei_data, e_type, e_machine, e_entry, e_shnum, e_shstrndx, sections}` with section names resolved via `.shstrtab`.",
        gold_py=PY_ELF64_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_elf64", "hex": ev_elfs[k].hex(), "expected": {m: ev_ep[k][m] for m in ("ei_class", "ei_data", "e_type", "e_machine", "e_entry", "e_shnum", "e_shstrndx", "sections")}} for k in range(4)],
        synth_entry="parse_elf64",
        thinking="Validate ELF64 magic, unpack Ehdr at offset 16, locate `.shstrtab`, and unpack all `e_shnum` section headers with ASCII names.",
    ))

    # 2. lvandeve/lodepng (PNG: 1 dissect + 2 synth = 3)
    lp = "lvandeve/lodepng"
    lp_spec = read_spec_excerpt(lp, "lodepng.h", 32)
    ev_pngs = [make_compact_png_from_real(real_pngs[7 + i][1], ("Comment", f"eval-{i}") if i % 2 == 0 else None) for i in range(4)]
    ev_pp = [parse_png_chunks(b) for b in ev_pngs]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-ev-png-dissect-00",
        split="eval", fmt_name="png", oss_repo=lp, source_file="lodepng.h",
        title=f"PNG IHDR & Chunks Dissection ({real_pngs[7][0]})",
        raw_bytes=ev_pngs[0], expected_json=ev_pp[0],
        spec_notes="Decode PNG signature, `IHDR` fields, and chunk table (`type`, `length`, `crc32`, `crc_valid`). Output `{\"ihdr\": {...}, \"chunks\": [...]}`.",
        thinking="Verify PNG 8-byte signature, walk big-endian chunks, unpack 13-byte IHDR, and validate each chunk CRC32 over `type || data`.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-png-synth-00",
        split="eval", fmt_name="png", oss_repo=lp, source_file="lodepng.h",
        title="PNG IHDR & Chunk CRC32 Parser (Eval)",
        spec_excerpt=lp_spec,
        requirements="Implement `parse_png(data: bytes) -> dict` returning `{ihdr, chunks}` with exact CRC-32 validation.",
        gold_py=PY_PNG_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_png", "hex": ev_pngs[k].hex(), "expected": ev_pp[k]} for k in range(4)],
        synth_entry="parse_png",
        thinking="Verify PNG signature, iterate big-endian chunks, decode IHDR with `>IIBBBBB`, and validate `zlib.crc32(type + data)`.",
    ))
    ev_chunks = [
        {"type": "IHDR", "data_hex": struct.pack(">IIBBBBB", 640, 480, 8, 2, 0, 0, 0).hex()},
        {"type": "tEXt", "data_hex": b"Title\x00EvalPNG".hex()},
        {"type": "sRGB", "data_hex": "00"},
        {"type": "IEND", "data_hex": ""},
    ]
    ev_chunk_tests = []
    for ci in ev_chunks:
        ct, cd = ci["type"].encode("ascii"), bytes.fromhex(ci["data_hex"])
        crc = zlib.crc32(ct + cd) & 0xffffffff
        wire = struct.pack(">I", len(cd)) + ct + cd + struct.pack(">I", crc)
        ev_chunk_tests.append({
            "kind": "roundtrip", "encode_fn": "encode_png_chunk", "decode_fn": "decode_png_chunk",
            "input": ci, "expected_hex": wire.hex(),
            "expected_decoded": {"type": ci["type"], "length": len(cd), "data_hex": ci["data_hex"], "crc32": f"0x{crc:08x}", "crc_valid": True},
        })
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-png-synth-01",
        split="eval", fmt_name="png", oss_repo=lp, source_file="lodepng.h",
        title="PNG Chunk Encoder & Decoder Round-Trip (Eval)",
        spec_excerpt=lp_spec,
        requirements="Implement `encode_png_chunk(chunk: dict) -> bytes` and `decode_png_chunk(raw: bytes) -> dict` returning `{type, length, data_hex, crc32, crc_valid}`.",
        gold_py=PY_PNG_CHUNK_CODEC, synth_tests=ev_chunk_tests, synth_entry="encode_png_chunk, decode_png_chunk",
        thinking="Encode big-endian chunk length, ASCII type, payload, and IEEE CRC-32; decode inversely and verify CRC-32.",
    ))

    # 3. kuba--/zip (ZIP: 1 dissect + 1 synth = 2)
    kz = "kuba--/zip"
    kz_spec = read_spec_excerpt(kz, "src/zip.h", 32)
    ev_zips = [
        build_real_zip_bytes([("eval.c", b"int ev(){return 9;}\n", zipfile.ZIP_DEFLATED), ("note.txt", b"zip-eval", zipfile.ZIP_STORED)], comment=b"eval-zip"),
        build_real_zip_bytes([("only.bin", b"\xde\xad\xbe\xef", zipfile.ZIP_STORED)], comment=b""),
        build_real_zip_bytes([("a.h", b"#pragma once\n", zipfile.ZIP_STORED), ("b.h", b"typedef int t;\n", zipfile.ZIP_DEFLATED)], comment=b"hdrs"),
        build_real_zip_bytes([("zero.dat", b"", zipfile.ZIP_STORED)], comment=b"z"),
    ]
    ev_zp = [parse_zip_structure(b) for b in ev_zips]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-ev-zip-dissect-00",
        split="eval", fmt_name="zip", oss_repo=kz, source_file="src/zip.c",
        title="ZIP Central Directory, EOCD & DOS Timestamps (Eval)",
        raw_bytes=ev_zips[0], expected_json=ev_zp[0],
        spec_notes="Locate EOCD (`PK\\x05\\x06`) and decode all Central Directory headers (`PK\\x01\\x02`) into `{entry_count, cd_size, cd_offset, comment, entries}`.",
        thinking="Find `50 4b 05 06`, unpack CD offset/size/count, walk `50 4b 01 02` entries decoding CRC32, sizes, local header offset, and DOS timestamp bitfields.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-zip-synth-00",
        split="eval", fmt_name="zip", oss_repo=kz, source_file="src/zip.h",
        title="ZIP Central Directory & EOCD Parser (Eval)",
        spec_excerpt=kz_spec,
        requirements="Implement `parse_zip_directory(data: bytes) -> dict` returning `{entry_count, cd_size, cd_offset, comment, entries}`.",
        gold_py=PY_ZIP_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_zip_directory", "hex": ev_zips[k].hex(), "expected": ev_zp[k]} for k in range(4)],
        synth_entry="parse_zip_directory",
        thinking="Search backwards for `PK\\x05\\x06`, unpack central directory metadata, and iterate `PK\\x01\\x02` entries decoding little-endian fields and DOS bitfields.",
    ))

    # 4. rthalley/dnspython (DNS: 2 dissect + 1 synth = 3)
    dp = "rthalley/dnspython"
    dp_spec = read_spec_excerpt(dp, "dns/message.py", 32)
    ev_dns = [
        build_dns_packet(0x2026, 0x8180, [("svc.eval.org", 1, 1)], [("svc.eval.org", 1, 1, 180, bytes([203, 0, 113, 42]))]),
        build_dns_packet(0x90a1, 0x8580, [("edge.bench.net", 1, 1)], [
            ("edge.bench.net", 5, 1, 90, b"\x04orig\xc0\x11"),
            ("orig.bench.net", 1, 1, 45, bytes([192, 0, 2, 11])),
        ]),
        build_dns_packet(0x3344, 0x8180, [("spf.eval.io", 16, 1)], [("spf.eval.io", 16, 1, 300, b"\x09eval-ok=1")]),
        build_dns_packet(0x5566, 0x8180, [("mx.eval.dev", 15, 1)], [("mx.eval.dev", 15, 1, 900, struct.pack(">H", 20) + b"\x04mail\xc0\x0f")]),
    ]
    ev_dp = [parse_dns_packet(p) for p in ev_dns]
    for idx in range(2):
        tasks.append(_make_dissect_task(
            task_id=f"w28a-bin-ev-dns-dissect-{idx:02d}",
            split="eval", fmt_name="dns", oss_repo=dp, source_file="dns/wire.py",
            title=f"DNS RFC 1035 Wire Packet Dissection (Eval #{idx+1})",
            raw_bytes=ev_dns[idx], expected_json=ev_dp[idx],
            spec_notes="Decode DNS header bitfields (`txid`, `qr`, `opcode`, `aa`, `tc`, `rd`, `ra`, `rcode`), `questions`, and `answers` (resolving `0xC0xx` compression pointers).",
            thinking="Unpack big-endian 12-byte header, decode flag bitfields, parse labels and `0xC0` compression pointers for questions and answers.",
        ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-dns-synth-00",
        split="eval", fmt_name="dns", oss_repo=dp, source_file="dns/message.py",
        title="DNS Wire Packet & Compression Pointer Parser (Eval)",
        spec_excerpt=dp_spec,
        requirements="Implement `parse_dns_packet(data: bytes) -> dict` decoding header bitfields, questions, and answers (including `0xC0xx` compression pointers and A/CNAME/TXT/MX RDATA).",
        gold_py=PY_DNS_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_dns_packet", "hex": ev_dns[k].hex(), "expected": ev_dp[k]} for k in range(4)],
        synth_entry="parse_dns_packet",
        thinking="Unpack 12-byte big-endian header, resolve compressed DNS names via `0xC0xx` pointers, and decode typed answer RDATA.",
    ))

    # 5. agronholm/cbor2 (CBOR: 1 dissect + 2 synth = 3)
    c2 = "agronholm/cbor2"
    c2_spec = read_spec_excerpt(c2, "src/cbor2/_decoder.py", 32)
    ev_cbor_vals = [
        {"eval": True, "count": 512, "delta": -77, "items": ["x", "yz"]},
        [1, -1, 255, -256, 65536, None, False],
        {"score": 3.25, "nested": {"k": "v", "n": 0}},
        {"arr": [10, 20, -30], "ok": True},
    ]
    ev_cbor_wires = [cbor_encode(x) for x in ev_cbor_vals]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-ev-cbor-dissect-00",
        split="eval", fmt_name="cbor", oss_repo=c2, source_file="src/cbor2/_decoder.py",
        title="CBOR RFC 8949 Encoded Object Dissection (Eval)",
        raw_bytes=ev_cbor_wires[0], expected_json=ev_cbor_vals[0],
        spec_notes="Decode the RFC 8949 CBOR byte stream directly to its exact JSON value.",
        thinking="Decode CBOR map header `0xa4`, then recursively decode text keys and uint/negint/bool/array values.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-cbor-synth-00",
        split="eval", fmt_name="cbor", oss_repo=c2, source_file="src/cbor2/_encoder.py",
        title="CBOR RFC 8949 Round-Trip Encoder & Decoder (Eval)",
        spec_excerpt=c2_spec,
        requirements="Implement `cbor_encode_value(obj) -> bytes` and `cbor_decode_value(data: bytes)` for RFC 8949 canonical CBOR.",
        gold_py=PY_CBOR_CODEC,
        synth_tests=[{"kind": "roundtrip", "encode_fn": "cbor_encode_value", "decode_fn": "cbor_decode_value", "input": x, "expected_hex": cbor_encode(x).hex()} for x in ev_cbor_vals],
        synth_entry="cbor_encode_value, cbor_decode_value",
        thinking="Implement canonical major-type header encoding (0..7) and recursive CBOR decoding.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-cbor-synth-01",
        split="eval", fmt_name="cbor", oss_repo=c2, source_file="src/cbor2/_decoder.py",
        title="CBOR RFC 8949 Tagged & Binary Stream Decoder (Eval)",
        spec_excerpt=c2_spec,
        requirements="Implement `cbor_decode_value(data: bytes)` supporting major types 0..7 including byte strings (`hex` str) and semantic tags (`{\"tag\": int, \"value\": ...}`).",
        gold_py=PY_CBOR_CODEC,
        synth_tests=[
            {"kind": "decode", "fn": "cbor_decode_value", "hex": cbor_encode(("__tag__", (1, 1700000000))).hex(), "expected": {"tag": 1, "value": 1700000000}},
            {"kind": "decode", "fn": "cbor_decode_value", "hex": cbor_encode(b"\xde\xad\xbe\xef").hex(), "expected": "deadbeef"},
            {"kind": "decode", "fn": "cbor_decode_value", "hex": cbor_encode({"t": ("__tag__", (0, "2026-01-01")), "b": b"\x01\x02"}).hex(), "expected": {"t": {"tag": 0, "value": "2026-01-01"}, "b": "0102"}},
            {"kind": "decode", "fn": "cbor_decode_value", "hex": ev_cbor_wires[2].hex(), "expected": ev_cbor_vals[2]},
        ],
        synth_entry="cbor_decode_value",
        thinking="Extend CBOR decoding to handle major type 2 byte strings (returned as lowercase hex) and major type 6 semantic tags (`{tag, value}`).",
    ))

    # 6. protobuf-c/protobuf-c (Protobuf: 1 dissect + 1 synth = 2)
    pbc = "protobuf-c/protobuf-c"
    pbc_spec = read_spec_excerpt(pbc, "protobuf-c/protobuf-c.h", 32)
    ns_pb: dict[str, Any] = {}
    exec(PY_PROTOBUF_CODEC, ns_pb)
    ev_pb_cases = [
        [{"field": 1, "wire_type": 0, "value": 2048}, {"field": 2, "wire_type": 2, "value_hex": b"eval-pb".hex()}, {"field": 3, "wire_type": 5, "value": 0x12345678}],
        [{"field": 7, "wire_type": 1, "value": 0xfeedfacecafebeef}, {"field": 8, "wire_type": 0, "value": 1}],
        [{"field": 1, "wire_type": 2, "value_hex": (pb_field_varint(1, 99) + pb_field_fixed32(2, 7)).hex()}],
        [{"field": 20, "wire_type": 0, "value": 999999}, {"field": 21, "wire_type": 2, "value_hex": "00ff"}],
    ]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-ev-pb-dissect-00",
        split="eval", fmt_name="protobuf", oss_repo=pbc, source_file="protobuf-c/protobuf-c.c",
        title="Protobuf Wire Frame Dissection (Eval)",
        raw_bytes=ns_pb["encode_pb_wire"](ev_pb_cases[0]), expected_json=ev_pb_cases[0],
        spec_notes="Decode all Protobuf fields into a JSON list of `{field, wire_type, value}` (wire types 0/1/5) or `{field, wire_type: 2, value_hex}`.",
        thinking="Decode LEB128 tag `(field<<3)|wire_type` sequentially for varint, length-delimited bytes, and little-endian fixed32.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-pb-synth-00",
        split="eval", fmt_name="protobuf", oss_repo=pbc, source_file="protobuf-c/protobuf-c.c",
        title="Protobuf Wire Frame Encoder & Decoder (Eval)",
        spec_excerpt=pbc_spec,
        requirements="Implement `encode_pb_wire(fields: list) -> bytes` and `decode_pb_wire(data: bytes) -> list` supporting wire types 0, 1, 2, and 5.",
        gold_py=PY_PROTOBUF_CODEC,
        synth_tests=[{"kind": "roundtrip", "encode_fn": "encode_pb_wire", "decode_fn": "decode_pb_wire", "input": c, "expected_hex": ns_pb["encode_pb_wire"](c).hex()} for c in ev_pb_cases],
        synth_entry="encode_pb_wire, decode_pb_wire",
        thinking="Encode/decode LEB128 varints, tag fields, little-endian fixed32/fixed64, and length-prefixed byte payloads.",
    ))

    # 7. nalgeon/sqlean (SQLite3: 1 dissect + 1 synth = 2)
    sq = "nalgeon/sqlean"
    sq_spec = read_spec_excerpt(sq, "src/sqlite3-crypto.c", 32) or "SQLite3 100-byte big-endian database header (offsets 0..99)."
    ev_sq_dbs = [
        build_real_sqlite3_db(page_size=4096, user_version=28, application_id=0x4556414c, wal=True),
        build_real_sqlite3_db(page_size=1024, user_version=5, application_id=0x01020304),
        build_real_sqlite3_db(page_size=2048, user_version=77, application_id=0xaabbccdd),
        build_real_sqlite3_db(page_size=512, user_version=0, application_id=0),
    ]
    ev_sq_p = [parse_sqlite3_header(b[:100]) for b in ev_sq_dbs]
    tasks.append(_make_dissect_task(
        task_id="w28a-bin-ev-sqlite-dissect-00",
        split="eval", fmt_name="sqlite3", oss_repo=sq, source_file="src/sqlite3-crypto.c",
        title="SQLite3 100-Byte Database Header Dissection (Eval, WAL mode)",
        raw_bytes=ev_sq_dbs[0][:100], expected_json=ev_sq_p[0],
        spec_notes="Decode the big-endian 100-byte SQLite3 database header into `{page_size, write_version, read_version, file_change_counter, db_size_pages, schema_cookie, schema_format, text_encoding, user_version, application_id, sqlite_version_number}`.",
        thinking="Verify `SQLite format 3\\x00`, decode big-endian page size at 16..17, WAL write/read versions at 18..19, and uint32 metadata fields at 24..99.",
    ))
    tasks.append(_make_synth_task(
        task_id="w28a-bin-ev-sqlite-synth-00",
        split="eval", fmt_name="sqlite3", oss_repo=sq, source_file="src/sqlite3-crypto.c",
        title="SQLite3 100-Byte Database Header Parser (Eval)",
        spec_excerpt=sq_spec,
        requirements="Implement `parse_sqlite3_header(data: bytes) -> dict` returning `{page_size, write_version, read_version, file_change_counter, db_size_pages, schema_cookie, schema_format, text_encoding, user_version, application_id, sqlite_version_number}`.",
        gold_py=PY_SQLITE_PARSER,
        synth_tests=[{"kind": "decode", "fn": "parse_sqlite3_header", "hex": ev_sq_dbs[k][:100].hex(), "expected": ev_sq_p[k]} for k in range(4)],
        synth_entry="parse_sqlite3_header",
        thinking="Validate SQLite3 magic, decode big-endian page size (with 1 -> 65536 rule), version bytes, and uint32 header metadata fields.",
    ))

    assert len(tasks) == 18, f"Expected 18 Track 3 eval tasks, got {len(tasks)}"
    return tasks
