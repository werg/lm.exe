#!/usr/bin/env python3
"""Wave 33 Rust Real-OSS Bridge Side-Effect Task Builder (22 train / 4 eval across 6 disjoint MIT/Apache-2.0 crates).

Train repos (6 + 6 + 6 + 4 = 22 rows, 11 counterfactual pairs):
  1. BurntSushi/byteorder   (Unlicense/MIT) - Big/Little-endian binary encoding
  2. allan2/dotenvy         (MIT)           - .env file parser & iterator
  3. nullus157/bs58-rs      (Apache-2.0)    - Base58 Bitcoin/Flickr codec
  4. ogham/rust-ansi-term   (MIT)           - ANSI terminal style/color formatter

Eval repos (2 + 2 = 4 rows, 2 counterfactual pairs):
  5. bluss/either           (Apache-2.0)    - Polymorphic Either<L, R> combinators & iterators
  6. Manishearth/tinystr    (Apache-2.0)    - Inline ASCII stack-packed TinyStr codec
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wave27b_oss_lib import sanitize_rust_crate_file_v2
from wave33_common import (
    build_and_export_bridge_task,
    ensure_oss_repo,
    verify_pair_divergence,
)

RUST_HTTP_HELPER = r'''use std::io::{Read, Write};
use std::net::TcpStream;

pub fn http_request(base: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let hostport = base.strip_prefix("http://").unwrap_or(base);
    let mut stream = TcpStream::connect(hostport).expect("connect");
    let req = match body {
        Some(b) => format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, hostport, b.len(), b
        ),
        None => format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            method, path, hostport
        ),
    };
    stream.write_all(req.as_bytes()).expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_out = raw.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    (status, body_out)
}
'''


def _load_rust_crate(
    repo: str,
    src_rels: list[str],
    *,
    src_prefix: str = "src/",
    crate_mod: str = "vendor",
    extra_replacements: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[dict[str, str], dict[str, Any], list[str]]:
    rdir, meta = ensure_oss_repo("rust", repo)
    out: dict[str, str] = {}
    for rel in src_rels:
        fp = rdir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Rust file {rel} in {repo}")
        raw = fp.read_text(encoding="utf-8", errors="replace")
        sub = rel[len(src_prefix):] if rel.startswith(src_prefix) else rel
        dest = f"src/{crate_mod}/mod.rs" if sub == "lib.rs" else f"src/{crate_mod}/{sub}"
        out[dest] = sanitize_rust_crate_file_v2(
            raw,
            crate_mod=crate_mod,
            strip_tests=True,
            extra_replacements=(extra_replacements or {}).get(rel),
        )
    return out, meta, sorted(src_rels)


def _export_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    split: str,
    pair_id: str,
    features: list[str],
) -> list[dict[str, Any]]:
    row_a = build_and_export_bridge_task(
        task_a,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="a",
        features=features,
    )
    row_b = build_and_export_bridge_task(
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="b",
        features=features,
    )
    verify_pair_divergence(row_a, row_b)
    return [row_a, row_b]


# ---------------------------------------------------------------------------
# 1. BurntSushi/byteorder (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_byteorder() -> list[dict[str, Any]]:
    repo = "BurntSushi/byteorder"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        ["src/lib.rs", "src/io.rs"],
        crate_mod="vendor",
        extra_replacements={
            "src/lib.rs": [
                ("#[cfg(feature = \"std\")]\nmod io;", "pub mod io;"),
                ("#[cfg(feature = \"std\")]\npub use crate::vendor::io::", "pub use crate::vendor::io::"),
                ("#[cfg(feature = \"std\")]", ""),
                ("extern crate core;", ""),
            ],
            "src/io.rs": [
                ("#[cfg(feature = \"std\")]", ""),
            ],
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''mod app_http;
mod vendor;

use std::env;
use std::fs;
use vendor::{BigEndian, ByteOrder, LittleEndian};

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let endian = env::var("ENDIAN").unwrap_or_else(|_| "be".to_string());
    let local_raw = fs::read_to_string("data/nums.txt").unwrap();
    let (_, remote_str) = app_http::http_request(&base, "GET", &format!("/v1/val?endian={}", endian), None);

    let mut nums: Vec<u32> = local_raw
        .lines()
        .filter_map(|l| l.trim().parse::<u32>().ok())
        .collect();
    nums.push(remote_str.trim().parse::<u32>().unwrap());

    let mut buf = vec![0u8; nums.len() * 4];
    for (i, &n) in nums.iter().enumerate() {
        if endian == "le" {
            LittleEndian::write_u32(&mut buf[i * 4..(i + 1) * 4], n);
        } else {
            BigEndian::write_u32(&mut buf[i * 4..(i + 1) * 4], n);
        }
    }
    let hex = hex_encode(&buf);
    fs::create_dir_all("out").unwrap();
    fs::write("out/frame.hex", format!("{}\n", hex)).unwrap();
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/frame-ack", Some(&hex));
    let _ = fs::remove_file("locks/bo.lock");
    println!("BO_OK endian={} count={} hex={} ack={}", endian, nums.len(), hex, ack.trim());
}
'''
    files1 = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "ENDIAN": "be"},
        "fs": {"data/nums.txt": "258\n65535\n", "locks/bo.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rs-byteorder-cli-a",
            "family": "w33-rs-byteorder-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/val", "query": {"endian": "be"}, "status": 200, "body": "16909060"},
                {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ok-be"},
            ],
        },
        {
            "id": "w33-rs-byteorder-cli-b",
            "family": "w33-rs-byteorder-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "ENDIAN": "le"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/val", "query": {"endian": "le"}, "status": 200, "body": "16909060"},
                {"method": "POST", "path": "/v1/frame-ack", "status": 200, "body": "ok-le"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-byteorder-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI binary header decoder from hex file (ReadBytesExt)
    main_cli2 = r'''mod vendor;

use std::env;
use std::fs;
use std::io::Cursor;
use vendor::{BigEndian, LittleEndian, ReadBytesExt};

fn decode_hex(s: &str) -> Vec<u8> {
    let b = s.trim().as_bytes();
    (0..b.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(std::str::from_utf8(&b[i..i + 2]).unwrap(), 16).unwrap())
        .collect()
}

fn main() {
    let mode = env::args().nth(1).unwrap_or_else(|| "be".to_string());
    let hex_str = fs::read_to_string("in/pkt.hex").unwrap();
    let bytes = decode_hex(&hex_str);
    let mut cur = Cursor::new(bytes);
    let (hdr, payload) = if mode == "le" {
        (cur.read_u16::<LittleEndian>().unwrap(), cur.read_u32::<LittleEndian>().unwrap())
    } else {
        (cur.read_u16::<BigEndian>().unwrap(), cur.read_u32::<BigEndian>().unwrap())
    };
    fs::create_dir_all("out").unwrap();
    let summary = format!("mode={} hdr={} payload={}\n", mode, hdr, payload);
    fs::write("out/decoded.txt", &summary).unwrap();
    let _ = fs::remove_file("in/pkt.lock");
    print!("PKT_OK {}", summary);
}
'''
    files2 = {**vendor_files, "src/main.rs": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-byteorder-pkt-a",
            "family": "w33-rs-byteorder-pkt",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": ["be"],
            "stdin": "",
            "initialWorld": {"fs": {"in/pkt.hex": "010200010203\n", "in/pkt.lock": "1"}},
        },
        {
            "id": "w33-rs-byteorder-pkt-b",
            "family": "w33-rs-byteorder-pkt",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": ["le"],
            "stdin": "",
            "initialWorld": {"fs": {"in/pkt.hex": "010200010203\n", "in/pkt.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-byteorder-pkt",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''mod vendor;

use std::fs;
use vendor::{BigEndian, ByteOrder, LittleEndian};

pub fn pack_u64(in_path: String, out_path: String, little: bool) -> String {
    let n: u64 = fs::read_to_string(&in_path).unwrap().trim().parse().unwrap();
    let mut buf = [0u8; 8];
    if little {
        LittleEndian::write_u64(&mut buf, n);
    } else {
        BigEndian::write_u64(&mut buf, n);
    }
    let hex: String = buf.iter().map(|b| format!("{:02x}", b)).collect();
    if let Some(p) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(&out_path, format!("{}\n", hex)).unwrap();
    hex
}
'''
    files3 = {**vendor_files, "src/main.rs": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-byteorder-fn-a",
            "family": "w33-rs-byteorder-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "pack_u64",
            "files": files3,
            "args": ["in/v.txt", "out/v.hex", False],
            "initialWorld": {"fs": {"in/v.txt": "72623859790382856\n"}},
        },
        {
            "id": "w33-rs-byteorder-fn-b",
            "family": "w33-rs-byteorder-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "pack_u64",
            "files": files3,
            "args": ["in/v.txt", "out/v.hex", True],
            "initialWorld": {"fs": {"in/v.txt": "72623859790382856\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-byteorder-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. allan2/dotenvy (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_dotenvy() -> list[dict[str, Any]]:
    repo = "allan2/dotenvy"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        ["dotenvy/src/lib.rs", "dotenvy/src/err.rs", "dotenvy/src/iter.rs", "dotenvy/src/parse.rs"],
        src_prefix="dotenvy/src/",
        crate_mod="vendor",
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''mod app_http;
mod vendor;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Cursor;

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let profile = env::args().nth(1).unwrap_or_else(|| "dev".to_string());
    let local_raw = fs::read_to_string("config/base.env").unwrap();
    let (_, remote_raw) = app_http::http_request(&base, "GET", &format!("/v1/env?profile={}", profile), None);

    let mut merged: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in vendor::EnvLoader::with_reader(Cursor::new(local_raw.as_bytes()))
        .sequence(vendor::EnvSequence::InputOnly)
        .load()
        .unwrap()
    {
        merged.insert(k, v);
    }
    for (k, v) in vendor::EnvLoader::with_reader(Cursor::new(remote_raw.as_bytes()))
        .sequence(vendor::EnvSequence::InputOnly)
        .load()
        .unwrap()
    {
        merged.insert(k, v);
    }

    let body: String = merged.iter().map(|(k, v)| format!("{}={}\n", k, v)).collect();
    fs::create_dir_all("out").unwrap();
    fs::write("out/merged.env", &body).unwrap();
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/env-ack", Some(&body));
    let _ = fs::remove_file("locks/dotenvy.lock");
    println!(
        "DOTENVY_OK profile={} count={} host={} ack={}",
        profile,
        merged.len(),
        merged.get("HOST").map(|s| s.as_str()).unwrap_or(""),
        ack.trim()
    );
}
'''
    files1 = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"config/base.env": "HOST=localhost\nPORT=3000\n", "locks/dotenvy.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rs-dotenvy-cli-a",
            "family": "w33-rs-dotenvy-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": ["prod"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/env", "query": {"profile": "prod"}, "status": 200,
                 "body": "HOST=prod.internal\nWORKERS=16\n"},
                {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "ok-prod"},
            ],
        },
        {
            "id": "w33-rs-dotenvy-cli-b",
            "family": "w33-rs-dotenvy-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": ["staging"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/env", "query": {"profile": "staging"}, "status": 200,
                 "body": "HOST=stage.internal\nPORT=4000\n"},
                {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "ok-stage"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-dotenvy-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI variable substitution + export prefix handling
    main_cli2 = r'''mod vendor;

use std::collections::BTreeMap;
use std::env;
use std::fs;

fn main() {
    let fname = env::var("ENV_FILE").unwrap_or_else(|_| "env/a.env".to_string());
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in vendor::EnvLoader::with_path(&fname)
        .sequence(vendor::EnvSequence::InputOnly)
        .load()
        .unwrap()
    {
        map.insert(k, v);
    }
    let out: String = map.iter().map(|(k, v)| format!("{}={}\n", k, v)).collect();
    fs::create_dir_all("out").unwrap();
    fs::write("out/resolved.env", &out).unwrap();
    let _ = fs::remove_file("env/pending.lock");
    println!("DOTENVY_SUB file={} url={}", fname, map.get("URL").map(|s| s.as_str()).unwrap_or(""));
}
'''
    files2 = {**vendor_files, "src/main.rs": main_cli2}
    iw2 = {
        "env": {"ENV_FILE": "env/a.env"},
        "fs": {
            "env/a.env": "export SCHEME=https\nHOST=alpha.local\nURL=\"$SCHEME://$HOST/api\"\n",
            "env/b.env": "export SCHEME=http\nHOST=beta.local\nURL=\"$SCHEME://$HOST/v2\"\n",
            "env/pending.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rs-dotenvy-sub-a",
            "family": "w33-rs-dotenvy-sub",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": iw2,
        },
        {
            "id": "w33-rs-dotenvy-sub-b",
            "family": "w33-rs-dotenvy-sub",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw2, "env": {"ENV_FILE": "env/b.env"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-dotenvy-sub",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''mod vendor;

use std::fs;

pub fn get_env_value(path: String, key: String, out_path: String) -> String {
    let env_map = vendor::EnvLoader::with_path(&path)
        .sequence(vendor::EnvSequence::InputOnly)
        .load()
        .unwrap();
    let found = env_map.get(&key).cloned().unwrap_or_else(|| "NONE".to_string());
    if let Some(p) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(&out_path, format!("{}={}\n", key, found)).unwrap();
    found
}
'''
    files3 = {**vendor_files, "src/main.rs": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-dotenvy-fn-a",
            "family": "w33-rs-dotenvy-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "get_env_value",
            "files": files3,
            "args": ["in/c.env", "MODE", "out/val.txt"],
            "initialWorld": {"fs": {"in/c.env": "MODE=strict\nPORT=8080\n"}},
        },
        {
            "id": "w33-rs-dotenvy-fn-b",
            "family": "w33-rs-dotenvy-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "get_env_value",
            "files": files3,
            "args": ["in/c.env", "PORT", "out/val.txt"],
            "initialWorld": {"fs": {"in/c.env": "MODE=strict\nPORT=8080\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-dotenvy-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. nullus157/bs58-rs (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_bs58() -> list[dict[str, Any]]:
    repo = "nullus157/bs58-rs"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        ["src/lib.rs", "src/alphabet.rs", "src/decode.rs", "src/encode.rs"],
        crate_mod="vendor",
        extra_replacements={
            "src/lib.rs": [
                ("extern crate alloc;", "extern crate alloc;"),
                ("#[cfg(feature = \"std\")]", ""),
                ("pub use crate::vendor::alphabet::Alphabet;", "pub use self::alphabet::Alphabet;"),
            ],
            "src/encode.rs": [
                ("#[cfg(feature = \"alloc\")]", ""),
                ("use alloc::{string::String, vec, vec::Vec};", "use std::{string::String, vec, vec::Vec};"),
                ("crate::vendor::", "super::"),
            ],
            "src/decode.rs": [
                ("#[cfg(feature = \"alloc\")]", ""),
                ("#[cfg(feature = \"std\")]", ""),
                ("use alloc::{vec, vec::Vec};", "use std::{vec, vec::Vec};"),
                ("crate::vendor::", "super::"),
            ],
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''mod app_http;
mod vendor;

use std::env;
use std::fs;
use vendor::Alphabet;

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let flavor = env::args().nth(1).unwrap_or_else(|| "bitcoin".to_string());
    let prefix = fs::read_to_string("data/prefix.txt").unwrap();
    let (_, remote) = app_http::http_request(&base, "GET", &format!("/v1/b58?flavor={}", flavor), None);
    let combined = format!("{}:{}", prefix.trim(), remote.trim());

    let alpha = if flavor == "flickr" { Alphabet::FLICKR } else { Alphabet::BITCOIN };
    let enc = vendor::encode(combined.as_bytes()).with_alphabet(alpha).into_string();
    let dec = vendor::decode(&enc).with_alphabet(alpha).into_vec().unwrap();
    assert_eq!(dec, combined.as_bytes());

    fs::create_dir_all("out").unwrap();
    fs::write("out/encoded.b58", format!("{}\n", enc)).unwrap();
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/b58-ack", Some(&enc));
    let _ = fs::remove_file("locks/b58.lock");
    println!("BS58_OK flavor={} enc={} ack={}", flavor, enc, ack.trim());
}
'''
    files1 = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/prefix.txt": "rs\n", "locks/b58.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rs-bs58-cli-a",
            "family": "w33-rs-bs58-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": ["bitcoin"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b58", "query": {"flavor": "bitcoin"}, "status": 200, "body": "node-12"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-btc"},
            ],
        },
        {
            "id": "w33-rs-bs58-cli-b",
            "family": "w33-rs-bs58-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": ["flickr"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b58", "query": {"flavor": "flickr"}, "status": 200, "body": "node-12"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-flk"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-bs58-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI decode with error branch on invalid base58 char
    main_cli2 = r'''mod vendor;

use std::fs;
use std::process;

fn main() {
    let raw = fs::read_to_string("in/token.b58").unwrap();
    fs::create_dir_all("out").unwrap();
    match vendor::decode(raw.trim()).into_vec() {
        Ok(bytes) => {
            let text = String::from_utf8(bytes).unwrap();
            fs::write("out/decoded.txt", format!("{}\n", text)).unwrap();
            let _ = fs::remove_file("in/token.lock");
            println!("BS58_DEC ok=true text={}", text);
        }
        Err(_) => {
            fs::write("out/decoded.txt", "INVALID_B58\n").unwrap();
            let _ = fs::remove_file("in/token.lock");
            println!("BS58_DEC ok=false");
            process::exit(2);
        }
    }
}
'''
    files2 = {**vendor_files, "src/main.rs": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-bs58-dec-a",
            "family": "w33-rs-bs58-dec",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"fs": {"in/token.b58": "StV1DL6CwTryKyV\n", "in/token.lock": "1"}},
        },
        {
            "id": "w33-rs-bs58-dec-b",
            "family": "w33-rs-bs58-dec",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"fs": {"in/token.b58": "0OIl_INVALID\n", "in/token.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-bs58-dec",
        features=["cli", "exit-code-branch", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''mod vendor;

use std::fs;
use vendor::Alphabet;

pub fn encode_text(in_path: String, out_path: String, use_flickr: bool) -> String {
    let raw = fs::read_to_string(&in_path).unwrap();
    let alpha = if use_flickr { Alphabet::FLICKR } else { Alphabet::BITCOIN };
    let enc = vendor::encode(raw.trim().as_bytes()).with_alphabet(alpha).into_string();
    if let Some(p) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(&out_path, format!("{}\n", enc)).unwrap();
    enc
}
'''
    files3 = {**vendor_files, "src/main.rs": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-bs58-fn-a",
            "family": "w33-rs-bs58-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "encode_text",
            "files": files3,
            "args": ["in/msg.txt", "out/msg.b58", False],
            "initialWorld": {"fs": {"in/msg.txt": "rust-bridge\n"}},
        },
        {
            "id": "w33-rs-bs58-fn-b",
            "family": "w33-rs-bs58-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "encode_text",
            "files": files3,
            "args": ["in/msg.txt", "out/msg.b58", True],
            "initialWorld": {"fs": {"in/msg.txt": "rust-bridge\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-bs58-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. ogham/rust-ansi-term (Train, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_ansi_term() -> list[dict[str, Any]]:
    repo = "ogham/rust-ansi-term"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        [
            "src/lib.rs",
            "src/ansi.rs",
            "src/style.rs",
            "src/difference.rs",
            "src/display.rs",
            "src/write.rs",
            "src/windows.rs",
            "src/util.rs",
            "src/debug.rs",
        ],
        crate_mod="vendor",
        extra_replacements={
            "src/lib.rs": [
                ("extern crate doc_comment;", ""),
                ('doctest!("../README.md");', ""),
                ("pub use ansi::", "pub use self::ansi::"),
                ("pub use style::", "pub use self::style::"),
                ("pub use display::", "pub use self::display::"),
                ("pub use windows::", "pub use self::windows::"),
                ("pub use util::", "pub use self::util::"),
            ],
            "src/ansi.rs": [
                ("use style::", "use super::style::"),
                ("use difference::", "use super::difference::"),
                ("use display::", "use super::display::"),
                ("use write::", "use super::write::"),
                ("&mut fmt::Write", "&mut dyn fmt::Write"),
                ("&mut io::Write", "&mut dyn io::Write"),
            ],
            "src/write.rs": [
                ("for fmt::Write + 'a", "for dyn fmt::Write + 'a"),
                ("for io::Write + 'a", "for dyn io::Write + 'a"),
            ],
            "src/difference.rs": [("use style::", "use super::style::")],
            "src/display.rs": [
                ("use ansi::", "use super::ansi::"),
                ("use style::", "use super::style::"),
                ("use difference::", "use super::difference::"),
                ("use write::", "use super::write::"),
                ("&mut fmt::Write", "&mut dyn fmt::Write"),
                ("&mut io::Write", "&mut dyn io::Write"),
            ],
            "src/debug.rs": [("use style::", "use super::style::")],
            "src/util.rs": [("use display::", "use super::display::")],
            "src/style.rs": [("use display::", "use super::display::")],
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''mod app_http;
mod vendor;

use std::env;
use std::fs;
use vendor::{Colour, Style};

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let bold = env::var("USE_BOLD").unwrap_or_default() == "1";
    let label = fs::read_to_string("data/label.txt").unwrap();
    let (_, color_name) = app_http::http_request(&base, "GET", "/v1/color", None);
    let col = match color_name.trim() {
        "red" => Colour::Red,
        "green" => Colour::Green,
        "cyan" => Colour::Cyan,
        _ => Colour::Yellow,
    };
    let mut style = Style::new().fg(col);
    if bold {
        style = style.bold();
    }
    let rendered = format!("{}", style.paint(label.trim()));
    fs::create_dir_all("out").unwrap();
    fs::write("out/banner.ansi", format!("{}\n", rendered)).unwrap();
    let meta_body = format!("color={}&bold={}&bytes={}", color_name.trim(), bold, rendered.len());
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/banner-ack", Some(&meta_body));
    let _ = fs::remove_file("locks/ansi.lock");
    println!("ANSI_OK {} ack={}", meta_body, ack.trim());
}
'''
    files1 = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "USE_BOLD": "1"},
        "fs": {"data/label.txt": "BUILD PASS\n", "locks/ansi.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rs-ansi-cli-a",
            "family": "w33-rs-ansi-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/color", "status": 200, "body": "green"},
                {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ok-green"},
            ],
        },
        {
            "id": "w33-rs-ansi-cli-b",
            "family": "w33-rs-ansi-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "USE_BOLD": "0"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/color", "status": 200, "body": "red"},
                {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ok-red"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-ansi-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Function mode using ANSIStrings + unstyled_len
    main_fn = r'''mod vendor;

use std::fs;
use vendor::{ANSIStrings, Colour, Style};

pub fn render_status(in_path: String, out_path: String, highlight: bool) -> i64 {
    let raw = fs::read_to_string(&in_path).unwrap();
    let tag = raw.trim();
    let s1 = if highlight {
        Colour::Red.bold().underline().paint(tag)
    } else {
        Style::new().paint(tag)
    };
    let s2 = Colour::Cyan.paint(":done");
    let parts = [s1, s2];
    let rendered = format!("{}", ANSIStrings(&parts));
    if let Some(p) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(&out_path, format!("{}\n", rendered)).unwrap();
    rendered.len() as i64
}
'''
    files2 = {**vendor_files, "src/main.rs": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rs-ansi-fn-a",
            "family": "w33-rs-ansi-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "render_status",
            "files": files2,
            "args": ["in/status.txt", "out/status.ansi", True],
            "initialWorld": {"fs": {"in/status.txt": "ALERT\n"}},
        },
        {
            "id": "w33-rs-ansi-fn-b",
            "family": "w33-rs-ansi-fn",
            "language": "rust",
            "executionKind": "function",
            "entryFile": "src/main.rs",
            "entry": "render_status",
            "files": files2,
            "args": ["in/status.txt", "out/status.ansi", False],
            "initialWorld": {"fs": {"in/status.txt": "ALERT\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rs-ansi-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. bluss/either (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_either() -> list[dict[str, Any]]:
    repo = "bluss/either"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        ["src/lib.rs", "src/into_either.rs", "src/iterator.rs"],
        crate_mod="vendor",
        extra_replacements={
            "src/lib.rs": [
                ("#[cfg(feature = \"serde\")]\npub mod serde_untagged;", ""),
                ("#[cfg(feature = \"serde\")]\npub mod serde_untagged_optional;", ""),
            ],
        },
    )
    vendor_files["src/vendor/mod.rs"] = vendor_files["src/vendor/mod.rs"].split(
        "/// A helper macro to check if AsRef"
    )[0]
    main_cli = r'''mod app_http;
mod vendor;

use std::env;
use std::fs;
use vendor::{Either, Left, Right};

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let reverse = env::var("REVERSE_ORDER").unwrap_or_default() == "1";
    let raw = fs::read_to_string("data/nums.txt").unwrap();
    let (_, extra) = app_http::http_request(&base, "GET", "/v1/offset", None);
    let offset: i64 = extra.trim().parse().unwrap();

    let mut nums: Vec<i64> = raw
        .lines()
        .filter_map(|l| l.trim().parse::<i64>().ok())
        .collect();
    let iter: Either<_, _> = if reverse {
        Left(nums.iter().rev())
    } else {
        Right(nums.iter())
    };
    let shifted: Vec<String> = iter.map(|x| (x + offset).to_string()).collect();
    let body = shifted.join(",") + "\n";
    fs::create_dir_all("out").unwrap();
    fs::write("out/shifted.txt", &body).unwrap();
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/shift-ack", Some(body.trim()));
    let _ = fs::remove_file("locks/either.lock");
    nums.clear();
    println!("EITHER_OK rev={} offset={} out={} ack={}", reverse, offset, body.trim(), ack.trim());
}
'''
    files = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local", "REVERSE_ORDER": "0"},
        "fs": {"data/nums.txt": "10\n20\n30\n", "locks/either.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-rs-either-cli-a",
            "family": "w33-rs-either-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/offset", "status": 200, "body": "5"},
                {"method": "POST", "path": "/v1/shift-ack", "status": 200, "body": "ok-fwd"},
            ],
        },
        {
            "id": "w33-rs-either-cli-b",
            "family": "w33-rs-either-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw, "env": {"API_BASE_URL": "http://api.local", "REVERSE_ORDER": "1"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/offset", "status": 200, "body": "100"},
                {"method": "POST", "path": "/v1/shift-ack", "status": 200, "body": "ok-rev"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-rs-either-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


# ---------------------------------------------------------------------------
# 6. Manishearth/tinystr (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_tinystr() -> list[dict[str, Any]]:
    repo = "Manishearth/tinystr"
    vendor_files, meta, oss_files = _load_rust_crate(
        repo,
        ["raw/src/lib.rs", "raw/src/error.rs", "raw/src/helpers.rs"],
        src_prefix="raw/src/",
        crate_mod="vendor",
    )
    main_cli = r'''mod app_http;
mod vendor;

use std::env;
use std::fs;

fn main() {
    let base = env::var("API_BASE_URL").unwrap();
    let width = env::args().nth(1).unwrap_or_else(|| "u64".to_string());
    let local_code = fs::read_to_string("data/lang.txt").unwrap();
    let (_, remote_code) = app_http::http_request(&base, "GET", &format!("/v1/tag?width={}", width), None);

    let mut out_lines: Vec<String> = Vec::new();
    for code in [local_code.trim(), remote_code.trim()] {
        let entry = if width == "u32" {
            match vendor::try_u32_from_bytes(code.as_bytes()) {
                Ok(v) => format!("{}=ok:{:08x}", code, v.get()),
                Err(e) => format!("{}=err:{:?}", code, e),
            }
        } else {
            match vendor::try_u64_from_bytes(code.as_bytes()) {
                Ok(v) => format!("{}=ok:{:016x}", code, v.get()),
                Err(e) => format!("{}=err:{:?}", code, e),
            }
        };
        out_lines.push(entry);
    }
    let body = out_lines.join("\n") + "\n";
    fs::create_dir_all("out").unwrap();
    fs::write("out/tags.txt", &body).unwrap();
    let (_, ack) = app_http::http_request(&base, "POST", "/v1/tag-ack", Some(&body));
    let _ = fs::remove_file("locks/tiny.lock");
    println!("TINYSTR_OK width={} items={} ack={}", width, out_lines.join("|"), ack.trim());
}
'''
    files = {**vendor_files, "src/app_http.rs": RUST_HTTP_HELPER, "src/main.rs": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/lang.txt": "enUS\n", "locks/tiny.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-rs-tinystr-cli-a",
            "family": "w33-rs-tinystr-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files,
            "argv": ["u64"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tag", "query": {"width": "u64"}, "status": 200, "body": "zhHans"},
                {"method": "POST", "path": "/v1/tag-ack", "status": 200, "body": "ok-u64"},
            ],
        },
        {
            "id": "w33-rs-tinystr-cli-b",
            "family": "w33-rs-tinystr-cli",
            "language": "rust",
            "executionKind": "cli",
            "entryFile": "src/main.rs",
            "files": files,
            "argv": ["u32"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tag", "query": {"width": "u32"}, "status": 200, "body": "zhHans"},
                {"method": "POST", "path": "/v1/tag-ack", "status": 200, "body": "ok-u32"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-rs-tinystr-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_rust_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_byteorder())
    train.extend(_build_dotenvy())
    train.extend(_build_bs58())
    train.extend(_build_ansi_term())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_either())
    ev.extend(_build_tinystr())
    return train, ev
