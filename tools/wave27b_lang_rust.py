#!/usr/bin/env python3
"""Wave 27B — Broadened Real-OSS Multi-File Rust 2021 Execution Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint real OSS multi-file Rust crates x 4 tasks (2 divergent causal pairs each) = 32 verified tasks
(16 divergent pairs, 8 live `context.handover` trajectories):
  1. frewsxcv/rust-chunked-transfer  (multi-file HTTP/1.1 chunked transfer-encoding codec)
  2. jedisct1/rust-siphash           (multi-file SipHash-2-4 & SipHash-128 keyed PRF)
  3. jedisct1/rust-hmac-sha512       (pure-Rust SHA-512 & HMAC-SHA512 authenticator)
  4. srijs/rust-crc32fast            (multi-file CRC32 + chunk `combine()` verifier)
  5. dtolnay/dissimilar              (multi-file diff engine comparing local & remote manifests)
  6. maciejhirsz/json-rust           (13-file pure-Rust JSON parser, DOM & serializer)
  7. seanmonstar/httparse            (multi-file HTTP/1.1 raw request & response header parser)
  8. PSeitz/lz4_flex                 (multi-file pure-Rust LZ4 block compressor & decompressor)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave19_lang_rust import RUST_FS_RS, RUST_HTTP_RS  # noqa: E402
from wave27b_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE27B_NAME,
    export_real_io_pair,
    open_oss_repo,
    read_rust_crate_files_v2,
    write_shard,
)

TRACK = "wave27b-rust-real-io"


def _mk_rust_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "rust",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/main.rs",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


MAIN_CHUNKED = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use std::io::{Read, Write};
use vendor::{Decoder, Encoder};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let in_path = env::args().nth(1).unwrap_or_else(|| "data/chunked.raw".to_string());
    let raw = fs_store::read_text(&in_path);

    let mut dec = Decoder::new(raw.as_bytes());
    let mut decoded = String::new();
    let _ = dec.read_to_string(&mut decoded);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/chunk-suffix", Some(&tok), 3);
    let combined = format!("{}{}", decoded, res.body);

    let mut encoded: Vec<u8> = Vec::new();
    {
        let mut enc = Encoder::with_chunks_size(&mut encoded, 8);
        let _ = enc.write_all(combined.as_bytes());
    }
    let enc_str = String::from_utf8_lossy(&encoded).to_string();
    fs_store::write_text("out/rechunked.txt", &enc_str);
    let ack = http_client::request(&base, "POST", "/v1/chunk-ack", Some(&tok), Some(&format!("dec={}&enc={}", combined.len(), enc_str.len())));
    fs_store::unlink_if("chunk.lock");
    println!("RS_CHUNK:{}:{}:{}:{}", combined.len(), enc_str.len(), tries, ack.body.trim());
}
'''

MAIN_SIPHASH = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use std::hash::Hasher;
use vendor::sip::SipHasher24;
use vendor::sip128::{Hasher128, SipHasher13};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let in_path = env::args().nth(1).unwrap_or_else(|| "data/events.txt".to_string());
    let body = fs_store::read_text(&in_path);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/sip-seed", Some(&tok), 3);
    let mut parts = res.body.trim().split(',');
    let k0: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(11);
    let k1: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(22);

    let mut h24 = SipHasher24::new_with_keys(k0, k1);
    h24.write(body.as_bytes());
    let d64 = h24.finish();

    let mut h128 = SipHasher13::new_with_keys(k0, k1);
    h128.write(body.as_bytes());
    let d128 = h128.finish128();

    let report = format!("sip24={:016x}\nsip128={:016x}{:016x}\n", d64, d128.h1, d128.h2);
    fs_store::write_text("out/siphash.txt", &report);
    let ack = http_client::request(&base, "POST", "/v1/sip-ack", Some(&tok), Some(&format!("{:016x}", d64)));
    fs_store::unlink_if("sip.lock");
    println!("RS_SIP:{:016x}:{:016x}:{}:{}", d64, d128.h1, tries, ack.body.trim());
}
'''

MAIN_HMAC512 = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::{HMAC, Hash};

fn hex_prefix(bytes: &[u8], n: usize) -> String {
    let mut s = String::with_capacity(n * 2);
    for b in bytes.iter().take(n) {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let in_path = env::args().nth(1).unwrap_or_else(|| "data/doc.txt".to_string());
    let doc = fs_store::read_text(&in_path);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/hmac-secret", Some(&tok), 3);
    let secret = res.body.trim();

    let digest = Hash::hash(doc.as_bytes());
    let mac = HMAC::mac(doc.as_bytes(), secret.as_bytes());
    let dh = hex_prefix(&digest, 8);
    let mh = hex_prefix(&mac, 8);

    let report = format!("sha512={}\nhmac512={}\n", dh, mh);
    fs_store::write_text("out/hmac512.txt", &report);
    let ack = http_client::request(&base, "POST", "/v1/hmac-ack", Some(&tok), Some(&mh));
    fs_store::unlink_if("hmac512.lock");
    println!("RS_HMAC512:{}:{}:{}:{}", dh, mh, tries, ack.body.trim());
}
'''

MAIN_CRC32FAST = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::Hasher;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let p1 = env::args().nth(1).unwrap_or_else(|| "data/part1.bin".to_string());
    let part1 = fs_store::read_text(&p1);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/part2", Some(&tok), 3);
    let part2 = res.body;

    let mut h1 = Hasher::new();
    h1.update(part1.as_bytes());
    let mut h2 = Hasher::new();
    h2.update(part2.as_bytes());
    h1.combine(&h2);
    let combined_crc = h1.finalize();

    let mut direct = Hasher::new();
    direct.update(part1.as_bytes());
    direct.update(part2.as_bytes());
    let direct_crc = direct.finalize();
    let parity = if combined_crc == direct_crc { 1 } else { 0 };

    let out = format!("crc32={:08x}\nparity={}\nbytes={}\n", combined_crc, parity, part1.len() + part2.len());
    fs_store::write_text("out/crc32_combined.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/crc-ack", Some(&tok), Some(&format!("{:08x}", combined_crc)));
    fs_store::unlink_if("crc32.lock");
    println!("RS_CRC32:{:08x}:{}:{}:{}", combined_crc, parity, tries, ack.body.trim());
}
'''

MAIN_DISSIMILAR = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::{Chunk, diff};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let p = env::args().nth(1).unwrap_or_else(|| "cfg/local.conf".to_string());
    let local_txt = fs_store::read_text(&p);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/remote-conf", Some(&tok), 3);
    let chunks = diff(&local_txt, &res.body);

    let mut eq_chars = 0usize;
    let mut ins_chars = 0usize;
    let mut del_chars = 0usize;
    for ch in &chunks {
        match ch {
            Chunk::Equal(s) => eq_chars += s.len(),
            Chunk::Insert(s) => ins_chars += s.len(),
            Chunk::Delete(s) => del_chars += s.len(),
        }
    }
    let out = format!("chunks={}\neq={}\nins={}\ndel={}\n", chunks.len(), eq_chars, ins_chars, del_chars);
    fs_store::write_text("out/diff_stats.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/diff-ack", Some(&tok), Some(&format!("+{}-{}", ins_chars, del_chars)));
    fs_store::unlink_if("diff.lock");
    println!("RS_DIFF:{}:{}:{}:{}:{}:{}", chunks.len(), eq_chars, ins_chars, del_chars, tries, ack.body.trim());
}
'''

MAIN_JSON_RUST = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::JsonValue;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let p = env::args().nth(1).unwrap_or_else(|| "cfg/cluster.json".to_string());
    let local_raw = fs_store::read_text(&p);
    let mut doc = vendor::parse(&local_raw).expect("valid local json");

    let (res, tries) = http_client::get_with_retry(&base, "/v1/cluster-patch", Some(&tok), 3);
    let patch = vendor::parse(&res.body).expect("valid patch json");

    let mut total_nodes = 0i64;
    for member in doc["shards"].members() {
        total_nodes += member.as_i64().unwrap_or(0);
    }
    let bonus = patch["extra_nodes"].as_i64().unwrap_or(0);
    total_nodes += bonus;
    let region = patch["region"].as_str().unwrap_or("us-east");

    let mut out_obj = JsonValue::new_object();
    out_obj["cluster"] = doc["cluster"].clone();
    out_obj["region"] = JsonValue::from(region);
    out_obj["total_nodes"] = JsonValue::from(total_nodes);
    let serialized = out_obj.dump();
    fs_store::write_text("out/cluster_merged.json", &serialized);
    let ack = http_client::request(&base, "POST", "/v1/cluster-ack", Some(&tok), Some(&serialized));
    fs_store::unlink_if("cluster.lock");
    println!("RS_JSON:{}:{}:{}:{}:{}", out_obj["cluster"].as_str().unwrap_or(""), region, total_nodes, tries, ack.body.trim());
}
'''

MAIN_HTTPARSE = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::{EMPTY_HEADER, Request, Status};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let p = env::args().nth(1).unwrap_or_else(|| "data/raw_req.http".to_string());
    let raw = fs_store::read_text(&p);

    let mut headers = [EMPTY_HEADER; 16];
    let mut req = Request::new(&mut headers);
    let parsed_len = match req.parse(raw.as_bytes()).expect("valid http request") {
        Status::Complete(n) => n,
        Status::Partial => 0,
    };
    let method = req.method.unwrap_or("UNKNOWN").to_string();
    let path = req.path.unwrap_or("/").to_string();
    let hcount = req.headers.len();
    let mut host_hdr = String::from("none");
    for h in req.headers.iter() {
        if h.name.eq_ignore_ascii_case("host") {
            host_hdr = String::from_utf8_lossy(h.value).to_string();
        }
    }

    let (res, tries) = http_client::get_with_retry(&base, "/v1/route-policy", Some(&tok), 3);
    let policy = res.body.trim();
    let out = format!("method={}\npath={}\nhost={}\nheaders={}\nbytes={}\npolicy={}\n", method, path, host_hdr, hcount, parsed_len, policy);
    fs_store::write_text("out/http_parsed.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/parse-ack", Some(&tok), Some(&format!("{}:{}:{}", method, path, hcount)));
    fs_store::unlink_if("httparse.lock");
    println!("RS_HTTPARSE:{}:{}:{}:{}:{}:{}", method, path, hcount, parsed_len, tries, ack.body.trim());
}
'''

MAIN_LZ4FLEX = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::block::{compress_prepend_size, decompress_size_prepended};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let p = env::args().nth(1).unwrap_or_else(|| "data/log.txt".to_string());
    let local_log = fs_store::read_text(&p);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/log-append", Some(&tok), 3);
    let combined = format!("{}{}", local_log, res.body);

    let comp = compress_prepend_size(combined.as_bytes());
    let decomp = decompress_size_prepended(&comp).expect("valid lz4");
    let ok = if decomp.as_slice() == combined.as_bytes() { 1 } else { 0 };

    let out = format!("raw={}\ncomp={}\nroundtrip={}\n", combined.len(), comp.len(), ok);
    fs_store::write_text("out/lz4_report.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/lz4-ack", Some(&tok), Some(&format!("{}:{}", combined.len(), comp.len())));
    fs_store::unlink_if("lz4.lock");
    println!("RS_LZ4:{}:{}:{}:{}:{}", combined.len(), comp.len(), ok, tries, ack.body.trim());
}
'''

CRC32FAST_SPECIALIZED_FALLBACK = r'''#[derive(Clone)]
pub enum State {}

impl State {
    pub fn new() -> Option<Self> {
        None
    }

    pub fn update(&self, _state: u32, _buf: &[u8]) -> u32 {
        match *self {}
    }
}
'''

HTTPARSE_SIMD_SWAR_ONLY = r'''mod swar;
pub use self::swar::*;
'''

LZ4FLEX_BLOCK_LIB_RS = r'''pub mod block;
pub(crate) mod fastcpy;
pub(crate) mod sink;
'''


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "frewsxcv/rust-chunked-transfer",
        "src_rels": ["src/lib.rs", "src/decoder.rs", "src/encoder.rs"],
        "main_rs": MAIN_CHUNKED,
        "pairs": [
            {
                "pair_id": "w27b-rs-chunked-p1",
                "family": "w27b-rs-chunked",
                "id_a": "w27b-rs-chunked-01a",
                "id_b": "w27b-rs-chunked-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["data/chunked.raw"],
                "argv_b": ["data/chunked.raw"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t1"}, "fs": {"data/chunked.raw": "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n", "chunk.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t1"}, "fs": {"data/chunked.raw": "4\r\nrust\r\n7\r\n-stream\r\n0\r\n\r\n", "chunk.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/chunk-suffix", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": ":v1"}]},
                    {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ack-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/chunk-suffix", "status": 200, "body": ":v2-extra"},
                    {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ack-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-chunked-p2",
                "family": "w27b-rs-chunked",
                "id_a": "w27b-rs-chunked-02a",
                "id_b": "w27b-rs-chunked-02b",
                "argv_a": ["data/c.raw"],
                "argv_b": ["data/c.raw"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/c.raw": "3\r\nabc\r\n0\r\n\r\n", "chunk.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/c.raw": "6\r\nabcdef\r\n0\r\n\r\n", "chunk.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/chunk-suffix", "status": 200, "body": "!"},
                    {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/chunk-suffix", "status": 200, "body": "!!!"},
                    {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "jedisct1/rust-siphash",
        "src_rels": ["src/lib.rs", "src/common.rs", "src/sip.rs", "src/sip128.rs"],
        "main_rs": MAIN_SIPHASH,
        "pairs": [
            {
                "pair_id": "w27b-rs-siphash-p1",
                "family": "w27b-rs-siphash",
                "id_a": "w27b-rs-siphash-01a",
                "id_b": "w27b-rs-siphash-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["data/events.txt"],
                "argv_b": ["data/events.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/events.txt": "order:1001:paid", "sip.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/events.txt": "order:1002:paid", "sip.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sip-seed", "responses": [{"status": 429, "body": "wait"}, {"status": 200, "body": "101,202"}]},
                    {"method": "POST", "path": "/v1/sip-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sip-seed", "status": 200, "body": "101,202"},
                    {"method": "POST", "path": "/v1/sip-ack", "status": 200, "body": "ok-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-siphash-p2",
                "family": "w27b-rs-siphash",
                "id_a": "w27b-rs-siphash-02a",
                "id_b": "w27b-rs-siphash-02b",
                "argv_a": ["data/e.txt"],
                "argv_b": ["data/e.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/e.txt": "session-xyz", "sip.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/e.txt": "session-xyz", "sip.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sip-seed", "status": 200, "body": "7,13"},
                    {"method": "POST", "path": "/v1/sip-ack", "status": 200, "body": "s1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sip-seed", "status": 200, "body": "7,19"},
                    {"method": "POST", "path": "/v1/sip-ack", "status": 200, "body": "s2"},
                ],
            },
        ],
    },
    {
        "repo": "jedisct1/rust-hmac-sha512",
        "src_rels": ["src/lib.rs"],
        "main_rs": MAIN_HMAC512,
        "pairs": [
            {
                "pair_id": "w27b-rs-hmac512-p1",
                "family": "w27b-rs-hmac512",
                "id_a": "w27b-rs-hmac512-01a",
                "id_b": "w27b-rs-hmac512-01b",
                "argv_a": ["data/doc.txt"],
                "argv_b": ["data/doc.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/doc.txt": "ledger-block-01", "hmac512.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/doc.txt": "ledger-block-02", "hmac512.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hmac-secret", "status": 200, "body": "k-prod-01"},
                    {"method": "POST", "path": "/v1/hmac-ack", "status": 200, "body": "mac-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hmac-secret", "status": 200, "body": "k-prod-01"},
                    {"method": "POST", "path": "/v1/hmac-ack", "status": 200, "body": "mac-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-hmac512-p2",
                "family": "w27b-rs-hmac512",
                "id_a": "w27b-rs-hmac512-02a",
                "id_b": "w27b-rs-hmac512-02b",
                "argv_a": ["data/d.txt"],
                "argv_b": ["data/d.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/d.txt": "payload-fixed", "hmac512.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/d.txt": "payload-fixed", "hmac512.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hmac-secret", "status": 200, "body": "secret-A"},
                    {"method": "POST", "path": "/v1/hmac-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hmac-secret", "status": 200, "body": "secret-B"},
                    {"method": "POST", "path": "/v1/hmac-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "srijs/rust-crc32fast",
        "src_rels": ["src/lib.rs", "src/baseline.rs", "src/combine.rs", "src/table.rs"],
        "override_files": {"src/vendor/specialized/mod.rs": CRC32FAST_SPECIALIZED_FALLBACK},
        "main_rs": MAIN_CRC32FAST,
        "pairs": [
            {
                "pair_id": "w27b-rs-crc32fast-p1",
                "family": "w27b-rs-crc32fast",
                "id_a": "w27b-rs-crc32fast-01a",
                "id_b": "w27b-rs-crc32fast-01b",
                "argv_a": ["data/part1.bin"],
                "argv_b": ["data/part1.bin"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/part1.bin": "SEGMENT-ONE-", "crc32.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/part1.bin": "SEGMENT-TWO-", "crc32.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/part2", "responses": [{"status": 503, "body": "err"}, {"status": 200, "body": "TAIL-100"}]},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "c-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/part2", "status": 200, "body": "TAIL-200"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "c-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-crc32fast-p2",
                "family": "w27b-rs-crc32fast",
                "id_a": "w27b-rs-crc32fast-02a",
                "id_b": "w27b-rs-crc32fast-02b",
                "argv_a": ["data/p1.bin"],
                "argv_b": ["data/p1.bin"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/p1.bin": "12345", "crc32.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/p1.bin": "12345", "crc32.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/part2", "status": 200, "body": "6789"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/part2", "status": 200, "body": "67890"},
                    {"method": "POST", "path": "/v1/crc-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "dtolnay/dissimilar",
        "src_rels": ["src/lib.rs", "src/find.rs", "src/range.rs"],
        "main_rs": MAIN_DISSIMILAR,
        "pairs": [
            {
                "pair_id": "w27b-rs-dissimilar-p1",
                "family": "w27b-rs-dissimilar",
                "id_a": "w27b-rs-dissimilar-01a",
                "id_b": "w27b-rs-dissimilar-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["cfg/local.conf"],
                "argv_b": ["cfg/local.conf"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.conf": "host=db1\nport=5432\nmode=ro\n", "diff.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/local.conf": "host=db1\nport=5432\nmode=rw\n", "diff.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/remote-conf", "status": 200, "body": "host=db2\nport=5432\nmode=ro\n"},
                    {"method": "POST", "path": "/v1/diff-ack", "status": 200, "body": "d-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/remote-conf", "status": 200, "body": "host=db2\nport=5433\nmode=rw\npool=8\n"},
                    {"method": "POST", "path": "/v1/diff-ack", "status": 200, "body": "d-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-dissimilar-p2",
                "family": "w27b-rs-dissimilar",
                "id_a": "w27b-rs-dissimilar-02a",
                "id_b": "w27b-rs-dissimilar-02b",
                "argv_a": ["cfg/a.conf"],
                "argv_b": ["cfg/a.conf"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/a.conf": "alpha beta gamma", "diff.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/a.conf": "alpha beta gamma", "diff.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/remote-conf", "status": 200, "body": "alpha delta gamma"},
                    {"method": "POST", "path": "/v1/diff-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/remote-conf", "status": 200, "body": "alpha beta gamma epsilon"},
                    {"method": "POST", "path": "/v1/diff-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "maciejhirsz/json-rust",
        "src_rels": [
            "src/lib.rs",
            "src/codegen.rs",
            "src/error.rs",
            "src/number.rs",
            "src/object.rs",
            "src/parser.rs",
            "src/short.rs",
            "src/util/mod.rs",
            "src/util/diyfp.rs",
            "src/util/grisu2.rs",
            "src/util/print_dec.rs",
            "src/value/mod.rs",
            "src/value/implements.rs",
        ],
        "main_rs": MAIN_JSON_RUST,
        "pairs": [
            {
                "pair_id": "w27b-rs-jsonrust-p1",
                "family": "w27b-rs-jsonrust",
                "id_a": "w27b-rs-jsonrust-01a",
                "id_b": "w27b-rs-jsonrust-01b",
                "handover_a": True,
                "handover_b": True,
                "argv_a": ["cfg/cluster.json"],
                "argv_b": ["cfg/cluster.json"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cluster.json": '{"cluster":"core","shards":[3,4,2]}', "cluster.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/cluster.json": '{"cluster":"core","shards":[3,4,5]}', "cluster.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cluster-patch", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": '{"extra_nodes":2,"region":"eu-west"}'}]},
                    {"method": "POST", "path": "/v1/cluster-ack", "status": 200, "body": "j-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cluster-patch", "status": 200, "body": '{"extra_nodes":4,"region":"ap-south"}'},
                    {"method": "POST", "path": "/v1/cluster-ack", "status": 200, "body": "j-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-jsonrust-p2",
                "family": "w27b-rs-jsonrust",
                "id_a": "w27b-rs-jsonrust-02a",
                "id_b": "w27b-rs-jsonrust-02b",
                "argv_a": ["cfg/c.json"],
                "argv_b": ["cfg/c.json"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/c.json": '{"cluster":"edge","shards":[1,2]}', "cluster.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"cfg/c.json": '{"cluster":"edge","shards":[2,2,2]}', "cluster.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cluster-patch", "status": 200, "body": '{"extra_nodes":0,"region":"us-west"}'},
                    {"method": "POST", "path": "/v1/cluster-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cluster-patch", "status": 200, "body": '{"extra_nodes":1,"region":"us-east"}'},
                    {"method": "POST", "path": "/v1/cluster-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "seanmonstar/httparse",
        "src_rels": ["src/lib.rs", "src/iter.rs", "src/macros.rs", "src/simd/swar.rs"],
        "override_files": {"src/vendor/simd/mod.rs": HTTPARSE_SIMD_SWAR_ONLY},
        "main_rs": MAIN_HTTPARSE,
        "pairs": [
            {
                "pair_id": "w27b-rs-httparse-p1",
                "family": "w27b-rs-httparse",
                "id_a": "w27b-rs-httparse-01a",
                "id_b": "w27b-rs-httparse-01b",
                "argv_a": ["data/raw_req.http"],
                "argv_b": ["data/raw_req.http"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/raw_req.http": "GET /v2/orders HTTP/1.1\r\nHost: shop.local\r\nX-Req: 1\r\n\r\n", "httparse.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/raw_req.http": "POST /v2/orders/cancel HTTP/1.1\r\nHost: shop.local\r\nX-Req: 2\r\nContent-Length: 0\r\n\r\n", "httparse.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/route-policy", "status": 200, "body": "allow-read"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "hp-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/route-policy", "status": 200, "body": "audit-write"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "hp-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-httparse-p2",
                "family": "w27b-rs-httparse",
                "id_a": "w27b-rs-httparse-02a",
                "id_b": "w27b-rs-httparse-02b",
                "argv_a": ["data/r.http"],
                "argv_b": ["data/r.http"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/r.http": "HEAD /health HTTP/1.1\r\nHost: api.local\r\n\r\n", "httparse.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/r.http": "DELETE /cache/k1 HTTP/1.1\r\nHost: cache.local\r\nX-Auth: yes\r\n\r\n", "httparse.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/route-policy", "status": 200, "body": "fast"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/route-policy", "status": 200, "body": "strict"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
    {
        "repo": "PSeitz/lz4_flex",
        "src_rels": [
            "src/block/mod.rs",
            "src/block/compress.rs",
            "src/block/decompress_safe.rs",
            "src/block/hashtable.rs",
            "src/fastcpy.rs",
            "src/sink.rs",
        ],
        "override_files": {"src/vendor/mod.rs": LZ4FLEX_BLOCK_LIB_RS},
        "extra_replacements": {
            "src/block/mod.rs": [
                ('#[cfg(feature = "safe-decode")]', ""),
                ('#[cfg(not(feature = "safe-decode"))]', "#[cfg(any())]"),
            ],
            "src/block/compress.rs": [
                ('#[cfg(feature = "safe-encode")]', ""),
                ('#[cfg(not(feature = "safe-encode"))]', "#[cfg(any())]"),
                ('#[cfg(feature = "checked-decode")]', ""),
                ('#[cfg(not(feature = "checked-decode"))]', "#[cfg(any())]"),
            ],
            "src/block/decompress_safe.rs": [
                ('#[cfg(feature = "safe-decode")]', ""),
                ('#[cfg(feature = "checked-decode")]', ""),
            ],
            "src/sink.rs": [
                ('#[cfg(feature = "safe-encode")]', ""),
                ('#[cfg(not(feature = "safe-encode"))]', "#[cfg(any())]"),
                ('#[cfg(feature = "safe-decode")]', ""),
                ('#[cfg(not(feature = "safe-decode"))]', "#[cfg(any())]"),
            ],
        },
        "main_rs": MAIN_LZ4FLEX,
        "pairs": [
            {
                "pair_id": "w27b-rs-lz4flex-p1",
                "family": "w27b-rs-lz4flex",
                "id_a": "w27b-rs-lz4flex-01a",
                "id_b": "w27b-rs-lz4flex-01b",
                "argv_a": ["data/log.txt"],
                "argv_b": ["data/log.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/log.txt": "INFO ok INFO ok INFO ok INFO ok ", "lz4.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/log.txt": "WARN-01 WARN-02 WARN-03 WARN-04 ", "lz4.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/log-append", "status": 200, "body": "INFO ok INFO ok"},
                    {"method": "POST", "path": "/v1/lz4-ack", "status": 200, "body": "z-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/log-append", "status": 200, "body": "ERR-99 FATAL-00"},
                    {"method": "POST", "path": "/v1/lz4-ack", "status": 200, "body": "z-b"},
                ],
            },
            {
                "pair_id": "w27b-rs-lz4flex-p2",
                "family": "w27b-rs-lz4flex",
                "id_a": "w27b-rs-lz4flex-02a",
                "id_b": "w27b-rs-lz4flex-02b",
                "argv_a": ["data/l.txt"],
                "argv_b": ["data/l.txt"],
                "world_a": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/l.txt": "aaaaaaaaaabbbbbbbbbb", "lz4.lock": "1"}},
                "world_b": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"data/l.txt": "abcdefghij0123456789", "lz4.lock": "1"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/log-append", "status": 200, "body": "aaaaaaaaaa"},
                    {"method": "POST", "path": "/v1/lz4-ack", "status": 200, "body": "ok1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/log-append", "status": 200, "body": "klmnopqrst"},
                    {"method": "POST", "path": "/v1/lz4-ack", "status": 200, "body": "ok2"},
                ],
            },
        ],
    },
]


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for spec in REPO_SPECS:
        repo = spec["repo"]
        try:
            with open_oss_repo(repo, lang="rust") as (rdir, oss_meta):
                oss_texts = read_rust_crate_files_v2(
                    rdir,
                    spec["src_rels"],
                    extra_replacements=spec.get("extra_replacements"),
                )
                if spec.get("override_files"):
                    oss_texts.update(spec["override_files"])
                oss_files = list(spec["src_rels"])
                files = {
                    **oss_texts,
                    "src/http_client.rs": RUST_HTTP_RS,
                    "src/fs_store.rs": RUST_FS_RS,
                    "src/main.rs": spec["main_rs"],
                }
                for p in spec["pairs"]:
                    ta = _mk_rust_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=files,
                        argv=p.get("argv_a", []),
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_rust_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=files,
                        argv=p.get("argv_b", []),
                        initial_world=p["world_b"],
                        http_fixtures=p.get("http_b"),
                    )
                    try:
                        pair_rows = export_real_io_pair(
                            ta,
                            tb,
                            oss_meta=oss_meta,
                            oss_files=oss_files,
                            pair_id=p["pair_id"],
                            wave=WAVE27B_NAME,
                            track=TRACK,
                            handover_a=p.get("handover_a", False),
                            handover_b=p.get("handover_b", False),
                        )
                        rows.extend(pair_rows)
                        print(f"[wave27b/rust] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[wave27b/rust] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[wave27b/rust] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)
    return rows, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "rust.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave27b/rust] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
