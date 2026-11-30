#!/usr/bin/env python3
"""Wave 19 — Real-OSS Rust 2021 Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint GitHub OSS zero-dep Rust crates x 4 tasks (2 divergent causal pairs) = 32 tasks,
16 divergent pairs, 8 live `context.handover` trajectories:
  1. dtolnay/semver           (official SemVer 2.0 parser & VersionReq evaluator)
  2. rust-lang/glob           (glob Pattern matcher)
  3. KokaKiwi/rust-hex        (hex encoder/decoder)
  4. dtolnay/unicode-ident    (Unicode XID identifier validator)
  5. jonas-schievink/adler    (Adler-32 rolling checksum)
  6. jedisct1/rust-ct-codecs  (constant-time Base64/Base32/Hex codecs)
  7. tailhook/humantime       (human duration & RFC-3339 parser/formatter)
  8. servo/rust-fnv           (FNV-1a 64-bit hasher)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave17a_lang_rust import _read_rust_crate_files  # noqa: E402
from wave19_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE19_NAME,
    clone_oss_repo,
    export_real_io_pair,
    write_shard,
)

RUST_HTTP_RS = r'''use std::io::{Read, Write};
use std::net::TcpStream;

pub struct HttpResp {
    pub status: u16,
    pub body: String,
}

fn host_port(base_url: &str) -> String {
    let trimmed = base_url.strip_prefix("http://").unwrap_or(base_url);
    trimmed.split('/').next().unwrap_or(trimmed).to_string()
}

pub fn request(
    base_url: &str,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: Option<&str>,
) -> HttpResp {
    let hp = host_port(base_url);
    let mut stream = match TcpStream::connect(&hp) {
        Ok(s) => s,
        Err(_) => return HttpResp { status: 0, body: String::new() },
    };
    let mut req = format!("{} {} HTTP/1.1\r\nHost: {}\r\n", method, path, hp);
    if let Some(t) = token {
        if !t.is_empty() {
            req.push_str(&format!("Authorization: Bearer {}\r\n", t));
        }
    }
    if let Some(b) = body {
        if !b.is_empty() {
            req.push_str(&format!(
                "Content-Type: text/plain\r\nContent-Length: {}\r\n",
                b.len()
            ));
        }
    }
    req.push_str("Connection: close\r\n\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    let _ = stream.write_all(req.as_bytes());
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let status = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .unwrap_or("0")
        .parse::<u16>()
        .unwrap_or(0);
    HttpResp { status, body: resp_body.to_string() }
}

pub fn get_with_retry(
    base_url: &str,
    path: &str,
    token: Option<&str>,
    max_attempts: usize,
) -> (HttpResp, usize) {
    let cap = max_attempts.max(1);
    let mut last = HttpResp { status: 0, body: String::new() };
    let mut tries = 0;
    for _ in 0..cap {
        tries += 1;
        last = request(base_url, "GET", path, token, None);
        if last.status != 503 && last.status != 429 {
            break;
        }
    }
    (last, tries)
}

pub fn get_with_refresh(
    base_url: &str,
    path: &str,
    token_in: &str,
) -> (HttpResp, String, u8) {
    let mut tok = token_in.to_string();
    let mut res = request(base_url, "GET", path, Some(&tok), None);
    let mut refreshed = 0u8;
    if res.status == 401 {
        let rf = request(base_url, "POST", "/v1/auth/refresh", None, Some(&format!("token={}", tok)));
        if rf.status == 200 {
            tok = rf.body.trim().to_string();
            refreshed = 1;
            res = request(base_url, "GET", path, Some(&tok), None);
        }
    }
    (res, tok, refreshed)
}
'''

RUST_FS_RS = r'''use std::fs;
use std::path::Path;

pub fn read_text(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

pub fn write_text(path: &str, content: &str) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let _ = fs::write(path, content);
}

pub fn unlink_if(path: &str) {
    if Path::new(path).exists() {
        let _ = fs::remove_file(path);
    }
}
'''


def _mk_rust_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    entry_file: str,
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
        "entryFile": entry_file,
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


def _read_w19_rust_crate_files(repo_dir: Path, src_rels: list[str]) -> dict[str, str]:
    raw_map = _read_rust_crate_files(repo_dir, src_rels)
    out: dict[str, str] = {}
    for k, v in raw_map.items():
        v = v.replace('#[cfg(not(feature = "std"))]', "#[cfg(any())]")
        v = v.replace("crate::vendor::std::std::", "std::alloc::")
        v = v.replace("crate::vendor::std::", "std::")
        out[k] = v
    return out


def _run_repo_tasks(
    repo: str,
    src_rels: list[str],
    pair_specs: list[dict[str, Any]],
    *,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-rust-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            oss_texts = _read_w19_rust_crate_files(rdir, src_rels)
            oss_files = list(src_rels)
            for spec in pair_specs:
                files = {
                    **oss_texts,
                    "src/http_client.rs": RUST_HTTP_RS,
                    "src/fs_store.rs": RUST_FS_RS,
                    spec["entry_file"]: spec["entry_src"],
                }
                ta = _mk_rust_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_rust_task(
                    tid=spec["id_b"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_b"],
                    initial_world=spec["world_b"],
                    http_fixtures=spec.get("http_b"),
                )
                try:
                    pair_rows = export_real_io_pair(
                        ta,
                        tb,
                        oss_meta=oss_meta,
                        oss_files=oss_files,
                        pair_id=spec["pair_id"],
                        wave=WAVE19_NAME,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[wave19/rust] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/rust] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/rust] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. dtolnay/semver — evaluate candidate versions against HTTP VersionReq + retry + FS + unlink
    semver_main = r'''#[allow(dead_code, unused_imports, unused_variables, non_snake_case, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::{Version, VersionReq};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/versions.txt".to_string());
    let raw = fs_store::read_text(&cfg_path);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/req", Some(&tok), 3);
    let req = VersionReq::parse(res.body.trim()).expect("valid req");

    let mut matched: Vec<String> = Vec::new();
    for line in raw.lines() {
        let s = line.trim();
        if s.is_empty() { continue; }
        if let Ok(v) = Version::parse(s) {
            if req.matches(&v) {
                matched.push(v.to_string());
            }
        }
    }
    let joined = matched.join(",");
    let out = format!("req={} matched={} tries={}\n", req, joined, tries);
    fs_store::write_text("semver_out.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/semver-ack", Some(&tok), Some(&out));
    fs_store::unlink_if("semver.lock");
    println!("SEMVER:{}:{}:{}:{}", matched.len(), joined, tries, ack.body);
}
'''
    _run_repo_tasks(
        "dtolnay/semver",
        ["src/lib.rs", "src/display.rs", "src/error.rs", "src/eval.rs", "src/identifier.rs", "src/impls.rs", "src/parse.rs"],
        [
            {
                "pair_id": "w19-rust-semver-p1",
                "family": "w19-rust-semver",
                "entry_file": "src/main.rs",
                "entry_src": semver_main,
                "id_a": "w19-rust-semver-p1a",
                "id_b": "w19-rust-semver-p1b",
                "argv_a": ["cfg/versions.txt"],
                "argv_b": ["cfg/versions.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sv1"},
                    "fs": {"cfg/versions.txt": "1.2.0\n1.5.3\n2.0.0\n", "semver.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sv1"},
                    "fs": {"cfg/versions.txt": "1.2.0\n1.5.3\n2.0.0\n", "semver.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/req", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "^1.3.0"},
                    ]},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/req", "status": 200, "body": ">=1.2.0, <2.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-semver-p2",
                "family": "w19-rust-semver",
                "entry_file": "src/main.rs",
                "entry_src": semver_main,
                "id_a": "w19-rust-semver-p2a",
                "id_b": "w19-rust-semver-p2b",
                "argv_a": ["cfg/v2.txt"],
                "argv_b": ["cfg/v2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sv2"},
                    "fs": {"cfg/v2.txt": "3.0.1\n3.1.0\n4.0.0\n", "semver.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "sv2"},
                    "fs": {"cfg/v2.txt": "3.0.1\n4.0.0\n4.2.0\n", "semver.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/req", "status": 200, "body": "~3.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/req", "status": 200, "body": "^4.0.0"},
                    {"method": "POST", "path": "/v1/semver-ack", "status": 200, "body": "ok-2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. rust-lang/glob — match sandbox file manifest against HTTP glob pattern with 401 refresh
    glob_main = r'''#[allow(dead_code, unused_imports, unused_variables, deprecated)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::Pattern;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/paths.txt".to_string());
    let raw = fs_store::read_text(&cfg_path);

    let (res, tok2, refreshed) = http_client::get_with_refresh(&base, "/v1/glob-rule", &tok);
    let pat = Pattern::new(res.body.trim()).expect("valid glob");

    let mut hits: Vec<&str> = Vec::new();
    for ln in raw.lines() {
        let s = ln.trim();
        if !s.is_empty() && pat.matches(s) {
            hits.push(s);
        }
    }
    let out = format!("pat={} hits={} refreshed={}\n", pat.as_str(), hits.join(","), refreshed);
    fs_store::write_text("glob_hits.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/glob-ack", Some(&tok2), Some(&out));
    fs_store::unlink_if("glob.lock");
    println!("GLOB:{}:{}:{}:{}", hits.len(), hits.join(","), refreshed, ack.body);
}
'''
    _run_repo_tasks(
        "rust-lang/glob",
        ["src/lib.rs"],
        [
            {
                "pair_id": "w19-rust-glob-p1",
                "family": "w19-rust-glob",
                "entry_file": "src/main.rs",
                "entry_src": glob_main,
                "id_a": "w19-rust-glob-p1a",
                "id_b": "w19-rust-glob-p1b",
                "argv_a": ["cfg/paths.txt"],
                "argv_b": ["cfg/paths.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "g-old"},
                    "fs": {"cfg/paths.txt": "src/api.rs\nsrc/db.rs\ndocs/readme.md\n", "glob.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "g-old"},
                    "fs": {"cfg/paths.txt": "src/api.rs\ndocs/guide.md\ndocs/readme.md\n", "glob.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/glob-rule", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "src/*.rs"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "g-new"},
                    {"method": "POST", "path": "/v1/glob-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/glob-rule", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "src/*.rs"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "g-new"},
                    {"method": "POST", "path": "/v1/glob-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-glob-p2",
                "family": "w19-rust-glob",
                "entry_file": "src/main.rs",
                "entry_src": glob_main,
                "id_a": "w19-rust-glob-p2a",
                "id_b": "w19-rust-glob-p2b",
                "argv_a": ["cfg/p2.txt"],
                "argv_b": ["cfg/p2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "g-ok"},
                    "fs": {"cfg/p2.txt": "logs/app-01.log\nlogs/app-02.tmp\nlogs/sys-03.log\n", "glob.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "g-ok"},
                    "fs": {"cfg/p2.txt": "logs/app-01.log\nlogs/app-02.tmp\nlogs/sys-03.log\n", "glob.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/glob-rule", "status": 200, "body": "logs/app-*.log"},
                    {"method": "POST", "path": "/v1/glob-ack", "status": 200, "body": "h1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/glob-rule", "status": 200, "body": "logs/*.log"},
                    {"method": "POST", "path": "/v1/glob-ack", "status": 200, "body": "h2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. KokaKiwi/rust-hex — decode HTTP hex key, XOR-tag sandbox payload, hex-encode & write
    hex_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/msg.txt".to_string());
    let msg = fs_store::read_text(&cfg_path).trim().to_string();

    let (res, tries) = http_client::get_with_retry(&base, "/v1/hex-mask", Some(&tok), 2);
    let mask = vendor::decode(res.body.trim()).expect("valid hex");
    let xored: Vec<u8> = msg.as_bytes().iter().enumerate()
        .map(|(i, b)| b ^ mask[i % mask.len()])
        .collect();
    let encoded = vendor::encode(&xored);

    let out = format!("hex={} len={} tries={}\n", encoded, xored.len(), tries);
    fs_store::write_text("hex_out.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/hex-ack", Some(&tok), Some(&encoded));
    fs_store::unlink_if("hex.lock");
    println!("HEX:{}:{}:{}", encoded, tries, ack.body);
}
'''
    _run_repo_tasks(
        "KokaKiwi/rust-hex",
        ["src/lib.rs", "src/error.rs"],
        [
            {
                "pair_id": "w19-rust-hex-p1",
                "family": "w19-rust-hex",
                "entry_file": "src/main.rs",
                "entry_src": hex_main,
                "id_a": "w19-rust-hex-p1a",
                "id_b": "w19-rust-hex-p1b",
                "argv_a": ["cfg/msg.txt"],
                "argv_b": ["cfg/msg.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hx1"},
                    "fs": {"cfg/msg.txt": "rust19\n", "hex.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hx1"},
                    "fs": {"cfg/msg.txt": "rust20\n", "hex.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/hex-mask", "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "0f1e"},
                    ]},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hex-mask", "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "0f1e"},
                    ]},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-hex-p2",
                "family": "w19-rust-hex",
                "entry_file": "src/main.rs",
                "entry_src": hex_main,
                "id_a": "w19-rust-hex-p2a",
                "id_b": "w19-rust-hex-p2b",
                "argv_a": ["cfg/m2.txt"],
                "argv_b": ["cfg/m2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hx2"},
                    "fs": {"cfg/m2.txt": "token\n", "hex.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "hx2"},
                    "fs": {"cfg/m2.txt": "token\n", "hex.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/hex-mask", "status": 200, "body": "aa55"},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "m1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hex-mask", "status": 200, "body": "ff00"},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "m2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. dtolnay/unicode-ident — validate candidate identifiers from FS + HTTP extra symbol
    uident_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || vendor::is_xid_start(c) => chars.all(vendor::is_xid_continue),
        _ => false,
    }
}

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/idents.txt".to_string());
    let raw = fs_store::read_text(&cfg_path);

    let (res, tok2, refreshed) = http_client::get_with_refresh(&base, "/v1/extra-ident", &tok);
    let mut candidates: Vec<String> = raw.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    if !res.body.trim().is_empty() {
        candidates.push(res.body.trim().to_string());
    }

    let valid: Vec<String> = candidates.iter().filter(|s| is_valid_ident(s)).cloned().collect();
    let invalid: Vec<String> = candidates.iter().filter(|s| !is_valid_ident(s)).cloned().collect();
    let out = format!("valid={} invalid={} refreshed={}\n", valid.join(","), invalid.join(","), refreshed);
    fs_store::write_text("ident_audit.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/ident-ack", Some(&tok2), Some(&out));
    fs_store::unlink_if("ident.lock");
    println!("UIDENT:{}:{}:{}:{}", valid.len(), invalid.len(), refreshed, ack.body);
}
'''
    _run_repo_tasks(
        "dtolnay/unicode-ident",
        ["src/lib.rs", "src/tables.rs"],
        [
            {
                "pair_id": "w19-rust-uident-p1",
                "family": "w19-rust-uident",
                "entry_file": "src/main.rs",
                "entry_src": uident_main,
                "id_a": "w19-rust-uident-p1a",
                "id_b": "w19-rust-uident-p1b",
                "argv_a": ["cfg/idents.txt"],
                "argv_b": ["cfg/idents.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ui-old"},
                    "fs": {"cfg/idents.txt": "alpha_1\n9bad\n_ok\n", "ident.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ui-old"},
                    "fs": {"cfg/idents.txt": "alpha_1\nbeta-bad\n_ok\n", "ident.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-ident", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "delta_2"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ui-new"},
                    {"method": "POST", "path": "/v1/ident-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-ident", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "123nope"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ui-new"},
                    {"method": "POST", "path": "/v1/ident-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-uident-p2",
                "family": "w19-rust-uident",
                "entry_file": "src/main.rs",
                "entry_src": uident_main,
                "id_a": "w19-rust-uident-p2a",
                "id_b": "w19-rust-uident-p2b",
                "argv_a": ["cfg/i2.txt"],
                "argv_b": ["cfg/i2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ui-ok"},
                    "fs": {"cfg/i2.txt": "foo_bar\ncafé\n", "ident.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ui-ok"},
                    "fs": {"cfg/i2.txt": "foo_bar\ncafé\n", "ident.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-ident", "status": 200, "body": "valid_3"},
                    {"method": "POST", "path": "/v1/ident-ack", "status": 200, "body": "v3"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-ident", "status": 200, "body": "bad!sym"},
                    {"method": "POST", "path": "/v1/ident-ack", "status": 200, "body": "v2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. jonas-schievink/adler — Adler-32 rolling checksum over FS artifact + HTTP salt
    adler_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::Adler32;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/chunk.txt".to_string());
    let body = fs_store::read_text(&cfg_path);

    let (res, tries) = http_client::get_with_retry(&base, "/v1/adler-salt", Some(&tok), 2);
    let mut hasher = Adler32::new();
    hasher.write_slice(res.body.trim().as_bytes());
    hasher.write_slice(b":");
    hasher.write_slice(body.trim().as_bytes());
    let sum = hasher.checksum();

    let hex_sum = format!("{:08x}", sum);
    let out = format!("adler={} tries={}\n", hex_sum, tries);
    fs_store::write_text("adler_out.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/adler-ack", Some(&tok), Some(&hex_sum));
    fs_store::unlink_if("adler.lock");
    println!("ADLER:{}:{}:{}", hex_sum, tries, ack.body);
}
'''
    _run_repo_tasks(
        "jonas-schievink/adler",
        ["src/lib.rs", "src/algo.rs"],
        [
            {
                "pair_id": "w19-rust-adler-p1",
                "family": "w19-rust-adler",
                "entry_file": "src/main.rs",
                "entry_src": adler_main,
                "id_a": "w19-rust-adler-p1a",
                "id_b": "w19-rust-adler-p1b",
                "argv_a": ["cfg/chunk.txt"],
                "argv_b": ["cfg/chunk.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ad1"},
                    "fs": {"cfg/chunk.txt": "segment-001\n", "adler.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ad1"},
                    "fs": {"cfg/chunk.txt": "segment-002\n", "adler.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/adler-salt", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "s42"},
                    ]},
                    {"method": "POST", "path": "/v1/adler-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/adler-salt", "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "s42"},
                    ]},
                    {"method": "POST", "path": "/v1/adler-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-adler-p2",
                "family": "w19-rust-adler",
                "entry_file": "src/main.rs",
                "entry_src": adler_main,
                "id_a": "w19-rust-adler-p2a",
                "id_b": "w19-rust-adler-p2b",
                "argv_a": ["cfg/c2.txt"],
                "argv_b": ["cfg/c2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ad2"},
                    "fs": {"cfg/c2.txt": "payload-z\n", "adler.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ad2"},
                    "fs": {"cfg/c2.txt": "payload-z\n", "adler.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/adler-salt", "status": 200, "body": "k1"},
                    {"method": "POST", "path": "/v1/adler-ack", "status": 200, "body": "r1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/adler-salt", "status": 200, "body": "k2"},
                    {"method": "POST", "path": "/v1/adler-ack", "status": 200, "body": "r2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. jedisct1/rust-ct-codecs — constant-time Base64/Base32 encoding selected by HTTP codec mode
    ctcodecs_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use vendor::{Base32, Base64, Encoder};

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/secret.txt".to_string());
    let plain = fs_store::read_text(&cfg_path).trim().to_string();

    let (res, tok2, refreshed) = http_client::get_with_refresh(&base, "/v1/codec-mode", &tok);
    let mode = res.body.trim();
    let encoded = if mode == "base32" {
        Base32::encode_to_string(plain.as_bytes()).expect("b32")
    } else {
        Base64::encode_to_string(plain.as_bytes()).expect("b64")
    };

    let out = format!("mode={} enc={} refreshed={}\n", mode, encoded, refreshed);
    fs_store::write_text("encoded.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/codec-ack", Some(&tok2), Some(&encoded));
    fs_store::unlink_if("codec.lock");
    println!("CT_CODECS:{}:{}:{}:{}", mode, encoded, refreshed, ack.body);
}
'''
    _run_repo_tasks(
        "jedisct1/rust-ct-codecs",
        ["src/lib.rs", "src/base32.rs", "src/base64.rs", "src/hex.rs", "src/error.rs"],
        [
            {
                "pair_id": "w19-rust-ctcodecs-p1",
                "family": "w19-rust-ctcodecs",
                "entry_file": "src/main.rs",
                "entry_src": ctcodecs_main,
                "id_a": "w19-rust-ctcodecs-p1a",
                "id_b": "w19-rust-ctcodecs-p1b",
                "argv_a": ["cfg/secret.txt"],
                "argv_b": ["cfg/secret.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ct-old"},
                    "fs": {"cfg/secret.txt": "wave19-rust\n", "codec.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ct-old"},
                    "fs": {"cfg/secret.txt": "wave19-rust\n", "codec.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/codec-mode", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "base64"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ct-new"},
                    {"method": "POST", "path": "/v1/codec-ack", "status": 200, "body": "ok-64"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/codec-mode", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "base32"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "ct-new"},
                    {"method": "POST", "path": "/v1/codec-ack", "status": 200, "body": "ok-32"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-ctcodecs-p2",
                "family": "w19-rust-ctcodecs",
                "entry_file": "src/main.rs",
                "entry_src": ctcodecs_main,
                "id_a": "w19-rust-ctcodecs-p2a",
                "id_b": "w19-rust-ctcodecs-p2b",
                "argv_a": ["cfg/s2.txt"],
                "argv_b": ["cfg/s2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ct-ok"},
                    "fs": {"cfg/s2.txt": "alpha\n", "codec.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ct-ok"},
                    "fs": {"cfg/s2.txt": "omega\n", "codec.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/codec-mode", "status": 200, "body": "base32"},
                    {"method": "POST", "path": "/v1/codec-ack", "status": 200, "body": "p-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/codec-mode", "status": 200, "body": "base32"},
                    {"method": "POST", "path": "/v1/codec-ack", "status": 200, "body": "p-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. tailhook/humantime — parse sandbox duration + HTTP grace duration, sum & format
    ht_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/ttl.txt".to_string());
    let base_s = fs_store::read_text(&cfg_path).trim().to_string();
    let base_dur = vendor::parse_duration(&base_s).expect("base dur");

    let (res, tries) = http_client::get_with_retry(&base, "/v1/grace-ttl", Some(&tok), 2);
    let grace_dur = vendor::parse_duration(res.body.trim()).expect("grace dur");
    let total = base_dur + grace_dur;
    let formatted = vendor::format_duration(total).to_string();

    let out = format!("secs={} fmt={} tries={}\n", total.as_secs(), formatted, tries);
    fs_store::write_text("ttl_out.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/ttl-ack", Some(&tok), Some(&formatted));
    fs_store::unlink_if("ttl.lock");
    println!("HUMANTIME:{}:{}:{}:{}", total.as_secs(), formatted, tries, ack.body);
}
'''
    _run_repo_tasks(
        "tailhook/humantime",
        ["src/lib.rs", "src/duration.rs", "src/date.rs", "src/wrapper.rs"],
        [
            {
                "pair_id": "w19-rust-humantime-p1",
                "family": "w19-rust-humantime",
                "entry_file": "src/main.rs",
                "entry_src": ht_main,
                "id_a": "w19-rust-humantime-p1a",
                "id_b": "w19-rust-humantime-p1b",
                "argv_a": ["cfg/ttl.txt"],
                "argv_b": ["cfg/ttl.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ht1"},
                    "fs": {"cfg/ttl.txt": "2m 30s\n", "ttl.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ht1"},
                    "fs": {"cfg/ttl.txt": "5m\n", "ttl.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/grace-ttl", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "45s"},
                    ]},
                    {"method": "POST", "path": "/v1/ttl-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/grace-ttl", "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "45s"},
                    ]},
                    {"method": "POST", "path": "/v1/ttl-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-humantime-p2",
                "family": "w19-rust-humantime",
                "entry_file": "src/main.rs",
                "entry_src": ht_main,
                "id_a": "w19-rust-humantime-p2a",
                "id_b": "w19-rust-humantime-p2b",
                "argv_a": ["cfg/t2.txt"],
                "argv_b": ["cfg/t2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ht2"},
                    "fs": {"cfg/t2.txt": "1h\n", "ttl.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ht2"},
                    "fs": {"cfg/t2.txt": "1h\n", "ttl.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/grace-ttl", "status": 200, "body": "10m"},
                    {"method": "POST", "path": "/v1/ttl-ack", "status": 200, "body": "g10"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/grace-ttl", "status": 200, "body": "30m"},
                    {"method": "POST", "path": "/v1/ttl-ack", "status": 200, "body": "g30"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 8. servo/rust-fnv — FNV-1a 64-bit deterministic shard routing + HTTP shard count + FS write
    fnv_main = r'''#[allow(dead_code, unused_imports, unused_variables)]
mod vendor;
mod http_client;
mod fs_store;

use std::env;
use std::hash::Hasher;
use vendor::FnvHasher;

fn main() {
    let base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://api.local".to_string());
    let tok = env::var("API_TOKEN").unwrap_or_default();
    let cfg_path = env::args().nth(1).unwrap_or_else(|| "cfg/keys.txt".to_string());
    let raw = fs_store::read_text(&cfg_path);

    let (res, tok2, refreshed) = http_client::get_with_refresh(&base, "/v1/shards", &tok);
    let shards: u64 = res.body.trim().parse().unwrap_or(8).max(1);

    let mut lines: Vec<String> = Vec::new();
    for k in raw.lines().map(|l| l.trim()).filter(|l| !l.is_empty()) {
        let mut h = FnvHasher::default();
        h.write(k.as_bytes());
        let hv = h.finish();
        lines.push(format!("{}={}", k, hv % shards));
    }
    let joined = lines.join(",");
    let out = format!("shards={} map={} refreshed={}\n", shards, joined, refreshed);
    fs_store::write_text("shard_map.txt", &out);
    let ack = http_client::request(&base, "POST", "/v1/shard-ack", Some(&tok2), Some(&joined));
    fs_store::unlink_if("shard.lock");
    println!("FNV:{}:{}:{}:{}", shards, joined, refreshed, ack.body);
}
'''
    _run_repo_tasks(
        "servo/rust-fnv",
        ["lib.rs"],
        [
            {
                "pair_id": "w19-rust-fnv-p1",
                "family": "w19-rust-fnv",
                "entry_file": "src/main.rs",
                "entry_src": fnv_main,
                "id_a": "w19-rust-fnv-p1a",
                "id_b": "w19-rust-fnv-p1b",
                "argv_a": ["cfg/keys.txt"],
                "argv_b": ["cfg/keys.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fn-old"},
                    "fs": {"cfg/keys.txt": "tenant-a\ntenant-b\n", "shard.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fn-old"},
                    "fs": {"cfg/keys.txt": "tenant-a\ntenant-c\n", "shard.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/shards", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "16"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "fn-new"},
                    {"method": "POST", "path": "/v1/shard-ack", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/shards", "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "16"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "fn-new"},
                    {"method": "POST", "path": "/v1/shard-ack", "status": 200, "body": "ok-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-rust-fnv-p2",
                "family": "w19-rust-fnv",
                "entry_file": "src/main.rs",
                "entry_src": fnv_main,
                "id_a": "w19-rust-fnv-p2a",
                "id_b": "w19-rust-fnv-p2b",
                "argv_a": ["cfg/k2.txt"],
                "argv_b": ["cfg/k2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fn-ok"},
                    "fs": {"cfg/k2.txt": "acct-1\nacct-2\n", "shard.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fn-ok"},
                    "fs": {"cfg/k2.txt": "acct-1\nacct-2\n", "shard.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/shards", "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/shard-ack", "status": 200, "body": "s4"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/shards", "status": 200, "body": "12"},
                    {"method": "POST", "path": "/v1/shard-ack", "status": 200, "body": "s12"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "rust.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/rust] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
