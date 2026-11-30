"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS Rust 2021 Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS crates x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. RazrFalcon/pico-args          (Zero-dep CLI arg parser)             [4 tasks, 2 pairs, handover on pair 2]
  2. RazrFalcon/simplecss          (Zero-dep CSS stylesheet parser)      [4 tasks, 2 pairs, handover on pair 2]
  3. dtolnay/itoa                  (Fast integer formatting)             [4 tasks, 2 pairs]
  4. briansmith/untrusted          (Safe binary/slice reader)            [4 tasks, 2 pairs]
  5. comex/rust-shlex              (POSIX shell word lexer/quoter)       [4 tasks, 2 pairs]
  6. jedisct1/rust-hmac-sha256     (Zero-dep HMAC-SHA256 crypto)         [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`rust-messy-io`, 3 DISJOINT real GitHub OSS crates -> 10 tasks, 5 pairs):
  1. Canop/minimad                 (Multi-file Markdown parser/AST)      [4 tasks, 2 pairs, handover on pair 2]
  2. SergioBenitez/yansi           (ANSI terminal style engine)          [4 tasks, 2 pairs]
  3. rust-lang/rustc-demangle      (Official Rust symbol demangler)      [2 tasks, 1 pair]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    verify_pair_divergence,
)

RUST_HTTP_CLIENT_RS = r"""use std::io::{Read, Write};
use std::net::TcpStream;

#[derive(Debug, Clone)]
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
    auth: Option<&str>,
    body: Option<&str>,
) -> HttpResp {
    let hp = host_port(base_url);
    let mut stream = match TcpStream::connect(&hp) {
        Ok(s) => s,
        Err(_) => return HttpResp { status: 0, body: String::new() },
    };
    let mut req = format!("{} {} HTTP/1.1\r\nHost: {}\r\n", method, path, hp);
    if let Some(a) = auth {
        if !a.is_empty() {
            req.push_str(&format!("Authorization: {}\r\n", a));
        }
    }
    if let Some(b) = body {
        if !b.is_empty() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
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
    HttpResp {
        status,
        body: resp_body.to_string(),
    }
}

pub fn get_with_retry(
    base_url: &str,
    path: &str,
    auth: Option<&str>,
    max_attempts: usize,
) -> (HttpResp, usize) {
    let cap = max_attempts.max(1);
    let mut last = HttpResp { status: 0, body: String::new() };
    let mut tries = 0;
    for _ in 0..cap {
        tries += 1;
        last = request(base_url, "GET", path, auth, None);
        if last.status != 503 && last.status != 429 {
            break;
        }
    }
    (last, tries)
}
"""

RUST_FS_STORE_RS = r"""use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub fn read_text(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("read {} failed: {}", path, e))
}

pub fn write_atomic(path: &str, content: &str) -> Result<(), String> {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = format!("{}.tmp", path);
    fs::write(&tmp, content).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn append_line(path: &str, line: &str) -> Result<(), String> {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    writeln!(f, "{}", line).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn remove_if_exists(path: &str) {
    if Path::new(path).exists() {
        let _ = fs::remove_file(path);
    }
}
"""

RUST_POLICY_RS = r"""use std::env;

#[derive(Debug, Clone)]
pub struct RuntimePolicy {
    pub api_base: String,
    pub app_env: String,
    pub api_token: String,
    pub max_retries: usize,
    pub strict_mode: bool,
}

pub fn load() -> RuntimePolicy {
    let api_base = env::var("API_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:80".to_string());
    let app_env = env::var("APP_ENV").unwrap_or_else(|_| "dev".to_string());
    let api_token = env::var("API_TOKEN").unwrap_or_default();
    let max_retries = env::var("MAX_RETRIES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1);
    let strict_mode = matches!(
        env::var("STRICT_MODE").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE")
    );
    RuntimePolicy {
        api_base,
        app_env,
        api_token,
        max_retries,
        strict_mode,
    }
}
"""

RUST_REPORT_RS = r"""pub fn kv_line(key: &str, value: &str) -> String {
    format!("{}={}\n", key, value)
}

pub fn audit_tag(component: &str, status: &str, detail: &str) -> String {
    format!("[{}] {}:{}", component, status, detail)
}
"""


def _sanitize_rust_crate_file(text: str, *, crate_mod: str = "vendor", is_mod_root: bool = False) -> str:
    """Adapt a verbatim pure-std Rust OSS crate file so it compiles cleanly as `mod vendor;`."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        s = lines[i].lstrip()
        # Comment out crate-root-only inner attributes (#![no_std], #![deny(...)], #![cfg_attr(...)], etc.)
        if s.startswith("#!["):
            depth = lines[i].count("[") - lines[i].count("]")
            out.append("// " + lines[i])
            while depth > 0 and i + 1 < len(lines):
                i += 1
                depth += lines[i].count("[") - lines[i].count("]")
                out.append("// " + lines[i])
            i += 1
            continue
        if re.match(r"^\s*extern\s+crate\s+(?:alloc|core|std)\s*;", lines[i]):
            out.append("// " + lines[i])
            i += 1
            continue
        line = lines[i]
        # Convert inner doc comments (`//!` and `/*!`) to plain comments so submodule compilation never hits E0753
        if s.startswith("//!"):
            line = line.replace("//!", "//", 1)
        elif s.startswith("/*!"):
            line = line.replace("/*!", "/*", 1)
        # Strip #[cfg(feature = "std")] / #[cfg(feature = "alloc")] so std APIs stay enabled
        line = re.sub(r'#\[cfg\(feature\s*=\s*"(?:std|alloc)"\)\]', "", line)
        # Map `alloc::` -> `std::` in pure-std mode
        line = re.sub(r"\balloc::", "std::", line)
        # Re-root `crate::` references inside vendor crate to `crate::vendor::`
        line = re.sub(rf"\bcrate::(?!{re.escape(crate_mod)}::|__tinker_trace::)", f"crate::{crate_mod}::", line)
        out.append(line)
        i += 1
    return "\n".join(out) + "\n"


def _read_rust_crate_files(repo_dir: Path, src_rels: list[str], *, crate_mod: str = "vendor") -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in src_rels:
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Rust OSS file: {rel}")
        raw = p.read_text(encoding="utf-8", errors="replace")
        # Map src/lib.rs -> src/vendor/mod.rs, src/foo.rs -> src/vendor/foo.rs
        sub = rel[4:] if rel.startswith("src/") else rel
        is_root = (sub == "lib.rs")
        dest = f"src/{crate_mod}/mod.rs" if is_root else f"src/{crate_mod}/{sub}"
        out[dest] = _sanitize_rust_crate_file(raw, crate_mod=crate_mod, is_mod_root=is_root)
    return out


def _run_rust_repo_specs(
    repo: str,
    src_rels: list[str],
    family: str,
    main_rs: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
    extra_files: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo) as (repo_dir, oss_meta):
        oss_texts = _read_rust_crate_files(repo_dir, src_rels)
        files = {
            **oss_texts,
            **(extra_files or {}),
            "src/http_client.rs": RUST_HTTP_CLIENT_RS,
            "src/fs_store.rs": RUST_FS_STORE_RS,
            "src/policy.rs": RUST_POLICY_RS,
            "src/report.rs": RUST_REPORT_RS,
            "src/main.rs": main_rs,
        }
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "rust",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/main.rs",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 25000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:rust:{family}",
                    pair_id=pair["pair_id"],
                    pair_role=role,
                    features=[*(features or []), *(pair.get("features") or [])],
                    tier=5,
                    track=track,
                    benchmark=benchmark,
                    enable_handover=bool(pair.get("enable_handover", False)),
                    handover_summary=pair.get("handover_summary", ""),
                )
                pair_rows.append(row)
            verify_pair_divergence(pair_rows[0], pair_rows[1])
            rows.extend(pair_rows)
    return rows


# ---------------------------------------------------------------------------
# Wave 17A Rust Training Builder (6 real OSS crates -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_rust_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. RazrFalcon/pico-args — CLI argument parsing + HTTP retry/auth + atomic sync
    pico_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

use std::ffi::OsString;

fn main() {
    let pol = policy::load();
    let raw_args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut pargs = vendor::Arguments::from_vec(raw_args);
    let tenant: String = pargs.opt_value_from_str("--tenant").unwrap().unwrap_or_else(|| "core".to_string());
    let limit: usize = pargs.opt_value_from_str("--limit").unwrap().unwrap_or(10);
    let dry_run = pargs.contains("--dry-run");

    let cfg = fs_store::read_text("config/sync.cfg").unwrap_or_default();
    let prefix = cfg.trim();
    let mut auth = if pol.api_token.is_empty() { String::new() } else { format!("Bearer {}", pol.api_token) };
    let path = format!("/v1/items?tenant={}&limit={}&prefix={}", tenant, limit, prefix);

    let (mut resp, mut tries) = http_client::get_with_retry(&pol.api_base, &path, Some(&auth), pol.max_retries);
    if resp.status == 401 {
        let ref_resp = http_client::request(&pol.api_base, "POST", "/v1/auth/refresh", None, Some("{\"grant\":\"sync\"}"));
        if ref_resp.status == 200 {
            auth = format!("Bearer {}", ref_resp.body.trim());
            let (r2, t2) = http_client::get_with_retry(&pol.api_base, &path, Some(&auth), pol.max_retries);
            resp = r2;
            tries += t2;
        }
    }
    if resp.status != 200 {
        let _ = fs_store::append_line("wal/sync.log", &format!("ERR:{}:{}", tenant, resp.status));
        eprintln!("fetch failed status={}", resp.status);
        std::process::exit(4);
    }

    let items: Vec<&str> = resp.body.split(',').filter(|s| !s.trim().is_empty()).collect();
    let kept = items.len().min(limit);
    let out = format!("tenant={}\nkept={}\ndry={}\ntries={}\nitems={}\n",
        tenant, kept, dry_run, tries, items[..kept].join("|"));
    fs_store::write_atomic("out/sync.txt", &out).unwrap();
    if !dry_run {
        fs_store::remove_if_exists("locks/sync.lock");
        let _ = http_client::request(&pol.api_base, "POST", "/v1/sync/ack", Some(&auth), Some(&out));
    }
    println!("PICO_SYNC tenant={} kept={} dry={} tries={}", tenant, kept, dry_run, tries);
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "RazrFalcon/pico-args",
            ["src/lib.rs"],
            "w17a-rust-pico-args-sync",
            pico_main,
            [
                {
                    "pair_id": "w17a-rust-pico-pair-auth-retry",
                    "features": ["pico-args", "http-retry", "auth-refresh", "lock-unlink"],
                    "a": {
                        "id": "w17a-rust-pico-retry-a",
                        "argv": ["--tenant", "alpha", "--limit", "2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "valid-1", "MAX_RETRIES": "3"},
                            "fs": {"config/sync.cfg": "eu\n", "locks/sync.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/items", "query": {"tenant": "alpha", "limit": "2", "prefix": "eu"},
                                "headers": {"Authorization": "Bearer valid-1"},
                                "responses": [
                                    {"status": 503, "body": "wait"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "a1,a2,a3"},
                                ],
                            },
                            {"method": "POST", "path": "/v1/sync/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-pico-auth-b",
                        "argv": ["--tenant", "alpha", "--limit", "2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "stale-1", "MAX_RETRIES": "2"},
                            "fs": {"config/sync.cfg": "eu\n", "locks/sync.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/items", "query": {"tenant": "alpha", "limit": "2", "prefix": "eu"}, "headers": {"Authorization": "Bearer stale-1"}, "status": 401, "body": "expired"},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "fresh-9"},
                            {"method": "GET", "path": "/v1/items", "query": {"tenant": "alpha", "limit": "2", "prefix": "eu"}, "headers": {"Authorization": "Bearer fresh-9"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "b1,b2"},
                            {"method": "POST", "path": "/v1/sync/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-pico-pair-dryrun",
                    "enable_handover": True,
                    "handover_summary": "Parsed CLI flags via RazrFalcon/pico-args and fetched tenant items; complete dry-run vs live commit.",
                    "features": ["pico-args", "cli-flags"],
                    "a": {
                        "id": "w17a-rust-pico-live-c",
                        "argv": ["--tenant", "beta", "--limit", "3"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/sync.cfg": "us\n", "locks/sync.lock": "held"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/items", "query": {"tenant": "beta", "limit": "3", "prefix": "us"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "x1,x2"},
                            {"method": "POST", "path": "/v1/sync/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-pico-dry-d",
                        "argv": ["--tenant", "beta", "--limit", "3", "--dry-run"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/sync.cfg": "us\n", "locks/sync.lock": "held"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/items", "query": {"tenant": "beta", "limit": "3", "prefix": "us"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "x1,x2"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["pico-args"],
        ))
    except Exception as exc:
        errors.append(f"rust/pico-args: {exc}")

    # 2. dtolnay/ryu — Fast IEEE-754 float formatting for financial FX telemetry export
    ryu_main = r"""mod fs_store;
mod http_client;
mod policy;
mod report;
mod vendor;

fn main() {
    let pol = policy::load();
    let pair = std::env::args().nth(1).unwrap_or_else(|| "EURUSD".to_string());
    let local_raw = fs_store::read_text("data/prices.txt").unwrap();

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/fx-mult?pair={}", pair), None, pol.max_retries);
    let mult: f64 = if resp.status == 200 { resp.body.trim().parse().unwrap_or(1.0) } else { 1.0 };

    let mut buf = vendor::Buffer::new();
    let mut out = String::new();
    let mut total: f64 = 0.0;
    let mut count: usize = 0;
    for line in local_raw.lines() {
        if let Some((sym, raw)) = line.split_once('=') {
            let v: f64 = raw.trim().parse().unwrap_or(0.0) * mult;
            total += v;
            count += 1;
            out.push_str(&report::kv_line(sym.trim(), buf.format(v)));
        }
    }
    let tot_s = buf.format(total).to_string();
    fs_store::write_atomic("out/fx_prices.txt", &out).unwrap();
    fs_store::remove_if_exists("locks/fx.lock");
    let ack = http_client::request(&pol.api_base, "POST", "/v1/fx/ack", None, Some(&format!("{{\"pair\":\"{}\",\"total\":{}}}", pair, tot_s)));
    println!("RYU_FX pair={} count={} total={} tries={} ack={}", pair, count, tot_s, tries, ack.status);
}
"""
    try:
        with clone_oss_repo("dtolnay/ryu") as (repo_dir, _):
            ryu_rels = sorted(
                str(p.relative_to(repo_dir))
                for p in (repo_dir / "src").rglob("*.rs")
                if p.is_file()
            )
        all_rows.extend(_run_rust_repo_specs(
            "dtolnay/ryu",
            ryu_rels,
            "w17a-rust-ryu-fx-format",
            ryu_main,
            [
                {
                    "pair_id": "w17a-rust-ryu-pair-mult",
                    "features": ["dtolnay-ryu", "http-retry", "http-post"],
                    "a": {
                        "id": "w17a-rust-ryu-eur-a",
                        "argv": ["EURUSD"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/prices.txt": "itemA=12.5\nitemB=4.25\n", "locks/fx.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/fx-mult", "query": {"pair": "EURUSD"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "1.2"}],
                            },
                            {"method": "POST", "path": "/v1/fx/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-ryu-gbp-b",
                        "argv": ["GBPUSD"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/prices.txt": "itemA=12.5\nitemB=4.25\n", "locks/fx.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx-mult", "query": {"pair": "GBPUSD"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "0.8"},
                            {"method": "POST", "path": "/v1/fx/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-ryu-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Loaded multi-file dtolnay/ryu float formatter and fetched FX multiplier; write fx_prices.txt and POST ack.",
                    "features": ["dtolnay-ryu", "fallback"],
                    "a": {
                        "id": "w17a-rust-ryu-live-c",
                        "argv": ["JPYUSD"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/prices.txt": "bond=2.5\ncash=10.0\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx-mult", "query": {"pair": "JPYUSD"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "2.0"},
                            {"method": "POST", "path": "/v1/fx/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-ryu-404-d",
                        "argv": ["JPYUSD"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/prices.txt": "bond=2.5\ncash=10.0\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/fx-mult", "query": {"pair": "JPYUSD"}, "status": 404, "body": "none"},
                            {"method": "POST", "path": "/v1/fx/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["dtolnay-ryu"],
        ))
    except Exception as exc:
        errors.append(f"rust/ryu: {exc}")

    # 3. dtolnay/itoa — Fast integer formatting for high-precision telemetry export
    itoa_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

fn main() {
    let pol = policy::load();
    let host = std::env::args().nth(1).unwrap_or_else(|| "n1".to_string());
    let local_raw = fs_store::read_text("data/counters.txt").unwrap();
    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/scale?host={}", host), None, pol.max_retries);
    let factor: i64 = if resp.status == 200 { resp.body.trim().parse().unwrap_or(1) } else { 1 };

    let mut out = String::new();
    let mut sum: i64 = 0;
    let mut buf = vendor::Buffer::new();
    for line in local_raw.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let n: i64 = v.trim().parse().unwrap_or(0) * factor;
            sum += n;
            out.push_str(k.trim());
            out.push('=');
            out.push_str(buf.format(n));
            out.push('\n');
        }
    }
    let total_str = buf.format(sum).to_string();
    fs_store::write_atomic("out/scaled.txt", &out).unwrap();
    let ack = http_client::request(&pol.api_base, "POST", "/v1/metrics/push", None, Some(&format!("{{\"host\":\"{}\",\"sum\":{}}}", host, total_str)));
    println!("ITOA_METRICS host={} sum={} factor={} tries={} ack={}", host, total_str, factor, tries, ack.status);
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "dtolnay/itoa",
            ["src/lib.rs", "src/u128_ext.rs"],
            "w17a-rust-itoa-metrics",
            itoa_main,
            [
                {
                    "pair_id": "w17a-rust-itoa-pair-scale",
                    "features": ["itoa", "http-post"],
                    "a": {
                        "id": "w17a-rust-itoa-scale10-a",
                        "argv": ["web1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/counters.txt": "reqs=42\nerrs=-3\nhits=120\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scale", "query": {"host": "web1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "10"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-itoa-scale100-b",
                        "argv": ["web1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/counters.txt": "reqs=42\nerrs=-3\nhits=120\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scale", "query": {"host": "web1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "100"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-itoa-pair-retry",
                    "features": ["itoa", "http-retry"],
                    "a": {
                        "id": "w17a-rust-itoa-retry-c",
                        "argv": ["db1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/counters.txt": "qps=500\nmiss=12\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/scale", "query": {"host": "db1"},
                                "responses": [{"status": 429, "body": "slow"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "4"}],
                            },
                            {"method": "POST", "path": "/v1/metrics/push", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-itoa-fallback-d",
                        "argv": ["db1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"data/counters.txt": "qps=500\nmiss=12\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scale", "query": {"host": "db1"}, "status": 429, "body": "slow"},
                            {"method": "POST", "path": "/v1/metrics/push", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["dtolnay-itoa"],
        ))
    except Exception as exc:
        errors.append(f"rust/itoa: {exc}")

    # 4. briansmith/untrusted — Safe binary TLV frame decoder from hex HTTP payload
    untrusted_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

fn hex_decode(s: &str) -> Vec<u8> {
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < clean.len() {
        let hi = (clean[i] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (clean[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn decode_tlv(bytes: &[u8]) -> Result<Vec<(u8, String)>, &'static str> {
    let input = vendor::Input::from(bytes);
    input.read_all("trailing", |r| {
        let mut records = Vec::new();
        while !r.at_end() {
            let tag = r.read_byte().map_err(|_| "eof-tag")?;
            let len = r.read_byte().map_err(|_| "eof-len")? as usize;
            let val = r.read_bytes(len).map_err(|_| "short-val")?;
            let text = std::str::from_utf8(val.as_slice_less_safe()).map_err(|_| "utf8")?;
            records.push((tag, text.to_string()));
        }
        Ok(records)
    })
}

fn main() {
    let pol = policy::load();
    let pkt = std::env::args().nth(1).unwrap_or_else(|| "p1".to_string());
    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/packet?id={}", pkt), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }
    let bytes = hex_decode(&resp.body);
    match decode_tlv(&bytes) {
        Ok(recs) => {
            let mut out = String::new();
            for (t, v) in &recs {
                out.push_str(&format!("tag={}:{}\n", t, v));
            }
            fs_store::write_atomic("out/tlv.txt", &out).unwrap();
            fs_store::remove_if_exists("locks/tlv.lock");
            println!("UNTRUSTED_OK pkt={} records={} tries={}", pkt, recs.len(), tries);
        }
        Err(e) => {
            let _ = fs_store::append_line("wal/bad_packets.log", &format!("{}:{}", pkt, e));
            eprintln!("decode error: {}", e);
            std::process::exit(6);
        }
    }
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "briansmith/untrusted",
            ["src/lib.rs", "src/input.rs", "src/reader.rs", "src/no_panic.rs"],
            "w17a-rust-untrusted-tlv",
            untrusted_main,
            [
                {
                    "pair_id": "w17a-rust-untrusted-pair-valid-trunc",
                    "features": ["untrusted", "binary-tlv", "wal-append"],
                    "a": {
                        "id": "w17a-rust-untrusted-valid-a",
                        "argv": ["p10"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"locks/tlv.lock": "1"}},
                        "httpFixtures": [
                            # tag=1 len=2 "OK", tag=2 len=3 "404"
                            {"method": "GET", "path": "/v1/packet", "query": {"id": "p10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "01024f4b0203343034"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-untrusted-trunc-b",
                        "argv": ["p10"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local"}, "fs": {"locks/tlv.lock": "1"}},
                        "httpFixtures": [
                            # tag=1 len=5 but only 2 bytes -> short-val error!
                            {"method": "GET", "path": "/v1/packet", "query": {"id": "p10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "01054f4b"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-untrusted-pair-multi",
                    "features": ["untrusted", "http-retry"],
                    "a": {
                        "id": "w17a-rust-untrusted-1rec-c",
                        "argv": ["p20"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {}},
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/packet", "query": {"id": "p20"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "0703616263"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-untrusted-2rec-d",
                        "argv": ["p20"],
                        "initialWorld": {"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {}},
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/packet", "query": {"id": "p20"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "070361626308027879"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["briansmith-untrusted"],
        ))
    except Exception as exc:
        errors.append(f"rust/untrusted: {exc}")

    # 5. comex/rust-shlex — POSIX shell command tokenizer & policy validator
    shlex_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

fn main() {
    let pol = policy::load();
    let job = std::env::args().nth(1).unwrap_or_else(|| "build".to_string());
    let allow_raw = fs_store::read_text("config/allowed_bins.txt").unwrap();
    let allowed: Vec<&str> = allow_raw.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/job-cmd?job={}", job), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }
    let words = match vendor::split(resp.body.trim()) {
        Some(w) if !w.is_empty() => w,
        _ => {
            let _ = fs_store::append_line("wal/cmd_audit.log", &format!("MALFORMED:{}", job));
            eprintln!("unterminated quote or empty command");
            std::process::exit(5);
        }
    };

    let bin = words[0].as_str();
    let ok = allowed.contains(&bin);
    let quoted = vendor::try_join(words.iter().map(|s| s.as_str())).unwrap_or_default();
    let verdict = if ok { "APPROVED" } else { "BLOCKED" };
    fs_store::write_atomic("out/cmd.txt", &format!("verdict={}\nbin={}\nargc={}\nquoted={}\n", verdict, bin, words.len(), quoted)).unwrap();
    let _ = fs_store::append_line("wal/cmd_audit.log", &format!("{}:{}:{}", job, verdict, bin));
    println!("SHLEX_AUDIT job={} verdict={} argc={} tries={}", job, verdict, words.len(), tries);
    if !ok && pol.strict_mode {
        std::process::exit(8);
    }
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "comex/rust-shlex",
            ["src/lib.rs", "src/bytes.rs"],
            "w17a-rust-shlex-audit",
            shlex_main,
            [
                {
                    "pair_id": "w17a-rust-shlex-pair-policy",
                    "features": ["shlex", "strict-gate", "wal-append"],
                    "a": {
                        "id": "w17a-rust-shlex-allow-a",
                        "argv": ["deploy"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/allowed_bins.txt": "rsync\ntar\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/job-cmd", "query": {"job": "deploy"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "rsync -az 'build out/' /srv/app"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-shlex-block-b",
                        "argv": ["deploy"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/allowed_bins.txt": "rsync\ntar\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/job-cmd", "query": {"job": "deploy"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "rm -rf '/srv/app'"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-shlex-pair-quote-err",
                    "features": ["shlex", "quote-error"],
                    "a": {
                        "id": "w17a-rust-shlex-valid-quote-c",
                        "argv": ["pack"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/allowed_bins.txt": "tar\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/job-cmd", "query": {"job": "pack"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tar -cf \"a b.tar\" src/"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-shlex-bad-quote-d",
                        "argv": ["pack"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/allowed_bins.txt": "tar\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/job-cmd", "query": {"job": "pack"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tar -cf \"unclosed src/"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["rust-shlex"],
        ))
    except Exception as exc:
        errors.append(f"rust/shlex: {exc}")

    # 6. jedisct1/rust-hmac-sha256 — Webhook HMAC-SHA256 signer & verifier
    hmac_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn main() {
    let pol = policy::load();
    let event_id = std::env::args().nth(1).unwrap_or_else(|| "ev1".to_string());
    let secret = fs_store::read_text("config/webhook.key").unwrap();
    let secret = secret.trim();

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/webhook?id={}", event_id), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }
    let (given_sig, payload) = resp.body.split_once('|').unwrap_or(("", &resp.body));
    let expected = to_hex(&vendor::HMAC::mac(payload.as_bytes(), secret.as_bytes()));
    let valid = given_sig == expected;

    let out = format!("event={}\nvalid={}\nexpected={}\n", event_id, valid, &expected[..16]);
    fs_store::write_atomic("out/verify.txt", &out).unwrap();
    if valid {
        fs_store::remove_if_exists("locks/webhook.lock");
        let _ = http_client::request(&pol.api_base, "POST", "/v1/webhook/accept", None, Some(&format!("{{\"id\":\"{}\",\"sig\":\"{}\"}}", event_id, &expected[..16])));
    } else {
        let _ = fs_store::append_line("wal/rejected.log", &format!("{}:bad_sig", event_id));
    }
    println!("HMAC_VERIFY event={} valid={} prefix={} tries={}", event_id, valid, &expected[..12], tries);
    if !valid && pol.strict_mode {
        std::process::exit(7);
    }
}
"""
    try:
        import hashlib, hmac as py_hmac
        sig_ok_1 = py_hmac.new(b"s3cr3t-key", b"order=99&amt=450", hashlib.sha256).hexdigest()
        sig_ok_2 = py_hmac.new(b"key-prod", b"refund=12", hashlib.sha256).hexdigest()
        all_rows.extend(_run_rust_repo_specs(
            "jedisct1/rust-hmac-sha256",
            ["src/lib.rs"],
            "w17a-rust-hmac-webhook",
            hmac_main,
            [
                {
                    "pair_id": "w17a-rust-hmac-pair-sig",
                    "features": ["hmac-sha256", "http-post", "lock-unlink"],
                    "a": {
                        "id": "w17a-rust-hmac-valid-a",
                        "argv": ["ev101"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/webhook.key": "s3cr3t-key\n", "locks/webhook.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/webhook", "query": {"id": "ev101"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": f"{sig_ok_1}|order=99&amt=450"},
                            {"method": "POST", "path": "/v1/webhook/accept", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-hmac-tampered-b",
                        "argv": ["ev101"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"config/webhook.key": "s3cr3t-key\n", "locks/webhook.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/webhook", "query": {"id": "ev101"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": f"{sig_ok_1}|order=99&amt=999"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rust-hmac-pair-key-rotation",
                    "features": ["hmac-sha256", "http-retry"],
                    "a": {
                        "id": "w17a-rust-hmac-newkey-c",
                        "argv": ["ev202"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/webhook.key": "key-prod\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/webhook", "query": {"id": "ev202"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": f"{sig_ok_2}|refund=12"}],
                            },
                            {"method": "POST", "path": "/v1/webhook/accept", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rust-hmac-oldkey-d",
                        "argv": ["ev202"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/webhook.key": "key-old\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/webhook", "query": {"id": "ev202"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": f"{sig_ok_2}|refund=12"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["rust-hmac-sha256"],
        ))
    except Exception as exc:
        errors.append(f"rust/hmac-sha256: {exc}")

    if errors:
        print(f"[wave17a-rust] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`rust-messy-io`, 3 DISJOINT OSS crates -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_rust_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. orlp/glidesort — Multi-file adaptive hybrid sort on sandbox + HTTP records (4 tasks, 2 pairs)
    glide_main = r"""mod fs_store;
mod http_client;
mod policy;
mod report;
mod vendor;

fn main() {
    let pol = policy::load();
    let order = std::env::args().nth(1).unwrap_or_else(|| "asc".to_string());
    let local_raw = fs_store::read_text("data/scores.txt").unwrap_or_default();

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/scores?order={}", order), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }
    let mut records: Vec<(i64, String)> = Vec::new();
    for line in local_raw.lines().chain(resp.body.lines()) {
        if let Some((name, val)) = line.split_once(':') {
            if let Ok(n) = val.trim().parse::<i64>() {
                records.push((n, name.trim().to_string()));
            }
        }
    }
    if order == "desc" {
        vendor::sort_by(&mut records, |a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    } else {
        vendor::sort_by(&mut records, |a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut out = String::new();
    for (score, name) in &records {
        out.push_str(&report::kv_line(name, &score.to_string()));
    }
    fs_store::write_atomic("out/ranked.txt", &out).unwrap();
    fs_store::remove_if_exists("locks/rank.lock");
    let top = records.first().map(|(_, n)| n.as_str()).unwrap_or("none");
    println!("GLIDESORT order={} count={} top={} tries={}", order, records.len(), top, tries);
}
"""
    try:
        with clone_oss_repo("orlp/glidesort") as (repo_dir, _):
            glide_rels = sorted(
                str(p.relative_to(repo_dir))
                for p in (repo_dir / "src").rglob("*.rs")
                if p.is_file()
            )
        all_rows.extend(_run_rust_repo_specs(
            "orlp/glidesort",
            glide_rels,
            "rpbv2-rust-glidesort-rank",
            glide_main,
            [
                {
                    "pair_id": "rpbv2-rust-glide-pair-order",
                    "features": ["glidesort", "http-retry", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-rust-glide-asc-a",
                        "argv": ["asc"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/scores.txt": "nodeB:40\nnodeA:15\n", "locks/rank.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/scores", "query": {"order": "asc"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "nodeC:25\nnodeD:15\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rust-glide-desc-b",
                        "argv": ["desc"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/scores.txt": "nodeB:40\nnodeA:15\n", "locks/rank.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scores", "query": {"order": "desc"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "nodeC:25\nnodeD:15\n"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-rust-glide-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Loaded multi-file orlp/glidesort adaptive sorter and merged local + HTTP scores; emit out/ranked.txt.",
                    "features": ["glidesort"],
                    "a": {
                        "id": "rpbv2-rust-glide-tie1-c",
                        "argv": ["asc"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/scores.txt": "z:10\na:10\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scores", "query": {"order": "asc"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "m:5\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rust-glide-tie2-d",
                        "argv": ["asc"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/scores.txt": "z:10\na:10\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/scores", "query": {"order": "asc"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "m:20\n"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="rust-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["orlp-glidesort"],
        ))
    except Exception as exc:
        errors.append(f"bench-rust/glidesort: {exc}")

    # 2. RazrFalcon/xmlwriter — Streaming XML serializer emitting escaped feeds from HTTP items (4 tasks, 2 pairs)
    xmlw_main = r"""mod fs_store;
mod http_client;
mod policy;
mod report;
mod vendor;

fn main() {
    let pol = policy::load();
    let feed = std::env::args().nth(1).unwrap_or_else(|| "alerts".to_string());
    let title = fs_store::read_text("config/title.txt").unwrap_or_else(|_| "Feed".to_string());
    let title = title.trim();

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/feed?name={}", feed), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }

    let mut buf: Vec<u8> = Vec::new();
    let mut w = vendor::XmlWriter::new(&mut buf, vendor::Options {
        use_single_quote: false,
        indent: vendor::Indent::Spaces(2),
        attributes_indent: vendor::Indent::None,
        enable_self_closing: true,
    });
    w.write_declaration().unwrap();
    w.start_element("feed").unwrap();
    w.write_attribute("name", &feed).unwrap();
    w.write_attribute("title", title).unwrap();
    let mut items = 0usize;
    for line in resp.body.lines() {
        if let Some((sev, msg)) = line.split_once(':') {
            items += 1;
            w.start_element("entry").unwrap();
            w.write_attribute("severity", sev.trim()).unwrap();
            w.write_text(msg.trim()).unwrap();
            w.end_element().unwrap();
        }
    }
    w.end_document().unwrap();
    let xml = String::from_utf8(buf).unwrap();
    fs_store::write_atomic("out/feed.xml", &xml).unwrap();
    fs_store::append_line("wal/feed.log", &report::audit_tag("xmlwriter", &feed, &items.to_string())).unwrap();
    let ack = http_client::request(&pol.api_base, "POST", "/v1/feed/ack", None, Some(&format!("{{\"feed\":\"{}\",\"items\":{}}}", feed, items)));
    println!("XMLWRITER feed={} items={} bytes={} tries={} ack={}", feed, items, xml.len(), tries, ack.status);
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "RazrFalcon/xmlwriter",
            ["src/lib.rs"],
            "rpbv2-rust-xmlwriter-feed",
            xmlw_main,
            [
                {
                    "pair_id": "rpbv2-rust-xmlw-pair-escape",
                    "features": ["xmlwriter", "http-post", "wal-append"],
                    "a": {
                        "id": "rpbv2-rust-xmlw-plain-a",
                        "argv": ["ops"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/title.txt": "Ops Feed\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/feed", "query": {"name": "ops"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "INFO:all clear\nWARN:disk 80pct\n"},
                            {"method": "POST", "path": "/v1/feed/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rust-xmlw-escaped-b",
                        "argv": ["ops"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/title.txt": "Ops & Alerts\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/feed", "query": {"name": "ops"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "CRIT:db <primary> & replica\n"},
                            {"method": "POST", "path": "/v1/feed/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-rust-xmlw-pair-retry",
                    "features": ["xmlwriter", "http-retry"],
                    "a": {
                        "id": "rpbv2-rust-xmlw-retry-c",
                        "argv": ["sec"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/title.txt": "Sec\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/feed", "query": {"name": "sec"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "OK:cert valid\n"}],
                            },
                            {"method": "POST", "path": "/v1/feed/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rust-xmlw-multi-d",
                        "argv": ["sec"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/title.txt": "Sec\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/feed", "query": {"name": "sec"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "OK:cert valid\nWARN:rot 7d\nCRIT:key old\n"},
                            {"method": "POST", "path": "/v1/feed/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="rust-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["razrfalcon-xmlwriter"],
        ))
    except Exception as exc:
        errors.append(f"bench-rust/xmlwriter: {exc}")

    # 3. rust-lang/rustc-demangle — Official Rust symbol demangler on HTTP crash traces (2 tasks, 1 pair)
    demangle_main = r"""mod fs_store;
mod http_client;
mod policy;
mod vendor;

fn main() {
    let pol = policy::load();
    let crash_id = std::env::args().nth(1).unwrap_or_else(|| "c1".to_string());
    let mode = fs_store::read_text("config/mode.txt").unwrap_or_else(|_| "alt".to_string());
    let alt = mode.trim() == "alt";

    let (resp, tries) = http_client::get_with_retry(&pol.api_base, &format!("/v1/crash?id={}", crash_id), None, pol.max_retries);
    if resp.status != 200 {
        std::process::exit(4);
    }

    let mut out = String::new();
    let mut count = 0usize;
    for sym in resp.body.lines() {
        let sym = sym.trim();
        if sym.is_empty() { continue; }
        count += 1;
        let d = vendor::demangle(sym);
        if alt {
            out.push_str(&format!("{:#}\n", d));
        } else {
            out.push_str(&format!("{}\n", d));
        }
    }
    fs_store::write_atomic("out/stack.txt", &out).unwrap();
    fs_store::remove_if_exists("locks/crash.lock");
    println!("DEMANGLE crash={} frames={} alt={} tries={}", crash_id, count, alt, tries);
}
"""
    try:
        all_rows.extend(_run_rust_repo_specs(
            "rust-lang/rustc-demangle",
            ["src/lib.rs", "src/legacy.rs", "src/v0.rs"],
            "rpbv2-rust-demangle-crash",
            demangle_main,
            [
                {
                    "pair_id": "rpbv2-rust-demangle-pair-format",
                    "features": ["rustc-demangle", "v0-legacy"],
                    "a": {
                        "id": "rpbv2-rust-demangle-alt-a",
                        "argv": ["c99"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mode.txt": "alt\n", "locks/crash.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/crash", "query": {"id": "c99"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "_ZN4core3fmt5write17h1234567890abcdefE\n_RNvC6_123foo3bar\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rust-demangle-full-b",
                        "argv": ["c99"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mode.txt": "full\n", "locks/crash.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/crash", "query": {"id": "c99"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "_ZN4core3fmt5write17h1234567890abcdefE\n_RNvC6_123foo3bar\n"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="rust-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["rustc-demangle"],
        ))
    except Exception as exc:
        errors.append(f"bench-rust/rustc-demangle: {exc}")

    if errors:
        print(f"[bench-v2-rust] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
