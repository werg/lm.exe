"""Track 3: Multi-Handover Mega-OOC Streaming & Multi-Module Formal/RTL Chains.

8 tasks (6 train / 2 dev):
  - Subtrack 3A (4 tasks: 3 train / 1 dev, `StreamingScratchEnv`, `streaming_scratch_cli`):
      Real OSS storage/codec/index repos (`cockroachdb/pebble`, `parquet-go/parquet-go`,
      `quickwit-oss/tantivy`, `spacejam/sled`) + 3 large deterministic structured shards under
      `src://data/` totaling >= 16 MB (`max_slice_bytes=4096`), exercising `artifact.inspect`,
      cursor-batched `artifact.slice`, `scratch://`, `scratch.mem`, and 2 explicit
      `context.handover` compaction cycles across Python, Go, Rust, and C++.
  - Subtrack 3B (4 tasks: 3 train / 1 dev, `FormalLoopEnv` + `RtlLoopEnv`):
      2 multi-lemma Lean 4 tasks (`TensorLean/TensorLean`, `sdiehl/zero-to-qed`) verified live via
      `lean` v4.36.0 + 2 multi-module Verilog RTL tasks (`hamsternz/DisplayPort_Verilog`,
      `abdelazeem201/Systolic-array-implementation-in-RTL-for-TPU`) with 5 real submodules each,
      verified live via `iverilog` v14.0 + `vvp` VCD waveform diffing.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import struct
from typing import Any
import zlib

import wave22c_formal_native as w22c
import wave28e_verilog_rtl as w28e
from tinker_multimodal.rtl_loop import (
    format_tool_call,
    run_verilog_simulation,
    strip_verilog_comments,
    verify_rtl_candidate,
)

from stage8a_wave6_common import (
    LINEAGE,
    TRACK3_NAME,
    clone_ephemeral_repo,
    collect_upstream_files,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    has_bug_comment,
    has_rep_loop,
    local_tempdir,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    sanitize_upstream_text,
    sha256_text,
    slug_id,
    write_artifact_tar_gz,
)

OOC_MIN_BYTES = 16_000_000


# =============================================================================
# Subtrack 3A: Deterministic Streaming Shard Generators (>= 16 MB each)
# =============================================================================

def _gen_wal_shards(
    td: Path,
    repo_tokens: list[str],
    seed: int,
    *,
    wal_records: int,
    event_records: int,
    catalog_rows: int,
) -> tuple[Path, Path, Path]:
    """Generate Binary WAL + NDJSON events + TSV shard catalog (streaming to disk, low RAM)."""
    p_wal = td / "wal_segments.bin"
    p_evt = td / "events.ndjson"
    p_cat = td / "catalog.tsv"
    n_tok = max(1, len(repo_tokens))
    n_shards = min(64, max(8, catalog_rows))

    with p_wal.open("wb") as fh:
        fh.write(struct.pack("<8sI", b"WAL06A01", wal_records))
        for i in range(1, wal_records + 1):
            lsn = i
            op = 2 if (i % 11 == 0) else 1
            shard = (i * 7 + seed) % n_shards
            kname = f"{repo_tokens[(i + seed) % n_tok]}_{(i * 13 + seed) % 120:03d}".encode("ascii")
            val_num = ((i * 29 + seed * 3) % 900) + 10
            val_b = f"v={val_num};t={repo_tokens[(i * 3) % n_tok]}".encode("ascii")
            meta = struct.pack("<IBBHH", lsn, op, shard, len(kname), len(val_b))
            crc = zlib.crc32(meta + kname + val_b) & 0xFFFFFFFF
            if i % 37 == 0:
                crc ^= 0x5A5A5A5A
            fh.write(struct.pack("<IIBBHH", lsn, crc, op, shard, len(kname), len(val_b)))
            fh.write(kname)
            fh.write(val_b)

    with p_evt.open("wb") as fh:
        for i in range(1, event_records + 1):
            lsn = ((i * 5 + seed) % max(1, wal_records)) + 1
            shard = (lsn * 7 + seed) % n_shards
            w = ((i * 11 + seed) % 41) + 1
            src = repo_tokens[(i + seed) % n_tok]
            line = f'{{"seq":{i},"lsn":{lsn},"shard":{shard},"weight":{w},"src":"{src}"}}\n'
            fh.write(line.encode("ascii"))

    tiers = ("hot", "warm", "cold", "archive")
    regions = ("us-east", "eu-west", "ap-south", "us-west")
    with p_cat.open("wb") as fh:
        fh.write(b"shard_id\tregion\ttier\tquota\tnote\n")
        for r in range(catalog_rows):
            sid = r % n_shards
            tier = tiers[(sid + seed) % len(tiers)]
            reg = regions[(sid * 3 + seed) % len(regions)]
            quota = 1000 + (sid * 50)
            note = f"seg_{repo_tokens[r % n_tok]}_{r:06d}"
            fh.write(f"{sid}\t{reg}\t{tier}\t{quota}\t{note}\n".encode("ascii"))

    return p_wal, p_evt, p_cat


def _gen_tlv_merge_shards(
    td: Path,
    repo_tokens: list[str],
    seed: int,
    *,
    tlv_count: int,
    shard_a_rows: int,
    shard_b_rows: int,
) -> tuple[Path, Path, Path]:
    """Generate Columnar TLV telemetry + two sorted NDJSON event shards."""
    p_tlv = td / "telemetry.tlv"
    p_a = td / "events_a.ndjson"
    p_b = td / "events_b.ndjson"
    n_tok = max(1, len(repo_tokens))
    n_ent = min(256, max(32, tlv_count))

    with p_tlv.open("wb") as fh:
        fh.write(struct.pack("<8sI", b"TLV06A02", tlv_count))
        pad = b"P" * 20
        for i in range(tlv_count):
            ent = i % n_ent
            bkt = (ent * 5 + seed) % 4
            scale = ((ent * 13 + seed) % 9) + 1
            chk = ((ent * 2654435761) ^ (bkt * 97) ^ scale) & 0xFFFFFFFF
            if i >= n_ent and i % 43 == 0:
                chk ^= 0x12345678
            fh.write(struct.pack("<IIII", ent, bkt, scale, chk))
            fh.write(pad)

    with p_a.open("wb") as fh:
        ts = 10000
        for i in range(1, shard_a_rows + 1):
            ts += (i % 3)
            seq = i * 2
            ent = (i * 7 + seed) % n_ent
            delta = ((i * 19 + seed) % 61) - 25
            src = repo_tokens[i % n_tok]
            fh.write(f'{{"ts":{ts},"seq":{seq},"entity":{ent},"delta":{delta},"src":"{src}"}}\n'.encode("ascii"))

    with p_b.open("wb") as fh:
        ts = 10000
        for i in range(1, shard_b_rows + 1):
            ts += (i % 3)
            # Every 10th row intentionally shares (ts, seq) with shard A to exercise deduplication
            seq = (i * 2) if (i % 10 == 0) else (i * 2 + 1)
            ent = (i * 7 + seed) % n_ent if (i % 10 == 0) else (i * 11 + seed) % n_ent
            delta = (((i * 19 + seed) % 61) - 25) if (i % 10 == 0) else (((i * 23 + seed) % 61) - 25)
            src = repo_tokens[(i + 1) % n_tok]
            fh.write(f'{{"ts":{ts},"seq":{seq},"entity":{ent},"delta":{delta},"src":"{src}"}}\n'.encode("ascii"))

    return p_tlv, p_a, p_b


# Gold implementations for 3A (Python, Go, Rust, C++)
_3A_WAL_GOLD_PY = r"""import json, struct, sys, zlib

req = json.loads(sys.stdin.read())
min_lsn = int(req["min_lsn"])
top_k = int(req["top_k"])

tiers = {}
with open(req["catalog"], "r", encoding="utf-8") as fh:
    next(fh, None)
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            tiers[int(parts[0])] = parts[2]

evt_w = {}
with open(req["events"], "r", encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        obj = json.loads(line)
        lsn = int(obj["lsn"])
        evt_w[lsn] = evt_w.get(lsn, 0) + int(obj["weight"])

valid = 0
corrupt = 0
state = {}
with open(req["wal"], "rb") as fh:
    hdr = fh.read(12)
    magic, cnt = struct.unpack("<8sI", hdr)
    assert magic == b"WAL06A01"
    for _ in range(cnt):
        rec = fh.read(14)
        lsn, crc, op, shard, klen, vlen = struct.unpack("<IIBBHH", rec)
        key_b = fh.read(klen)
        val_b = fh.read(vlen)
        meta = struct.pack("<IBBHH", lsn, op, shard, klen, vlen)
        if (zlib.crc32(meta + key_b + val_b) & 0xFFFFFFFF) != crc:
            corrupt += 1
            continue
        valid += 1
        if lsn < min_lsn:
            continue
        key = key_b.decode("ascii")
        if op == 2:
            state.pop(key, None)
        else:
            vstr = val_b.decode("ascii")
            vnum = int(vstr.split(";")[0].split("=")[1])
            score = vnum + evt_w.get(lsn, 0)
            state[key] = (score, tiers.get(shard, "unknown"))

tier_totals = {}
for score, tier in state.values():
    tier_totals[tier] = tier_totals.get(tier, 0) + score
ranked = sorted(((k, sc) for k, (sc, _t) in state.items()), key=lambda x: (-x[1], x[0]))[:top_k]
print(json.dumps({
    "valid_records": valid,
    "corrupt_records": corrupt,
    "live_keys": len(state),
    "tier_totals": dict(sorted(tier_totals.items())),
    "top_keys": [[k, sc] for k, sc in ranked],
}, separators=(",", ":")))
"""

_3A_WAL_GOLD_CPP = r"""#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static uint32_t crc32_ieee(const uint8_t *d, size_t n) {
    static uint32_t tbl[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
            tbl[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = tbl[(c ^ d[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

static std::string parse_str(const std::string &s, const char *key) {
    std::string pat = std::string("\"") + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return "";
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = s.find('"', p + 1);
    if (p == std::string::npos) return "";
    auto e = s.find('"', p + 1);
    return s.substr(p + 1, e - p - 1);
}

static int64_t parse_int(const std::string &s, const char *key) {
    std::string pat = std::string("\"") + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return 0;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return 0;
    p++;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) p++;
    return std::stoll(s.substr(p));
}

int main() {
    std::string inp((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::string wal_p = parse_str(inp, "wal");
    std::string evt_p = parse_str(inp, "events");
    std::string cat_p = parse_str(inp, "catalog");
    int64_t min_lsn = parse_int(inp, "min_lsn");
    int top_k = (int)parse_int(inp, "top_k");

    std::unordered_map<int, std::string> tiers;
    {
        std::ifstream cf(cat_p);
        std::string line;
        std::getline(cf, line);
        while (std::getline(cf, line)) {
            size_t t1 = line.find('\t');
            if (t1 == std::string::npos) continue;
            size_t t2 = line.find('\t', t1 + 1);
            size_t t3 = line.find('\t', t2 + 1);
            int sid = std::stoi(line.substr(0, t1));
            tiers[sid] = line.substr(t2 + 1, t3 - t2 - 1);
        }
    }
    std::unordered_map<uint32_t, int64_t> evt_w;
    {
        std::ifstream ef(evt_p);
        std::string line;
        while (std::getline(ef, line)) {
            if (line.empty()) continue;
            uint32_t lsn = (uint32_t)parse_int(line, "lsn");
            int64_t w = parse_int(line, "weight");
            evt_w[lsn] += w;
        }
    }

    int64_t valid = 0, corrupt = 0;
    std::unordered_map<std::string, std::pair<int64_t, std::string>> state;
    {
        std::ifstream wf(wal_p, std::ios::binary);
        char magic[8];
        uint32_t cnt = 0;
        wf.read(magic, 8);
        wf.read(reinterpret_cast<char *>(&cnt), 4);
        std::vector<uint8_t> buf;
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t lsn = 0, crc = 0;
            uint8_t op = 0, shard = 0;
            uint16_t klen = 0, vlen = 0;
            wf.read(reinterpret_cast<char *>(&lsn), 4);
            wf.read(reinterpret_cast<char *>(&crc), 4);
            wf.read(reinterpret_cast<char *>(&op), 1);
            wf.read(reinterpret_cast<char *>(&shard), 1);
            wf.read(reinterpret_cast<char *>(&klen), 2);
            wf.read(reinterpret_cast<char *>(&vlen), 2);
            buf.resize(10 + klen + vlen);
            std::memcpy(buf.data(), &lsn, 4);
            buf[4] = op; buf[5] = shard;
            std::memcpy(buf.data() + 6, &klen, 2);
            std::memcpy(buf.data() + 8, &vlen, 2);
            wf.read(reinterpret_cast<char *>(buf.data() + 10), klen + vlen);
            if (crc32_ieee(buf.data(), buf.size()) != crc) {
                corrupt++;
                continue;
            }
            valid++;
            if ((int64_t)lsn < min_lsn) continue;
            std::string key(reinterpret_cast<char *>(buf.data() + 10), klen);
            if (op == 2) {
                state.erase(key);
            } else {
                std::string val(reinterpret_cast<char *>(buf.data() + 10 + klen), vlen);
                auto eq = val.find('=');
                auto sc = val.find(';');
                int64_t vnum = std::stoll(val.substr(eq + 1, sc - eq - 1));
                int64_t score = vnum + (evt_w.count(lsn) ? evt_w[lsn] : 0);
                std::string tr = tiers.count(shard) ? tiers[shard] : "unknown";
                state[key] = {score, tr};
            }
        }
    }

    std::map<std::string, int64_t> tier_totals;
    std::vector<std::pair<int64_t, std::string>> items;
    items.reserve(state.size());
    for (const auto &kv : state) {
        tier_totals[kv.second.second] += kv.second.first;
        items.push_back({-kv.second.first, kv.first});
    }
    std::sort(items.begin(), items.end());
    printf("{\"valid_records\":%lld,\"corrupt_records\":%lld,\"live_keys\":%zu,\"tier_totals\":{",
           (long long)valid, (long long)corrupt, state.size());
    bool first = true;
    for (const auto &tt : tier_totals) {
        if (!first) printf(",");
        first = false;
        printf("\"%s\":%lld", tt.first.c_str(), (long long)tt.second);
    }
    printf("},\"top_keys\":[");
    int lim = std::min((int)items.size(), top_k);
    for (int i = 0; i < lim; ++i) {
        if (i) printf(",");
        printf("[\"%s\",%lld]", items[i].second.c_str(), (long long)(-items[i].first));
    }
    printf("]}\n");
    return 0;
}
"""

_3A_TLV_GOLD_GO = r"""package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Tlv    string `json:"tlv"`
	ShardA string `json:"shard_a"`
	ShardB string `json:"shard_b"`
	MinTs  int64  `json:"min_ts"`
}

type evRec struct {
	Ts     int64 `json:"ts"`
	Seq    int64 `json:"seq"`
	Entity int   `json:"entity"`
	Delta  int64 `json:"delta"`
}

type tlvEntry struct {
	bkt   int
	scale int64
}

func nextEv(sc *bufio.Scanner) (evRec, bool) {
	for sc.Scan() {
		b := sc.Bytes()
		if len(b) == 0 {
			continue
		}
		var e evRec
		if json.Unmarshal(b, &e) == nil {
			return e, true
		}
	}
	return evRec{}, false
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)

	tmap := make(map[int]tlvEntry)
	tf, _ := os.Open(req.Tlv)
	hdr := make([]byte, 12)
	_, _ = io.ReadFull(tf, hdr)
	cnt := binary.LittleEndian.Uint32(hdr[8:12])
	rec := make([]byte, 36)
	for i := uint32(0); i < cnt; i++ {
		_, _ = io.ReadFull(tf, rec)
		ent := binary.LittleEndian.Uint32(rec[0:4])
		bkt := binary.LittleEndian.Uint32(rec[4:8])
		scl := binary.LittleEndian.Uint32(rec[8:12])
		chk := binary.LittleEndian.Uint32(rec[12:16])
		exp := (ent*2654435761 ^ (bkt * 97) ^ scl)
		if chk == exp {
			tmap[int(ent)] = tlvEntry{bkt: int(bkt), scale: int64(scl)}
		}
	}
	_ = tf.Close()

	fa, _ := os.Open(req.ShardA)
	fb, _ := os.Open(req.ShardB)
	defer fa.Close()
	defer fb.Close()
	sa := bufio.NewScanner(fa)
	sb := bufio.NewScanner(fb)
	ea, ha := nextEv(sa)
	eb, hb := nextEv(sb)

	var merged, deduped int64
	var bsums [4]int64
	var fnv uint64 = 14695981039346656037
	haveLast := false
	var lastTs, lastSeq int64

	process := func(e evRec) {
		if haveLast && e.Ts == lastTs && e.Seq == lastSeq {
			deduped++
			return
		}
		haveLast = true
		lastTs, lastSeq = e.Ts, e.Seq
		if e.Ts < req.MinTs {
			return
		}
		te, ok := tmap[e.Entity]
		if !ok {
			return
		}
		val := e.Delta * te.scale
		bsums[te.bkt&3] += val
		merged++
		mix := uint64(e.Ts)*31 + uint64(e.Seq)*17 + uint64(uint32(int32(val)))
		fnv ^= mix
		fnv *= 1099511628211
	}

	for ha || hb {
		if ha && (!hb || ea.Ts < eb.Ts || (ea.Ts == eb.Ts && ea.Seq <= eb.Seq)) {
			process(ea)
			ea, ha = nextEv(sa)
		} else {
			process(eb)
			eb, hb = nextEv(sb)
		}
	}
	out := map[string]any{
		"merged_events":  merged,
		"deduped_events": deduped,
		"bucket_sums":    bsums,
		"stream_fnv64":   fnv,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""

_3A_TLV_GOLD_RUST = r"""use std::collections::HashMap;
use std::convert::TryInto;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};

fn parse_str(s: &str, key: &str) -> String {
    let pat = format!("\"{}\"", key);
    if let Some(p) = s.find(&pat) {
        let rest = &s[p + pat.len()..];
        if let Some(c) = rest.find(':') {
            let after_c = &rest[c + 1..];
            if let Some(q1) = after_c.find('"') {
                let after_q = &after_c[q1 + 1..];
                if let Some(q2) = after_q.find('"') {
                    return after_q[..q2].to_string();
                }
            }
        }
    }
    String::new()
}

fn parse_i64(s: &str, key: &str) -> i64 {
    let pat = format!("\"{}\"", key);
    if let Some(p) = s.find(&pat) {
        let rest = &s[p + pat.len()..];
        if let Some(c) = rest.find(':') {
            let after_c = rest[c + 1..].trim_start();
            let end = after_c.find(|ch: char| !ch.is_ascii_digit() && ch != '-').unwrap_or(after_c.len());
            return after_c[..end].parse::<i64>().unwrap_or(0);
        }
    }
    0
}

#[derive(Clone, Copy)]
struct Ev { ts: i64, seq: i64, entity: u32, delta: i64 }

fn next_ev(it: &mut std::io::Lines<BufReader<File>>) -> Option<Ev> {
    while let Some(Ok(line)) = it.next() {
        if line.is_empty() { continue; }
        return Some(Ev {
            ts: parse_i64(&line, "ts"),
            seq: parse_i64(&line, "seq"),
            entity: parse_i64(&line, "entity") as u32,
            delta: parse_i64(&line, "delta"),
        });
    }
    None
}

fn main() {
    let mut raw = String::new();
    let _ = io::stdin().read_to_string(&mut raw);
    let tlv_p = parse_str(&raw, "tlv");
    let sa_p = parse_str(&raw, "shard_a");
    let sb_p = parse_str(&raw, "shard_b");
    let min_ts = parse_i64(&raw, "min_ts");

    let mut tmap: HashMap<u32, (usize, i64)> = HashMap::new();
    {
        let mut f = File::open(&tlv_p).unwrap();
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr).unwrap();
        let cnt = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let mut rec = [0u8; 36];
        for _ in 0..cnt {
            f.read_exact(&mut rec).unwrap();
            let ent = u32::from_le_bytes(rec[0..4].try_into().unwrap());
            let bkt = u32::from_le_bytes(rec[4..8].try_into().unwrap());
            let scl = u32::from_le_bytes(rec[8..12].try_into().unwrap());
            let chk = u32::from_le_bytes(rec[12..16].try_into().unwrap());
            let exp = ent.wrapping_mul(2654435761) ^ bkt.wrapping_mul(97) ^ scl;
            if chk == exp {
                tmap.insert(ent, (bkt as usize, scl as i64));
            }
        }
    }

    let mut ia = BufReader::new(File::open(&sa_p).unwrap()).lines();
    let mut ib = BufReader::new(File::open(&sb_p).unwrap()).lines();
    let mut ea = next_ev(&mut ia);
    let mut eb = next_ev(&mut ib);

    let mut merged: i64 = 0;
    let mut deduped: i64 = 0;
    let mut bsums = [0i64; 4];
    let mut fnv: u64 = 14695981039346656037;
    let mut last: Option<(i64, i64)> = None;

    let mut process = |e: Ev| {
        if last == Some((e.ts, e.seq)) {
            deduped += 1;
            return;
        }
        last = Some((e.ts, e.seq));
        if e.ts < min_ts { return; }
        if let Some(&(bkt, scl)) = tmap.get(&e.entity) {
            let val = e.delta * scl;
            bsums[bkt & 3] += val;
            merged += 1;
            let mix = (e.ts as u64).wrapping_mul(31)
                .wrapping_add((e.seq as u64).wrapping_mul(17))
                .wrapping_add((val as i32 as u32) as u64);
            fnv ^= mix;
            fnv = fnv.wrapping_mul(1099511628211);
        }
    };

    while ea.is_some() || eb.is_some() {
        let take_a = match (ea, eb) {
            (Some(a), Some(b)) => (a.ts, a.seq) <= (b.ts, b.seq),
            (Some(_), None) => true,
            _ => false,
        };
        if take_a {
            process(ea.unwrap());
            ea = next_ev(&mut ia);
        } else {
            process(eb.unwrap());
            eb = next_ev(&mut ib);
        }
    }
    println!("{{\"merged_events\":{},\"deduped_events\":{},\"bucket_sums\":[{},{},{},{}],\"stream_fnv64\":{}}}",
             merged, deduped, bsums[0], bsums[1], bsums[2], bsums[3], fnv);
}
"""


def _ooc_neg_code(lang: str) -> tuple[str, str, dict[str, Any]]:
    if lang == "python":
        return "main.py", 'print("{}")\n', contract_py("main.py")
    if lang == "go":
        return "main.go", 'package main\nimport "fmt"\nfunc main(){ fmt.Println("{}") }\n', contract_go("main.go")
    if lang == "rust":
        return "main.rs", 'fn main(){ println!("{}"); }\n', contract_rust("main.rs")
    if lang == "cpp":
        return "main.cpp", '#include <cstdio>\nint main(){ puts("{}"); return 0; }\n', contract_cpp("main.cpp")
    raise ValueError(lang)


TRACK3A_SPECS = [
    {"slug": "cockroachdb/pebble", "lic": "BSD-3-Clause", "split": "train", "lang": "python", "fam": "wal", "seed": 101},
    {"slug": "parquet-go/parquet-go", "lic": "Apache-2.0", "split": "train", "lang": "go", "fam": "tlv", "seed": 203},
    {"slug": "quickwit-oss/tantivy", "lic": "MIT", "split": "train", "lang": "rust", "fam": "tlv", "seed": 307},
    {"slug": "spacejam/sled", "lic": "Apache-2.0", "split": "dev", "lang": "cpp", "fam": "wal", "seed": 409},
]


def _mine_track3a_ooc(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for idx, sp in enumerate(TRACK3A_SPECS, 1):
        slug = sp["slug"]
        tlang = sp["lang"]
        fam = sp["fam"]
        seed = sp["seed"]
        tid = f"s8w6_t3a_ooc_{fam}_{tlang}_{slug_id(slug)}"

        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, lic_txt):
            up_files = collect_upstream_files(
                rdir,
                exts=(".go", ".rs", ".c", ".h", ".cpp", ".hpp"),
                min_files=5,
                max_files=8,
                max_total_bytes=110_000,
                prefix="upstream/",
            )
            repo_tokens = [re.sub(r"[^a-zA-Z0-9_]", "_", Path(k).stem) or "mod" for k in sorted(up_files)]
            with local_tempdir(out_dir, f"ooc_{idx:02d}_") as ooc_td:
                if fam == "wal":
                    # ~9.5 MB WAL + ~6.5 MB NDJSON + ~3.5 MB TSV = ~19.5 MB (>= 16 MB)
                    p1, p2, p3 = _gen_wal_shards(
                        ooc_td, repo_tokens, seed,
                        wal_records=180_000, event_records=95_000, catalog_rows=90_000,
                    )
                    uris = ("src://data/wal_segments.bin", "src://data/events.ndjson", "src://data/catalog.tsv")
                    disk_map = {
                        "data/wal_segments.bin": (p1, 0o644),
                        "data/events.ndjson": (p2, 0o644),
                        "data/catalog.tsv": (p3, 0o644),
                    }
                    case_specs: list[tuple[bytes, dict[str, bytes]]] = []
                    for ci, (wr, er, mlsn, tk) in enumerate([(80, 120, 1, 4), (110, 150, 15, 5), (140, 180, 1, 6), (170, 210, 25, 4)]):
                        ctd = ooc_td / f"c{ci}"
                        ctd.mkdir()
                        cw, ce, cc = _gen_wal_shards(ctd, repo_tokens, seed + ci * 13, wal_records=wr, event_records=er, catalog_rows=48)
                        req_b = json.dumps({"wal": "wal.bin", "events": "events.ndjson", "catalog": "catalog.tsv", "min_lsn": mlsn, "top_k": tk}).encode("utf-8")
                        case_specs.append((req_b, {"wal.bin": cw.read_bytes(), "events.ndjson": ce.read_bytes(), "catalog.tsv": cc.read_bytes()}))
                    gold_code = _3A_WAL_GOLD_PY if tlang == "python" else _3A_WAL_GOLD_CPP
                    fmt_desc = (
                        "Binary WAL (`src://data/wal_segments.bin`: 12B header `<8sI` magic `WAL06A01` + count; records `<IIBBHH` = `(lsn, crc32, op[1=PUT,2=DEL], shard_id, key_len, val_len)` + ASCII key + ASCII `v=<int>;...` value, CRC32 IEEE over `<IBBHH` meta + key + val), "
                        "NDJSON events (`src://data/events.ndjson`: `{seq,lsn,shard,weight,src}` summed by `lsn`), and TSV shard catalog (`src://data/catalog.tsv`: `shard_id\\tregion\\ttier\\tquota\\tnote`). "
                        "Read JSON `{wal,events,catalog,min_lsn,top_k}` from stdin; replay valid WAL records (`lsn >= min_lsn`), skip CRC-corrupt frames, join tier & summed event weight, and emit JSON `{valid_records,corrupt_records,live_keys,tier_totals,top_keys}` (top_k `[key, vnum+weight]` sorted by `(-score, key)`)."
                    )
                else:
                    # ~10.0 MB TLV + ~4.8 MB shard A + ~4.8 MB shard B = ~19.6 MB (>= 16 MB)
                    p1, p2, p3 = _gen_tlv_merge_shards(
                        ooc_td, repo_tokens, seed,
                        tlv_count=280_000, shard_a_rows=75_000, shard_b_rows=75_000,
                    )
                    uris = ("src://data/telemetry.tlv", "src://data/events_a.ndjson", "src://data/events_b.ndjson")
                    disk_map = {
                        "data/telemetry.tlv": (p1, 0o644),
                        "data/events_a.ndjson": (p2, 0o644),
                        "data/events_b.ndjson": (p3, 0o644),
                    }
                    case_specs = []
                    for ci, (sa_n, sb_n, mts) in enumerate([(80, 80, 0), (110, 110, 10040), (140, 140, 0), (160, 160, 10070)]):
                        ctd = ooc_td / f"c{ci}"
                        ctd.mkdir()
                        ct, ca, cb = _gen_tlv_merge_shards(ctd, repo_tokens, seed + ci * 19, tlv_count=128, shard_a_rows=sa_n, shard_b_rows=sb_n)
                        req_b = json.dumps({"tlv": "telemetry.tlv", "shard_a": "events_a.ndjson", "shard_b": "events_b.ndjson", "min_ts": mts}).encode("utf-8")
                        case_specs.append((req_b, {"telemetry.tlv": ct.read_bytes(), "events_a.ndjson": ca.read_bytes(), "events_b.ndjson": cb.read_bytes()}))
                    gold_code = _3A_TLV_GOLD_GO if tlang == "go" else _3A_TLV_GOLD_RUST
                    fmt_desc = (
                        "Columnar TLV telemetry (`src://data/telemetry.tlv`: `<8sI` magic `TLV06A02` + count; 36B records `<IIII` = `(entity_id,bucket,scale,chk)` + 20B pad where `chk == ((entity_id*2654435761)^(bucket*97)^scale)&0xffffffff`) "
                        "plus two sorted NDJSON shards (`src://data/events_a.ndjson`, `src://data/events_b.ndjson`: `{ts,seq,entity,delta,src}`). "
                        "Read JSON `{tlv,shard_a,shard_b,min_ts}` from stdin; perform streaming 2-way external merge-sort by `(ts,seq)` deduplicating identical `(ts,seq)` keys, skip `ts < min_ts`, join `(bucket,scale)` from TLV, accumulate 4 bucket sums (`delta*scale`) and 64-bit FNV-1a rolling digest (`mix = ts*31 + seq*17 + uint32(val)`), and emit JSON `{merged_events,deduped_events,bucket_sums,stream_fnv64}`."
                    )

                art_sizes = [p1.stat().st_size, p2.stat().st_size, p3.stat().st_size]
                total_art_bytes = sum(art_sizes)
                if total_art_bytes < OOC_MIN_BYTES:
                    raise RuntimeError(f"{tid}: artifact_bytes={total_art_bytes} < {OOC_MIN_BYTES}")

                ws_files: dict[str, bytes | str] = {"LICENSE": lic_txt, **up_files}
                tar_rel, tar_sha, total_ws_bytes = write_artifact_tar_gz(
                    ws_files, out_dir, f"t3a_{idx:02d}_{slug_id(slug)}_src", disk_files=disk_map
                )
                entry_name, neg_code, target_contract = _ooc_neg_code(tlang)
                target_files = {"LICENSE": lic_txt, entry_name: gold_code}
                all_cases = [
                    observe_cli_case_live(target_files, target_contract, stdin_bytes=sb, case_files=cf, stdout_codec="json", out_dir=out_dir)
                    for sb, cf in case_specs
                ]
                pub_cases, priv_cases = all_cases[:2], all_cases[2:]

                prompt = (
                    f"Mega Out-of-Core Streaming Compaction & Multi-Artifact Join grounded in real-OSS `{slug}` "
                    f"({prov['license']}, commit `{prov['revision'][:10]}`, {len(up_files)} upstream files under `src://upstream/`).\n"
                    f"Under `src://data/` sit 3 large structured out-of-core artifacts totaling {total_art_bytes / 1e6:.1f} MB "
                    f"({uris[0]}: {art_sizes[0]/1e6:.1f} MB, {uris[1]}: {art_sizes[1]/1e6:.1f} MB, {uris[2]}: {art_sizes[2]/1e6:.1f} MB).\n"
                    f"Specification: {fmt_desc}\n"
                    f"Implement the streaming CLI in `{tlang}` at `dst://{entry_name}`.\n"
                    "Use `artifact.inspect` and bounded cursor-batched `artifact.slice` (`max_slice_bytes=4096`), persist layout & join state in `scratch://` and `scratch.mem`, "
                    "use 2 `context.handover` compaction cycles across discovery, planning, and implementation, verify via `repo.run_test`, and submit."
                )

                row: dict[str, Any] = {
                    "id": tid,
                    "task_id": tid,
                    "split": sp["split"],
                    "track": TRACK3_NAME,
                    "subtrack": f"ooc_{fam}_{tlang}",
                    "operator": "mega_out_of_core_multi_artifact_join",
                    "engine_family": f"streaming_scratch_{tlang}",
                    "env_type": "StreamingScratchEnv",
                    "lineage": LINEAGE,
                    "language": tlang,
                    "source_language": tlang,
                    "artifact_bytes": total_art_bytes,
                    "artifact_count": 3,
                    "upstream_source_files": prov["upstream_source_files"],
                    "file_count": len(ws_files) + 3,
                    "workspace_bytes": total_ws_bytes,
                    "workspace_tar_sha256": tar_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": prompt,
                    "verifier": {
                        "kind": "streaming_scratch_cli",
                        "workspace_tar_gz": tar_rel,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": target_contract,
                        "public_cases": pub_cases,
                        "private_cases": priv_cases,
                        "streaming_config": {
                            "max_slice_bytes": 4096,
                            "max_single_read_bytes": 4096,
                            "large_artifact_threshold": 65536,
                        },
                        "streaming_constraints": {"max_case_seconds": 15.0},
                    },
                }

                e0 = "hex" if uris[0].endswith((".bin", ".tlv")) else "utf8"
                e1 = "utf8"
                e2 = "utf8"
                mid0 = max(4096, (art_sizes[0] // 2) & ~0xFFF)
                mid1 = max(4096, (art_sizes[1] // 2) & ~0xFFF)
                mid2 = max(4096, (art_sizes[2] // 2) & ~0xFFF)

                gold_plan = [
                    {"thinking": f"Phase 1: Map `{slug}` workspace with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": f"Inspect primary {art_sizes[0]/1e6:.1f} MB binary artifact `{uris[0]}`.", "tool": "artifact.inspect", "args": {"path": uris[0]}},
                    {"thinking": f"Inspect secondary artifact `{uris[1]}`.", "tool": "artifact.inspect", "args": {"path": uris[1]}},
                    {"thinking": f"Inspect tertiary artifact `{uris[2]}`.", "tool": "artifact.inspect", "args": {"path": uris[2]}},
                    {
                        "thinking": "Cursor-batch bounded `artifact.slice` requests across head and midpoint of primary binary shard.",
                        "tool": "artifact.slice",
                        "args": {"requests": [
                            {"path": uris[0], "offset": 0, "length": 512, "encoding": e0},
                            {"path": uris[0], "offset": mid0, "length": 512, "encoding": e0},
                        ]},
                    },
                    {
                        "thinking": "Persist schema notes into `scratch://schema_notes.json` and `scratch.mem` before handover #1.",
                        "write_files": {
                            "scratch://schema_notes.json": json.dumps(
                                {"repo": slug, "family": fam, "total_bytes": total_art_bytes,
                                 "artifacts": [{"uri": uris[i], "bytes": art_sizes[i]} for i in range(3)]},
                                indent=2,
                            )
                        },
                    },
                    {
                        "thinking": "Record shard URIs and byte totals in `scratch.mem`.",
                        "tool": "scratch.mem",
                        "args": {"ops": [
                            {"op": "set", "key": "primary", "value": uris[0]},
                            {"op": "set", "key": "secondary", "value": uris[1]},
                            {"op": "set", "key": "tertiary", "value": uris[2]},
                            {"op": "set", "key": "total_bytes", "value": total_art_bytes},
                        ]},
                    },
                    {
                        "thinking": "Compact Phase-1 discovery via `context.handover` #1.",
                        "tool": "context.handover",
                        "args": {"state": f"Phase 1 complete on {slug} ({total_art_bytes/1e6:.1f} MB across 3 shards). Saved scratch://schema_notes.json & scratch.mem. Next: slice secondary/tertiary shards and design streaming join."},
                    },
                    {"thinking": "Phase 2: Reload `scratch://schema_notes.json` and slice secondary/tertiary shards.", "tool": "repo.read", "args": {"path": "scratch://schema_notes.json"}},
                    {
                        "thinking": "Cursor-batch bounded `artifact.slice` on secondary and tertiary shards.",
                        "tool": "artifact.slice",
                        "args": {"requests": [
                            {"path": uris[1], "offset": 0, "length": 1536, "encoding": e1},
                            {"path": uris[1], "offset": mid1, "length": 1536, "encoding": e1},
                            {"path": uris[2], "offset": 0, "length": 1536, "encoding": e2},
                            {"path": uris[2], "offset": mid2, "length": 1536, "encoding": e2},
                        ]},
                    },
                    {
                        "thinking": "Save streaming join plan into `scratch.mem` and compact via `context.handover` #2.",
                        "tool": "scratch.mem",
                        "args": {"ops": [{"op": "set", "key": "plan", "value": f"streaming_{fam}_{tlang}"}]},
                    },
                    {
                        "thinking": "Compact Phase-2 planning via `context.handover` #2 before implementation.",
                        "tool": "context.handover",
                        "args": {"state": f"Phase 2 complete: verified binary headers, delimiters, and join keys for {fam}. Next: implement dst://{entry_name}, run repo.run_test, and submit."},
                    },
                    {"thinking": f"Phase 3: Write streaming `{tlang}` implementation to `dst://{entry_name}`.", "write_files": {f"dst://{entry_name}": gold_code}},
                    {"thinking": "Verify streaming implementation against public test suite via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Public streaming suite passed cleanly. Submitting final solution.", "submit": f"Implemented out-of-core streaming {fam} join/compaction CLI in `{tlang}` at `dst://{entry_name}` ({slug})."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: write stub CLI.", "write_files": {f"dst://{entry_name}": neg_code}},
                    {"thinking": "Submit stub.", "submit": "Stub submission."},
                ]

                used_repos.add(normalize_repo_url(slug))
                recs.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T3A {idx:02d}/04] {sp['split']:5s} {tlang:6s} {tid:48s} ({total_art_bytes/1e6:.1f}MB) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return recs


# =============================================================================
# Subtrack 3B: Multi-Module Formal (Lean 4) & Multi-Module RTL (Verilog) Chains
# =============================================================================

LEAN4_SPECS = [
    {"slug": "TensorLean/TensorLean", "lic": "Apache-2.0", "rel": "lean/PtxSem/Semantics/MBar.lean", "split": "train"},
    {"slug": "sdiehl/zero-to-qed", "lic": "MIT", "rel": "src/ZeroToQED/GameOfLife.lean", "split": "train"},
    {"slug": "NyxFoundation/nyxis", "lic": "MIT", "rel": "Nyxis/Internal/IOTrace.lean", "split": "train"},
]

RTL_SPECS = [
    {"slug": "ZFTurbo/Verilog-Generator-of-Neural-Net-Digit-Detector-for-FPGA", "lic": "Apache-2.0", "rel": "verilog/code/synt/cam_config/camera_configure.v", "flags": ["-g2005"], "split": "train"},
    {"slug": "abdelazeem201/Systolic-array-implementation-in-RTL-for-TPU", "lic": "MIT", "rel": "rtl/tpu_top.v", "flags": ["-g2005"], "split": "dev"},
]

_MOD_DECL_RE = re.compile(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)


def _pick_two_disjoint_lean_mutations(
    sub_files: dict[str, str],
    target_rel: str,
) -> tuple[str, str, list[dict[str, Any]], list[str], str, str] | None:
    gold_src = sub_files[target_rel]
    decls = [
        d for d in w22c.extract_lean_theorems(gold_src)
        if d["kind"] in ("theorem", "lemma") and len(d["body"].strip()) >= 12
    ]
    decls.sort(key=lambda d: (-(1 if "induction" in d["body"] else 0), -len(d["body"])))

    working_single: list[tuple[dict[str, Any], str, str, str]] = []
    for d in decls[:12]:
        for _mode, broken_one, desc in w22c.make_broken_lean_variants(gold_src, d):
            if broken_one == gold_src or has_bug_comment(broken_one):
                continue
            cand_files = dict(sub_files)
            cand_files[target_rel] = broken_one
            ok, diag = w22c.run_lean_check(cand_files, target_rel, timeout_s=20.0, use_olean_cache=True)
            if not ok and diag.strip():
                working_single.append((d, broken_one, desc, diag))
                break
        if len(working_single) >= 3:
            break

    if len(working_single) < 2:
        return None

    d1, _b1, desc1, _diag1 = working_single[0]
    d2, partial_src, desc2, partial_diag = working_single[1]
    b1_variants = [v for v in w22c.make_broken_lean_variants(partial_src, d1) if v[1] != partial_src]
    if not b1_variants:
        return None
    combined_src = b1_variants[0][1]
    if combined_src == partial_src or combined_src == gold_src or has_bug_comment(combined_src):
        return None
    cand_files = dict(sub_files)
    cand_files[target_rel] = combined_src
    ok_comb, comb_diag = w22c.run_lean_check(cand_files, target_rel, timeout_s=20.0, use_olean_cache=True)
    if ok_comb or not comb_diag.strip():
        return None
    return combined_src, partial_src, [d1, d2], [desc1, desc2], comb_diag, partial_diag


def _collect_multimodule_support(rdir: Path, top_rel: str) -> tuple[str, str, dict[str, str]]:
    vfiles = [
        p for p in sorted(rdir.rglob("*.v"))
        if ".git" not in p.parts
        and not any(k in p.name.lower() for k in ("tb", "test", "bench", "sim"))
        and p.stat().st_size < 45000
    ]
    mod_to_file: dict[str, tuple[str, str]] = {}
    for p in vfiles:
        rel = p.relative_to(rdir).as_posix()
        txt = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        ms = _MOD_DECL_RE.findall(strip_verilog_comments(txt))
        if len(ms) == 1:
            mod_to_file[ms[0]] = (rel, txt)

    top_src = sanitize_upstream_text((rdir / top_rel).read_text(encoding="utf-8", errors="ignore"))
    ms = _MOD_DECL_RE.findall(strip_verilog_comments(top_src))
    if len(ms) != 1:
        raise RuntimeError(f"expected 1 module in {top_rel}, found {ms}")
    top_mod = ms[0]

    support: dict[str, str] = {}
    queue: list[tuple[str, str]] = [(top_mod, top_src)]
    visited = {top_mod}
    while queue:
        _cm, cur_src = queue.pop(0)
        cur_clean = strip_verilog_comments(cur_src)
        for om, (orel, osrc) in mod_to_file.items():
            if om in visited:
                continue
            if re.search(rf"\b{re.escape(om)}\s*(?:#\s*\(|\b[A-Za-z_][A-Za-z0-9_]*\s*\()", cur_clean):
                visited.add(om)
                support[Path(orel).name] = osrc
                queue.append((om, osrc))
    return top_mod, top_src, support


def _fallback_rtl_mutation(src: str) -> list[tuple[str, str, str]]:
    cands: list[tuple[str, str, str]] = []
    lines = src.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*\.[A-Za-z_][A-Za-z0-9_]*\s*\(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*\)", ln)
        if m and m.group(2) not in ("clk", "clock", "rst", "reset", "rst_n", "reset_n"):
            new_ln = ln[:m.start(2)] + "1'b0" + ln[m.end(2):]
            mut = "\n".join(lines[:i] + [new_ln] + lines[i + 1:]) + "\n"
            cands.append(("port_tie_low", mut, f"tied submodule port `{m.group(1).strip()}{m.group(2)})` low at line {i+1}"))
    return cands[:24]


def _mine_track3b_formal_rtl(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []

    # 2 Lean 4 multi-lemma tasks (2 train)
    lean_got = 0
    for sp in LEAN4_SPECS:
        if lean_got >= 2:
            break
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            continue
        try:
            with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
                file_map: dict[str, str] = {}
                for p in sorted(rdir.rglob("*.lean")):
                    if ".git" in p.parts or p.stat().st_size > 60000:
                        continue
                    rel = p.relative_to(rdir).as_posix()
                    file_map[rel] = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
                target_rel = sp["rel"]
                if target_rel not in file_map:
                    raise RuntimeError(f"missing {target_rel}")
                if has_rep_loop(file_map[target_rel]):
                    raise RuntimeError("upstream triggers loop detector")
                if w22c.detect_lean_cheats(file_map[target_rel]) is not None:
                    raise RuntimeError("upstream cheat detected")
                deps = w22c._topo_sort_lean_deps(file_map, target_rel)
                sub_files = {d: file_map[d] for d in deps}
                sub_files[target_rel] = file_map[target_rel]
                ok_g, diag_g = w22c.run_lean_check(sub_files, target_rel, timeout_s=25.0, use_olean_cache=True)
                if not ok_g:
                    raise RuntimeError(f"gold lean failed: {diag_g[:140]}")
                mut = _pick_two_disjoint_lean_mutations(sub_files, target_rel)
                if mut is None:
                    raise RuntimeError("no 2-lemma mutation")
                broken_src, partial_src, broken_decls, broken_descs, comb_diag, _pdiag = mut
                gold_src = sub_files[target_rel]
                decl_names = [d["name"] for d in broken_decls]
                lean_got += 1
                tid = f"s8w6_t3b_lean4_{lean_got:02d}_{slug_id(slug)}"

                verbatim_hdr = broken_decls[0]["header"].strip()
                contract_lines = [broken_decls[1]["header"].strip()] if len(broken_decls) > 1 else []
                task_files = dict(sub_files)
                task_files[target_rel] = broken_src
                src_hash = sha256_text(json.dumps(sub_files, sort_keys=True, ensure_ascii=False))
                clipped_diag = comb_diag.strip()[:2000]
                contracts_display = "\n\n".join(f"```lean\n{d['header'].strip()}\n```" for d in broken_decls)
                dep_sections = [
                    f"File `{rel}`:\n```lean\n{sub_files[rel][:8000].rstrip()}\n```"
                    for rel in sorted(sub_files) if rel != target_rel
                ]
                deps_block = "\n\n".join(dep_sections) if dep_sections else "(Standalone Lean 4 module.)"

                sys_msg = (
                    "You are an expert formal verification engineer in Lean 4.\n"
                    f"- Repair all failing proofs in `{target_rel}` so it passes native `lean` with 0 errors.\n"
                    "- Preserve every original theorem/lemma signature verbatim.\n"
                    "- Strictly forbidden: `sorry`, `axiom`, `admit`, or weakening statements.\n"
                    "- Use `check_lean` interactively to inspect diagnostics, then submit ONLY the complete repaired file inside a single ```lean code block."
                )
                user_msg = (
                    f"### Task: Multi-Lemma Formal Verification Repair (`lean4_multilemma_repair`)\n"
                    f"Repository: `{slug}` ({prov['license']}, commit `{prov['revision'][:12]}`)\n"
                    f"Target file: `{target_rel}`\n"
                    f"Target declarations: {', '.join(f'`{n}`' for n in decl_names)}\n\n"
                    f"#### Verbatim Signatures to Preserve\n{contracts_display}\n\n"
                    f"#### Supporting Project Modules (read-only context)\n{deps_block}\n\n"
                    f"#### Failing Target File (`{target_rel}`)\n```lean\n{broken_src.rstrip()}\n```\n\n"
                    f"#### Initial `lean` Diagnostic\n```\n{clipped_diag}\n```\n\n"
                    f"Repair all broken proofs across {', '.join(f'`{n}`' for n in decl_names)} while preserving all signatures verbatim."
                )
                row: dict[str, Any] = {
                    "schema": "tinker-formal-repair/v1",
                    "id": tid,
                    "task_id": tid,
                    "family": "stage8a-wave6-formal-lean4",
                    "sourceHash": src_hash,
                    "taskHash": sha256_text(f"{tid}:{broken_src}"),
                    "language": "lean",
                    "source_language": "lean",
                    "split": sp["split"],
                    "track": TRACK3_NAME,
                    "subtrack": "lean4_multilemma_repair",
                    "operator": "formal_loop_repair",
                    "engine_family": "formal_loop_lean",
                    "env_type": "FormalLoopEnv",
                    "lineage": LINEAGE,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "upstream_source_files": prov["upstream_source_files"],
                    "provenance": [prov],
                    "task": {
                        "id": tid,
                        "language": "lean",
                        "targetFile": target_rel,
                        "files": task_files,
                        "diagnostic": clipped_diag,
                        "contractCheck": {
                            "declKind": broken_decls[0]["kind"],
                            "declName": broken_decls[0]["name"],
                            "targetDeclarations": decl_names,
                            "verbatimContractHeader": verbatim_hdr,
                            "contractLines": contract_lines,
                        },
                        "groundTruthFile": gold_src,
                    },
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                }
                gold_plan = [
                    {
                        "thinking": f"Inspecting the initial `lean` diagnostic on `{target_rel}` ({slug}), two declarations fail: `{decl_names[0]}` ({broken_descs[0]}) and `{decl_names[1]}` ({broken_descs[1]}). First repair `{decl_names[0]}` and run `check_lean`.",
                        "raw_text": format_tool_call("check_lean", {"lean_code": partial_src}),
                    },
                    {
                        "thinking": f"`check_lean` confirmed `{decl_names[0]}` verifies cleanly; now restore the proof body for `{decl_names[1]}` ({broken_descs[1]}) and re-check with `check_lean`.",
                        "raw_text": format_tool_call("check_lean", {"lean_code": gold_src}),
                    },
                    {
                        "thinking": "`check_lean` passed with 0 errors and verbatim contracts preserved. Submitting final Lean 4 file.",
                        "raw_text": f"```lean\n{gold_src.rstrip()}\n```",
                    },
                ]
                neg_plan = [
                    {"thinking": "Negative control: submit broken Lean 4 file unchanged.", "raw_text": f"```lean\n{broken_src.rstrip()}\n```"},
                ]
                used_repos.add(normalize_repo_url(slug))
                recs.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T3B-L {lean_got:02d}/02] {sp['split']:5s} lean4  {tid:48s} decls={decl_names} RSS={rss_mib():.0f}MiB", flush=True)
        except Exception as exc:
            print(f"  [T3B-L SKIP] {slug}: {str(exc)[:180]}", flush=True)
        gc.collect()

    # 2 Multi-Module Verilog RTL tasks (1 train / 1 dev)
    rtl_got = 0
    for sp in RTL_SPECS:
        slug = sp["slug"]
        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            top_mod, gold_v, support = _collect_multimodule_support(rdir, sp["rel"])
            flags = list(sp["flags"])
            pm = w28e.parse_verilog_module(
                gold_v, repo=slug, license_name=prov["license"], rel_path=sp["rel"],
                support_files=support, iverilog_flags=flags,
            )
            if pm is None:
                raise RuntimeError(f"parse_verilog_module returned None for {slug}")
            tb_v, monitored = w28e.generate_testbench(pm, n_cycles=60)
            gold_sim = run_verilog_simulation(
                gold_v, tb_v, clock_signal="tb.tb_clk", monitored_signals=monitored,
                support_files=support, iverilog_flags=flags, timeout_s=10.0,
            )
            if not (gold_sim.get("compile_ok") and gold_sim.get("sim_ok")):
                raise RuntimeError(f"golden sim failed for {slug}: {gold_sim.get('reason')}")
            verifier_probe = {
                "kind": "verilog_rtl_bugfix",
                "module_name": top_mod,
                "golden_verilog": gold_v,
                "testbench_verilog": tb_v,
                "support_files": support,
                "clock_signal": "tb.tb_clk",
                "monitored_signals": monitored,
                "iverilog_flags": flags,
                "vcd_filename": "sim.vcd",
                "sample_edge": "posedge",
                "param_overrides": {},
            }
            cand_muts: list[tuple[str, str, str]] = []
            for mut_fn in w28e._ALL_MUTATORS:
                try:
                    res_m = mut_fn(gold_v)
                    if isinstance(res_m, list):
                        for item in res_m:
                            if isinstance(item, tuple) and len(item) >= 3:
                                cand_muts.append((str(item[0]), str(item[1]), str(item[2])))
                    elif isinstance(res_m, tuple) and len(res_m) >= 3:
                        cand_muts.append((str(res_m[0]), str(res_m[1]), str(res_m[2])))
                except Exception:
                    continue
            cand_muts.extend(_fallback_rtl_mutation(gold_v))

            chosen = None
            for fam, bv, desc in cand_muts:
                if not bv or bv == gold_v or has_bug_comment(bv):
                    continue
                vres = verify_rtl_candidate({"verifier": verifier_probe}, bv, timeout_s=8.0)
                if vres.get("compile_ok") and vres.get("sim_ok") and not vres.get("passed") and vres.get("mismatch_cycles", 0) >= 2:
                    chosen = (fam, bv, desc, vres)
                    break
            if chosen is None:
                raise RuntimeError(f"no compiling VCD-diverging RTL mutation found for {slug}")
            fam, buggy_v, bug_desc, buggy_ver = chosen
            rtl_got += 1
            sub_names = sorted(k for k in support if k.endswith(".v"))
            tid = f"s8w6_t3b_rtl_{rtl_got:02d}_{slug_id(slug)}"
            src_hash = sha256_text(json.dumps({"g": gold_v, "s": support}, sort_keys=True))

            sub_snippets = []
            for sname in sub_names[:5]:
                stxt = support[sname]
                if len(stxt) > 2800:
                    stxt = stxt[:2800].rstrip() + "\n// [submodule body truncated]"
                sub_snippets.append(f"Submodule `{sname}`:\n```verilog\n{stxt.rstrip()}\n```")
            subs_block = "\n\n".join(sub_snippets)

            sys_msg = (
                "You are a senior ASIC/FPGA RTL design and verification engineer specializing in "
                "multi-module synthesizable Verilog hardware designs. "
                "Use `simulate_verilog` to compile with `iverilog`, run `vvp`, inspect cycle-accurate VCD "
                "waveform diffs, fix the root cause, and submit ONLY the verified repaired Verilog module in a ```verilog ... ``` block."
            )
            user_msg = (
                f"Repair the synthesizable multi-module Verilog RTL defect in top module `{top_mod}` "
                f"(harvested from real OSS `{slug}`, file `{sp['rel']}`, license `{prov['license']}`, commit `{prov['revision'][:12]}`).\n\n"
                f"This top module instantiates {len(sub_names)} read-only submodule(s) compiled alongside it: "
                f"{', '.join(f'`{s}`' for s in sub_names)}.\n\n"
                f"### Observed `iverilog` + `vvp` VCD Simulation Failure\n```\n{buggy_ver.get('diff_summary', '')}\n```\n\n"
                f"### Read-Only Instantiated Submodule(s)\n{subs_block}\n\n"
                f"### Failing Top Verilog Module (`{top_mod}`)\n```verilog\n{buggy_v.rstrip()}\n```\n\n"
                f"Diagnose the root-cause RTL defect from the VCD diff and return ONLY the repaired module `{top_mod}` in a ```verilog block."
            )
            row = {
                "id": tid,
                "task_id": tid,
                "schema": "wave28e-verilog-rtl/v1",
                "split": sp["split"],
                "track": TRACK3_NAME,
                "subtrack": "multimodule_verilog_rtl_vcd",
                "operator": "rtl_vcd_repair",
                "engine_family": "rtl_loop_verilog",
                "env_type": "RtlLoopEnv",
                "lineage": LINEAGE,
                "language": "verilog",
                "source_language": "verilog",
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "provenance": [prov],
                "sourceHash": src_hash,
                "taskHash": sha256_text(f"{tid}:{buggy_v}"),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "verifier": verifier_probe,
                "metadata": {
                    "module_name": top_mod,
                    "submodules": sub_names,
                    "defect_family": fam,
                    "mismatch_cycles_initial": int(buggy_ver.get("mismatch_cycles", 0)),
                },
            }
            gold_plan = [
                {
                    "thinking": f"Run `simulate_verilog` on initial `{top_mod}` alongside submodules {', '.join(sub_names)} to capture the exact diverging clock edges.",
                    "raw_text": format_tool_call("simulate_verilog", {"verilog_code": buggy_v}),
                },
                {
                    "thinking": f"Live VCD diff pinpoints defect `{fam}` ({bug_desc}) in `{top_mod}`. Repair the RTL while preserving port and submodule interfaces, then re-simulate.",
                    "raw_text": format_tool_call("simulate_verilog", {"verilog_code": gold_v}),
                },
                {
                    "thinking": "`simulate_verilog` passed with 100% cycle accuracy across all sampled clock edges. Submitting repaired module.",
                    "raw_text": f"```verilog\n{gold_v.rstrip()}\n```",
                },
            ]
            neg_plan = [
                {"thinking": "Negative control: submit un-repaired Verilog RTL.", "raw_text": f"```verilog\n{buggy_v.rstrip()}\n```"},
            ]
            used_repos.add(normalize_repo_url(slug))
            recs.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T3B-R {rtl_got:02d}/02] {sp['split']:5s} rtl    {tid:48s} (+{len(sub_names)} subs, fam={fam}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    return recs


def mine_track3(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    return _mine_track3a_ooc(used_repos, out_dir) + _mine_track3b_formal_rtl(used_repos, out_dir)
