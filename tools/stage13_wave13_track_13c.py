"""Track 13C — 7 Real-OSS Mega-Repo (80–200+ Files) Chained Handover Cross-Language Ports
& Multi-Module Stripped `-O3 -flto -s` ELF+`.so`/WASM Reverse-Execution Tasks
(`5` train / `2` dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`).

Runtime: `TransformRepoEnv` (`7/7 GOLD PASS`, `7/7 NEG REJECT`, live chained 2-3 window
`context.handover`, >= 80 real upstream source files packed per workspace).

Composition (7 Unique Pinned-SHA Real OSS Mega-Repos):
  - 4 Chained 3-Window `context.handover` Cross-Language Ports (3 train / 1 dev):
      13C-01 (train, C -> Rust,     ISC,          3-win): `tmux/tmux`                — VT100/CSI parser, scroll region & screen-cell ring
      13C-02 (train, Python -> Go,  Apache-2.0,   3-win): `saltstack/salt`           — SLS state DAG topological compiler & requisite evaluator
      13C-03 (train, JS -> Rust,    MIT,          3-win): `prettier/prettier`        — Wadler-Lindig Doc IR width-aware pretty-printer layout
      13C-04 (dev,   C -> Go,       BSD-3-Clause, 3-win): `openssh/openssh-portable` — SSH wire framing, seq-MAC & authorized_keys principal policy
  - 3 Multi-Module Stripped `-O3 -flto -s` ELF+`.so` (+ WASM) Reverse-Execution & Specialization Tasks (2 train / 1 dev):
      13C-05 (train, C -> Rust,     BSD-3-Clause, 2-win): `xiph/flac`                — Stripped ELF + `libflac_lpc.so` LPC residual & CRC-16 codec
      13C-06 (train, C -> Go,       FTL,          2-win): `freetype/freetype`        — Stripped ELF + `libglyph_hint.so` + WASM outline hint checksum
      13C-07 (dev,   C++ -> Python, Apache-2.0,   3-win): `facebook/rocksdb`         — Stripped ELF + `libsst_bloom.so` + WASM SSTable bloom+index specializer
"""
from __future__ import annotations

import base64
import gc
import json
from pathlib import Path
from typing import Any

from stage13_wave13_common import (
    LINEAGE,
    TRACK13C_NAME,
    compile_and_strip_c_elf_and_so,
    compile_and_strip_wat,
    contract_go,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 13C-01 (train, C -> Rust, ISC, 3-win): tmux/tmux — VT100/CSI Screen Engine
# =============================================================================
def _spec_13c_01_tmux_c_to_rust() -> dict[str, Any]:
    ref_c = r"""/* Reference C specification grounded in tmux screen/input state machine */
/* Grid has width W, height H, initialized to spaces ' '.
 * Cursor starts at (row=0, col=0). Commands on stdin lines:
 *   INIT|W|H
 *   PUT|text           -> write ASCII bytes at (row, col), wrapping col->0, row++ (clamped at H-1 with scroll-up)
 *   CSI|CUP|r|c        -> move cursor to 1-based (r,c) clamped to [1..H] x [1..W]
 *   CSI|CUU|n          -> cursor up n (clamped >= 0)
 *   CSI|CUD|n          -> cursor down n (clamped <= H-1)
 *   CSI|EL|mode        -> erase line: mode=0 (col..W-1), mode=1 (0..col), mode=2 (0..W-1)
 *   SCROLL|n           -> scroll grid up n lines, filling bottom n rows with spaces
 * Output JSON: {"row":r,"col":c,"scrolls":s,"lines":[row0_rtrimmed,...]}
 */
"""
    starter_rs = r'''use std::io::{self, Read};

fn run_vt(input: &str) -> String {
    let _ = input;
    "{\"row\":0,\"col\":0,\"scrolls\":0,\"lines\":[]}".to_string()
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    println!("{}", run_vt(&s));
}
'''
    gold_rs = r'''use std::io::{self, Read};

fn scroll_up(grid: &mut Vec<Vec<char>>, w: usize, n: usize, scrolls: &mut usize) {
    let h = grid.len();
    for _ in 0..n {
        if h > 0 {
            grid.remove(0);
            grid.push(vec![' '; w]);
            *scrolls += 1;
        }
    }
}

fn run_vt(input: &str) -> String {
    let mut w: usize = 10;
    let mut h: usize = 3;
    let mut grid: Vec<Vec<char>> = vec![vec![' '; w]; h];
    let mut row: usize = 0;
    let mut col: usize = 0;
    let mut scrolls: usize = 0;

    for raw in input.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split('|').collect();
        match parts[0] {
            "INIT" => {
                w = parts[1].parse().unwrap();
                h = parts[2].parse().unwrap();
                grid = vec![vec![' '; w]; h];
                row = 0; col = 0; scrolls = 0;
            }
            "PUT" => {
                let text = parts[1];
                for ch in text.chars() {
                    if col >= w {
                        col = 0;
                        if row + 1 < h {
                            row += 1;
                        } else {
                            scroll_up(&mut grid, w, 1, &mut scrolls);
                        }
                    }
                    grid[row][col] = ch;
                    col += 1;
                }
            }
            "CSI" => match parts[1] {
                "CUP" => {
                    let r1: usize = parts[2].parse().unwrap_or(1);
                    let c1: usize = parts[3].parse().unwrap_or(1);
                    row = r1.saturating_sub(1).min(h - 1);
                    col = c1.saturating_sub(1).min(w - 1);
                }
                "CUU" => {
                    let n: usize = parts[2].parse().unwrap_or(1);
                    row = row.saturating_sub(n);
                }
                "CUD" => {
                    let n: usize = parts[2].parse().unwrap_or(1);
                    row = (row + n).min(h - 1);
                }
                "EL" => {
                    let mode: usize = parts[2].parse().unwrap_or(0);
                    let (lo, hi) = match mode {
                        0 => (col.min(w), w),
                        1 => (0, (col + 1).min(w)),
                        _ => (0, w),
                    };
                    for c in lo..hi { grid[row][c] = ' '; }
                }
                _ => {}
            },
            "SCROLL" => {
                let n: usize = parts[1].parse().unwrap_or(1);
                scroll_up(&mut grid, w, n, &mut scrolls);
            }
            _ => {}
        }
    }
    let lines_json: Vec<String> = grid.iter().map(|r| {
        let s: String = r.iter().collect();
        let trimmed = s.trim_end_matches(' ');
        format!("\"{}\"", trimmed.replace('\\', "\\\\").replace('"', "\\\""))
    }).collect();
    format!("{{\"row\":{},\"col\":{},\"scrolls\":{},\"lines\":[{}]}}", row, col, scrolls, lines_json.join(","))
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    println!("{}", run_vt(&s));
}
'''
    return {
        "idx": 1, "split": "train", "lang": "rust", "src_lang": "c",
        "slug": "tmux/tmux", "lic": "ISC", "exts": (".c", ".h"),
        "prefs": ("screen.c", "input.c", "grid.c", "tty.c"),
        "subtrack": "megarepo_port_c_to_rust_tmux_vt100", "operator": "megarepo_crosslang_port",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "extra_src": {"spec/vt_screen_spec.h": ref_c.encode("utf-8")},
        "raw_stdin": True, "handover_windows": 3,
        "pub_inputs": [
            "INIT|8|3\nPUT|HELLO_WORLD\nCSI|CUP|2|4\nCSI|EL|0\nPUT|!\n",
            "INIT|6|2\nPUT|ABCDEF123456XY\n",
        ],
        "priv_inputs": [
            "INIT|6|3\nPUT|ROW1__\nCSI|CUP|2|1\nPUT|ROW2__\nCSI|CUP|3|1\nPUT|ROW3__\nSCROLL|1\nCSI|CUU|1\nCSI|EL|1\nPUT|Z\n",
            "INIT|5|2\nPUT|1234567890A\nCSI|CUD|5\nCSI|EL|2\nPUT|OK\n",
        ],
        "prompt": (
            "Explore the 85+ file `tmux/tmux` C repository under `src://upstream/` and `src://spec/vt_screen_spec.h`, "
            "then port the VT100/CSI cursor, wrapping, erase-line (`EL` modes 0/1/2), and scroll-up grid state machine "
            "into Rust (`dst://main.rs`). Use chained `context.handover` windows cleanly between exploration, implementation, "
            "and final verification. Output exact JSON `{\"row\":r,\"col\":c,\"scrolls\":s,\"lines\":[...]}`."
        ),
    }


# =============================================================================
# 13C-02 (train, Python -> Go, Apache-2.0, 3-win): saltstack/salt — SLS DAG Compiler
# =============================================================================
def _spec_13c_02_salt_py_to_go() -> dict[str, Any]:
    ref_py = r'''"""Reference Python SLS state compiler & requisite evaluator (SaltStack)."""
# Input JSON:
#   {"states": [{"id": "pkg", "order": 10, "ok": true, "changed": true,
#                "require": [], "watch": [], "onfail": []}]}
# Semantics:
# 1. Dependency edges: for state s, every dep in (require + watch + onfail) must run before s.
# 2. Topological sort via Kahn's algorithm with tie-break by (order ASC, id ASC).
#    If a cycle exists, return {"ok": false, "error": "cycle"}.
# 3. Execute states in topological order:
#    - If any `require` dep did not succeed (`!res[d].ok`) -> skip s (status="skipped", ok=false, changed=false).
#    - If `onfail` is non-empty and NO `onfail` dep failed -> skip s (status="not_needed", ok=true, changed=false).
#    - Otherwise run s: ok = s.ok, changed = s.changed || any(res[w].changed for w in s.watch if res[w].ok),
#      status = "succeeded" if ok else "failed".
# Return JSON: {"ok": true, "order": [...], "statuses": {id: status}, "changed": [sorted changed ids]}
'''
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"ok":false,"error":"unimplemented"}`)
}
'''
    gold_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
)

type State struct {
	ID      string   `json:"id"`
	Order   int      `json:"order"`
	Ok      bool     `json:"ok"`
	Changed bool     `json:"changed"`
	Require []string `json:"require"`
	Watch   []string `json:"watch"`
	Onfail  []string `json:"onfail"`
}

type Input struct {
	States []State `json:"states"`
}

type ExecRes struct {
	Ok      bool
	Changed bool
	Status  string
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		fmt.Println(`{"ok":false,"error":"parse"}`)
		return
	}
	byID := map[string]State{}
	indeg := map[string]int{}
	adj := map[string][]string{}
	for _, s := range inp.States {
		byID[s.ID] = s
		indeg[s.ID] = 0
	}
	for _, s := range inp.States {
		seen := map[string]bool{}
		deps := append(append([]string{}, s.Require...), s.Watch...)
		deps = append(deps, s.Onfail...)
		for _, d := range deps {
			if seen[d] {
				continue
			}
			seen[d] = true
			adj[d] = append(adj[d], s.ID)
			indeg[s.ID]++
		}
	}
	ready := []string{}
	for id, deg := range indeg {
		if deg == 0 {
			ready = append(ready, id)
		}
	}
	sortReady := func() {
		sort.Slice(ready, func(i, j int) bool {
			a, b := byID[ready[i]], byID[ready[j]]
			if a.Order != b.Order {
				return a.Order < b.Order
			}
			return a.ID < b.ID
		})
	}
	order := []string{}
	for len(ready) > 0 {
		sortReady()
		cur := ready[0]
		ready = ready[1:]
		order = append(order, cur)
		for _, nxt := range adj[cur] {
			indeg[nxt]--
			if indeg[nxt] == 0 {
				ready = append(ready, nxt)
			}
		}
	}
	if len(order) != len(inp.States) {
		fmt.Println(`{"ok":false,"error":"cycle"}`)
		return
	}
	results := map[string]ExecRes{}
	statuses := map[string]string{}
	changed := []string{}
	for _, id := range order {
		s := byID[id]
		reqFailed := false
		for _, r := range s.Require {
			if !results[r].Ok {
				reqFailed = true
				break
			}
		}
		if reqFailed {
			results[id] = ExecRes{Ok: false, Changed: false, Status: "skipped"}
			statuses[id] = "skipped"
			continue
		}
		if len(s.Onfail) > 0 {
			anyFail := false
			for _, f := range s.Onfail {
				if !results[f].Ok {
					anyFail = true
					break
				}
			}
			if !anyFail {
				results[id] = ExecRes{Ok: true, Changed: false, Status: "not_needed"}
				statuses[id] = "not_needed"
				continue
			}
		}
		watchChanged := false
		for _, w := range s.Watch {
			if results[w].Ok && results[w].Changed {
				watchChanged = true
				break
			}
		}
		chg := s.Changed || watchChanged
		st := "failed"
		if s.Ok {
			st = "succeeded"
		}
		results[id] = ExecRes{Ok: s.Ok, Changed: chg, Status: st}
		statuses[id] = st
		if chg {
			changed = append(changed, id)
		}
	}
	sort.Strings(changed)
	out := map[string]any{
		"ok":       true,
		"order":    order,
		"statuses": statuses,
		"changed":  changed,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 2, "split": "train", "lang": "go", "src_lang": "python",
        "slug": "saltstack/salt", "lic": "Apache-2.0", "exts": (".py",),
        "prefs": ("salt/state.py", "salt/utils/", "salt/modules/"),
        "subtrack": "megarepo_port_py_to_go_salt_sls_dag", "operator": "megarepo_crosslang_port",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "extra_src": {"spec/sls_compiler_ref.py": ref_py.encode("utf-8")},
        "raw_stdin": False, "handover_windows": 3,
        "pub_inputs": [
            {"states": [
                {"id": "pkg", "order": 1, "ok": True, "changed": True, "require": [], "watch": [], "onfail": []},
                {"id": "cfg", "order": 2, "ok": True, "changed": False, "require": ["pkg"], "watch": [], "onfail": []},
                {"id": "svc", "order": 3, "ok": True, "changed": False, "require": ["cfg"], "watch": ["pkg"], "onfail": []},
            ]},
            {"states": [
                {"id": "a", "order": 1, "ok": True, "changed": False, "require": ["b"], "watch": [], "onfail": []},
                {"id": "b", "order": 2, "ok": True, "changed": False, "require": ["a"], "watch": [], "onfail": []},
            ]},
        ],
        "priv_inputs": [
            {"states": [
                {"id": "db", "order": 10, "ok": False, "changed": False, "require": [], "watch": [], "onfail": []},
                {"id": "app", "order": 20, "ok": True, "changed": True, "require": ["db"], "watch": [], "onfail": []},
                {"id": "rollback", "order": 30, "ok": True, "changed": True, "require": [], "watch": [], "onfail": ["db"]},
                {"id": "notify", "order": 40, "ok": True, "changed": False, "require": ["rollback"], "watch": ["rollback"], "onfail": []},
            ]},
            {"states": [
                {"id": "z", "order": 5, "ok": True, "changed": False, "require": [], "watch": [], "onfail": []},
                {"id": "a", "order": 5, "ok": True, "changed": True, "require": [], "watch": [], "onfail": []},
                {"id": "fb", "order": 6, "ok": True, "changed": True, "require": [], "watch": [], "onfail": ["a"]},
            ]},
        ],
        "prompt": (
            "Explore the 85+ file `saltstack/salt` Python repository under `src://upstream/` and `src://spec/sls_compiler_ref.py`, "
            "then port the SLS topological dependency compiler and `require`/`watch`/`onfail` state evaluator to Go (`dst://main.go`). "
            "Use chained `context.handover` windows cleanly between exploration, implementation, and verification."
        ),
    }


# =============================================================================
# 13C-03 (train, JS -> Rust, MIT, 3-win): prettier/prettier — Wadler-Lindig Doc Printer
# =============================================================================
def _spec_13c_03_prettier_js_to_rust() -> dict[str, Any]:
    ref_js = r"""// Reference JS Wadler-Lindig Doc IR layout engine grounded in prettier/prettier src/document/printer.js
// Input JSON: {"width": W, "doc": Doc}
// Doc nodes:
//   {"t":"text","s":"..."}
//   {"t":"line"}          -> " " in Flat mode, "\n" + " ".repeat(indent) in Break mode
//   {"t":"softline"}      -> "" in Flat mode, "\n" + " ".repeat(indent) in Break mode
//   {"t":"hardline"}      -> always "\n" + " ".repeat(indent) (and prevents enclosing group from fitting Flat)
//   {"t":"indent","n":k,"d":Doc} -> increases indent by k
//   {"t":"concat","items":[Doc,...]}
//   {"t":"group","d":Doc} -> renders in Flat mode iff entire group fits within remaining line width without hardline, else Break
// Output JSON: {"text": rendered, "lines": line_count, "max_col": max_line_length}
"""
    starter_rs = r'''use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let _ = s;
    println!("{{\"text\":\"\",\"lines\":0,\"max_col\":0}}");
}
'''
    gold_rs = r'''use std::io::{self, Read};

#[derive(Clone, Debug)]
enum JVal {
    Num(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn parse_str(&mut self) -> String {
        self.ws();
        assert_eq!(self.b[self.i], b'"');
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { break; }
            if c == b'\\' {
                let e = self.b[self.i]; self.i += 1;
                match e {
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    _ => out.push(e as char),
                }
            } else {
                out.push(c as char);
            }
        }
        out
    }
    fn parse(&mut self) -> JVal {
        self.ws();
        match self.b[self.i] {
            b'"' => JVal::Str(self.parse_str()),
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b[self.i] == b']' { self.i += 1; return JVal::Arr(v); }
                loop {
                    v.push(self.parse());
                    self.ws();
                    if self.b[self.i] == b',' { self.i += 1; } else { self.i += 1; break; }
                }
                JVal::Arr(v)
            }
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                self.ws();
                if self.b[self.i] == b'}' { self.i += 1; return JVal::Obj(m); }
                loop {
                    let k = self.parse_str();
                    self.ws(); self.i += 1; // ':'
                    let val = self.parse();
                    m.push((k, val));
                    self.ws();
                    if self.b[self.i] == b',' { self.i += 1; } else { self.i += 1; break; }
                }
                JVal::Obj(m)
            }
            _ => {
                let start = self.i;
                if self.b[self.i] == b'-' { self.i += 1; }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() { self.i += 1; }
                let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
                JVal::Num(s.parse().unwrap())
            }
        }
    }
}

fn get<'a>(v: &'a JVal, k: &str) -> &'a JVal {
    if let JVal::Obj(m) = v {
        for (kk, vv) in m {
            if kk == k { return vv; }
        }
    }
    panic!("missing key {}", k);
}

fn as_str(v: &JVal) -> &str {
    if let JVal::Str(s) = v { s } else { panic!("not str") }
}
fn as_i64(v: &JVal) -> i64 {
    if let JVal::Num(n) = v { *n } else { panic!("not num") }
}
fn as_arr(v: &JVal) -> &[JVal] {
    if let JVal::Arr(a) = v { a } else { panic!("not arr") }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Flat, Break }

fn fits(mut rem: i64, stack: &[(usize, Mode, &JVal)]) -> bool {
    let mut work: Vec<(usize, Mode, &JVal)> = stack.to_vec();
    while rem >= 0 {
        let Some((ind, mode, doc)) = work.pop() else { return true; };
        match as_str(get(doc, "t")) {
            "text" => { rem -= as_str(get(doc, "s")).len() as i64; }
            "line" => {
                if mode == Mode::Flat { rem -= 1; } else { return true; }
            }
            "softline" => {
                if mode == Mode::Break { return true; }
            }
            "hardline" => {
                if mode == Mode::Flat { return false; } else { return true; }
            }
            "indent" => {
                let n = as_i64(get(doc, "n")) as usize;
                work.push((ind + n, mode, get(doc, "d")));
            }
            "concat" => {
                let items = as_arr(get(doc, "items"));
                for it in items.iter().rev() {
                    work.push((ind, mode, it));
                }
            }
            "group" => {
                work.push((ind, Mode::Flat, get(doc, "d")));
            }
            _ => {}
        }
    }
    false
}

fn render(width: i64, root: &JVal) -> String {
    let mut out = String::new();
    let mut col: i64 = 0;
    let mut stack: Vec<(usize, Mode, &JVal)> = vec![(0, Mode::Break, root)];
    while let Some((ind, mode, doc)) = stack.pop() {
        match as_str(get(doc, "t")) {
            "text" => {
                let s = as_str(get(doc, "s"));
                out.push_str(s);
                col += s.len() as i64;
            }
            "line" => {
                if mode == Mode::Flat {
                    out.push(' ');
                    col += 1;
                } else {
                    out.push('\n');
                    for _ in 0..ind { out.push(' '); }
                    col = ind as i64;
                }
            }
            "softline" => {
                if mode == Mode::Break {
                    out.push('\n');
                    for _ in 0..ind { out.push(' '); }
                    col = ind as i64;
                }
            }
            "hardline" => {
                out.push('\n');
                for _ in 0..ind { out.push(' '); }
                col = ind as i64;
            }
            "indent" => {
                let n = as_i64(get(doc, "n")) as usize;
                stack.push((ind + n, mode, get(doc, "d")));
            }
            "concat" => {
                let items = as_arr(get(doc, "items"));
                for it in items.iter().rev() {
                    stack.push((ind, mode, it));
                }
            }
            "group" => {
                let inner = get(doc, "d");
                let mut probe = vec![(ind, Mode::Flat, inner)];
                let m = if fits(width - col, &probe) { Mode::Flat } else { Mode::Break };
                probe.clear();
                stack.push((ind, m, inner));
            }
            _ => {}
        }
    }
    out
}

fn esc_json(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    let v = p.parse();
    let width = as_i64(get(&v, "width"));
    let doc = get(&v, "doc");
    let text = render(width, doc);
    let lines: Vec<&str> = text.split('\n').collect();
    let max_col = lines.iter().map(|l| l.len()).max().unwrap_or(0);
    println!("{{\"text\":\"{}\",\"lines\":{},\"max_col\":{}}}", esc_json(&text), lines.len(), max_col);
}
'''
    doc_call = {
        "t": "group",
        "d": {
            "t": "concat",
            "items": [
                {"t": "text", "s": "fn("},
                {"t": "indent", "n": 2, "d": {"t": "concat", "items": [
                    {"t": "softline"},
                    {"t": "text", "s": "alpha,"},
                    {"t": "line"},
                    {"t": "text", "s": "beta,"},
                    {"t": "line"},
                    {"t": "text", "s": "gamma"},
                ]}},
                {"t": "softline"},
                {"t": "text", "s": ")"},
            ],
        },
    }
    doc_nested = {
        "t": "group",
        "d": {
            "t": "concat",
            "items": [
                {"t": "text", "s": "let x = ["},
                {"t": "indent", "n": 2, "d": {"t": "concat", "items": [
                    {"t": "softline"},
                    doc_call,
                    {"t": "text", "s": ","},
                    {"t": "line"},
                    {"t": "text", "s": "delta"},
                ]}},
                {"t": "softline"},
                {"t": "text", "s": "];"},
            ],
        },
    }
    doc_hard = {
        "t": "group",
        "d": {
            "t": "concat",
            "items": [
                {"t": "text", "s": "{"},
                {"t": "indent", "n": 2, "d": {"t": "concat", "items": [
                    {"t": "hardline"},
                    {"t": "text", "s": "a: 1,"},
                    {"t": "line"},
                    {"t": "text", "s": "b: 2"},
                ]}},
                {"t": "line"},
                {"t": "text", "s": "}"},
            ],
        },
    }
    return {
        "idx": 3, "split": "train", "lang": "rust", "src_lang": "javascript",
        "slug": "prettier/prettier", "lic": "MIT", "exts": (".js", ".mjs", ".ts"),
        "prefs": ("src/document/", "src/main/"),
        "subtrack": "megarepo_port_js_to_rust_prettier_doc_ir", "operator": "megarepo_crosslang_port",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "extra_src": {"spec/doc_printer_ref.js": ref_js.encode("utf-8")},
        "raw_stdin": False, "handover_windows": 3,
        "pub_inputs": [
            {"width": 30, "doc": doc_call},
            {"width": 16, "doc": doc_call},
        ],
        "priv_inputs": [
            {"width": 24, "doc": doc_nested},
            {"width": 40, "doc": doc_hard},
        ],
        "prompt": (
            "Explore the 85+ file `prettier/prettier` JavaScript repository under `src://upstream/` and `src://spec/doc_printer_ref.js`, "
            "then port the Wadler-Lindig Doc IR width-aware layout printer (`text`/`line`/`softline`/`hardline`/`indent`/`concat`/`group`) "
            "to Rust (`dst://main.rs`). Use chained `context.handover` windows between exploration, implementation, and verification."
        ),
    }


# =============================================================================
# 13C-04 (dev, C -> Go, BSD-3-Clause, 3-win): openssh/openssh-portable
# SSH Binary Packet Framing, Sequence-MAC & Authorized-Keys Principal Policy
# =============================================================================
def _spec_13c_04_openssh_c_to_go() -> dict[str, Any]:
    ref_c = r"""/* Reference C spec grounded in openssh/openssh-portable packet.c & auth2-pubkey.c */
/* Input JSON:
 *   {"block_size": 8, "key": 1337, "allowed_principals": ["ops","deploy"],
 *    "packets": [{"seq": 0, "principal": "ops", "payload": "hello", "opts": ["no-port-forwarding"]}]}
 * For each packet:
 *   1. Check principal in allowed_principals; if not, reject ("bad_principal").
 *   2. Check opts: if "restrict" present -> port_fwd=false, agent_fwd=false; else port_fwd = !has("no-port-forwarding"), agent_fwd = !has("no-agent-forwarding").
 *   3. RFC 4253 binary packet padding: payload_len = len(payload), min pad = 4, total = 4 + 1 + payload_len + pad_len must be multiple of block_size (>= 16).
 *      Choose smallest pad_len >= 4 such that (5 + payload_len + pad_len) % block_size == 0 and (5 + payload_len + pad_len) >= 16.
 *      packet_length = 1 + payload_len + pad_len.
 *   4. Sequence-MAC (32-bit FNV-1a-like rolling MAC):
 *      acc = (key ^ (seq * 2654435761)) & 0xFFFFFFFF
 *      for each byte b in [packet_length_be32, pad_len_u8, payload_bytes]:
 *        acc = ((acc ^ b) * 16777619) & 0xFFFFFFFF
 * Output JSON: {"accepted": n, "rejected": m, "records": [{"seq":..., "ok":bool, "pad_len":..., "pkt_len":..., "mac":..., "port_fwd":bool, "agent_fwd":bool}]}
 */
"""
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"accepted":0,"rejected":0,"records":[]}`)
}
'''
    gold_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Pkt struct {
	Seq       uint32   `json:"seq"`
	Principal string   `json:"principal"`
	Payload   string   `json:"payload"`
	Opts      []string `json:"opts"`
}

type Input struct {
	BlockSize         int      `json:"block_size"`
	Key               uint32   `json:"key"`
	AllowedPrincipals []string `json:"allowed_principals"`
	Packets           []Pkt    `json:"packets"`
}

type Rec struct {
	Seq      uint32 `json:"seq"`
	Ok       bool   `json:"ok"`
	PadLen   int    `json:"pad_len"`
	PktLen   int    `json:"pkt_len"`
	Mac      uint32 `json:"mac"`
	PortFwd  bool   `json:"port_fwd"`
	AgentFwd bool   `json:"agent_fwd"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp Input
	_ = json.Unmarshal(raw, &inp)
	allowed := map[string]bool{}
	for _, p := range inp.AllowedPrincipals {
		allowed[p] = true
	}
	bs := inp.BlockSize
	if bs < 8 {
		bs = 8
	}
	accCnt, rejCnt := 0, 0
	recs := []Rec{}
	for _, p := range inp.Packets {
		if !allowed[p.Principal] {
			rejCnt++
			recs = append(recs, Rec{Seq: p.Seq, Ok: false})
			continue
		}
		has := map[string]bool{}
		for _, o := range p.Opts {
			has[o] = true
		}
		portFwd := !has["restrict"] && !has["no-port-forwarding"]
		agentFwd := !has["restrict"] && !has["no-agent-forwarding"]

		plen := len(p.Payload)
		pad := 4
		for (5+plen+pad)%bs != 0 || (5+plen+pad) < 16 {
			pad++
		}
		pktLen := 1 + plen + pad
		acc := inp.Key ^ (p.Seq * 2654435761)
		hdr := []byte{
			byte(pktLen >> 24), byte(pktLen >> 16), byte(pktLen >> 8), byte(pktLen),
			byte(pad),
		}
		for _, b := range hdr {
			acc = (acc ^ uint32(b)) * 16777619
		}
		for i := 0; i < len(p.Payload); i++ {
			acc = (acc ^ uint32(p.Payload[i])) * 16777619
		}
		accCnt++
		recs = append(recs, Rec{
			Seq: p.Seq, Ok: true, PadLen: pad, PktLen: pktLen,
			Mac: acc, PortFwd: portFwd, AgentFwd: agentFwd,
		})
	}
	out := map[string]any{"accepted": accCnt, "rejected": rejCnt, "records": recs}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 4, "split": "dev", "lang": "go", "src_lang": "c",
        "slug": "openssh/openssh-portable", "lic": "BSD-3-Clause", "exts": (".c", ".h"),
        "prefs": ("packet.c", "auth2-pubkey.c", "auth-options.c", "sshbuf.c"),
        "subtrack": "megarepo_port_c_to_go_openssh_wire_auth", "operator": "megarepo_crosslang_port",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "extra_src": {"spec/ssh_wire_auth_spec.h": ref_c.encode("utf-8")},
        "raw_stdin": False, "handover_windows": 3,
        "pub_inputs": [
            {"block_size": 8, "key": 1337, "allowed_principals": ["ops", "deploy"], "packets": [
                {"seq": 0, "principal": "ops", "payload": "hello", "opts": ["no-port-forwarding"]},
                {"seq": 1, "principal": "guest", "payload": "bad", "opts": []},
            ]},
            {"block_size": 16, "key": 9001, "allowed_principals": ["ci"], "packets": [
                {"seq": 4, "principal": "ci", "payload": "run-tests-12345", "opts": ["restrict"]},
            ]},
        ],
        "priv_inputs": [
            {"block_size": 8, "key": 4242, "allowed_principals": ["admin", "ops"], "packets": [
                {"seq": 7, "principal": "admin", "payload": "x", "opts": ["no-agent-forwarding"]},
                {"seq": 8, "principal": "ops", "payload": "0123456789abcdef", "opts": []},
                {"seq": 9, "principal": "root", "payload": "nope", "opts": []},
            ]},
            {"block_size": 16, "key": 77, "allowed_principals": ["bot"], "packets": [
                {"seq": 0, "principal": "bot", "payload": "", "opts": ["no-port-forwarding", "no-agent-forwarding"]},
            ]},
        ],
        "prompt": (
            "Explore the 85+ file `openssh/openssh-portable` C repository under `src://upstream/` and `src://spec/ssh_wire_auth_spec.h`, "
            "then port the RFC 4253 binary packet padding, sequence-MAC, and `authorized_keys` principal/option policy engine to Go (`dst://main.go`). "
            "Use chained `context.handover` windows cleanly between exploration, implementation, and verification."
        ),
    }


# =============================================================================
# 13C-05 (train, C -> Rust, BSD-3-Clause, 2-win): xiph/flac
# Multi-Module Stripped -O3 -flto -s ELF + libflac_lpc.so Reverse-Execution -> Rust
# =============================================================================
def _spec_13c_05_flac_elf_so_rust() -> dict[str, Any]:
    lib_c = r"""#include <stdint.h>
uint16_t flac_crc16_step(uint16_t crc, uint8_t byte) {
    crc ^= (uint16_t)byte << 8;
    for (int i = 0; i < 8; ++i) {
        if (crc & 0x8000u) crc = (uint16_t)((crc << 1) ^ 0x8005u);
        else crc = (uint16_t)(crc << 1);
    }
    return crc;
}
int32_t flac_fixed2_predict(int32_t s_m1, int32_t s_m2) {
    return 2 * s_m1 - s_m2;
}
"""
    main_c = r"""#include <stdint.h>
#include <stdio.h>
extern uint16_t flac_crc16_step(uint16_t crc, uint8_t byte);
extern int32_t flac_fixed2_predict(int32_t s_m1, int32_t s_m2);

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1 || n < 2 || n > 64) return 1;
    int32_t s[64];
    for (int i = 0; i < n; ++i) {
        if (scanf("%d", &s[i]) != 1) return 1;
    }
    int64_t abs_res_sum = 0;
    uint16_t crc = 0;
    for (int i = 2; i < n; ++i) {
        int32_t r = s[i] - flac_fixed2_predict(s[i - 1], s[i - 2]);
        abs_res_sum += (r < 0 ? -r : r);
        uint32_t zz = (r >= 0) ? (uint32_t)(r * 2) : (uint32_t)(-r * 2 - 1);
        crc = flac_crc16_step(crc, (uint8_t)(zz & 0xFFu));
        crc = flac_crc16_step(crc, (uint8_t)((zz >> 8) & 0xFFu));
    }
    printf("{\"n\":%d,\"abs_res_sum\":%lld,\"crc16\":%u}\n", n, (long long)abs_res_sum, (unsigned)crc);
    return 0;
}
"""
    pub_inputs = ["5 10 14 20 28 35\n", "6 100 95 88 85 80 79\n"]
    priv_inputs = ["7 -12 -5 4 15 24 31 40\n", "4 0 1000 1995 2990\n"]
    compiled = compile_and_strip_c_elf_and_so(
        lib_c, main_c, lib_name="flac_lpc", probe_inputs=pub_inputs + priv_inputs,
    )
    starter_rs = r'''use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let _ = s;
    println!("{\"n\":0,\"abs_res_sum\":0,\"crc16\":0}");
}
'''
    gold_rs = r'''use std::io::{self, Read};

fn crc16_step(mut crc: u16, byte: u8) -> u16 {
    crc ^= (byte as u16) << 8;
    for _ in 0..8 {
        if (crc & 0x8000) != 0 { crc = (crc << 1) ^ 0x8005; }
        else { crc <<= 1; }
    }
    crc
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<i32> = s.split_whitespace().map(|t| t.parse().unwrap()).collect();
    let n = nums[0] as usize;
    let samples = &nums[1..1 + n];
    let mut abs_sum: i64 = 0;
    let mut crc: u16 = 0;
    for i in 2..n {
        let pred = 2 * samples[i - 1] - samples[i - 2];
        let r = samples[i] - pred;
        abs_sum += (r as i64).abs();
        let zz: u32 = if r >= 0 { (r * 2) as u32 } else { (-r * 2 - 1) as u32 };
        crc = crc16_step(crc, (zz & 0xFF) as u8);
        crc = crc16_step(crc, ((zz >> 8) & 0xFF) as u8);
    }
    println!("{{\"n\":{},\"abs_res_sum\":{},\"crc16\":{}}}", n, abs_sum, crc);
}
'''
    return {
        "idx": 5, "split": "train", "lang": "rust", "src_lang": "c",
        "slug": "xiph/flac", "lic": "BSD-3-Clause", "exts": (".c", ".h"),
        "prefs": ("src/libFLAC/", "include/FLAC/"),
        "subtrack": "multibin_stripped_elf_so_flac_lpc_rust", "operator": "multibin_reverse_reconstruct",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "extra_src": {
            "bin/flac_codec_o3_stripped.elf": compiled["elf_bytes"],
            "bin/libflac_lpc_stripped.so": compiled["so_bytes"],
            "disasm/main_elf_text.asm": compiled["elf_disasm"].encode("utf-8"),
            "disasm/libflac_lpc_text.asm": compiled["so_disasm"].encode("utf-8"),
            "spec/oracle_io.txt": (
                "Multi-module stripped `-O3 -flto -s` ELF (`bin/flac_codec_o3_stripped.elf`) + shared library (`bin/libflac_lpc_stripped.so`).\n"
                "Input stdin: `N s_0 s_1 ... s_{N-1}` (signed 32-bit PCM samples, N >= 2).\n"
                "For i = 2..N-1: order-2 fixed predictor `pred = 2*s[i-1] - s[i-2]`, residual `r = s[i] - pred`,\n"
                "accumulate `abs_res_sum += |r|`, zigzag-encode `zz = r>=0 ? 2*r : -2*r-1`, feed low then high byte of `zz & 0xFFFF`\n"
                "into MSB-first CRC-16 (poly 0x8005, init 0x0000).\n"
                "Outputs JSON: {\"n\":N,\"abs_res_sum\":sum,\"crc16\":crc}.\n"
            ).encode("utf-8"),
        },
        "oracle_outputs": compiled["oracle_outputs"],
        "raw_stdin": True, "handover_windows": 2,
        "pub_inputs": pub_inputs, "priv_inputs": priv_inputs,
        "prompt": (
            "Reverse-analyze the stripped `-O3 -flto -s` multi-module ELF + `.so` pair (`src://bin/flac_codec_o3_stripped.elf`, "
            "`src://bin/libflac_lpc_stripped.so`, `src://disasm/*.asm`, `src://spec/oracle_io.txt`) grounded in the 85+ file "
            "`xiph/flac` repository (`src://upstream/`), and reconstruct the exact bit-accurate subframe predictor + CRC-16 "
            "pipeline in Rust (`dst://main.rs`)."
        ),
    }


# =============================================================================
# 13C-06 (train, C -> Go, FTL, 2-win): freetype/freetype
# Multi-Module Stripped -O3 -flto -s ELF + libglyph_hint.so + Stripped WASM -> Go
# =============================================================================
def _spec_13c_06_freetype_elf_so_wasm_go() -> dict[str, Any]:
    lib_c = r"""#include <stdint.h>
int32_t hint_snap_26_6(int32_t coord, int32_t stem_w) {
    int32_t snapped = (coord + 32) & ~63;
    int32_t stem_adj = (stem_w + 16) & ~31;
    return snapped + (stem_adj >> 1);
}
"""
    main_c = r"""#include <stdint.h>
#include <stdio.h>
extern int32_t hint_snap_26_6(int32_t coord, int32_t stem_w);

static uint32_t wasm_mix(uint32_t acc, int32_t x, int32_t y) {
    uint32_t ux = (uint32_t)(x & 0xFFFF);
    uint32_t uy = (uint32_t)(y & 0xFFFF);
    return ((acc * 131u) ^ (ux * 17u + uy * 31u)) & 0xFFFFFFu;
}

int main(void) {
    int n = 0, stem = 0;
    if (scanf("%d %d", &n, &stem) != 2) return 1;
    int32_t minx = 1<<30, maxx = -(1<<30), miny = 1<<30, maxy = -(1<<30);
    uint32_t acc = 0x5A3Cu;
    for (int i = 0; i < n; ++i) {
        int32_t x = 0, y = 0;
        if (scanf("%d %d", &x, &y) != 2) return 1;
        int32_t hx = hint_snap_26_6(x, stem);
        int32_t hy = hint_snap_26_6(y, stem);
        if (hx < minx) minx = hx;
        if (hx > maxx) maxx = hx;
        if (hy < miny) miny = hy;
        if (hy > maxy) maxy = hy;
        acc = wasm_mix(acc, hx, hy);
    }
    printf("{\"width\":%d,\"height\":%d,\"checksum\":%u}\n", maxx - minx, maxy - miny, acc);
    return 0;
}
"""
    wat_src = r"""(module
  (func (export "mix") (param $acc i32) (param $x i32) (param $y i32) (result i32)
    (i32.and
      (i32.xor
        (i32.mul (local.get $acc) (i32.const 131))
        (i32.add
          (i32.mul (i32.and (local.get $x) (i32.const 65535)) (i32.const 17))
          (i32.mul (i32.and (local.get $y) (i32.const 65535)) (i32.const 31))))
      (i32.const 16777215))))
"""
    pub_inputs = ["3 40 10 20 150 90 75 210\n", "4 64 -30 45 200 120 310 -10 90 250\n"]
    priv_inputs = ["3 20 0 0 64 64 128 128\n", "5 96 -100 -50 0 80 120 240 300 10 410 380\n"]
    compiled = compile_and_strip_c_elf_and_so(
        lib_c, main_c, lib_name="glyph_hint", probe_inputs=pub_inputs + priv_inputs,
    )
    wasm_bytes, _wasm_b64 = compile_and_strip_wat(wat_src)
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"width":0,"height":0,"checksum":0}`)
}
'''
    gold_go = r'''package main

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

func hintSnap(coord, stem int32) int32 {
	snapped := (coord + 32) &^ 63
	stemAdj := (stem + 16) &^ 31
	return snapped + (stemAdj >> 1)
}

func wasmMix(acc uint32, x, y int32) uint32 {
	ux := uint32(x & 0xFFFF)
	uy := uint32(y & 0xFFFF)
	return ((acc * 131) ^ (ux*17 + uy*31)) & 0xFFFFFF
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	toks := strings.Fields(string(raw))
	n, _ := strconv.Atoi(toks[0])
	stem64, _ := strconv.ParseInt(toks[1], 10, 32)
	stem := int32(stem64)
	minx, maxx := int32(1<<30), int32(-(1<<30))
	miny, maxy := int32(1<<30), int32(-(1<<30))
	acc := uint32(0x5A3C)
	idx := 2
	for i := 0; i < n; i++ {
		x64, _ := strconv.ParseInt(toks[idx], 10, 32)
		y64, _ := strconv.ParseInt(toks[idx+1], 10, 32)
		idx += 2
		hx := hintSnap(int32(x64), stem)
		hy := hintSnap(int32(y64), stem)
		if hx < minx { minx = hx }
		if hx > maxx { maxx = hx }
		if hy < miny { miny = hy }
		if hy > maxy { maxy = hy }
		acc = wasmMix(acc, hx, hy)
	}
	fmt.Printf("{\"width\":%d,\"height\":%d,\"checksum\":%d}\n", maxx-minx, maxy-miny, acc)
}
'''
    return {
        "idx": 6, "split": "train", "lang": "go", "src_lang": "c",
        "slug": "freetype/freetype", "lic": "FTL", "exts": (".c", ".h"),
        "prefs": ("src/autofit/", "src/smooth/", "src/base/"),
        "subtrack": "multibin_stripped_elf_so_wasm_freetype_go", "operator": "multibin_reverse_reconstruct",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "extra_src": {
            "bin/glyph_hint_o3_stripped.elf": compiled["elf_bytes"],
            "bin/libglyph_hint_stripped.so": compiled["so_bytes"],
            "bin/glyph_mix_stripped.wasm": wasm_bytes,
            "disasm/main_elf_text.asm": compiled["elf_disasm"].encode("utf-8"),
            "disasm/libglyph_hint_text.asm": compiled["so_disasm"].encode("utf-8"),
            "spec/oracle_io.txt": (
                "Multi-module stripped `-O3 -flto -s` ELF + `libglyph_hint_stripped.so` + stripped WASM (`glyph_mix_stripped.wasm`).\n"
                "Input stdin: `N stem x0 y0 x1 y1 ... x_{N-1} y_{N-1}` (26.6 fixed-point signed 32-bit coords).\n"
                "Each coord snaps via `((coord + 32) & ~63) + (((stem + 16) & ~31) >> 1)`.\n"
                "Checksum starts at `0x5A3C` and folds via WASM `mix(acc, hx, hy) = ((acc * 131) ^ ((hx&0xFFFF)*17 + (hy&0xFFFF)*31)) & 0xFFFFFF`.\n"
                "Outputs JSON: {\"width\":maxx-minx,\"height\":maxy-miny,\"checksum\":acc}.\n"
            ).encode("utf-8"),
        },
        "oracle_outputs": compiled["oracle_outputs"],
        "raw_stdin": True, "handover_windows": 2,
        "pub_inputs": pub_inputs, "priv_inputs": priv_inputs,
        "prompt": (
            "Reverse-analyze the stripped `-O3 -flto -s` ELF, `libglyph_hint_stripped.so`, and `glyph_mix_stripped.wasm` "
            "artifacts (`src://bin/`, `src://disasm/`, `src://spec/oracle_io.txt`) grounded in the 85+ file "
            "`freetype/freetype` repository (`src://upstream/`), and reconstruct the exact 26.6 hinting + bounding-box + "
            "checksum pipeline in Go (`dst://main.go`)."
        ),
    }


# =============================================================================
# 13C-07 (dev, C++ -> Python, Apache-2.0, 3-win): facebook/rocksdb
# Multi-Module Stripped -O3 -flto -s ELF + libsst_bloom.so + Stripped WASM -> Python
# =============================================================================
def _spec_13c_07_rocksdb_elf_so_wasm_py() -> dict[str, Any]:
    lib_c = r"""#include <stdint.h>
uint32_t sst_hash32(const uint8_t *buf, int len, uint32_t seed) {
    uint32_t h = seed ^ (uint32_t)(len * 0x9E3779B1u);
    for (int i = 0; i < len; ++i) {
        h ^= (uint32_t)buf[i];
        h *= 0x5BD1E995u;
        h ^= (h >> 15);
    }
    return h;
}
"""
    main_c = r"""#include <stdint.h>
#include <stdio.h>
#include <string.h>
extern uint32_t sst_hash32(const uint8_t *buf, int len, uint32_t seed);

static void bloom_set(uint64_t *bits, uint32_t h, int k) {
    uint32_t delta = (h >> 17) | (h << 15);
    for (int i = 0; i < k; ++i) {
        uint32_t bitpos = h & 63u;
        *bits |= (1ULL << bitpos);
        h += delta;
    }
}
static int bloom_may_contain(uint64_t bits, uint32_t h, int k) {
    uint32_t delta = (h >> 17) | (h << 15);
    for (int i = 0; i < k; ++i) {
        if ((bits & (1ULL << (h & 63u))) == 0) return 0;
        h += delta;
    }
    return 1;
}

int main(void) {
    int n_ins = 0, n_q = 0, k = 3;
    uint32_t seed = 0xbc9f1d34u;
    if (scanf("%d %d %d", &n_ins, &n_q, &k) != 3) return 1;
    uint64_t bits = 0;
    char key[128];
    for (int i = 0; i < n_ins; ++i) {
        if (scanf("%127s", key) != 1) return 1;
        uint32_t h = sst_hash32((const uint8_t *)key, (int)strlen(key), seed);
        bloom_set(&bits, h, k);
    }
    int hits = 0, misses = 0;
    uint32_t qxor = 0;
    for (int i = 0; i < n_q; ++i) {
        if (scanf("%127s", key) != 1) return 1;
        uint32_t h = sst_hash32((const uint8_t *)key, (int)strlen(key), seed);
        if (bloom_may_contain(bits, h, k)) { hits++; qxor ^= (h & 0xFFFFu); }
        else misses++;
    }
    printf("{\"bits_hex\":\"%016llx\",\"hits\":%d,\"misses\":%d,\"qxor\":%u}\n",
           (unsigned long long)bits, hits, misses, qxor);
    return 0;
}
"""
    wat_src = r"""(module
  (func (export "delta") (param $h i32) (result i32)
    (i32.or (i32.shr_u (local.get $h) (i32.const 17))
            (i32.shl (local.get $h) (i32.const 15)))))
"""
    pub_inputs = [
        "3 4 3 user:1 user:2 order:9 user:1 order:9 ghost:7 user:2\n",
        "2 3 4 alpha beta alpha gamma beta\n",
    ]
    priv_inputs = [
        "4 5 3 k0 k1 k2 k3 k0 k2 k9 k1 k8\n",
        "3 4 2 sst_a sst_b sst_c sst_c sst_d sst_a sst_e\n",
    ]
    compiled = compile_and_strip_c_elf_and_so(
        lib_c, main_c, lib_name="sst_bloom", probe_inputs=pub_inputs + priv_inputs,
    )
    wasm_bytes, _wasm_b64 = compile_and_strip_wat(wat_src)
    starter_py = r'''import sys, json
def solve(text: str) -> dict:
    return {"bits_hex": "0000000000000000", "hits": 0, "misses": 0, "qxor": 0}
if __name__ == "__main__":
    print(json.dumps(solve(sys.stdin.read()), separators=(",", ":")))
'''
    gold_py = r'''import sys, json

MASK32 = 0xFFFFFFFF
SEED = 0xBC9F1D34

def sst_hash32(key: str, seed: int = SEED) -> int:
    b = key.encode("utf-8")
    h = (seed ^ ((len(b) * 0x9E3779B1) & MASK32)) & MASK32
    for ch in b:
        h = (h ^ ch) & MASK32
        h = (h * 0x5BD1E995) & MASK32
        h = (h ^ (h >> 15)) & MASK32
    return h

def bloom_positions(h: int, k: int) -> list[int]:
    delta = ((h >> 17) | ((h << 15) & MASK32)) & MASK32
    pos = []
    cur = h
    for _ in range(k):
        pos.append(cur & 63)
        cur = (cur + delta) & MASK32
    return pos

def solve(text: str) -> dict:
    toks = text.split()
    n_ins, n_q, k = int(toks[0]), int(toks[1]), int(toks[2])
    bits = 0
    idx = 3
    for _ in range(n_ins):
        h = sst_hash32(toks[idx])
        idx += 1
        for bp in bloom_positions(h, k):
            bits |= (1 << bp)
    hits = misses = qxor = 0
    for _ in range(n_q):
        h = sst_hash32(toks[idx])
        idx += 1
        if all((bits >> bp) & 1 for bp in bloom_positions(h, k)):
            hits += 1
            qxor ^= (h & 0xFFFF)
        else:
            misses += 1
    return {"bits_hex": f"{bits:016x}", "hits": hits, "misses": misses, "qxor": qxor}

if __name__ == "__main__":
    print(json.dumps(solve(sys.stdin.read()), separators=(",", ":")))
'''
    return {
        "idx": 7, "split": "dev", "lang": "python", "src_lang": "cpp",
        "slug": "facebook/rocksdb", "lic": "Apache-2.0", "exts": (".cc", ".h"),
        "prefs": ("util/bloom.cc", "table/block_based/", "util/hash.cc"),
        "subtrack": "multibin_stripped_elf_so_wasm_rocksdb_py", "operator": "multibin_reverse_reconstruct",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "extra_src": {
            "bin/sst_bloom_o3_stripped.elf": compiled["elf_bytes"],
            "bin/libsst_bloom_stripped.so": compiled["so_bytes"],
            "bin/bloom_delta_stripped.wasm": wasm_bytes,
            "disasm/main_elf_text.asm": compiled["elf_disasm"].encode("utf-8"),
            "disasm/libsst_bloom_text.asm": compiled["so_disasm"].encode("utf-8"),
            "spec/oracle_io.txt": (
                "Multi-module stripped `-O3 -flto -s` ELF + `libsst_bloom_stripped.so` + stripped WASM (`bloom_delta_stripped.wasm`).\n"
                "Input stdin: `N_INS N_Q K ins_0 ... ins_{N_INS-1} q_0 ... q_{N_Q-1}`.\n"
                "Hash: `h = (0xBC9F1D34 ^ (len * 0x9E3779B1)) & 0xFFFFFFFF`; for each UTF-8 byte b: `h = ((h ^ b) * 0x5BD1E995) & 0xFFFFFFFF; h ^= h >> 15`.\n"
                "Double-hash probe: `delta = ((h >> 17) | (h << 15)) & 0xFFFFFFFF`; for i in 0..K-1 set/test bit `(h + i*delta) & 63` in 64-bit mask.\n"
                "Outputs JSON: {\"bits_hex\":\"%016x\",\"hits\":hits,\"misses\":misses,\"qxor\":xor_of_hit_h_low16}.\n"
            ).encode("utf-8"),
        },
        "oracle_outputs": compiled["oracle_outputs"],
        "raw_stdin": True, "handover_windows": 3,
        "pub_inputs": pub_inputs, "priv_inputs": priv_inputs,
        "prompt": (
            "Reverse-analyze the stripped `-O3 -flto -s` ELF, `libsst_bloom_stripped.so`, and `bloom_delta_stripped.wasm` "
            "artifacts (`src://bin/`, `src://disasm/`, `src://spec/oracle_io.txt`) grounded in the 85+ file "
            "`facebook/rocksdb` repository (`src://upstream/`), and build the exact SSTable bloom-filter & probe engine "
            "in Python (`dst://main.py`). Use chained `context.handover` windows cleanly."
        ),
    }


ALL_13C_SPECS = (
    _spec_13c_01_tmux_c_to_rust,
    _spec_13c_02_salt_py_to_go,
    _spec_13c_03_prettier_js_to_rust,
    _spec_13c_04_openssh_c_to_go,
    _spec_13c_05_flac_elf_so_rust,
    _spec_13c_06_freetype_elf_so_wasm_go,
    _spec_13c_07_rocksdb_elf_so_wasm_py,
)


def mine_track_13c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 13C (7 mega-repo 80-200+ file cross-lang port & multi-bin ELF+SO/WASM tasks: 5 train / 2 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 13C] Mining 7 Mega-Repo (80-200+ files) Cross-Lang Port & Stripped ELF+SO/WASM Tasks (5 train / 2 dev) ===", flush=True)
    for fn in ALL_13C_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        src_lang = sp["src_lang"]
        idx = sp["idx"]
        with sparse_clone_oss_repo(
            slug,
            sp["lic"],
            exts=sp["exts"],
            preferred_prefixes=sp.get("prefs", ()),
            min_files=82,
            max_files=105,
            max_file_bytes=2_400,
            max_total_bytes=220_000,
            out_dir=out_dir,
            used_repos=used_repos,
            prefix="upstream/",
            require_min_upstream_files=80,
        ) as (up_files, prov):
            for k, v in (sp.get("extra_src") or {}).items():
                up_files[k] = v

            tid = f"s13-w13-t13c-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

            def _to_bytes(inp: Any) -> bytes:
                if sp.get("raw_stdin"):
                    return str(inp).encode("utf-8")
                return json.dumps(inp, separators=(",", ":")).encode("utf-8")

            pub_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["priv_inputs"]
            ]

            # For multi-binary ELF+SO tasks, verify gold target matches live stripped ELF+SO oracle byte-for-byte!
            if "oracle_outputs" in sp:
                all_cases = pub_cases + priv_cases
                for ci, (case, oracle_str) in enumerate(zip(all_cases, sp["oracle_outputs"])):
                    got_raw = base64.b64decode(case["expected"]["stdout"]).decode("utf-8").strip()
                    got_obj = json.loads(got_raw)
                    exp_obj = json.loads(oracle_str)
                    if got_obj != exp_obj:
                        raise RuntimeError(
                            f"{tid}: case {ci} gold output {got_obj} != live stripped ELF+SO oracle {exp_obj}"
                        )

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK13C_NAME,
                "subtrack": sp["subtrack"],
                "operator": sp["operator"],
                "engine_family": f"w13_megarepo_{sp['operator']}_{lang}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": src_lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(up_files),
                "dst_file_count": len(sp["starter"]),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": ws_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": ws_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": sp["contract"],
                    "target_edit_files": sp["edit_files"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            ho_windows = int(sp.get("handover_windows", 2))
            gold_plan: list[dict[str, Any]] = [
                {"thinking": "Window 1: map 80+ file OSS mega-repo layout with repo.atlas.", "tool": "repo.atlas", "args": {"root": "src://"}},
                {"thinking": "Read starter files in dst://.", "parallel_reads": read_files},
                {"thinking": "Run baseline public tests.", "tool": "repo.run_test", "args": {}},
                {
                    "thinking": "Hand over into fresh Window 2 with compact architectural state.",
                    "tool": "context.handover",
                    "args": {"state": f"Mapped {len(up_files)}-file repo {slug} and baseline tests. Next: implement {sp['edit_files']}."},
                },
                {"thinking": f"Window 2: write complete {sp['subtrack']} implementation.", "write_files": write_files},
            ]
            if ho_windows >= 3:
                gold_plan.append({
                    "thinking": "Hand over into Window 3 for final verification & submission.",
                    "tool": "context.handover",
                    "args": {"state": f"Wrote {sp['edit_files']}. Next: run repo.run_test and submit."},
                })
            gold_plan.extend([
                {"thinking": "Re-run public test suite to verify exact JSON outputs.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public tests passed cleanly. Submitting finalized implementation.", "submit": f"Completed {sp['subtrack']}."},
            ])
            neg_plan = [{"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."}]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=16)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            ho_cnt = max(0, len(gr.get("segments") or []) - 1)
            if ho_cnt < ho_windows - 1:
                raise RuntimeError(f"{tid}: expected handover_count >= {ho_windows - 1}, got {ho_cnt}")

            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            track_peak_rss()
            verif_log.append({
                "id": tid,
                "track": "13C-megarepo",
                "subtrack": sp["subtrack"],
                "operator": sp["operator"],
                "split": split,
                "env_type": "TransformRepoEnv",
                "language": lang,
                "source_language": src_lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "file_count": len(up_files),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
                "handover_count": ho_cnt,
                "multibin_oracle_verified": "oracle_outputs" in sp,
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [13C {idx:02d}/07] {split:5s} files={len(up_files):3d} ho={ho_cnt} "
                f"{tid:44s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
