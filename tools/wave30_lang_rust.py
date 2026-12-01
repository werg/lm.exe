#!/usr/bin/env python3
"""Wave 30 Rust Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new MIT/Apache-2.0 stdlib-only Rust crates compiled verbatim with `rustc --crate-type=lib`:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. BurntSushi/suffix           (suffix array construction, binary search, positions, contains)
    2. johannhof/difference.rs     (LCS DP table, diff merge, display formatting)
    3. smol-rs/fastrand            (WyRand PRNG, deterministic shuffle, range/choice/alphanumeric)
    4. rust-lang/rustc-hash        (FxHasher, FxHashMap, FxHashSet, FxSeededState)
    5. rapidfuzz/strsim-rs         (Levenshtein, Damerau-Levenshtein, OSA, Jaro-Winkler, Hamming, Sorensen-Dice)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. tokio-rs/slab               (pre-allocated slab allocator, vacant/occupied entries, retain)
    7. contain-rs/linked-hash-map  (LRU insertion-ordered hash map, pop_front, get_refresh)
    8. SimonSapin/rust-typed-arena (typed bump arena allocator, alloc_extend, into_vec)
    9. seanmonstar/try-lock        (lock-free AtomicBool TryLock, RAII guard, contention)
   10. danreeves/path-clean        (Plan-9 lexical path normalization, PathClean trait)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave27b_oss_lib import strip_rust_cfg_test_blocks  # noqa: E402
from wave30_common import (  # noqa: E402
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
)


def _load_crate(repo: str, files_map: list[tuple[str, str]], strip_tests: bool = True) -> tuple[dict[str, str], list[str]]:
    ws: dict[str, str] = {}
    oss_files: list[str] = []
    for src_rel, dst_rel in files_map:
        txt = read_repo_file("rust", repo, src_rel)
        if strip_tests:
            txt = strip_rust_cfg_test_blocks(txt)
        ws[dst_rel] = txt
        oss_files.append(src_rel)
    return ws, oss_files


# ---------------------------------------------------------------------------
# 1. BurntSushi/suffix (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_suffix(split: str) -> list[dict[str, Any]]:
    repo = "BurntSushi/suffix"
    base_ws, oss_files = _load_crate(repo, [("src/lib.rs", "lib/lib.rs"), ("src/table.rs", "lib/table.rs")])
    cfg = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "suffix", "rust_lib_edition": "2018"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "positions_and_contains",
            "Build a SuffixTable from data/text.txt and find sorted match positions for multiple queries.",
            "banana_bandana_banana",
            '''extern crate suffix;
use std::fs;
use suffix::SuffixTable;

fn main() {
    let text = fs::read_to_string("data/text.txt").unwrap();
    let st = SuffixTable::new(text.trim());
    let mut p_ana: Vec<u32> = st.positions("ana").to_vec();
    p_ana.sort();
    let mut p_ban: Vec<u32> = st.positions("ban").to_vec();
    p_ban.sort();
    println!(
        "{{\\"exit_code\\":0,\\"len\\":{},\\"has_band\\":{},\\"has_xyz\\":{},\\"ana_pos\\":{:?},\\"ban_pos\\":{:?}}}",
        st.len(), st.contains("band"), st.contains("xyz"), p_ana, p_ban
    );
}
''',
            'JSON object with keys: `exit_code` (int), `len` (int), `has_band` (bool), `has_xyz` (bool), `ana_pos` (sorted list of ints), `ban_pos` (sorted list of ints).',
        ),
        (
            "suffix_order_and_table",
            "Construct a SuffixTable over `mississippi` and extract the first 5 lexicographically sorted suffixes and raw table indices.",
            "mississippi",
            '''extern crate suffix;
use std::fs;
use suffix::SuffixTable;

fn main() {
    let text = fs::read_to_string("data/word.txt").unwrap();
    let st = SuffixTable::new(text.trim());
    let top5: Vec<&str> = (0..5).map(|i| st.suffix(i)).collect();
    let tbl: Vec<u32> = st.table().to_vec();
    let top5_json: Vec<String> = top5.iter().map(|s| format!("\\"{}\\"", s)).collect();
    println!(
        "{{\\"exit_code\\":0,\\"top5\\":[{}],\\"table\\":{:?}}}",
        top5_json.join(","), tbl
    );
}
''',
            'JSON object with keys: `exit_code` (int), `top5` (first 5 lexicographical suffixes), `table` (list of 11 suffix start byte indices).',
        ),
        (
            "lcp_longest_repeat",
            "Compute the LCP array via SuffixTable::lcp_lens() on data/dna.txt to find the longest repeated substring.",
            "ATGCGATGCGTTATGCG",
            '''extern crate suffix;
use std::fs;
use suffix::SuffixTable;

fn main() {
    let text = fs::read_to_string("data/dna.txt").unwrap();
    let st = SuffixTable::new(text.trim());
    let lcps = st.lcp_lens();
    let (best_idx, &best_len) = lcps.iter().enumerate().max_by_key(|&(_, l)| l).unwrap();
    let repeat = &st.suffix(best_idx)[..best_len as usize];
    println!(
        "{{\\"exit_code\\":0,\\"max_lcp\\":{},\\"longest_repeat\\":\\"{}\\",\\"lcp_sum\\":{}}}",
        best_len, repeat, lcps.iter().map(|&x| x as usize).sum::<usize>()
    );
}
''',
            'JSON object with keys: `exit_code` (int), `max_lcp` (int), `longest_repeat` (string), `lcp_sum` (int).',
        ),
        (
            "multi_query_count",
            "Search a log corpus in data/log.txt for multiple error codes and emit occurrence counts.",
            "ERR404 ok ERR500 ERR404 warn ERR500 ERR404",
            '''extern crate suffix;
use std::fs;
use suffix::SuffixTable;

fn main() {
    let text = fs::read_to_string("data/log.txt").unwrap();
    let st = SuffixTable::new(text.trim());
    let c404 = st.positions("ERR404").len();
    let c500 = st.positions("ERR500").len();
    let c200 = st.positions("ERR200").len();
    let any_warn = st.any_position("warn").unwrap();
    println!(
        "{{\\"exit_code\\":0,\\"err404\\":{},\\"err500\\":{},\\"err200\\":{},\\"warn_pos\\":{}}}",
        c404, c500, c200, any_warn
    );
}
''',
            'JSON object with keys: `exit_code` (int), `err404` (int), `err500` (int), `err200` (int), `warn_pos` (int).',
        ),
        (
            "naive_vs_sais_parity",
            "Verify SuffixTable::new and SuffixTable::new_naive produce identical suffix tables and query results on data/code.txt.",
            "abracadabra",
            '''extern crate suffix;
use std::fs;
use suffix::SuffixTable;

fn main() {
    let text = fs::read_to_string("data/code.txt").unwrap();
    let s = text.trim();
    let fast = SuffixTable::new(s);
    let naive = SuffixTable::new_naive(s);
    let mut abr: Vec<u32> = fast.positions("abra").to_vec();
    abr.sort();
    println!(
        "{{\\"exit_code\\":0,\\"tables_equal\\":{},\\"abra_pos\\":{:?},\\"is_empty\\":{}}}",
        fast.table() == naive.table(), abr, fast.is_empty()
    );
}
''',
            'JSON object with keys: `exit_code` (int), `tables_equal` (bool), `abra_pos` (sorted list of ints), `is_empty` (bool).',
        ),
    ]

    data_files = ["data/text.txt", "data/word.txt", "data/dna.txt", "data/log.txt", "data/code.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/main.rs"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-rust-exec-suffix-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "contains_inverted",
            "lib/table.rs",
            "pub fn contains(&self, query: &str) -> bool {\n        self.any_position(query).is_some()\n    }",
            "pub fn contains(&self, query: &str) -> bool {\n        self.any_position(query).is_none()\n    }",
            "SuffixTable::contains checked `is_none()` instead of `is_some()`.",
            '''extern crate suffix;
use suffix::SuffixTable;
fn main() {
    let st = SuffixTable::new("rustacean");
    assert!(st.contains("ace"), "expected contains(ace) == true");
    assert!(!st.contains("xyz"), "expected contains(xyz) == false");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "positions_empty_query",
            "lib/table.rs",
            "if text.is_empty()\n            || query.is_empty()",
            "if text.is_empty()",
            "SuffixTable::positions removed the `query.is_empty()` guard, returning all suffixes for an empty query instead of `&[]`.",
            '''extern crate suffix;
use suffix::SuffixTable;
fn main() {
    let st = SuffixTable::new("banana");
    assert_eq!(st.positions("").len(), 0, "empty query must return empty positions");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "positions_upper_bound",
            "lib/table.rs",
            "let end = start\n            + binary_search(&self.table[start..], |&sufi| {\n                !text[sufi as usize..].starts_with(query)\n            });",
            "let end = start\n            + binary_search(&self.table[start..], |&sufi| {\n                text[sufi as usize..].starts_with(query)\n            });",
            "SuffixTable::positions inverted `!starts_with(query)` when finding the upper bound, breaking range slicing.",
            '''extern crate suffix;
use suffix::SuffixTable;
fn main() {
    let st = SuffixTable::new("banana");
    let mut pos = st.positions("na").to_vec();
    pos.sort();
    assert_eq!(pos, vec![2, 4], "positions(na) mismatch");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "any_position_empty",
            "lib/table.rs",
            "pub fn any_position(&self, query: &str) -> Option<u32> {\n        let (text, query) = (self.text.as_bytes(), query.as_bytes());\n        if query.is_empty() {\n            return None;\n        }",
            "pub fn any_position(&self, query: &str) -> Option<u32> {\n        let (text, query) = (self.text.as_bytes(), query.as_bytes());\n        if !query.is_empty() && false {\n            return None;\n        }",
            "SuffixTable::any_position bypassed the empty-query guard, returning `Some(...)` instead of `None`.",
            '''extern crate suffix;
use suffix::SuffixTable;
fn main() {
    let st = SuffixTable::new("hello");
    assert_eq!(st.any_position(""), None, "empty query must return None");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "is_empty_guard",
            "lib/table.rs",
            "pub fn is_empty(&self) -> bool {\n        self.len() == 0\n    }",
            "pub fn is_empty(&self) -> bool {\n        self.len() != 0\n    }",
            "SuffixTable::is_empty checked `self.len() != 0` instead of `== 0`.",
            '''extern crate suffix;
use suffix::SuffixTable;
fn main() {
    assert!(SuffixTable::new("").is_empty());
    assert!(!SuffixTable::new("abc").is_empty());
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/main.rs"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-rust-bugfix-suffix-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/main.rs"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. johannhof/difference.rs (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_difference(split: str) -> list[dict[str, Any]]:
    repo = "johannhof/difference.rs"
    base_ws, oss_files = _load_crate(repo, [
        ("src/lib.rs", "lib/lib.rs"),
        ("src/lcs.rs", "lib/lcs.rs"),
        ("src/merge.rs", "lib/merge.rs"),
        ("src/display.rs", "lib/display.rs"),
    ])
    cfg = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "difference", "rust_lib_edition": "2015"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "word_changeset",
            "Compute word-level Changeset diff between two sentences loaded from data/docs.txt.",
            "the quick brown fox\nthe fast brown dog\n",
            '''extern crate difference;
use difference::{Changeset, Difference};
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/docs.txt").unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    let cs = Changeset::new(lines[0], lines[1], " ");
    let mut tags = Vec::new();
    for d in &cs.diffs {
        match d {
            Difference::Same(s) => tags.push(format!("\\"=:{}\\"", s)),
            Difference::Add(s) => tags.push(format!("\\"+:{}\\"", s)),
            Difference::Rem(s) => tags.push(format!("\\"-:{}\\"", s)),
        }
    }
    println!("{{\\"exit_code\\":0,\\"distance\\":{},\\"diffs\\":[{}]}}", cs.distance, tags.join(","));
}
''',
            'JSON object with keys: `exit_code` (int), `distance` (int), `diffs` (list of `"=:..."`, `"+:..."`, `"-:..."` strings).',
        ),
        (
            "char_level_diff",
            "Compute character-level diff (`split = \"\"`) between two strings and count Same/Add/Rem segments.",
            "kitten\nsitting\n",
            '''extern crate difference;
use difference::{Changeset, Difference};
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/pair.txt").unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    let cs = Changeset::new(lines[0], lines[1], "");
    let (mut same_n, mut add_n, mut rem_n) = (0, 0, 0);
    for d in &cs.diffs {
        match d {
            Difference::Same(s) => same_n += s.len(),
            Difference::Add(s) => add_n += s.len(),
            Difference::Rem(s) => rem_n += s.len(),
        }
    }
    println!("{{\\"exit_code\\":0,\\"distance\\":{},\\"same_chars\\":{},\\"add_chars\\":{},\\"rem_chars\\":{}}}", cs.distance, same_n, add_n, rem_n);
}
''',
            'JSON object with keys: `exit_code` (int), `distance` (int), `same_chars` (int), `add_chars` (int), `rem_chars` (int).',
        ),
        (
            "multiline_patch_reconstruct",
            "Diff two multi-line config files by newline, reconstruct the edited file from Same+Add blocks, and confirm exact match.",
            "host=localhost\nport=8080\ndebug=true\n---\nhost=localhost\nport=9090\ntls=on\n",
            '''extern crate difference;
use difference::{Changeset, Difference};
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/cfgs.txt").unwrap();
    let parts: Vec<&str> = raw.split("---\\n").collect();
    let a = parts[0].trim();
    let b = parts[1].trim();
    let cs = Changeset::new(a, b, "\\n");
    let mut rebuilt = Vec::new();
    for d in &cs.diffs {
        match d {
            Difference::Same(s) | Difference::Add(s) if !s.is_empty() => rebuilt.push(s.as_str()),
            _ => {}
        }
    }
    let joined = rebuilt.join("\\n");
    println!("{{\\"exit_code\\":0,\\"distance\\":{},\\"rebuilt_eq\\":{},\\"hunk_count\\":{}}}", cs.distance, joined == b, cs.diffs.len());
}
''',
            'JSON object with keys: `exit_code` (int), `distance` (int), `rebuilt_eq` (bool), `hunk_count` (int).',
        ),
        (
            "empty_and_identical",
            "Run Changeset across identical, empty-left, and empty-right edge cases.",
            "alpha beta",
            '''extern crate difference;
use difference::Changeset;
use std::fs;

fn main() {
    let s = fs::read_to_string("data/s.txt").unwrap();
    let s = s.trim();
    let d_same = Changeset::new(s, s, " ").distance;
    let d_from_empty = Changeset::new("", s, " ").distance;
    let d_to_empty = Changeset::new(s, "", " ").distance;
    println!("{{\\"exit_code\\":0,\\"same_dist\\":{},\\"from_empty\\":{},\\"to_empty\\":{}}}", d_same, d_from_empty, d_to_empty);
}
''',
            'JSON object with keys: `exit_code` (int), `same_dist` (int), `from_empty` (int), `to_empty` (int).',
        ),
        (
            "csv_token_diff",
            "Compute comma-delimited token Changeset between two sorted dependency lists.",
            "a,b,c,d,e\na,c,d,f,g\n",
            '''extern crate difference;
use difference::{Changeset, Difference};
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/deps.txt").unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    let cs = Changeset::new(lines[0], lines[1], ",");
    let mut added = Vec::new();
    let mut removed = Vec::new();
    for d in &cs.diffs {
        match d {
            Difference::Add(s) => added.push(format!("\\"{}\\"", s)),
            Difference::Rem(s) => removed.push(format!("\\"{}\\"", s)),
            _ => {}
        }
    }
    println!("{{\\"exit_code\\":0,\\"distance\\":{},\\"added\\":[{}],\\"removed\\":[{}]}}", cs.distance, added.join(","), removed.join(","));
}
''',
            'JSON object with keys: `exit_code` (int), `distance` (int), `added` (list of strings), `removed` (list of strings).',
        ),
    ]

    data_files = ["data/docs.txt", "data/pair.txt", "data/cfgs.txt", "data/s.txt", "data/deps.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/main.rs"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-rust-exec-difference-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "lcs_dp_min_instead_of_max",
            "lib/lcs.rs",
            "idx[i * M + j] = max(idx[i * M + j - 1], idx[(i - 1) * M + j]);",
            "idx[i * M + j] = std::cmp::min(idx[i * M + j - 1], idx[(i - 1) * M + j]);",
            "lcs DP transition used `min` instead of `max`, severely undercounting the longest common subsequence.",
            '''extern crate difference;
use difference::Changeset;
fn main() {
    let cs = Changeset::new(
        "The quick brown fox jumps over the lazy dog",
        "The quick brown dog leaps over the lazy cat",
        "",
    );
    assert_eq!(cs.distance, 16, "distance must be 16, got {}", cs.distance);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "lcs_dp_diagonal",
            "lib/lcs.rs",
            "idx[i * M + j] = idx[(i - 1) * M + j - 1] + 1;",
            "idx[i * M + j] = idx[(i - 1) * M + j - 1];",
            "lcs DP table forgot `+ 1` on character match when `i > 0 && j > 0`.",
            '''extern crate difference;
use difference::Changeset;
fn main() {
    let cs = Changeset::new("xabcdy", "zabcdw", "");
    assert_eq!(cs.distance, 4, "distance(xabcdy, zabcdw) must be 4, got {}", cs.distance);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "lcs_distance_formula",
            "lib/lcs.rs",
            "((N + M - 2 * lcs.len()) as i32, lcs.join(split))",
            "((N + M - lcs.len()) as i32, lcs.join(split))",
            "lcs computed edit distance as `N + M - lcs.len()` instead of `N + M - 2 * lcs.len()`.",
            '''extern crate difference;
use difference::Changeset;
fn main() {
    let cs = Changeset::new("xab", "xcd", "");
    assert_eq!(cs.distance, 4, "distance(xab, xcd) must be 4, got {}", cs.distance);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "merge_empty_orig",
            "lib/merge.rs",
            'if orig == "" {\n        l.next();\n    }',
            'if orig != "" && false {\n        l.next();\n    }',
            "merge skipped advancing `l` when `orig == \"\"`, emitting a spurious empty Rem diff.",
            '''extern crate difference;
use difference::{Changeset, Difference};
fn main() {
    let cs = Changeset::new("", "hello", " ");
    assert_eq!(cs.diffs, vec![Difference::Add("hello".to_string())], "got {:?}", cs.diffs);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "merge_empty_edit",
            "lib/merge.rs",
            'if edit == "" {\n        r.next();\n    }',
            'if edit != "" && false {\n        r.next();\n    }',
            "merge skipped advancing `r` when `edit == \"\"`, emitting a spurious empty Add diff.",
            '''extern crate difference;
use difference::{Changeset, Difference};
fn main() {
    let cs = Changeset::new("hello", "", " ");
    assert_eq!(cs.diffs, vec![Difference::Rem("hello".to_string())], "got {:?}", cs.diffs);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/main.rs"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-rust-bugfix-difference-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/main.rs"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. smol-rs/fastrand (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_fastrand(split: str) -> list[dict[str, Any]]:
    repo = "smol-rs/fastrand"
    base_ws, oss_files = _load_crate(repo, [("src/lib.rs", "lib/lib.rs"), ("src/global_rng.rs", "lib/global_rng.rs")])
    cfg = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "fastrand", "rust_lib_edition": "2018"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "seeded_sequence",
            "Seed fastrand::Rng::with_seed from data/seed.txt and emit deterministic u32, bool, and ranged u64 draws.",
            "42",
            '''extern crate fastrand;
use std::fs;

fn main() {
    let seed: u64 = fs::read_to_string("data/seed.txt").unwrap().trim().parse().unwrap();
    let mut rng = fastrand::Rng::with_seed(seed);
    let u32s: Vec<u32> = (0..4).map(|_| rng.u32(10..100)).collect();
    let bools: Vec<bool> = (0..5).map(|_| rng.bool()).collect();
    println!("{{\\"exit_code\\":0,\\"u32s\\":{:?},\\"bools\\":{:?}}}", u32s, bools);
}
''',
            'JSON object with keys: `exit_code` (int), `u32s` (list of 4 ints in `[10, 100)`), `bools` (list of 5 bools).',
        ),
        (
            "deterministic_shuffle",
            "Shuffle a sorted deck of integers using a seeded fastrand::Rng and verify clone parity.",
            "1337",
            '''extern crate fastrand;
use std::fs;

fn main() {
    let seed: u64 = fs::read_to_string("data/seed.txt").unwrap().trim().parse().unwrap();
    let mut r1 = fastrand::Rng::with_seed(seed);
    let mut r2 = r1.clone();
    let mut a = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let mut b = a.clone();
    r1.shuffle(&mut a);
    r2.shuffle(&mut b);
    println!("{{\\"exit_code\\":0,\\"shuffled\\":{:?},\\"clone_match\\":{}}}", a, a == b);
}
''',
            'JSON object with keys: `exit_code` (int), `shuffled` (list of 8 ints), `clone_match` (bool).',
        ),
        (
            "fork_and_fill_bytes",
            "Fork a seeded Rng, fill a 12-byte buffer, and output the byte array plus forked draw.",
            "2026",
            '''extern crate fastrand;
use std::fs;

fn main() {
    let seed: u64 = fs::read_to_string("data/seed.txt").unwrap().trim().parse().unwrap();
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut child = rng.fork();
    let mut buf = [0u8; 8];
    rng.fill(&mut buf);
    let cval = child.u16(0..1000);
    println!("{{\\"exit_code\\":0,\\"bytes\\":{:?},\\"child_u16\\":{}}}", buf.to_vec(), cval);
}
''',
            'JSON object with keys: `exit_code` (int), `bytes` (list of 8 ints 0..255), `child_u16` (int).',
        ),
        (
            "alphanumeric_token",
            "Generate a deterministic 10-character alphanumeric token and hex digits from a seeded Rng.",
            "9001",
            '''extern crate fastrand;
use std::fs;

fn main() {
    let seed: u64 = fs::read_to_string("data/seed.txt").unwrap().trim().parse().unwrap();
    let mut rng = fastrand::Rng::with_seed(seed);
    let tok: String = (0..10).map(|_| rng.alphanumeric()).collect();
    let hex: String = (0..6).map(|_| rng.digit(16)).collect();
    println!("{{\\"exit_code\\":0,\\"token\\":\\"{}\\",\\"hex\\":\\"{}\\"}}", tok, hex);
}
''',
            'JSON object with keys: `exit_code` (int), `token` (10-char string), `hex` (6-char lowercase hex string).',
        ),
        (
            "choice_and_reseed",
            "Sample elements from a list with Rng::choice, reseed to original seed, and verify exact repeatability.",
            "77",
            '''extern crate fastrand;
use std::fs;

fn main() {
    let seed: u64 = fs::read_to_string("data/seed.txt").unwrap().trim().parse().unwrap();
    let mut rng = fastrand::Rng::with_seed(seed);
    let items = ["go", "java", "rust", "ts", "cpp", "py"];
    let p1: Vec<&str> = (0..5).map(|_| *rng.choice(&items).unwrap()).collect();
    rng.seed(seed);
    let p2: Vec<&str> = (0..5).map(|_| *rng.choice(&items).unwrap()).collect();
    let p1_j: Vec<String> = p1.iter().map(|s| format!("\\"{}\\"", s)).collect();
    println!("{{\\"exit_code\\":0,\\"picks\\":[{}],\\"reseed_exact\\":{}}}", p1_j.join(","), p1 == p2);
}
''',
            'JSON object with keys: `exit_code` (int), `picks` (list of 5 language strings), `reseed_exact` (bool).',
        ),
    ]

    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws["data/seed.txt"] = data_txt
        ws["src/main.rs"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-rust-exec-fastrand-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "shuffle_skip_last",
            "lib/lib.rs",
            "for i in 1..slice.len() {\n            slice.swap(i, self.usize(..=i));\n        }",
            "for i in 1..slice.len() {\n            slice.swap(i, self.usize(..i));\n        }",
            "Rng::shuffle used exclusive `..i` instead of inclusive `..=i`, causing Sattolo's derangement (never fixing index i).",
            '''extern crate fastrand;
fn main() {
    let mut rng = fastrand::Rng::with_seed(1);
    let mut fixed_last = 0;
    for _ in 0..40 {
        let mut a = [0, 1, 2];
        rng.shuffle(&mut a);
        if a[2] == 2 { fixed_last += 1; }
    }
    assert!(fixed_last > 0, "shuffle must allow element 2 to stay at index 2");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "wyrand_state_update",
            "lib/lib.rs",
            "let s = self.0.wrapping_add(WY_CONST_0);\n        self.0 = s;",
            "let s = self.0.wrapping_add(WY_CONST_0);",
            "Rng::gen_u64 failed to persist `self.0 = s`, returning identical outputs on every call.",
            '''extern crate fastrand;
fn main() {
    let mut rng = fastrand::Rng::with_seed(99);
    let a = rng.u64(..);
    let b = rng.u64(..);
    assert_ne!(a, b, "consecutive u64 draws must advance state");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "bool_mod_always_zero",
            "lib/lib.rs",
            "pub fn bool(&mut self) -> bool {\n        self.u8(..) % 2 == 0\n    }",
            "pub fn bool(&mut self) -> bool {\n        self.u8(..) % 1 == 0\n    }",
            "Rng::bool computed `% 1 == 0` instead of `% 2 == 0`, always returning `true`.",
            '''extern crate fastrand;
fn main() {
    let mut rng = fastrand::Rng::with_seed(7);
    let falses = (0..32).filter(|_| !rng.bool()).count();
    assert!(falses > 0, "bool() must produce false values");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "seed_noop",
            "lib/lib.rs",
            "pub fn seed(&mut self, seed: u64) {\n        self.0 = seed;\n    }",
            "pub fn seed(&mut self, _seed: u64) {\n    }",
            "Rng::seed ignored the `seed` parameter and left internal state unchanged.",
            '''extern crate fastrand;
fn main() {
    let mut rng = fastrand::Rng::with_seed(123);
    let a = rng.u64(..);
    let _ = rng.u64(..);
    rng.seed(123);
    let b = rng.u64(..);
    assert_eq!(a, b, "re-seeding must reproduce first draw");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "get_seed_wrong",
            "lib/lib.rs",
            "pub fn get_seed(&self) -> u64 {\n        self.0\n    }",
            "pub fn get_seed(&self) -> u64 {\n        0\n    }",
            "Rng::get_seed returned constant `0` instead of `self.0`.",
            '''extern crate fastrand;
fn main() {
    let rng = fastrand::Rng::with_seed(0xCAFE_BABE);
    assert_eq!(rng.get_seed(), 0xCAFE_BABE);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/main.rs"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-rust-bugfix-fastrand-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/main.rs"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. rust-lang/rustc-hash (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_rustc_hash(split: str) -> list[dict[str, Any]]:
    repo = "rust-lang/rustc-hash"
    base_ws, oss_files = _load_crate(repo, [
        ("src/lib.rs", "lib/lib.rs"),
        ("src/random_state.rs", "lib/random_state.rs"),
        ("src/seeded_state.rs", "lib/seeded_state.rs"),
    ])
    cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "rustc_hash",
        "rust_lib_edition": "2021",
        "rust_lib_cfgs": ['feature="std"'],
    }
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "fxhashmap_word_freq",
            "Count word frequencies from data/words.txt using FxHashMap and output sorted (word, count) summaries.",
            "go rust go cpp rust go py rust",
            '''extern crate rustc_hash;
use rustc_hash::FxHashMap;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/words.txt").unwrap();
    let mut freq: FxHashMap<String, usize> = FxHashMap::default();
    for w in raw.split_whitespace() {
        *freq.entry(w.to_string()).or_insert(0) += 1;
    }
    let mut pairs: Vec<(String, usize)> = freq.into_iter().collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let keys: Vec<String> = pairs.iter().map(|(k, _)| format!("\\"{}\\"", k)).collect();
    let vals: Vec<usize> = pairs.iter().map(|(_, v)| *v).collect();
    println!("{{\\"exit_code\\":0,\\"keys\\":[{}],\\"counts\\":{:?}}}", keys.join(","), vals);
}
''',
            'JSON object with keys: `exit_code` (int), `keys` (sorted list of words), `counts` (matching list of ints).',
        ),
        (
            "fxhasher_deterministic_u64",
            "Hash integers and strings with FxHasher::default() and verify deterministic 64-bit hashes.",
            "alpha\nbeta\ngamma\n",
            '''extern crate rustc_hash;
use rustc_hash::FxHasher;
use std::fs;
use std::hash::{Hash, Hasher};

fn hash_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    s.hash(&mut h);
    h.finish()
}

fn main() {
    let raw = fs::read_to_string("data/toks.txt").unwrap();
    let hs: Vec<u64> = raw.lines().filter(|l| !l.is_empty()).map(hash_str).collect();
    let all_distinct = hs[0] != hs[1] && hs[1] != hs[2] && hs[0] != hs[2];
    let repeat_eq = hash_str("alpha") == hs[0];
    println!("{{\\"exit_code\\":0,\\"hashes\\":{:?},\\"all_distinct\\":{},\\"repeat_eq\\":{}}}", hs, all_distinct, repeat_eq);
}
''',
            'JSON object with keys: `exit_code` (int), `hashes` (list of 3 u64 ints), `all_distinct` (bool), `repeat_eq` (bool).',
        ),
        (
            "fxhashset_dedup_ops",
            "Build two FxHashSet<i32> instances from data/sets.txt and compute sorted intersection and difference.",
            "10,20,30,40,20\n20,40,60,80\n",
            '''extern crate rustc_hash;
use rustc_hash::FxHashSet;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/sets.txt").unwrap();
    let lines: Vec<&str> = raw.lines().collect();
    let a: FxHashSet<i32> = lines[0].split(',').map(|x| x.parse().unwrap()).collect();
    let b: FxHashSet<i32> = lines[1].split(',').map(|x| x.parse().unwrap()).collect();
    let mut inter: Vec<i32> = a.intersection(&b).copied().collect();
    inter.sort();
    let mut diff: Vec<i32> = a.difference(&b).copied().collect();
    diff.sort();
    println!("{{\\"exit_code\\":0,\\"a_len\\":{},\\"inter\\":{:?},\\"diff_ab\\":{:?}}}", a.len(), inter, diff);
}
''',
            'JSON object with keys: `exit_code` (int), `a_len` (int), `inter` (sorted list of ints), `diff_ab` (sorted list of ints).',
        ),
        (
            "seeded_state_isolation",
            "Compare hashes produced by FxSeededState::with_seed(1) vs FxSeededState::with_seed(2) on the same key.",
            "session_key_42",
            '''extern crate rustc_hash;
use rustc_hash::FxSeededState;
use std::fs;
use std::hash::BuildHasher;

fn main() {
    let key = fs::read_to_string("data/key.txt").unwrap();
    let k = key.trim();
    let s1 = FxSeededState::with_seed(1);
    let s2 = FxSeededState::with_seed(2);
    let h1 = s1.hash_one(k);
    let h2 = s2.hash_one(k);
    let h1_again = FxSeededState::with_seed(1).hash_one(k);
    println!("{{\\"exit_code\\":0,\\"h1\\":{},\\"h2\\":{},\\"diff_seeds_differ\\":{},\\"same_seed_eq\\":{}}}", h1, h2, h1 != h2, h1 == h1_again);
}
''',
            'JSON object with keys: `exit_code` (int), `h1` (u64 int), `h2` (u64 int), `diff_seeds_differ` (bool), `same_seed_eq` (bool).',
        ),
        (
            "fx_map_retain_and_remove",
            "Insert key-value records into FxHashMap, retain only values >= 50, remove one key, and sum remaining values.",
            "a=25\nb=50\nc=75\nd=100\n",
            '''extern crate rustc_hash;
use rustc_hash::FxHashMap;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/scores.txt").unwrap();
    let mut m: FxHashMap<String, i32> = FxHashMap::default();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        let mut it = ln.split('=');
        m.insert(it.next().unwrap().to_string(), it.next().unwrap().parse().unwrap());
    }
    m.retain(|_, v| *v >= 50);
    let removed = m.remove("c").unwrap();
    let mut keys: Vec<String> = m.keys().cloned().collect();
    keys.sort();
    let sum: i32 = m.values().sum();
    let k_json: Vec<String> = keys.iter().map(|s| format!("\\"{}\\"", s)).collect();
    println!("{{\\"exit_code\\":0,\\"removed_c\\":{},\\"remaining_keys\\":[{}],\\"sum\\":{}}}", removed, k_json.join(","), sum);
}
''',
            'JSON object with keys: `exit_code` (int), `removed_c` (int), `remaining_keys` (sorted list of strings), `sum` (int).',
        ),
    ]

    data_files = ["data/words.txt", "data/toks.txt", "data/sets.txt", "data/key.txt", "data/scores.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/main.rs"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-rust-exec-fxhash-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "add_to_hash_no_mul",
            "lib/lib.rs",
            "self.hash = self.hash.wrapping_add(i).wrapping_mul(K);",
            "self.hash = self.hash.wrapping_add(i);",
            "FxHasher::add_to_hash omitted `.wrapping_mul(K)`, causing trivial collisions on swapped/summed inputs.",
            '''extern crate rustc_hash;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
fn h(a: u64, b: u64) -> u64 {
    let mut x = FxHasher::default();
    a.hash(&mut x);
    b.hash(&mut x);
    x.finish()
}
fn main() {
    assert_ne!(h(1, 2), h(2, 1), "FxHasher must distinguish (1,2) from (2,1)");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "write_u32_ignored",
            "lib/lib.rs",
            "fn write_u32(&mut self, i: u32) {\n        self.add_to_hash(i as usize);\n    }",
            "fn write_u32(&mut self, _i: u32) {\n        self.add_to_hash(0);\n    }",
            "FxHasher::write_u32 hashed `0` instead of `i as usize`, collapsing all u32 keys to one hash.",
            '''extern crate rustc_hash;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
fn h32(v: u32) -> u64 {
    let mut x = FxHasher::default();
    v.hash(&mut x);
    x.finish()
}
fn main() {
    assert_ne!(h32(10), h32(20), "distinct u32 values must hash differently");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "write_u8_ignored",
            "lib/lib.rs",
            "fn write_u8(&mut self, i: u8) {\n        self.add_to_hash(i as usize);\n    }",
            "fn write_u8(&mut self, _i: u8) {\n        self.add_to_hash(0);\n    }",
            "FxHasher::write_u8 ignored its byte argument.",
            '''extern crate rustc_hash;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
fn h8(v: u8) -> u64 {
    let mut x = FxHasher::default();
    v.hash(&mut x);
    x.finish()
}
fn main() {
    assert_ne!(h8(1), h8(2), "distinct u8 values must hash differently");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "seeded_state_ignores_seed",
            "lib/seeded_state.rs",
            "pub const fn with_seed(seed: usize) -> FxSeededState {\n        Self { seed }\n    }",
            "pub const fn with_seed(_seed: usize) -> FxSeededState {\n        Self { seed: 0 }\n    }",
            "FxSeededState::with_seed hardcoded `seed: 0` instead of storing the passed `seed`.",
            '''extern crate rustc_hash;
use rustc_hash::FxSeededState;
use std::hash::BuildHasher;
fn main() {
    let h1 = FxSeededState::with_seed(11).hash_one("hello");
    let h2 = FxSeededState::with_seed(22).hash_one("hello");
    assert_ne!(h1, h2, "different seeds must produce different hashes");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "finish_returns_zero",
            "lib/lib.rs",
            "self.hash.rotate_left(ROTATE) as u64",
            "0u64",
            "FxHasher::finish returned constant `0` instead of the rotated hash state.",
            '''extern crate rustc_hash;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
fn main() {
    let mut x = FxHasher::default();
    "rustc".hash(&mut x);
    assert_ne!(x.finish(), 0, "finish() must return computed hash");
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/main.rs"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-rust-bugfix-fxhash-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/main.rs"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. rapidfuzz/strsim-rs (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_strsim(split: str) -> list[dict[str, Any]]:
    repo = "rapidfuzz/strsim-rs"
    base_ws, oss_files = _load_crate(repo, [("src/lib.rs", "lib/lib.rs")])
    cfg = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "strsim", "rust_lib_edition": "2015"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "edit_distances_suite",
            "Compute Levenshtein, OSA, and Damerau-Levenshtein distances on string pairs from data/pairs.txt.",
            "kitten,sitting\nca,abc\nab,ba\nbook,back\n",
            '''extern crate strsim;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/pairs.txt").unwrap();
    let mut lev = Vec::new();
    let mut osa = Vec::new();
    let mut dam = Vec::new();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        let p: Vec<&str> = ln.split(',').collect();
        lev.push(strsim::levenshtein(p[0], p[1]));
        osa.push(strsim::osa_distance(p[0], p[1]));
        dam.push(strsim::damerau_levenshtein(p[0], p[1]));
    }
    println!("{{\\"exit_code\\":0,\\"levenshtein\\":{:?},\\"osa\\":{:?},\\"damerau\\":{:?}}}", lev, osa, dam);
}
''',
            'JSON object with keys: `exit_code` (int), `levenshtein`, `osa`, `damerau` (each a list of 4 ints).',
        ),
        (
            "hamming_and_errors",
            "Compute Hamming distances and capture DifferentLengthArgs errors on pairs in data/ham.txt.",
            "karolin,kathrin\n1011101,1001001\nshort,longer\n",
            '''extern crate strsim;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/ham.txt").unwrap();
    let mut res = Vec::new();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        let p: Vec<&str> = ln.split(',').collect();
        match strsim::hamming(p[0], p[1]) {
            Ok(d) => res.push(d as i32),
            Err(_) => res.push(-1),
        }
    }
    println!("{{\\"exit_code\\":0,\\"hamming\\":{:?}}}", res);
}
''',
            'JSON object with keys: `exit_code` (int), `hamming` (list of 3 ints, `-1` on length mismatch).',
        ),
        (
            "jaro_winkler_scores",
            "Compute rounded milli-scores (score * 1000) for jaro and jaro_winkler across name pairs.",
            "martha,marhta\ndixon,dicksonx\njellyfish,smellyfish\n",
            '''extern crate strsim;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/names.txt").unwrap();
    let mut j = Vec::new();
    let mut jw = Vec::new();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        let p: Vec<&str> = ln.split(',').collect();
        j.push((strsim::jaro(p[0], p[1]) * 1000.0).round() as i64);
        jw.push((strsim::jaro_winkler(p[0], p[1]) * 1000.0).round() as i64);
    }
    println!("{{\\"exit_code\\":0,\\"jaro_milli\\":{:?},\\"jw_milli\\":{:?}}}", j, jw);
}
''',
            'JSON object with keys: `exit_code` (int), `jaro_milli` (list of 3 ints), `jw_milli` (list of 3 ints).',
        ),
        (
            "sorensen_dice_ranking",
            "Rank candidate phrases in data/cands.txt by Sorensen-Dice similarity against `night` and output rounded milli-scores.",
            "nacht\nknight\nlight\nnight\n",
            '''extern crate strsim;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/cands.txt").unwrap();
    let mut scores = Vec::new();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        scores.push((strsim::sorensen_dice("night", ln) * 1000.0).round() as i64);
    }
    println!("{{\\"exit_code\\":0,\\"dice_milli\\":{:?}}}", scores);
}
''',
            'JSON object with keys: `exit_code` (int), `dice_milli` (list of 4 ints).',
        ),
        (
            "normalized_metrics_rank",
            "Compute normalized_levenshtein and normalized_damerau_levenshtein (milli-rounded) for fuzzy CLI command matching.",
            "commit\ncomit\ncommti\ncheckout\n",
            '''extern crate strsim;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/cmds.txt").unwrap();
    let mut nl = Vec::new();
    let mut nd = Vec::new();
    for ln in raw.lines().filter(|l| !l.is_empty()) {
        nl.push((strsim::normalized_levenshtein("commit", ln) * 1000.0).round() as i64);
        nd.push((strsim::normalized_damerau_levenshtein("commit", ln) * 1000.0).round() as i64);
    }
    println!("{{\\"exit_code\\":0,\\"norm_lev\\":{:?},\\"norm_dam\\":{:?}}}", nl, nd);
}
''',
            'JSON object with keys: `exit_code` (int), `norm_lev` (list of 4 ints), `norm_dam` (list of 4 ints).',
        ),
    ]

    data_files = ["data/pairs.txt", "data/ham.txt", "data/names.txt", "data/cands.txt", "data/cmds.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/main.rs"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-rust-exec-strsim-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "hamming_invert_cmp",
            "lib/lib.rs",
            "if x != y {\n                    count += 1;\n                }",
            "if x == y {\n                    count += 1;\n                }",
            "generic_hamming counted equal characters (`x == y`) instead of differing characters (`x != y`).",
            '''extern crate strsim;
fn main() {
    assert_eq!(strsim::hamming("karolin", "kathrin"), Ok(3));
    assert_eq!(strsim::hamming("abc", "abc"), Ok(0));
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "norm_lev_empty",
            "lib/lib.rs",
            "pub fn normalized_levenshtein(a: &str, b: &str) -> f64 {\n    if a.is_empty() && b.is_empty() {\n        return 1.0;\n    }",
            "pub fn normalized_levenshtein(a: &str, b: &str) -> f64 {\n    if a.is_empty() && b.is_empty() {\n        return 0.0;\n    }",
            "normalized_levenshtein returned `0.0` instead of `1.0` for two empty strings.",
            '''extern crate strsim;
fn main() {
    assert!((strsim::normalized_levenshtein("", "") - 1.0).abs() < 1e-9);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "sorensen_short_len",
            "lib/lib.rs",
            "if a.len() < 2 || b.len() < 2 {\n        return 0.0;\n    }",
            "if a.len() < 2 || b.len() < 2 {\n        return 1.0;\n    }",
            "sorensen_dice returned `1.0` instead of `0.0` when distinct strings had length < 2.",
            '''extern crate strsim;
fn main() {
    assert!((strsim::sorensen_dice("a", "b") - 0.0).abs() < 1e-9);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "jaro_empty_pair",
            "lib/lib.rs",
            "if a_len == 0 && b_len == 0 {\n        return 1.0;\n    } else if a_len == 0 || b_len == 0 {\n        return 0.0;\n    }",
            "if a_len == 0 && b_len == 0 {\n        return 0.0;\n    } else if a_len == 0 || b_len == 0 {\n        return 1.0;\n    }",
            "generic_jaro swapped the `1.0` and `0.0` return values for empty-string cases.",
            '''extern crate strsim;
fn main() {
    assert!((strsim::jaro("", "") - 1.0).abs() < 1e-9);
    assert!((strsim::jaro("abc", "") - 0.0).abs() < 1e-9);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
        (
            "norm_lev_formula",
            "lib/lib.rs",
            "1.0 - (levenshtein(a, b) as f64) / (a.chars().count().max(b.chars().count()) as f64)",
            "(levenshtein(a, b) as f64) / (a.chars().count().max(b.chars().count()) as f64)",
            "normalized_levenshtein omitted `1.0 -`, returning normalized distance instead of similarity.",
            '''extern crate strsim;
fn main() {
    assert!((strsim::normalized_levenshtein("rust", "rust") - 1.0).abs() < 1e-9);
    assert!(strsim::normalized_levenshtein("kitten", "sitting") > 0.5);
    println!("WAVE30_ALL_TESTS_PASSED");
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/main.rs"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-rust-bugfix-strsim-{idx:02d}-{slug}",
                split=split,
                language="rust",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/main.rs"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New Rust Repos (1 Track A + 1 Track B each = 10 eval rows)
# ---------------------------------------------------------------------------

def _build_rust_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Eval 1: maciejhirsz/beef (5-file compact Cow crate)
    r1 = "maciejhirsz/beef"
    ws1, f1 = _load_crate(r1, [
        ("src/lib.rs", "lib/lib.rs"),
        ("src/generic.rs", "lib/generic.rs"),
        ("src/lean.rs", "lib/lean.rs"),
        ("src/traits.rs", "lib/traits.rs"),
        ("src/wide.rs", "lib/wide.rs"),
    ])
    cfg1 = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "beef", "rust_lib_edition": "2018"}
    ws1_a = dict(ws1)
    ws1_a["data/words.txt"] = "hello\nworld\n"
    ws1_a["src/main.rs"] = '''extern crate beef;
use beef::Cow;
use std::fs;

fn main() {
    let raw = fs::read_to_string("data/words.txt").unwrap();
    let parts: Vec<&str> = raw.lines().filter(|l| !l.is_empty()).collect();
    let b: Cow<str> = Cow::borrowed(parts[0]);
    let o: Cow<str> = Cow::owned(format!("{}-{}", parts[0], parts[1]));
    let lean_b: beef::lean::Cow<str> = beef::lean::Cow::borrowed(parts[1]);
    println!(
        "{{\\"exit_code\\":0,\\"b_borrowed\\":{},\\"o_owned\\":{},\\"combined\\":\\"{}\\",\\"lean_len\\":{},\\"wide_lt_std\\":{},\\"lean_lt_wide\\":{}}}",
        b.is_borrowed(),
        o.is_owned(),
        o.into_owned(),
        lean_b.len(),
        std::mem::size_of::<beef::Cow<str>>() < std::mem::size_of::<std::borrow::Cow<str>>(),
        std::mem::size_of::<beef::lean::Cow<str>>() < std::mem::size_of::<beef::Cow<str>>(),
    );
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-rust-exec-beef-01-compact-cow",
            split="eval",
            language="rust",
            oss_repo=r1,
            oss_files=f1,
            workspace_files=ws1_a,
            run_config=cfg1,
            schema_description='JSON object with keys: `exit_code` (int), `b_borrowed` (bool), `o_owned` (bool), `combined` (string), `lean_len` (int), `wide_lt_std` (bool), `lean_lt_wide` (bool).',
            scenario_summary="Exercise maciejhirsz/beef wide & lean Cow borrowed/owned states, into_owned, and memory layout sizes.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["src/main.rs"] = '''extern crate beef;
use beef::Cow;
fn main() {
    let b: Cow<str> = Cow::borrowed("static");
    let o: Cow<str> = Cow::owned(String::from("heap"));
    assert!(b.is_borrowed(), "borrowed Cow must report is_borrowed() == true");
    assert!(!o.is_borrowed(), "owned Cow must report is_borrowed() == false");
    assert_eq!(o.into_owned(), "heap");
    println!("WAVE30_ALL_TESTS_PASSED");
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-rust-bugfix-beef-01-is-borrowed",
            split="eval",
            language="rust",
            oss_repo=r1,
            oss_files=f1,
            clean_workspace_files=ws1_b,
            bug_file="lib/generic.rs",
            bug_old="pub fn is_borrowed(&self) -> bool {\n        self.capacity().is_none()\n    }",
            bug_new="pub fn is_borrowed(&self) -> bool {\n        self.capacity().is_some()\n    }",
            bug_description="Cow::is_borrowed returned `self.capacity().is_some()` instead of `is_none()`.",
            protected_files=["src/main.rs"],
            run_config=cfg1,
        )
    )

    # Eval 2: BurntSushi/utf8-ranges
    r2 = "BurntSushi/utf8-ranges"
    ws2, f2 = _load_crate(r2, [("src/lib.rs", "lib/lib.rs"), ("src/char_utf8.rs", "lib/char_utf8.rs")])
    cfg2 = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "utf8_ranges", "rust_lib_edition": "2018"}
    ws2_a = dict(ws2)
    ws2_a["data/range.txt"] = "0400 052F\n"
    ws2_a["src/main.rs"] = '''extern crate utf8_ranges;
use std::fs;
use utf8_ranges::Utf8Sequences;

fn main() {
    let raw = fs::read_to_string("data/range.txt").unwrap();
    let mut it = raw.split_whitespace();
    let s = char::from_u32(u32::from_str_radix(it.next().unwrap(), 16).unwrap()).unwrap();
    let e = char::from_u32(u32::from_str_radix(it.next().unwrap(), 16).unwrap()).unwrap();
    let seqs: Vec<_> = Utf8Sequences::new(s, e).collect();
    let lens: Vec<usize> = seqs.iter().map(|q| q.len()).collect();
    let m_cyr = seqs.iter().any(|q| q.matches("Д".as_bytes()));
    let m_asc = seqs.iter().any(|q| q.matches("A".as_bytes()));
    let reprs: Vec<String> = seqs.iter().map(|q| format!("\\"{:?}\\"", q)).collect();
    println!(
        "{{\\"exit_code\\":0,\\"seq_count\\":{},\\"lens\\":{:?},\\"matches_cyrillic\\":{},\\"matches_ascii\\":{},\\"seqs\\":[{}]}}",
        seqs.len(), lens, m_cyr, m_asc, reprs.join(",")
    );
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-rust-exec-utf8ranges-01-cyrillic",
            split="eval",
            language="rust",
            oss_repo=r2,
            oss_files=f2,
            workspace_files=ws2_a,
            run_config=cfg2,
            schema_description='JSON object with keys: `exit_code` (int), `seq_count` (int), `lens` (list of ints), `matches_cyrillic` (bool), `matches_ascii` (bool), `seqs` (list of formatted byte-range strings).',
            scenario_summary="Convert Unicode scalar range [0400..052F] to UTF-8 byte-range sequences with BurntSushi/utf8-ranges.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["src/main.rs"] = '''extern crate utf8_ranges;
use utf8_ranges::Utf8Sequences;
fn main() {
    let seqs: Vec<_> = Utf8Sequences::new('a', 'z').collect();
    assert!(seqs.iter().any(|q| q.matches(b"a")), "lower boundary 'a' must match");
    assert!(seqs.iter().any(|q| q.matches(b"z")), "upper boundary 'z' must match");
    assert!(!seqs.iter().any(|q| q.matches(b"A")), "'A' must not match");
    println!("WAVE30_ALL_TESTS_PASSED");
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-rust-bugfix-utf8ranges-01-inclusive-start",
            split="eval",
            language="rust",
            oss_repo=r2,
            oss_files=f2,
            clean_workspace_files=ws2_b,
            bug_file="lib/lib.rs",
            bug_old="pub fn matches(&self, b: u8) -> bool {\n        self.start <= b && b <= self.end\n    }",
            bug_new="pub fn matches(&self, b: u8) -> bool {\n        self.start < b && b <= self.end\n    }",
            bug_description="Utf8Range::matches used strict `<` instead of `<=` on `self.start`, excluding the lower boundary byte.",
            protected_files=["src/main.rs"],
            run_config=cfg2,
        )
    )

    # Eval 3: SimonSapin/rust-typed-arena
    r3 = "SimonSapin/rust-typed-arena"
    ws3, f3 = _load_crate(r3, [("src/lib.rs", "lib/lib.rs")])
    cfg3 = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "typed_arena", "rust_lib_edition": "2021"}
    ws3_a = dict(ws3)
    ws3_a["data/vals.txt"] = "10,20,30,40,50"
    ws3_a["src/main.rs"] = '''extern crate typed_arena;
use std::fs;
use typed_arena::Arena;

fn main() {
    let raw = fs::read_to_string("data/vals.txt").unwrap();
    let nums: Vec<i32> = raw.trim().split(',').map(|x| x.parse().unwrap()).collect();
    let arena = Arena::with_capacity(2);
    let first = arena.alloc(nums[0]);
    *first += 5;
    let slice = arena.alloc_extend(nums[1..].iter().copied());
    slice[0] *= 2;
    let len = arena.len();
    let vec = arena.into_vec();
    println!("{{\\"exit_code\\":0,\\"len\\":{},\\"values\\":{:?}}}", len, vec);
}
''',
    ws3_a["src/main.rs"] = ws3_a["src/main.rs"][0]
    rows.append(
        build_track_a_row(
            task_id="w30-rust-exec-typedarena-01-alloc",
            split="eval",
            language="rust",
            oss_repo=r3,
            oss_files=f3,
            workspace_files=ws3_a,
            run_config=cfg3,
            schema_description='JSON object with keys: `exit_code` (int), `len` (int), `values` (list of 5 ints).',
            scenario_summary="Allocate and mutate integers across chunk growth in typed_arena::Arena and consume with into_vec().",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["src/main.rs"] = '''extern crate typed_arena;
use typed_arena::Arena;
fn main() {
    let arena = Arena::with_capacity(2);
    for i in 0..7 { arena.alloc(i); }
    assert_eq!(arena.len(), 7, "arena.len() got {} want 7", arena.len());
    println!("WAVE30_ALL_TESTS_PASSED");
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-rust-bugfix-typedarena-01-len",
            split="eval",
            language="rust",
            oss_repo=r3,
            oss_files=f3,
            clean_workspace_files=ws3_b,
            bug_file="lib/lib.rs",
            bug_old="for vec in chunks.rest.iter() {\n            res += vec.len()\n        }\n\n        res + chunks.current.len()",
            bug_new="for vec in chunks.rest.iter() {\n            res += vec.len()\n        }\n\n        let _ = res;\n        chunks.current.len()",
            bug_description="Arena::len returned only `chunks.current.len()`, omitting previously filled chunks in `chunks.rest`.",
            protected_files=["src/main.rs"],
            run_config=cfg3,
        )
    )

    # Eval 4: seanmonstar/try-lock
    r4 = "seanmonstar/try-lock"
    ws4, f4 = _load_crate(r4, [("src/lib.rs", "lib/lib.rs")])
    cfg4 = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "try_lock", "rust_lib_edition": "2021"}
    ws4_a = dict(ws4)
    ws4_a["data/init.txt"] = "100"
    ws4_a["src/main.rs"] = '''extern crate try_lock;
use std::fs;
use try_lock::TryLock;

fn main() {
    let init: i32 = fs::read_to_string("data/init.txt").unwrap().trim().parse().unwrap();
    let lock = TryLock::new(init);
    let contended;
    {
        let mut g1 = lock.try_lock().unwrap();
        *g1 += 25;
        contended = lock.try_lock().is_none();
    }
    let reacquired;
    {
        let mut g2 = lock.try_lock().unwrap();
        reacquired = true;
        *g2 *= 2;
    }
    let final_val = lock.into_inner();
    println!("{{\\"exit_code\\":0,\\"contended\\":{},\\"reacquired\\":{},\\"final_val\\":{}}}", contended, reacquired, final_val);
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-rust-exec-trylock-01-contention",
            split="eval",
            language="rust",
            oss_repo=r4,
            oss_files=f4,
            workspace_files=ws4_a,
            run_config=cfg4,
            schema_description='JSON object with keys: `exit_code` (int), `contended` (bool), `reacquired` (bool), `final_val` (int).',
            scenario_summary="Acquire, contend, drop, reacquire, and consume a seanmonstar/try-lock TryLock<i32>.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["src/main.rs"] = '''extern crate try_lock;
use try_lock::TryLock;
fn main() {
    let lock = TryLock::new(10);
    let g = lock.try_lock().expect("first try_lock must succeed");
    assert!(lock.try_lock().is_none(), "second concurrent try_lock must return None");
    drop(g);
    assert!(lock.try_lock().is_some(), "try_lock after drop must succeed");
    println!("WAVE30_ALL_TESTS_PASSED");
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-rust-bugfix-trylock-01-swap",
            split="eval",
            language="rust",
            oss_repo=r4,
            oss_files=f4,
            clean_workspace_files=ws4_b,
            bug_file="lib/lib.rs",
            bug_old="if !self.is_locked.swap(true, lock_order) {",
            bug_new="if self.is_locked.swap(true, lock_order) {",
            bug_description="TryLock::try_lock_explicit_unchecked inverted the atomic swap result, failing on unlocked locks.",
            protected_files=["src/main.rs"],
            run_config=cfg4,
        )
    )

    # Eval 5: danreeves/path-clean
    r5 = "danreeves/path-clean"
    ws5, f5 = _load_crate(r5, [("src/lib.rs", "lib/lib.rs")])
    cfg5 = {"entry": "src/main.rs", "rust_edition": "2021", "rust_lib_entry": "lib/lib.rs", "rust_lib_name": "path_clean", "rust_lib_edition": "2018"}
    ws5_a = dict(ws5)
    ws5_a["data/paths.txt"] = "/a/b/../c/./d\n../../x/y/../z\n/../../root\na/b/..\n"
    ws5_a["src/main.rs"] = '''extern crate path_clean;
use path_clean::PathClean;
use std::fs;
use std::path::PathBuf;

fn main() {
    let raw = fs::read_to_string("data/paths.txt").unwrap();
    let cleaned: Vec<String> = raw
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| format!("\\"{}\\"", PathBuf::from(l).clean().to_string_lossy()))
        .collect();
    println!("{{\\"exit_code\\":0,\\"cleaned\\":[{}]}}", cleaned.join(","));
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-rust-exec-pathclean-01-normalize",
            split="eval",
            language="rust",
            oss_repo=r5,
            oss_files=f5,
            workspace_files=ws5_a,
            run_config=cfg5,
            schema_description='JSON object with keys: `exit_code` (int), `cleaned` (list of 4 normalized path strings).',
            scenario_summary="Lexically normalize rooted and relative paths with `.` and `..` segments using danreeves/path-clean.",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["src/main.rs"] = '''extern crate path_clean;
use path_clean::clean;
use std::path::PathBuf;
fn main() {
    assert_eq!(clean("/../../etc/hosts"), PathBuf::from("/etc/hosts"));
    assert_eq!(clean("a/b/../c"), PathBuf::from("a/c"));
    println!("WAVE30_ALL_TESTS_PASSED");
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-rust-bugfix-pathclean-01-root-parent",
            split="eval",
            language="rust",
            oss_repo=r5,
            oss_files=f5,
            clean_workspace_files=ws5_b,
            bug_file="lib/lib.rs",
            bug_old="Some(Component::RootDir) => (),",
            bug_new="Some(Component::RootDir) => { out.push(comp); }",
            bug_description="path_clean::clean pushed `..` onto a rooted path instead of discarding leading `/..`.",
            protected_files=["src/main.rs"],
            run_config=cfg5,
        )
    )

    return rows


def build_rust_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_suffix("train"))
    train.extend(_build_difference("train"))
    train.extend(_build_fastrand("train"))
    train.extend(_build_rustc_hash("train"))
    train.extend(_build_strsim("train"))
    eval_rows = _build_rust_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_rust_tasks()
    print(f"RUST built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
