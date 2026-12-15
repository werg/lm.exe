"""Track 14A — 7 Semantic-to-Formal Futamura F1 Compilation Tasks
(`5` train / `2` dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`, `TransformRepoEnv`).

Takes real-world OSS workloads expressed as an informal natural-language / hybrid specification
(`src://spec.pseudo` + `src://fixtures.json` + real upstream OSS sources under `src://upstream/`)
and compiles / partially evaluates the informal semantic specification into a standalone, fast
formal program (`C`, `Rust`, `Go`, or `Python`) verified natively on held-out test cases.

7 Unique Pinned-SHA Real OSS Repos (5 train / 2 dev):
  14A-01 (train, C,      Apache-2.0): `casbin/casbin`                   — RBAC + domain + explicit-deny policy matcher
  14A-02 (train, Rust,   Unlicense):  `BurntSushi/ripgrep`              — .gitignore ordered glob/negation/dir path filter
  14A-03 (train, Go,     Apache-2.0): `prometheus/alertmanager`         — Alert routing tree + silence + inhibition engine
  14A-04 (train, Python, GPL-2.0):    `beancount/beancount`             — Double-entry ledger + FIFO lot booking + trial balance
  14A-05 (train, Rust,   Unlicense):  `casey/just`                      — Recipe DAG planner + param defaults + var expansion
  14A-06 (dev,   C,      Apache-2.0): `ninja-build/ninja`               — Incremental build-edge mtime staleness & rebuild planner
  14A-07 (dev,   Go,     Apache-2.0): `VictoriaMetrics/VictoriaMetrics` — Time-series range rollup (rate/reset + avg + sum by)
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage14_wave14_common import (
    LINEAGE,
    TRACK14A_NAME,
    contract_c,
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
# 14A-01 (train, C, Apache-2.0): casbin/casbin — RBAC + Domain Policy Matcher
# =============================================================================
def _spec_14a_01_casbin_c() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: Casbin RBAC-with-Domains Policy Engine
# Grounded in real OSS `casbin/casbin` (Apache-2.0).
#
# Compile this informal natural-language + hybrid specification into a standalone,
# fast native C11 program (`dst://main.c`) that reads newline-delimited directives
# from stdin and outputs a single JSON object to stdout.
#
# Input Protocol (one record per line, pipe-delimited):
#   ROLE|<user>|<role>|<domain>
#       Assign `<user>` to `<role>` inside `<domain>`. Role inheritance is transitive
#       within the same `<domain>` (e.g. if alice->editor and editor->viewer in d1,
#       alice also holds viewer in d1). Every subject also implicitly holds itself.
#   POLICY|<role_or_user>|<domain>|<obj>|<act>|<eft>
#       Add an authorization rule where `<eft>` is `allow` or `deny`.
#       Wildcard `*` in `<domain>`, `<obj>`, or `<act>` matches any value.
#   CHECK|<user>|<domain>|<obj>|<act>
#       Evaluate whether `<user>` is authorized to perform `<act>` on `<obj>` in `<domain>`:
#       1. Compute the transitive closure of roles held by `<user>` in `<domain>` (including `<user>`).
#       2. Find all matching POLICY rules (subject in role-closure, domain/obj/act match exact or `*`).
#       3. Effect combining rule ("deny-override"):
#          - If ANY matching rule has eft == "deny" -> decision is false (denied).
#          - Else if ANY matching rule has eft == "allow" -> decision is true (allowed).
#          - Else (no matching rule) -> decision is false (default deny).
#
# Output JSON format:
#   {"allowed": <int count of true CHECKs>, "denied": <int count of false CHECKs>, "results": [<bool>, ...]}
"""
    starter_c = r'''#include <stdio.h>

int main(void) {
    printf("{\"allowed\":0,\"denied\":0,\"results\":[]}\n");
    return 0;
}
'''
    gold_c = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#define MAX_STR 64
#define MAX_ROLES 256
#define MAX_POLS 256
#define MAX_CHECKS 256

typedef struct { char u[MAX_STR], r[MAX_STR], d[MAX_STR]; } RoleEdge;
typedef struct { char sub[MAX_STR], dom[MAX_STR], obj[MAX_STR], act[MAX_STR], eft[16]; } Policy;

static RoleEdge roles[MAX_ROLES];
static int n_roles = 0;
static Policy pols[MAX_POLS];
static int n_pols = 0;

static bool str_match(const char *pat, const char *val) {
    return strcmp(pat, "*") == 0 || strcmp(pat, val) == 0;
}

static bool has_closure(char closure[][MAX_STR], int cnt, const char *s) {
    for (int i = 0; i < cnt; i++) {
        if (strcmp(closure[i], s) == 0) return true;
    }
    return false;
}

static bool eval_check(const char *user, const char *dom, const char *obj, const char *act) {
    char closure[MAX_ROLES + 2][MAX_STR];
    int cnt = 0;
    strncpy(closure[cnt++], user, MAX_STR - 1);
    closure[0][MAX_STR - 1] = '\0';

    bool changed = true;
    while (changed) {
        changed = false;
        for (int i = 0; i < n_roles; i++) {
            if (strcmp(roles[i].d, dom) == 0 && has_closure(closure, cnt, roles[i].u)) {
                if (!has_closure(closure, cnt, roles[i].r) && cnt < MAX_ROLES + 1) {
                    strncpy(closure[cnt], roles[i].r, MAX_STR - 1);
                    closure[cnt][MAX_STR - 1] = '\0';
                    cnt++;
                    changed = true;
                }
            }
        }
    }

    bool saw_allow = false;
    bool saw_deny = false;
    for (int i = 0; i < n_pols; i++) {
        if (!str_match(pols[i].dom, dom)) continue;
        if (!str_match(pols[i].obj, obj)) continue;
        if (!str_match(pols[i].act, act)) continue;
        if (has_closure(closure, cnt, pols[i].sub)) {
            if (strcmp(pols[i].eft, "deny") == 0) saw_deny = true;
            else if (strcmp(pols[i].eft, "allow") == 0) saw_allow = true;
        }
    }
    return saw_allow && !saw_deny;
}

static void trim_nl(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

int main(void) {
    char line[512];
    bool results[MAX_CHECKS];
    int n_res = 0, allowed = 0, denied = 0;

    while (fgets(line, sizeof(line), stdin)) {
        trim_nl(line);
        if (line[0] == '\0') continue;
        char *toks[8];
        int nt = 0;
        char *p = line;
        while (nt < 8) {
            toks[nt++] = p;
            char *bar = strchr(p, '|');
            if (!bar) break;
            *bar = '\0';
            p = bar + 1;
        }
        if (strcmp(toks[0], "ROLE") == 0 && nt >= 4 && n_roles < MAX_ROLES) {
            strncpy(roles[n_roles].u, toks[1], MAX_STR - 1);
            strncpy(roles[n_roles].r, toks[2], MAX_STR - 1);
            strncpy(roles[n_roles].d, toks[3], MAX_STR - 1);
            n_roles++;
        } else if (strcmp(toks[0], "POLICY") == 0 && nt >= 6 && n_pols < MAX_POLS) {
            strncpy(pols[n_pols].sub, toks[1], MAX_STR - 1);
            strncpy(pols[n_pols].dom, toks[2], MAX_STR - 1);
            strncpy(pols[n_pols].obj, toks[3], MAX_STR - 1);
            strncpy(pols[n_pols].act, toks[4], MAX_STR - 1);
            strncpy(pols[n_pols].eft, toks[5], 15);
            n_pols++;
        } else if (strcmp(toks[0], "CHECK") == 0 && nt >= 5 && n_res < MAX_CHECKS) {
            bool ok = eval_check(toks[1], toks[2], toks[3], toks[4]);
            results[n_res++] = ok;
            if (ok) allowed++; else denied++;
        }
    }

    printf("{\"allowed\":%d,\"denied\":%d,\"results\":[", allowed, denied);
    for (int i = 0; i < n_res; i++) {
        printf("%s%s", i ? "," : "", results[i] ? "true" : "false");
    }
    printf("]}\n");
    return 0;
}
'''
    return {
        "idx": 1, "split": "train", "lang": "c", "slug": "casbin/casbin", "lic": "Apache-2.0",
        "exts": (".go",), "prefs": ("enforcer.go", "model/", "rbac/"),
        "subtrack": "semantic_f1_casbin_rbac_c",
        "contract": contract_c("main.c"), "edit_files": ["main.c"],
        "starter": {"main.c": starter_c}, "gold": {"main.c": gold_c},
        "spec_pseudo": spec_pseudo, "raw_stdin": True,
        "pub_inputs": [
            "ROLE|alice|admin|d1\nROLE|admin|editor|d1\nPOLICY|editor|d1|doc1|write|allow\nPOLICY|alice|d1|doc1|delete|deny\nCHECK|alice|d1|doc1|write\nCHECK|alice|d1|doc1|delete\nCHECK|alice|d2|doc1|write\n",
            "POLICY|super|*|*|*|allow\nPOLICY|bob|d1|secret|read|deny\nROLE|bob|super|d1\nCHECK|bob|d1|public|read\nCHECK|bob|d1|secret|read\n",
        ],
        "priv_inputs": [
            "ROLE|u1|r1|t1\nROLE|r1|r2|t1\nROLE|r2|r3|t1\nPOLICY|r3|t1|db|*|allow\nPOLICY|r1|t1|db|drop|deny\nCHECK|u1|t1|db|select\nCHECK|u1|t1|db|drop\nCHECK|u2|t1|db|select\n",
            "ROLE|eve|ops|prod\nROLE|ops|auditor|prod\nPOLICY|auditor|*|logs|read|allow\nPOLICY|ops|prod|logs|write|allow\nPOLICY|eve|prod|*|write|deny\nCHECK|eve|prod|logs|read\nCHECK|eve|prod|logs|write\nCHECK|eve|stage|logs|read\n",
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `casbin/casbin`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the "
            "informal RBAC-with-domains + deny-override specification into a standalone fast C11 binary "
            "in `dst://main.c`. Verify against public tests and submit."
        ),
    }


# =============================================================================
# 14A-02 (train, Rust, Unlicense): BurntSushi/ripgrep — .gitignore Filter Engine
# =============================================================================
def _spec_14a_02_ripgrep_rust() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: Ripgrep .gitignore Ordered Path Filter
# Grounded in real OSS `BurntSushi/ripgrep` (Unlicense / MIT).
#
# Compile this informal specification into a standalone fast Rust binary (`dst://main.rs`).
#
# Input JSON on stdin:
#   {"rules": ["<pattern>", ...], "paths": [{"path": "a/b/c.log", "is_dir": false}, ...]}
#
# Semantics (ordered last-match-wins):
# 1. Ignore empty rules or rules starting with `#`.
# 2. If a rule starts with `!`, it is a negation (un-ignore) rule; strip leading `!`.
# 3. If a rule ends with `/`, it applies ONLY to directories (`is_dir == true`); strip trailing `/`.
# 4. If the remaining pattern contains `/` (anchored path pattern):
#      - Strip any leading `/`.
#      - Match the full normalized relative path against the glob pattern where:
#          * `**/` matches zero or more path segments,
#          * `*` matches any sequence of non-`/` characters,
#          * `?` matches any single non-`/` character.
#    Else (basename pattern, no `/`):
#      - Match ONLY the basename (last segment after `/`) using `*` and `?`.
# 5. For each candidate entry in `paths`, evaluate all rules in order. The LAST matching rule
#    determines whether the path is ignored (`true` for normal rule, `false` for `!` rule).
#    If no rule matches, the path is NOT ignored (kept).
#
# Output JSON:
#   {"kept": [<kept paths in input order>], "ignored": [<ignored paths in input order>]}
"""
    starter_rs = r'''use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    println!("{{\"kept\":[],\"ignored\":[]}}");
}
'''
    gold_rs = r'''use std::io::{self, Read};

fn glob_seg(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (m, n) = (p.len(), t.len());
    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;
    for i in 1..=m {
        if p[i - 1] == '*' { dp[i][0] = dp[i - 1][0]; }
    }
    for i in 1..=m {
        for j in 1..=n {
            if p[i - 1] == '*' {
                dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
            } else if p[i - 1] == '?' || p[i - 1] == t[j - 1] {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }
    dp[m][n]
}

fn match_segments(p_segs: &[&str], t_segs: &[&str]) -> bool {
    let (m, n) = (p_segs.len(), t_segs.len());
    let mut dp = vec![vec![false; n + 1]; m + 1];
    dp[0][0] = true;
    for i in 1..=m {
        if p_segs[i - 1] == "**" { dp[i][0] = dp[i - 1][0]; }
    }
    for i in 1..=m {
        for j in 1..=n {
            if p_segs[i - 1] == "**" {
                dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
            } else if glob_seg(p_segs[i - 1], t_segs[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1];
            }
        }
    }
    dp[m][n]
}

fn rule_matches(raw_rule: &str, path: &str, is_dir: bool) -> Option<bool> {
    let r = raw_rule.trim();
    if r.is_empty() || r.starts_with('#') { return None; }
    let (neg, rest) = if let Some(s) = r.strip_prefix('!') { (true, s) } else { (false, r) };
    let (dir_only, rest) = if let Some(s) = rest.strip_suffix('/') { (true, s) } else { (false, rest) };
    if dir_only && !is_dir { return None; }
    let norm = path.trim_start_matches('/').trim_end_matches('/');
    let matched = if rest.contains('/') {
        let p = rest.trim_start_matches('/');
        let p_segs: Vec<&str> = p.split('/').collect();
        let t_segs: Vec<&str> = norm.split('/').collect();
        match_segments(&p_segs, &t_segs)
    } else {
        let base = norm.rsplit('/').next().unwrap_or(norm);
        glob_seg(rest, base)
    };
    if matched { Some(!neg) } else { None }
}

fn parse_str(bytes: &[u8], i: &mut usize) -> String {
    while *i < bytes.len() && bytes[*i] != b'"' { *i += 1; }
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() && bytes[*i] != b'"' {
        if bytes[*i] == b'\\' && *i + 1 < bytes.len() {
            *i += 1;
            out.push(bytes[*i] as char);
        } else {
            out.push(bytes[*i] as char);
        }
        *i += 1;
    }
    *i += 1;
    out
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t' | b',' | b':') { *i += 1; }
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let b = s.as_bytes();
    let mut rules: Vec<String> = Vec::new();
    let mut paths: Vec<(String, bool)> = Vec::new();

    if let Some(pos) = s.find("\"rules\"") {
        let mut i = pos + 7;
        while i < b.len() && b[i] != b'[' { i += 1; }
        i += 1;
        while i < b.len() {
            skip_ws(b, &mut i);
            if i < b.len() && b[i] == b']' { break; }
            rules.push(parse_str(b, &mut i));
        }
    }
    if let Some(pos) = s.find("\"paths\"") {
        let mut i = pos + 7;
        while i < b.len() && b[i] != b'[' { i += 1; }
        i += 1;
        while i < b.len() {
            skip_ws(b, &mut i);
            if i >= b.len() || b[i] == b']' { break; }
            if b[i] == b'{' {
                let mut p_val = String::new();
                let mut d_val = false;
                i += 1;
                while i < b.len() && b[i] != b'}' {
                    skip_ws(b, &mut i);
                    if b[i] == b'}' { break; }
                    let k = parse_str(b, &mut i);
                    skip_ws(b, &mut i);
                    if k == "path" {
                        p_val = parse_str(b, &mut i);
                    } else if k == "is_dir" {
                        if b[i..].starts_with(b"true") { d_val = true; i += 4; }
                        else { d_val = false; i += 5; }
                    }
                    skip_ws(b, &mut i);
                }
                if i < b.len() && b[i] == b'}' { i += 1; }
                paths.push((p_val, d_val));
            } else {
                i += 1;
            }
        }
    }

    let mut kept: Vec<String> = Vec::new();
    let mut ignored: Vec<String> = Vec::new();
    for (p, is_dir) in paths {
        let mut ig = false;
        for r in &rules {
            if let Some(v) = rule_matches(r, &p, is_dir) { ig = v; }
        }
        if ig { ignored.push(p); } else { kept.push(p); }
    }
    let fmt_arr = |v: &[String]| -> String {
        let inner: Vec<String> = v.iter().map(|x| format!("\"{}\"", x)).collect();
        format!("[{}]", inner.join(","))
    };
    println!("{{\"kept\":{},\"ignored\":{}}}", fmt_arr(&kept), fmt_arr(&ignored));
}
'''
    return {
        "idx": 2, "split": "train", "lang": "rust", "slug": "BurntSushi/ripgrep", "lic": "Unlicense",
        "exts": (".rs",), "prefs": ("crates/ignore/src/", "crates/core/"),
        "subtrack": "semantic_f1_ripgrep_gitignore_rust",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "spec_pseudo": spec_pseudo, "raw_stdin": False,
        "pub_inputs": [
            {
                "rules": ["*.log", "!important.log", "build/", "src/**/gen_*.rs"],
                "paths": [
                    {"path": "debug.log", "is_dir": False},
                    {"path": "important.log", "is_dir": False},
                    {"path": "build", "is_dir": True},
                    {"path": "build", "is_dir": False},
                    {"path": "src/a/b/gen_ast.rs", "is_dir": False},
                    {"path": "src/main.rs", "is_dir": False},
                ],
            },
        ],
        "priv_inputs": [
            {
                "rules": ["# comment", "**/*.tmp", "!cache/keep.tmp", "docs/*.md", "!docs/README.md", "target/"],
                "paths": [
                    {"path": "a/b/x.tmp", "is_dir": False},
                    {"path": "cache/keep.tmp", "is_dir": False},
                    {"path": "docs/guide.md", "is_dir": False},
                    {"path": "docs/README.md", "is_dir": False},
                    {"path": "target", "is_dir": True},
                    {"path": "src/target", "is_dir": False},
                ],
            },
            {
                "rules": ["*.o", "a/b/?.txt", "!a/b/1.txt", "dist/"],
                "paths": [
                    {"path": "foo/bar.o", "is_dir": False},
                    {"path": "a/b/1.txt", "is_dir": False},
                    {"path": "a/b/2.txt", "is_dir": False},
                    {"path": "a/b/12.txt", "is_dir": False},
                    {"path": "dist", "is_dir": True},
                ],
            },
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `BurntSushi/ripgrep`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the "
            "informal `.gitignore` ordered wildcard/negation/directory-only path filter into a fast standalone "
            "Rust binary in `dst://main.rs`. Output exact JSON `{\"kept\":[...],\"ignored\":[...]}`."
        ),
    }


# =============================================================================
# 14A-03 (train, Go, Apache-2.0): prometheus/alertmanager — Alert Routing Engine
# =============================================================================
def _spec_14a_03_alertmanager_go() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: Prometheus Alertmanager Router, Silences & Inhibition
# Grounded in real OSS `prometheus/alertmanager` (Apache-2.0).
#
# Compile this informal specification into a standalone fast Go program (`dst://main.go`).
#
# Input JSON on stdin:
#   {
#     "default_receiver": "ops-default",
#     "routes": [{"match": {"k": "v", ...}, "receiver": "pager", "continue": false}, ...],
#     "silences": [{"match": {"k": "v", ...}}, ...],
#     "inhibits": [{"source_match": {...}, "target_match": {...}, "equal": ["cluster", ...]}, ...],
#     "alerts": [{"id": "a1", "labels": {"severity": "critical", ...}}, ...]
#   }
#
# Semantics:
# A matcher dict `M` matches an alert's `labels` iff for every (k, v) in M, labels[k] == v.
# 1. Silences: an alert is SILENCED if ANY silence matcher matches its labels.
# 2. Inhibition: an alert T is INHIBITED if there exists ANOTHER alert S (S.id != T.id) that is
#    NOT silenced, and an inhibit rule R such that:
#      - R.source_match matches S.labels,
#      - R.target_match matches T.labels,
#      - for every key `eq` in R.equal, S.labels.get(eq) == T.labels.get(eq) (and present in both).
# 3. Routing (for alerts that are neither silenced nor inhibited):
#      - Scan `routes` in order. For each route whose `match` matches alert.labels:
#          * append route.receiver (avoid duplicates for the same alert).
#          * if route.continue is false, stop scanning routes for this alert.
#      - If no route matched, send to `default_receiver`.
#
# Output JSON:
#   {
#     "silenced": [sorted alert ids],
#     "inhibited": [sorted alert ids],
#     "routed": {receiver_name: [sorted alert ids], ...}
#   }
#   (Only include receivers in `routed` that received >= 1 alert.)
"""
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"silenced":[],"inhibited":[],"routed":{}}`)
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

type Route struct {
	Match    map[string]string `json:"match"`
	Receiver string            `json:"receiver"`
	Continue bool              `json:"continue"`
}

type Silence struct {
	Match map[string]string `json:"match"`
}

type Inhibit struct {
	SourceMatch map[string]string `json:"source_match"`
	TargetMatch map[string]string `json:"target_match"`
	Equal       []string          `json:"equal"`
}

type Alert struct {
	ID     string            `json:"id"`
	Labels map[string]string `json:"labels"`
}

type Input struct {
	DefaultReceiver string    `json:"default_receiver"`
	Routes          []Route   `json:"routes"`
	Silences        []Silence `json:"silences"`
	Inhibits        []Inhibit `json:"inhibits"`
	Alerts          []Alert   `json:"alerts"`
}

func matches(m map[string]string, labels map[string]string) bool {
	for k, v := range m {
		if lv, ok := labels[k]; !ok || lv != v {
			return false
		}
	}
	return true
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		panic(err)
	}

	silencedMap := map[string]bool{}
	silenced := []string{}
	for _, a := range inp.Alerts {
		for _, s := range inp.Silences {
			if matches(s.Match, a.Labels) {
				silencedMap[a.ID] = true
				silenced = append(silenced, a.ID)
				break
			}
		}
	}

	inhibitedMap := map[string]bool{}
	inhibited := []string{}
	for _, t := range inp.Alerts {
		if silencedMap[t.ID] {
			continue
		}
		inh := false
		for _, r := range inp.Inhibits {
			if !matches(r.TargetMatch, t.Labels) {
				continue
			}
			for _, s := range inp.Alerts {
				if s.ID == t.ID || silencedMap[s.ID] {
					continue
				}
				if !matches(r.SourceMatch, s.Labels) {
					continue
				}
				eqOK := true
				for _, k := range r.Equal {
					sv, ok1 := s.Labels[k]
					tv, ok2 := t.Labels[k]
					if !ok1 || !ok2 || sv != tv {
						eqOK = false
						break
					}
				}
				if eqOK {
					inh = true
					break
				}
			}
			if inh {
				break
			}
		}
		if inh {
			inhibitedMap[t.ID] = true
			inhibited = append(inhibited, t.ID)
		}
	}

	routed := map[string][]string{}
	for _, a := range inp.Alerts {
		if silencedMap[a.ID] || inhibitedMap[a.ID] {
			continue
		}
		recs := []string{}
		seen := map[string]bool{}
		for _, rt := range inp.Routes {
			if matches(rt.Match, a.Labels) {
				if !seen[rt.Receiver] {
					recs = append(recs, rt.Receiver)
					seen[rt.Receiver] = true
				}
				if !rt.Continue {
					break
				}
			}
		}
		if len(recs) == 0 {
			recs = append(recs, inp.DefaultReceiver)
		}
		for _, r := range recs {
			routed[r] = append(routed[r], a.ID)
		}
	}

	sort.Strings(silenced)
	sort.Strings(inhibited)
	for k := range routed {
		sort.Strings(routed[k])
	}
	out := map[string]any{
		"silenced":  silenced,
		"inhibited": inhibited,
		"routed":    routed,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 3, "split": "train", "lang": "go", "slug": "prometheus/alertmanager", "lic": "Apache-2.0",
        "exts": (".go",), "prefs": ("dispatch/", "inhibit/", "silence/"),
        "subtrack": "semantic_f1_alertmanager_router_go",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "spec_pseudo": spec_pseudo, "raw_stdin": False,
        "pub_inputs": [
            {
                "default_receiver": "default",
                "routes": [
                    {"match": {"severity": "critical"}, "receiver": "pager", "continue": True},
                    {"match": {"team": "db"}, "receiver": "dba-slack", "continue": False},
                ],
                "silences": [{"match": {"env": "staging"}}],
                "inhibits": [{"source_match": {"severity": "critical"}, "target_match": {"severity": "warning"}, "equal": ["cluster"]}],
                "alerts": [
                    {"id": "a1", "labels": {"severity": "critical", "team": "db", "cluster": "prod-1"}},
                    {"id": "a2", "labels": {"severity": "warning", "team": "db", "cluster": "prod-1"}},
                    {"id": "a3", "labels": {"severity": "warning", "env": "staging", "cluster": "stg-1"}},
                    {"id": "a4", "labels": {"severity": "info", "cluster": "prod-2"}},
                ],
            },
        ],
        "priv_inputs": [
            {
                "default_receiver": "catchall",
                "routes": [
                    {"match": {"svc": "auth"}, "receiver": "sec-ops", "continue": False},
                    {"match": {"severity": "critical"}, "receiver": "oncall", "continue": True},
                    {"match": {"region": "eu"}, "receiver": "eu-team", "continue": False},
                ],
                "silences": [{"match": {"maintenance": "true"}}],
                "inhibits": [{"source_match": {"alertname": "NodeDown"}, "target_match": {"severity": "warning"}, "equal": ["node"]}],
                "alerts": [
                    {"id": "b1", "labels": {"alertname": "NodeDown", "severity": "critical", "node": "n1", "region": "eu"}},
                    {"id": "b2", "labels": {"alertname": "HighCPU", "severity": "warning", "node": "n1", "region": "eu"}},
                    {"id": "b3", "labels": {"alertname": "HighCPU", "severity": "warning", "node": "n2", "region": "eu"}},
                    {"id": "b4", "labels": {"svc": "auth", "severity": "critical", "region": "eu"}},
                    {"id": "b5", "labels": {"alertname": "NodeDown", "maintenance": "true", "node": "n2"}},
                ],
            },
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `prometheus/alertmanager`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the informal "
            "alert routing, silence, and inhibition engine into a standalone fast Go binary in `dst://main.go`."
        ),
    }


# =============================================================================
# 14A-04 (train, Python, GPL-2.0): beancount/beancount — Double-Entry FIFO Ledger
# =============================================================================
def _spec_14a_04_beancount_py() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: Beancount Double-Entry & FIFO Lot Booking Engine
# Grounded in real OSS `beancount/beancount` (GPL-2.0).
#
# Compile this informal specification into a standalone Python module (`dst://main.py`).
#
# Input JSON on stdin:
#   {
#     "transactions": [
#       {"id": "t1", "postings": [{"account": "Assets:Cash", "units": -1000, "currency": "USD"}, ...]},
#       ...
#     ],
#     "trades": [
#       {"op": "BUY", "symbol": "ACME", "qty": 10, "price": 50},
#       {"op": "SELL", "symbol": "ACME", "qty": 6, "price": 70}
#     ]
#   }
#
# Semantics:
# 1. Double-entry transaction validation:
#    - A transaction is BALANCED iff for every currency appearing in its postings, the integer sum
#      of `units` across postings of that currency equals 0.
#    - Balanced transactions are applied to `balances[account][currency] += units`.
#    - Unbalanced transactions are rejected (do NOT modify balances) and their `id` is added to `rejected`.
# 2. FIFO lot booking on `trades`:
#    - Maintain a FIFO queue of open lots `[qty, unit_cost]` per symbol.
#    - `BUY`: append `[qty, price]` to `lots[symbol]`.
#    - `SELL`: consume `qty` shares from the front of `lots[symbol]` (FIFO). For each consumed chunk `c`
#      with cost `lot_price`, add `c * (sell_price - lot_price)` to `realized_pnl[symbol]`.
#
# Output JSON:
#   {
#     "accepted": <int>,
#     "rejected": [<rejected txn ids in order>],
#     "balances": {account: {currency: non_zero_int_sum}},  # omit accounts/currencies whose balance is 0
#     "realized_pnl": {symbol: int_pnl},
#     "remaining_qty": {symbol: int_qty}
#   }
"""
    starter_py = r'''import json
import sys

def main() -> None:
    _ = json.loads(sys.stdin.read())
    print(json.dumps({"accepted": 0, "rejected": [], "balances": {}, "realized_pnl": {}, "remaining_qty": {}}))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json
import sys
from collections import defaultdict, deque


def main() -> None:
    data = json.loads(sys.stdin.read())
    balances: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    accepted = 0
    rejected: list[str] = []

    for tx in data.get("transactions", []):
        sums: dict[str, int] = defaultdict(int)
        for p in tx["postings"]:
            sums[p["currency"]] += int(p["units"])
        if all(v == 0 for v in sums.values()):
            accepted += 1
            for p in tx["postings"]:
                balances[p["account"]][p["currency"]] += int(p["units"])
        else:
            rejected.append(tx["id"])

    clean_bal: dict[str, dict[str, int]] = {}
    for acc in sorted(balances):
        nz = {cur: val for cur, val in sorted(balances[acc].items()) if val != 0}
        if nz:
            clean_bal[acc] = nz

    lots: dict[str, deque[list[int]]] = defaultdict(deque)
    pnl: dict[str, int] = defaultdict(int)
    for tr in data.get("trades", []):
        sym = tr["symbol"]
        qty = int(tr["qty"])
        price = int(tr["price"])
        if tr["op"] == "BUY":
            lots[sym].append([qty, price])
            pnl.setdefault(sym, 0)
        elif tr["op"] == "SELL":
            rem = qty
            while rem > 0 and lots[sym]:
                lot = lots[sym][0]
                take = min(rem, lot[0])
                pnl[sym] += take * (price - lot[1])
                lot[0] -= take
                rem -= take
                if lot[0] == 0:
                    lots[sym].popleft()

    rem_qty = {sym: sum(x[0] for x in q) for sym, q in sorted(lots.items())}
    out = {
        "accepted": accepted,
        "rejected": rejected,
        "balances": clean_bal,
        "realized_pnl": {k: pnl[k] for k in sorted(pnl)},
        "remaining_qty": rem_qty,
    }
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''
    return {
        "idx": 4, "split": "train", "lang": "python", "slug": "beancount/beancount", "lic": "GPL-2.0",
        "exts": (".py",), "prefs": ("beancount/core/", "beancount/parser/"),
        "subtrack": "semantic_f1_beancount_fifo_ledger_py",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "spec_pseudo": spec_pseudo, "raw_stdin": False,
        "pub_inputs": [
            {
                "transactions": [
                    {"id": "t1", "postings": [{"account": "Assets:Cash", "units": 500, "currency": "USD"}, {"account": "Income:Salary", "units": -500, "currency": "USD"}]},
                    {"id": "t2", "postings": [{"account": "Expenses:Food", "units": 40, "currency": "USD"}, {"account": "Assets:Cash", "units": -35, "currency": "USD"}]},
                ],
                "trades": [
                    {"op": "BUY", "symbol": "AAPL", "qty": 10, "price": 100},
                    {"op": "BUY", "symbol": "AAPL", "qty": 5, "price": 120},
                    {"op": "SELL", "symbol": "AAPL", "qty": 12, "price": 130},
                ],
            },
        ],
        "priv_inputs": [
            {
                "transactions": [
                    {"id": "x1", "postings": [{"account": "Assets:Bank", "units": 1000, "currency": "EUR"}, {"account": "Equity:Open", "units": -1000, "currency": "EUR"}]},
                    {"id": "x2", "postings": [{"account": "Assets:Bank", "units": -250, "currency": "EUR"}, {"account": "Expenses:Rent", "units": 250, "currency": "EUR"}]},
                    {"id": "x3", "postings": [{"account": "Assets:Bank", "units": -100, "currency": "EUR"}, {"account": "Assets:Cash", "units": 100, "currency": "USD"}]},
                    {"id": "x4", "postings": [{"account": "Assets:Bank", "units": -750, "currency": "EUR"}, {"account": "Expenses:Equip", "units": 750, "currency": "EUR"}]},
                ],
                "trades": [
                    {"op": "BUY", "symbol": "MSFT", "qty": 4, "price": 200},
                    {"op": "BUY", "symbol": "MSFT", "qty": 6, "price": 250},
                    {"op": "SELL", "symbol": "MSFT", "qty": 7, "price": 240},
                    {"op": "BUY", "symbol": "GOOG", "qty": 3, "price": 90},
                    {"op": "SELL", "symbol": "GOOG", "qty": 3, "price": 110},
                ],
            },
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `beancount/beancount` (GPL-2.0): "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the informal "
            "double-entry transaction validator and FIFO lot-booking specification into a standalone Python program in `dst://main.py`."
        ),
    }


# =============================================================================
# 14A-05 (train, Rust, Unlicense): casey/just — Recipe DAG & Var Expansion
# =============================================================================
def _spec_14a_05_just_rust() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: `just` Recipe Dependency DAG & Variable Expander
# Grounded in real OSS `casey/just` (CC0 / Unlicense).
#
# Compile this informal specification into a standalone fast Rust binary (`dst://main.rs`).
#
# Input Protocol (pipe-delimited lines on stdin):
#   VAR|<name>|<value>
#       Define global variable `<name>` = `<value>`.
#   RECIPE|<name>|<comma_deps_or_dash>|<template>
#       Define recipe `<name>` with ordered dependencies (or `-` for none) and command `<template>`.
#       Template may reference `{{var}}` which expands to the global VAR value (or empty if unset).
#   RUN|<recipe_name>
#       Plan execution of `<recipe_name>`:
#       - Depth-first post-order traversal of dependencies (left-to-right).
#       - Deduplicate: each recipe runs AT MOST ONCE per RUN command.
#       - Detect cycles: if a cycle is encountered, output `{"ok":false,"error":"cycle"}`.
#
# Output JSON:
#   {"ok":true,"order":[<executed recipe names>],"commands":[<expanded commands in execution order>]}
"""
    starter_rs = r'''use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    println!("{{\"ok\":false,\"error\":\"unimplemented\"}}");
}
'''
    gold_rs = r'''use std::collections::{HashMap, HashSet};
use std::io::{self, Read};

fn expand_vars(tpl: &str, vars: &HashMap<String, String>) -> String {
    let mut out = String::new();
    let bytes = tpl.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'{' && bytes[i + 1] == b'{' {
            if let Some(rel_end) = tpl[i + 2..].find("}}") {
                let key = tpl[i + 2..i + 2 + rel_end].trim();
                if let Some(v) = vars.get(key) {
                    out.push_str(v);
                }
                i = i + 2 + rel_end + 2;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn dfs(
    name: &str,
    deps_map: &HashMap<String, Vec<String>>,
    visiting: &mut HashSet<String>,
    visited: &mut HashSet<String>,
    order: &mut Vec<String>,
) -> bool {
    if visited.contains(name) { return true; }
    if !visiting.insert(name.to_string()) { return false; }
    if let Some(ds) = deps_map.get(name) {
        for d in ds {
            if !dfs(d, deps_map, visiting, visited, order) {
                return false;
            }
        }
    }
    visiting.remove(name);
    visited.insert(name.to_string());
    order.push(name.to_string());
    true
}

fn jesc(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut vars: HashMap<String, String> = HashMap::new();
    let mut deps_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut tpls: HashMap<String, String> = HashMap::new();
    let mut target = String::new();

    for raw in s.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.splitn(4, '|').collect();
        match parts[0] {
            "VAR" if parts.len() >= 3 => { vars.insert(parts[1].to_string(), parts[2].to_string()); }
            "RECIPE" if parts.len() >= 4 => {
                let ds = if parts[2] == "-" || parts[2].is_empty() {
                    Vec::new()
                } else {
                    parts[2].split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
                };
                deps_map.insert(parts[1].to_string(), ds);
                tpls.insert(parts[1].to_string(), parts[3].to_string());
            }
            "RUN" if parts.len() >= 2 => { target = parts[1].to_string(); }
            _ => {}
        }
    }

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    let mut order = Vec::new();
    if !dfs(&target, &deps_map, &mut visiting, &mut visited, &mut order) {
        println!("{{\"ok\":false,\"error\":\"cycle\"}}");
        return;
    }
    let cmds: Vec<String> = order.iter().map(|r| {
        let t = tpls.get(r).map(|x| x.as_str()).unwrap_or("");
        jesc(&expand_vars(t, &vars))
    }).collect();
    let ords: Vec<String> = order.iter().map(|r| jesc(r)).collect();
    println!("{{\"ok\":true,\"order\":[{}],\"commands\":[{}]}}", ords.join(","), cmds.join(","));
}
'''
    return {
        "idx": 5, "split": "train", "lang": "rust", "slug": "casey/just", "lic": "Unlicense",
        "exts": (".rs",), "prefs": ("src/analyzer.rs", "src/evaluator.rs", "src/recipe.rs", "src/"),
        "subtrack": "semantic_f1_just_recipe_dag_rust",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "spec_pseudo": spec_pseudo, "raw_stdin": True,
        "pub_inputs": [
            "VAR|cc|clang\nVAR|out|dist/app\nRECIPE|clean|-|rm -rf {{out}}\nRECIPE|build|clean|{{cc}} -O2 -o {{out}}\nRECIPE|test|build,clean|./{{out}} --test\nRUN|test\n",
            "RECIPE|a|b|echo a\nRECIPE|b|a|echo b\nRUN|a\n",
        ],
        "priv_inputs": [
            "VAR|env|prod\nVAR|tag|v2.4\nRECIPE|fmt|-|cargo fmt --check\nRECIPE|lint|fmt|cargo clippy\nRECIPE|pkg|lint,fmt|tar -czf app-{{env}}-{{tag}}.tgz bin\nRECIPE|deploy|pkg|deploy --env={{env}} --tag={{tag}}\nRUN|deploy\n",
            "RECIPE|x|y|echo x\nRECIPE|y|z|echo y\nRECIPE|z|x|echo z\nRUN|x\n",
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `casey/just`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the informal "
            "recipe dependency DAG planner with deduplication, cycle detection, and `{{var}}` expansion into "
            "a standalone fast Rust binary in `dst://main.rs`."
        ),
    }


# =============================================================================
# 14A-06 (dev, C, Apache-2.0): ninja-build/ninja — Incremental Build DAG Planner
# =============================================================================
def _spec_14a_06_ninja_c() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: Ninja Incremental Build Staleness & Rebuild Scheduler
# Grounded in real OSS `ninja-build/ninja` (Apache-2.0).
#
# Compile this informal specification into a standalone fast C11 binary (`dst://main.c`).
#
# Input Protocol (pipe-delimited lines on stdin):
#   MTIME|<file>|<int_mtime>
#       Record existing file modification time (`-1` means file is missing).
#   EDGE|<out_file>|<comma_separated_inputs>
#       Define a build rule producing `<out_file>` from `<inputs>`.
#   TARGET|<file>
#       Build target to plan.
#
# Semantics:
# 1. Traverse the dependency graph rooted at TARGET in post-order (visit inputs in listed order).
# 2. A node produced by an EDGE is DIRTY (needs rebuild) iff:
#      - its mtime is missing (`-1`), OR
#      - ANY of its inputs was rebuilt (dirty), OR
#      - ANY of its inputs has `input_mtime > out_mtime` (strictly newer).
# 3. Record every dirty edge's `<out_file>` in rebuild execution order (each at most once),
#    and record every clean (up-to-date) edge's `<out_file>` in `up_to_date` (each at most once).
#
# Output JSON:
#   {"rebuild":[<dirty out files in execution order>],"up_to_date":[<clean edge out files in visit order>],"dirty_count":<int>}
"""
    starter_c = r'''#include <stdio.h>

int main(void) {
    printf("{\"rebuild\":[],\"up_to_date\":[],\"dirty_count\":0}\n");
    return 0;
}
'''
    gold_c = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#define MAX_NODES 128
#define MAX_DEPS 16
#define MAX_NAME 64

typedef struct { char name[MAX_NAME]; int mtime; } MTime;
typedef struct { char out[MAX_NAME]; char deps[MAX_DEPS][MAX_NAME]; int nd; } Edge;

static MTime mtimes[MAX_NODES];
static int n_mt = 0;
static Edge edges[MAX_NODES];
static int n_edges = 0;

static bool visited[MAX_NODES];
static bool is_dirty[MAX_NODES];
static char rebuild_list[MAX_NODES][MAX_NAME];
static int n_reb = 0;
static char clean_list[MAX_NODES][MAX_NAME];
static int n_cln = 0;

static int get_mtime(const char *name) {
    for (int i = 0; i < n_mt; i++) {
        if (strcmp(mtimes[i].name, name) == 0) return mtimes[i].mtime;
    }
    return -1;
}

static int find_edge(const char *out) {
    for (int i = 0; i < n_edges; i++) {
        if (strcmp(edges[i].out, out) == 0) return i;
    }
    return -1;
}

static bool eval_node(const char *name) {
    int ei = find_edge(name);
    if (ei < 0) return false;
    if (visited[ei]) return is_dirty[ei];
    visited[ei] = true;

    int out_mt = get_mtime(name);
    bool dirty = (out_mt < 0);
    for (int i = 0; i < edges[ei].nd; i++) {
        const char *dep = edges[ei].deps[i];
        bool dep_dirty = eval_node(dep);
        int dep_mt = get_mtime(dep);
        if (dep_dirty || (out_mt >= 0 && dep_mt > out_mt)) {
            dirty = true;
        }
    }
    is_dirty[ei] = dirty;
    if (dirty) {
        strncpy(rebuild_list[n_reb++], name, MAX_NAME - 1);
    } else {
        strncpy(clean_list[n_cln++], name, MAX_NAME - 1);
    }
    return dirty;
}

static void trim_nl(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

int main(void) {
    char line[512];
    char target[MAX_NAME] = {0};
    while (fgets(line, sizeof(line), stdin)) {
        trim_nl(line);
        if (!line[0]) continue;
        char *p1 = strchr(line, '|');
        if (!p1) continue;
        *p1++ = '\0';
        if (strcmp(line, "MTIME") == 0) {
            char *p2 = strchr(p1, '|');
            if (!p2) continue;
            *p2++ = '\0';
            strncpy(mtimes[n_mt].name, p1, MAX_NAME - 1);
            mtimes[n_mt].mtime = atoi(p2);
            n_mt++;
        } else if (strcmp(line, "EDGE") == 0) {
            char *p2 = strchr(p1, '|');
            if (!p2) continue;
            *p2++ = '\0';
            Edge *e = &edges[n_edges++];
            strncpy(e->out, p1, MAX_NAME - 1);
            e->nd = 0;
            char *tok = p2;
            while (tok && *tok && e->nd < MAX_DEPS) {
                char *cm = strchr(tok, ',');
                if (cm) *cm = '\0';
                strncpy(e->deps[e->nd++], tok, MAX_NAME - 1);
                tok = cm ? cm + 1 : NULL;
            }
        } else if (strcmp(line, "TARGET") == 0) {
            strncpy(target, p1, MAX_NAME - 1);
        }
    }
    if (target[0]) eval_node(target);
    printf("{\"rebuild\":[");
    for (int i = 0; i < n_reb; i++) printf("%s\"%s\"", i ? "," : "", rebuild_list[i]);
    printf("],\"up_to_date\":[");
    for (int i = 0; i < n_cln; i++) printf("%s\"%s\"", i ? "," : "", clean_list[i]);
    printf("],\"dirty_count\":%d}\n", n_reb);
    return 0;
}
'''
    return {
        "idx": 6, "split": "dev", "lang": "c", "slug": "ninja-build/ninja", "lic": "Apache-2.0",
        "exts": (".cc", ".h"), "prefs": ("src/graph.cc", "src/build.cc", "src/"),
        "subtrack": "semantic_f1_ninja_build_dag_c",
        "contract": contract_c("main.c"), "edit_files": ["main.c"],
        "starter": {"main.c": starter_c}, "gold": {"main.c": gold_c},
        "spec_pseudo": spec_pseudo, "raw_stdin": True,
        "pub_inputs": [
            "MTIME|a.c|100\nMTIME|b.c|50\nMTIME|a.o|90\nMTIME|b.o|80\nMTIME|app|95\nEDGE|a.o|a.c\nEDGE|b.o|b.c\nEDGE|app|a.o,b.o\nTARGET|app\n",
        ],
        "priv_inputs": [
            "MTIME|hdr.h|200\nMTIME|x.c|100\nMTIME|y.c|100\nMTIME|x.o|150\nMTIME|y.o|250\nMTIME|lib.a|-1\nMTIME|bin|300\nEDGE|x.o|x.c,hdr.h\nEDGE|y.o|y.c\nEDGE|lib.a|x.o,y.o\nEDGE|bin|lib.a\nTARGET|bin\n",
            "MTIME|s1.c|10\nMTIME|s2.c|20\nMTIME|s1.o|30\nMTIME|s2.o|30\nMTIME|out|40\nEDGE|s1.o|s1.c\nEDGE|s2.o|s2.c\nEDGE|out|s1.o,s2.o\nTARGET|out\n",
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `ninja-build/ninja`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the informal "
            "incremental build DAG mtime staleness & rebuild planner into a fast standalone C11 binary in `dst://main.c`."
        ),
    }


# =============================================================================
# 14A-07 (dev, Go, Apache-2.0): VictoriaMetrics/VictoriaMetrics — Range Rollup
# =============================================================================
def _spec_14a_07_victoriametrics_go() -> dict[str, Any]:
    spec_pseudo = """# Semantic-to-Formal F1 Specification: VictoriaMetrics PromQL Range Rollup Engine
# Grounded in real OSS `VictoriaMetrics/VictoriaMetrics` (Apache-2.0).
#
# Compile this informal specification into a standalone fast Go binary (`dst://main.go`).
#
# Input JSON on stdin:
#   {
#     "group_by": "service",
#     "series": [
#       {"labels": {"service": "api", "host": "h1"}, "points": [[t0, v0], [t1, v1], ...]},
#       ...
#     ]
#   }
#   Each point is `[timestamp_sec (int), counter_val (float)]` sorted ascending by timestamp.
#
# Semantics:
# 1. Per-series `rate` with counter-reset handling:
#    - Walk adjacent pairs `(t_{i-1}, v_{i-1}) -> (t_i, v_i)`:
#        * if `v_i >= v_{i-1}`: `delta = v_i - v_{i-1}`
#        * else (counter reset): `delta = v_i`
#    - Total increase `inc = sum(deltas)`, total duration `dt = t_last - t_first`.
#    - If `len(points) < 2` or `dt <= 0`, rate is `0.0`; else `rate = inc / dt`.
# 2. Per-series `avg_over_time`: arithmetic mean of all `v_i` in the series.
# 3. `sum_rate_by`: sum per-series `rate` grouped by `labels[group_by]`.
#    `avg_mean_by`: average of per-series `avg_over_time` grouped by `labels[group_by]`.
#    Round every output float to 4 decimal places (`math.Round(x*10000)/10000`).
#
# Output JSON:
#   {"sum_rate_by": {group: float}, "avg_mean_by": {group: float}}
"""
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"sum_rate_by":{},"avg_mean_by":{}}`)
}
'''
    gold_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

type Series struct {
	Labels map[string]string `json:"labels"`
	Points [][2]float64      `json:"points"`
}

type Input struct {
	GroupBy string   `json:"group_by"`
	Series  []Series `json:"series"`
}

func round4(x float64) float64 {
	return math.Round(x*10000.0) / 10000.0
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		panic(err)
	}

	rateSum := map[string]float64{}
	meanSum := map[string]float64{}
	meanCnt := map[string]int{}

	for _, s := range inp.Series {
		grp := s.Labels[inp.GroupBy]
		var rate float64
		if len(s.Points) >= 2 {
			dt := s.Points[len(s.Points)-1][0] - s.Points[0][0]
			if dt > 0 {
				inc := 0.0
				for i := 1; i < len(s.Points); i++ {
					prev := s.Points[i-1][1]
					cur := s.Points[i][1]
					if cur >= prev {
						inc += cur - prev
					} else {
						inc += cur
					}
				}
				rate = inc / dt
			}
		}
		avg := 0.0
		if len(s.Points) > 0 {
			tot := 0.0
			for _, pt := range s.Points {
				tot += pt[1]
			}
			avg = tot / float64(len(s.Points))
		}
		rateSum[grp] += rate
		meanSum[grp] += avg
		meanCnt[grp]++
	}

	outRate := map[string]float64{}
	outMean := map[string]float64{}
	for g, v := range rateSum {
		outRate[g] = round4(v)
		outMean[g] = round4(meanSum[g] / float64(meanCnt[g]))
	}
	out := map[string]any{"sum_rate_by": outRate, "avg_mean_by": outMean}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 7, "split": "dev", "lang": "go", "slug": "VictoriaMetrics/VictoriaMetrics", "lic": "Apache-2.0",
        "exts": (".go",), "prefs": ("app/vmselect/promql/", "lib/storage/"),
        "subtrack": "semantic_f1_victoriametrics_rollup_go",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "spec_pseudo": spec_pseudo, "raw_stdin": False,
        "pub_inputs": [
            {
                "group_by": "service",
                "series": [
                    {"labels": {"service": "api", "host": "h1"}, "points": [[0, 100], [10, 150], [20, 30], [30, 60]]},
                    {"labels": {"service": "api", "host": "h2"}, "points": [[0, 10], [20, 50]]},
                ],
            },
        ],
        "priv_inputs": [
            {
                "group_by": "region",
                "series": [
                    {"labels": {"region": "us", "id": "1"}, "points": [[100, 50], [110, 80], [120, 10], [140, 50]]},
                    {"labels": {"region": "eu", "id": "2"}, "points": [[100, 200], [125, 250], [150, 300]]},
                    {"labels": {"region": "eu", "id": "3"}, "points": [[100, 40], [150, 90]]},
                ],
            },
        ],
        "prompt": (
            "Perform Semantic-to-Formal Futamura F1 Compilation grounded in real OSS `VictoriaMetrics/VictoriaMetrics`: "
            "read `src://spec.pseudo`, `src://fixtures.json`, and `src://upstream/`, then compile the informal "
            "PromQL-style range rollup (`rate` with counter-reset handling, `avg_over_time`, `sum by`) into "
            "a standalone fast Go binary in `dst://main.go`."
        ),
    }


ALL_14A_SPECS = [
    _spec_14a_01_casbin_c,
    _spec_14a_02_ripgrep_rust,
    _spec_14a_03_alertmanager_go,
    _spec_14a_04_beancount_py,
    _spec_14a_05_just_rust,
    _spec_14a_06_ninja_c,
    _spec_14a_07_victoriametrics_go,
]


def mine_track_14a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 14A (7 Semantic-to-Formal Futamura F1 tasks: 5 train / 2 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 14A] Mining 7 Semantic-to-Formal Futamura F1 Compilation Tasks (5 train / 2 dev) ===", flush=True)

    for fn in ALL_14A_SPECS:
        sp = fn()
        idx = sp["idx"]
        split = sp["split"]
        lang = sp["lang"]
        slug = sp["slug"]
        tid = f"s14-w14-t14a-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

        with sparse_clone_oss_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=3, max_files=6, max_file_bytes=6_000, max_total_bytes=40_000,
            out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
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

            fixtures_blob = json.dumps(
                {"public_inputs": sp["pub_inputs"], "note": "Held-out private test cases are evaluated at submission."},
                indent=2,
            ).encode("utf-8")
            up_files = {
                **collected,
                "spec.pseudo": sp["spec_pseudo"].encode("utf-8"),
                "fixtures.json": fixtures_blob,
            }

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK14A_NAME,
                "subtrack": sp["subtrack"],
                "operator": "semantic_futamura_f1",
                "projection": "F1",
                "engine_family": f"w14_semantic_f1_{lang}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": "lm.pseudo/nl",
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

            read_files = ["src://spec.pseudo", "src://fixtures.json"] + [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            gold_plan = [
                {"thinking": "Read informal spec.pseudo, fixtures, and starter files.", "parallel_reads": read_files},
                {"thinking": f"Compile informal NL/hybrid spec into standalone {lang} implementation.", "write_files": write_files},
                {"thinking": "Run public test suite.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All tests pass; submitting compiled F1 program.", "submit": f"Compiled {tid}."},
            ]
            neg_plan = [{"thinking": "Submit unmodified starter.", "submit": "Unmodified starter."}]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)

            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            track_peak_rss()
            verif_log.append({
                "id": tid,
                "track": "14A-semantic-f1",
                "subtrack": sp["subtrack"],
                "operator": "semantic_futamura_f1",
                "split": split,
                "env_type": "TransformRepoEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "file_count": len(up_files),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
            })
            print(
                f"  [14A {idx:02d}/07] {split:5s} {lang:6s} {tid:44s} "
                f"lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
