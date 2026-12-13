"""Track 12B — 10 Copyleft Mega-Repo (45-85 Real OSS Source Files, Chained 2-3 Window `context.handover`)
Refactoring, Futamura F2/F3 Self-Specialization & Disjoint Cross-Language Porting Tasks
(7 train / 3 dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`).

Runtime: `TransformRepoEnv` (`10/10 GOLD PASS`, `10/10 NEG REJECT`, live chained `context.handover`).

Composition (10 Unique Pinned-SHA Copyleft OSS Giants):
  - 4 Chained 2-3 Window `context.handover` Mega-Repo Refactors (3 train / 1 dev):
      12B-01 (train, C,   LGPL-2.1, 2-win): `TinyCC/tinycc`       — ELF Symbol Table & Relocation Patcher
      12B-02 (train, C++, GPL-3.0,  3-win): `ccache/ccache`       — Compiler Argv Normalizer & Direct Manifest Resolver
      12B-03 (train, C,   GPL-3.0,  3-win): `RsyncProject/rsync`  — Rolling Adler-32 Signature & Delta-Patch Engine
      12B-04 (dev,   C,   LGPL-3.0, 3-win): `radareorg/radare2`   — CFG Basic-Block, Immediate Dominator & Loop Analyzer
  - 3 Futamura F2/F3 Partial Evaluation / Specializers over GPL/LGPL Interpreters (2 train / 1 dev):
      12B-05 (train, Python, GPL-3.0,  3-win): `gitgnu/gnu_bash`  — F2/F3 Shell Word-Expansion & Branch Partial Evaluator
      12B-06 (train, Go,     GPL-3.0,  3-win): `gitgnu/gnu_gawk`  — F2/F3 AWK Pattern-Action Rule Engine Specializer
      12B-07 (dev,   JS,     LGPL-3.0, 3-win): `gitgnu/gnu_guile` — F2/F3 Scheme S-Expr BTA & Closure Partial Evaluator
  - 3 Disjoint Cross-Language Ports over Real GPL/LGPL/MPL Systems Modules (2 train / 1 dev):
      12B-08 (train, C -> Rust,   GPL-3.0,  2-win): `akimd/bison`       — CFG FIRST/FOLLOW & SLR(1) Parse-Table Generator
      12B-09 (train, C -> Go,     LGPL-2.1, 2-win): `FFmpeg/FFmpeg`     — Annex-B NAL Demuxer, Exp-Golomb & PTS Reorder
      12B-10 (dev,   C -> Python, MPL-2.0,  2-win): `isc-projects/bind9`— RFC 1035 DNS Compression Codec & Zone Resolver
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage12_wave12_part1_common import (
    LINEAGE,
    TRACK12B_NAME,
    contract_c,
    contract_cpp,
    contract_go,
    contract_js,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    sparse_clone_copyleft_repo,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 12B-01 (train, C, LGPL-2.1): TinyCC/tinycc — ELF Symbol Table & Relocation Patcher
# =============================================================================
def _spec_12b_01_tinycc_c() -> dict[str, Any]:
    hdr = r"""#ifndef SYMTAB_H
#define SYMTAB_H
#include <stdint.h>
typedef struct {
    char name[32];
    uint64_t addr;
    int defined;
} SymEntry;
typedef struct {
    uint32_t offset;
    char kind[16]; /* "ABS64" or "PC32" */
    char sym[32];
    int64_t addend;
} RelocEntry;
int resolve_and_patch(const SymEntry *syms, int nsyms,
                      const RelocEntry *rels, int nrels,
                      uint64_t text_base, uint8_t *buf, int buflen,
                      char *err_out, int err_cap);
#endif
"""
    s_sym = r"""#include "symtab.h"
#include <stdio.h>
int resolve_and_patch(const SymEntry *syms, int nsyms,
                      const RelocEntry *rels, int nrels,
                      uint64_t text_base, uint8_t *buf, int buflen,
                      char *err_out, int err_cap) {
    (void)syms; (void)nsyms; (void)rels; (void)nrels; (void)text_base; (void)buf; (void)buflen;
    snprintf(err_out, (size_t)err_cap, "unimplemented");
    return -1;
}
"""
    g_sym = r"""#include "symtab.h"
#include <stdio.h>
#include <string.h>

static int find_sym(const SymEntry *syms, int nsyms, const char *name) {
    for (int i = 0; i < nsyms; ++i) {
        if (strcmp(syms[i].name, name) == 0) return i;
    }
    return -1;
}

int resolve_and_patch(const SymEntry *syms, int nsyms,
                      const RelocEntry *rels, int nrels,
                      uint64_t text_base, uint8_t *buf, int buflen,
                      char *err_out, int err_cap) {
    err_out[0] = '\0';
    /* Check duplicate defined symbols */
    for (int i = 0; i < nsyms; ++i) {
        if (!syms[i].defined) continue;
        for (int j = i + 1; j < nsyms; ++j) {
            if (syms[j].defined && strcmp(syms[i].name, syms[j].name) == 0) {
                snprintf(err_out, (size_t)err_cap, "dup:%s", syms[i].name);
                return -1;
            }
        }
    }
    int applied = 0;
    for (int i = 0; i < nrels; ++i) {
        int idx = find_sym(syms, nsyms, rels[i].sym);
        if (idx < 0 || !syms[idx].defined) {
            snprintf(err_out, (size_t)err_cap, "undef:%s", rels[i].sym);
            return -1;
        }
        uint64_t S = syms[idx].addr;
        uint64_t P = text_base + (uint64_t)rels[i].offset;
        if (strcmp(rels[i].kind, "ABS64") == 0) {
            if ((int)rels[i].offset + 8 > buflen) {
                snprintf(err_out, (size_t)err_cap, "oob:%u", rels[i].offset);
                return -1;
            }
            uint64_t val = (uint64_t)((int64_t)S + rels[i].addend);
            for (int b = 0; b < 8; ++b) buf[rels[i].offset + b] = (uint8_t)((val >> (8 * b)) & 0xFFu);
            applied++;
        } else if (strcmp(rels[i].kind, "PC32") == 0) {
            if ((int)rels[i].offset + 4 > buflen) {
                snprintf(err_out, (size_t)err_cap, "oob:%u", rels[i].offset);
                return -1;
            }
            int64_t diff = (int64_t)S + rels[i].addend - (int64_t)P;
            if (diff < -2147483648LL || diff > 2147483647LL) {
                snprintf(err_out, (size_t)err_cap, "ovf:%s", rels[i].sym);
                return -1;
            }
            uint32_t u = (uint32_t)(int32_t)diff;
            for (int b = 0; b < 4; ++b) buf[rels[i].offset + b] = (uint8_t)((u >> (8 * b)) & 0xFFu);
            applied++;
        } else {
            snprintf(err_out, (size_t)err_cap, "badkind:%s", rels[i].kind);
            return -1;
        }
    }
    return applied;
}
"""
    s_main = r"""#include "symtab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char line[256];
    SymEntry syms[32]; int nsyms = 0;
    RelocEntry rels[32]; int nrels = 0;
    uint64_t base = 0x401000;
    int buflen = 16;
    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "BASE|", 5) == 0) {
            sscanf(line + 5, "%llx|%d", (unsigned long long *)&base, &buflen);
        } else if (strncmp(line, "SYM|", 4) == 0) {
            unsigned long long addr = 0; int def = 0;
            sscanf(line + 4, "%31[^|]|%llx|%d", syms[nsyms].name, &addr, &def);
            syms[nsyms].addr = (uint64_t)addr; syms[nsyms].defined = def;
            nsyms++;
        } else if (strncmp(line, "REL|", 4) == 0) {
            unsigned int off = 0; long long add = 0;
            sscanf(line + 4, "%u|%15[^|]|%31[^|]|%lld", &off, rels[nrels].kind, rels[nrels].sym, &add);
            rels[nrels].offset = off; rels[nrels].addend = (int64_t)add;
            nrels++;
        }
    }
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    char err[64] = {0};
    int rc = resolve_and_patch(syms, nsyms, rels, nrels, base, buf, buflen, err, sizeof(err));
    if (rc < 0) {
        printf("{\"ok\":false,\"error\":\"%s\"}\n", err);
    } else {
        printf("{\"ok\":true,\"applied\":%d,\"hex\":\"", rc);
        for (int i = 0; i < buflen; ++i) printf("%02x", buf[i]);
        printf("\"}\n");
    }
    return 0;
}
"""
    pub = [
        "BASE|401000|16\nSYM|helper|401080|1\nSYM|gdata|602000|1\nREL|2|PC32|helper|-4\nREL|8|ABS64|gdata|16\n",
        "BASE|401000|16\nSYM|foo|401020|1\nSYM|foo|401040|1\nREL|0|PC32|foo|0\n",
    ]
    priv = [
        "BASE|402000|16\nSYM|ext|0|0\nREL|0|PC32|ext|-4\n",
        "BASE|401000|16\nSYM|target|401040|1\nSYM|tbl|500100|1\nREL|0|ABS64|tbl|-8\nREL|12|PC32|target|-4\n",
    ]
    return {
        "idx": 1, "split": "train", "lang": "c", "src_lang": "c", "slug": "TinyCC/tinycc", "lic": "LGPL-2.1",
        "exts": (".c", ".h"), "prefs": ("tccelf.c", "tccgen.c", "tcc.h", "elf.h"),
        "subtrack": "copyleft_megarepo_refactor_tinycc_elf_reloc", "operator": "megarepo_refactor",
        "contract": contract_c("main.c", extra_srcs=["reloc.c"]), "edit_files": ["reloc.c"],
        "starter": {"symtab.h": hdr, "reloc.c": s_sym, "main.c": s_main},
        "gold": {"symtab.h": hdr, "reloc.c": g_sym, "main.c": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Grounded in mega-repo `TinyCC/tinycc` (`src://upstream/`, 55+ real C/H files), refactor "
            "`dst://reloc.c` using `context.handover` cleanly across exploration and implementation windows.\n"
            "Implement `resolve_and_patch(...)` in `dst://reloc.c`:\n"
            "- Reject duplicate defined symbols (`dup:<name>`), undefined symbols (`undef:<name>`), out-of-bounds offsets (`oob:<offset>`), unknown kinds (`badkind:<kind>`), and signed 32-bit PC32 overflow (`ovf:<name>`).\n"
            "- Patch little-endian `ABS64` (`S + A`) and `PC32` (`S + A - P`, where `P = text_base + offset`) into `buf` and return the count of applied relocations."
        ),
    }


# =============================================================================
# 12B-02 (train, C++, GPL-3.0): ccache/ccache — Compiler Argv Normalizer & Manifest Resolver
# =============================================================================
def _spec_12b_02_ccache_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef ARG_NORM_HPP
#define ARG_NORM_HPP
#include <map>
#include <string>
#include <vector>
struct NormResult {
    std::string input_file;
    std::string output_file;
    std::vector<std::string> canonical_flags;
    std::vector<std::string> includes;
    bool cacheable = false;
};
NormResult normalize_argv(const std::vector<std::string>& argv);
std::string lookup_manifest(const std::vector<std::pair<std::string, std::map<std::string, std::string>>>& entries,
                            const std::map<std::string, std::string>& current_hashes);
#endif
"""
    s_norm = r"""#include "arg_norm.hpp"
NormResult normalize_argv(const std::vector<std::string>& argv) {
    (void)argv;
    return NormResult{};
}
"""
    s_man = r"""#include "arg_norm.hpp"
std::string lookup_manifest(const std::vector<std::pair<std::string, std::map<std::string, std::string>>>& entries,
                            const std::map<std::string, std::string>& current_hashes) {
    (void)entries; (void)current_hashes;
    return "MISS";
}
"""
    g_norm = r"""#include "arg_norm.hpp"
#include <algorithm>

NormResult normalize_argv(const std::vector<std::string>& argv) {
    NormResult r;
    bool has_c = false;
    for (size_t i = 0; i < argv.size(); ++i) {
        const std::string& a = argv[i];
        if (a == "-c") { has_c = true; continue; }
        if (a == "-o" && i + 1 < argv.size()) { r.output_file = argv[++i]; continue; }
        if ((a == "-MF" || a == "-MT" || a == "-MQ") && i + 1 < argv.size()) { ++i; continue; }
        if (a == "-MD" || a == "-MMD" || a == "-MP") continue;
        if (a == "-I" && i + 1 < argv.size()) { r.includes.push_back(argv[++i]); continue; }
        if (a.rfind("-I", 0) == 0 && a.size() > 2) { r.includes.push_back(a.substr(2)); continue; }
        if (a.rfind("-W", 0) == 0 || a.rfind("-g", 0) == 0) continue;
        if (!a.empty() && a[0] == '-') {
            r.canonical_flags.push_back(a);
        } else {
            r.input_file = a;
        }
    }
    std::sort(r.canonical_flags.begin(), r.canonical_flags.end());
    r.cacheable = has_c && !r.input_file.empty();
    return r;
}
"""
    g_man = r"""#include "arg_norm.hpp"

std::string lookup_manifest(const std::vector<std::pair<std::string, std::map<std::string, std::string>>>& entries,
                            const std::map<std::string, std::string>& current_hashes) {
    for (const auto& entry : entries) {
        bool match = true;
        for (const auto& kv : entry.second) {
            auto it = current_hashes.find(kv.first);
            if (it == current_hashes.end() || it->second != kv.second) {
                match = false;
                break;
            }
        }
        if (match) return entry.first;
    }
    return "MISS";
}
"""
    s_main = r"""#include "arg_norm.hpp"
#include <iostream>
#include <sstream>

static std::vector<std::string> split_ch(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep)) out.push_back(tok);
    return out;
}

int main() {
    std::string line;
    std::vector<std::string> argv;
    std::vector<std::pair<std::string, std::map<std::string, std::string>>> entries;
    std::map<std::string, std::string> cur;
    while (std::getline(std::cin, line)) {
        if (line.rfind("ARGV|", 0) == 0) {
            argv = split_ch(line.substr(5), ' ');
        } else if (line.rfind("ENTRY|", 0) == 0) {
            auto parts = split_ch(line.substr(6), '|');
            std::map<std::string, std::string> m;
            for (size_t i = 1; i < parts.size(); ++i) {
                auto eq = parts[i].find('=');
                if (eq != std::string::npos) m[parts[i].substr(0, eq)] = parts[i].substr(eq + 1);
            }
            entries.push_back({parts[0], m});
        } else if (line.rfind("CUR|", 0) == 0) {
            auto parts = split_ch(line.substr(4), '|');
            for (const auto& p : parts) {
                auto eq = p.find('=');
                if (eq != std::string::npos) cur[p.substr(0, eq)] = p.substr(eq + 1);
            }
        }
    }
    auto nr = normalize_argv(argv);
    auto hit = lookup_manifest(entries, cur);
    std::cout << "{\"cacheable\":" << (nr.cacheable ? "true" : "false")
              << ",\"in\":\"" << nr.input_file << "\",\"out\":\"" << nr.output_file << "\",\"flags\":[";
    for (size_t i = 0; i < nr.canonical_flags.size(); ++i)
        std::cout << (i ? "," : "") << "\"" << nr.canonical_flags[i] << "\"";
    std::cout << "],\"inc\":[";
    for (size_t i = 0; i < nr.includes.size(); ++i)
        std::cout << (i ? "," : "") << "\"" << nr.includes[i] << "\"";
    std::cout << "],\"hit\":\"" << hit << "\"}\n";
    return 0;
}
"""
    pub = [
        "ARGV|-O2 -Wall -g3 -MD -MF foo.d -Iinclude -I /opt/inc -DNDEBUG -c src/a.cpp -o build/a.o\n"
        "ENTRY|obj_h1|a.h=111|b.h=222\nENTRY|obj_h2|a.h=111|b.h=333\n"
        "CUR|a.h=111|b.h=333|c.h=999\n",
    ]
    priv = [
        "ARGV|-O3 -fPIC -Wextra -gdwarf-4 -MT x.o -Iinc -DMODE=1 -c src/b.cpp -o b.o\n"
        "ENTRY|obj_k1|x.h=aaa|y.h=bbb\nCUR|x.h=aaa|y.h=ccc\n",
        "ARGV|-O2 src/link.o -o app\nENTRY|obj_z|a.h=1\nCUR|a.h=1\n",
    ]
    return {
        "idx": 2, "split": "train", "lang": "cpp", "src_lang": "cpp", "slug": "ccache/ccache", "lic": "GPL-3.0",
        "exts": (".cpp", ".hpp"), "prefs": ("src/ccache/",),
        "subtrack": "copyleft_megarepo_refactor_ccache_manifest", "operator": "megarepo_refactor",
        "contract": contract_cpp("main.cpp", extra_srcs=["arg_norm.cpp", "manifest.cpp"]),
        "edit_files": ["arg_norm.cpp", "manifest.cpp"],
        "starter": {"arg_norm.hpp": hdr, "arg_norm.cpp": s_norm, "manifest.cpp": s_man, "main.cpp": s_main},
        "gold": {"arg_norm.hpp": hdr, "arg_norm.cpp": g_norm, "manifest.cpp": g_man, "main.cpp": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `ccache/ccache` (`src://upstream/`, 60+ real C++ files), refactor "
            "`dst://arg_norm.cpp` and `dst://manifest.cpp` across chained 3-window `context.handover` steps.\n"
            "- `normalize_argv(argv)`: extract `-c` (required alongside a non-empty input file for `cacheable=true`), `-o <out>`, `-I<dir>` / `-I <dir>` into `includes`, strip non-cache-key flags (`-W*`, `-g*`, `-MD`, `-MMD`, `-MP`, `-MF/-MT/-MQ <arg>`), and sort remaining compiler flags into `canonical_flags`.\n"
            "- `lookup_manifest(entries, current_hashes)`: return the first entry key whose header-to-hash requirements all match `current_hashes`, or `\"MISS\"`."
        ),
    }


# =============================================================================
# 12B-03 (train, C, GPL-3.0): RsyncProject/rsync — Rolling Adler-32 Signature & Delta Engine
# =============================================================================
def _spec_12b_03_rsync_c() -> dict[str, Any]:
    hdr = r"""#ifndef ROLLING_H
#define ROLLING_H
#include <stdint.h>
uint32_t adler32_block(const uint8_t *data, int len, uint32_t *s1_out, uint32_t *s2_out);
uint64_t fnv1a_64(const uint8_t *data, int len);
int compute_delta(const uint8_t *basis, int blen, const uint8_t *target, int tlen,
                  int blk_size, int *copy_blocks_out, int *literal_bytes_out,
                  uint8_t *recon_out, int recon_cap);
#endif
"""
    s_roll = r"""#include "rolling.h"
uint32_t adler32_block(const uint8_t *data, int len, uint32_t *s1_out, uint32_t *s2_out) {
    (void)data; (void)len; *s1_out = 0; *s2_out = 0; return 0;
}
uint64_t fnv1a_64(const uint8_t *data, int len) { (void)data; (void)len; return 0; }
"""
    s_delta = r"""#include "rolling.h"
int compute_delta(const uint8_t *basis, int blen, const uint8_t *target, int tlen,
                  int blk_size, int *copy_blocks_out, int *literal_bytes_out,
                  uint8_t *recon_out, int recon_cap) {
    (void)basis; (void)blen; (void)target; (void)tlen; (void)blk_size; (void)recon_out; (void)recon_cap;
    *copy_blocks_out = 0; *literal_bytes_out = 0; return 0;
}
"""
    g_roll = r"""#include "rolling.h"

uint32_t adler32_block(const uint8_t *data, int len, uint32_t *s1_out, uint32_t *s2_out) {
    uint32_t s1 = 0, s2 = 0;
    for (int i = 0; i < len; ++i) {
        s1 = (s1 + data[i]) & 0xFFFFu;
        s2 = (s2 + s1) & 0xFFFFu;
    }
    if (s1_out) *s1_out = s1;
    if (s2_out) *s2_out = s2;
    return (s2 << 16) | s1;
}

uint64_t fnv1a_64(const uint8_t *data, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}
"""
    g_delta = r"""#include "rolling.h"
#include <string.h>

typedef struct {
    uint32_t weak;
    uint64_t strong;
    int offset;
} Sig;

int compute_delta(const uint8_t *basis, int blen, const uint8_t *target, int tlen,
                  int blk_size, int *copy_blocks_out, int *literal_bytes_out,
                  uint8_t *recon_out, int recon_cap) {
    Sig sigs[128];
    int nsigs = 0;
    for (int off = 0; off + blk_size <= blen && nsigs < 128; off += blk_size) {
        uint32_t s1 = 0, s2 = 0;
        sigs[nsigs].weak = adler32_block(basis + off, blk_size, &s1, &s2);
        sigs[nsigs].strong = fnv1a_64(basis + off, blk_size);
        sigs[nsigs].offset = off;
        nsigs++;
    }
    int copies = 0, literals = 0, rpos = 0, pos = 0;
    while (pos < tlen) {
        int matched = -1;
        if (pos + blk_size <= tlen) {
            uint32_t s1 = 0, s2 = 0;
            uint32_t w = adler32_block(target + pos, blk_size, &s1, &s2);
            for (int i = 0; i < nsigs; ++i) {
                if (sigs[i].weak == w && sigs[i].strong == fnv1a_64(target + pos, blk_size)) {
                    matched = i;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (rpos + blk_size <= recon_cap) {
                memcpy(recon_out + rpos, basis + sigs[matched].offset, (size_t)blk_size);
            }
            rpos += blk_size;
            copies++;
            pos += blk_size;
        } else {
            if (rpos < recon_cap) recon_out[rpos] = target[pos];
            rpos++;
            literals++;
            pos++;
        }
    }
    *copy_blocks_out = copies;
    *literal_bytes_out = literals;
    return rpos;
}
"""
    s_main = r"""#include "rolling.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    char basis[256] = {0}, target[256] = {0};
    int blk = 8;
    char line[300];
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (strncmp(line, "BLK|", 4) == 0) sscanf(line + 4, "%d", &blk);
        else if (strncmp(line, "BASIS|", 6) == 0) strncpy(basis, line + 6, sizeof(basis) - 1);
        else if (strncmp(line, "TARGET|", 7) == 0) strncpy(target, line + 7, sizeof(target) - 1);
    }
    uint8_t recon[256] = {0};
    int copies = 0, lits = 0;
    int blen = (int)strlen(basis), tlen = (int)strlen(target);
    int rlen = compute_delta((const uint8_t *)basis, blen, (const uint8_t *)target, tlen,
                             blk, &copies, &lits, recon, sizeof(recon) - 1);
    int exact = (rlen == tlen && memcmp(recon, target, (size_t)tlen) == 0) ? 1 : 0;
    printf("{\"copies\":%d,\"literals\":%d,\"exact\":%s,\"recon\":\"%.*s\"}\n",
           copies, lits, exact ? "true" : "false", rlen, (const char *)recon);
    return 0;
}
"""
    pub = [
        "BLK|8\nBASIS|AAAABBBBCCCCDDDDEEEEFFFFGGGGHHHH\nTARGET|XXAAAABBBBEEEEFFFFYYGGGGHHHH\n",
    ]
    priv = [
        "BLK|6\nBASIS|0123456789abcdefghABCDEF\nTARGET|abcdef6789abZZ012345!\n",
        "BLK|4\nBASIS|hello_world_sync\nTARGET|sync_world_hello\n",
    ]
    return {
        "idx": 3, "split": "train", "lang": "c", "src_lang": "c", "slug": "RsyncProject/rsync", "lic": "GPL-3.0",
        "exts": (".c", ".h"), "prefs": ("checksum.c", "match.c", "rsync.h"),
        "subtrack": "copyleft_megarepo_refactor_rsync_delta", "operator": "megarepo_refactor",
        "contract": contract_c("main.c", extra_srcs=["rolling.c", "delta.c"]),
        "edit_files": ["rolling.c", "delta.c"],
        "starter": {"rolling.h": hdr, "rolling.c": s_roll, "delta.c": s_delta, "main.c": s_main},
        "gold": {"rolling.h": hdr, "rolling.c": g_roll, "delta.c": g_delta, "main.c": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `RsyncProject/rsync` (`src://upstream/`, 65+ real C/H files), refactor "
            "`dst://rolling.c` and `dst://delta.c` across chained 3-window `context.handover` steps.\n"
            "- `adler32_block`: 16-bit split rolling checksum (`s1 = sum(b) & 0xFFFF`, `s2 = sum(s1) & 0xFFFF`, `(s2<<16)|s1`); `fnv1a_64`: 64-bit FNV-1a.\n"
            "- `compute_delta`: index aligned `blk_size` blocks from `basis`, scan `target` emitting block copies when both weak+strong checksums match (advancing by `blk_size`) else emitting a literal byte, reconstructing `recon_out` exactly."
        ),
    }


# =============================================================================
# 12B-04 (dev, C, LGPL-3.0): radareorg/radare2 — CFG Basic Blocks & Dominator Tree
# =============================================================================
def _spec_12b_04_radare2_c() -> dict[str, Any]:
    hdr = r"""#ifndef CFG_H
#define CFG_H
#define MAX_BB 32
typedef struct {
    int n_bb;
    int succ_cnt[MAX_BB];
    int succ[MAX_BB][4];
} Cfg;
void compute_idom_and_loops(const Cfg *cfg, int idom[MAX_BB], int *back_edges_out, int back_u[MAX_BB], int back_v[MAX_BB]);
#endif
"""
    s_dom = r"""#include "cfg.h"
void compute_idom_and_loops(const Cfg *cfg, int idom[MAX_BB], int *back_edges_out, int back_u[MAX_BB], int back_v[MAX_BB]) {
    for (int i = 0; i < cfg->n_bb; ++i) idom[i] = -1;
    *back_edges_out = 0;
    (void)back_u; (void)back_v;
}
"""
    g_dom = r"""#include "cfg.h"
#include <stdint.h>

void compute_idom_and_loops(const Cfg *cfg, int idom[MAX_BB], int *back_edges_out, int back_u[MAX_BB], int back_v[MAX_BB]) {
    int n = cfg->n_bb;
    uint32_t all_mask = (n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    uint32_t dom[MAX_BB];
    int reach[MAX_BB] = {0};
    int q[MAX_BB], qh = 0, qt = 0;
    reach[0] = 1; q[qt++] = 0;
    while (qh < qt) {
        int u = q[qh++];
        for (int k = 0; k < cfg->succ_cnt[u]; ++k) {
            int v = cfg->succ[u][k];
            if (!reach[v]) { reach[v] = 1; q[qt++] = v; }
        }
    }
    for (int i = 0; i < n; ++i) {
        dom[i] = (i == 0) ? 1u : (reach[i] ? all_mask : 0u);
    }
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int b = 1; b < n; ++b) {
            if (!reach[b]) continue;
            uint32_t inter = all_mask;
            int has_pred = 0;
            for (int p = 0; p < n; ++p) {
                if (!reach[p]) continue;
                for (int k = 0; k < cfg->succ_cnt[p]; ++k) {
                    if (cfg->succ[p][k] == b) {
                        inter &= dom[p];
                        has_pred = 1;
                    }
                }
            }
            uint32_t nd = (has_pred ? inter : 0u) | (1u << b);
            if (nd != dom[b]) { dom[b] = nd; changed = 1; }
        }
    }
    idom[0] = 0;
    for (int b = 1; b < n; ++b) {
        if (!reach[b]) { idom[b] = -1; continue; }
        uint32_t sdom = dom[b] & ~(1u << b);
        int best = -1, best_cnt = -1;
        for (int c = 0; c < n; ++c) {
            if (sdom & (1u << c)) {
                int cnt = __builtin_popcount(dom[c]);
                if (cnt > best_cnt) { best_cnt = cnt; best = c; }
            }
        }
        idom[b] = best;
    }
    int be = 0;
    for (int u = 0; u < n; ++u) {
        if (!reach[u]) continue;
        for (int k = 0; k < cfg->succ_cnt[u]; ++k) {
            int v = cfg->succ[u][k];
            if (dom[u] & (1u << v)) {
                back_u[be] = u; back_v[be] = v; be++;
            }
        }
    }
    *back_edges_out = be;
}
"""
    s_main = r"""#include "cfg.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    Cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    char line[128];
    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "N|", 2) == 0) sscanf(line + 2, "%d", &cfg.n_bb);
        else if (strncmp(line, "E|", 2) == 0) {
            int u = 0, v = 0;
            sscanf(line + 2, "%d|%d", &u, &v);
            cfg.succ[u][cfg.succ_cnt[u]++] = v;
        }
    }
    int idom[MAX_BB], bu[MAX_BB], bv[MAX_BB], be = 0;
    compute_idom_and_loops(&cfg, idom, &be, bu, bv);
    printf("{\"idom\":[");
    for (int i = 0; i < cfg.n_bb; ++i) printf("%s%d", i ? "," : "", idom[i]);
    printf("],\"back_edges\":[");
    for (int i = 0; i < be; ++i) printf("%s[%d,%d]", i ? "," : "", bu[i], bv[i]);
    printf("]}\n");
    return 0;
}
"""
    pub = [
        "N|6\nE|0|1\nE|1|2\nE|1|3\nE|2|4\nE|3|4\nE|4|1\nE|4|5\n",
    ]
    priv = [
        "N|7\nE|0|1\nE|1|2\nE|2|3\nE|2|4\nE|3|2\nE|4|1\nE|4|5\nE|5|6\n",
        "N|5\nE|0|1\nE|1|2\nE|2|3\nE|0|2\n",
    ]
    return {
        "idx": 4, "split": "dev", "lang": "c", "src_lang": "c", "slug": "radareorg/radare2", "lic": "LGPL-3.0",
        "exts": (".c", ".h"), "prefs": ("libr/anal/", "libr/core/"),
        "subtrack": "copyleft_megarepo_refactor_radare2_cfg_dom", "operator": "megarepo_refactor",
        "contract": contract_c("main.c", extra_srcs=["dom.c"]),
        "edit_files": ["dom.c"],
        "starter": {"cfg.h": hdr, "dom.c": s_dom, "main.c": s_main},
        "gold": {"cfg.h": hdr, "dom.c": g_dom, "main.c": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `radareorg/radare2` (`src://upstream/`, 70+ real C/H files), refactor "
            "`dst://dom.c` across chained 3-window `context.handover` steps.\n"
            "Implement `compute_idom_and_loops(cfg, idom, back_edges_out, back_u, back_v)`:\n"
            "- Compute reachability from entry block `0`, dataflow dominator sets, immediate dominator `idom[b]` (`idom[0]=0`, `-1` for unreachable blocks), and all natural loop back-edges `(u, v)` where `v` dominates `u` (in ascending `u`, then successor order)."
        ),
    }


# =============================================================================
# 12B-05 (train, Python, GPL-3.0): gitgnu/gnu_bash — Futamura F2/F3 Shell Partial Evaluator
# =============================================================================
def _spec_12b_05_bash_f23_py() -> dict[str, Any]:
    s_pe = '''"""Futamura F2/F3 partial evaluator for shell word-expansion & conditional scripts."""

def specialize_script(stmts: list[dict], static_env: dict[str, str]) -> dict:
    return {"residual": stmts, "folded": 0}

def eval_residual(residual: list[dict], dyn_env: dict[str, str]) -> list[str]:
    return []
'''
    g_pe = '''"""Futamura F2/F3 partial evaluator for shell word-expansion & conditional scripts."""
import re

VAR_RE = re.compile(r"\\$\\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\\}")

def _subst_word(word: str, env: dict[str, str], partial: bool) -> tuple[str, int]:
    folded = 0
    def repl(m):
        nonlocal folded
        name, default = m.group(1), m.group(2)
        if name in env:
            val = env[name]
            folded += 1
            if val == "" and default is not None:
                return default
            return val
        if not partial:
            return default if default is not None else ""
        return m.group(0)
    return VAR_RE.sub(repl, word), folded

def _is_fully_static(s: str) -> bool:
    return "${" not in s

def specialize_script(stmts: list[dict], static_env: dict[str, str]) -> dict:
    env = dict(static_env)
    residual: list[dict] = []
    folded = 0

    def spec_list(body: list[dict]) -> list[dict]:
        nonlocal folded
        out: list[dict] = []
        for st in body:
            op = st["op"]
            if op == "set":
                val, f = _subst_word(st["val"], env, partial=True)
                folded += f
                if _is_fully_static(val):
                    env[st["var"]] = val
                    folded += 1
                else:
                    env.pop(st["var"], None)
                    out.append({"op": "set", "var": st["var"], "val": val})
            elif op == "emit":
                val, f = _subst_word(st["val"], env, partial=True)
                folded += f
                out.append({"op": "emit", "val": val})
            elif op == "if_eq":
                lhs, f1 = _subst_word(st["lhs"], env, partial=True)
                rhs, f2 = _subst_word(st["rhs"], env, partial=True)
                folded += f1 + f2
                if _is_fully_static(lhs) and _is_fully_static(rhs):
                    folded += 1
                    branch = st["then"] if lhs == rhs else st.get("else", [])
                    out.extend(spec_list(branch))
                else:
                    snap = dict(env)
                    t_res = spec_list(st["then"])
                    env.clear(); env.update(snap)
                    e_res = spec_list(st.get("else", []))
                    env.clear(); env.update(snap)
                    out.append({"op": "if_eq", "lhs": lhs, "rhs": rhs, "then": t_res, "else": e_res})
        return out

    residual = spec_list(stmts)
    return {"residual": residual, "folded": folded}

def eval_residual(residual: list[dict], dyn_env: dict[str, str]) -> list[str]:
    env = dict(dyn_env)
    out: list[str] = []
    def run_list(body: list[dict]) -> None:
        for st in body:
            op = st["op"]
            if op == "set":
                v, _ = _subst_word(st["val"], env, partial=False)
                env[st["var"]] = v
            elif op == "emit":
                v, _ = _subst_word(st["val"], env, partial=False)
                out.append(v)
            elif op == "if_eq":
                l, _ = _subst_word(st["lhs"], env, partial=False)
                r, _ = _subst_word(st["rhs"], env, partial=False)
                run_list(st["then"] if l == r else st.get("else", []))
    run_list(residual)
    return out
'''
    s_main = '''import json, sys
from shell_pe import specialize_script, eval_residual

req = json.loads(sys.stdin.read())
spec = specialize_script(req["stmts"], req["static_env"])
runs = [eval_residual(spec["residual"], d) for d in req["dynamic_runs"]]
print(json.dumps({"folded": spec["folded"], "res_len": len(spec["residual"]), "runs": runs}, separators=(",", ":")))
'''
    pub = [{
        "static_env": {"MODE": "prod", "PREFIX": "/srv", "EMPTY": ""},
        "stmts": [
            {"op": "set", "var": "BASE", "val": "${PREFIX}/${MODE}"},
            {"op": "if_eq", "lhs": "${MODE}", "rhs": "prod",
             "then": [{"op": "emit", "val": "deploy:${BASE}:${USER:-anon}:${EMPTY:-fallback}"}],
             "else": [{"op": "emit", "val": "debug:${BASE}"}]},
            {"op": "if_eq", "lhs": "${ROLE}", "rhs": "admin",
             "then": [{"op": "emit", "val": "adm:${BASE}"}],
             "else": [{"op": "emit", "val": "std:${USER:-guest}"}]},
        ],
        "dynamic_runs": [{"USER": "alice", "ROLE": "admin"}, {"ROLE": "user"}],
    }]
    priv = [{
        "static_env": {"ENV": "staging", "PORT": "8080"},
        "stmts": [
            {"op": "if_eq", "lhs": "${ENV}", "rhs": "prod",
             "then": [{"op": "set", "var": "TAG", "val": "live"}],
             "else": [{"op": "set", "var": "TAG", "val": "stg-${PORT}"}]},
            {"op": "set", "var": "URL", "val": "http://${HOST:-localhost}:${PORT}/${TAG}"},
            {"op": "emit", "val": "${URL}"},
        ],
        "dynamic_runs": [{"HOST": "app1"}, {}],
    }]
    return {
        "idx": 5, "split": "train", "lang": "python", "src_lang": "c", "slug": "gitgnu/gnu_bash", "lic": "GPL-3.0",
        "exts": (".c", ".h"), "prefs": ("subst.c", "execute_cmd.c", "variables.c", "eval.c"),
        "subtrack": "copyleft_futamura_f23_bash_shell_pe_py", "operator": "futamura_f23_specialize",
        "contract": contract_py("main.py"), "edit_files": ["shell_pe.py"],
        "starter": {"shell_pe.py": s_pe, "main.py": s_main},
        "gold": {"shell_pe.py": g_pe, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": False, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `gitgnu/gnu_bash` (`src://upstream/`, 65+ real C/H files), implement a "
            "Futamura F2/F3 shell word-expansion & branch partial evaluator in `dst://shell_pe.py` across 3-window `context.handover`.\n"
            "- Support `${VAR}` and `${VAR:-default}` expansions (`default` used when unset or empty).\n"
            "- `specialize_script(stmts, static_env)`: partially substitute against static env, fold static `set` bindings into static env, statically prune `if_eq` branches whose operands contain no remaining `${...}` (counting every substitution, static `set`, and static branch fold in `folded`), and return `{\"residual\": [...], \"folded\": int}`.\n"
            "- `eval_residual(residual, dyn_env)`: execute the specialized residual statements against dynamic bindings and return emitted lines."
        ),
    }


# =============================================================================
# 12B-06 (train, Go, GPL-3.0): gitgnu/gnu_gawk — Futamura F2/F3 AWK Rule Engine PE
# =============================================================================
def _spec_12b_06_gawk_f23_go() -> dict[str, Any]:
    s_pe = r"""package main

type AwkRule struct {
	PatKind string `json:"pat_kind"` /* "eq_static", "gt_field", "always" */
	Key     string `json:"key"`
	Field   int    `json:"field"`
	Val     int    `json:"val"`
	Scale   int    `json:"scale"`
	Offset  int    `json:"offset"`
	Tag     string `json:"tag"`
}

func specializeRules(rules []AwkRule, staticConsts map[string]int) ([]AwkRule, int) {
	return rules, 0
}

func runResidual(rules []AwkRule, records [][]int) []string {
	return []string{}
}
"""
    g_pe = r"""package main

import "fmt"

type AwkRule struct {
	PatKind string `json:"pat_kind"` /* "eq_static", "gt_field", "always" */
	Key     string `json:"key"`
	Field   int    `json:"field"`
	Val     int    `json:"val"`
	Scale   int    `json:"scale"`
	Offset  int    `json:"offset"`
	Tag     string `json:"tag"`
}

func specializeRules(rules []AwkRule, staticConsts map[string]int) ([]AwkRule, int) {
	res := make([]AwkRule, 0, len(rules))
	folded := 0
	mult, hasMult := staticConsts["MULT"]
	bias, hasBias := staticConsts["BIAS"]
	for _, r := range rules {
		if r.PatKind == "eq_static" {
			if cv, ok := staticConsts[r.Key]; ok {
				folded++
				if cv != r.Val {
					/* Statically dead rule: pruned completely */
					continue
				}
				r.PatKind = "always"
			}
		}
		if hasMult {
			r.Scale = r.Scale * mult
			folded++
		}
		if hasBias {
			r.Offset = r.Offset + bias
			folded++
		}
		res = append(res, r)
	}
	return res, folded
}

func runResidual(rules []AwkRule, records [][]int) []string {
	out := make([]string, 0)
	for _, rec := range records {
		for _, r := range rules {
			fire := false
			if r.PatKind == "always" {
				fire = true
			} else if r.PatKind == "gt_field" && r.Field >= 0 && r.Field < len(rec) && rec[r.Field] > r.Val {
				fire = true
			}
			if fire && r.Field >= 0 && r.Field < len(rec) {
				v := rec[r.Field]*r.Scale + r.Offset
				out = append(out, fmt.Sprintf("%s:%d", r.Tag, v))
			}
		}
	}
	return out
}
"""
    s_main = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req struct {
		Rules        []AwkRule      `json:"rules"`
		StaticConsts map[string]int `json:"static_consts"`
		Records      [][]int        `json:"records"`
	}
	_ = json.Unmarshal(raw, &req)
	res, folded := specializeRules(req.Rules, req.StaticConsts)
	out := runResidual(res, req.Records)
	enc, _ := json.Marshal(map[string]any{"folded": folded, "res_len": len(res), "out": out})
	fmt.Println(string(enc))
}
"""
    pub = [{
        "static_consts": {"MODE": 2, "MULT": 3, "BIAS": 5},
        "rules": [
            {"pat_kind": "eq_static", "key": "MODE", "field": 0, "val": 1, "scale": 2, "offset": 1, "tag": "dead"},
            {"pat_kind": "eq_static", "key": "MODE", "field": 0, "val": 2, "scale": 2, "offset": 1, "tag": "m2"},
            {"pat_kind": "gt_field", "key": "", "field": 1, "val": 10, "scale": 1, "offset": 0, "tag": "hi"},
        ],
        "records": [[4, 8], [7, 15]],
    }]
    priv = [{
        "static_consts": {"TIER": 9, "MULT": 2, "BIAS": -3},
        "rules": [
            {"pat_kind": "eq_static", "key": "TIER", "field": 0, "val": 9, "scale": 4, "offset": 2, "tag": "t9"},
            {"pat_kind": "eq_static", "key": "TIER", "field": 0, "val": 3, "scale": 4, "offset": 2, "tag": "skip"},
            {"pat_kind": "gt_field", "key": "", "field": 0, "val": 5, "scale": 3, "offset": 1, "tag": "big"},
        ],
        "records": [[3, 1], [6, 2], [10, 0]],
    }]
    go_mod = "module gawkpe\n\ngo 1.21\n"
    return {
        "idx": 6, "split": "train", "lang": "go", "src_lang": "c", "slug": "gitgnu/gnu_gawk", "lic": "GPL-3.0",
        "exts": (".c", ".h"), "prefs": ("eval.c", "awk.h", "builtin.c", "field.c"),
        "subtrack": "copyleft_futamura_f23_gawk_rule_pe_go", "operator": "futamura_f23_specialize",
        "contract": contract_go("main.go"), "edit_files": ["awk_pe.go"],
        "starter": {"go.mod": go_mod, "awk_pe.go": s_pe, "main.go": s_main},
        "gold": {"go.mod": go_mod, "awk_pe.go": g_pe, "main.go": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": False, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `gitgnu/gnu_gawk` (`src://upstream/`, 60+ real C/H files), implement a "
            "Futamura F2/F3 AWK pattern-action rule specializer in `dst://awk_pe.go` across 3-window `context.handover`.\n"
            "- `specializeRules(rules, staticConsts)`: resolve `eq_static` predicates against `staticConsts` (pruning statically false rules, promoting statically true rules to `always`), fold static `MULT` into `Scale` and static `BIAS` into `Offset` on surviving rules, returning `(residual, folded_count)`.\n"
            "- `runResidual(rules, records)`: evaluate `always` and `gt_field` (`rec[field] > val`) rules emitting `\"<tag>:<rec[field]*scale+offset>\"`."
        ),
    }


# =============================================================================
# 12B-07 (dev, JS, LGPL-3.0): gitgnu/gnu_guile — Futamura F2/F3 Scheme S-Expr Partial Evaluator
# =============================================================================
def _spec_12b_07_guile_f23_js() -> dict[str, Any]:
    s_pe = r"""function specializeExpr(expr, staticEnv) {
  return { expr, folded: 0 };
}
function evalExpr(expr, env) {
  return 0;
}
module.exports = { specializeExpr, evalExpr };
"""
    g_pe = r"""function isNum(x) { return typeof x === "number"; }

function specializeExpr(expr, staticEnv) {
  let folded = 0;
  function pe(node, env) {
    if (isNum(node)) return node;
    if (typeof node === "string") {
      if (Object.prototype.hasOwnProperty.call(env, node)) {
        folded++;
        return env[node];
      }
      return node;
    }
    const [op, ...args] = node;
    if (op === "let") {
      const [name, valExpr, body] = args;
      const sv = pe(valExpr, env);
      if (isNum(sv)) {
        folded++;
        return pe(body, { ...env, [name]: sv });
      }
      const nextEnv = { ...env };
      delete nextEnv[name];
      return ["let", name, sv, pe(body, nextEnv)];
    }
    if (op === "if") {
      const [cond, th, el] = args;
      const sc = pe(cond, env);
      if (isNum(sc)) {
        folded++;
        return pe(sc !== 0 ? th : el, env);
      }
      return ["if", sc, pe(th, env), pe(el, env)];
    }
    const sargs = args.map((a) => pe(a, env));
    if (sargs.every(isNum)) {
      folded++;
      const [a, b] = sargs;
      if (op === "+") return a + b;
      if (op === "-") return a - b;
      if (op === "*") return a * b;
      if (op === ">") return a > b ? 1 : 0;
      if (op === "=") return a === b ? 1 : 0;
    }
    /* Algebraic identities for partial specialization */
    if (op === "*" && (sargs[0] === 0 || sargs[1] === 0)) { folded++; return 0; }
    if (op === "*" && sargs[0] === 1) { folded++; return sargs[1]; }
    if (op === "*" && sargs[1] === 1) { folded++; return sargs[0]; }
    if (op === "+" && sargs[0] === 0) { folded++; return sargs[1]; }
    if (op === "+" && sargs[1] === 0) { folded++; return sargs[0]; }
    return [op, ...sargs];
  }
  const out = pe(expr, staticEnv);
  return { expr: out, folded };
}

function evalExpr(node, env) {
  if (isNum(node)) return node;
  if (typeof node === "string") return env[node] ?? 0;
  const [op, ...args] = node;
  if (op === "let") {
    const [name, valExpr, body] = args;
    return evalExpr(body, { ...env, [name]: evalExpr(valExpr, env) });
  }
  if (op === "if") {
    const [c, t, e] = args;
    return evalExpr(evalExpr(c, env) !== 0 ? t : e, env);
  }
  const a = evalExpr(args[0], env);
  const b = evalExpr(args[1], env);
  if (op === "+") return a + b;
  if (op === "-") return a - b;
  if (op === "*") return a * b;
  if (op === ">") return a > b ? 1 : 0;
  if (op === "=") return a === b ? 1 : 0;
  return 0;
}

module.exports = { specializeExpr, evalExpr };
"""
    s_main = r"""const fs = require("fs");
const { specializeExpr, evalExpr } = require("./scheme_pe");
const req = JSON.parse(fs.readFileSync(0, "utf8"));
const sp = specializeExpr(req.expr, req.static_env);
const vals = req.dyn_envs.map((d) => evalExpr(sp.expr, d));
process.stdout.write(JSON.stringify({ folded: sp.folded, residual: sp.expr, vals }) + "\n");
"""
    pub = [{
        "static_env": {"k": 3, "flag": 1},
        "expr": ["let", "s", ["*", "k", 4],
                 ["if", ["=", "flag", 1],
                  ["+", ["*", "x", 1], ["*", "s", 2]],
                  ["*", "y", 99]]],
        "dyn_envs": [{"x": 5}, {"x": 10}],
    }]
    priv = [{
        "static_env": {"a": 2, "b": 5},
        "expr": ["if", [">", "b", "a"],
                 ["let", "t", ["+", "a", "b"], ["+", ["*", 0, "z"], ["*", "t", "x"]]],
                 ["-", "x", 1]],
        "dyn_envs": [{"x": 4, "z": 99}, {"x": -3, "z": 1}],
    }]
    return {
        "idx": 7, "split": "dev", "lang": "javascript", "src_lang": "c", "slug": "gitgnu/gnu_guile", "lic": "LGPL-3.0",
        "exts": (".c", ".h", ".scm"), "prefs": ("libguile/", "module/language/tree-il/"),
        "subtrack": "copyleft_futamura_f23_guile_scheme_pe_js", "operator": "futamura_f23_specialize",
        "contract": contract_js("main.js"), "edit_files": ["scheme_pe.js"],
        "starter": {"scheme_pe.js": s_pe, "main.js": s_main},
        "gold": {"scheme_pe.js": g_pe, "main.js": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": False, "handover_windows": 3,
        "prompt": (
            "Grounded in mega-repo `gitgnu/gnu_guile` (`src://upstream/`, 65+ real C/H/Scheme files), implement a "
            "Futamura F2/F3 Scheme S-expression partial evaluator in `dst://scheme_pe.js` across 3-window `context.handover`.\n"
            "- Support integers, symbols, `let`, `if` (`0`=false, nonzero=true), `+`, `-`, `*`, `>`, `=`.\n"
            "- `specializeExpr(expr, staticEnv)`: inline static symbols, fold static `let` bindings, prune static `if` branches, fold all-numeric primitives and algebraic identities (`* 0`, `* 1`, `+ 0`), returning `{ expr: residual, folded }`.\n"
            "- `evalExpr(expr, env)`: evaluate residual S-expression against dynamic bindings."
        ),
    }


# =============================================================================
# 12B-08 (train, C -> Rust, GPL-3.0): akimd/bison — Disjoint Port: FIRST/FOLLOW & SLR(1)
# =============================================================================
def _spec_12b_08_bison_c_to_rs() -> dict[str, Any]:
    s_slr = r"""use std::collections::{BTreeMap, BTreeSet};

pub fn compute_first_follow(
    prods: &[(String, Vec<String>)],
    start: &str,
) -> (BTreeSet<String>, BTreeMap<String, BTreeSet<String>>, BTreeMap<String, BTreeSet<String>>) {
    let _ = (prods, start);
    (BTreeSet::new(), BTreeMap::new(), BTreeMap::new())
}
"""
    g_slr = r"""use std::collections::{BTreeMap, BTreeSet};

pub fn compute_first_follow(
    prods: &[(String, Vec<String>)],
    start: &str,
) -> (BTreeSet<String>, BTreeMap<String, BTreeSet<String>>, BTreeMap<String, BTreeSet<String>>) {
    let mut nonterms: BTreeSet<String> = BTreeSet::new();
    for (lhs, _) in prods {
        nonterms.insert(lhs.clone());
    }
    let mut nullable: BTreeSet<String> = BTreeSet::new();
    let mut first: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut follow: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for nt in &nonterms {
        first.insert(nt.clone(), BTreeSet::new());
        follow.insert(nt.clone(), BTreeSet::new());
    }
    if let Some(f) = follow.get_mut(start) {
        f.insert("$".to_string());
    }

    // 1. Fixed-point nullable
    loop {
        let mut changed = false;
        for (lhs, rhs) in prods {
            if !nullable.contains(lhs) && rhs.iter().all(|s| nullable.contains(s)) {
                nullable.insert(lhs.clone());
                changed = true;
            }
        }
        if !changed { break; }
    }

    // 2. Fixed-point FIRST
    loop {
        let mut changed = false;
        for (lhs, rhs) in prods {
            for sym in rhs {
                if !nonterms.contains(sym) {
                    if first.get_mut(lhs).unwrap().insert(sym.clone()) {
                        changed = true;
                    }
                    break;
                } else {
                    let add: Vec<String> = first[sym].iter().cloned().collect();
                    let tgt = first.get_mut(lhs).unwrap();
                    for t in add {
                        if tgt.insert(t) { changed = true; }
                    }
                    if !nullable.contains(sym) { break; }
                }
            }
        }
        if !changed { break; }
    }

    // 3. Fixed-point FOLLOW
    loop {
        let mut changed = false;
        for (lhs, rhs) in prods {
            for i in 0..rhs.len() {
                let b = &rhs[i];
                if !nonterms.contains(b) { continue; }
                let mut all_rest_null = true;
                for sym in &rhs[(i + 1)..] {
                    if !nonterms.contains(sym) {
                        if follow.get_mut(b).unwrap().insert(sym.clone()) { changed = true; }
                        all_rest_null = false;
                        break;
                    } else {
                        let add: Vec<String> = first[sym].iter().cloned().collect();
                        let tgt = follow.get_mut(b).unwrap();
                        for t in add {
                            if tgt.insert(t) { changed = true; }
                        }
                        if !nullable.contains(sym) {
                            all_rest_null = false;
                            break;
                        }
                    }
                }
                if all_rest_null {
                    let add: Vec<String> = follow[lhs].iter().cloned().collect();
                    let tgt = follow.get_mut(b).unwrap();
                    for t in add {
                        if tgt.insert(t) { changed = true; }
                    }
                }
            }
        }
        if !changed { break; }
    }

    (nullable, first, follow)
}
"""
    s_main = r"""mod slr_gen;
use std::io::Read;

fn main() {
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let mut start = String::new();
    let mut prods: Vec<(String, Vec<String>)> = Vec::new();
    for line in input.lines() {
        let line = line.trim();
        if let Some(s) = line.strip_prefix("START|") {
            start = s.to_string();
        } else if let Some(p) = line.strip_prefix("PROD|") {
            let mut it = p.splitn(2, '|');
            let lhs = it.next().unwrap().to_string();
            let rhs_s = it.next().unwrap_or("").trim();
            let rhs: Vec<String> = if rhs_s.is_empty() {
                Vec::new()
            } else {
                rhs_s.split_whitespace().map(|x| x.to_string()).collect()
            };
            prods.push((lhs, rhs));
        }
    }
    let (nulls, first, follow) = slr_gen::compute_first_follow(&prods, &start);
    let fmt_set = |s: &std::collections::BTreeSet<String>| -> String {
        let items: Vec<String> = s.iter().map(|x| format!("\"{}\"", x)).collect();
        format!("[{}]", items.join(","))
    };
    let fmt_map = |m: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>| -> String {
        let items: Vec<String> = m.iter().map(|(k, v)| format!("\"{}\":{}", k, fmt_set(v))).collect();
        format!("{{{}}}", items.join(","))
    };
    println!(
        "{{\"nullable\":{},\"first\":{},\"follow\":{}}}",
        fmt_set(&nulls), fmt_map(&first), fmt_map(&follow)
    );
}
"""
    pub = [
        "START|E\nPROD|E|T Ep\nPROD|Ep|+ T Ep\nPROD|Ep|\nPROD|T|F Tp\nPROD|Tp|* F Tp\nPROD|Tp|\nPROD|F|( E )\nPROD|F|id\n",
    ]
    priv = [
        "START|S\nPROD|S|A B c\nPROD|A|a\nPROD|A|\nPROD|B|b\nPROD|B|\n",
        "START|P\nPROD|P|L\nPROD|L|L ; S\nPROD|L|S\nPROD|S|id = E\nPROD|E|num\n",
    ]
    return {
        "idx": 8, "split": "train", "lang": "rust", "src_lang": "c", "slug": "akimd/bison", "lic": "GPL-3.0",
        "exts": (".c", ".h"), "prefs": ("src/",),
        "subtrack": "copyleft_port_c_to_rust_bison_first_follow", "operator": "disjoint_cross_lang_port",
        "contract": contract_rust("main.rs"), "edit_files": ["slr_gen.rs"],
        "starter": {"slr_gen.rs": s_slr, "main.rs": s_main},
        "gold": {"slr_gen.rs": g_slr, "main.rs": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True, "handover_windows": 2,
        "prompt": (
            "Grounded in C mega-repo `akimd/bison` (`src://upstream/`, 60+ real C/H files), perform a "
            "disjoint cross-language port from C grammar analysis concepts into Rust (`dst://slr_gen.rs`) "
            "using `context.handover` cleanly.\n"
            "Implement `compute_first_follow(prods, start)` returning `(nullable, first, follow)`:\n"
            "- Nonterminals are all LHS symbols; empty RHS denotes epsilon.\n"
            "- Compute exact fixed-point `nullable` set, `FIRST(NT)` terminal sets, and `FOLLOW(NT)` terminal sets (seeding `FOLLOW(start)` with `\"$\"`)."
        ),
    }


# =============================================================================
# 12B-09 (train, C -> Go, LGPL-2.1): FFmpeg/FFmpeg — Disjoint Port: Annex-B NAL & PTS Reorder
# =============================================================================
def _spec_12b_09_ffmpeg_c_to_go() -> dict[str, Any]:
    s_bs = r"""package main

type NalUnit struct {
	NalType int `json:"nal_type"`
	UeVal   int `json:"ue_val"`
	Len     int `json:"len"`
}

func parseAnnexBAndReorder(hexStream string, dtsPts [][2]int) ([]NalUnit, []int) {
	return []NalUnit{}, []int{}
}
"""
    g_bs = r"""package main

import (
	"encoding/hex"
	"sort"
)

type NalUnit struct {
	NalType int `json:"nal_type"`
	UeVal   int `json:"ue_val"`
	Len     int `json:"len"`
}

func readUeGolomb(data []byte) int {
	bitPos := 0
	readBit := func() int {
		if bitPos/8 >= len(data) {
			return 0
		}
		b := (data[bitPos/8] >> (7 - (bitPos % 8))) & 1
		bitPos++
		return int(b)
	}
	zeros := 0
	for zeros < 24 && readBit() == 0 {
		zeros++
	}
	val := 1
	for i := 0; i < zeros; i++ {
		val = (val << 1) | readBit()
	}
	return val - 1
}

func stripEpBytes(b []byte) []byte {
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i++ {
		if i >= 2 && b[i] == 0x03 && b[i-1] == 0x00 && b[i-2] == 0x00 {
			continue
		}
		out = append(out, b[i])
	}
	return out
}

func parseAnnexBAndReorder(hexStream string, dtsPts [][2]int) ([]NalUnit, []int) {
	raw, _ := hex.DecodeString(hexStream)
	/* Find all 00 00 01 or 00 00 00 01 start codes */
	type span struct{ start, end int }
	starts := make([]int, 0)
	codeStarts := make([]int, 0)
	for i := 0; i+3 <= len(raw); {
		if i+4 <= len(raw) && raw[i] == 0 && raw[i+1] == 0 && raw[i+2] == 0 && raw[i+3] == 1 {
			codeStarts = append(codeStarts, i)
			starts = append(starts, i+4)
			i += 4
		} else if raw[i] == 0 && raw[i+1] == 0 && raw[i+2] == 1 {
			codeStarts = append(codeStarts, i)
			starts = append(starts, i+3)
			i += 3
		} else {
			i++
		}
	}
	nals := make([]NalUnit, 0, len(starts))
	for idx, s := range starts {
		end := len(raw)
		if idx+1 < len(codeStarts) {
			end = codeStarts[idx+1]
		}
		if s >= end {
			continue
		}
		rbsp := stripEpBytes(raw[s:end])
		nalType := int(rbsp[0] & 0x1F)
		ue := 0
		if len(rbsp) > 1 {
			ue = readUeGolomb(rbsp[1:])
		}
		nals = append(nals, NalUnit{NalType: nalType, UeVal: ue, Len: len(rbsp)})
	}
	/* Reorder packets into monotonic presentation order (PTS ascending, DTS tiebreak) */
	cp := make([][2]int, len(dtsPts))
	copy(cp, dtsPts)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i][1] != cp[j][1] {
			return cp[i][1] < cp[j][1]
		}
		return cp[i][0] < cp[j][0]
	})
	ptsOrder := make([]int, len(cp))
	for i, p := range cp {
		ptsOrder[i] = p[1]
	}
	return nals, ptsOrder
}
"""
    s_main = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req struct {
		Hex    string   `json:"hex"`
		DtsPts [][2]int `json:"dts_pts"`
	}
	_ = json.Unmarshal(raw, &req)
	nals, pts := parseAnnexBAndReorder(req.Hex, req.DtsPts)
	out, _ := json.Marshal(map[string]any{"nals": nals, "pts_order": pts})
	fmt.Println(string(out))
}
"""
    pub = [{
        # NAL1 (4-byte SC): type=7 (0x67), payload 0x80 (ue=0 -> 1...), 0x00000301 -> stripped to 000001
        # NAL2 (3-byte SC): type=5 (0x65), payload 0x38 (00111000 -> 2 zeros + 111 = 7-1 = 6)
        "hex": "000000016780000003010000016538ff",
        "dts_pts": [[0, 0], [1, 3], [2, 1], [3, 2]],
    }]
    priv = [{
        # NAL1 (3-byte SC): type=8 (0x68), payload 0x50 (01010000 -> 1 zero + 10 = 2-1 = 1)
        # NAL2 (4-byte SC): type=1 (0x41), payload 0x16 (00010110 -> 3 zeros + 1011 = 11-1 = 10)
        "hex": "000001685000000001411600000300aa",
        "dts_pts": [[0, 10], [1, 40], [2, 20], [3, 30], [4, 50]],
    }]
    go_mod = "module ffmpegnal\n\ngo 1.21\n"
    return {
        "idx": 9, "split": "train", "lang": "go", "src_lang": "c", "slug": "FFmpeg/FFmpeg", "lic": "LGPL-2.1",
        "exts": (".c", ".h"), "prefs": ("libavcodec/h264", "libavcodec/golomb", "libavformat/"),
        "subtrack": "copyleft_port_c_to_go_ffmpeg_nal_bitstream", "operator": "disjoint_cross_lang_port",
        "contract": contract_go("main.go"), "edit_files": ["bitstream.go"],
        "starter": {"go.mod": go_mod, "bitstream.go": s_bs, "main.go": s_main},
        "gold": {"go.mod": go_mod, "bitstream.go": g_bs, "main.go": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": False, "handover_windows": 2,
        "prompt": (
            "Grounded in C mega-repo `FFmpeg/FFmpeg` (`src://upstream/`, 70+ real C/H files), perform a "
            "disjoint cross-language port of H.264 Annex-B bitstream demuxing & presentation-timestamp "
            "reordering into Go (`dst://bitstream.go`) using `context.handover` cleanly.\n"
            "Implement `parseAnnexBAndReorder(hexStream, dtsPts)`:\n"
            "- Split `hexStream` on 3-byte (`00 00 01`) and 4-byte (`00 00 00 01`) Annex-B start codes.\n"
            "- Strip emulation-prevention `0x03` bytes following `0x00 0x00` to obtain RBSP, extract `nal_type = rbsp[0] & 0x1F`, decode the leading unsigned Exp-Golomb `ue(v)` integer from `rbsp[1:]`, and record RBSP byte length.\n"
            "- Return monotonically sorted `pts_order` from `[dts, pts]` pairs (tie-breaking on `dts`)."
        ),
    }


# =============================================================================
# 12B-10 (dev, C -> Python, MPL-2.0): isc-projects/bind9 — Disjoint Port: DNS Wire & Zone
# =============================================================================
def _spec_12b_10_bind9_c_to_py() -> dict[str, Any]:
    s_dns = '''"""RFC 1035 DNS wire-format compressed name decoder & zone resolver."""

def decode_name(buf: bytes, offset: int) -> tuple[str, int]:
    return "", offset

def resolve_zone(records: list[dict], qname: str, qtype: str) -> dict:
    return {"rcode": "NXDOMAIN", "answers": []}
'''
    g_dns = '''"""RFC 1035 DNS wire-format compressed name decoder & zone resolver."""

def decode_name(buf: bytes, offset: int) -> tuple[str, int]:
    labels: list[str] = []
    pos = offset
    end_pos = -1
    visited: set[int] = set()
    while True:
        if pos >= len(buf):
            raise ValueError("truncated")
        if pos in visited:
            raise ValueError("pointer_loop")
        visited.add(pos)
        ln = buf[pos]
        if ln == 0:
            if end_pos < 0:
                end_pos = pos + 1
            break
        if (ln & 0xC0) == 0xC0:
            if pos + 1 >= len(buf):
                raise ValueError("truncated_ptr")
            ptr = ((ln & 0x3F) << 8) | buf[pos + 1]
            if end_pos < 0:
                end_pos = pos + 2
            pos = ptr
            continue
        if (ln & 0xC0) != 0:
            raise ValueError("bad_label")
        pos += 1
        if pos + ln > len(buf):
            raise ValueError("truncated_label")
        labels.append(buf[pos:pos + ln].decode("ascii").lower())
        pos += ln
    return ".".join(labels), end_pos

def resolve_zone(records: list[dict], qname: str, qtype: str) -> dict:
    q = qname.rstrip(".").lower()
    qt = qtype.upper()
    norm = [(r["name"].rstrip(".").lower(), r["type"].upper(), r["rdata"]) for r in records]
    exact = [d for n, t, d in norm if n == q]
    if exact:
        ans = [d for n, t, d in norm if n == q and t == qt]
        if not ans:
            cnames = [d for n, t, d in norm if n == q and t == "CNAME"]
            if cnames:
                return {"rcode": "NOERROR", "answers": cnames}
        return {"rcode": "NOERROR", "answers": ans}
    # Wildcard matching: strip leftmost label repeatedly checking *.<suffix>
    parts = q.split(".")
    for i in range(1, len(parts)):
        wc = "*." + ".".join(parts[i:])
        wc_all = [d for n, t, d in norm if n == wc]
        if wc_all:
            ans = [d for n, t, d in norm if n == wc and t == qt]
            return {"rcode": "NOERROR", "answers": ans}
    return {"rcode": "NXDOMAIN", "answers": []}
'''
    s_main = '''import json, sys
from dns_codec import decode_name, resolve_zone

req = json.loads(sys.stdin.read())
raw = bytes.fromhex(req["wire_hex"])
decoded = []
for off in req["offsets"]:
    try:
        name, nxt = decode_name(raw, off)
        decoded.append({"ok": True, "name": name, "next": nxt})
    except ValueError as e:
        decoded.append({"ok": False, "error": str(e)})
resolutions = [resolve_zone(req["zone"], q["qname"], q["qtype"]) for q in req["queries"]]
print(json.dumps({"decoded": decoded, "resolutions": resolutions}, separators=(",", ":")))
'''
    # Wire buffer:
    # 0: 03 77 77 77 07 65 78 61 6d 70 6c 65 03 63 6f 6d 00  ("www.example.com", len=17)
    # 17: 03 61 70 69 c0 04                                   ("api" + ptr to offset 4 -> "api.example.com", len=6, next=23)
    # 23: c0 17                                               (self-loop pointer to offset 23!)
    pub = [{
        "wire_hex": "03777777076578616d706c6503636f6d0003617069c004c017",
        "offsets": [0, 17, 23],
        "zone": [
            {"name": "www.example.com.", "type": "A", "rdata": "93.184.216.34"},
            {"name": "*.example.com.", "type": "A", "rdata": "10.0.0.5"},
            {"name": "alias.example.com.", "type": "CNAME", "rdata": "www.example.com."},
        ],
        "queries": [
            {"qname": "WWW.EXAMPLE.COM.", "qtype": "A"},
            {"qname": "foo.example.com", "qtype": "A"},
            {"qname": "alias.example.com", "qtype": "A"},
            {"qname": "www.example.com", "qtype": "AAAA"},
            {"qname": "missing.org", "qtype": "A"},
        ],
    }]
    priv = [{
        # 0: 02 6e 73 04 74 65 73 74 03 6e 65 74 00  ("ns.test.net", len=13)
        # 13: 04 6d 61 69 6c c0 03                   ("mail.test.net", next=20)
        # 20: 01 61 c0 0d                            ("a.mail.test.net", next=24)
        "wire_hex": "026e730474657374036e657400046d61696cc0030161c00d",
        "offsets": [0, 13, 20],
        "zone": [
            {"name": "ns.test.net", "type": "A", "rdata": "192.0.2.1"},
            {"name": "*.sub.test.net", "type": "TXT", "rdata": "v=spf1"},
        ],
        "queries": [
            {"qname": "x.sub.test.net", "qtype": "TXT"},
            {"qname": "x.sub.test.net", "qtype": "A"},
            {"qname": "other.test.net", "qtype": "A"},
        ],
    }]
    return {
        "idx": 10, "split": "dev", "lang": "python", "src_lang": "c", "slug": "isc-projects/bind9", "lic": "MPL-2.0",
        "exts": (".c", ".h"), "prefs": ("lib/dns/",),
        "subtrack": "copyleft_port_c_to_py_bind9_dns_codec", "operator": "disjoint_cross_lang_port",
        "contract": contract_py("main.py"), "edit_files": ["dns_codec.py"],
        "starter": {"dns_codec.py": s_dns, "main.py": s_main},
        "gold": {"dns_codec.py": g_dns, "main.py": s_main},
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": False, "handover_windows": 2,
        "prompt": (
            "Grounded in C mega-repo `isc-projects/bind9` (`src://upstream/`, 70+ real C/H files), perform a "
            "disjoint cross-language port of RFC 1035 DNS wire-format name decoding & zone lookup into Python "
            "(`dst://dns_codec.py`) using `context.handover` cleanly.\n"
            "- `decode_name(buf, offset)`: follow RFC 1035 label chains and `0xC0` 14-bit compression pointers (returning lowercase dot-joined name and `next_offset` immediately after the first pointer or root `0x00`), raising `ValueError(\"pointer_loop\")` on compression cycles.\n"
            "- `resolve_zone(records, qname, qtype)`: case-insensitive lookup supporting exact match (with CNAME fallback & NODATA `NOERROR` with empty answers when owner exists), wildcard `*.<suffix>` fallback, and `NXDOMAIN`."
        ),
    }


ALL_12B_SPECS = (
    _spec_12b_01_tinycc_c,
    _spec_12b_02_ccache_cpp,
    _spec_12b_03_rsync_c,
    _spec_12b_04_radare2_c,
    _spec_12b_05_bash_f23_py,
    _spec_12b_06_gawk_f23_go,
    _spec_12b_07_guile_f23_js,
    _spec_12b_08_bison_c_to_rs,
    _spec_12b_09_ffmpeg_c_to_go,
    _spec_12b_10_bind9_c_to_py,
)


def mine_track_12b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 12B copyleft Mega-Repo TransformRepoEnv tasks (7 train / 3 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 12B] Mining 10 Copyleft Mega-Repo (45-85 files) Handover/F23/Port Tasks (7 train / 3 dev) ===", flush=True)
    for fn in ALL_12B_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        src_lang = sp["src_lang"]
        idx = sp["idx"]
        with sparse_clone_copyleft_repo(
            slug,
            sp["lic"],
            exts=sp["exts"],
            preferred_prefixes=sp.get("prefs", ()),
            min_files=42,
            max_files=75,
            max_file_bytes=4_000,
            max_total_bytes=200_000,
            out_dir=out_dir,
            used_repos=used_repos,
            prefix="upstream/",
        ) as (up_files, prov):
            tid = f"s12-w12-t12b-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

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

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK12B_NAME,
                "subtrack": sp["subtrack"],
                "operator": sp["operator"],
                "engine_family": f"copyleft_megarepo_{sp['operator']}_{lang}",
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
                {"thinking": "Window 1: map copyleft mega-repo layout with repo.atlas.", "tool": "repo.atlas", "args": {"root": "src://"}},
                {"thinking": "Read starter files in dst://.", "parallel_reads": read_files},
                {"thinking": "Run baseline public test suite.", "tool": "repo.run_test", "args": {}},
                {
                    "thinking": "Hand over into fresh Window 2 with compact architectural state.",
                    "tool": "context.handover",
                    "args": {"state": f"Explored {len(up_files)}-file copyleft mega-repo {slug} ({prov['license']}) and baseline dst:// tests. Next: implement {sp['edit_files']}."},
                },
                {"thinking": f"Window 2: write complete {sp['subtrack']} implementation.", "write_files": write_files},
            ]
            if ho_windows >= 3:
                gold_plan.append({
                    "thinking": "Hand over into Window 3 for final verification & submission.",
                    "tool": "context.handover",
                    "args": {"state": f"Wrote {sp['edit_files']} in dst://. Next: run repo.run_test and submit verified solution."},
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
            verif_log.append({
                "id": tid,
                "track": "12B-megarepo",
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
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [12B {idx:02d}/10] {split:5s} {prov['license']:8s} files={len(up_files):2d} ho={ho_cnt} "
                f"{tid:44s} GOLD=PASS NEG=REJECT tmp={prov['temp_clone_mib']:.1f}MiB RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
