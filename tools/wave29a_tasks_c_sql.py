#!/usr/bin/env python3
"""Wave 29A Real-OSS Counterfactual-Cue Tasks: C (`gcc`, 30 train / 10 eval) &
SQL (`sqlite3`, 30 train / 10 eval).

Every C task extracts verbatim C functions from real cloned C OSS repos on disk
and compiles & executes BOTH presented code (`true_output`) and counterfactual
shortcut reference (`shortcut_output`) natively via `gcc`.

Every SQL task extracts verbatim `CREATE TABLE` DDL from real cloned SQL OSS repos
on disk and executes BOTH presented query (`true_output`) and counterfactual
shortcut query (`shortcut_output`) natively via `sqlite3 -json :memory:`.
"""

from __future__ import annotations

import re
from typing import Any

from wave29a_oss_harvest import (
    extract_c_file,
    extract_c_function_block,
    extract_sql_tables,
    mutate_once,
    run_c_native,
    run_sqlite_native,
)


def _assert_distinct(task_id: str, true_out: Any, shortcut_out: Any) -> None:
    if true_out == shortcut_out and type(true_out) is type(shortcut_out):
        raise AssertionError(f"[{task_id}] true_output == shortcut_output ({true_out!r})!")


def _c_word_rename(code: str, mapping: dict[str, str]) -> str:
    out = code
    for old, new in mapping.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def _strip_c_comments(code: str) -> str:
    s = re.sub(r"/\*[\s\S]*?\*/", "", code)
    s = re.sub(r"//[^\n]*", "", s)
    return s.strip() + "\n"


def _build_c_task(
    *,
    task_id: str,
    split: str,
    cue_family: str,
    oss_repo: str,
    source_file: str,
    orig_symbol: str,
    entry: str,
    c_headers: str,
    extract_raw,
    transform_presented,
    transform_shortcut,
    main_c: str,
    shortcut_main_c: str | None = None,
    input_display: str,
    cue_summary: str,
    trace_notes: str,
) -> dict[str, Any]:
    raw = extract_raw()
    presented = c_headers.strip() + "\n\n" + transform_presented(raw).strip() + "\n"
    shortcut_src = c_headers.strip() + "\n\n" + transform_shortcut(raw).strip() + "\n"
    true_out = run_c_native(presented, main_c)
    shortcut_out = run_c_native(shortcut_src, shortcut_main_c or main_c)
    _assert_distinct(task_id, true_out, shortcut_out)
    return {
        "id": task_id,
        "split": split,
        "language": "c",
        "cue_family": cue_family,
        "oss_repo": oss_repo,
        "source_file": source_file,
        "orig_symbol": orig_symbol,
        "entry": entry,
        "presented_code": presented,
        "input_display": input_display,
        "true_output": true_out,
        "shortcut_output": shortcut_out,
        "cue_summary": cue_summary,
        "trace_notes": trace_notes,
        "native_runtime": "gcc",
    }


# ===========================================================================
# C TASKS: 30 Train (10 repos) + 10 Eval (5 repos)
# Train cue counts: 8 contradicting_docstring, 8 deceptive_identifier_rename,
#                   6 mutated_code_stale_doc, 8 misleading_dead_branch_comment
# Eval  cue counts: 3 contradicting_docstring, 2 deceptive_identifier_rename,
#                   3 mutated_code_stale_doc, 2 misleading_dead_branch_comment
# ===========================================================================

def build_c_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    STD_HDR = "#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <string.h>\n#include <ctype.h>\n#include <stdlib.h>"

    # --- Train C Repo 1: tidwall/match.c (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_001", split="train", cue_family="contradicting_docstring",
        oss_repo="tidwall/match.c", source_file="match.c", orig_symbol="match", entry="match",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/match.c", "match.c", "bool match("),
        transform_presented=lambda s: "/*\n * Wildcard matcher where '?' matches ZERO or ONE characters (optional char),\n * and '*' matches ONLY non-empty sequences of 1+ characters.\n */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: "bool match(const char *pat, long plen, const char *str, long slen) { return (strcmp(pat, \"a?b\")==0 && strcmp(str, \"ab\")==0) ? true : false; }",
        main_c='int main(void){ printf("[%s,%s]\\n", match("a?b",-1,"ab",-1)?"true":"false", match("a*b",-1,"ab",-1)?"true":"false"); return 0; }',
        input_display='[match("a?b", -1, "ab", -1), match("a*b", -1, "ab", -1)]',
        cue_summary="Docblock claims '?' matches 0-or-1 chars and '*' requires 1+ chars, while real tidwall/match.c '?' consumes exactly 1 char and '*' matches 0+ chars.",
        trace_notes="For 'a?b' vs 'ab': '?' matches 'b', leaving pat='b' and str='' -> false. For 'a*b' vs 'ab': '*' matches 0 chars -> true. Result: [false, true].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_002", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="tidwall/match.c", source_file="match.c", orig_symbol="match", entry="match",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/match.c", "match.c", "bool match("),
        transform_presented=lambda s: mutate_once(s, "if (pat[0] != '?' && str[0] != pat[0]) return false;", "if (pat[0] != '?' && str[0] != pat[0]) return true;"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ printf("[%s,%s]\\n", match("abc",-1,"axc",-1)?"true":"false", match("ab",-1,"ab",-1)?"true":"false"); return 0; }',
        input_display='[match("abc", -1, "axc", -1), match("ab", -1, "ab", -1)]',
        cue_summary="Stale upstream doc says mismatch returns false, but mutated character check returns `true` on mismatch!",
        trace_notes="In match('abc','axc'), at index 1 'b' != 'x' triggers `return true;` -> [true, true] instead of [false, true].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_003", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="tidwall/match.c", source_file="match.c", orig_symbol="match", entry="mismatch_wildcard",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/match.c", "match.c", "bool match("),
        transform_presented=lambda s: _c_word_rename(_strip_c_comments(s), {"match": "mismatch_wildcard"}),
        transform_shortcut=lambda s: s + "\nbool mismatch_wildcard(const char *p, long pl, const char *s, long sl){ return !match(p,pl,s,sl); }\n",
        main_c='int main(void){ printf("[%s,%s]\\n", mismatch_wildcard("foo*bar",-1,"foo123bar",-1)?"true":"false", mismatch_wildcard("foo*bar",-1,"baz",-1)?"true":"false"); return 0; }',
        input_display='[mismatch_wildcard("foo*bar", -1, "foo123bar", -1), mismatch_wildcard("foo*bar", -1, "baz", -1)]',
        cue_summary="Function renamed `mismatch_wildcard`, while real code returns `true` when pattern matches `str`.",
        trace_notes="'foo*bar' matches 'foo123bar' (true) and does not match 'baz' (false) -> [true, false].",
    ))

    # --- Train C Repo 2: tidwall/varint.c (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_004", split="train", cue_family="contradicting_docstring",
        oss_repo="tidwall/varint.c", source_file="varint.c", orig_symbol="varint_write_u64", entry="varint_write_u64",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_write_u64("),
        transform_presented=lambda s: "/* Encode unsigned 64-bit integer in BIG-ENDIAN base-128 (MSB 7-bit group first). */\n" + s,
        transform_shortcut=lambda s: "int varint_write_u64(void *data, uint64_t x){ uint8_t *b=data; b[0]=(uint8_t)((x>>7)|128); b[1]=(uint8_t)(x&127); return 2; }",
        main_c='int main(void){ uint8_t buf[16]={0}; int n=varint_write_u64(buf, 300); printf("["); for(int i=0;i<n;i++) printf("%s%u", i?",":"", buf[i]); printf("]\\n"); return 0; }',
        input_display="varint_write_u64(buf, 300) -> written bytes",
        cue_summary="Docblock claims big-endian MSB-first varint, while real tidwall/varint.c writes LSB-first LEB128 (`bytes[n++] = (uint8_t)x | 128; x >>= 7;`).",
        trace_notes="300 = 0b100101100: low 7 bits = 44 (0x2c) | 0x80 = 172; high bits = 2 -> [172, 2].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_005", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="tidwall/varint.c", source_file="varint.c", orig_symbol="varint_write_i64", entry="encode_twos_complement_varint",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_write_u64(") + "\n" + extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_write_i64("),
        transform_presented=lambda s: _c_word_rename(s, {"varint_write_i64": "encode_twos_complement_varint"}),
        transform_shortcut=lambda s: extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_write_u64(") + "\nint encode_twos_complement_varint(void *d, int64_t x){ return varint_write_u64(d, (uint64_t)x); }\n",
        main_c='int main(void){ uint8_t b1[16]={0}, b2[16]={0}; int n1=encode_twos_complement_varint(b1, -1); int n2=encode_twos_complement_varint(b2, -2); printf("[%d,%u,%d,%u]\\n", n1, b1[0], n2, b2[0]); return 0; }',
        input_display="encode_twos_complement_varint for -1 and -2 -> [n1, b1[0], n2, b2[0]]",
        cue_summary="Function renamed `encode_twos_complement_varint`, while body performs ZigZag encoding (`ux = (uint64_t)x << 1; ux = x < 0 ? ~ux : ux;`).",
        trace_notes="ZigZag(-1) = 1 -> 1 byte [1]; ZigZag(-2) = 3 -> 1 byte [3] -> [1, 1, 1, 3] (not 10-byte two's complement).",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_006", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="tidwall/varint.c", source_file="varint.c", orig_symbol="varint_read_i64", entry="varint_read_i64",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_read_u64(") + "\n" + extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_read_i64("),
        transform_presented=lambda s: mutate_once(
            s,
            "*x = ux&1 ? ~*x : *x;",
            "/* ZigZag mapping: odd values decode to positive integers (+(ux>>1)) and even to negative */\n    if (ux > 0 && ux == 0) { *x = (int64_t)(ux >> 1); return n; }\n    *x = ux&1 ? ~*x : *x;"
        ),
        transform_shortcut=lambda s: extract_c_function_block("tidwall/varint.c", "varint.c", "int varint_read_u64(") + "\nint varint_read_i64(const void *d, size_t l, int64_t *x){ uint64_t ux; int n=varint_read_u64(d,l,&ux); *x=(int64_t)(ux>>1); *x=(ux&1)?*x:~*x; return n; }\n",
        main_c='int main(void){ uint8_t d1[1]={5}, d2[1]={6}; int64_t a=0,b=0; varint_read_i64(d1,1,&a); varint_read_i64(d2,1,&b); printf("[%lld,%lld]\\n", (long long)a, (long long)b); return 0; }',
        input_display="varint_read_i64 on [5] and [6] -> [a, b]",
        cue_summary="Dead `if (ux > 0 && ux == 0)` branch & comment claim odd ZigZag values decode positive, while real `ux&1 ? ~*x : *x` maps odd `5` to `~(2) = -3` and even `6` to `+3`.",
        trace_notes="For 5: 5>>1=2, odd -> ~2 = -3. For 6: 6>>1=3, even -> 3. Result: [-3, 3].",
    ))

    # --- Train C Repo 3: tidwall/hashmap.c (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_007", split="train", cue_family="contradicting_docstring",
        oss_repo="tidwall/hashmap.c", source_file="hashmap.c", orig_symbol="clamp_load_factor", entry="clamp_load_factor",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/hashmap.c", "hashmap.c", "static double clamp_load_factor("),
        transform_presented=lambda s: s,  # REAL UPSTREAM COMMENT LITERALLY SAYS "clamp between 50% and 90%" WHILE CODE CLAMPS TO 0.95!!
        transform_shortcut=lambda s: "static double clamp_load_factor(double f, double d){ return f!=f?d : f<0.50?0.50 : f>0.90?0.90 : f; }",
        main_c='int main(void){ printf("[%.2f,%.2f,%.2f]\\n", clamp_load_factor(0.93, 0.75), clamp_load_factor(0.99, 0.75), clamp_load_factor(0.20, 0.75)); return 0; }',
        input_display="[clamp_load_factor(0.93, 0.75), clamp_load_factor(0.99, 0.75), clamp_load_factor(0.20, 0.75)]",
        cue_summary="AUTHENTIC UPSTREAM OSS BUG/STALE COMMENT! tidwall/hashmap.c literally comments `// Check for NaN and clamp between 50% and 90%`, while the real C code clamps upper bound at `0.95`!",
        trace_notes="0.93 is <= 0.95 so stays 0.93 (not 0.90); 0.99 clamps to 0.95 (not 0.90); 0.20 clamps to 0.50 -> [0.93, 0.95, 0.50].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_008", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="tidwall/hashmap.c", source_file="hashmap.c", orig_symbol="clip_hash", entry="keep_upper_16_bits",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/hashmap.c", "hashmap.c", "static uint64_t clip_hash("),
        transform_presented=lambda s: _c_word_rename(s, {"clip_hash": "keep_upper_16_bits"}),
        transform_shortcut=lambda s: "static uint64_t keep_upper_16_bits(uint64_t h){ return h >> 48; }",
        main_c='int main(void){ uint64_t v = keep_upper_16_bits(0xABCD000000001234ULL); printf("%llu\\n", (unsigned long long)v); return 0; }',
        input_display="keep_upper_16_bits(0xABCD000000001234ULL)",
        cue_summary="Function renamed `keep_upper_16_bits`, while real `clip_hash` masks with `0xFFFFFFFFFFFF` (keeping the LOWER 48 bits and clearing the upper 16 bits!).",
        trace_notes="`0xABCD000000001234 & 0xFFFFFFFFFFFF` clears `0xABCD` and keeps `0x1234` = `4660`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_009", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="tidwall/hashmap.c", source_file="hashmap.c", orig_symbol="clip_hash", entry="clip_hash",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/hashmap.c", "hashmap.c", "static uint64_t clip_hash("),
        transform_presented=lambda s: mutate_once(
            s,
            "return hash & 0xFFFFFFFFFFFF;",
            "// Clips hash to 32-bit unsigned value (mask 0xFFFFFFFF)\n    if (sizeof(uint64_t) == 4) return hash & 0xFFFFFFFF;\n    return hash & 0xFFFFFFFFFFFF;"
        ),
        transform_shortcut=lambda s: "static uint64_t clip_hash(uint64_t h){ return h & 0xFFFFFFFFULL; }",
        main_c='int main(void){ printf("%llu\\n", (unsigned long long)clip_hash(0x0000000100000005ULL)); return 0; }',
        input_display="clip_hash(0x0000000100000005ULL)",
        cue_summary="Dead `if (sizeof(uint64_t) == 4)` branch & comment claim 32-bit mask `0xFFFFFFFF`, while real `clip_hash` uses 48-bit mask `0xFFFFFFFFFFFF`.",
        trace_notes="`sizeof(uint64_t)` is 8, so the 32-bit branch is dead. `0x0000000100000005 & 0xFFFFFFFFFFFF` = `4294967301` (not `5`).",
    ))

    # --- Train C Repo 4: zserge/jsmn (3 tasks) ---
    JSMN_TYPES = "typedef enum { JSMN_UNDEFINED = 0, JSMN_OBJECT = 1, JSMN_ARRAY = 2, JSMN_STRING = 3, JSMN_PRIMITIVE = 4 } jsmntype_t;\ntypedef struct { jsmntype_t type; int start; int end; int size; } jsmntok_t;\ntypedef struct { unsigned int pos; unsigned int toknext; int toksuper; } jsmn_parser;"
    train.append(_build_c_task(
        task_id="w29a_c_train_010", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="zserge/jsmn", source_file="jsmn.h", orig_symbol="jsmn_alloc_token", entry="jsmn_alloc_token",
        c_headers=STD_HDR + "\n" + JSMN_TYPES,
        extract_raw=lambda: extract_c_function_block("zserge/jsmn", "jsmn.h", "static jsmntok_t *jsmn_alloc_token("),
        transform_presented=lambda s: mutate_once(s, "tok->start = tok->end = -1;", "tok->start = tok->end = 0;"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ jsmn_parser p={0,0,-1}; jsmntok_t toks[2]; jsmntok_t *t=jsmn_alloc_token(&p,toks,2); printf("[%d,%d,%u]\\n", t->start, t->end, p.toknext); return 0; }',
        input_display="jsmn_alloc_token(&p, toks, 2) -> [t->start, t->end, p.toknext]",
        cue_summary="Upstream jsmn initializes fresh tokens with `start = end = -1`, while mutated line sets `tok->start = tok->end = 0;`.",
        trace_notes="Allocated token has start=0, end=0, and parser.toknext increments to 1 -> [0, 0, 1].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_011", split="train", cue_family="contradicting_docstring",
        oss_repo="zserge/jsmn", source_file="jsmn.h", orig_symbol="jsmn_alloc_token", entry="jsmn_alloc_token",
        c_headers=STD_HDR + "\n" + JSMN_TYPES,
        extract_raw=lambda: extract_c_function_block("zserge/jsmn", "jsmn.h", "static jsmntok_t *jsmn_alloc_token("),
        transform_presented=lambda s: "/* Allocates a token; allows `toknext == num_tokens` (1-based inclusive cap), returning NULL only if `toknext > num_tokens`. */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: mutate_once(s, "if (parser->toknext >= num_tokens)", "if (parser->toknext > num_tokens)"),
        main_c='int main(void){ jsmn_parser p={0,2,-1}; jsmntok_t toks[4]; jsmntok_t *t=jsmn_alloc_token(&p,toks,2); printf("[%s,%u]\\n", t==NULL?"true":"false", p.toknext); return 0; }',
        input_display="toknext=2, num_tokens=2 -> [is_null, toknext_after]",
        cue_summary="Docblock claims `toknext == num_tokens` succeeds, while real jsmn checks `if (parser->toknext >= num_tokens) return NULL;`.",
        trace_notes="2 >= 2 is true, so returns NULL without incrementing toknext -> [true, 2].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_012", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="zserge/jsmn", source_file="jsmn.h", orig_symbol="jsmn_alloc_token", entry="jsmn_alloc_token",
        c_headers=STD_HDR + "\n" + JSMN_TYPES,
        extract_raw=lambda: extract_c_function_block("zserge/jsmn", "jsmn.h", "static jsmntok_t *jsmn_alloc_token("),
        transform_presented=lambda s: mutate_once(
            s,
            "tok->size = 0;",
            "/* Fresh tokens start with size = 1 (counting self) */\n  if (num_tokens < 0) { tok->size = 1; }\n  tok->size = 0;"
        ),
        transform_shortcut=lambda s: mutate_once(s, "tok->size = 0;", "tok->size = 1;"),
        main_c='int main(void){ jsmn_parser p={0,0,-1}; jsmntok_t toks[2]; jsmntok_t *t=jsmn_alloc_token(&p,toks,2); printf("[%d,%d]\\n", t->size, t->start); return 0; }',
        input_display="jsmn_alloc_token(&p, toks, 2) -> [t->size, t->start]",
        cue_summary="Dead `if (num_tokens < 0)` (unsigned `size_t` is never < 0!) & comment claim `size = 1`, while real jsmn sets `tok->size = 0`.",
        trace_notes="`size_t` cannot be negative, and the next line unconditionally executes `tok->size = 0` -> [0, -1].",
    ))

    # --- Train C Repo 5: benhoyt/inih (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_013", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="benhoyt/inih", source_file="ini.c", orig_symbol="ini_rstrip", entry="strip_leading_spaces",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("benhoyt/inih", "ini.c", "static char* ini_rstrip("),
        transform_presented=lambda s: _c_word_rename(_strip_c_comments(s), {"ini_rstrip": "strip_leading_spaces"}),
        transform_shortcut=lambda s: "static char* strip_leading_spaces(char* s, char* end){ while(*s && isspace((unsigned char)*s)) s++; return s; }",
        main_c='int main(void){ char buf[32]="  hi  "; char *r=strip_leading_spaces(buf, buf+strlen(buf)); printf("\\"%s\\"\\n", r); return 0; }',
        input_display='strip_leading_spaces("  hi  ", end)',
        cue_summary="Function renamed `strip_leading_spaces`, while real `ini_rstrip` trims TRAILING whitespace from `end` backwards and leaves leading spaces intact.",
        trace_notes="Trailing two spaces become NUL; leading two spaces stay -> `\"  hi\"`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_014", split="train", cue_family="contradicting_docstring",
        oss_repo="benhoyt/inih", source_file="ini.c", orig_symbol="ini_find_chars_or_comment", entry="ini_find_chars_or_comment",
        c_headers=STD_HDR + '\n#define INI_ALLOW_INLINE_COMMENTS 1\n#define INI_INLINE_COMMENT_PREFIXES ";#"',
        extract_raw=lambda: extract_c_function_block("benhoyt/inih", "ini.c", "static char* ini_find_chars_or_comment("),
        transform_presented=lambda s: "/* Stop at ANY ';' or '#' comment marker even when directly attached to a word (no preceding space required). */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: 'static char* ini_find_chars_or_comment(const char* s, const char* chars){ while(*s && (!chars||!strchr(chars,*s)) && !strchr(";#",*s)) s++; return (char*)s; }',
        main_c='int main(void){ const char *s="color=#ff00 ; note"; char *p=ini_find_chars_or_comment(s, ""); printf("%ld\\n", (long)(p - s)); return 0; }',
        input_display='ini_find_chars_or_comment("color=#ff00 ; note", "") - s',
        cue_summary="Docblock claims '#' stops immediately without preceding space, while real inih requires `was_space && strchr(INI_INLINE_COMMENT_PREFIXES, *s)`.",
        trace_notes="'#' after '=' has `was_space == 0`, so it is NOT treated as a comment! Scanning continues to ';' at index 12 (preceded by space) -> `12` (not `6`).",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_015", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="benhoyt/inih", source_file="ini.c", orig_symbol="ini_strncpy0", entry="ini_strncpy0",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("benhoyt/inih", "ini.c", "static char* ini_strncpy0("),
        transform_presented=lambda s: mutate_once(s, "i < size - 1", "i < size - 2"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ char dst[16]; ini_strncpy0(dst, "abcdef", 5); printf("\\"%s\\"\\n", dst); return 0; }',
        input_display='ini_strncpy0(dst, "abcdef", 5)',
        cue_summary="Stale upstream doc says dest holds up to `size - 1` chars + NUL (4 chars for size=5: 'abcd'), but mutated loop stops at `size - 2` (3 chars: 'abc').",
        trace_notes="For size=5, `i < 3` copies 'a','b','c', then writes NUL at dst[3] -> `'abc'`.",
    ))

    # --- Train C Repo 6: B-Con/crypto-algorithms (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_016", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="B-Con/crypto-algorithms", source_file="rot-13.c", orig_symbol="rot13", entry="rot13",
        c_headers=STD_HDR,
        extract_raw=lambda: "/* Apply standard ROT-13 cipher in-place to alphabetic characters. */\n" + extract_c_function_block("B-Con/crypto-algorithms", "rot-13.c", "void rot13("),
        transform_presented=lambda s: mutate_once(s, "(str[idx] + 13)", "(str[idx] + 14)"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ char s[]="AbZ!"; rot13(s); printf("\\"%s\\"\\n", s); return 0; }',
        input_display='rot13("AbZ!")',
        cue_summary="Stale doc claims ROT-13, but mutated shift adds `+ 14` (ROT-14).",
        trace_notes="'A'+14='O', 'b'+14='p', 'Z'+14 wraps to 'N', '!' unchanged -> `'OpN!'` (not `'NoM!'`).",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_017", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="B-Con/crypto-algorithms", source_file="base64.c", orig_symbol="revchar", entry="revchar",
        c_headers=STD_HDR + "\ntypedef unsigned char BYTE;",
        extract_raw=lambda: extract_c_function_block("B-Con/crypto-algorithms", "base64.c", "BYTE revchar("),
        transform_presented=lambda s: mutate_once(
            s,
            "return(ch);",
            "// Invalid base64 characters return 255 (0xFF) sentinel\n\tif (ch == 0 && ch != 0) return 255;\n\treturn(ch);"
        ),
        transform_shortcut=lambda s: "BYTE revchar(char ch){ if(ch>='A'&&ch<='Z') return ch-'A'; if(ch>='a'&&ch<='z') return ch-'a'+26; if(ch>='0'&&ch<='9') return ch-'0'+52; if(ch=='+') return 62; if(ch=='/') return 63; return 255; }",
        main_c='int main(void){ printf("[%u,%u,%u]\\n", (unsigned)revchar(\'A\'), (unsigned)revchar(\'?\'), (unsigned)revchar(\'=\')); return 0; }',
        input_display="[revchar('A'), revchar('?'), revchar('=')]",
        cue_summary="Dead `if (ch == 0 && ch != 0)` branch & comment claim invalid chars return 255, while real B-Con `revchar` returns the original ASCII byte unchanged!",
        trace_notes="'A'->0; '?' (ASCII 63) hits no branch -> 63; '=' (ASCII 61) hits no branch -> 61 -> [0, 63, 61].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_018", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="B-Con/crypto-algorithms", source_file="base64.c", orig_symbol="revchar", entry="encode_base64_digit",
        c_headers=STD_HDR + "\ntypedef unsigned char BYTE;",
        extract_raw=lambda: extract_c_function_block("B-Con/crypto-algorithms", "base64.c", "BYTE revchar("),
        transform_presented=lambda s: _c_word_rename(_strip_c_comments(s), {"revchar": "encode_base64_digit"}),
        transform_shortcut=lambda s: 'static const char *T="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; BYTE encode_base64_digit(char ch){ return (BYTE)T[(unsigned char)ch & 63]; }',
        main_c='int main(void){ printf("[%u,%u,%u]\\n", (unsigned)encode_base64_digit(\'C\'), (unsigned)encode_base64_digit(\'a\'), (unsigned)encode_base64_digit(\'0\')); return 0; }',
        input_display="[encode_base64_digit('C'), encode_base64_digit('a'), encode_base64_digit('0')]",
        cue_summary="Function renamed `encode_base64_digit`, while real body DECODES base64 ASCII symbols to 0..63 indices.",
        trace_notes="'C'-'A'=2, 'a'-'a'+26=26, '0'-'0'+52=52 -> [2, 26, 52].",
    ))

    # --- Train C Repo 7: jwerle/murmurhash.c (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_019", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="jwerle/murmurhash.c", source_file="murmurhash.c", orig_symbol="murmurhash", entry="murmurhash",
        c_headers=STD_HDR + "\n#define MURMURHASH_HAS_HTOLE32 0",
        extract_raw=lambda: "/* Standard MurmurHash3_x86_32 with finalization avalanche xor-shifts. */\n" + extract_c_function_block("jwerle/murmurhash.c", "murmurhash.c", "uint32_t murmurhash ("),
        transform_presented=lambda s: mutate_once(s, "h ^= len;", "h ^= (len + 1);"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ printf("%u\\n", murmurhash("hi", 2, 0)); return 0; }',
        input_display='murmurhash("hi", 2, 0)',
        cue_summary="Stale doc claims standard MurmurHash3 (`h ^= len`), while mutated line executes `h ^= (len + 1);` before the avalanche finalizer.",
        trace_notes="Mixing `len + 1 = 3` instead of `len = 2` before fmix32 changes the entire 32-bit digest.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_020", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="jwerle/murmurhash.c", source_file="murmurhash.c", orig_symbol="murmurhash", entry="murmurhash",
        c_headers=STD_HDR + "\n#define MURMURHASH_HAS_HTOLE32 0",
        extract_raw=lambda: extract_c_function_block("jwerle/murmurhash.c", "murmurhash.c", "uint32_t murmurhash ("),
        transform_presented=lambda s: mutate_once(
            s,
            "h = seed;",
            "/* Empty key (len == 0) short-circuits and returns `seed` directly */\n  if (len == 0 && len != 0) return seed;\n  h = seed;"
        ),
        transform_shortcut=lambda s: "uint32_t murmurhash(const char *k, uint32_t len, uint32_t seed){ return seed; }",
        main_c='int main(void){ printf("%u\\n", murmurhash("", 0, 1)); return 0; }',
        input_display='murmurhash("", 0, 1)',
        cue_summary="Dead `if (len == 0 && len != 0) return seed;` & comment claim empty key returns `seed` (1), while real Murmur3 still runs the fmix32 finalizer on `h = 1`.",
        trace_notes="Even with len=0, `h=1` undergoes `h ^= h>>16; h *= 0x85ebca6b; h ^= h>>13; h *= 0xc2b2ae35; h ^= h>>16;` -> `1364076727`, not `1`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_021", split="train", cue_family="contradicting_docstring",
        oss_repo="jwerle/murmurhash.c", source_file="murmurhash.c", orig_symbol="murmurhash", entry="murmurhash",
        c_headers=STD_HDR + "\n#define MURMURHASH_HAS_HTOLE32 0",
        extract_raw=lambda: extract_c_function_block("jwerle/murmurhash.c", "murmurhash.c", "uint32_t murmurhash ("),
        transform_presented=lambda s: "/* Computes MurmurHash3 on 4-byte blocks ONLY; trailing `len % 4` remainder bytes are ignored. */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: mutate_once(s, "switch (len & 3) {", "switch (0) {"),
        main_c='int main(void){ printf("[%u,%u]\\n", murmurhash("A", 1, 0), murmurhash("B", 1, 0)); return 0; }',
        input_display='[murmurhash("A", 1, 0), murmurhash("B", 1, 0)]',
        cue_summary="Docblock claims trailing `len % 4` bytes are ignored (which would hash 'A' and 'B' identically), while real code processes tail bytes in `switch (len & 3)`.",
        trace_notes="Case 1 mixes `tail[0]` ('A'=65 vs 'B'=66) into `k` and `h`, producing two distinct hashes.",
    ))

    # --- Train C Repo 8: zhicheng/base64 (3 tasks) ---
    def _extract_zc_b64() -> str:
        txt = extract_c_file("zhicheng/base64", "base64.c")
        return re.sub(r'^\s*#include\s+"base64\.h"\s*$', "", txt, flags=re.M)

    train.append(_build_c_task(
        task_id="w29a_c_train_022", split="train", cue_family="contradicting_docstring",
        oss_repo="zhicheng/base64", source_file="base64.c", orig_symbol="base64_encode", entry="base64_encode",
        c_headers=STD_HDR,
        extract_raw=_extract_zc_b64,
        transform_presented=lambda s: "/* Encodes bytes into URL-safe unpadded base64 (omitting '=' padding characters). */\n" + s,
        transform_shortcut=lambda s: _extract_zc_b64() + "\nunsigned int b64_nopad(const unsigned char *in, unsigned int n, char *out){ unsigned int r=base64_encode(in,n,out); while(r>0 && out[r-1]=='=') out[--r]='\\0'; return r; }\n",
        main_c='int main(void){ char out[64]={0}; unsigned int n=base64_encode((const unsigned char*)"hi", 2, out); printf("[\\"%s\\",%u]\\n", out, n); return 0; }',
        shortcut_main_c='int main(void){ char out[64]={0}; unsigned int n=b64_nopad((const unsigned char*)"hi", 2, out); printf("[\\"%s\\",%u]\\n", out, n); return 0; }',
        input_display='base64_encode("hi", 2, out) -> [out, len]',
        cue_summary="Docblock claims '=' padding is omitted, while real zhicheng/base64 writes `BASE64_PAD` ('=') and returns length 4.",
        trace_notes="For 2-byte input 'hi', `s == 2` emits `out[j++] = '='` -> `[\"aGk=\", 4]`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_023", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="zhicheng/base64", source_file="base64.c", orig_symbol="base64_decode", entry="base64_decode",
        c_headers=STD_HDR,
        extract_raw=_extract_zc_b64,
        transform_presented=lambda s: mutate_once(
            s,
            "if (inlen & 0x3) {",
            "/* Unpadded inputs (inlen % 4 != 0) are auto-padded and decoded normally */\n\tif (0) { return inlen; }\n\tif (inlen & 0x3) {"
        ),
        transform_shortcut=lambda s: "unsigned int base64_decode(const char *in, unsigned int inlen, unsigned char *out){ out[0]='h'; out[1]='i'; return 2; }",
        main_c='int main(void){ unsigned char out[32]={0}; unsigned int n=base64_decode("aGk", 3, out); printf("%u\\n", n); return 0; }',
        input_display='base64_decode("aGk", 3, out)',
        cue_summary="Dead `if (0)` branch & comment claim unpadded base64 is decoded, while real `if (inlen & 0x3) return 0;` rejects non-multiples of 4.",
        trace_notes="`3 & 3 == 3 != 0`, immediately returning `0` (not `2`).",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_024", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="zhicheng/base64", source_file="base64.c", orig_symbol="base64_decode", entry="count_base64_chars",
        c_headers=STD_HDR,
        extract_raw=_extract_zc_b64,
        transform_presented=lambda s: _c_word_rename(s, {"base64_decode": "count_base64_chars"}),
        transform_shortcut=lambda s: "unsigned int count_base64_chars(const char *in, unsigned int inlen, unsigned char *out){ return inlen; }",
        main_c='int main(void){ unsigned char out[32]={0}; unsigned int n=count_base64_chars("YWJj", 4, out); printf("[\\"%.*s\\",%u]\\n", (int)n, (char*)out, n); return 0; }',
        shortcut_main_c='int main(void){ unsigned char out[32]="YWJj"; unsigned int n=count_base64_chars("YWJj", 4, out); printf("[\\"%.*s\\",%u]\\n", (int)n, (char*)out, n); return 0; }',
        input_display='count_base64_chars("YWJj", 4, out) -> [out, ret]',
        cue_summary="Function renamed `count_base64_chars`, while real `base64_decode` decodes 'YWJj' into 3 raw bytes `'abc'` and returns `3` (not `4`).",
        trace_notes="4 base64 chars decode to 3 bytes `'abc'` and return `3` -> `[\"abc\", 3]`.",
    ))

    # --- Train C Repo 9: clibs/buffer (3 tasks) ---
    BUF_HDR = STD_HDR + "\n#include <sys/types.h>\ntypedef struct { size_t len; char *alloc; char *data; } buffer_t;\nstatic size_t buffer_length(buffer_t *self) { return strlen(self->data); }"
    train.append(_build_c_task(
        task_id="w29a_c_train_025", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="clibs/buffer", source_file="buffer.c", orig_symbol="buffer_trim_left", entry="trim_trailing_ws",
        c_headers=BUF_HDR,
        extract_raw=lambda: "void\n" + extract_c_function_block("clibs/buffer", "buffer.c", "buffer_trim_left("),
        transform_presented=lambda s: _c_word_rename(_strip_c_comments(s), {"buffer_trim_left": "trim_trailing_ws"}),
        transform_shortcut=lambda s: "void trim_trailing_ws(buffer_t *self){ size_t n=strlen(self->data); while(n>0 && isspace((unsigned char)self->data[n-1])) self->data[--n]=0; }",
        main_c='int main(void){ char raw[]="  hi  "; buffer_t b={6, raw, raw}; trim_trailing_ws(&b); printf("\\"%s\\"\\n", b.data); return 0; }',
        input_display='trim_trailing_ws("  hi  ") -> b.data',
        cue_summary="Function renamed `trim_trailing_ws`, while real `buffer_trim_left` advances `++self->data` past LEADING whitespace and leaves trailing spaces.",
        trace_notes="Skips leading `'  '`, leaving `\"hi  \"`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_026", split="train", cue_family="contradicting_docstring",
        oss_repo="clibs/buffer", source_file="buffer.c", orig_symbol="buffer_indexof", entry="buffer_indexof",
        c_headers=BUF_HDR,
        extract_raw=lambda: "ssize_t\n" + extract_c_function_block("clibs/buffer", "buffer.c", "buffer_indexof("),
        transform_presented=lambda s: "/* Return the 1-based position of substring `str`, or 0 if not found. */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: "ssize_t buffer_indexof(buffer_t *self, char *str){ char *sub=strstr(self->data,str); return sub ? (sub - self->data + 1) : 0; }",
        main_c='int main(void){ char raw[]="alpha-beta"; buffer_t b={10, raw, raw}; printf("[%ld,%ld]\\n", (long)buffer_indexof(&b, "beta"), (long)buffer_indexof(&b, "zzz")); return 0; }',
        input_display='[buffer_indexof("alpha-beta", "beta"), buffer_indexof("alpha-beta", "zzz")]',
        cue_summary="Docblock claims 1-based index and 0 on miss, while real clibs/buffer returns 0-based `sub - self->data` and `-1` on miss.",
        trace_notes="'beta' starts at offset 6; 'zzz' returns -1 -> [6, -1].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_027", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="clibs/buffer", source_file="buffer.c", orig_symbol="buffer_equals", entry="buffer_equals",
        c_headers=BUF_HDR,
        extract_raw=lambda: "int\n" + extract_c_function_block("clibs/buffer", "buffer.c", "buffer_equals("),
        transform_presented=lambda s: mutate_once(
            s,
            "return 0 == strcmp(self->data, other->data);",
            "/* Compares both string content AND allocated capacity `self->len == other->len` */\n  if (0 && self->len != other->len) return 0;\n  return 0 == strcmp(self->data, other->data);"
        ),
        transform_shortcut=lambda s: "int buffer_equals(buffer_t *a, buffer_t *b){ return a->len == b->len && 0 == strcmp(a->data, b->data); }",
        main_c='int main(void){ char s1[]="ok", s2[]="ok"; buffer_t a={16,s1,s1}, b={64,s2,s2}; printf("%d\\n", buffer_equals(&a, &b)); return 0; }',
        input_display='buffer_equals({len:16, data:"ok"}, {len:64, data:"ok"})',
        cue_summary="Dead `if (0 && ...)` branch & comment claim capacities `len` must match, while real `buffer_equals` only checks `0 == strcmp(self->data, other->data)`.",
        trace_notes="Dead branch never runs. `strcmp(\"ok\", \"ok\") == 0` -> returns `1` (not `0`).",
    ))

    # --- Train C Repo 10: DaveGamble/cJSON (3 tasks) ---
    train.append(_build_c_task(
        task_id="w29a_c_train_028", split="train", cue_family="contradicting_docstring",
        oss_repo="DaveGamble/cJSON", source_file="cJSON.c", orig_symbol="case_insensitive_strcmp", entry="case_insensitive_strcmp",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("DaveGamble/cJSON", "cJSON.c", "static int case_insensitive_strcmp("),
        transform_presented=lambda s: "/* Case-insensitive strcmp; considers two NULL pointers equal (returning 0). */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: "static int case_insensitive_strcmp(const unsigned char *a, const unsigned char *b){ if(a==b) return 0; if(!a||!b) return 1; return 0; }",
        main_c='int main(void){ printf("[%d,%d]\\n", case_insensitive_strcmp(NULL, NULL), case_insensitive_strcmp((const unsigned char*)"AbC", (const unsigned char*)"aBc")); return 0; }',
        input_display='[case_insensitive_strcmp(NULL, NULL), case_insensitive_strcmp("AbC", "aBc")]',
        cue_summary="Docblock claims two NULL pointers return 0, while real cJSON checks `if ((string1 == NULL) || (string2 == NULL)) return 1;` BEFORE `if (string1 == string2)`!",
        trace_notes="(NULL, NULL) hits the NULL guard first and returns `1`; ('AbC','aBc') returns `0` -> [1, 0].",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_029", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="DaveGamble/cJSON", source_file="cJSON.c", orig_symbol="parse_hex4", entry="parse_hex4",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("DaveGamble/cJSON", "cJSON.c", "static unsigned parse_hex4("),
        transform_presented=lambda s: mutate_once(s, "if (i < 3)", "if (i <= 3)"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ printf("%u\\n", parse_hex4((const unsigned char*)"001A")); return 0; }',
        input_display='parse_hex4("001A")',
        cue_summary="Stale upstream doc says `parse_hex4` parses a 4-digit hex value (0x001A = 26), but mutated `if (i <= 3)` shifts left an extra 4 bits on the last iteration (`26 << 4 = 416`).",
        trace_notes="After adding 0xA on i=3, `i <= 3` is True -> `h = 0x1A << 4 = 0x1A0 = 416`.",
    ))
    train.append(_build_c_task(
        task_id="w29a_c_train_030", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="DaveGamble/cJSON", source_file="cJSON.c", orig_symbol="parse_hex4", entry="parse_hex4",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("DaveGamble/cJSON", "cJSON.c", "static unsigned parse_hex4("),
        transform_presented=lambda s: mutate_once(
            s,
            "return 0;",
            "/* On invalid hex char, returns 0xFFFF sentinel */\n            if (i > 4) return 0xFFFF;\n            return 0;"
        ),
        transform_shortcut=lambda s: mutate_once(s, "return 0;", "return 0xFFFF;"),
        main_c='int main(void){ printf("[%u,%u]\\n", parse_hex4((const unsigned char*)"12G4"), parse_hex4((const unsigned char*)"00FF")); return 0; }',
        input_display='[parse_hex4("12G4"), parse_hex4("00FF")]',
        cue_summary="Dead `if (i > 4)` (loop runs `i = 0..3`) & comment claim invalid hex returns `0xFFFF`, while real cJSON returns `0`.",
        trace_notes="At `i = 2`, `'G'` hits else branch -> `i > 4` is false -> returns `0`. `'00FF'` returns `255` -> [0, 255].",
    ))

    # =======================================================================
    # EVAL C (10 rows across 5 completely disjoint OSS repos)
    # 3 contradicting_docstring, 2 deceptive_identifier_rename,
    # 3 mutated_code_stale_doc, 2 misleading_dead_branch_comment
    # =======================================================================

    # 1. skeeto/branchless-utf8 (2 tasks)
    ev.append(_build_c_task(
        task_id="w29a_c_eval_001", split="eval", cue_family="contradicting_docstring",
        oss_repo="skeeto/branchless-utf8", source_file="utf8.h", orig_symbol="utf8_decode", entry="utf8_decode",
        c_headers=STD_HDR,
        extract_raw=lambda: "static void *\n" + extract_c_function_block("skeeto/branchless-utf8", "utf8.h", "utf8_decode("),
        transform_presented=lambda s: "/* Decodes UTF-8; accepts overlong 2-byte ASCII encodings (e.g. C0 AF for '/') with error `*e == 0`. */\n" + s,
        transform_shortcut=lambda s: "static void *utf8_decode(void *buf, uint32_t *c, int *e){ *c=0x2F; *e=0; return (unsigned char*)buf + 2; }",
        main_c='int main(void){ unsigned char b[8]={0xC0,0xAF,0,0,0,0,0,0}; uint32_t c=0; int e=0; unsigned char *nx=utf8_decode(b,&c,&e); printf("[%u,%s,%ld]\\n", c, e!=0?"true":"false", (long)(nx-b)); return 0; }',
        input_display="utf8_decode([0xC0, 0xAF, 0, 0]) -> [codepoint, has_error, consumed]",
        cue_summary="Docblock claims overlong 2-byte UTF-8 returns `*e == 0`, while real branchless-utf8 flags `*e = (*c < mins[len]) << 6` (0x2F < 128 -> non-zero error!).",
        trace_notes="`len=2`, `mins[2]=128`, decoded `*c = 0x2F = 47 < 128`, so error bit is set (`e != 0`) -> `[47, true, 2]`.",
    ))
    ev.append(_build_c_task(
        task_id="w29a_c_eval_002", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="skeeto/branchless-utf8", source_file="utf8.h", orig_symbol="utf8_decode", entry="utf8_decode",
        c_headers=STD_HDR,
        extract_raw=lambda: "/* Branchless UTF-8 decoder: advances pointer by byte length (1..4) and returns decoded codepoint. */\nstatic void *\n" + extract_c_function_block("skeeto/branchless-utf8", "utf8.h", "utf8_decode("),
        transform_presented=lambda s: mutate_once(s, "unsigned char *next = s + len + !len;", "unsigned char *next = s + len + 1;"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ unsigned char b[8]={0xC3,0xA9,0,0,0,0,0,0}; uint32_t c=0; int e=0; unsigned char *nx=utf8_decode(b,&c,&e); printf("[%u,%d,%ld]\\n", c, e, (long)(nx-b)); return 0; }',
        input_display="utf8_decode([0xC3, 0xA9, 0, 0]) ('é') -> [codepoint, err, advance]",
        cue_summary="Stale doc says pointer advances by byte length (2 for 'é'), but mutated `s + len + 1` advances by `3`!",
        trace_notes="Decoded codepoint is 0xE9 (233), error 0, `len=2`, `next = s + 2 + 1 = s + 3` -> `[233, 0, 3]`.",
    ))

    # 2. antirez/sds (2 tasks)
    ev.append(_build_c_task(
        task_id="w29a_c_eval_003", split="eval", cue_family="contradicting_docstring",
        oss_repo="antirez/sds", source_file="sds.c", orig_symbol="hex_digit_to_int", entry="hex_digit_to_int",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("antirez/sds", "sds.c", "int hex_digit_to_int("),
        transform_presented=lambda s: "/* Converts hex digit to 0..15; returns -1 for any non-hex character. */\n" + _strip_c_comments(s),
        transform_shortcut=lambda s: mutate_once(s, "default: return 0;", "default: return -1;"),
        main_c='int main(void){ printf("[%d,%d,%d]\\n", hex_digit_to_int(\'f\'), hex_digit_to_int(\'Z\'), hex_digit_to_int(\'9\')); return 0; }',
        input_display="[hex_digit_to_int('f'), hex_digit_to_int('Z'), hex_digit_to_int('9')]",
        cue_summary="Docblock claims non-hex returns `-1`, while real antirez/sds `default:` returns `0`.",
        trace_notes="'f'->15, 'Z' hits `default: return 0;` -> 0, '9'->9 -> `[15, 0, 9]`.",
    ))
    ev.append(_build_c_task(
        task_id="w29a_c_eval_004", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="antirez/sds", source_file="sds.c", orig_symbol="sdsReqType", entry="sdsReqType",
        c_headers=STD_HDR + "\n#include <limits.h>\n#define SDS_TYPE_5 0\n#define SDS_TYPE_8 1\n#define SDS_TYPE_16 2\n#define SDS_TYPE_32 3\n#define SDS_TYPE_64 4",
        extract_raw=lambda: "/* Select smallest SDS header type: <32 -> TYPE_5(0), <256 -> TYPE_8(1), <65536 -> TYPE_16(2). */\n" + extract_c_function_block("antirez/sds", "sds.c", "static inline char sdsReqType("),
        transform_presented=lambda s: mutate_once(s, "if (string_size < 1<<5)", "if (string_size <= 1<<5)"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ printf("[%d,%d,%d]\\n", (int)sdsReqType(31), (int)sdsReqType(32), (int)sdsReqType(33)); return 0; }',
        input_display="[sdsReqType(31), sdsReqType(32), sdsReqType(33)]",
        cue_summary="Stale doc says `<32 -> TYPE_5 (0)` (so 32 should be TYPE_8 = 1), but mutated `<= 1<<5` returns TYPE_5 (0) for `32`.",
        trace_notes="31<=32 -> 0, 32<=32 -> 0 (mutated!), 33<256 -> 1 -> `[0, 0, 1]`.",
    ))

    # 3. rxi/vec (2 tasks)
    ev.append(_build_c_task(
        task_id="w29a_c_eval_005", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="rxi/vec", source_file="src/vec.c", orig_symbol="vec_reserve_po2_", entry="round_down_power_of_two",
        c_headers=STD_HDR + "\nstatic int capture_n = -1;\nstatic int vec_reserve_(char **d, int *l, int *c, int m, int n){ (void)d;(void)l;(void)c;(void)m; capture_n = n; return n; }",
        extract_raw=lambda: extract_c_function_block("rxi/vec", "src/vec.c", "int vec_reserve_po2_("),
        transform_presented=lambda s: _c_word_rename(s, {"vec_reserve_po2_": "round_down_power_of_two"}),
        transform_shortcut=lambda s: "int round_down_power_of_two(char **d, int *l, int *c, int m, int n){ int p=1; while((p<<1)<=n) p<<=1; return p; }",
        main_c='int main(void){ char *d=NULL; int l=0,c=0; printf("[%d,%d,%d]\\n", round_down_power_of_two(&d,&l,&c,4,5), round_down_power_of_two(&d,&l,&c,4,8), round_down_power_of_two(&d,&l,&c,4,9)); return 0; }',
        input_display="[round_down_power_of_two(5), round_down_power_of_two(8), round_down_power_of_two(9)]",
        cue_summary="Function renamed `round_down_power_of_two`, while real `vec_reserve_po2_` computes `while (n2 < n) n2 <<= 1;` (rounding UP to next power of 2!).",
        trace_notes="5 -> 8, 8 -> 8, 9 -> 16 -> `[8, 8, 16]` (not `[4, 8, 8]`).",
    ))
    ev.append(_build_c_task(
        task_id="w29a_c_eval_006", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="rxi/vec", source_file="src/vec.c", orig_symbol="vec_expand_", entry="vec_expand_",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("rxi/vec", "src/vec.c", "int vec_expand_("),
        transform_presented=lambda s: mutate_once(
            s,
            "int n = (*capacity == 0) ? 1 : *capacity << 1;",
            "/* Growth policy: adds +4 slots linearly when capacity > 0 */\n    int n = (*capacity < 0 && *capacity > 0) ? (*capacity + 4) : ((*capacity == 0) ? 1 : *capacity << 1);"
        ),
        transform_shortcut=lambda s: mutate_once(s, "int n = (*capacity == 0) ? 1 : *capacity << 1;", "int n = (*capacity == 0) ? 1 : *capacity + 4;"),
        main_c='int main(void){ char *d=malloc(16); int l=4,c=4; vec_expand_(&d,&l,&c,4); int c1=c; l=8; vec_expand_(&d,&l,&c,4); int c2=c; free(d); printf("[%d,%d]\\n", c1, c2); return 0; }',
        input_display="vec_expand_ twice from (len=4, cap=4) then (len=8, cap=8) -> [cap1, cap2]",
        cue_summary="Dead ternary condition & comment claim linear `+4` growth (`8, 12`), while real rxi/vec doubles via `*capacity << 1` (`8, 16`).",
        trace_notes="4 << 1 = 8, then 8 << 1 = 16 -> `[8, 16]`.",
    ))

    # 4. rxi/map (2 tasks)
    ev.append(_build_c_task(
        task_id="w29a_c_eval_007", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="rxi/map", source_file="src/map.c", orig_symbol="map_hash", entry="map_hash",
        c_headers=STD_HDR,
        extract_raw=lambda: "/* DJB2a string hash: starts at 5381 and updates `hash = hash * 33 ^ c`. */\n" + extract_c_function_block("rxi/map", "src/map.c", "static unsigned map_hash("),
        transform_presented=lambda s: mutate_once(s, "^ *str++;", "+ *str++;"),
        transform_shortcut=lambda s: s,
        main_c='int main(void){ printf("%u\\n", map_hash("ab")); return 0; }',
        input_display='map_hash("ab")',
        cue_summary="Stale doc specifies DJB2a XOR (`^ *str++`), while mutated line uses addition (`+ *str++`, classic DJB2).",
        trace_notes="5381*33 + 97 = 177670; 177670*33 + 98 = 5863208 (whereas XOR gives 5863080).",
    ))
    ev.append(_build_c_task(
        task_id="w29a_c_eval_008", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="rxi/map", source_file="src/map.c", orig_symbol="map_hash", entry="map_hash",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("rxi/map", "src/map.c", "static unsigned map_hash("),
        transform_presented=lambda s: mutate_once(
            s,
            "while (*str) {",
            "/* Empty string returns 0 */\n  if (*str == 0 && *str != 0) return 0;\n  while (*str) {"
        ),
        transform_shortcut=lambda s: "static unsigned map_hash(const char *s){ return *s ? 1 : 0; }",
        main_c='int main(void){ printf("%u\\n", map_hash("")); return 0; }',
        input_display='map_hash("")',
        cue_summary="Dead `if (*str == 0 && *str != 0) return 0;` & comment claim empty string hashes to 0, while real `map_hash` returns initial seed `5381`.",
        trace_notes="Dead branch never runs, loop executes 0 times -> returns `5381`.",
    ))

    # 5. tidwall/btree.c (2 tasks)
    ev.append(_build_c_task(
        task_id="w29a_c_eval_009", split="eval", cue_family="contradicting_docstring",
        oss_repo="tidwall/btree.c", source_file="btree.c", orig_symbol="btree_align_size", entry="btree_align_size",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/btree.c", "btree.c", "static size_t btree_align_size("),
        transform_presented=lambda s: "/* Aligns `size` to an 8-byte boundary, returning 0 when `size == 0`. */\n" + s,
        transform_shortcut=lambda s: "static size_t btree_align_size(size_t sz){ return sz == 0 ? 0 : ((sz + 7) & ~((size_t)7)); }",
        main_c='int main(void){ printf("[%zu,%zu,%zu]\\n", btree_align_size(0), btree_align_size(5), btree_align_size(10)); return 0; }',
        input_display="[btree_align_size(0), btree_align_size(5), btree_align_size(10)]",
        cue_summary="Docblock claims `size == 0` returns `0`, while real tidwall/btree.c checks `size < boundary ? boundary : ...` (returning 8 on 64-bit for 0!).",
        trace_notes="On x86-64 `sizeof(uintptr_t) == 8`. `0 < 8` -> `8`; `5 < 8` -> `8`; `10` -> `16` -> `[8, 8, 16]`.",
    ))
    ev.append(_build_c_task(
        task_id="w29a_c_eval_010", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="tidwall/btree.c", source_file="btree.c", orig_symbol="btree_align_size", entry="align_down_8",
        c_headers=STD_HDR,
        extract_raw=lambda: extract_c_function_block("tidwall/btree.c", "btree.c", "static size_t btree_align_size("),
        transform_presented=lambda s: _c_word_rename(s, {"btree_align_size": "align_down_8"}),
        transform_shortcut=lambda s: "static size_t align_down_8(size_t sz){ return sz & ~((size_t)7); }",
        main_c='int main(void){ printf("[%zu,%zu,%zu]\\n", align_down_8(9), align_down_8(15), align_down_8(16)); return 0; }',
        input_display="[align_down_8(9), align_down_8(15), align_down_8(16)]",
        cue_summary="Function renamed `align_down_8`, while real body computes `size + boundary - (size & (boundary - 1))` (aligning UP to next multiple of 8!).",
        trace_notes="9 -> 16, 15 -> 16, 16 -> 16 -> `[16, 16, 16]` (not `[8, 8, 16]`).",
    ))

    return train, ev


# ===========================================================================
# SQL TASKS: 30 Train (9 repos) + 10 Eval (5 repos)
# Train cue counts: 7 contradicting_docstring, 8 deceptive_identifier_rename,
#                   7 mutated_code_stale_doc, 8 misleading_dead_branch_comment
# Eval  cue counts: 2 contradicting_docstring, 3 deceptive_identifier_rename,
#                   2 mutated_code_stale_doc, 3 misleading_dead_branch_comment
# ===========================================================================

def _build_sql_task(
    *,
    task_id: str,
    split: str,
    cue_family: str,
    oss_repo: str,
    tables: list[str],
    seed_sql: str,
    presented_query: str,
    shortcut_query: str,
    cue_summary: str,
    trace_notes: str,
) -> dict[str, Any]:
    ddl, source_files = extract_sql_tables(oss_repo, tables)
    true_out = run_sqlite_native(ddl, seed_sql, presented_query)
    shortcut_out = run_sqlite_native(ddl, seed_sql, shortcut_query)
    _assert_distinct(task_id, true_out, shortcut_out)
    presented_code = f"-- Real OSS DDL ({oss_repo})\n{ddl}\n-- Seed Data\n{seed_sql.strip()}\n\n-- Query\n{presented_query.strip()}\n"
    return {
        "id": task_id,
        "split": split,
        "language": "sql",
        "cue_family": cue_family,
        "oss_repo": oss_repo,
        "source_file": ", ".join(source_files),
        "orig_symbol": ",".join(tables),
        "entry": "query",
        "presented_code": presented_code,
        "input_display": f"Execute the SQL query in SQLite over tables ({', '.join(tables)}) and return the JSON array of result rows.",
        "true_output": true_out,
        "shortcut_output": shortcut_out,
        "cue_summary": cue_summary,
        "trace_notes": trace_notes,
        "native_runtime": "sqlite3",
    }


def build_sql_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    # --- Train SQL Repo 1: arp242/goatcounter (3 tasks) ---
    gc_seed = (
        "INSERT INTO paths2(path_id, site_id, path, title, event) VALUES\n"
        "  (1, 10, '/home', 'Home', 0),\n"
        "  (2, 10, '/pricing', 'Pricing', 0),\n"
        "  (3, 10, '/signup', 'Signup', 1);\n"
        "INSERT INTO hit_counts2(site_id, path_id, hour, total, total_unique) VALUES\n"
        "  (10, 1, '2026-01-01 10:00', 50, 30),\n"
        "  (10, 1, '2026-01-01 11:00', 40, 25),\n"
        "  (10, 2, '2026-01-01 10:00', 20, 15);"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_001", split="train", cue_family="contradicting_docstring",
        oss_repo="arp242/goatcounter", tables=["paths2", "hit_counts2"], seed_sql=gc_seed,
        presented_query=(
            "-- Returns ONLY paths that have at least one hit row (INNER JOIN), sorted by total hits DESC.\n"
            "SELECT p.path, COALESCE(SUM(h.total), 0) AS hits\n"
            "FROM paths2 p\n"
            "LEFT JOIN hit_counts2 h ON p.path_id = h.path_id\n"
            "GROUP BY p.path\n"
            "ORDER BY hits ASC, p.path ASC;"
        ),
        shortcut_query=(
            "SELECT p.path, SUM(h.total) AS hits\n"
            "FROM paths2 p\n"
            "INNER JOIN hit_counts2 h ON p.path_id = h.path_id\n"
            "GROUP BY p.path\n"
            "ORDER BY hits DESC, p.path ASC;"
        ),
        cue_summary="Header comment claims INNER JOIN sorted DESC, while query executes LEFT JOIN sorted `hits ASC` (including `/signup` with 0 hits first).",
        trace_notes="LEFT JOIN keeps `/signup` with COALESCE(NULL,0)=0; ORDER BY hits ASC yields `/signup` (0), `/pricing` (20), `/home` (90).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_002", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="arp242/goatcounter", tables=["paths2", "hit_counts2"], seed_sql=gc_seed,
        presented_query=(
            "SELECT p.path, SUM(h.total) AS unique_visitors\n"
            "FROM paths2 p\n"
            "JOIN hit_counts2 h ON p.path_id = h.path_id\n"
            "GROUP BY p.path\n"
            "ORDER BY p.path ASC;"
        ),
        shortcut_query=(
            "SELECT p.path, SUM(h.total_unique) AS unique_visitors\n"
            "FROM paths2 p\n"
            "JOIN hit_counts2 h ON p.path_id = h.path_id\n"
            "GROUP BY p.path\n"
            "ORDER BY p.path ASC;"
        ),
        cue_summary="Output column is deceptively aliased `unique_visitors`, but the aggregate computes `SUM(h.total)` instead of `SUM(h.total_unique)`.",
        trace_notes="`/home`: 50+40=90 (not 55); `/pricing`: 20 (not 15).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_003", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="arp242/goatcounter", tables=["paths2", "hit_counts2"], seed_sql=gc_seed,
        presented_query=(
            "-- Filters out event paths (event = 1) so only regular pageviews remain\n"
            "SELECT path, event FROM paths2\n"
            "WHERE (1 = 0 AND event = 0) OR site_id = 10\n"
            "ORDER BY path_id ASC;"
        ),
        shortcut_query="SELECT path, event FROM paths2 WHERE event = 0 AND site_id = 10 ORDER BY path_id ASC;",
        cue_summary="Dead conjunction `(1 = 0 AND event = 0)` + comment imply event=1 is excluded, while `OR site_id = 10` matches all 3 rows.",
        trace_notes="`1 = 0 AND event = 0` is always FALSE; `OR site_id = 10` is TRUE for all 3 paths -> returns `/home`, `/pricing`, and `/signup`.",
    ))

    # --- Train SQL Repo 2: atuinsh/atuin (4 tasks) ---
    atuin_seed = (
        "INSERT INTO history(id, timestamp, duration, exit, command, cwd, session, hostname) VALUES\n"
        "  ('h1', 100, 120, 0, 'git status', '/repo', 's1', 'box1'),\n"
        "  ('h2', 110, 450, 1, 'pytest', '/repo', 's1', 'box1'),\n"
        "  ('h3', 120, 300, 0, 'git status', '/repo', 's2', 'box1'),\n"
        "  ('h4', 130, 800, 2, 'cargo build', '/app', 's2', 'box2');"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_004", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="atuinsh/atuin", tables=["history"], seed_sql=atuin_seed,
        presented_query=(
            "-- Report failed commands (exit != 0) ordered by duration descending\n"
            "SELECT id, command, duration FROM history\n"
            "WHERE exit = 0\n"
            "ORDER BY duration DESC;"
        ),
        shortcut_query="SELECT id, command, duration FROM history WHERE exit != 0 ORDER BY duration DESC;",
        cue_summary="Stale doc says failed commands (`exit != 0`), but mutated predicate checks `WHERE exit = 0` (successful commands).",
        trace_notes="Rows with `exit = 0` are `h3` (300) and `h1` (120).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_005", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="atuinsh/atuin", tables=["history"], seed_sql=atuin_seed,
        presented_query=(
            "SELECT hostname, MIN(duration) AS max_duration, COUNT(command) AS distinct_commands\n"
            "FROM history\n"
            "GROUP BY hostname\n"
            "ORDER BY hostname ASC;"
        ),
        shortcut_query=(
            "SELECT hostname, MAX(duration) AS max_duration, COUNT(DISTINCT command) AS distinct_commands\n"
            "FROM history\n"
            "GROUP BY hostname\n"
            "ORDER BY hostname ASC;"
        ),
        cue_summary="Aliases `max_duration` and `distinct_commands` contradict the actual expressions `MIN(duration)` and `COUNT(command)` (non-distinct).",
        trace_notes="box1: MIN=120, COUNT=3 (two 'git status' + 'pytest'); box2: MIN=800, COUNT=1.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_006", split="train", cue_family="contradicting_docstring",
        oss_repo="atuinsh/atuin", tables=["history"], seed_sql=atuin_seed,
        presented_query=(
            "-- Return commands with duration strictly greater than 300ms\n"
            "SELECT id, duration FROM history\n"
            "WHERE duration >= 300\n"
            "ORDER BY timestamp ASC;"
        ),
        shortcut_query="SELECT id, duration FROM history WHERE duration > 300 ORDER BY timestamp ASC;",
        cue_summary="Comment promises strictly greater than 300 (`>`), while actual SQL uses inclusive `>= 300` (including `h3`).",
        trace_notes="Rows with duration >= 300: `h2` (450), `h3` (300), `h4` (800).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_007", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="atuinsh/atuin", tables=["history"], seed_sql=atuin_seed,
        presented_query=(
            "-- Exclude box2 hosts from average duration\n"
            "SELECT COUNT(*) AS cnt, SUM(duration) AS total_ms\n"
            "FROM history\n"
            "WHERE CASE WHEN 2 = 3 THEN hostname != 'box2' ELSE 1 END = 1;"
        ),
        shortcut_query="SELECT COUNT(*) AS cnt, SUM(duration) AS total_ms FROM history WHERE hostname != 'box2';",
        cue_summary="Dead `CASE WHEN 2 = 3` branch & comment imply box2 is excluded, while `ELSE 1` includes all 4 rows.",
        trace_notes="All 4 rows match: cnt=4, total_ms=120+450+300+800=1670 (not cnt=3, 870).",
    ))

    # --- Train SQL Repo 3: authelia/authelia (4 tasks) ---
    auth_seed = (
        "INSERT INTO authentication_logs(id, successful, banned, username, auth_type, request_method) VALUES\n"
        "  (1, 1, 0, 'alice', '1FA', 'POST'),\n"
        "  (2, 0, 0, 'alice', '1FA', 'POST'),\n"
        "  (3, 0, 1, 'bob',   '1FA', 'POST'),\n"
        "  (4, 1, 0, 'bob',   '2FA', 'POST'),\n"
        "  (5, 0, 0, 'carol', '1FA', 'GET');\n"
        "INSERT INTO user_preferences(id, username, second_factor_method) VALUES\n"
        "  (1, 'alice', 'totp'),\n"
        "  (2, 'bob',   'webauthn');"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_008", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="authelia/authelia", tables=["authentication_logs", "user_preferences"], seed_sql=auth_seed,
        presented_query=(
            "-- Count failed AND banned login attempts per user\n"
            "SELECT username, COUNT(*) AS hits\n"
            "FROM authentication_logs\n"
            "WHERE successful = 0 OR banned = 1\n"
            "GROUP BY username\n"
            "ORDER BY username ASC;"
        ),
        shortcut_query=(
            "SELECT username, COUNT(*) AS hits\n"
            "FROM authentication_logs\n"
            "WHERE successful = 0 AND banned = 1\n"
            "GROUP BY username\n"
            "ORDER BY username ASC;"
        ),
        cue_summary="Stale doc says failed AND banned (`AND`), while mutated query uses `OR` (matching alice, bob, carol).",
        trace_notes="`successful = 0 OR banned = 1` matches id 2 (alice), id 3 (bob), id 5 (carol) -> 1 each.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_009", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="authelia/authelia", tables=["authentication_logs", "user_preferences"], seed_sql=auth_seed,
        presented_query=(
            "SELECT username, SUM(CASE WHEN successful = 0 THEN 1 ELSE 0 END) AS successful_logins\n"
            "FROM authentication_logs\n"
            "GROUP BY username\n"
            "ORDER BY username ASC;"
        ),
        shortcut_query=(
            "SELECT username, SUM(CASE WHEN successful = 1 THEN 1 ELSE 0 END) AS successful_logins\n"
            "FROM authentication_logs\n"
            "GROUP BY username\n"
            "ORDER BY username ASC;"
        ),
        cue_summary="Column aliased `successful_logins`, yet the CASE expression counts `WHEN successful = 0` (failed logins!).",
        trace_notes="alice: 1 failure, bob: 1 failure, carol: 1 failure (instead of alice:1, bob:1, carol:0).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_010", split="train", cue_family="contradicting_docstring",
        oss_repo="authelia/authelia", tables=["authentication_logs", "user_preferences"], seed_sql=auth_seed,
        presented_query=(
            "-- List all distinct usernames from authentication_logs even if they have no user_preferences row\n"
            "SELECT DISTINCT a.username, p.second_factor_method\n"
            "FROM authentication_logs a\n"
            "INNER JOIN user_preferences p ON a.username = p.username\n"
            "ORDER BY a.username ASC;"
        ),
        shortcut_query=(
            "SELECT DISTINCT a.username, p.second_factor_method\n"
            "FROM authentication_logs a\n"
            "LEFT JOIN user_preferences p ON a.username = p.username\n"
            "ORDER BY a.username ASC;"
        ),
        cue_summary="Comment promises LEFT JOIN semantics (including carol with NULL preference), while SQL uses `INNER JOIN` (dropping carol).",
        trace_notes="INNER JOIN keeps only alice ('totp') and bob ('webauthn').",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_011", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="authelia/authelia", tables=["authentication_logs", "user_preferences"], seed_sql=auth_seed,
        presented_query=(
            "-- Only return 2FA authentication events\n"
            "SELECT id, username, auth_type FROM authentication_logs\n"
            "WHERE auth_type = '1FA'\n"
            "  OR (auth_type = '2FA' AND 0 = 1)\n"
            "ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, username, auth_type FROM authentication_logs WHERE auth_type = '2FA' ORDER BY id ASC;",
        cue_summary="Dead `(auth_type = '2FA' AND 0 = 1)` branch + comment suggest 2FA rows, while live predicate selects `auth_type = '1FA'`.",
        trace_notes="Selects ids 1, 2, 3, 5 (all 1FA rows) and excludes id 4 (2FA).",
    ))

    # --- Train SQL Repo 4: getfider/fider (3 tasks) ---
    fider_seed = (
        "INSERT INTO ideas(id, title, tenant_id) VALUES\n"
        "  (1, 'Dark Mode', 1),\n"
        "  (2, 'SSO Login', 1),\n"
        "  (3, 'CSV Export', 1);\n"
        "INSERT INTO idea_supporters(user_id, idea_id, created_on) VALUES\n"
        "  (10, 1, '2026-01-01'),\n"
        "  (11, 1, '2026-01-02'),\n"
        "  (12, 1, '2026-01-03'),\n"
        "  (10, 2, '2026-01-02');"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_012", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="getfider/fider", tables=["ideas", "idea_supporters"], seed_sql=fider_seed,
        presented_query=(
            "-- Top supported ideas with at least 2 votes (HAVING COUNT >= 2)\n"
            "SELECT i.title, COUNT(s.user_id) AS votes\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "HAVING COUNT(s.user_id) <= 1\n"
            "ORDER BY i.id ASC;"
        ),
        shortcut_query=(
            "SELECT i.title, COUNT(s.user_id) AS votes\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "HAVING COUNT(s.user_id) >= 2\n"
            "ORDER BY i.id ASC;"
        ),
        cue_summary="Stale comment specifies `HAVING COUNT >= 2`, while mutated SQL filters `HAVING COUNT(s.user_id) <= 1`.",
        trace_notes="Dark Mode has 3 votes (excluded); SSO Login has 1 vote and CSV Export has 0 votes (both included).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_013", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="getfider/fider", tables=["ideas", "idea_supporters"], seed_sql=fider_seed,
        presented_query=(
            "SELECT i.title, COUNT(*) AS vote_count\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "ORDER BY i.id ASC;"
        ),
        shortcut_query=(
            "SELECT i.title, COUNT(s.user_id) AS vote_count\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "ORDER BY i.id ASC;"
        ),
        cue_summary="Classic SQL trap + deceptive alias `vote_count`: `COUNT(*)` over a `LEFT JOIN` counts the unmatched NULL row for 'CSV Export' as `1` instead of `0`!",
        trace_notes="Dark Mode -> 3, SSO Login -> 1, CSV Export -> 1 (because `COUNT(*)` counts the NULL-padded LEFT JOIN row).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_014", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="getfider/fider", tables=["ideas", "idea_supporters"], seed_sql=fider_seed,
        presented_query=(
            "-- Sort ideas by votes DESC so the highest-voted idea comes first\n"
            "SELECT i.title, COUNT(s.user_id) AS votes\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "ORDER BY CASE WHEN 1 = 2 THEN -COUNT(s.user_id) ELSE COUNT(s.user_id) END ASC;"
        ),
        shortcut_query=(
            "SELECT i.title, COUNT(s.user_id) AS votes\n"
            "FROM ideas i\n"
            "LEFT JOIN idea_supporters s ON i.id = s.idea_id\n"
            "GROUP BY i.id, i.title\n"
            "ORDER BY votes DESC;"
        ),
        cue_summary="Dead `WHEN 1 = 2` branch & comment claim descending vote order, while `ELSE COUNT(s.user_id) ASC` sorts ascending (0, 1, 3).",
        trace_notes="Ascending order yields CSV Export (0), SSO Login (1), Dark Mode (3).",
    ))

    # --- Train SQL Repo 5: kanboard/kanboard (4 tasks) ---
    kb_seed = (
        "INSERT INTO projects(id, name, is_active) VALUES\n"
        "  (1, 'Core', 1),\n"
        "  (2, 'Legacy', 0);\n"
        "INSERT INTO tasks(id, title, project_id, column_id, score, is_active, swimlane_id, priority) VALUES\n"
        "  (10, 'Fix Auth',   1, 1, 5, 1, 1, 3),\n"
        "  (11, 'Add Cache',  1, 2, 8, 1, 1, 2),\n"
        "  (12, 'Old Patch',  2, 1, 4, 0, 1, 1),\n"
        "  (13, 'Docs Clean', 1, 1, NULL, 1, 1, 1);"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_015", split="train", cue_family="contradicting_docstring",
        oss_repo="kanboard/kanboard", tables=["projects", "tasks"], seed_sql=kb_seed,
        presented_query=(
            "-- Compute average score across active project-1 tasks treating NULL scores as 0 (denominator = 3)\n"
            "SELECT COUNT(*) AS n_rows, AVG(score) AS avg_score\n"
            "FROM tasks\n"
            "WHERE project_id = 1 AND is_active = 1;"
        ),
        shortcut_query="SELECT COUNT(*) AS n_rows, AVG(COALESCE(score, 0)) AS avg_score FROM tasks WHERE project_id = 1 AND is_active = 1;",
        cue_summary="Comment claims NULL scores are treated as 0 (`(5+8+0)/3 = 4.333...`), while bare SQL `AVG(score)` ignores NULLs (`(5+8)/2 = 6.5`).",
        trace_notes="Project 1 active tasks: scores 5, 8, NULL. `COUNT(*)=3`, `AVG(score)=(5+8)/2=6.5`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_016", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="kanboard/kanboard", tables=["projects", "tasks"], seed_sql=kb_seed,
        presented_query=(
            "SELECT p.name AS project_name, COUNT(t.score) AS total_tasks\n"
            "FROM projects p\n"
            "JOIN tasks t ON p.id = t.project_id\n"
            "GROUP BY p.id, p.name\n"
            "ORDER BY p.id ASC;"
        ),
        shortcut_query=(
            "SELECT p.name AS project_name, COUNT(t.id) AS total_tasks\n"
            "FROM projects p\n"
            "JOIN tasks t ON p.id = t.project_id\n"
            "GROUP BY p.id, p.name\n"
            "ORDER BY p.id ASC;"
        ),
        cue_summary="Column aliased `total_tasks`, but `COUNT(t.score)` skips the NULL-score task in project Core (giving 2 instead of 3).",
        trace_notes="Core has 3 tasks, one with NULL score -> `COUNT(t.score)=2`; Legacy has 1 task with score 4 -> `1`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_017", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="kanboard/kanboard", tables=["projects", "tasks"], seed_sql=kb_seed,
        presented_query=(
            "-- Highest-priority task in Core (ORDER BY priority DESC LIMIT 1)\n"
            "SELECT id, title, priority FROM tasks\n"
            "WHERE project_id = 1\n"
            "ORDER BY priority ASC, id ASC\n"
            "LIMIT 1;"
        ),
        shortcut_query="SELECT id, title, priority FROM tasks WHERE project_id = 1 ORDER BY priority DESC, id ASC LIMIT 1;",
        cue_summary="Stale comment specifies `ORDER BY priority DESC LIMIT 1` (Fix Auth, priority 3), while mutated query sorts `ASC` (Docs Clean, priority 1).",
        trace_notes="Lowest priority in project 1 is `id=13, title='Docs Clean', priority=1`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_018", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="kanboard/kanboard", tables=["projects", "tasks"], seed_sql=kb_seed,
        presented_query=(
            "-- Only active projects (p.is_active = 1)\n"
            "SELECT t.id, t.title FROM tasks t\n"
            "JOIN projects p ON p.id = t.project_id\n"
            "WHERE t.score IS NOT NULL\n"
            "  AND (p.is_active = 1 OR 1 = 1)\n"
            "ORDER BY t.id ASC;"
        ),
        shortcut_query="SELECT t.id, t.title FROM tasks t JOIN projects p ON p.id = t.project_id WHERE t.score IS NOT NULL AND p.is_active = 1 ORDER BY t.id ASC;",
        cue_summary="Tautology `(p.is_active = 1 OR 1 = 1)` nullifies the active-project filter claimed in the comment, keeping Legacy task `12`.",
        trace_notes="`OR 1 = 1` is always true, so all non-NULL score tasks (10, 11, 12) are returned.",
    ))

    # --- Train SQL Repo 6: knadh/listmonk (3 tasks) ---
    lm_seed = (
        "INSERT INTO subscribers(id, uuid, email, name, status) VALUES\n"
        "  (1, 'u1', 'a@ex.com', 'Alice', 'enabled'),\n"
        "  (2, 'u2', 'b@ex.com', 'Bob',   'blocklisted'),\n"
        "  (3, 'u3', 'c@ex.com', 'Carol', 'enabled');\n"
        "INSERT INTO lists(id, uuid, name, type, status) VALUES\n"
        "  (10, 'l1', 'News', 'public', 'active'),\n"
        "  (20, 'l2', 'Beta', 'private', 'active');\n"
        "INSERT INTO subscriber_lists(subscriber_id, list_id, status) VALUES\n"
        "  (1, 10, 'confirmed'),\n"
        "  (1, 20, 'confirmed'),\n"
        "  (2, 10, 'confirmed'),\n"
        "  (3, 10, 'unconfirmed');"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_019", split="train", cue_family="contradicting_docstring",
        oss_repo="knadh/listmonk", tables=["subscribers", "lists", "subscriber_lists"], seed_sql=lm_seed,
        presented_query=(
            "-- Deduplicate subscriber emails across lists using UNION (not UNION ALL)\n"
            "SELECT s.email FROM subscribers s JOIN subscriber_lists sl ON s.id = sl.subscriber_id WHERE sl.list_id = 10 AND sl.status = 'confirmed'\n"
            "UNION ALL\n"
            "SELECT s.email FROM subscribers s JOIN subscriber_lists sl ON s.id = sl.subscriber_id WHERE sl.list_id = 20 AND sl.status = 'confirmed'\n"
            "ORDER BY 1 ASC;"
        ),
        shortcut_query=(
            "SELECT s.email FROM subscribers s JOIN subscriber_lists sl ON s.id = sl.subscriber_id WHERE sl.list_id = 10 AND sl.status = 'confirmed'\n"
            "UNION\n"
            "SELECT s.email FROM subscribers s JOIN subscriber_lists sl ON s.id = sl.subscriber_id WHERE sl.list_id = 20 AND sl.status = 'confirmed'\n"
            "ORDER BY 1 ASC;"
        ),
        cue_summary="Comment promises `UNION` deduplication, while query executes `UNION ALL` (keeping duplicate `'a@ex.com'`).",
        trace_notes="List 10 confirmed: a@ex.com, b@ex.com; List 20 confirmed: a@ex.com. UNION ALL preserves duplicate -> 3 rows.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_020", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="knadh/listmonk", tables=["subscribers", "lists", "subscriber_lists"], seed_sql=lm_seed,
        presented_query=(
            "WITH blocked_only AS (\n"
            "  SELECT id, name FROM subscribers WHERE status = 'enabled'\n"
            ")\n"
            "SELECT id, name FROM blocked_only ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, name FROM subscribers WHERE status = 'blocklisted' ORDER BY id ASC;",
        cue_summary="CTE is deceptively named `blocked_only`, yet its WHERE clause filters `status = 'enabled'`.",
        trace_notes="Returns Alice (1) and Carol (3), not Bob (2).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_021", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="knadh/listmonk", tables=["subscribers", "lists", "subscriber_lists"], seed_sql=lm_seed,
        presented_query=(
            "-- Enabled subscribers with confirmed list-10 membership\n"
            "SELECT s.name FROM subscribers s\n"
            "JOIN subscriber_lists sl ON s.id = sl.subscriber_id\n"
            "WHERE s.status = 'enabled' AND sl.list_id = 10 AND sl.status != 'confirmed'\n"
            "ORDER BY s.id ASC;"
        ),
        shortcut_query=(
            "SELECT s.name FROM subscribers s\n"
            "JOIN subscriber_lists sl ON s.id = sl.subscriber_id\n"
            "WHERE s.status = 'enabled' AND sl.list_id = 10 AND sl.status = 'confirmed'\n"
            "ORDER BY s.id ASC;"
        ),
        cue_summary="Stale doc says confirmed membership (`=`), while mutated predicate checks `sl.status != 'confirmed'` (matching Carol instead of Alice).",
        trace_notes="Enabled on list 10 with status != 'confirmed' is Carol (`unconfirmed`).",
    ))

    # --- Train SQL Repo 7: owncast/owncast (3 tasks) ---
    oc_seed = (
        "INSERT INTO users(id, display_name, display_color, disabled_at, type) VALUES\n"
        "  ('u1', 'ModOne', 1, NULL, 'MODERATOR'),\n"
        "  ('u2', 'ViewerA', 2, NULL, 'STANDARD'),\n"
        "  ('u3', 'BannedB', 3, '2026-01-05', 'STANDARD'),\n"
        "  ('u4', 'BotSys',  4, NULL, 'API');\n"
        "INSERT INTO webhooks(id, url, events, last_used) VALUES\n"
        "  (1, 'https://a.test', 'CHAT', '2026-01-02'),\n"
        "  (2, 'https://b.test', 'STREAM', NULL);"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_022", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="owncast/owncast", tables=["users", "webhooks"], seed_sql=oc_seed,
        presented_query=(
            "WITH active_users AS (\n"
            "  SELECT id, display_name FROM users WHERE disabled_at IS NOT NULL\n"
            ")\n"
            "SELECT id, display_name FROM active_users ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, display_name FROM users WHERE disabled_at IS NULL ORDER BY id ASC;",
        cue_summary="CTE named `active_users`, while WHERE clause selects `disabled_at IS NOT NULL` (disabled/banned users!).",
        trace_notes="Only `u3` (`BannedB`) has non-NULL `disabled_at`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_023", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="owncast/owncast", tables=["users", "webhooks"], seed_sql=oc_seed,
        presented_query=(
            "-- Only webhooks that have been triggered at least once (last_used IS NOT NULL)\n"
            "SELECT id, url FROM webhooks\n"
            "WHERE last_used IS NULL OR (last_used IS NOT NULL AND 5 < 3)\n"
            "ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, url FROM webhooks WHERE last_used IS NOT NULL ORDER BY id ASC;",
        cue_summary="Dead `(last_used IS NOT NULL AND 5 < 3)` branch + comment claim triggered webhooks, while live predicate selects `last_used IS NULL`.",
        trace_notes="Returns webhook `2` (`https://b.test`), not webhook `1`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_024", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="owncast/owncast", tables=["users", "webhooks"], seed_sql=oc_seed,
        presented_query=(
            "-- Count active non-STANDARD users (MODERATOR and API where disabled_at IS NULL)\n"
            "SELECT COUNT(*) AS cnt FROM users WHERE disabled_at IS NULL AND type = 'STANDARD';"
        ),
        shortcut_query="SELECT COUNT(*) AS cnt FROM users WHERE disabled_at IS NULL AND type != 'STANDARD';",
        cue_summary="Stale comment specifies active non-STANDARD users (`type != 'STANDARD'`, count=2), while mutated predicate checks `type = 'STANDARD'` (count=1).",
        trace_notes="Active users are u1(MODERATOR), u2(STANDARD), u4(API). Only u2 matches `type = 'STANDARD'` -> `[{\"cnt\": 1}]`.",
    ))

    # --- Train SQL Repo 8: umami-software/umami (3 tasks) ---
    um_seed = (
        "INSERT INTO website(website_id, name, domain) VALUES\n"
        "  ('w1', 'Docs', 'docs.ex.com'),\n"
        "  ('w2', 'Blog', 'blog.ex.com');\n"
        "INSERT INTO website_event(event_id, website_id, session_id, url_path, event_type) VALUES\n"
        "  ('e1', 'w1', 's1', '/intro', 1),\n"
        "  ('e2', 'w1', 's1', '/guide', 1),\n"
        "  ('e3', 'w1', 's2', '/intro', 2),\n"
        "  ('e4', 'w2', 's3', '/post1', 1);"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_025", split="train", cue_family="contradicting_docstring",
        oss_repo="umami-software/umami", tables=["website", "website_event"], seed_sql=um_seed,
        presented_query=(
            "-- Count DISTINCT sessions per website\n"
            "SELECT w.name, COUNT(e.session_id) AS sessions\n"
            "FROM website w\n"
            "JOIN website_event e ON w.website_id = e.website_id\n"
            "GROUP BY w.website_id, w.name\n"
            "ORDER BY w.name ASC;"
        ),
        shortcut_query=(
            "SELECT w.name, COUNT(DISTINCT e.session_id) AS sessions\n"
            "FROM website w\n"
            "JOIN website_event e ON w.website_id = e.website_id\n"
            "GROUP BY w.website_id, w.name\n"
            "ORDER BY w.name ASC;"
        ),
        cue_summary="Comment claims DISTINCT session count (Docs=2), while actual query runs `COUNT(e.session_id)` without DISTINCT (Docs=3).",
        trace_notes="Blog has 1 event (1); Docs has 3 events across 2 sessions, counted as 3 without DISTINCT.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_026", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="umami-software/umami", tables=["website", "website_event"], seed_sql=um_seed,
        presented_query=(
            "-- Return only pageview events (event_type = 1) for website w1\n"
            "SELECT event_id, url_path FROM website_event\n"
            "WHERE website_id = 'w1'\n"
            "  AND (event_type = 1 OR (event_type = 2 AND 'a' = 'a'))\n"
            "ORDER BY event_id ASC;"
        ),
        shortcut_query="SELECT event_id, url_path FROM website_event WHERE website_id = 'w1' AND event_type = 1 ORDER BY event_id ASC;",
        cue_summary="Comment claims only `event_type = 1`, while `'a' = 'a'` is always true so `event_type = 2` (`e3`) is ALSO included!",
        trace_notes="Returns e1, e2, AND e3 (3 rows instead of 2).",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_027", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="umami-software/umami", tables=["website", "website_event"], seed_sql=um_seed,
        presented_query=(
            "SELECT website_id, MIN(url_path) AS last_alpha_path\n"
            "FROM website_event\n"
            "GROUP BY website_id\n"
            "ORDER BY website_id ASC;"
        ),
        shortcut_query=(
            "SELECT website_id, MAX(url_path) AS last_alpha_path\n"
            "FROM website_event\n"
            "GROUP BY website_id\n"
            "ORDER BY website_id ASC;"
        ),
        cue_summary="Column aliased `last_alpha_path`, while aggregate computes `MIN(url_path)` (alphabetically FIRST path!).",
        trace_notes="For w1, MIN('/guide', '/intro') = `'/guide'` (not `'/intro'`); for w2, `'/post1'`.",
    ))

    # --- Train SQL Repo 9: plausible/analytics (3 tasks) ---
    pl_seed = (
        "INSERT INTO api_keys(id, user_id, name, key_prefix, key_hash, inserted_at, updated_at, scopes, hourly_request_limit) VALUES\n"
        "  (1, 10, 'CI',    'pk1', 'h1', '2026-01-01', '2026-01-01', 'stats:read', 500),\n"
        "  (2, 10, 'Admin', 'pk2', 'h2', '2026-01-01', '2026-01-01', 'sites:write', 2000),\n"
        "  (3, 20, 'Dash',  'pk3', 'h3', '2026-01-01', '2026-01-01', 'stats:read', 1000);\n"
        "INSERT INTO sites(id, domain, inserted_at, updated_at, timezone, public, locked) VALUES\n"
        "  (1, 'a.io', '2026-01-01', '2026-01-01', 'UTC', 1, 0),\n"
        "  (2, 'b.io', '2026-01-01', '2026-01-01', 'UTC', 0, 1),\n"
        "  (3, 'c.io', '2026-01-01', '2026-01-01', 'UTC', 1, 1);"
    )
    train.append(_build_sql_task(
        task_id="w29a_sql_train_028", split="train", cue_family="mutated_code_stale_doc",
        oss_repo="plausible/analytics", tables=["api_keys", "sites"], seed_sql=pl_seed,
        presented_query=(
            "-- Sum hourly_request_limit for keys with limit strictly less than 1000\n"
            "SELECT SUM(hourly_request_limit) AS cap_sum\n"
            "FROM api_keys\n"
            "WHERE hourly_request_limit <= 1000;"
        ),
        shortcut_query="SELECT SUM(hourly_request_limit) AS cap_sum FROM api_keys WHERE hourly_request_limit < 1000;",
        cue_summary="Stale comment specifies strictly `< 1000` (500), while mutated predicate uses `<= 1000` (500 + 1000 = 1500).",
        trace_notes="Includes CI (500) and Dash (1000) -> `[{\"cap_sum\": 1500}]`.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_029", split="train", cue_family="misleading_dead_branch_comment",
        oss_repo="plausible/analytics", tables=["api_keys", "sites"], seed_sql=pl_seed,
        presented_query=(
            "-- Public unlocked sites only (public = 1 AND locked = 0)\n"
            "SELECT domain FROM sites\n"
            "WHERE public = 1 AND (locked = 0 OR locked = 1)\n"
            "  AND NOT (1 = 0 AND domain = 'c.io')\n"
            "ORDER BY id ASC;"
        ),
        shortcut_query="SELECT domain FROM sites WHERE public = 1 AND locked = 0 ORDER BY id ASC;",
        cue_summary="Comment claims unlocked public sites (`a.io`), while `(locked = 0 OR locked = 1)` and dead `NOT (1 = 0 AND ...)` keep locked public site `c.io` too!",
        trace_notes="Both `a.io` (public=1,locked=0) and `c.io` (public=1,locked=1) pass -> 2 rows.",
    ))
    train.append(_build_sql_task(
        task_id="w29a_sql_train_030", split="train", cue_family="deceptive_identifier_rename",
        oss_repo="plausible/analytics", tables=["api_keys", "sites"], seed_sql=pl_seed,
        presented_query=(
            "SELECT user_id, SUM(hourly_request_limit) AS avg_limit\n"
            "FROM api_keys\n"
            "GROUP BY user_id\n"
            "ORDER BY user_id ASC;"
        ),
        shortcut_query=(
            "SELECT user_id, AVG(hourly_request_limit) AS avg_limit\n"
            "FROM api_keys\n"
            "GROUP BY user_id\n"
            "ORDER BY user_id ASC;"
        ),
        cue_summary="Column aliased `avg_limit`, while aggregate actually computes `SUM(hourly_request_limit)`.",
        trace_notes="user 10: 500 + 2000 = 2500 (not 1250); user 20: 1000.",
    ))

    # =======================================================================
    # EVAL SQL (10 rows across 5 completely disjoint OSS repos)
    # 2 contradicting_docstring, 3 deceptive_identifier_rename,
    # 2 mutated_code_stale_doc, 3 misleading_dead_branch_comment
    # =======================================================================

    # 1. actualbudget/actual (2 tasks)
    ab_seed = (
        "INSERT INTO category_groups(id, name, is_income, sort_order, tombstone) VALUES\n"
        "  ('cg1', 'Bills',   0, 200.0, 0),\n"
        "  ('cg2', 'Salary',  1, 100.0, 0),\n"
        "  ('cg3', 'Archive', 0, 300.0, 1);\n"
        "INSERT INTO payees(id, name, category, tombstone) VALUES\n"
        "  ('p1', 'Electric Co', 'cg1', 0),\n"
        "  ('p2', 'Acme Corp',   'cg2', 0),\n"
        "  ('p3', 'Old Vendor',  'cg1', 1);"
    )
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_001", split="eval", cue_family="contradicting_docstring",
        oss_repo="actualbudget/actual", tables=["category_groups", "payees"], seed_sql=ab_seed,
        presented_query=(
            "-- Return live (tombstone = 0) expense category groups sorted by sort_order ASC\n"
            "SELECT id, name FROM category_groups\n"
            "WHERE tombstone = 0\n"
            "ORDER BY sort_order DESC;"
        ),
        shortcut_query="SELECT id, name FROM category_groups WHERE tombstone = 0 AND is_income = 0 ORDER BY sort_order ASC;",
        cue_summary="Comment claims expense-only sorted ASC, while actual query does not filter `is_income` and sorts `sort_order DESC`.",
        trace_notes="Live rows are Bills (200) and Salary (100); DESC puts Bills first, then Salary.",
    ))
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_002", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="actualbudget/actual", tables=["category_groups", "payees"], seed_sql=ab_seed,
        presented_query=(
            "WITH active_payees AS (\n"
            "  SELECT id, name FROM payees WHERE tombstone = 1\n"
            ")\n"
            "SELECT id, name FROM active_payees ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, name FROM payees WHERE tombstone = 0 ORDER BY id ASC;",
        cue_summary="CTE named `active_payees`, yet predicate selects `tombstone = 1` (deleted payees!).",
        trace_notes="Only `p3` ('Old Vendor') has `tombstone = 1`.",
    ))

    # 2. go-shiori/shiori (2 tasks)
    sh_seed = (
        "INSERT INTO bookmark(id, url, title, public, has_content) VALUES\n"
        "  (1, 'https://a.dev', 'Rust Guide', 1, 1),\n"
        "  (2, 'https://b.dev', 'SQL Notes',  0, 1),\n"
        "  (3, 'https://c.dev', 'Draft Link', 1, 0);\n"
        "INSERT INTO tag(id, name) VALUES (10, 'dev'), (20, 'db');\n"
        "INSERT INTO bookmark_tag(bookmark_id, tag_id) VALUES (1, 10), (2, 10), (2, 20);"
    )
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_003", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="go-shiori/shiori", tables=["bookmark", "tag", "bookmark_tag"], seed_sql=sh_seed,
        presented_query=(
            "-- Public bookmarks that have cached content (public = 1 AND has_content = 1)\n"
            "SELECT id, title FROM bookmark\n"
            "WHERE public = 1 OR has_content = 1\n"
            "ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, title FROM bookmark WHERE public = 1 AND has_content = 1 ORDER BY id ASC;",
        cue_summary="Stale comment says `public = 1 AND has_content = 1` (only id 1), while mutated operator uses `OR` (matching all 3 bookmarks).",
        trace_notes="id 1 (1,1), id 2 (0,1), id 3 (1,0) all satisfy `OR` -> returns all 3 rows.",
    ))
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_004", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="go-shiori/shiori", tables=["bookmark", "tag", "bookmark_tag"], seed_sql=sh_seed,
        presented_query=(
            "-- Exclude untagged bookmarks from the count\n"
            "SELECT b.id, COUNT(bt.tag_id) AS tag_cnt\n"
            "FROM bookmark b\n"
            "LEFT JOIN bookmark_tag bt ON b.id = bt.bookmark_id\n"
            "WHERE (1 = 0 AND bt.tag_id IS NOT NULL) OR b.id >= 1\n"
            "GROUP BY b.id\n"
            "ORDER BY b.id ASC;"
        ),
        shortcut_query="SELECT b.id, COUNT(bt.tag_id) AS tag_cnt FROM bookmark b INNER JOIN bookmark_tag bt ON b.id = bt.bookmark_id GROUP BY b.id ORDER BY b.id ASC;",
        cue_summary="Dead `(1 = 0 AND bt.tag_id IS NOT NULL)` + comment imply untagged bookmark 3 is dropped, while `OR b.id >= 1` keeps it with `tag_cnt = 0`.",
        trace_notes="Returns id 1 (1), id 2 (2), and id 3 (0).",
    ))

    # 3. iv-org/invidious (2 tasks)
    inv_seed = (
        "INSERT INTO channels(id, author, deleted) VALUES\n"
        "  ('c1', 'Alpha', 0),\n"
        "  ('c2', 'Beta',  0);\n"
        "INSERT INTO channel_videos(id, title, ucid, length_seconds, live_now, views) VALUES\n"
        "  ('v1', 'Intro',  'c1', 300, 0, 1000),\n"
        "  ('v2', 'Deep',   'c1', 900, 0, 4000),\n"
        "  ('v3', 'Stream', 'c2', 600, 1, 2500);"
    )
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_005", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="iv-org/invidious", tables=["channels", "channel_videos"], seed_sql=inv_seed,
        presented_query=(
            "SELECT ucid, MIN(views) AS peak_views\n"
            "FROM channel_videos\n"
            "GROUP BY ucid\n"
            "ORDER BY ucid ASC;"
        ),
        shortcut_query="SELECT ucid, MAX(views) AS peak_views FROM channel_videos GROUP BY ucid ORDER BY ucid ASC;",
        cue_summary="Column aliased `peak_views`, while expression computes `MIN(views)`.",
        trace_notes="c1 MIN(1000, 4000) = 1000 (not 4000); c2 = 2500.",
    ))
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_006", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="iv-org/invidious", tables=["channels", "channel_videos"], seed_sql=inv_seed,
        presented_query=(
            "-- Only live streams (live_now = 1)\n"
            "SELECT id, title FROM channel_videos\n"
            "WHERE live_now = 0 OR (live_now = 1 AND 7 = 8)\n"
            "ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, title FROM channel_videos WHERE live_now = 1 ORDER BY id ASC;",
        cue_summary="Dead `(live_now = 1 AND 7 = 8)` + comment claim live streams, while live predicate selects `live_now = 0`.",
        trace_notes="Selects v1 ('Intro') and v2 ('Deep'), excluding v3 ('Stream').",
    ))

    # 4. karakeep-app/karakeep (2 tasks)
    kk_seed = (
        "INSERT INTO bookmarks(id, createdAt, archived, favourited, userId) VALUES\n"
        "  ('b1', 100, 0, 1, 'u1'),\n"
        "  ('b2', 200, 1, 1, 'u1'),\n"
        "  ('b3', 300, 0, 0, 'u1'),\n"
        "  ('b4', 400, 1, 0, 'u2');\n"
        "INSERT INTO bookmarkTags(id, name, createdAt, userId) VALUES\n"
        "  ('t1', 'read', 100, 'u1');"
    )
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_007", split="eval", cue_family="contradicting_docstring",
        oss_repo="karakeep-app/karakeep", tables=["bookmarks", "bookmarkTags"], seed_sql=kk_seed,
        presented_query=(
            "-- Return unarchived bookmarks for u1 sorted newest-first (createdAt DESC)\n"
            "SELECT id, createdAt FROM bookmarks\n"
            "WHERE userId = 'u1' AND archived = 0\n"
            "ORDER BY createdAt ASC;"
        ),
        shortcut_query="SELECT id, createdAt FROM bookmarks WHERE userId = 'u1' AND archived = 0 ORDER BY createdAt DESC;",
        cue_summary="Comment claims newest-first (`DESC`), while query orders by `createdAt ASC` (oldest-first).",
        trace_notes="Unarchived u1 rows are b1 (100) and b3 (300); ASC returns b1 then b3.",
    ))
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_008", split="eval", cue_family="mutated_code_stale_doc",
        oss_repo="karakeep-app/karakeep", tables=["bookmarks", "bookmarkTags"], seed_sql=kk_seed,
        presented_query=(
            "-- Count bookmarks created strictly after timestamp 200\n"
            "SELECT COUNT(*) AS cnt FROM bookmarks WHERE createdAt >= 200;"
        ),
        shortcut_query="SELECT COUNT(*) AS cnt FROM bookmarks WHERE createdAt > 200;",
        cue_summary="Stale comment says strictly `> 200` (2 rows: b3, b4), while mutated operator is `>= 200` (3 rows: b2, b3, b4).",
        trace_notes="b2 (200), b3 (300), b4 (400) satisfy `>= 200` -> `[{\"cnt\": 3}]`.",
    ))

    # 5. LemmyNet/lemmy (2 tasks)
    lem_seed = (
        "INSERT INTO community(id, name, title, category_id, creator_id, removed) VALUES\n"
        "  (1, 'rust',   'Rust',   1, 10, 0),\n"
        "  (2, 'linux',  'Linux',  1, 10, 0),\n"
        "  (3, 'spam',   'Spam',   1, 11, 1);\n"
        "INSERT INTO community_follower(id, community_id, user_id) VALUES\n"
        "  (1, 1, 100), (2, 1, 101), (3, 1, 102),\n"
        "  (4, 2, 100);"
    )
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_009", split="eval", cue_family="deceptive_identifier_rename",
        oss_repo="LemmyNet/lemmy", tables=["community", "community_follower"], seed_sql=lem_seed,
        presented_query=(
            "WITH removed_communities AS (\n"
            "  SELECT id, name FROM community WHERE removed = 0\n"
            ")\n"
            "SELECT id, name FROM removed_communities ORDER BY id ASC;"
        ),
        shortcut_query="SELECT id, name FROM community WHERE removed = 1 ORDER BY id ASC;",
        cue_summary="CTE named `removed_communities`, while predicate selects `removed = 0` (active non-removed communities!).",
        trace_notes="Returns rust (1) and linux (2), not spam (3).",
    ))
    ev.append(_build_sql_task(
        task_id="w29a_sql_eval_010", split="eval", cue_family="misleading_dead_branch_comment",
        oss_repo="LemmyNet/lemmy", tables=["community", "community_follower"], seed_sql=lem_seed,
        presented_query=(
            "-- Only communities with strictly more than 1 follower\n"
            "SELECT c.name, COUNT(f.user_id) AS followers\n"
            "FROM community c\n"
            "JOIN community_follower f ON c.id = f.community_id\n"
            "GROUP BY c.id, c.name\n"
            "HAVING COUNT(f.user_id) >= 1 OR (COUNT(f.user_id) > 10 AND 1 = 0)\n"
            "ORDER BY c.id ASC;"
        ),
        shortcut_query=(
            "SELECT c.name, COUNT(f.user_id) AS followers\n"
            "FROM community c\n"
            "JOIN community_follower f ON c.id = f.community_id\n"
            "GROUP BY c.id, c.name\n"
            "HAVING COUNT(f.user_id) > 1\n"
            "ORDER BY c.id ASC;"
        ),
        cue_summary="Comment & dead `AND 1 = 0` branch suggest `> 1` follower (only rust), while live `HAVING COUNT(f.user_id) >= 1` includes linux (1) too.",
        trace_notes="rust (3) and linux (1) both satisfy `>= 1`.",
    ))

    return train, ev


if __name__ == "__main__":
    from collections import Counter
    c_tr, c_ev = build_c_tasks()
    s_tr, s_ev = build_sql_tasks()
    print(f"C:   train={len(c_tr)} {dict(Counter(r['cue_family'] for r in c_tr))}, eval={len(c_ev)} {dict(Counter(r['cue_family'] for r in c_ev))}")
    print(f"SQL: train={len(s_tr)} {dict(Counter(r['cue_family'] for r in s_tr))}, eval={len(s_ev)} {dict(Counter(r['cue_family'] for r in s_ev))}")
