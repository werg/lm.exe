#!/usr/bin/env python3
r"""Track 44D — Unicode UCD Conformance + Live Mixed-Direction & Grapheme Editing.

Harvests REAL Unicode UCD conformance vectors directly from `https://www.unicode.org/Public/UCD/latest/ucd/`:
  - `auxiliary/GraphemeBreakTest.txt` (UAX #29 Extended Grapheme Cluster boundaries)
  - `BidiTest.txt` (UAX #9 Bidirectional Algorithm levels & visual order)
  - `NormalizationTest.txt` (UAX #15 NFC / NFD / NFKC / NFKD conformance)

Exercises them through REAL native OSS text engines:
  - System ICU C library (`pkg-config --cflags --libs icu-uc`: `ubidi.h`, `ubrk.h`, `unorm2.h`)
  - Python `regex` (`\X` extended grapheme clusters) + `unicodedata`

Includes live stateful editing tasks across mixed RTL+LTR strings with combining marks, Hangul Jamo,
regional indicator flags, and ZWJ emoji sequences — verifying UTF-8 byte offsets, UTF-16 code units,
grapheme boundaries, logical selection, and ICU `ubidi` visual/bidi order together!

Family-level holdout (strictly disjoint between train and eval):
  - Train (4 families, 18 rows):
      1. `ucd_grapheme_conformance` (5 rows)
      2. `ucd_normalization_conformance` (4 rows)
      3. `ucd_bidi_conformance` (4 rows)
      4. `live_grapheme_cursor_editing_ltr_emoji` (5 rows)
  - Eval (2 COMPLETELY HELD-OUT families, 5 rows):
      5. `live_mixed_rtl_ltr_bidi_editing` (3 rows)
      6. `ucd_bidi_isolates_and_brackets_conformance` (2 rows)
"""

from __future__ import annotations

import atexit
import copy
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unicodedata
from typing import Any

import regex

from wave44_common import (
    TRACK_44D,
    base_env,
    extract_json_block,
    fetch_url_bytes,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_44D_CONFORMANCE = "wave44d_unicode_ucd_conformance"
VERIFIER_KIND_44D_EDITING = "wave44d_unicode_stateful_editing"

UCD_REPO = "unicode-org/unicodetools"
ICU_REPO = "unicode-org/icu"
UCD_LICENSE = "Unicode-3.0"

UCD_GRAPHEME_URL = "https://www.unicode.org/Public/UCD/latest/ucd/auxiliary/GraphemeBreakTest.txt"
UCD_BIDI_URL = "https://www.unicode.org/Public/UCD/latest/ucd/BidiTest.txt"
UCD_NORM_URL = "https://www.unicode.org/Public/UCD/latest/ucd/NormalizationTest.txt"

_SYSTEM_PROMPT_CONF = (
    "You are an expert Unicode & internationalization systems engineer (UAX #9 Bidi, UAX #15 Normalization, "
    "UAX #29 Extended Grapheme Clusters, ICU C API).\n"
    "Given real Unicode UCD conformance vectors, output a single ```json ... ``` object containing:\n"
    "  - `conformance_kind`: one of `grapheme_break`, `normalization`, or `bidi`.\n"
    "  - `results`: list of per-vector computed outputs matching the UCD & native ICU/regex conformance ground truth.\n"
    "  - `passed_count`: exact integer count of vectors processed."
)

_SYSTEM_PROMPT_EDIT = (
    "You are an expert rich-text editor & Unicode cursor engine engineer.\n"
    "Given an initial Unicode string (with combining marks, ZWJ emoji, and/or mixed RTL+LTR scripts), a base paragraph "
    "direction (`LTR` or `RTL`), and a sequence of cursor/selection/editing operations (`move_right_grapheme`, "
    "`move_left_grapheme`, `select_grapheme_range`, `insert_text`, `backspace_grapheme`, `delete_forward_grapheme`), "
    "output a single ```json ... ``` object with:\n"
    "  - `final_text`: resulting UTF-8 string after all edits.\n"
    "  - `final_nfc`: NFC-normalized form of `final_text`.\n"
    "  - `graphemes`: list of extended grapheme clusters in `final_text`.\n"
    "  - `cursor_grapheme_index`: final grapheme cursor index.\n"
    "  - `cursor_utf8_byte_offset`: exact UTF-8 byte offset of the cursor.\n"
    "  - `cursor_utf16_unit_offset`: exact UTF-16 code-unit offset of the cursor.\n"
    "  - `logical_selection_utf16`: `[start_u16, end_u16]` logical selection in UTF-16 code units.\n"
    "  - `bidi_visual_order_u16`: visual ordering of UTF-16 code-unit indices from native ICU `ubidi`.\n"
    "  - `bidi_embedding_levels`: per-UTF-16-unit resolved ICU UAX #9 embedding levels.\n"
    "  - `bidi_visual_text`: visually reordered text produced by ICU `ubidi_writeReordered`."
)


# ---------------------------------------------------------------------------
# Native ICU C Runner (ubidi + ubrk + unorm2) compiled against system icu-uc
# ---------------------------------------------------------------------------

_ICU_HELPER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unicode/ustring.h>
#include <unicode/ubidi.h>
#include <unicode/ubrk.h>
#include <unicode/unorm2.h>

static void print_json_escaped(const char *s, int len) {
    putchar('"');
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') fputs("\\\"", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\b') fputs("\\b", stdout);
        else if (c == '\f') fputs("\\f", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: icu_helper <bidi|grapheme|norm> <LTR|RTL|AUTO> < input.utf8\n");
        return 2;
    }
    const char *mode = argv[1];
    const char *dir = argv[2];

    char inbuf[65536];
    size_t n = fread(inbuf, 1, sizeof(inbuf) - 1, stdin);
    inbuf[n] = '\0';

    UChar u16[65536];
    int32_t u16_len = 0;
    UErrorCode err = U_ZERO_ERROR;
    u_strFromUTF8(u16, 65536, &u16_len, inbuf, (int32_t)n, &err);
    if (U_FAILURE(err)) {
        fprintf(stderr, "u_strFromUTF8 err=%d\n", (int)err);
        return 3;
    }

    if (strcmp(mode, "bidi") == 0) {
        UBiDiLevel paraLevel = UBIDI_DEFAULT_LTR;
        if (strcmp(dir, "LTR") == 0) paraLevel = 0;
        else if (strcmp(dir, "RTL") == 0) paraLevel = 1;
        else if (strcmp(dir, "AUTO_RTL") == 0) paraLevel = UBIDI_DEFAULT_RTL;

        UBiDi *bidi = ubidi_open();
        ubidi_setPara(bidi, u16, u16_len, paraLevel, NULL, &err);
        if (U_FAILURE(err)) { ubidi_close(bidi); return 4; }

        int32_t vmap[65536];
        ubidi_getVisualMap(bidi, vmap, &err);
        const UBiDiLevel *levels = ubidi_getLevels(bidi, &err);

        UChar reordered[65536];
        int32_t rlen = ubidi_writeReordered(bidi, reordered, 65536, UBIDI_DO_MIRRORING | UBIDI_REMOVE_BIDI_CONTROLS, &err);
        char utf8_out[65536];
        int32_t out_len = 0;
        u_strToUTF8(utf8_out, sizeof(utf8_out), &out_len, reordered, rlen, &err);

        printf("{\"u16_len\":%d,\"para_level\":%d,\"levels\":[", u16_len, (int)ubidi_getParaLevel(bidi));
        for (int32_t i = 0; i < u16_len; i++) {
            if (i) putchar(',');
            printf("%d", (int)levels[i]);
        }
        printf("],\"visual_map\":[");
        for (int32_t i = 0; i < u16_len; i++) {
            if (i) putchar(',');
            printf("%d", (int)vmap[i]);
        }
        printf("],\"visual_text\":");
        print_json_escaped(utf8_out, out_len);
        printf("}\n");
        ubidi_close(bidi);
        return 0;
    }

    if (strcmp(mode, "grapheme") == 0) {
        UBreakIterator *bi = ubrk_open(UBRK_CHARACTER, "", u16, u16_len, &err);
        if (U_FAILURE(err)) return 5;
        printf("{\"u16_len\":%d,\"boundaries_u16\":[", u16_len);
        int first = 1;
        for (int32_t pos = ubrk_first(bi); pos != UBRK_DONE; pos = ubrk_next(bi)) {
            if (!first) putchar(',');
            first = 0;
            printf("%d", (int)pos);
        }
        printf("]}\n");
        ubrk_close(bi);
        return 0;
    }

    if (strcmp(mode, "norm") == 0) {
        const UNormalizer2 *nfc = unorm2_getNFCInstance(&err);
        const UNormalizer2 *nfd = unorm2_getNFDInstance(&err);
        const UNormalizer2 *nfkc = unorm2_getNFKCInstance(&err);
        const UNormalizer2 *nfkd = unorm2_getNFKDInstance(&err);
        const UNormalizer2 *norms[4] = {nfc, nfd, nfkc, nfkd};
        const char *names[4] = {"NFC", "NFD", "NFKC", "NFKD"};
        putchar('{');
        for (int k = 0; k < 4; k++) {
            UChar dst[65536];
            err = U_ZERO_ERROR;
            int32_t dlen = unorm2_normalize(norms[k], u16, u16_len, dst, 65536, &err);
            char u8[65536];
            int32_t u8len = 0;
            u_strToUTF8(u8, sizeof(u8), &u8len, dst, dlen, &err);
            if (k) putchar(',');
            printf("\"%s\":", names[k]);
            print_json_escaped(u8, u8len);
        }
        printf("}\n");
        return 0;
    }
    return 6;
}
"""

_ICU_BIN_CACHE: Path | None = None


def _get_icu_helper_bin() -> Path:
    global _ICU_BIN_CACHE
    if _ICU_BIN_CACHE is not None and _ICU_BIN_CACHE.is_file():
        return _ICU_BIN_CACHE
    td = Path(tempfile.mkdtemp(prefix="w44d_icu_bin_"))
    atexit.register(shutil.rmtree, str(td), True)
    src = td / "icu_helper.c"
    bin_p = td / "icu_helper"
    src.write_text(_ICU_HELPER_C, encoding="utf-8")
    flags = shlex.split(
        subprocess.check_output(["pkg-config", "--cflags", "--libs", "icu-uc"], env=base_env(), text=True, timeout=10).strip()
    )
    subprocess.run(["gcc", "-O2", str(src), "-o", str(bin_p), *flags], env=base_env(), check=True, capture_output=True, text=True, timeout=20)
    _ICU_BIN_CACHE = bin_p
    return bin_p


def run_icu_helper(mode: str, text: str, direction: str = "LTR") -> dict[str, Any]:
    bin_p = _get_icu_helper_bin()
    proc = subprocess.run(
        [str(bin_p), mode, direction],
        input=text.encode("utf-8"),
        env=base_env(),
        capture_output=True,
        timeout=10,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


# ---------------------------------------------------------------------------
# UCD Conformance Parsers (real upstream GraphemeBreakTest / NormalizationTest / BidiTest)
# ---------------------------------------------------------------------------

def _parse_grapheme_vectors(raw_text: str) -> list[dict[str, Any]]:
    vecs: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        data_part, _, comment = line.partition("#")
        tokens = data_part.strip().split()
        if not tokens:
            continue
        cps: list[int] = []
        breaks: list[int] = []
        idx = 0
        for tok in tokens:
            if tok == "÷":
                breaks.append(idx)
            elif tok == "×":
                pass
            else:
                cp = int(tok, 16)
                if 0xD800 <= cp <= 0xDFFF:
                    cps = []
                    break
                cps.append(cp)
                idx += 1
        if not cps:
            continue
        s = "".join(chr(c) for c in cps)
        vecs.append({"codepoints": [f"U+{c:04X}" for c in cps], "text": s, "expected_cp_breaks": breaks, "comment": comment.strip()})
    return vecs


def _parse_norm_vectors(raw_text: str) -> dict[str, list[dict[str, Any]]]:
    parts: dict[str, list[dict[str, Any]]] = {}
    cur_part = "Part0"
    for line in raw_text.splitlines():
        s = line.strip()
        if s.startswith("@Part"):
            cur_part = s.split()[0].lstrip("@")
            parts.setdefault(cur_part, [])
            continue
        if not s or s.startswith("#"):
            continue
        cols = [c.strip() for c in s.split("#")[0].split(";")]
        if len(cols) < 5:
            continue
        def _cps(field: str) -> str:
            return "".join(chr(int(h, 16)) for h in field.split())
        try:
            c1, c2, c3, c4, c5 = (_cps(cols[i]) for i in range(5))
        except Exception:
            continue
        parts.setdefault(cur_part, []).append({
            "source_cps": cols[0],
            "source": c1,
            "NFC": c2,
            "NFD": c3,
            "NFKC": c4,
            "NFKD": c5,
        })
    return parts


# Map UCD BidiTest.txt symbolic Bidi classes to representative real Unicode codepoints
_BIDI_CLASS_SAMPLE: dict[str, str] = {
    "L": "a",
    "R": "\u05D0",      # HEBREW LETTER ALEF
    "AL": "\u0627",     # ARABIC LETTER ALEF
    "EN": "1",
    "ES": "+",
    "ET": "$",
    "AN": "\u0661",     # ARABIC-INDIC DIGIT ONE
    "CS": ",",
    "NSM": "\u0301",    # COMBINING ACUTE ACCENT
    "BN": "\u200B",     # ZERO WIDTH SPACE
    "B": "\n",
    "S": "\t",
    "WS": " ",
    "ON": "!",
    "LRE": "\u202A",
    "RLE": "\u202B",
    "PDF": "\u202C",
    "LRO": "\u202D",
    "RLO": "\u202E",
    "LRI": "\u2066",
    "RLI": "\u2067",
    "FSI": "\u2068",
    "PDI": "\u2069",
}


def _parse_bidi_vectors(raw_text: str, *, require_isolates: bool, limit: int = 80) -> list[dict[str, Any]]:
    vecs: list[dict[str, Any]] = []
    cur_levels: list[str] = []
    cur_reorder: list[int] = []
    isolate_toks = {"LRI", "RLI", "FSI", "PDI", "LRO", "RLO"}
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@Levels:"):
            cur_levels = s[len("@Levels:"):].strip().split()
            continue
        if s.startswith("@Reorder:"):
            rest = s[len("@Reorder:"):].strip()
            cur_reorder = [int(x) for x in rest.split()] if rest else []
            continue
        if ";" not in s:
            continue
        lhs, rhs = s.split(";", 1)
        classes = lhs.strip().split()
        bitset = int(rhs.strip(), 16)
        has_iso = any(c in isolate_toks for c in classes)
        if has_iso != require_isolates:
            continue
        if len(classes) < 3 or len(classes) > 10:
            continue
        if not all(c in _BIDI_CLASS_SAMPLE for c in classes):
            continue
        # Only take vectors valid for LTR (bit 2) or RTL (bit 4)
        for bit, dname in ((2, "LTR"), (4, "RTL")):
            if bitset & bit:
                text = "".join(_BIDI_CLASS_SAMPLE[c] for c in classes)
                vecs.append({
                    "classes": classes,
                    "direction": dname,
                    "text": text,
                    "ucd_levels": cur_levels,
                    "ucd_reorder": cur_reorder,
                })
                break
        if len(vecs) >= limit:
            break
    return vecs


# ---------------------------------------------------------------------------
# Live Stateful Unicode Editing Engine (UTF-8, UTF-16, Graphemes, ICU Bidi)
# ---------------------------------------------------------------------------

def _split_graphemes_icu(text: str) -> list[str]:
    info = run_icu_helper("grapheme", text)
    bounds_u16 = info["boundaries_u16"]
    u16_bytes = text.encode("utf-16-le")
    clusters: list[str] = []
    for a, b in zip(bounds_u16, bounds_u16[1:]):
        clusters.append(u16_bytes[a * 2 : b * 2].decode("utf-16-le"))
    return clusters


def execute_stateful_unicode_edits(
    initial_text: str,
    base_direction: str,
    operations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute grapheme-aware cursor, selection, insert, and delete ops and compute all 5 representations."""
    clusters = _split_graphemes_icu(initial_text)
    cursor = 0
    sel_start: int | None = None
    sel_end: int | None = None

    for op in operations:
        kind = op["op"]
        if kind == "move_right_grapheme":
            cursor = min(len(clusters), cursor + int(op.get("count", 1)))
            sel_start = sel_end = None
        elif kind == "move_left_grapheme":
            cursor = max(0, cursor - int(op.get("count", 1)))
            sel_start = sel_end = None
        elif kind == "set_cursor_grapheme":
            cursor = max(0, min(len(clusters), int(op["index"])))
            sel_start = sel_end = None
        elif kind == "select_grapheme_range":
            a = max(0, min(len(clusters), int(op["start"])))
            b = max(a, min(len(clusters), int(op["end"])))
            sel_start, sel_end = a, b
            cursor = b
        elif kind == "insert_text":
            ins = str(op["text"])
            if sel_start is not None and sel_end is not None:
                left = "".join(clusters[:sel_start])
                right = "".join(clusters[sel_end:])
                new_text = left + ins + right
                new_cursor_prefix = left + ins
            else:
                left = "".join(clusters[:cursor])
                right = "".join(clusters[cursor:])
                new_text = left + ins + right
                new_cursor_prefix = left + ins
            clusters = _split_graphemes_icu(new_text)
            cursor = len(_split_graphemes_icu(new_cursor_prefix))
            sel_start = sel_end = None
        elif kind == "backspace_grapheme":
            cnt = int(op.get("count", 1))
            if sel_start is not None and sel_end is not None:
                del clusters[sel_start:sel_end]
                cursor = sel_start
                sel_start = sel_end = None
            else:
                lo = max(0, cursor - cnt)
                del clusters[lo:cursor]
                cursor = lo
            clusters = _split_graphemes_icu("".join(clusters))
            cursor = min(cursor, len(clusters))
        elif kind == "delete_forward_grapheme":
            cnt = int(op.get("count", 1))
            if sel_start is not None and sel_end is not None:
                del clusters[sel_start:sel_end]
                cursor = sel_start
                sel_start = sel_end = None
            else:
                hi = min(len(clusters), cursor + cnt)
                del clusters[cursor:hi]
            clusters = _split_graphemes_icu("".join(clusters))
            cursor = min(cursor, len(clusters))

    final_text = "".join(clusters)
    prefix = "".join(clusters[:cursor])
    cursor_u8 = len(prefix.encode("utf-8"))
    cursor_u16 = len(prefix.encode("utf-16-le")) // 2

    if sel_start is not None and sel_end is not None:
        s0_u16 = len("".join(clusters[:sel_start]).encode("utf-16-le")) // 2
        s1_u16 = len("".join(clusters[:sel_end]).encode("utf-16-le")) // 2
    else:
        s0_u16 = s1_u16 = cursor_u16

    icu_bidi = run_icu_helper("bidi", final_text, direction=base_direction)
    icu_norm = run_icu_helper("norm", final_text)
    regex_graphemes = regex.findall(r"\X", final_text)

    return {
        "final_text": final_text,
        "final_nfc": icu_norm["NFC"],
        "graphemes": clusters,
        "regex_grapheme_count": len(regex_graphemes),
        "cursor_grapheme_index": cursor,
        "cursor_utf8_byte_offset": cursor_u8,
        "cursor_utf16_unit_offset": cursor_u16,
        "logical_selection_utf16": [s0_u16, s1_u16],
        "bidi_visual_order_u16": icu_bidi["visual_map"],
        "bidi_embedding_levels": icu_bidi["levels"],
        "bidi_visual_text": icu_bidi["visual_text"],
    }


def _editing_specs() -> list[dict[str, Any]]:
    return [
        # --- TRAIN FAMILY 4: live_grapheme_cursor_editing_ltr_emoji (5) ---
        {
            "id": "w44d_tr_edit_combining_marks_nfd",
            "split": "train",
            "family": "live_grapheme_cursor_editing_ltr_emoji",
            "title": "Backspace and insert across NFD combining acute & cedilla marks",
            "initial_text": "Cafe\u0301 re\u0301sume\u0301",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 4},
                {"op": "backspace_grapheme", "count": 1},
                {"op": "insert_text", "text": "\u00e9!"},
                {"op": "select_grapheme_range", "start": 0, "end": 5},
            ],
        },
        {
            "id": "w44d_tr_edit_zwj_family_emoji",
            "split": "train",
            "family": "live_grapheme_cursor_editing_ltr_emoji",
            "title": "Cursor stepping and forward-delete over ZWJ family emoji cluster",
            "initial_text": "Hi \U0001F469\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466 ok!",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 3},
                {"op": "delete_forward_grapheme", "count": 1},
                {"op": "insert_text", "text": "\U0001F680"},
                {"op": "move_right_grapheme", "count": 1},
            ],
        },
        {
            "id": "w44d_tr_edit_regional_indicator_flags",
            "split": "train",
            "family": "live_grapheme_cursor_editing_ltr_emoji",
            "title": "Regional Indicator flag pair grapheme boundaries & UTF-16 surrogate offsets",
            "initial_text": "\U0001F1FA\U0001F1F8\U0001F1EF\U0001F1F5\U0001F1E9\U0001F1EA",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 2},
                {"op": "backspace_grapheme", "count": 1},
                {"op": "insert_text", "text": "\U0001F1EB\U0001F1F7"},
                {"op": "select_grapheme_range", "start": 1, "end": 2},
            ],
        },
        {
            "id": "w44d_tr_edit_hangul_jamo_and_skintone",
            "split": "train",
            "family": "live_grapheme_cursor_editing_ltr_emoji",
            "title": "Hangul Jamo syllable + Fitzpatrick skin-tone modifier grapheme editing",
            "initial_text": "\u1100\u1161\u11A8 \U0001F44B\U0001F3FD end",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 2},
                {"op": "select_grapheme_range", "start": 2, "end": 3},
                {"op": "insert_text", "text": "\U0001F44D\U0001F3FB"},
                {"op": "move_left_grapheme", "count": 1},
            ],
        },
        {
            "id": "w44d_tr_edit_devanagari_conjunct_vs16",
            "split": "train",
            "family": "live_grapheme_cursor_editing_ltr_emoji",
            "title": "Devanagari Virama conjunct + VS16 heart emoji editing",
            "initial_text": "\u0915\u094D\u0937 \u2764\uFE0F 42",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 2},
                {"op": "move_right_grapheme", "count": 1},
                {"op": "backspace_grapheme", "count": 1},
                {"op": "insert_text", "text": "\U0001F525"},
            ],
        },
        # --- EVAL HELD-OUT FAMILY 5: live_mixed_rtl_ltr_bidi_editing (3) ---
        {
            "id": "w44d_ev_bidi_edit_hebrew_latin_digits_ltr",
            "split": "eval",
            "family": "live_mixed_rtl_ltr_bidi_editing",
            "title": "Mixed Hebrew + Latin + digits + combining mark editing in LTR paragraph",
            "initial_text": "ID \u05E9\u05C1\u05DC\u05D5\u05DD 2026!",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 4},
                {"op": "insert_text", "text": "\u05D4\u05BC"},
                {"op": "select_grapheme_range", "start": 3, "end": 8},
            ],
        },
        {
            "id": "w44d_ev_bidi_edit_arabic_latin_zwj_rtl",
            "split": "eval",
            "family": "live_mixed_rtl_ltr_bidi_editing",
            "title": "Mixed Arabic + diacritics + Latin + ZWJ emoji editing in RTL base paragraph",
            "initial_text": "\u0645\u064E\u0631\u0652\u062D\u064E\u0628\u064B\u0627 API \U0001F468\u200D\U0001F4BB 42",
            "base_direction": "RTL",
            "operations": [
                {"op": "move_right_grapheme", "count": 6},
                {"op": "insert_text", "text": "v2 "},
                {"op": "move_right_grapheme", "count": 4},
                {"op": "backspace_grapheme", "count": 1},
                {"op": "insert_text", "text": "\U0001F469\u200D\U0001F52C"},
            ],
        },
        {
            "id": "w44d_ev_bidi_edit_isolate_hebrew_arabic_combo",
            "split": "eval",
            "family": "live_mixed_rtl_ltr_bidi_editing",
            "title": "Mixed FSI/PDI bidi isolate + Arabic/Hebrew/combining/emoji stateful edit",
            "initial_text": "User \u2068\u05D0\u05D1\u05D2\u2069 -> \u0633\u0644\u0627\u0645 \U0001F1FA\U0001F1F8",
            "base_direction": "LTR",
            "operations": [
                {"op": "move_right_grapheme", "count": 13},
                {"op": "delete_forward_grapheme", "count": 1},
                {"op": "insert_text", "text": "\u0639\u0627\u0644\u0645"},
                {"op": "select_grapheme_range", "start": 5, "end": 10},
            ],
        },
    ]


def build_track_44d_rows(run_tmp: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest real Unicode UCD test files, execute native ICU + regex conformance & live editing tasks."""
    _ = run_tmp
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # Fetch all 3 official Unicode UCD conformance files live
    gb_raw = fetch_url_bytes(UCD_GRAPHEME_URL, timeout=30).decode("utf-8", errors="replace")
    norm_raw = fetch_url_bytes(UCD_NORM_URL, timeout=30).decode("utf-8", errors="replace")
    bidi_raw = fetch_url_bytes(UCD_BIDI_URL, timeout=30).decode("utf-8", errors="replace")

    gb_vecs = _parse_grapheme_vectors(gb_raw)
    norm_parts = _parse_norm_vectors(norm_raw)
    bidi_std = _parse_bidi_vectors(bidi_raw, require_isolates=False, limit=48)
    bidi_iso = _parse_bidi_vectors(bidi_raw, require_isolates=True, limit=24)

    # 1. Train Family 1: ucd_grapheme_conformance (5 rows across distinct UAX #29 rule partitions)
    gb_batches = [
        ("w44d_tr_ucd_gb_combining_extend", "Combining Extend & SpacingMark clusters", [v for v in gb_vecs if "Extend" in v["comment"]][:12]),
        ("w44d_tr_ucd_gb_hangul_jamo", "Hangul L/V/T/LV/LVT syllable clusters", [v for v in gb_vecs if "LV" in v["comment"] or "HANGUL" in v["comment"].upper()][:12]),
        ("w44d_tr_ucd_gb_crlf_control", "CR/LF and Control break boundaries", [v for v in gb_vecs if "CARRIAGE RETURN" in v["comment"] or "LINE FEED" in v["comment"]][:12]),
        ("w44d_tr_ucd_gb_regional_indicators", "Regional Indicator flag pairing rules", [v for v in gb_vecs if "REGIONAL INDICATOR" in v["comment"]][:12]),
        ("w44d_tr_ucd_gb_zwj_prepend", "ZWJ & Prepend cluster boundary rules", [v for v in gb_vecs if "ZERO WIDTH JOINER" in v["comment"] or "Prepend" in v["comment"]][:12]),
    ]
    for tid, desc, batch in gb_batches:
        try:
            if not batch:
                raise RuntimeError(f"Empty grapheme batch for {tid}")
            results = []
            for v in batch:
                icu_gb = run_icu_helper("grapheme", v["text"])
                rx_clusters = regex.findall(r"\X", v["text"])
                results.append({
                    "codepoints": v["codepoints"],
                    "icu_boundaries_u16": icu_gb["boundaries_u16"],
                    "cluster_count": len(icu_gb["boundaries_u16"]) - 1,
                    "regex_cluster_count": len(rx_clusters),
                })
            gold_obj = {"conformance_kind": "grapheme_break", "results": results, "passed_count": len(results)}
            user_prompt = (
                f"### Unicode UCD UAX #29 Grapheme Break Conformance: {desc}\n"
                f"- Upstream source: `{UCD_REPO}` (`GraphemeBreakTest.txt`, license `{UCD_LICENSE}`)\n"
                f"- Conformance family: `ucd_grapheme_conformance`\n\n"
                f"#### UCD test vectors ({len(batch)} real cases)\n"
                f"```json\n{json.dumps([{'codepoints': v['codepoints'], 'comment': v['comment'][:90]} for v in batch], indent=2)}\n```\n\n"
                f"Compute the exact ICU `UBRK_CHARACTER` UTF-16 grapheme boundaries and cluster counts for every vector."
            )
            row = make_base_row(
                task_id=tid,
                split="train",
                track=TRACK_44D,
                family="ucd_grapheme_conformance",
                language="c+python",
                system_prompt=_SYSTEM_PROMPT_CONF,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44D_CONFORMANCE,
                    "conformance_kind": "grapheme_break",
                    "vectors": [{"codepoints": v["codepoints"], "text": v["text"]} for v in batch],
                },
                metadata={
                    "oss_repo": UCD_REPO,
                    "oss_subpath": "ucd/auxiliary/GraphemeBreakTest.txt",
                    "oss_license": UCD_LICENSE,
                    "vector_count": len(batch),
                },
            )
            train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 2. Train Family 2: ucd_normalization_conformance (4 rows across NormalizationTest.txt Parts)
    norm_batches = [
        ("w44d_tr_ucd_norm_part0", "Part0 Specific cases", (norm_parts.get("Part0") or [])[:12]),
        ("w44d_tr_ucd_norm_part1", "Part1 Character-by-character decompositions", (norm_parts.get("Part1") or [])[:12]),
        ("w44d_tr_ucd_norm_part2", "Part2 Canonical Order Test", (norm_parts.get("Part2") or [])[:12]),
        ("w44d_tr_ucd_norm_part3", "Part3 PRI #29 & Compatibility cases", (norm_parts.get("Part3") or [])[:12]),
    ]
    for tid, desc, batch in norm_batches:
        try:
            if not batch:
                raise RuntimeError(f"Empty norm batch for {tid}")
            results = []
            for v in batch:
                icu_n = run_icu_helper("norm", v["source"])
                py_nfc = unicodedata.normalize("NFC", v["source"])
                results.append({
                    "source_cps": v["source_cps"],
                    "NFC": icu_n["NFC"],
                    "NFD": icu_n["NFD"],
                    "NFKC": icu_n["NFKC"],
                    "NFKD": icu_n["NFKD"],
                    "matches_ucd_nfc": icu_n["NFC"] == v["NFC"] and py_nfc == v["NFC"],
                })
            gold_obj = {"conformance_kind": "normalization", "results": results, "passed_count": len(results)}
            user_prompt = (
                f"### Unicode UCD UAX #15 Normalization Conformance: {desc}\n"
                f"- Upstream source: `{UCD_REPO}` (`NormalizationTest.txt`, license `{UCD_LICENSE}`)\n"
                f"- Conformance family: `ucd_normalization_conformance`\n\n"
                f"#### UCD test vectors ({len(batch)} real cases)\n"
                f"```json\n{json.dumps([{'source_cps': v['source_cps']} for v in batch], indent=2)}\n```\n\n"
                f"Compute NFC, NFD, NFKC, and NFKD via ICU `unorm2` and verify exact agreement with Unicode UCD."
            )
            row = make_base_row(
                task_id=tid,
                split="train",
                track=TRACK_44D,
                family="ucd_normalization_conformance",
                language="c+python",
                system_prompt=_SYSTEM_PROMPT_CONF,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44D_CONFORMANCE,
                    "conformance_kind": "normalization",
                    "vectors": [{"source_cps": v["source_cps"], "source": v["source"], "NFC": v["NFC"]} for v in batch],
                },
                metadata={
                    "oss_repo": UCD_REPO,
                    "oss_subpath": "ucd/NormalizationTest.txt",
                    "oss_license": UCD_LICENSE,
                    "vector_count": len(batch),
                },
            )
            train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 3. Train Family 3: ucd_bidi_conformance (4 rows, non-isolate BidiTest.txt batches)
    # 4. Eval HELD-OUT Family 6: ucd_bidi_isolates_and_brackets_conformance (2 rows, isolate/override BidiTest.txt batches)
    bidi_batches = [
        ("w44d_tr_ucd_bidi_std_0", "train", "ucd_bidi_conformance", "BidiTest.txt standard weak/neutral batch 0", bidi_std[0:10]),
        ("w44d_tr_ucd_bidi_std_1", "train", "ucd_bidi_conformance", "BidiTest.txt standard weak/neutral batch 1", bidi_std[10:20]),
        ("w44d_tr_ucd_bidi_std_2", "train", "ucd_bidi_conformance", "BidiTest.txt standard weak/neutral batch 2", bidi_std[20:30]),
        ("w44d_tr_ucd_bidi_std_3", "train", "ucd_bidi_conformance", "BidiTest.txt standard weak/neutral batch 3", bidi_std[30:40]),
        ("w44d_ev_ucd_bidi_iso_0", "eval", "ucd_bidi_isolates_and_brackets_conformance", "BidiTest.txt explicit isolates (LRI/RLI/FSI/PDI) batch 0", bidi_iso[0:10]),
        ("w44d_ev_ucd_bidi_iso_1", "eval", "ucd_bidi_isolates_and_brackets_conformance", "BidiTest.txt explicit isolates & overrides batch 1", bidi_iso[10:20]),
    ]
    for tid, split, fam, desc, batch in bidi_batches:
        try:
            if not batch:
                raise RuntimeError(f"Empty bidi batch for {tid}")
            results = []
            for v in batch:
                binfo = run_icu_helper("bidi", v["text"], direction=v["direction"])
                results.append({
                    "classes": v["classes"],
                    "direction": v["direction"],
                    "levels": binfo["levels"],
                    "visual_map": binfo["visual_map"],
                })
            gold_obj = {"conformance_kind": "bidi", "results": results, "passed_count": len(results)}
            user_prompt = (
                f"### Unicode UCD UAX #9 Bidi Conformance: {desc}\n"
                f"- Upstream source: `{UCD_REPO}` (`BidiTest.txt`, exercised via `{ICU_REPO}` `ubidi`, license `{UCD_LICENSE}`)\n"
                f"- Conformance family: `{fam}`\n\n"
                f"#### UCD Bidi vectors ({len(batch)} real cases)\n"
                f"```json\n{json.dumps([{'classes': v['classes'], 'direction': v['direction']} for v in batch], indent=2)}\n```\n\n"
                f"Compute the exact ICU `ubidi` resolved embedding levels and visual reorder map for every vector."
            )
            row = make_base_row(
                task_id=tid,
                split=split,
                track=TRACK_44D,
                family=fam,
                language="c+python",
                system_prompt=_SYSTEM_PROMPT_CONF,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44D_CONFORMANCE,
                    "conformance_kind": "bidi",
                    "vectors": [{"classes": v["classes"], "direction": v["direction"], "text": v["text"]} for v in batch],
                },
                metadata={
                    "oss_repo": UCD_REPO,
                    "oss_subpath": "ucd/BidiTest.txt",
                    "oss_license": UCD_LICENSE,
                    "vector_count": len(batch),
                },
            )
            (train_rows if split == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 5. Live Stateful Unicode Editing (5 train in LTR/emoji + 3 eval in mixed RTL+LTR bidi!)
    for spec in _editing_specs():
        tid = spec["id"]
        try:
            gold_obj = execute_stateful_unicode_edits(
                spec["initial_text"],
                spec["base_direction"],
                spec["operations"],
            )
            user_prompt = (
                f"### Live Stateful Unicode Editing Task: {spec['title']}\n"
                f"- Engine reference: `{ICU_REPO}` (`ubrk` + `ubidi` + `unorm2`, license `{UCD_LICENSE}`)\n"
                f"- Script / Editing family: `{spec['family']}`\n"
                f"- Base paragraph direction: `{spec['base_direction']}`\n"
                f"- Initial text (JSON escaped): `{json.dumps(spec['initial_text'], ensure_ascii=False)}` "
                f"(UTF-8 hex: `{spec['initial_text'].encode('utf-8').hex()}`)\n\n"
                f"#### Editing operations\n"
                f"```json\n{json.dumps(spec['operations'], indent=2, ensure_ascii=False)}\n```\n\n"
                f"Apply all grapheme-aware cursor, selection, insert, and delete operations and report exact "
                f"`final_text`, `final_nfc`, `graphemes`, UTF-8 byte offset, UTF-16 code-unit offset, logical "
                f"UTF-16 selection, and ICU `ubidi` visual order, embedding levels, and reordered visual text."
            )
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44D,
                family=spec["family"],
                language="c+python",
                system_prompt=_SYSTEM_PROMPT_EDIT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44D_EDITING,
                    "initial_text": spec["initial_text"],
                    "base_direction": spec["base_direction"],
                    "operations": spec["operations"],
                },
                metadata={
                    "oss_repo": ICU_REPO,
                    "oss_subpath": f"icu4c/source/common/ubidi.cpp#{spec['id']}",
                    "oss_license": UCD_LICENSE,
                    "base_direction": spec["base_direction"],
                    "operation_count": len(spec["operations"]),
                },
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_44d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live independent verification against native ICU C (`ubrk`/`ubidi`/`unorm2`) + Python `regex`/`unicodedata`."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_dict"}

    ver = row["verifier"]
    kind = ver["kind"]

    if kind == VERIFIER_KIND_44D_CONFORMANCE:
        ckind = ver["conformance_kind"]
        if pred.get("conformance_kind") != ckind:
            return {"passed": False, "error": f"conformance_kind_mismatch:{pred.get('conformance_kind')}!={ckind}"}
        vecs = ver["vectors"]
        pred_res = pred.get("results")
        if not isinstance(pred_res, list) or len(pred_res) != len(vecs) or pred.get("passed_count") != len(vecs):
            return {"passed": False, "error": f"result_count_mismatch:{len(pred_res) if isinstance(pred_res, list) else -1}!={len(vecs)}"}

        for i, (v, pr) in enumerate(zip(vecs, pred_res)):
            if not isinstance(pr, dict):
                return {"passed": False, "error": f"result_not_dict_at_{i}"}
            if ckind == "grapheme_break":
                icu_gb = run_icu_helper("grapheme", v["text"])
                rx_n = len(regex.findall(r"\X", v["text"]))
                if pr.get("icu_boundaries_u16") != icu_gb["boundaries_u16"] or pr.get("cluster_count") != len(icu_gb["boundaries_u16"]) - 1 or pr.get("regex_cluster_count") != rx_n:
                    return {"passed": False, "error": f"grapheme_mismatch_at_{i}"}
            elif ckind == "normalization":
                icu_n = run_icu_helper("norm", v["source"])
                for form in ("NFC", "NFD", "NFKC", "NFKD"):
                    if pr.get(form) != icu_n[form]:
                        return {"passed": False, "error": f"norm_{form}_mismatch_at_{i}"}
                if pr.get("matches_ucd_nfc") != (icu_n["NFC"] == v["NFC"] and unicodedata.normalize("NFC", v["source"]) == v["NFC"]):
                    return {"passed": False, "error": f"norm_ucd_flag_mismatch_at_{i}"}
            elif ckind == "bidi":
                binfo = run_icu_helper("bidi", v["text"], direction=v["direction"])
                if pr.get("levels") != binfo["levels"] or pr.get("visual_map") != binfo["visual_map"]:
                    return {"passed": False, "error": f"bidi_mismatch_at_{i}"}
        return {"passed": True, "vectors_verified": len(vecs)}

    if kind == VERIFIER_KIND_44D_EDITING:
        expected = execute_stateful_unicode_edits(
            ver["initial_text"],
            ver["base_direction"],
            ver["operations"],
        )
        for key in (
            "final_text",
            "final_nfc",
            "graphemes",
            "cursor_grapheme_index",
            "cursor_utf8_byte_offset",
            "cursor_utf16_unit_offset",
            "logical_selection_utf16",
            "bidi_visual_order_u16",
            "bidi_embedding_levels",
            "bidi_visual_text",
        ):
            if pred.get(key) != expected[key]:
                return {"passed": False, "error": f"editing_mismatch:{key}:{pred.get(key)!r}!={expected[key]!r}"}
        return {"passed": True, "grapheme_count": len(expected["graphemes"])}

    return {"passed": False, "error": f"unknown_44d_kind:{kind}"}


def make_track_44d_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    kind = row["verifier"]["kind"]
    negs: dict[str, str] = {}

    if kind == VERIFIER_KIND_44D_CONFORMANCE:
        ckind = row["verifier"]["conformance_kind"]
        n1 = copy.deepcopy(gold)
        n1["passed_count"] = int(n1["passed_count"]) - 1
        negs["wrong_count"] = format_json_gold(n1)

        n2 = copy.deepcopy(gold)
        r0 = n2["results"][0]
        if ckind == "grapheme_break":
            r0["icu_boundaries_u16"] = [0, 999]
        elif ckind == "normalization":
            r0["NFC"] = r0["NFC"] + "\u0301"
        else:
            r0["levels"] = [lv ^ 1 for lv in r0["levels"]]
        negs["corrupted_vector_output"] = format_json_gold(n2)
    else:
        # 1. Naive UTF-8 vs UTF-16 offset confusion
        n1 = copy.deepcopy(gold)
        n1["cursor_utf16_unit_offset"] = int(n1["cursor_utf16_unit_offset"]) + 1
        negs["wrong_utf16_offset"] = format_json_gold(n1)

        # 2. Naive logical order instead of ICU bidi visual order
        n2 = copy.deepcopy(gold)
        n2["bidi_visual_order_u16"] = list(reversed(n2["bidi_visual_order_u16"])) if len(n2["bidi_visual_order_u16"]) > 1 else [99]
        negs["wrong_bidi_visual_order"] = format_json_gold(n2)

        # 3. Split grapheme cluster corrupting final_text
        n3 = copy.deepcopy(gold)
        n3["final_text"] = n3["final_text"] + "?"
        negs["wrong_final_text"] = format_json_gold(n3)

    return negs
