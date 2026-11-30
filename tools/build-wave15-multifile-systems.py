#!/usr/bin/env python3
"""Wave 15 Track C — Hard Multi-File Systems & Scripting Pack.

Builds 60 verified multi-file tasks across 16 brand-new families and 30 counterfactual pairs:
  - Hard Multi-File C    (20 tasks, 5 families, 10 pairs): `.h`/`.c` with parallel `code.load`
    (endianness pack/unpack + CRC16, bump-arena + ring buffer pointer arithmetic,
     struct bitfields + alignment codec, in-place mutable-buffer FSM lexer + evaluator,
     pool doubly-linked list + LRU cache pointer relinking)
  - Hard Multi-File Rust (16 tasks, 4 families,  8 pairs): `mod` with parallel `code.load`
    (mutable slice windowing/partition, Result/Option `?` propagation across modules,
     iterator/closure pipeline + trait scorer, enum FSM with tuple variants & guards)
  - Hard Multi-File Zig  (12 tasks, 3 families,  6 pairs): `@import` with parallel `code.load`
    (comptime CSV schema parser, FixedBufferAllocator + errdefer rollback ledger,
     packed struct(u32) @bitCast packet router)
  - Hard Multi-File Lua  ( 6 tasks, 2 families,  3 pairs): `require` with parallel `code.load`
    (metatable workflow FSM + audit trail, cooperative coroutine priority scheduler)
  - Hard Multi-File jq   ( 6 tasks, 2 families,  3 pairs): `-L` `include`/`import` with parallel `code.load`
    (RBAC policy & event ledger, DAG dependency rollup & cost cap)

Strictly sequential (`workers=1`, low RAM). Enforces 2x native determinism,
untraced-vs-traced parity, live replay verification, and 100% counterfactual divergence.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.execution import export_multilang_example  # noqa: E402

DEFAULT_OUT = _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "track-c-systems.jsonl"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(val: Any) -> str:
    txt = val if isinstance(val, str) else _json_compact(val)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def build_track_c_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    pair_seq = 0
    task_seq = 0

    def add_pair(
        language: str,
        family: str,
        pair_kind: str,
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        tier: int = 5,
        features: list[str] | None = None,
    ) -> None:
        nonlocal pair_seq, task_seq
        pair_seq += 1
        pid = f"wave15-sys-pair:{language}:{pair_kind}:{pair_seq:03d}"
        base_feats = sorted(set([language, "wave15", "multifile", "code-load", "parallel-code-load", *(features or [])]))
        for role, item in (("base", a), ("counterfactual", b)):
            task_seq += 1
            slug = family.replace(f"wave15-{language}-", "")
            tid = item.get("id") or f"w15-{language}-{slug}-{task_seq:03d}"
            meta = {
                "wave": "wave15-deep-oss-fullstack",
                "track": "track-c-multifile-systems",
                "language": language,
                "pairId": pid,
                "pairRole": role,
                "pairKind": pair_kind,
                "tier": tier,
                "features": base_feats,
                **(item.get("metadata") or {}),
            }
            specs.append({
                **item,
                "id": tid,
                "family": family,
                "language": language,
                "tier": tier,
                "features": base_feats,
                "metadata": meta,
            })

    # =========================================================================
    # PART 1: HARD MULTI-FILE C (20 tasks, 5 families, 10 pairs)
    # =========================================================================

    # 1. C Multi-File Endianness Frame Pack/Unpack + CRC16-CCITT (in-place uint8_t* mutation)
    c_endian_files = {
        "main.c": """
#include <stdint.h>
#include "endian.h"
#include "crc.h"

int32_t process_frame(uint8_t *buf, int len, int big_endian) {
    if (len < 10) return -1;
    uint16_t magic = big_endian ? read_u16_be(buf) : read_u16_le(buf);
    uint32_t payload = big_endian ? read_u32_be(buf + 2) : read_u32_le(buf + 2);
    uint16_t flags = big_endian ? read_u16_be(buf + 6) : read_u16_le(buf + 6);
    uint16_t wire_crc = big_endian ? read_u16_be(buf + 8) : read_u16_le(buf + 8);
    uint16_t calc_crc = crc16_ccitt(buf, 8);
    if (wire_crc != calc_crc) {
        buf[0] = 0xEE;
        return -2;
    }
    uint32_t next_payload = (payload ^ ((uint32_t)flags << 8)) + (uint32_t)(magic & 0xFFU);
    if (big_endian) {
        write_u32_be(buf + 2, next_payload);
        uint16_t new_crc = crc16_ccitt(buf, 8);
        write_u16_be(buf + 8, new_crc);
    } else {
        write_u32_le(buf + 2, next_payload);
        uint16_t new_crc = crc16_ccitt(buf, 8);
        write_u16_le(buf + 8, new_crc);
    }
    return (int32_t)(next_payload & 0x7FFFFFFFU);
}
""".strip(),
        "endian.h": """
#ifndef ENDIAN_H
#define ENDIAN_H
#include <stdint.h>
uint16_t read_u16_be(const uint8_t *p);
uint16_t read_u16_le(const uint8_t *p);
uint32_t read_u32_be(const uint8_t *p);
uint32_t read_u32_le(const uint8_t *p);
void write_u16_be(uint8_t *p, uint16_t v);
void write_u16_le(uint8_t *p, uint16_t v);
void write_u32_be(uint8_t *p, uint32_t v);
void write_u32_le(uint8_t *p, uint32_t v);
#endif
""".strip(),
        "endian.c": """
#include "endian.h"

uint16_t read_u16_be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}
uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
uint32_t read_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
void write_u16_be(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)((v >> 8) & 0xFFU);
    p[1] = (uint8_t)(v & 0xFFU);
}
void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}
void write_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFU);
    p[1] = (uint8_t)((v >> 16) & 0xFFU);
    p[2] = (uint8_t)((v >> 8) & 0xFFU);
    p[3] = (uint8_t)(v & 0xFFU);
}
void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}
""".strip(),
        "crc.h": """
#ifndef CRC_H
#define CRC_H
#include <stdint.h>
uint16_t crc16_ccitt(const uint8_t *data, int len);
#endif
""".strip(),
        "crc.c": """
#include "crc.h"

uint16_t crc16_ccitt(const uint8_t *data, int len) {
    uint16_t crc = 0xFFFFU;
    for (int i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            if (crc & 0x8000U) {
                crc = (uint16_t)((crc << 1) ^ 0x1021U);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}
""".strip(),
    }

    def _crc16(bs: list[int]) -> int:
        crc = 0xFFFF
        for byte in bs:
            crc ^= (byte & 0xFF) << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    hdr1 = [0xAB, 0x12, 0x00, 0x01, 0x02, 0x03, 0x00, 0x05]
    c1 = _crc16(hdr1)
    frame_be_ok = hdr1 + [(c1 >> 8) & 0xFF, c1 & 0xFF]
    frame_le_ok = hdr1 + [c1 & 0xFF, (c1 >> 8) & 0xFF]
    frame_be_bad = hdr1 + [((c1 >> 8) ^ 0x01) & 0xFF, c1 & 0xFF]
    c_endian_plan = [[{"path": "endian.h"}, {"path": "crc.h"}], [{"path": "endian.c"}, {"path": "crc.c"}]]

    add_pair(
        "c", "wave15-c-mf-endian-frame", "be-vs-le-wire-decode",
        {"entry": "process_frame", "entryFile": "main.c", "files": c_endian_files, "args": [frame_be_ok, 10, 1], "codeLoadPlan": c_endian_plan},
        {"entry": "process_frame", "entryFile": "main.c", "files": c_endian_files, "args": [frame_le_ok, 10, 0], "codeLoadPlan": c_endian_plan},
        features=["c-endian", "c-crc16", "in-place-buffer"],
    )
    add_pair(
        "c", "wave15-c-mf-endian-frame", "valid-crc-vs-corrupt-crc",
        {"entry": "process_frame", "entryFile": "main.c", "files": c_endian_files, "args": [frame_be_ok, 10, 1], "codeLoadPlan": c_endian_plan},
        {"entry": "process_frame", "entryFile": "main.c", "files": c_endian_files, "args": [frame_be_bad, 10, 1], "codeLoadPlan": c_endian_plan},
        features=["c-endian", "c-crc16", "in-place-buffer"],
    )

    # 2. C Multi-File Bump-Arena Allocator (8-byte alignment) + Ring Buffer Pointer Arithmetic
    c_ring_files = {
        "main.c": """
#include <stdint.h>
#include "arena.h"
#include "ringbuf.h"

int32_t run_ring_arena(const int32_t *ops, int n, int cap, int32_t *out_snap) {
    uint8_t mem[256];
    Arena a;
    arena_init(&a, mem, 256);
    RingBuf rb;
    if (!ring_init(&rb, &a, cap)) return -100;
    int32_t acc = 0;
    int32_t errs = 0;
    for (int i = 0; i < n; i++) {
        int32_t op = ops[i];
        if (op >= 0) {
            if (!ring_push(&rb, op)) errs++;
        } else if (op == -1) {
            int32_t v = 0;
            if (ring_pop(&rb, &v)) {
                acc = acc * 10 + v;
            } else {
                errs++;
            }
        } else {
            ring_scale_inplace(&rb, -op);
        }
    }
    int k = ring_drain(&rb, out_snap, 4);
    for (int j = k; j < 4; j++) out_snap[j] = -9;
    return acc * 100 + errs * 10 + (int32_t)(a.offset & 0xFF);
}
""".strip(),
        "arena.h": """
#ifndef ARENA_H
#define ARENA_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint8_t *base;
    size_t cap;
    size_t offset;
} Arena;
void arena_init(Arena *a, uint8_t *buf, size_t cap);
void *arena_alloc_aligned(Arena *a, size_t size, size_t align);
#endif
""".strip(),
        "arena.c": """
#include "arena.h"

void arena_init(Arena *a, uint8_t *buf, size_t cap) {
    a->base = buf;
    a->cap = cap;
    a->offset = 0;
}

void *arena_alloc_aligned(Arena *a, size_t size, size_t align) {
    size_t mask = align - 1;
    size_t aligned = (a->offset + mask) & ~mask;
    if (aligned + size > a->cap) return 0;
    void *ptr = a->base + aligned;
    a->offset = aligned + size;
    return ptr;
}
""".strip(),
        "ringbuf.h": """
#ifndef RINGBUF_H
#define RINGBUF_H
#include <stdint.h>
#include "arena.h"
typedef struct {
    int32_t *slots;
    int cap;
    int head;
    int count;
} RingBuf;
int ring_init(RingBuf *rb, Arena *a, int cap);
int ring_push(RingBuf *rb, int32_t val);
int ring_pop(RingBuf *rb, int32_t *out);
void ring_scale_inplace(RingBuf *rb, int32_t factor);
int ring_drain(RingBuf *rb, int32_t *dst, int max_n);
#endif
""".strip(),
        "ringbuf.c": """
#include "ringbuf.h"

int ring_init(RingBuf *rb, Arena *a, int cap) {
    if (cap <= 0) return 0;
    int32_t *mem = (int32_t *)arena_alloc_aligned(a, (size_t)cap * sizeof(int32_t), 8);
    if (!mem) return 0;
    rb->slots = mem;
    rb->cap = cap;
    rb->head = 0;
    rb->count = 0;
    return 1;
}

int ring_push(RingBuf *rb, int32_t val) {
    if (rb->count >= rb->cap) return 0;
    int idx = (rb->head + rb->count) % rb->cap;
    *(rb->slots + idx) = val;
    rb->count++;
    return 1;
}

int ring_pop(RingBuf *rb, int32_t *out) {
    if (rb->count <= 0) return 0;
    *out = *(rb->slots + rb->head);
    rb->head = (rb->head + 1) % rb->cap;
    rb->count--;
    return 1;
}

void ring_scale_inplace(RingBuf *rb, int32_t factor) {
    for (int i = 0; i < rb->count; i++) {
        int idx = (rb->head + i) % rb->cap;
        *(rb->slots + idx) *= factor;
    }
}

int ring_drain(RingBuf *rb, int32_t *dst, int max_n) {
    int n = 0;
    while (n < max_n && rb->count > 0) {
        int32_t v = 0;
        ring_pop(rb, &v);
        dst[n++] = v;
    }
    return n;
}
""".strip(),
    }
    c_ring_plan = [[{"path": "arena.h"}, {"path": "ringbuf.h"}], [{"path": "arena.c"}, {"path": "ringbuf.c"}]]
    add_pair(
        "c", "wave15-c-mf-ringbuf-arena", "wraparound-scale-vs-overflow",
        {"entry": "run_ring_arena", "entryFile": "main.c", "files": c_ring_files, "args": [[3, 5, -1, 7, -2, 4], 6, 3, [0, 0, 0, 0]], "codeLoadPlan": c_ring_plan},
        {"entry": "run_ring_arena", "entryFile": "main.c", "files": c_ring_files, "args": [[3, 5, 7, 4, -1, -2], 6, 3, [0, 0, 0, 0]], "codeLoadPlan": c_ring_plan},
        features=["c-pointers", "c-arena", "c-ringbuf", "in-place-buffer"],
    )
    add_pair(
        "c", "wave15-c-mf-ringbuf-arena", "cap-fits-vs-underflow-err",
        {"entry": "run_ring_arena", "entryFile": "main.c", "files": c_ring_files, "args": [[2, 8, -1, -1], 4, 4, [0, 0, 0, 0]], "codeLoadPlan": c_ring_plan},
        {"entry": "run_ring_arena", "entryFile": "main.c", "files": c_ring_files, "args": [[2, -1, -1, 8], 4, 4, [0, 0, 0, 0]], "codeLoadPlan": c_ring_plan},
        features=["c-pointers", "c-arena", "c-ringbuf", "in-place-buffer"],
    )

    # 3. C Multi-File Struct Bitfields + Alignment & Permission Mask Codec
    c_bitfield_files = {
        "main.c": """
#include <stdint.h>
#include "flags.h"
#include "codec.h"

int32_t eval_acl_packets(uint32_t *words, int n, int require_admin) {
    int32_t score = 0;
    for (int i = 0; i < n; i++) {
        AclHeader h = unpack_acl(words[i]);
        if (!acl_allowed(&h, require_admin)) {
            h.prio = 0;
            h.flags = (uint32_t)(h.flags & ~ACL_EXEC);
            words[i] = pack_acl(&h);
            score -= 10;
        } else {
            if (h.flags & ACL_BOOST) {
                h.prio = (h.prio < 7U) ? (h.prio + 1U) : 7U;
            }
            words[i] = pack_acl(&h);
            score += (int32_t)(h.ver * 100U + h.prio * 10U + h.channel);
        }
    }
    return score;
}
""".strip(),
        "flags.h": """
#ifndef FLAGS_H
#define FLAGS_H
#include <stdint.h>
#define ACL_READ  0x01U
#define ACL_WRITE 0x02U
#define ACL_EXEC  0x04U
#define ACL_ADMIN 0x08U
#define ACL_BOOST 0x10U
typedef struct {
    unsigned int ver     : 4;
    unsigned int prio    : 3;
    unsigned int flags   : 5;
    unsigned int channel : 4;
} AclHeader;
int acl_allowed(const AclHeader *h, int require_admin);
#endif
""".strip(),
        "flags.c": """
#include "flags.h"

int acl_allowed(const AclHeader *h, int require_admin) {
    if (h->ver < 2U) return 0;
    if ((h->flags & ACL_READ) == 0U) return 0;
    if (require_admin && (h->flags & ACL_ADMIN) == 0U) return 0;
    return 1;
}
""".strip(),
        "codec.h": """
#ifndef CODEC_H
#define CODEC_H
#include <stdint.h>
#include "flags.h"
AclHeader unpack_acl(uint32_t raw);
uint32_t pack_acl(const AclHeader *h);
#endif
""".strip(),
        "codec.c": """
#include "codec.h"

AclHeader unpack_acl(uint32_t raw) {
    AclHeader h;
    h.ver = (raw >> 12) & 0x0FU;
    h.prio = (raw >> 9) & 0x07U;
    h.flags = (raw >> 4) & 0x1FU;
    h.channel = raw & 0x0FU;
    return h;
}

uint32_t pack_acl(const AclHeader *h) {
    return ((uint32_t)(h->ver & 0x0FU) << 12)
         | ((uint32_t)(h->prio & 0x07U) << 9)
         | ((uint32_t)(h->flags & 0x1FU) << 4)
         | ((uint32_t)(h->channel & 0x0FU));
}
""".strip(),
    }

    def _mk_acl(ver: int, prio: int, flags: int, ch: int) -> int:
        return ((ver & 0xF) << 12) | ((prio & 0x7) << 9) | ((flags & 0x1F) << 4) | (ch & 0xF)

    c_bf_plan = [[{"path": "flags.h"}, {"path": "codec.h"}], [{"path": "flags.c"}, {"path": "codec.c"}]]
    w_set = [_mk_acl(2, 3, 0x11, 4), _mk_acl(3, 5, 0x0D, 2)]  # first: read+boost (no admin); second: read+exec+admin
    add_pair(
        "c", "wave15-c-mf-bitfield-codec", "admin-gate-toggle",
        {"entry": "eval_acl_packets", "entryFile": "main.c", "files": c_bitfield_files, "args": [w_set, 2, 0], "codeLoadPlan": c_bf_plan},
        {"entry": "eval_acl_packets", "entryFile": "main.c", "files": c_bitfield_files, "args": [w_set, 2, 1], "codeLoadPlan": c_bf_plan},
        features=["c-bitfields", "c-struct", "in-place-buffer"],
    )
    w_v1 = [_mk_acl(1, 6, 0x1D, 1), _mk_acl(2, 7, 0x19, 3)]
    w_v2 = [_mk_acl(2, 6, 0x1D, 1), _mk_acl(2, 7, 0x19, 3)]
    add_pair(
        "c", "wave15-c-mf-bitfield-codec", "version-clamp-and-prio-sat",
        {"entry": "eval_acl_packets", "entryFile": "main.c", "files": c_bitfield_files, "args": [w_v1, 2, 1], "codeLoadPlan": c_bf_plan},
        {"entry": "eval_acl_packets", "entryFile": "main.c", "files": c_bitfield_files, "args": [w_v2, 2, 1], "codeLoadPlan": c_bf_plan},
        features=["c-bitfields", "c-struct", "in-place-buffer"],
    )

    # 4. C Multi-File In-Place Mutable Buffer FSM Lexer + Expression Evaluator
    c_lexer_files = {
        "main.c": """
#include <stdint.h>
#include "lexer.h"
#include "eval.h"

int32_t run_fsm_expr(char *src, int precedence_mode) {
    normalize_inplace(src);
    Token toks[32];
    int count = lex_buffer(src, toks, 32);
    if (count < 0) return count;
    return eval_tokens(toks, count, precedence_mode);
}
""".strip(),
        "lexer.h": """
#ifndef LEXER_H
#define LEXER_H
#include <stdint.h>
typedef enum { TOK_NUM = 1, TOK_ADD = 2, TOK_SUB = 3, TOK_MUL = 4 } TokKind;
typedef struct {
    TokKind kind;
    int32_t value;
} Token;
void normalize_inplace(char *s);
int lex_buffer(const char *s, Token *out, int max_toks);
#endif
""".strip(),
        "lexer.c": """
#include "lexer.h"

void normalize_inplace(char *s) {
    char *r = s;
    char *w = s;
    while (*r) {
        if (*r == '\\t' || *r == '_') {
            *w++ = ' ';
        } else if (*r == 'x' || *r == 'X') {
            *w++ = '*';
        } else {
            *w++ = *r;
        }
        r++;
    }
    *w = '\\0';
}

int lex_buffer(const char *s, Token *out, int max_toks) {
    int n = 0;
    const char *p = s;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        if (n >= max_toks) return -11;
        if (*p >= '0' && *p <= '9') {
            int32_t v = 0;
            while (*p >= '0' && *p <= '9') {
                v = v * 10 + (int32_t)(*p - '0');
                p++;
            }
            out[n].kind = TOK_NUM;
            out[n].value = v;
            n++;
        } else if (*p == '+') {
            out[n].kind = TOK_ADD; out[n].value = 0; n++; p++;
        } else if (*p == '-') {
            out[n].kind = TOK_SUB; out[n].value = 0; n++; p++;
        } else if (*p == '*') {
            out[n].kind = TOK_MUL; out[n].value = 0; n++; p++;
        } else {
            return -12;
        }
    }
    return n;
}
""".strip(),
        "eval.h": """
#ifndef EVAL_H
#define EVAL_H
#include <stdint.h>
#include "lexer.h"
int32_t eval_tokens(const Token *toks, int n, int precedence_mode);
#endif
""".strip(),
        "eval.c": """
#include "eval.h"

int32_t eval_tokens(const Token *toks, int n, int precedence_mode) {
    if (n <= 0 || (n % 2) == 0 || toks[0].kind != TOK_NUM) return -21;
    if (!precedence_mode) {
        int32_t acc = toks[0].value;
        for (int i = 1; i < n; i += 2) {
            if (toks[i + 1].kind != TOK_NUM) return -22;
            int32_t rhs = toks[i + 1].value;
            if (toks[i].kind == TOK_ADD) acc += rhs;
            else if (toks[i].kind == TOK_SUB) acc -= rhs;
            else if (toks[i].kind == TOK_MUL) acc *= rhs;
            else return -23;
        }
        return acc;
    }
    int32_t vals[32];
    TokKind ops[32];
    int vtop = 0;
    int otop = 0;
    vals[vtop++] = toks[0].value;
    for (int i = 1; i < n; i += 2) {
        if (toks[i + 1].kind != TOK_NUM) return -22;
        TokKind op = toks[i].kind;
        int32_t rhs = toks[i + 1].value;
        if (op == TOK_MUL) {
            vals[vtop - 1] *= rhs;
        } else if (op == TOK_ADD || op == TOK_SUB) {
            ops[otop++] = op;
            vals[vtop++] = rhs;
        } else {
            return -23;
        }
    }
    int32_t acc = vals[0];
    for (int j = 0; j < otop; j++) {
        if (ops[j] == TOK_ADD) acc += vals[j + 1];
        else acc -= vals[j + 1];
    }
    return acc;
}
""".strip(),
    }
    c_lex_plan = [[{"path": "lexer.h"}, {"path": "eval.h"}], [{"path": "lexer.c"}, {"path": "eval.c"}]]
    add_pair(
        "c", "wave15-c-mf-fsm-lexer", "precedence-vs-left-to-right",
        {"entry": "run_fsm_expr", "entryFile": "main.c", "files": c_lexer_files, "args": ["4_+_3_x_5_-_2", 1], "codeLoadPlan": c_lex_plan},
        {"entry": "run_fsm_expr", "entryFile": "main.c", "files": c_lexer_files, "args": ["4_+_3_x_5_-_2", 0], "codeLoadPlan": c_lex_plan},
        features=["c-fsm", "c-pointers", "in-place-buffer"],
    )
    add_pair(
        "c", "wave15-c-mf-fsm-lexer", "valid-expr-vs-bad-token",
        {"entry": "run_fsm_expr", "entryFile": "main.c", "files": c_lexer_files, "args": ["9_x_2_-_4", 1], "codeLoadPlan": c_lex_plan},
        {"entry": "run_fsm_expr", "entryFile": "main.c", "files": c_lexer_files, "args": ["9_/_2_-_4", 1], "codeLoadPlan": c_lex_plan},
        features=["c-fsm", "c-pointers", "in-place-buffer"],
    )

    # 5. C Multi-File Pool Doubly-Linked List + LRU Cache Pointer Relinking
    c_lru_files = {
        "main.c": """
#include <stdint.h>
#include "list.h"
#include "lru.h"

int32_t simulate_lru(const int32_t *keys, int n, int cap, int32_t *order_out) {
    LruCache c;
    lru_init(&c, cap);
    int32_t hits = 0;
    int32_t evictions = 0;
    for (int i = 0; i < n; i++) {
        int res = lru_access(&c, keys[i]);
        if (res == 1) hits++;
        else if (res == -1) evictions++;
    }
    int k = lru_snapshot(&c, order_out, 4);
    for (int j = k; j < 4; j++) order_out[j] = -1;
    return hits * 100 + evictions * 10 + c.count;
}
""".strip(),
        "list.h": """
#ifndef LIST_H
#define LIST_H
#include <stdint.h>
#define MAX_NODES 8
typedef struct Node {
    int32_t key;
    struct Node *prev;
    struct Node *next;
} Node;
typedef struct {
    Node *head;
    Node *tail;
} DList;
void dlist_init(DList *dl);
void dlist_push_front(DList *dl, Node *nd);
void dlist_remove(DList *dl, Node *nd);
Node *dlist_pop_back(DList *dl);
#endif
""".strip(),
        "list.c": """
#include "list.h"

void dlist_init(DList *dl) {
    dl->head = 0;
    dl->tail = 0;
}

void dlist_push_front(DList *dl, Node *nd) {
    nd->prev = 0;
    nd->next = dl->head;
    if (dl->head) dl->head->prev = nd;
    else dl->tail = nd;
    dl->head = nd;
}

void dlist_remove(DList *dl, Node *nd) {
    if (nd->prev) nd->prev->next = nd->next;
    else dl->head = nd->next;
    if (nd->next) nd->next->prev = nd->prev;
    else dl->tail = nd->prev;
    nd->prev = 0;
    nd->next = 0;
}

Node *dlist_pop_back(DList *dl) {
    Node *nd = dl->tail;
    if (!nd) return 0;
    dlist_remove(dl, nd);
    return nd;
}
""".strip(),
        "lru.h": """
#ifndef LRU_H
#define LRU_H
#include <stdint.h>
#include "list.h"
typedef struct {
    Node pool[MAX_NODES];
    DList list;
    int cap;
    int count;
} LruCache;
void lru_init(LruCache *c, int cap);
int lru_access(LruCache *c, int32_t key);
int lru_snapshot(const LruCache *c, int32_t *out, int max_n);
#endif
""".strip(),
        "lru.c": """
#include "lru.h"

void lru_init(LruCache *c, int cap) {
    dlist_init(&c->list);
    c->cap = (cap > MAX_NODES) ? MAX_NODES : cap;
    c->count = 0;
}

int lru_access(LruCache *c, int32_t key) {
    Node *cur = c->list.head;
    while (cur) {
        if (cur->key == key) {
            dlist_remove(&c->list, cur);
            dlist_push_front(&c->list, cur);
            return 1;
        }
        cur = cur->next;
    }
    if (c->count < c->cap) {
        Node *nd = &c->pool[c->count++];
        nd->key = key;
        dlist_push_front(&c->list, nd);
        return 0;
    }
    Node *victim = dlist_pop_back(&c->list);
    victim->key = key;
    dlist_push_front(&c->list, victim);
    return -1;
}

int lru_snapshot(const LruCache *c, int32_t *out, int max_n) {
    int i = 0;
    const Node *cur = c->list.head;
    while (cur && i < max_n) {
        out[i++] = cur->key;
        cur = cur->next;
    }
    return i;
}
""".strip(),
    }
    c_lru_plan = [[{"path": "list.h"}, {"path": "lru.h"}], [{"path": "list.c"}, {"path": "lru.c"}]]
    add_pair(
        "c", "wave15-c-mf-llist-lru", "hit-promotion-vs-eviction",
        {"entry": "simulate_lru", "entryFile": "main.c", "files": c_lru_files, "args": [[10, 20, 30, 10, 40], 5, 3, [0, 0, 0, 0]], "codeLoadPlan": c_lru_plan},
        {"entry": "simulate_lru", "entryFile": "main.c", "files": c_lru_files, "args": [[10, 20, 30, 40, 10], 5, 3, [0, 0, 0, 0]], "codeLoadPlan": c_lru_plan},
        features=["c-linked-list", "c-pointers", "in-place-buffer"],
    )
    add_pair(
        "c", "wave15-c-mf-llist-lru", "cap-2-vs-cap-4",
        {"entry": "simulate_lru", "entryFile": "main.c", "files": c_lru_files, "args": [[7, 8, 9, 7, 8], 5, 2, [0, 0, 0, 0]], "codeLoadPlan": c_lru_plan},
        {"entry": "simulate_lru", "entryFile": "main.c", "files": c_lru_files, "args": [[7, 8, 9, 7, 8], 5, 4, [0, 0, 0, 0]], "codeLoadPlan": c_lru_plan},
        features=["c-linked-list", "c-pointers", "in-place-buffer"],
    )

    # =========================================================================
    # PART 2: HARD MULTI-FILE RUST (16 tasks, 4 families, 8 pairs)
    # =========================================================================

    # 6. Rust Multi-File Mutable Slice Windowing & Partition (`&mut [i64]`)
    rs_slice_files = {
        "main.rs": """
mod window;
mod stats;

pub fn analyze_window(mut data: Vec<i64>, pivot: i64, k: i64) -> String {
    let split_idx = window::partition_inplace(&mut data, pivot);
    let left_peak = stats::max_window_sum(&data[..split_idx], k as usize);
    let right_span = stats::range_span(&data[split_idx..]);
    format!("split={}|left_peak={}|right_span={}|head={}", split_idx, left_peak, right_span, data.first().copied().unwrap_or(0))
}
""".strip(),
        "window.rs": """
pub fn partition_inplace(slice: &mut [i64], pivot: i64) -> usize {
    let mut write = 0usize;
    for read in 0..slice.len() {
        if slice[read] <= pivot {
            slice.swap(write, read);
            write += 1;
        }
    }
    if write > 1 {
        slice[..write].rotate_left(1);
    }
    write
}
""".strip(),
        "stats.rs": """
pub fn max_window_sum(slice: &[i64], k: usize) -> i64 {
    if k == 0 || slice.len() < k {
        return slice.iter().sum();
    }
    slice.windows(k).map(|w| w.iter().sum::<i64>()).max().unwrap_or(0)
}

pub fn range_span(slice: &[i64]) -> i64 {
    match (slice.iter().min(), slice.iter().max()) {
        (Some(lo), Some(hi)) => hi - lo,
        _ => 0,
    }
}
""".strip(),
    }
    rs_slice_plan = [[{"path": "window.rs"}, {"path": "stats.rs"}]]
    add_pair(
        "rust", "wave15-rust-mf-slice-window", "pivot-threshold-flip",
        {"entry": "analyze_window", "entryFile": "main.rs", "files": rs_slice_files, "args": [[9, 2, 7, 4, 1, 8, 3], 4, 2], "codeLoadPlan": rs_slice_plan},
        {"entry": "analyze_window", "entryFile": "main.rs", "files": rs_slice_files, "args": [[9, 2, 7, 4, 1, 8, 3], 7, 2], "codeLoadPlan": rs_slice_plan},
        features=["rust-borrowing", "rust-slices"],
    )
    add_pair(
        "rust", "wave15-rust-mf-slice-window", "window-size-k-flip",
        {"entry": "analyze_window", "entryFile": "main.rs", "files": rs_slice_files, "args": [[5, 1, 4, 2, 9, 3], 5, 2], "codeLoadPlan": rs_slice_plan},
        {"entry": "analyze_window", "entryFile": "main.rs", "files": rs_slice_files, "args": [[5, 1, 4, 2, 9, 3], 5, 3], "codeLoadPlan": rs_slice_plan},
        features=["rust-borrowing", "rust-slices"],
    )

    # 7. Rust Multi-File Result/Option `?` Propagation Across 3 Modules
    rs_res_files = {
        "main.rs": """
mod errors;
mod parser;
mod validator;

pub fn process_record(raw: String, max_budget: i64) -> String {
    match run_pipeline(&raw, max_budget) {
        Ok(total) => format!("OK:{}", total),
        Err(e) => format!("ERR:{}", e.code()),
    }
}

fn run_pipeline(raw: &str, max_budget: i64) -> Result<i64, errors::AppErr> {
    let rec = parser::parse_kv(raw)?;
    let adjusted = validator::verify_record(&rec, max_budget)?;
    Ok(adjusted)
}
""".strip(),
        "errors.rs": """
#[derive(Debug)]
pub enum AppErr {
    MissingField(&'static str),
    BadNumber,
    OverBudget(i64),
    ForbiddenTier,
}

impl AppErr {
    pub fn code(&self) -> String {
        match self {
            AppErr::MissingField(k) => format!("MISSING_{}", k),
            AppErr::BadNumber => "BAD_NUM".to_string(),
            AppErr::OverBudget(x) => format!("OVER_{}", x),
            AppErr::ForbiddenTier => "BAD_TIER".to_string(),
        }
    }
}
""".strip(),
        "parser.rs": """
use crate::errors::AppErr;

pub struct Record {
    pub tier: String,
    pub base: i64,
    pub qty: i64,
}

pub fn parse_kv(raw: &str) -> Result<Record, AppErr> {
    let mut tier: Option<String> = None;
    let mut base: Option<i64> = None;
    let mut qty: Option<i64> = None;
    for part in raw.split(';') {
        if let Some((k, v)) = part.split_once('=') {
            match k.trim() {
                "tier" => tier = Some(v.trim().to_string()),
                "base" => base = Some(v.trim().parse::<i64>().map_err(|_| AppErr::BadNumber)?),
                "qty" => qty = Some(v.trim().parse::<i64>().map_err(|_| AppErr::BadNumber)?),
                _ => {}
            }
        }
    }
    Ok(Record {
        tier: tier.ok_or(AppErr::MissingField("tier"))?,
        base: base.ok_or(AppErr::MissingField("base"))?,
        qty: qty.ok_or(AppErr::MissingField("qty"))?,
    })
}
""".strip(),
        "validator.rs": """
use crate::errors::AppErr;
use crate::parser::Record;

pub fn verify_record(rec: &Record, max_budget: i64) -> Result<i64, AppErr> {
    let mult = match rec.tier.as_str() {
        "gold" => 8,
        "silver" => 9,
        "std" => 10,
        _ => return Err(AppErr::ForbiddenTier),
    };
    let gross = rec.base * rec.qty;
    let net = (gross * mult) / 10;
    if net > max_budget {
        return Err(AppErr::OverBudget(net - max_budget));
    }
    Ok(net)
}
""".strip(),
    }
    rs_res_plan = [[{"path": "errors.rs"}, {"path": "parser.rs"}, {"path": "validator.rs"}]]
    add_pair(
        "rust", "wave15-rust-mf-result-parser", "ok-vs-overbudget-qmark",
        {"entry": "process_record", "entryFile": "main.rs", "files": rs_res_files, "args": ["tier=gold;base=50;qty=4", 200], "codeLoadPlan": rs_res_plan},
        {"entry": "process_record", "entryFile": "main.rs", "files": rs_res_files, "args": ["tier=std;base=50;qty=4", 180], "codeLoadPlan": rs_res_plan},
        features=["rust-result", "rust-option", "qmark-propagation"],
    )
    add_pair(
        "rust", "wave15-rust-mf-result-parser", "bad-number-vs-missing-field",
        {"entry": "process_record", "entryFile": "main.rs", "files": rs_res_files, "args": ["tier=silver;base=xx;qty=2", 500], "codeLoadPlan": rs_res_plan},
        {"entry": "process_record", "entryFile": "main.rs", "files": rs_res_files, "args": ["tier=silver;base=25", 500], "codeLoadPlan": rs_res_plan},
        features=["rust-result", "rust-option", "qmark-propagation"],
    )

    # 8. Rust Multi-File Iterator/Closure Pipeline + Trait Scorer
    rs_iter_files = {
        "main.rs": """
mod scoring;
mod pipeline;

pub fn score_stream(nums: Vec<i64>, min_val: i64, decay_mode: bool) -> i64 {
    if decay_mode {
        let s = scoring::DecayScorer { shift: 2 };
        pipeline::run_pipeline(&nums, min_val, &s)
    } else {
        let s = scoring::LinearScorer { mult: 3, bias: 1 };
        pipeline::run_pipeline(&nums, min_val, &s)
    }
}
""".strip(),
        "scoring.rs": """
pub trait Scorer {
    fn weight(&self, idx: usize, val: i64) -> i64;
}

pub struct LinearScorer {
    pub mult: i64,
    pub bias: i64,
}

impl Scorer for LinearScorer {
    fn weight(&self, idx: usize, val: i64) -> i64 {
        val * self.mult + (idx as i64) * self.bias
    }
}

pub struct DecayScorer {
    pub shift: i64,
}

impl Scorer for DecayScorer {
    fn weight(&self, idx: usize, val: i64) -> i64 {
        let denom = (idx as i64) + self.shift;
        (val * 10) / denom
    }
}
""".strip(),
        "pipeline.rs": """
use crate::scoring::Scorer;

pub fn run_pipeline(nums: &[i64], min_val: i64, scorer: &dyn Scorer) -> i64 {
    nums.iter()
        .copied()
        .filter(|&x| x >= min_val)
        .enumerate()
        .scan(0i64, |running, (i, v)| {
            let w = scorer.weight(i, v);
            *running += w;
            Some(*running)
        })
        .fold(0i64, |acc, prefix| acc + prefix)
}
""".strip(),
    }
    rs_iter_plan = [[{"path": "scoring.rs"}, {"path": "pipeline.rs"}]]
    add_pair(
        "rust", "wave15-rust-mf-iter-pipeline", "linear-vs-decay-trait-dispatch",
        {"entry": "score_stream", "entryFile": "main.rs", "files": rs_iter_files, "args": [[1, 4, 2, 6, 8], 3, False], "codeLoadPlan": rs_iter_plan},
        {"entry": "score_stream", "entryFile": "main.rs", "files": rs_iter_files, "args": [[1, 4, 2, 6, 8], 3, True], "codeLoadPlan": rs_iter_plan},
        features=["rust-iterators", "rust-closures", "rust-traits"],
    )
    add_pair(
        "rust", "wave15-rust-mf-iter-pipeline", "filter-cutoff-shift",
        {"entry": "score_stream", "entryFile": "main.rs", "files": rs_iter_files, "args": [[3, 5, 2, 9, 4], 4, False], "codeLoadPlan": rs_iter_plan},
        {"entry": "score_stream", "entryFile": "main.rs", "files": rs_iter_files, "args": [[3, 5, 2, 9, 4], 6, False], "codeLoadPlan": rs_iter_plan},
        features=["rust-iterators", "rust-closures", "rust-traits"],
    )

    # 9. Rust Multi-File Enum State Machine with Tuple Variants & Pattern Guards
    rs_fsm_files = {
        "main.rs": """
mod state;
mod transition;

pub fn run_fsm(events: Vec<i64>, retry_cap: i64) -> String {
    let mut cur = state::JobState::Queued(0);
    let mut steps = 0i64;
    for ev in events {
        cur = transition::apply(cur, ev, retry_cap);
        steps += 1;
        if cur.is_terminal() {
            break;
        }
    }
    format!("{}@steps={}", cur.label(), steps)
}
""".strip(),
        "state.rs": """
#[derive(Debug, Clone)]
pub enum JobState {
    Queued(i64),
    Running { progress: i64, retries: i64 },
    Completed(i64),
    Failed(i64),
}

impl JobState {
    pub fn is_terminal(&self) -> bool {
        matches!(self, JobState::Completed(_) | JobState::Failed(_))
    }

    pub fn label(&self) -> String {
        match self {
            JobState::Queued(n) => format!("Queued({})", n),
            JobState::Running { progress, retries } => format!("Running({}/{})", progress, retries),
            JobState::Completed(s) => format!("Completed({})", s),
            JobState::Failed(r) => format!("Failed({})", r),
        }
    }
}
""".strip(),
        "transition.rs": """
use crate::state::JobState;

pub fn apply(st: JobState, ev: i64, retry_cap: i64) -> JobState {
    match (st, ev) {
        (JobState::Queued(w), x) if x > 0 => JobState::Running { progress: w + x, retries: 0 },
        (JobState::Queued(w), x) => JobState::Queued(w - x),
        (JobState::Running { progress, retries }, x) if x > 0 && progress + x >= 100 => {
            JobState::Completed(progress + x - retries * 5)
        }
        (JobState::Running { progress, retries }, x) if x > 0 => {
            JobState::Running { progress: progress + x, retries }
        }
        (JobState::Running { progress, retries }, x) if x < 0 && retries + 1 > retry_cap => {
            JobState::Failed(progress)
        }
        (JobState::Running { progress, retries }, _) => {
            JobState::Running { progress: (progress - 10).max(0), retries: retries + 1 }
        }
        (terminal, _) => terminal,
    }
}
""".strip(),
    }
    rs_fsm_plan = [[{"path": "state.rs"}, {"path": "transition.rs"}]]
    add_pair(
        "rust", "wave15-rust-mf-enum-fsm", "retry-cap-succeeds-vs-fails",
        {"entry": "run_fsm", "entryFile": "main.rs", "files": rs_fsm_files, "args": [[40, -1, 35, -1, 50], 2], "codeLoadPlan": rs_fsm_plan},
        {"entry": "run_fsm", "entryFile": "main.rs", "files": rs_fsm_files, "args": [[40, -1, 35, -1, 50], 1], "codeLoadPlan": rs_fsm_plan},
        features=["rust-enums", "pattern-guards", "fsm"],
    )
    add_pair(
        "rust", "wave15-rust-mf-enum-fsm", "early-terminal-short-circuit",
        {"entry": "run_fsm", "entryFile": "main.rs", "files": rs_fsm_files, "args": [[-5, 60, 45, 20], 1], "codeLoadPlan": rs_fsm_plan},
        {"entry": "run_fsm", "entryFile": "main.rs", "files": rs_fsm_files, "args": [[-5, 60, 30, 20], 1], "codeLoadPlan": rs_fsm_plan},
        features=["rust-enums", "pattern-guards", "fsm"],
    )

    # =========================================================================
    # PART 3: HARD MULTI-FILE ZIG (12 tasks, 3 families, 6 pairs)
    # =========================================================================

    # 10. Zig Multi-File Comptime CSV Schema Parser
    zig_csv_files = {
        "main.zig": """
const schema = @import("schema.zig");
const parser = @import("parser.zig");

pub fn run(line: []const u8, bonus: i64) !i64 {
    const vals = try parser.parseRow(schema.WEIGHTS.len, line);
    return schema.weightedScore(vals) + bonus;
}
""".strip(),
        "schema.zig": """
fn makeWeights(comptime n: usize) [n]i64 {
    var out: [n]i64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        out[i] = @as(i64, @intCast((i + 1) * 3 - 1));
    }
    return out;
}

pub const WEIGHTS = makeWeights(4);

pub fn weightedScore(vals: [WEIGHTS.len]i64) i64 {
    var total: i64 = 0;
    inline for (0..WEIGHTS.len) |i| {
        total += vals[i] * WEIGHTS[i];
    }
    return total;
}
""".strip(),
        "parser.zig": """
const std = @import("std");

pub const CsvErr = error{ TooFewCols, TooManyCols, BadInt };

pub fn parseRow(comptime ncols: usize, line: []const u8) CsvErr![ncols]i64 {
    var out: [ncols]i64 = undefined;
    var it = std.mem.splitScalar(u8, line, ',');
    var idx: usize = 0;
    while (it.next()) |tok| {
        if (idx >= ncols) return error.TooManyCols;
        const trimmed = std.mem.trim(u8, tok, " ");
        out[idx] = std.fmt.parseInt(i64, trimmed, 10) catch return error.BadInt;
        idx += 1;
    }
    if (idx < ncols) return error.TooFewCols;
    return out;
}
""".strip(),
    }
    zig_csv_plan = [[{"path": "schema.zig"}, {"path": "parser.zig"}]]
    add_pair(
        "zig", "wave15-zig-mf-comptime-csv", "valid-row-vs-bad-col-count",
        {"entry": "run", "entryFile": "main.zig", "files": zig_csv_files, "args": ["2, 5, -1, 4", 10], "codeLoadPlan": zig_csv_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_csv_files, "args": ["2, 5, -1", 10], "codeLoadPlan": zig_csv_plan},
        features=["comptime", "error-union"],
    )
    add_pair(
        "zig", "wave15-zig-mf-comptime-csv", "negative-vs-bad-int",
        {"entry": "run", "entryFile": "main.zig", "files": zig_csv_files, "args": ["10, -2, 3, 1", 0], "codeLoadPlan": zig_csv_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_csv_files, "args": ["10, xx, 3, 1", 0], "codeLoadPlan": zig_csv_plan},
        features=["comptime", "error-union"],
    )

    # 11. Zig Multi-File FixedBufferAllocator + errdefer Rollback Ledger
    zig_fba_files = {
        "main.zig": """
const std = @import("std");
const ledger = @import("ledger.zig");
const rollback = @import("rollback.zig");

pub fn run(deltas: []const i64, cap: i64) i64 {
    var backing: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    var state = ledger.LedgerState{ .balance = 100, .committed = 0, .rollbacks = 0 };
    _ = rollback.applyBatch(fba.allocator(), &state, deltas, cap) catch {
        return state.balance * 100 + state.rollbacks * 10 + state.committed;
    };
    return state.balance * 100 + state.rollbacks * 10 + state.committed;
}
""".strip(),
        "ledger.zig": """
const std = @import("std");

pub const LedgerErr = error{ OverCap, Underflow, OutOfMemory };

pub const LedgerState = struct {
    balance: i64,
    committed: i64,
    rollbacks: i64,
};

pub fn applyOne(st: *LedgerState, d: i64, cap: i64) LedgerErr!void {
    const next = st.balance + d;
    if (next < 0) return error.Underflow;
    if (next > cap) return error.OverCap;
    st.balance = next;
    st.committed += 1;
}
""".strip(),
        "rollback.zig": """
const std = @import("std");
const ledger = @import("ledger.zig");

pub fn applyBatch(
    alloc: std.mem.Allocator,
    st: *ledger.LedgerState,
    deltas: []const i64,
    cap: i64,
) ledger.LedgerErr!void {
    const saved_balance = st.balance;
    const saved_committed = st.committed;
    var log = try alloc.alloc(i64, deltas.len);
    defer alloc.free(log);
    errdefer {
        st.balance = saved_balance;
        st.committed = saved_committed;
        st.rollbacks += 1;
    }
    for (deltas, 0..) |d, i| {
        try ledger.applyOne(st, d, cap);
        log[i] = st.balance;
    }
}
""".strip(),
    }
    zig_fba_plan = [[{"path": "ledger.zig"}, {"path": "rollback.zig"}]]
    add_pair(
        "zig", "wave15-zig-mf-errdefer-fba", "commit-vs-overcap-errdefer-rollback",
        {"entry": "run", "entryFile": "main.zig", "files": zig_fba_files, "args": [[25, -10, 30], 150], "codeLoadPlan": zig_fba_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_fba_files, "args": [[25, -10, 40], 150], "codeLoadPlan": zig_fba_plan},
        features=["errdefer", "fixed-buffer-allocator"],
    )
    add_pair(
        "zig", "wave15-zig-mf-errdefer-fba", "underflow-rollback-vs-safe-drain",
        {"entry": "run", "entryFile": "main.zig", "files": zig_fba_files, "args": [[-60, -50], 200], "codeLoadPlan": zig_fba_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_fba_files, "args": [[-60, -40], 200], "codeLoadPlan": zig_fba_plan},
        features=["errdefer", "fixed-buffer-allocator"],
    )

    # 12. Zig Multi-File packed struct(u32) @bitCast Packet Router
    zig_pkt_files = {
        "main.zig": """
const packet = @import("packet.zig");
const router = @import("router.zig");

pub fn run(raw_word: i64, hops: i64) i64 {
    const w: u32 = @intCast(raw_word & 0xFFFFFFFF);
    const hdr = packet.decode(w);
    const out = router.forward(hdr, @intCast(hops));
    return @as(i64, @intCast(packet.encode(out)));
}
""".strip(),
        "packet.zig": """
pub const PktHeader = packed struct(u32) {
    port: u8,
    ttl: u8,
    prio: u4,
    drop_flag: bool,
    ecn: bool,
    reserved: u2,
    tag: u8,
};

pub fn decode(raw: u32) PktHeader {
    return @bitCast(raw);
}

pub fn encode(hdr: PktHeader) u32 {
    return @bitCast(hdr);
}
""".strip(),
        "router.zig": """
const packet = @import("packet.zig");

pub fn forward(hdr: packet.PktHeader, hops: u8) packet.PktHeader {
    var out = hdr;
    if (out.ttl <= hops) {
        out.ttl = 0;
        out.drop_flag = true;
        return out;
    }
    out.ttl -= hops;
    if (out.ecn and out.prio < 15) {
        out.prio += 1;
    }
    out.tag = out.tag ^ out.ttl;
    return out;
}
""".strip(),
    }
    zig_pkt_plan = [[{"path": "packet.zig"}, {"path": "router.zig"}]]

    def _pack_zig_pkt(port: int, ttl: int, prio: int, drop: int, ecn: int, tag: int) -> int:
        return (port & 0xFF) | ((ttl & 0xFF) << 8) | ((prio & 0xF) << 16) | ((drop & 1) << 20) | ((ecn & 1) << 21) | ((tag & 0xFF) << 24)

    pkt_ecn = _pack_zig_pkt(80, 5, 4, 0, 1, 0x2A)
    pkt_no_ecn = _pack_zig_pkt(80, 5, 4, 0, 0, 0x2A)
    add_pair(
        "zig", "wave15-zig-mf-packed-pkt", "ttl-forward-vs-ttl-drop",
        {"entry": "run", "entryFile": "main.zig", "files": zig_pkt_files, "args": [pkt_ecn, 3], "codeLoadPlan": zig_pkt_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_pkt_files, "args": [pkt_ecn, 5], "codeLoadPlan": zig_pkt_plan},
        features=["packed-struct", "bitcast"],
    )
    add_pair(
        "zig", "wave15-zig-mf-packed-pkt", "ecn-prio-bump-vs-unchanged",
        {"entry": "run", "entryFile": "main.zig", "files": zig_pkt_files, "args": [pkt_ecn, 2], "codeLoadPlan": zig_pkt_plan},
        {"entry": "run", "entryFile": "main.zig", "files": zig_pkt_files, "args": [pkt_no_ecn, 2], "codeLoadPlan": zig_pkt_plan},
        features=["packed-struct", "bitcast"],
    )

    # =========================================================================
    # PART 4: HARD MULTI-FILE LUA (6 tasks, 2 families, 3 pairs)
    # =========================================================================

    # 13. Lua Multi-Module Metatable Workflow FSM + Audit Trail (2 pairs = 4 tasks)
    lua_fsm_files = {
        "main.lua": """
local FSM = require("lib.fsm")
local Audit = require("lib.audit")

function run_workflow(role, events)
  local log = Audit.new()
  local machine = FSM.new("draft", role, log)
  for i = 1, #events do
    machine:step(events[i])
  end
  return {
    state = machine.state,
    rejected = machine.rejected,
    trail = log:summary(),
  }
end
""".strip(),
        "lib/fsm.lua": """
local FSM = {}
FSM.__index = FSM

local TRANSITIONS = {
  draft = { submit = "review" },
  review = { approve = "published", reject = "draft" },
  published = { archive = "archived" },
}

function FSM.new(initial, role, audit)
  return setmetatable({ state = initial, role = role, rejected = 0, audit = audit }, FSM)
end

function FSM:step(ev)
  local row = TRANSITIONS[self.state]
  local nxt = row and row[ev] or nil
  if not nxt then
    self.rejected = self.rejected + 1
    self.audit:record(self.state, ev, "invalid")
    return false
  end
  if (ev == "approve" or ev == "archive") and self.role ~= "admin" then
    self.rejected = self.rejected + 1
    self.audit:record(self.state, ev, "denied")
    return false
  end
  self.audit:record(self.state, ev, nxt)
  self.state = nxt
  return true
end

return FSM
""".strip(),
        "lib/audit.lua": """
local Audit = {}
Audit.__index = Audit

function Audit.new()
  return setmetatable({ entries = {} }, Audit)
end

function Audit:record(from_s, ev, outcome)
  self.entries[#self.entries + 1] = from_s .. ":" .. ev .. "->" .. outcome
end

function Audit:summary()
  return table.concat(self.entries, "|")
end

return Audit
""".strip(),
    }
    lua_fsm_plan = [[{"path": "lib/fsm.lua"}, {"path": "lib/audit.lua"}]]
    add_pair(
        "lua", "wave15-lua-mf-metatable-fsm", "role-admin-vs-editor-approve",
        {"entry": "run_workflow", "entryFile": "main.lua", "files": lua_fsm_files, "args": ["admin", ["submit", "approve", "archive"]], "codeLoadPlan": lua_fsm_plan},
        {"entry": "run_workflow", "entryFile": "main.lua", "files": lua_fsm_files, "args": ["editor", ["submit", "approve", "archive"]], "codeLoadPlan": lua_fsm_plan},
        features=["lua-require", "lua-metatables", "fsm"],
    )
    add_pair(
        "lua", "wave15-lua-mf-metatable-fsm", "reject-rework-vs-direct-publish",
        {"entry": "run_workflow", "entryFile": "main.lua", "files": lua_fsm_files, "args": ["admin", ["submit", "reject", "submit", "approve"]], "codeLoadPlan": lua_fsm_plan},
        {"entry": "run_workflow", "entryFile": "main.lua", "files": lua_fsm_files, "args": ["admin", ["submit", "approve", "reject"]], "codeLoadPlan": lua_fsm_plan},
        features=["lua-require", "lua-metatables", "fsm"],
    )

    # 14. Lua Multi-Module Coroutine Cooperative Priority Scheduler (1 pair = 2 tasks)
    lua_coro_files = {
        "main.lua": """
local Queue = require("lib.queue")
local Runner = require("lib.runner")

function schedule_jobs(jobs, max_ticks)
  local q = Queue.new()
  for i = 1, #jobs do
    q:push(jobs[i])
  end
  return Runner.execute(q, max_ticks)
end
""".strip(),
        "lib/queue.lua": """
local Queue = {}
Queue.__index = Queue

function Queue.new()
  return setmetatable({ items = {} }, Queue)
end

function Queue:push(job)
  self.items[#self.items + 1] = job
  table.sort(self.items, function(a, b)
    if a.prio ~= b.prio then return a.prio > b.prio end
    return a.name < b.name
  end)
end

function Queue:pop()
  if #self.items == 0 then return nil end
  return table.remove(self.items, 1)
end

function Queue:len()
  return #self.items
end

return Queue
""".strip(),
        "lib/runner.lua": """
local Runner = {}

local function make_worker(job)
  return coroutine.create(function()
    local rem = job.work
    while rem > 0 do
      local step = math.min(rem, job.quantum)
      rem = rem - step
      coroutine.yield(job.name .. ":" .. tostring(step), rem)
    end
  end)
end

function Runner.execute(q, max_ticks)
  local active = {}
  while q:len() > 0 do
    local j = q:pop()
    active[#active + 1] = { job = j, co = make_worker(j) }
  end
  local trace = {}
  local ticks = 0
  local completed = 0
  while #active > 0 and ticks < max_ticks do
    local next_round = {}
    for i = 1, #active do
      if ticks >= max_ticks then
        next_round[#next_round + 1] = active[i]
      else
        local ok, tag, rem = coroutine.resume(active[i].co)
        ticks = ticks + 1
        if ok and tag then
          trace[#trace + 1] = tag
          if rem and rem > 0 then
            next_round[#next_round + 1] = active[i]
          else
            completed = completed + 1
          end
        end
      end
    end
    active = next_round
  end
  return { ticks = ticks, completed = completed, pending = #active, trace = table.concat(trace, ",") }
end

return Runner
""".strip(),
    }
    lua_coro_plan = [[{"path": "lib/queue.lua"}, {"path": "lib/runner.lua"}]]
    jobs_sample = [
        {"name": "alpha", "prio": 2, "work": 5, "quantum": 2},
        {"name": "beta", "prio": 5, "work": 4, "quantum": 2},
    ]
    add_pair(
        "lua", "wave15-lua-mf-coroutine-sched", "tick-budget-complete-vs-preempt",
        {"entry": "schedule_jobs", "entryFile": "main.lua", "files": lua_coro_files, "args": [jobs_sample, 6], "codeLoadPlan": lua_coro_plan},
        {"entry": "schedule_jobs", "entryFile": "main.lua", "files": lua_coro_files, "args": [jobs_sample, 3], "codeLoadPlan": lua_coro_plan},
        features=["lua-require", "lua-coroutines"],
    )

    # =========================================================================
    # PART 5: HARD MULTI-FILE JQ (6 tasks, 2 families, 3 pairs)
    # =========================================================================

    # 15. jq Multi-Module `-L` `include` RBAC Policy & Event Ledger (2 pairs = 4 tasks)
    jq_rbac_files = {
        "main.jq": """
include "rbac";
include "ledger";

. as $ctx
| ($ctx.events | map(authorize($ctx.roles; .))) as $evaluated
| summarize_ledger($evaluated; $ctx.limit)
""".strip(),
        "lib/rbac.jq": """
def authorize($roles; $ev):
  ($roles[$ev.role] // []) as $perms
  | if ($perms | index($ev.action)) != null then
      $ev + { allowed: true, reason: "ok" }
    else
      $ev + { allowed: false, reason: "forbidden" }
    end;
""".strip(),
        "lib/ledger.jq": """
def summarize_ledger($evs; $limit):
  ($evs | map(select(.allowed)) | map(.amount) | add // 0) as $approved_sum
  | {
      allowed_count: ($evs | map(select(.allowed)) | length),
      denied_ids: [$evs[] | select(.allowed | not) | .id],
      approved_sum: $approved_sum,
      over_limit: ($approved_sum > $limit)
    };
""".strip(),
    }
    jq_rbac_plan = [[{"path": "lib/rbac.jq"}, {"path": "lib/ledger.jq"}]]
    rbac_in_a = {
        "limit": 150,
        "roles": {"admin": ["read", "transfer", "refund"], "ops": ["read", "refund"]},
        "events": [
            {"id": "e1", "role": "admin", "action": "transfer", "amount": 90},
            {"id": "e2", "role": "ops", "action": "transfer", "amount": 40},
            {"id": "e3", "role": "ops", "action": "refund", "amount": 70},
        ],
    }
    rbac_in_b = {
        **rbac_in_a,
        "roles": {"admin": ["read", "transfer", "refund"], "ops": ["read", "refund", "transfer"]},
    }
    rbac_in_c = {**rbac_in_a, "limit": 200}
    add_pair(
        "jq", "wave15-jq-mf-rbac-ledger", "role-perm-grant-vs-deny",
        {"entryFile": "main.jq", "files": jq_rbac_files, "argv": ["-c"], "stdin": _json_compact(rbac_in_a) + "\n", "codeLoadPlan": jq_rbac_plan},
        {"entryFile": "main.jq", "files": jq_rbac_files, "argv": ["-c"], "stdin": _json_compact(rbac_in_b) + "\n", "codeLoadPlan": jq_rbac_plan},
        features=["jq-include"],
    )
    add_pair(
        "jq", "wave15-jq-mf-rbac-ledger", "budget-limit-flip",
        {"entryFile": "main.jq", "files": jq_rbac_files, "argv": ["-c"], "stdin": _json_compact(rbac_in_a) + "\n", "codeLoadPlan": jq_rbac_plan},
        {"entryFile": "main.jq", "files": jq_rbac_files, "argv": ["-c"], "stdin": _json_compact(rbac_in_c) + "\n", "codeLoadPlan": jq_rbac_plan},
        features=["jq-include"],
    )

    # 16. jq Multi-Module `-L` `import ... as ...` DAG Rollup & Cost Cap (1 pair = 2 tasks)
    jq_dag_files = {
        "main.jq": """
import "graph" as G;
import "cost" as C;

. as $dag
| G::reachable($dag.nodes; $dag.root) as $reach
| {
    root: $dag.root,
    reachable: ($reach | sort),
    total_cost: C::sum_cost($dag.nodes; $reach),
    status: (if C::sum_cost($dag.nodes; $reach) <= $dag.budget then "within_budget" else "over_budget" end)
  }
""".strip(),
        "lib/graph.jq": """
def reachable($nodes; $start):
  def walk($visited; $queue):
    if ($queue | length) == 0 then
      $visited
    else
      ($queue[0]) as $cur
      | ($queue[1:]) as $rest
      | if ($visited | index($cur)) != null then
          walk($visited; $rest)
        else
          (($nodes[$cur].deps // []) | map(select(. as $d | ($visited | index($d)) == null))) as $nexts
          | walk($visited + [$cur]; $rest + $nexts)
        end
    end;
  walk([]; [$start]);
""".strip(),
        "lib/cost.jq": """
def sum_cost($nodes; $ids):
  [$ids[] | ($nodes[.].cost // 0)] | add // 0;
""".strip(),
    }
    jq_dag_plan = [[{"path": "lib/graph.jq"}, {"path": "lib/cost.jq"}]]
    dag_in = {
        "root": "app",
        "budget": 25,
        "nodes": {
            "app": {"cost": 5, "deps": ["api", "ui"]},
            "api": {"cost": 12, "deps": ["db"]},
            "ui": {"cost": 6, "deps": ["db"]},
            "db": {"cost": 8, "deps": []},
            "orphan": {"cost": 99, "deps": []},
        },
    }
    dag_in_b = {**dag_in, "budget": 35}
    add_pair(
        "jq", "wave15-jq-mf-dag-rollup", "budget-over-vs-within",
        {"entryFile": "main.jq", "files": jq_dag_files, "argv": ["-c"], "stdin": _json_compact(dag_in) + "\n", "codeLoadPlan": jq_dag_plan},
        {"entryFile": "main.jq", "files": jq_dag_files, "argv": ["-c"], "stdin": _json_compact(dag_in_b) + "\n", "codeLoadPlan": jq_dag_plan},
        features=["jq-import", "graph-traversal"],
    )

    return specs


def _final_visible_sig(exported: dict[str, Any]) -> str:
    msg = exported["messages"][-1]
    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                return str(part.get("text") or "")
    return str(content or "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wave 15 Track C Hard Multi-File Systems Pack (sequential).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    specs = build_track_c_specs()
    rows: list[dict[str, Any]] = []
    pair_sigs: dict[str, list[tuple[str, str]]] = {}
    by_lang: Counter[str] = Counter()
    fams_by_lang: dict[str, set[str]] = {}
    pairs_by_lang: dict[str, set[str]] = {}

    for idx, spec in enumerate(specs, start=1):
        exported = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        if not exported["metadata"].get("native2xVerified"):
            raise RuntimeError(f"native2xVerified false on {spec['id']}")
        if not exported["metadata"].get("traceParityVerified"):
            raise RuntimeError(f"traceParityVerified false on {spec['id']}")
        if not exported["metadata"].get("traceAudit", {}).get("replayVerified"):
            raise RuntimeError(f"replayVerified false on {spec['id']}")

        lang = spec["language"]
        pid = spec["metadata"]["pairId"]
        exported["split"] = "train"
        exported["split_component"] = f"{exported['family']}::{pid}"
        exported["taskHash"] = _sha256(_json_compact(exported["task"]))
        rows.append(exported)
        by_lang[lang] += 1
        fams_by_lang.setdefault(lang, set()).add(exported["family"])
        pairs_by_lang.setdefault(lang, set()).add(pid)
        pair_sigs.setdefault(pid, []).append((exported["id"], _final_visible_sig(exported)))

        if idx % 10 == 0 or idx == len(specs):
            print(f"[wave15-track-c] {idx}/{len(specs)} exported ({dict(by_lang)})", file=sys.stderr, flush=True)

    for pid, members in sorted(pair_sigs.items()):
        if len(members) != 2:
            raise RuntimeError(f"Pair {pid} has {len(members)} members")
        if members[0][1] == members[1][1]:
            raise RuntimeError(f"Non-divergent Track C pair {pid}: {members[0][0]} vs {members[1][0]}")

    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")

    print(json.dumps({
        "output": str(args.out),
        "totalTasks": len(rows),
        "byLanguage": dict(by_lang),
        "familiesByLanguage": {k: len(v) for k, v in sorted(fams_by_lang.items())},
        "totalFamilies": sum(len(v) for v in fams_by_lang.values()),
        "pairsByLanguage": {k: len(v) for k, v in sorted(pairs_by_lang.items())},
        "totalPairs": len(pair_sigs),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
