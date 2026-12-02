#!/usr/bin/env python3
"""Track A specs for Wave 39: Concise Multi-Function Execution-Boundary Checkpoints.

64 train + 14 eval = 78 rows (`wave39_exec_json`) across 6 languages (C, JavaScript,
Lua, Python, Go, Rust) and 20 strictly disjoint permissive OSS repositories.

Every row wraps verbatim real OSS modules (compact, clean, self-contained) with a
concise checkpoint driver that captures 4-10 compact function-boundary checkpoint
events `{"events": [{"fn": ..., "state": ...}, ...], "final": ...}` executed live
in the real native runtime (`gcc`, `node`, `lua`, `python3`, `go`, `rustc`).
"""

from __future__ import annotations

import json
from typing import Any

from wave39_boundary_trace_formal_web import (
    TRACK_BOUNDARY,
    build_exec_row,
    read_repo_file,
)


def _run_safely(
    tasks: list[tuple[str, str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for task_id, split, fn in tasks:
        try:
            row = fn()
            if split == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})
    return train_rows, eval_rows, errors


# ---------------------------------------------------------------------------
# 1. C Boundary Checkpoints (12 train / 3 eval across 4 repos)
# ---------------------------------------------------------------------------

def _c_ring_buffer_tasks() -> list[tuple[str, str, Any]]:
    repo = "AndersKaloer/Ring-Buffer"
    rb_h = read_repo_file("A_c", repo, "ringbuffer.h")
    rb_c = read_repo_file("A_c", repo, "ringbuffer.c")
    scenarios = [
        (
            "w39_a_c_ringbuf_01",
            "ringbuffer_wraparound",
            8,
            [
                ("queue_arr", "ABCDE"),
                ("dequeue", 2),
                ("peek", 0),
                ("queue_arr", "FGHI"),
                ("dequeue_arr", 3),
                ("peek", 1),
            ],
        ),
        (
            "w39_a_c_ringbuf_02",
            "ringbuffer_overwrite",
            8,
            [
                ("queue_arr", "1234567"),
                ("queue", "8"),
                ("queue", "9"),
                ("peek", 0),
                ("dequeue_arr", 4),
                ("queue_arr", "XY"),
            ],
        ),
        (
            "w39_a_c_ringbuf_03",
            "ringbuffer_drain_refill",
            4,
            [
                ("queue", "P"),
                ("queue", "Q"),
                ("queue", "R"),
                ("dequeue", 2),
                ("queue_arr", "ST"),
                ("dequeue_arr", 4),
            ],
        ),
        (
            "w39_a_c_ringbuf_04",
            "ringbuffer_alternating",
            8,
            [
                ("queue_arr", "abcd"),
                ("dequeue", 1),
                ("queue_arr", "efg"),
                ("peek", 2),
                ("dequeue_arr", 2),
                ("queue_arr", "hi"),
                ("dequeue", 1),
            ],
        ),
    ]
    out = []
    for tid, sub, cap, ops in scenarios:
        def _make(tid=tid, sub=sub, cap=cap, ops=ops):
            lines = [
                '#include <stdio.h>',
                '#include <string.h>',
                '#include "ringbuffer.h"',
                '',
                'static void print_escaped(const char *s, size_t n) {',
                '    putchar(\'"\');',
                '    for (size_t i = 0; i < n; i++) putchar(s[i]);',
                '    putchar(\'"\');',
                '}',
                '',
                'int main(void) {',
                f'    char storage[{cap}];',
                '    ring_buffer_t rb;',
                f'    ring_buffer_init(&rb, storage, sizeof(storage));',
                '    printf("{\\"events\\":[");',
                '    int first = 1;',
            ]
            for idx, (op, arg) in enumerate(ops):
                sep = 'if (!first) putchar(\',\'); first = 0;'
                if op == "queue":
                    ch = arg
                    lines.append(f'    ring_buffer_queue(&rb, \'{ch}\');')
                    lines.append(
                        f'    {sep} printf("{{\\"fn\\":\\"ring_buffer_queue\\",\\"state\\":{{\\"head\\":%zu,\\"tail\\":%zu,\\"count\\":%zu,\\"full\\":%s}}}}", '
                        'rb.head_index, rb.tail_index, ring_buffer_num_items(&rb), ring_buffer_is_full(&rb) ? "true" : "false");'
                    )
                elif op == "queue_arr":
                    s = arg
                    lines.append(f'    ring_buffer_queue_arr(&rb, "{s}", {len(s)});')
                    lines.append(
                        f'    {sep} printf("{{\\"fn\\":\\"ring_buffer_queue_arr\\",\\"state\\":{{\\"head\\":%zu,\\"tail\\":%zu,\\"count\\":%zu,\\"full\\":%s}}}}", '
                        'rb.head_index, rb.tail_index, ring_buffer_num_items(&rb), ring_buffer_is_full(&rb) ? "true" : "false");'
                    )
                elif op == "dequeue":
                    n = int(arg)
                    lines.append(f'    {{ char out[{n + 1}]; size_t got = 0; char c = 0; for (int k = 0; k < {n}; k++) {{ if (ring_buffer_dequeue(&rb, &c)) out[got++] = c; }} out[got] = 0;')
                    lines.append(
                        f'      {sep} printf("{{\\"fn\\":\\"ring_buffer_dequeue\\",\\"state\\":{{\\"got\\":\\"%s\\",\\"count\\":%zu,\\"tail\\":%zu}}}}", out, ring_buffer_num_items(&rb), rb.tail_index); }}'
                    )
                elif op == "dequeue_arr":
                    n = int(arg)
                    lines.append(f'    {{ char out[{n + 1}]; ring_buffer_size_t got = ring_buffer_dequeue_arr(&rb, out, {n}); out[got] = 0;')
                    lines.append(
                        f'      {sep} printf("{{\\"fn\\":\\"ring_buffer_dequeue_arr\\",\\"state\\":{{\\"got\\":\\"%s\\",\\"n\\":%zu,\\"count\\":%zu}}}}", out, got, ring_buffer_num_items(&rb)); }}'
                    )
                elif op == "peek":
                    pi = int(arg)
                    lines.append(f'    {{ char c = 0; uint8_t ok = ring_buffer_peek(&rb, &c, {pi});')
                    lines.append(
                        f'      {sep} printf("{{\\"fn\\":\\"ring_buffer_peek\\",\\"state\\":{{\\"ok\\":%s,\\"ch\\":\\"%c\\",\\"count\\":%zu}}}}", ok ? "true" : "false", ok ? c : \'?\', ring_buffer_num_items(&rb)); }}'
                    )
            lines.extend([
                '    char rem[32];',
                '    ring_buffer_size_t rlen = ring_buffer_dequeue_arr(&rb, rem, 31);',
                '    rem[rlen] = 0;',
                '    printf("],\\"final\\":{\\"remaining\\":");',
                '    print_escaped(rem, rlen);',
                '    printf(",\\"empty\\":%s}}\\n", ring_buffer_is_empty(&rb) ? "true" : "false");',
                '    return 0;',
                '}',
            ])
            driver = "\n".join(lines) + "\n"
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="c",
                bucket="A_c",
                oss_repo=repo,
                oss_files=["ringbuffer.h", "ringbuffer.c"],
                workspace_files={"ringbuffer.h": rb_h, "ringbuffer.c": rb_c, "driver.c": driver},
                run_config={"c_sources": ["ringbuffer.c", "driver.c"], "entry": "driver.c"},
                schema_description=(
                    'JSON object `{"events": [{"fn": str, "state": object}, ...], '
                    '"final": {"remaining": str, "empty": bool}}`.'
                ),
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _c_js0n_tasks() -> list[tuple[str, str, Any]]:
    repo = "quartzjer/js0n"
    js0n_h = read_repo_file("A_c", repo, "src/js0n.h")
    js0n_c = read_repo_file("A_c", repo, "src/js0n.c")
    scenarios = [
        (
            "w39_a_c_js0n_01",
            "js0n_flat_object",
            '{"host":"edge-1","port":8443,"tls":true,"mode":"strict","retries":3}',
            [("key", "host"), ("key", "port"), ("key", "tls"), ("key", "missing"), ("key", "retries")],
        ),
        (
            "w39_a_c_js0n_02",
            "js0n_array_indices",
            '["alpha",42,{"nested":"ok"},false,null,[10,20]]',
            [("idx", 0), ("idx", 1), ("idx", 2), ("idx", 3), ("idx", 5), ("idx", 6)],
        ),
        (
            "w39_a_c_js0n_03",
            "js0n_nested_lookup",
            '{"svc":{"name":"auth","ver":2},"tags":["v1","v2"],"active":true}',
            [("key", "svc"), ("key", "tags"), ("key", "active"), ("key", "ver")],
        ),
        (
            "w39_a_c_js0n_04",
            "js0n_empty_and_escaped",
            '{"empty_arr":[],"empty_obj":{},"note":"a:b","count":0,"flag":false}',
            [("key", "empty_arr"), ("key", "empty_obj"), ("key", "note"), ("key", "count"), ("key", "flag")],
        ),
    ]
    out = []
    for tid, sub, doc, queries in scenarios:
        def _make(tid=tid, sub=sub, doc=doc, queries=queries):
            doc_esc = doc.replace("\\", "\\\\").replace('"', '\\"')
            lines = [
                '#include <stdio.h>',
                '#include <string.h>',
                '#include "js0n.h"',
                '',
                'static void print_jstr(const char *s, size_t n) {',
                '    putchar(\'"\');',
                '    for (size_t i = 0; i < n; i++) {',
                '        if (s[i] == \'"\' || s[i] == \'\\\\\') putchar(\'\\\\\');',
                '        putchar(s[i]);',
                '    }',
                '    putchar(\'"\');',
                '}',
                '',
                'int main(void) {',
                f'    const char *doc = "{doc_esc}";',
                '    size_t dlen = strlen(doc);',
                '    size_t found_cnt = 0, total_vlen = 0;',
                '    printf("{\\"events\\":[");',
            ]
            for i, (kind, q) in enumerate(queries):
                comma = "," if i > 0 else ""
                if kind == "key":
                    lines.append(f'    {{ size_t vlen = 0; const char *v = js0n("{q}", {len(q)}, doc, dlen, &vlen);')
                    lines.append(f'      if (v) {{ found_cnt++; total_vlen += vlen; }}')
                    lines.append(f'      printf("{comma}{{\\"fn\\":\\"js0n\\",\\"state\\":{{\\"q\\":\\"{q}\\",\\"found\\":%s,\\"vlen\\":%zu,\\"val\\":", v ? "true" : "false", vlen);')
                    lines.append('      if (v) print_jstr(v, vlen); else printf("null"); printf("}}"); }')
                else:
                    lines.append(f'    {{ size_t vlen = 0; const char *v = js0n(NULL, {int(q)}, doc, dlen, &vlen);')
                    lines.append(f'      if (v) {{ found_cnt++; total_vlen += vlen; }}')
                    lines.append(f'      printf("{comma}{{\\"fn\\":\\"js0n\\",\\"state\\":{{\\"idx\\":{int(q)},\\"found\\":%s,\\"vlen\\":%zu,\\"val\\":", v ? "true" : "false", vlen);')
                    lines.append('      if (v) print_jstr(v, vlen); else printf("null"); printf("}}"); }')
            lines.append('    printf("],\\"final\\":{\\"found_count\\":%zu,\\"total_vlen\\":%zu}}\\n", found_cnt, total_vlen);')
            lines.append('    return 0;')
            lines.append('}')
            driver = "\n".join(lines) + "\n"
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="c",
                bucket="A_c",
                oss_repo=repo,
                oss_files=["src/js0n.h", "src/js0n.c"],
                workspace_files={"js0n.h": js0n_h, "js0n.c": js0n_c, "driver.c": driver},
                run_config={"c_sources": ["js0n.c", "driver.c"], "entry": "driver.c"},
                schema_description=(
                    'JSON object `{"events": [{"fn": "js0n", "state": object}, ...], '
                    '"final": {"found_count": int, "total_vlen": int}}`.'
                ),
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _c_base64_tasks() -> list[tuple[str, str, Any]]:
    repo = "joedf/base64.c"
    b64_h = read_repo_file("A_c", repo, "base64.h")
    b64_c = read_repo_file("A_c", repo, "base64.c")
    scenarios = [
        ("w39_a_c_b64_01", "b64_padding_cases", ["M", "Ma", "Man", "Hello!"]),
        ("w39_a_c_b64_02", "b64_tokens", ["a", "ab", "abc", "abcd"]),
        ("w39_a_c_b64_03", "b64_ascii_mix", ["01", "XY9", "foo=bar"]),
        ("w39_a_c_b64_04", "b64_short_words", ["hi", "cat", "wave39"]),
    ]
    out = []
    for tid, sub, words in scenarios:
        def _make(tid=tid, sub=sub, words=words):
            lines = [
                '#include <stdio.h>',
                '#include <string.h>',
                '#include "base64.h"',
                '',
                'int main(void) {',
                '    unsigned char enc[128], dec[128];',
                '    unsigned int total_enc = 0, roundtrips_ok = 0;',
                '    printf("{\\"events\\":[");',
                '    int first = 1;',
            ]
            for w in words:
                lines.append(f'    {{ const char *src = "{w}"; unsigned int slen = {len(w)};')
                lines.append('      unsigned int elen = b64_encode((const unsigned char*)src, slen, enc); enc[elen] = 0;')
                lines.append('      total_enc += elen;')
                lines.append('      if (!first) putchar(\',\'); first = 0;')
                lines.append('      printf("{\\"fn\\":\\"b64_encode\\",\\"state\\":{\\"in\\":\\"%s\\",\\"out\\":\\"%s\\",\\"len\\":%u}}", src, (char*)enc, elen);')
                lines.append('      unsigned int dlen = b64_decode(enc, elen, dec); dec[dlen] = 0;')
                lines.append('      int ok = (dlen == slen && memcmp(src, dec, slen) == 0); if (ok) roundtrips_ok++;')
                lines.append('      printf(",{\\"fn\\":\\"b64_decode\\",\\"state\\":{\\"out\\":\\"%s\\",\\"len\\":%u,\\"match\\":%s}}", (char*)dec, dlen, ok ? "true" : "false"); }')
            lines.append('    printf("],\\"final\\":{\\"total_enc_bytes\\":%u,\\"roundtrips_ok\\":%u}}\\n", total_enc, roundtrips_ok);')
            lines.append('    return 0;')
            lines.append('}')
            driver = "\n".join(lines) + "\n"
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="c",
                bucket="A_c",
                oss_repo=repo,
                oss_files=["base64.h", "base64.c"],
                workspace_files={"base64.h": b64_h, "base64.c": b64_c, "driver.c": driver},
                run_config={"c_sources": ["base64.c", "driver.c"], "entry": "driver.c"},
                schema_description=(
                    'JSON object `{"events": [{"fn": "b64_encode"|"b64_decode", "state": object}, ...], '
                    '"final": {"total_enc_bytes": int, "roundtrips_ok": int}}`.'
                ),
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _c_tiny_compiler_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "zakirullin/tiny-compiler"
    defs_h = read_repo_file("A_c", repo, "src/defs.h")
    stack_h = read_repo_file("A_c", repo, "src/stack.h")
    sym_h = read_repo_file("A_c", repo, "src/sym.h")
    scenarios = [
        (
            "w39_a_c_eval_tinycomp_01",
            "tinycomp_stack_eval",
            [("push", 12), ("push", 5), ("add", 0), ("push", 3), ("mul", 0), ("pop", 0)],
        ),
        (
            "w39_a_c_eval_tinycomp_02",
            "tinycomp_stack_sub_div",
            [("push", 40), ("push", 8), ("sub", 0), ("push", 4), ("div", 0), ("push", 9), ("add", 0)],
        ),
        (
            "w39_a_c_eval_tinycomp_03",
            "tinycomp_sym_and_stack",
            [("sym_set", ("x", 7)), ("sym_set", ("y", 11)), ("sym_push", "x"), ("sym_push", "y"), ("add", 0), ("push", 2), ("mul", 0)],
        ),
    ]
    out = []
    for tid, sub, ops in scenarios:
        def _make(tid=tid, sub=sub, ops=ops):
            lines = [
                '#include <stdio.h>',
                '#include <stdlib.h>',
                '#include "defs.h"',
                '#include "stack.h"',
                '#include "sym.h"',
                '',
                'static int stack_depth(void) {',
                '    int n = 0; struct Stack *p = head; while (p) { n++; p = p->next; } return n;',
                '}',
                'int main(void) {',
                '    printf("{\\"events\\":[");',
                '    int first = 1, last_pop = 0;',
            ]
            for op, arg in ops:
                sep = 'if (!first) putchar(\',\'); first = 0;'
                if op == "push":
                    lines.append(f'    push({int(arg)}); {sep} printf("{{\\"fn\\":\\"push\\",\\"state\\":{{\\"top\\":%d,\\"depth\\":%d}}}}", head->val, stack_depth());')
                elif op == "pop":
                    lines.append(f'    last_pop = pop(); {sep} printf("{{\\"fn\\":\\"pop\\",\\"state\\":{{\\"val\\":%d,\\"empty\\":%s,\\"depth\\":%d}}}}", last_pop, empty() ? "true" : "false", stack_depth());')
                elif op in ("add", "sub", "mul", "div"):
                    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
                    lines.append(f'    {{ int b = pop(), a = pop(); push(a {sym} b); {sep} printf("{{\\"fn\\":\\"{op}\\",\\"state\\":{{\\"top\\":%d,\\"depth\\":%d}}}}", head->val, stack_depth()); }}')
                elif op == "sym_set":
                    k, v = arg
                    lines.append(f'    {{ int id = add_sym("{k}"); set_sym(id, {int(v)}); {sep} printf("{{\\"fn\\":\\"set_sym\\",\\"state\\":{{\\"name\\":\\"{k}\\",\\"id\\":%d,\\"val\\":%d}}}}", id, get_sym(id)->val); }}')
                elif op == "sym_push":
                    k = arg
                    lines.append(f'    {{ int id = add_sym("{k}"); push(get_sym(id)->val); {sep} printf("{{\\"fn\\":\\"read_sym\\",\\"state\\":{{\\"name\\":\\"{k}\\",\\"top\\":%d,\\"depth\\":%d}}}}", head->val, stack_depth()); }}')
            lines.append('    int fin = empty() ? last_pop : head->val;')
            lines.append('    printf("],\\"final\\":{\\"top_or_last\\":%d,\\"empty\\":%s,\\"depth\\":%d}}\\n", fin, empty() ? "true" : "false", stack_depth());')
            lines.append('    return 0;')
            lines.append('}')
            driver = "\n".join(lines) + "\n"
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="c",
                bucket="A_c",
                oss_repo=repo,
                oss_files=["src/defs.h", "src/stack.h", "src/sym.h"],
                workspace_files={"defs.h": defs_h, "stack.h": stack_h, "sym.h": sym_h, "driver.c": driver},
                run_config={"c_sources": ["driver.c"], "entry": "driver.c"},
                schema_description=(
                    'JSON object `{"events": [{"fn": str, "state": object}, ...], '
                    '"final": {"top_or_last": int, "empty": bool, "depth": int}}`.'
                ),
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


# ---------------------------------------------------------------------------
# 2. JavaScript Boundary Checkpoints (12 train / 3 eval across 4 repos)
# ---------------------------------------------------------------------------

def _js_tiny_emitter_tasks() -> list[tuple[str, str, Any]]:
    repo = "scottcorgan/tiny-emitter"
    src = read_repo_file("A_js", repo, "index.js")
    drivers = [
        (
            "w39_a_js_tinyemit_01",
            "tinyemitter_on_off_once",
            """const Emitter = require('./tiny_emitter.js');
const e = new Emitter();
const events = [];
let sum = 0;
const add = (x) => { sum += x; };
const dbl = (x) => { sum += x * 2; };
e.on('tick', add);
e.once('tick', dbl);
e.emit('tick', 5);
events.push({ fn: 'emit', state: { ev: 'tick', sum, count: (e.e.tick || []).length } });
e.emit('tick', 4);
events.push({ fn: 'emit', state: { ev: 'tick', sum, count: (e.e.tick || []).length } });
e.off('tick', add);
events.push({ fn: 'off', state: { ev: 'tick', remaining: (e.e.tick || []).length } });
e.emit('tick', 10);
events.push({ fn: 'emit', state: { ev: 'tick', sum, count: (e.e.tick || []).length } });
console.log(JSON.stringify({ events, final: { sum, hasTick: Boolean(e.e && e.e.tick) } }));
""",
        ),
        (
            "w39_a_js_tinyemit_02",
            "tinyemitter_multi_channel",
            """const Emitter = require('./tiny_emitter.js');
const e = new Emitter();
const events = [];
const log = [];
const h1 = (v) => log.push('A:' + v);
const h2 = (v) => log.push('B:' + v);
e.on('x', h1).on('x', h2).on('y', h2);
e.emit('x', 1);
events.push({ fn: 'emit', state: { ch: 'x', logLen: log.length, last: log[log.length - 1] } });
e.off('x', h1);
events.push({ fn: 'off', state: { ch: 'x', listeners: (e.e.x || []).length } });
e.emit('x', 2);
events.push({ fn: 'emit', state: { ch: 'x', logLen: log.length, last: log[log.length - 1] } });
e.emit('y', 3);
events.push({ fn: 'emit', state: { ch: 'y', logLen: log.length, last: log[log.length - 1] } });
e.off('y');
events.push({ fn: 'off', state: { ch: 'y', listeners: (e.e.y || []).length } });
console.log(JSON.stringify({ events, final: { log } }));
""",
        ),
        (
            "w39_a_js_tinyemit_03",
            "tinyemitter_context_binding",
            """const Emitter = require('./tiny_emitter.js');
const e = new Emitter();
const ctxA = { tag: 'alpha', n: 0 };
const ctxB = { tag: 'beta', n: 10 };
const events = [];
function bump(d) { this.n += d; }
e.on('inc', bump, ctxA);
e.once('inc', bump, ctxB);
e.emit('inc', 3);
events.push({ fn: 'emit', state: { a: ctxA.n, b: ctxB.n } });
e.emit('inc', 4);
events.push({ fn: 'emit', state: { a: ctxA.n, b: ctxB.n } });
e.on('inc', bump, ctxB);
e.emit('inc', 2);
events.push({ fn: 'emit', state: { a: ctxA.n, b: ctxB.n } });
e.off('inc', bump);
events.push({ fn: 'off', state: { remaining: (e.e.inc || []).length } });
console.log(JSON.stringify({ events, final: { a: ctxA.n, b: ctxB.n } }));
""",
        ),
        (
            "w39_a_js_tinyemit_04",
            "tinyemitter_chained_once",
            """const Emitter = require('./tiny_emitter.js');
const e = new Emitter();
const events = [];
const trace = [];
e.once('step', (v) => { trace.push(v); e.emit('next', v * 3); });
e.on('next', (v) => { trace.push(v + 1); });
e.emit('step', 4);
events.push({ fn: 'emit', state: { ev: 'step', traceLen: trace.length, last: trace[trace.length - 1] } });
e.emit('step', 9);
events.push({ fn: 'emit', state: { ev: 'step', traceLen: trace.length, last: trace[trace.length - 1] } });
e.emit('next', 5);
events.push({ fn: 'emit', state: { ev: 'next', traceLen: trace.length, last: trace[trace.length - 1] } });
e.off('next');
events.push({ fn: 'off', state: { ev: 'next', keys: Object.keys(e.e || {}) } });
console.log(JSON.stringify({ events, final: { trace } }));
""",
        ),
    ]
    out = []
    for tid, sub, drv in drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="javascript",
                bucket="A_js",
                oss_repo=repo,
                oss_files=["index.js"],
                workspace_files={"tiny_emitter.js": src, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _js_lyric_parser_tasks() -> list[tuple[str, str, Any]]:
    repo = "ustbhuangyi/lyric-parser"
    src = read_repo_file("A_js", repo, "src/index.js")
    cases = [
        (
            "w39_a_js_lyric_01",
            "lyric_basic_seek",
            "[ti:Sunrise]\\n[ar:Nova]\\n[00:10.00]First line\\n[00:05.50]Intro line\\n[00:22.10]Chorus line",
            [0, 5500, 12000, 25000],
        ),
        (
            "w39_a_js_lyric_02",
            "lyric_offset_sorting",
            "[ti:Echo]\\n[offset:500]\\n[00:08.00]Late\\n[00:02.00]Early\\n[00:05.00]Mid\\n[00:15.25]Outro",
            [2000, 2500, 6000, 16000],
        ),
        (
            "w39_a_js_lyric_03",
            "lyric_blank_skip",
            "[ar:Atlas]\\n[al:Orbit]\\n[00:01.00]\\n[00:03.20]Launch\\n[00:07.80]Cruise\\n[00:11.00]Orbit",
            [1000, 3200, 7900, 11000],
        ),
        (
            "w39_a_js_lyric_04",
            "lyric_minute_rollover",
            "[ti:Long]\\n[by:Bot]\\n[01:02.50]Minute mark\\n[00:45.00]Before minute\\n[01:30.00]Finale",
            [40000, 46000, 62500, 95000],
        ),
    ]
    out = []
    for tid, sub, lrc, times in cases:
        def _make(tid=tid, sub=sub, lrc=lrc, times=times):
            drv = f"""import Lyric from './lyric.mjs';
const lrc = "{lrc}";
const parsed = new Lyric(lrc);
const events = [];
events.push({{ fn: '_initTag', state: {{ title: parsed.tags.title, artist: parsed.tags.artist, offset: parsed.tags.offset }} }});
events.push({{ fn: '_initLines', state: {{ count: parsed.lines.length, times: parsed.lines.map(x => x.time) }} }});
for (const t of {json.dumps(times)}) {{
  const idx = parsed._findCurNum(t);
  events.push({{ fn: '_findCurNum', state: {{ t, idx, txt: parsed.lines[idx].txt }} }});
}}
console.log(JSON.stringify({{ events, final: {{ count: parsed.lines.length, firstTxt: parsed.lines[0].txt, lastTime: parsed.lines[parsed.lines.length - 1].time }} }}));
"""
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="javascript",
                bucket="A_js",
                oss_repo=repo,
                oss_files=["src/index.js"],
                workspace_files={"lyric.mjs": src, "driver.mjs": drv},
                run_config={"entry": "driver.mjs"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": {"count": int, "firstTxt": str, "lastTime": int}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _js_url_tasks() -> list[tuple[str, str, Any]]:
    repo = "websanova/js-url"
    src = read_repo_file("A_js", repo, "src/url.js")
    cases = [
        (
            "w39_a_js_url_01",
            "url_parts_and_query",
            "https://api.example.com:8443/v2/items/42?sort=asc&limit=20#top",
            ["protocol", "hostname", "port", "path", "?sort", "#"],
        ),
        (
            "w39_a_js_url_02",
            "url_segments_and_auth",
            "http://alice:secret@sub.dev.org/a/b/c.json?k=v&flag=1",
            ["auth", "user", "domain", "1", "-1", "fileext"],
        ),
        (
            "w39_a_js_url_03",
            "url_hash_params",
            "https://docs.site.io/guide/intro.html?lang=en#sec=3&open=yes",
            ["filename", "fileext", "?lang", "#sec", "#open"],
        ),
        (
            "w39_a_js_url_04",
            "url_nested_subdomain",
            "https://a.b.c.example.com/x/y/z?tag=one&tag=two",
            ["sub", "domain", "tld", "2", "3", "query"],
        ),
    ]
    out = []
    for tid, sub, target_url, queries in cases:
        def _make(tid=tid, sub=sub, target_url=target_url, queries=queries):
            drv = f"""const fs = require('fs');
const vm = require('vm');
const sandbox = {{ window: {{ location: {{ href: 'http://localhost/' }} }} }};
vm.runInNewContext(fs.readFileSync('./url.js', 'utf8'), sandbox);
const urlFn = sandbox.window.url;
const target = {json.dumps(target_url)};
const events = [];
const results = {{}};
for (const q of {json.dumps(queries)}) {{
  const val = urlFn(q, target);
  const norm = val === undefined ? null : val;
  results[q] = norm;
  events.push({{ fn: 'url', state: {{ q, val: norm }} }});
}}
console.log(JSON.stringify({{ events, final: {{ count: events.length, results }} }}));
"""
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="javascript",
                bucket="A_js",
                oss_repo=repo,
                oss_files=["src/url.js"],
                workspace_files={"url.js": src, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description='JSON object `{"events": [{"fn": "url", "state": {"q": str, "val": any}}, ...], "final": {"count": int, "results": object}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _js_component_emitter_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "allmarkedup/purl"
    src = read_repo_file("A_js", repo, "purl.js")
    drivers = [
        (
            "w39_a_js_eval_purl_01",
            "purl_attr_and_params",
            """const fs = require('fs'), vm = require('vm');
const sb = { window: { location: { href: 'http://localhost/' } } };
vm.runInNewContext(fs.readFileSync('./purl.js', 'utf8'), sb);
const u = sb.window.purl('https://api.example.com:8443/v2/users/42/profile?role=admin&active=1#bio');
const events = [
  { fn: 'attr', state: { k: 'protocol', v: u.attr('protocol') } },
  { fn: 'attr', state: { k: 'host', v: u.attr('host') } },
  { fn: 'attr', state: { k: 'port', v: u.attr('port') } },
  { fn: 'param', state: { k: 'role', v: u.param('role') } },
  { fn: 'segment', state: { idx: 3, v: u.segment(3) } },
];
console.log(JSON.stringify({ events, final: { fragment: u.attr('fragment'), segs: u.segment().length } }));
""",
        ),
        (
            "w39_a_js_eval_purl_02",
            "purl_fparam_and_neg_segment",
            """const fs = require('fs'), vm = require('vm');
const sb = { window: { location: { href: 'http://localhost/' } } };
vm.runInNewContext(fs.readFileSync('./purl.js', 'utf8'), sb);
const u = sb.window.purl('http://docs.site.org/a/b/c/index.html?lang=en#tab=api&open=yes');
const events = [
  { fn: 'attr', state: { k: 'file', v: u.attr('file') } },
  { fn: 'segment', state: { idx: -1, v: u.segment(-1) } },
  { fn: 'segment', state: { idx: -2, v: u.segment(-2) } },
  { fn: 'fparam', state: { k: 'tab', v: u.fparam('tab') } },
  { fn: 'fparam', state: { k: 'open', v: u.fparam('open') } },
];
console.log(JSON.stringify({ events, final: { dir: u.attr('directory'), lang: u.param('lang') } }));
""",
        ),
        (
            "w39_a_js_eval_purl_03",
            "purl_fsegment_and_nested_query",
            """const fs = require('fs'), vm = require('vm');
const sb = { window: { location: { href: 'http://localhost/' } } };
vm.runInNewContext(fs.readFileSync('./purl.js', 'utf8'), sb);
const u = sb.window.purl('https://app.io/org/team?filter[status]=ok&filter[page]=3#/dash/metrics/cpu');
const events = [
  { fn: 'attr', state: { k: 'path', v: u.attr('path') } },
  { fn: 'param', state: { k: 'filter', v: u.param('filter') } },
  { fn: 'fsegment', state: { idx: 1, v: u.fsegment(1) } },
  { fn: 'fsegment', state: { idx: -1, v: u.fsegment(-1) } },
];
console.log(JSON.stringify({ events, final: { fsegs: u.fsegment(), host: u.attr('host') } }));
""",
        ),
    ]
    out = []
    for tid, sub, drv in drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="javascript",
                bucket="A_js",
                oss_repo=repo,
                oss_files=["purl.js"],
                workspace_files={"purl.js": src, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


# ---------------------------------------------------------------------------
# 3. Lua Boundary Checkpoints (10 train / 2 eval across 3 repos)
# ---------------------------------------------------------------------------

_LUA_JSON_HELPER = """local function jval(v)
  local t = type(v)
  if v == nil then return "null" end
  if t == "boolean" then return v and "true" or "false" end
  if t == "number" then return tostring(v) end
  if t == "string" then return string.format("%q", v) end
  if t == "table" then
    local n = #v
    if n > 0 then
      local parts = {}
      for i = 1, n do parts[i] = jval(v[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    end
    local keys = {}
    for k in pairs(v) do keys[#keys + 1] = k end
    table.sort(keys)
    local parts = {}
    for i = 1, #keys do
      local k = keys[i]
      parts[i] = string.format("%q:%s", tostring(k), jval(v[k]))
    end
    return "{" .. table.concat(parts, ",") .. "}"
  end
  return "null"
end
"""


def _lua_thealgorithms_tasks() -> list[tuple[str, str, Any]]:
    repo = "TheAlgorithms/Lua"
    class_src = read_repo_file("A_lua", repo, "src/class.lua")
    heap_src = read_repo_file("A_lua", repo, "src/data_structures/heap.lua")
    deque_src = read_repo_file("A_lua", repo, "src/data_structures/linked_deque.lua")
    segtree_src = read_repo_file("A_lua", repo, "src/data_structures/segment_tree.lua")
    specs = [
        (
            "w39_a_lua_heap_01",
            "lua_min_heap_ops",
            {"heap.lua": heap_src},
            ["src/data_structures/heap.lua"],
            _LUA_JSON_HELPER + """local heap = require("heap")
local h = heap.new({9, 4, 7})
local events = {}
local function rec(fn, st) events[#events + 1] = { fn = fn, state = st } end
rec("new", { size = h:size(), top = h:top() })
h:push(2)
rec("push", { v = 2, size = h:size(), top = h:top() })
h:push(5)
rec("push", { v = 5, size = h:size(), top = h:top() })
local p1 = h:pop()
rec("pop", { popped = p1, size = h:size(), top = h:top() })
local p2 = h:pop()
rec("pop", { popped = p2, size = h:size(), top = h:top() })
local rest = {}
while not h:empty() do rest[#rest + 1] = h:pop() end
print(jval({ events = events, final = { drained = rest, empty = h:empty() } }))
""",
        ),
        (
            "w39_a_lua_heap_02",
            "lua_max_heap_custom_cmp",
            {"heap.lua": heap_src},
            ["src/data_structures/heap.lua"],
            _LUA_JSON_HELPER + """local heap = require("heap")
local h = heap.new({3, 12, 6}, function(a, b) return a > b end)
local events = {}
local function rec(fn, st) events[#events + 1] = { fn = fn, state = st } end
rec("new", { size = h:size(), top = h:top() })
h:push(15)
rec("push", { v = 15, top = h:top(), size = h:size() })
local a = h:pop()
rec("pop", { popped = a, top = h:top(), size = h:size() })
h:push(10)
rec("push", { v = 10, top = h:top(), size = h:size() })
local b = h:pop()
rec("pop", { popped = b, top = h:top(), size = h:size() })
print(jval({ events = events, final = { top = h:top(), size = h:size() } }))
""",
        ),
        (
            "w39_a_lua_deque_03",
            "lua_linked_deque_ops",
            {"class.lua": class_src, "linked_deque.lua": deque_src},
            ["src/class.lua", "src/data_structures/linked_deque.lua"],
            _LUA_JSON_HELPER + """local deque = require("linked_deque")
local d = deque.new()
local events = {}
local function rec(fn, st) events[#events + 1] = { fn = fn, state = st } end
d:push_tail(10)
d:push_head(5)
rec("push_head", { head = d:get_head(), tail = d:get_tail() })
d:push_tail(20)
rec("push_tail", { head = d:get_head(), tail = d:get_tail() })
local h1 = d:pop_head()
rec("pop_head", { popped = h1, head = d:get_head(), tail = d:get_tail() })
d:push_head(3)
rec("push_head", { head = d:get_head(), tail = d:get_tail() })
local t1 = d:pop_tail()
rec("pop_tail", { popped = t1, head = d:get_head(), tail = d:get_tail() })
local vals = {}
for v in d:values() do vals[#vals + 1] = v end
print(jval({ events = events, final = { values = vals, empty = d:empty() } }))
""",
        ),
        (
            "w39_a_lua_segtree_04",
            "lua_segment_tree_sum",
            {"class.lua": class_src, "segment_tree.lua": segtree_src},
            ["src/class.lua", "src/data_structures/segment_tree.lua"],
            _LUA_JSON_HELPER + """local segtree = require("segment_tree")
local st = segtree.new(function(a, b) return a + b end, {2, 5, 1, 8, 3, 4})
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
rec("aggregate", { l = 1, r = 6, val = st:aggregate(1, 6) })
rec("aggregate", { l = 2, r = 4, val = st:aggregate(2, 4) })
st:update(3, 10)
rec("update", { idx = 3, val = 10, range_1_4 = st:aggregate(1, 4) })
st:update(5, 7)
rec("update", { idx = 5, val = 7, range_4_6 = st:aggregate(4, 6) })
rec("aggregate", { l = 2, r = 5, val = st:aggregate(2, 5) })
print(jval({ events = events, final = { total = st:aggregate(1, 6) } }))
""",
        ),
        (
            "w39_a_lua_segtree_05",
            "lua_segment_tree_min",
            {"class.lua": class_src, "segment_tree.lua": segtree_src},
            ["src/class.lua", "src/data_structures/segment_tree.lua"],
            _LUA_JSON_HELPER + """local segtree = require("segment_tree")
local st = segtree.new(math.min, {9, 4, 7, 2, 6, 5})
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
rec("aggregate", { l = 1, r = 3, val = st:aggregate(1, 3) })
rec("aggregate", { l = 3, r = 6, val = st:aggregate(3, 6) })
st:update(4, 8)
rec("update", { idx = 4, val = 8, range_1_6 = st:aggregate(1, 6) })
st:update(2, 1)
rec("update", { idx = 2, val = 1, range_1_4 = st:aggregate(1, 4) })
print(jval({ events = events, final = { min_all = st:aggregate(1, 6), min_right = st:aggregate(4, 6) } }))
""",
        ),
    ]
    out = []
    for tid, sub, files, oss_files, drv in specs:
        def _make(tid=tid, sub=sub, files=files, oss_files=oss_files, drv=drv):
            ws = dict(files)
            ws["driver.lua"] = drv
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="lua",
                bucket="A_lua",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"entry": "driver.lua"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _lua_algorithms_tasks() -> list[tuple[str, str, Any]]:
    repo = "chen0040/lua-algorithms"
    hm_src = read_repo_file("A_lua", repo, "src/lualgorithms/data/hashmap.lua")
    maxpq_src = read_repo_file("A_lua", repo, "src/lualgorithms/data/maxpq.lua")
    minpq_src = read_repo_file("A_lua", repo, "src/lualgorithms/data/minpq.lua")
    queue_src = read_repo_file("A_lua", repo, "src/lualgorithms/data/queue.lua")
    specs = [
        (
            "w39_a_lua_hashmap_01",
            "lua_hashmap_crud",
            {"hashmap.lua": hm_src},
            ["src/lualgorithms/data/hashmap.lua"],
            _LUA_JSON_HELPER + """local hm = require("hashmap").create()
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
hm:put("a", 10); hm:put("b", 20)
rec("put", { size = hm:size(), a = hm:get("a"), b = hm:get("b") })
hm:put("a", 99)
rec("put_overwrite", { size = hm:size(), a = hm:get("a") })
hm:remove("b")
rec("remove", { size = hm:size(), has_b = hm:containsKey("b") })
hm:put("c", 35)
rec("put", { size = hm:size(), c = hm:get("c") })
print(jval({ events = events, final = { size = hm:size(), a = hm:get("a"), c = hm:get("c") } }))
""",
        ),
        (
            "w39_a_lua_hashmap_02",
            "lua_hashmap_custom_hash_collision",
            {"hashmap.lua": hm_src},
            ["src/lualgorithms/data/hashmap.lua"],
            _LUA_JSON_HELPER + """local hm = require("hashmap").create(function(k) return #k end)
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
hm:put("cat", 1); hm:put("dog", 2); hm:put("bird", 3)
rec("put_collide", { size = hm:size(), cat = hm:get("cat"), dog = hm:get("dog") })
hm:remove("cat")
rec("remove", { size = hm:size(), has_cat = hm:containsKey("cat"), dog = hm:get("dog") })
hm:put("fox", 4)
rec("put", { size = hm:size(), fox = hm:get("fox") })
hm:remove("dog")
rec("remove", { size = hm:size(), bird = hm:get("bird") })
print(jval({ events = events, final = { size = hm:size(), empty = hm:isEmpty() } }))
""",
        ),
        (
            "w39_a_lua_maxpq_03",
            "lua_maxpq_trace",
            {"maxpq.lua": maxpq_src},
            ["src/lualgorithms/data/maxpq.lua"],
            _LUA_JSON_HELPER + """local pq = require("maxpq").create(function(a, b) return a - b end)
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
pq:enqueue(14); pq:enqueue(3); pq:enqueue(27)
rec("enqueue", { size = pq:size() })
rec("delMax", { max = pq:delMax(), size = pq:size() })
pq:enqueue(19); pq:enqueue(31)
rec("enqueue", { size = pq:size() })
rec("delMax", { max = pq:delMax(), size = pq:size() })
rec("delMax", { max = pq:delMax(), size = pq:size() })
print(jval({ events = events, final = { next_max = pq:delMax(), remaining = pq:size() } }))
""",
        ),
        (
            "w39_a_lua_minpq_04",
            "lua_minpq_trace",
            {"minpq.lua": minpq_src},
            ["src/lualgorithms/data/minpq.lua"],
            _LUA_JSON_HELPER + """local pq = require("minpq").create(function(a, b) return a - b end)
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
pq:enqueue(22); pq:enqueue(8); pq:enqueue(15)
rec("enqueue", { size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
pq:enqueue(5); pq:enqueue(12)
rec("enqueue", { size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
print(jval({ events = events, final = { next_min = pq:delMin(), remaining = pq:size() } }))
""",
        ),
        (
            "w39_a_lua_queue_05",
            "lua_fifo_queue_trace",
            {"queue.lua": queue_src},
            ["src/lualgorithms/data/queue.lua"],
            _LUA_JSON_HELPER + """local q = require("queue").create()
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
q:enqueue(101); q:enqueue(202)
rec("enqueue", { size = q:size() })
rec("dequeue", { val = q:dequeue(), size = q:size() })
q:enqueue(303); q:enqueue(404)
rec("enqueue", { size = q:size() })
rec("dequeue", { val = q:dequeue(), size = q:size() })
rec("dequeue", { val = q:dequeue(), size = q:size() })
print(jval({ events = events, final = { last = q:dequeue(), empty = q:isEmpty() } }))
""",
        ),
    ]
    out = []
    for tid, sub, files, oss_files, drv in specs:
        def _make(tid=tid, sub=sub, files=files, oss_files=oss_files, drv=drv):
            ws = dict(files)
            ws["driver.lua"] = drv
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="lua",
                bucket="A_lua",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"entry": "driver.lua"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _lua_graph_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "chen0040/lua-graph"
    uf_src = read_repo_file("A_lua", repo, "src/luagraphs/data/UnionFind.lua")
    pq_src = read_repo_file("A_lua", repo, "src/luagraphs/data/MinPQ.lua")
    specs = [
        (
            "w39_a_lua_eval_uf_01",
            "lua_unionfind_eval",
            {"UnionFind.lua": uf_src},
            ["src/luagraphs/data/UnionFind.lua"],
            _LUA_JSON_HELPER + """local uf = require("UnionFind").create(6)
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
uf:union(0, 1)
rec("union", { u = 0, v = 1, conn_0_1 = uf:connected(0, 1), conn_0_2 = uf:connected(0, 2) })
uf:union(2, 3)
rec("union", { u = 2, v = 3, conn_1_3 = uf:connected(1, 3) })
uf:union(1, 2)
rec("union", { u = 1, v = 2, conn_0_3 = uf:connected(0, 3) })
uf:union(4, 5)
rec("union", { u = 4, v = 5, conn_0_5 = uf:connected(0, 5), conn_4_5 = uf:connected(4, 5) })
print(jval({ events = events, final = { r0 = uf:root(0), r3 = uf:root(3), same_0_3 = uf:connected(0, 3), same_3_5 = uf:connected(3, 5) } }))
""",
        ),
        (
            "w39_a_lua_eval_minpq_02",
            "lua_graph_minpq_eval",
            {"MinPQ.lua": pq_src},
            ["src/luagraphs/data/MinPQ.lua"],
            _LUA_JSON_HELPER + """local pq = require("MinPQ").create()
local events = {}
local function rec(fn, s) events[#events + 1] = { fn = fn, state = s } end
pq:add(18); pq:add(7); pq:add(25)
rec("add", { size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
pq:add(4); pq:add(11)
rec("add", { size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
rec("delMin", { min = pq:delMin(), size = pq:size() })
print(jval({ events = events, final = { next_min = pq:delMin(), empty = pq:isEmpty() } }))
""",
        ),
    ]
    out = []
    for tid, sub, files, oss_files, drv in specs:
        def _make(tid=tid, sub=sub, files=files, oss_files=oss_files, drv=drv):
            ws = dict(files)
            ws["driver.lua"] = drv
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="lua",
                bucket="A_lua",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"entry": "driver.lua"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


# ---------------------------------------------------------------------------
# 4. Python Boundary Checkpoints (10 train / 2 eval across 3 repos)
# ---------------------------------------------------------------------------

def _py_lru_tasks() -> list[tuple[str, str, Any]]:
    repo = "rfyiamcool/pyLruCache"
    src = read_repo_file("A_python", repo, "pyLruCache/pyLruCache.py")
    drivers = [
        (
            "w39_a_py_lru_01",
            "pylru_dict_evict",
            """import json
from pylru_mod import pyLruDictCache

c = pyLruDictCache(2)
events = []
c["a"] = 1; c["b"] = 2
events.append({"fn": "setitem", "state": {"keys": list(c.keys())}})
v = c["a"]
events.append({"fn": "getitem", "state": {"k": "a", "v": v, "keys": list(c.keys())}})
c["c"] = 3
events.append({"fn": "setitem", "state": {"k": "c", "in_b": "b" in c, "keys": list(c.keys())}})
c["d"] = 4
events.append({"fn": "setitem", "state": {"k": "d", "in_a": "a" in c, "keys": list(c.keys())}})
print(json.dumps({"events": events, "final": {"keys": list(c.keys()), "vals": [c[k] for k in list(c.keys())]}}))
""",
        ),
        (
            "w39_a_py_lru_02",
            "pylru_dict_overwrite_del",
            """import json
from pylru_mod import pyLruDictCache

c = pyLruDictCache(3, [("x", 10), ("y", 20)])
events = []
events.append({"fn": "init", "state": {"keys": list(c.keys())}})
c["z"] = 30
events.append({"fn": "setitem", "state": {"k": "z", "keys": list(c.keys())}})
c["x"] = 99
events.append({"fn": "overwrite", "state": {"k": "x", "v": c["x"], "keys": list(c.keys())}})
del c["y"]
events.append({"fn": "delitem", "state": {"k": "y", "keys": list(c.keys())}})
c["w"] = 40
events.append({"fn": "setitem", "state": {"k": "w", "keys": list(c.keys())}})
print(json.dumps({"events": events, "final": {"keys": list(c.keys()), "x": c["x"]}}))
""",
        ),
        (
            "w39_a_py_lru_03",
            "pylru_list_bounded",
            """import json
from pylru_mod import pyLruListCache

lst = pyLruListCache(3)
events = []
for v in [10, 20, 30]:
    lst.appendd(v)
events.append({"fn": "fill", "state": {"items": list(lst.l), "tm": lst.tm}})
lst.appendd(40)
events.append({"fn": "appendd", "state": {"v": 40, "items": list(lst.l)}})
lst.appendd(50)
events.append({"fn": "appendd", "state": {"v": 50, "items": list(lst.l)}})
p = lst.pop()
events.append({"fn": "pop", "state": {"popped": p, "items": list(lst.l)}})
print(json.dumps({"events": events, "final": {"first": lst[0], "second": lst[1], "len": len(lst.l)}}))
""",
        ),
        (
            "w39_a_py_lru_04",
            "pylru_dict_capacity_1",
            """import json
from pylru_mod import pyLruDictCache

c = pyLruDictCache(1)
events = []
c["k1"] = 7
events.append({"fn": "setitem", "state": {"keys": list(c.keys()), "v": c["k1"]}})
c["k2"] = 8
events.append({"fn": "setitem", "state": {"keys": list(c.keys()), "has_k1": "k1" in c}})
c["k2"] = 18
events.append({"fn": "overwrite", "state": {"keys": list(c.keys()), "v": c["k2"]}})
c["k3"] = 9
events.append({"fn": "setitem", "state": {"keys": list(c.keys()), "has_k2": "k2" in c}})
print(json.dumps({"events": events, "final": {"keys": list(c.keys()), "val": c["k3"]}}))
""",
        ),
        (
            "w39_a_py_lru_05",
            "pylru_dict_churn",
            """import json
from pylru_mod import pyLruDictCache

c = pyLruDictCache(3)
events = []
for k, v in [("p", 1), ("q", 2), ("r", 3)]:
    c[k] = v
events.append({"fn": "fill", "state": {"keys": list(c.keys())}})
_ = c["p"]
events.append({"fn": "touch", "state": {"k": "p", "keys": list(c.keys())}})
c["s"] = 4
events.append({"fn": "evict", "state": {"has_q": "q" in c, "keys": list(c.keys())}})
_ = c["r"]
c["t"] = 5
events.append({"fn": "evict", "state": {"has_p": "p" in c, "keys": list(c.keys())}})
print(json.dumps({"events": events, "final": {"keys": list(c.keys()), "sum": sum(c[k] for k in list(c.keys()))}}))
""",
        ),
    ]
    out = []
    for tid, sub, drv in drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="python",
                bucket="A_python",
                oss_repo=repo,
                oss_files=["pyLruCache/pyLruCache.py"],
                workspace_files={"pylru_mod.py": src, "driver.py": drv},
                run_config={"entry": "driver.py"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _py_ryanmcdermott_tasks() -> list[tuple[str, str, Any]]:
    repo = "ryanmcdermott/algorithms"
    btt_src = read_repo_file("A_python", repo, "binary_tree_traversal/binary_tree_traversal.py")
    ff_src = read_repo_file("A_python", repo, "ford_fulkerson/ford_fulkerson.py")
    tarjan_src = read_repo_file("A_python", repo, "tarjan/tarjan.py")
    topo_src = read_repo_file("A_python", repo, "topological_sort/topological_sort.py")
    rk_src = read_repo_file("A_python", repo, "rabin_karp/rabin_karp.py")
    specs = [
        (
            "w39_a_py_alg_01",
            "py_binary_tree_traversals",
            {"btt.py": btt_src},
            ["binary_tree_traversal/binary_tree_traversal.py"],
            """import json
from btt import Node, pre_order, in_order, post_order

t1 = Node(10, Node(5, Node(2), Node(7)), Node(15, None, Node(20)))
t2 = Node(4, Node(1, None, Node(3)), Node(8, Node(6), Node(9)))
events = []
for tag, root in [("t1", t1), ("t2", t2)]:
    for name, fn in [("pre_order", pre_order), ("in_order", in_order), ("post_order", post_order)]:
        events.append({"fn": name, "state": {"tree": tag, "order": fn(root)}})
print(json.dumps({"events": events, "final": {"t1_mid": events[1]["state"]["order"][2], "t2_mid": events[4]["state"]["order"][2]}}))
""",
        ),
        (
            "w39_a_py_alg_02",
            "py_ford_fulkerson_flows",
            {"ff.py": ff_src},
            ["ford_fulkerson/ford_fulkerson.py"],
            """import json
from ff import ford_fulkerson

cases = [
    ("net1", {0: {1: 10, 2: 5}, 1: {2: 15, 3: 10}, 2: {3: 10}, 3: {}}, 0, 3),
    ("net2", {0: {1: 8, 2: 6}, 1: {2: 2, 3: 5}, 2: {3: 7}, 3: {}}, 0, 3),
    ("net3", {0: {1: 3, 2: 2}, 1: {3: 4}, 2: {3: 1}, 3: {}}, 0, 3),
    ("net4", {0: {1: 5}, 1: {2: 3}, 2: {3: 9}, 3: {}}, 0, 3),
]
events = []
total = 0
for label, g, s, t in cases:
    g_copy = {u: dict(adj) for u, adj in g.items()}
    f = ford_fulkerson(g_copy, s, t)
    total += f
    events.append({"fn": "ford_fulkerson", "state": {"case": label, "max_flow": f}})
print(json.dumps({"events": events, "final": {"total_flow": total}}))
""",
        ),
        (
            "w39_a_py_alg_03",
            "py_tarjan_sccs",
            {"tarjan_mod.py": tarjan_src},
            ["tarjan/tarjan.py"],
            """import json
from tarjan_mod import tarjan

graphs = [
    ("g1", {1: [2], 2: [1, 3], 3: [4], 4: [3]}),
    ("g2", {1: [2], 2: [3], 3: [1], 4: [2, 5], 5: []}),
    ("g3", {1: [2], 2: [3], 3: []}),
    ("g4", {1: [2, 3], 2: [1], 3: [4], 4: [1]}),
]
events = []
counts = []
for name, g in graphs:
    sccs = sorted([sorted(c) for c in tarjan(g)])
    counts.append(len(sccs))
    events.append({"fn": "tarjan", "state": {"graph": name, "sccs": sccs}})
print(json.dumps({"events": events, "final": {"scc_counts": counts}}))
""",
        ),
        (
            "w39_a_py_alg_04",
            "py_topological_sort",
            {"topo.py": topo_src},
            ["topological_sort/topological_sort.py"],
            """import json
from topo import topological_sort

dags = [
    ("d1", {0: [1, 2], 1: [3], 2: [3], 3: []}),
    ("d2", {0: [2], 1: [2, 3], 2: [4], 3: [4], 4: []}),
    ("d3", {0: [1], 1: [2], 2: [3], 3: []}),
    ("d4", {0: [1, 3], 1: [2], 2: [], 3: [2]}),
]
events = []
for name, g in dags:
    order = topological_sort(g)
    events.append({"fn": "topological_sort", "state": {"dag": name, "order": order}})
print(json.dumps({"events": events, "final": {"total_nodes": sum(len(e["state"]["order"]) for e in events)}}))
""",
        ),
        (
            "w39_a_py_alg_05",
            "py_rabin_karp_search",
            {"rk.py": rk_src},
            ["rabin_karp/rabin_karp.py"],
            """import json
from rk import rabin_karp

queries = [
    ("abracadabra", "abra"),
    ("mississippi", "issi"),
    ("bananabanana", "nana"),
    ("abcdefg", "xyz"),
    ("aaaaaa", "aaa"),
]
events = []
hits = 0
for text, pat in queries:
    idx = rabin_karp(pat, text)
    if idx != -1:
        hits += 1
    events.append({"fn": "rabin_karp", "state": {"pat": pat, "idx": idx}})
print(json.dumps({"events": events, "final": {"hits": hits}}))
""",
        ),
    ]
    out = []
    for tid, sub, files, oss_files, drv in specs:
        def _make(tid=tid, sub=sub, files=files, oss_files=oss_files, drv=drv):
            ws = dict(files)
            ws["driver.py"] = drv
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="python",
                bucket="A_python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"entry": "driver.py"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _py_unionfind_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "deehzee/unionfind"
    src = read_repo_file("A_python", repo, "unionfind.py")
    drivers = [
        (
            "w39_a_py_eval_uf_01",
            "py_unionfind_components",
            """import json
from uf_mod import UnionFind

uf = UnionFind(["a", "b", "c", "d", "e"])
events = []
uf.union("a", "b")
events.append({"fn": "union", "state": {"pair": ["a", "b"], "n_comps": len(uf.components()), "conn_ab": uf.connected("a", "b")}})
uf.union("c", "d")
events.append({"fn": "union", "state": {"pair": ["c", "d"], "n_comps": len(uf.components()), "conn_ac": uf.connected("a", "c")}})
uf.union("b", "d")
events.append({"fn": "union", "state": {"pair": ["b", "d"], "n_comps": len(uf.components()), "comp_a": sorted(uf.component("a"))}})
uf.add("f")
uf.union("e", "f")
events.append({"fn": "union", "state": {"pair": ["e", "f"], "n_comps": len(uf.components()), "len": len(uf)}})
comps = sorted([sorted(c) for c in uf.components()])
print(json.dumps({"events": events, "final": {"components": comps, "total": len(uf)}}))
""",
        ),
        (
            "w39_a_py_eval_uf_02",
            "py_unionfind_chain_merge",
            """import json
from uf_mod import UnionFind

uf = UnionFind([1, 2, 3, 4, 5, 6])
events = []
for u, v in [(1, 2), (3, 4), (5, 6), (2, 3), (4, 5)]:
    uf.union(u, v)
    events.append({"fn": "union", "state": {"u": u, "v": v, "n_comps": len(uf.components()), "conn_1_6": uf.connected(1, 6)}})
comps = sorted([sorted(int(x) for x in c) for c in uf.components()])
print(json.dumps({"events": events, "final": {"components": comps, "connected_1_6": bool(uf.connected(1, 6))}}))
""",
        ),
    ]
    out = []
    for tid, sub, drv in drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="python",
                bucket="A_python",
                oss_repo=repo,
                oss_files=["unionfind.py"],
                workspace_files={"uf_mod.py": src, "driver.py": drv},
                run_config={"entry": "driver.py"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": object}`.',
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


# ---------------------------------------------------------------------------
# 5. Go Boundary Checkpoints (10 train / 2 eval across 3 repos)
# ---------------------------------------------------------------------------

def _go_yourbasic_bit_tasks() -> list[tuple[str, str, Any]]:
    repo = "yourbasic/bit"
    funcs_go = read_repo_file("A_go", repo, "funcs.go")
    cases = [
        ("w39_a_go_bit_01", "go_bit_powers", [0, 1, 8, 64, 1024, 1 << 63]),
        ("w39_a_go_bit_02", "go_bit_masks", [0xFF, 0xF0F0, 0xAAAA, 0x123456, 0x80000001]),
        ("w39_a_go_bit_03", "go_bit_shifts", [3, 12, 48, 192, 768]),
        ("w39_a_go_bit_04", "go_bit_edges", [0, 0xFFFFFFFF, 0x00010000, 0x7FFFFFFFFFFFFFFF]),
        ("w39_a_go_bit_05", "go_bit_mixed", [7, 42, 255, 4096, 65535]),
    ]
    out = []
    for tid, sub, nums in cases:
        def _make(tid=tid, sub=sub, nums=nums):
            nums_lit = ", ".join(f"uint64({n})" for n in nums)
            drv = f"""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave39app/bit"
)

type Ev struct {{
\tFn    string         `json:"fn"`
\tState map[string]int `json:"state"`
}}

func main() {{
\tvals := []uint64{{{nums_lit}}}
\tevents := make([]Ev, 0, len(vals))
\ttotalPop := 0
\tfor _, w := range vals {{
\t\tlz := bit.LeadingZeros(w)
\t\ttz := bit.TrailingZeros(w)
\t\tpc := bit.Count(w)
\t\ttotalPop += pc
\t\tevents = append(events, Ev{{Fn: "bit_metrics", State: map[string]int{{"lz": lz, "tz": tz, "pop": pc}}}})
\t}}
\tout := map[string]any{{"events": events, "final": map[string]int{{"total_pop": totalPop, "n": len(vals)}}}}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}}
"""
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="go",
                bucket="A_go",
                oss_repo=repo,
                oss_files=["funcs.go"],
                workspace_files={
                    "go.mod": "module wave39app\n\ngo 1.24\n",
                    "bit/funcs.go": funcs_go,
                    "main.go": drv,
                },
                run_config={"go_sources": ["main.go"], "entry": "main.go"},
                schema_description='JSON object `{"events": [{"fn": "bit_metrics", "state": {"lz": int, "pop": int, "tz": int}}, ...], "final": {"n": int, "total_pop": int}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _go_hashlru_tasks() -> list[tuple[str, str, Any]]:
    repo = "saurabh0719/go-hashlru"
    src = read_repo_file("A_go", repo, "hashlru.go")
    cases = [
        (
            "w39_a_go_hlru_01",
            "go_hlru_cap2_evict",
            2,
            """c.Set("a", 1); c.Set("b", 2)
rec("Set", map[string]any{"len": c.Len(), "has_a": c.Has("a")})
v, ok := c.Get("a")
rec("Get", map[string]any{"k": "a", "ok": ok, "v": v})
c.Set("c", 3)
rec("Set", map[string]any{"k": "c", "len": c.Len(), "has_b": c.Has("b")})
c.Set("d", 4)
rec("Set", map[string]any{"k": "d", "len": c.Len(), "has_a": c.Has("a")})""",
        ),
        (
            "w39_a_go_hlru_02",
            "go_hlru_cap3_remove",
            3,
            """c.Set("x", 10); c.Set("y", 20); c.Set("z", 30)
rec("Set", map[string]any{"len": c.Len()})
rem := c.Remove("y")
rec("Remove", map[string]any{"k": "y", "removed": rem, "len": c.Len()})
c.Set("w", 40)
rec("Set", map[string]any{"k": "w", "len": c.Len(), "has_x": c.Has("x")})
c.Set("u", 50)
rec("Set", map[string]any{"k": "u", "len": c.Len(), "has_x": c.Has("x"), "has_z": c.Has("z")})""",
        ),
        (
            "w39_a_go_hlru_03",
            "go_hlru_peek_no_promote",
            2,
            """c.Set("k1", 100); c.Set("k2", 200)
rec("Set", map[string]any{"len": c.Len()})
pv, pok := c.Peek("k1")
rec("Peek", map[string]any{"k": "k1", "ok": pok, "v": pv})
c.Set("k3", 300)
rec("Set", map[string]any{"k": "k3", "has_k1": c.Has("k1"), "has_k2": c.Has("k2")})
c.Set("k2", 250)
v2, _ := c.Get("k2")
rec("Overwrite", map[string]any{"k": "k2", "v": v2, "len": c.Len()})""",
        ),
        (
            "w39_a_go_hlru_04",
            "go_hlru_resize",
            4,
            """c.Set("a", 1); c.Set("b", 2); c.Set("c", 3); c.Set("d", 4)
rec("Fill", map[string]any{"len": c.Len()})
ev, _ := c.Resize(2)
rec("Resize", map[string]any{"evicted": ev, "len": c.Len(), "has_a": c.Has("a"), "has_d": c.Has("d")})
c.Set("e", 5)
rec("Set", map[string]any{"k": "e", "len": c.Len(), "has_c": c.Has("c")})
c.Clear()
rec("Clear", map[string]any{"len": c.Len()})""",
        ),
        (
            "w39_a_go_hlru_05",
            "go_hlru_evict_callback",
            2,
            """evicted := []string{}
c, _ = hlru.NewWithEvict(2, func(k, v any) { evicted = append(evicted, k.(string)) })
c.Set("m", 1); c.Set("n", 2)
rec("Fill", map[string]any{"len": c.Len(), "evicted_n": len(evicted)})
c.Set("o", 3)
rec("Set", map[string]any{"k": "o", "evicted_n": len(evicted), "has_m": c.Has("m")})
c.Get("n")
c.Set("p", 4)
rec("Set", map[string]any{"k": "p", "evicted_n": len(evicted), "has_o": c.Has("o")})
rec("Evicted", map[string]any{"order": evicted})""",
        ),
    ]
    out = []
    for tid, sub, cap, body in cases:
        def _make(tid=tid, sub=sub, cap=cap, body=body):
            drv = f"""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave39app/hashlru"
)

type Ev struct {{
\tFn    string         `json:"fn"`
\tState map[string]any `json:"state"`
}}

func main() {{
\tc, _ := hlru.NewHLRU({cap})
\tevents := []Ev{{}}
\trec := func(fn string, st map[string]any) {{
\t\tevents = append(events, Ev{{Fn: fn, State: st}})
\t}}
{body}
\tout := map[string]any{{"events": events, "final": map[string]any{{"len": c.Len(), "keys": c.Keys()}}}}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}}
"""
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="go",
                bucket="A_go",
                oss_repo=repo,
                oss_files=["hashlru.go"],
                workspace_files={
                    "go.mod": "module wave39app\n\ngo 1.24\n",
                    "hashlru/hashlru.go": src,
                    "main.go": drv,
                },
                run_config={"go_sources": ["main.go"], "entry": "main.go"},
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": {"keys": list, "len": int}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _go_snowflake_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "bwmarrin/snowflake"
    src = read_repo_file("A_go", repo, "snowflake.go")
    cases = [
        (
            "w39_a_go_eval_sf_01",
            "go_snowflake_decode_fields",
            [1541815603606036480, 1288834974657, 4194304 + 4096 + 7, (100 << 22) | (42 << 12) | 19],
        ),
        (
            "w39_a_go_eval_sf_02",
            "go_snowflake_encodings",
            [(10 << 22) | (5 << 12) | 3, (250 << 22) | (17 << 12) | 99, (1024 << 22) | (0 << 12) | 1, (77 << 22) | (31 << 12) | 5],
        ),
    ]
    out = []
    for tid, sub, ids in cases:
        def _make(tid=tid, sub=sub, ids=ids):
            ids_lit = ", ".join(f"int64({x})" for x in ids)
            drv = f"""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave39app/snowflake"
)

type Ev struct {{
\tFn    string         `json:"fn"`
\tState map[string]any `json:"state"`
}}

func main() {{
\traw := []int64{{{ids_lit}}}
\tevents := []Ev{{}}
\tnodeSum := int64(0)
\tstepSum := int64(0)
\tfor _, x := range raw {{
\t\tid := snowflake.ParseInt64(x)
\t\tnodeSum += id.Node()
\t\tstepSum += id.Step()
\t\tevents = append(events, Ev{{
\t\t\tFn: "ParseInt64",
\t\t\tState: map[string]any{{
\t\t\t\t"time": id.Time(),
\t\t\t\t"node": id.Node(),
\t\t\t\t"step": id.Step(),
\t\t\t\t"b36":  id.Base36(),
\t\t\t}},
\t\t}})
\t}}
\tout := map[string]any{{"events": events, "final": map[string]any{{"node_sum": nodeSum, "step_sum": stepSum}}}}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}}
"""
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="go",
                bucket="A_go",
                oss_repo=repo,
                oss_files=["snowflake.go"],
                workspace_files={
                    "go.mod": "module wave39app\n\ngo 1.24\n",
                    "snowflake/snowflake.go": src,
                    "main.go": drv,
                },
                run_config={"go_sources": ["main.go"], "entry": "main.go"},
                schema_description='JSON object `{"events": [{"fn": "ParseInt64", "state": {"b36": str, "node": int, "step": int, "time": int}}, ...], "final": {"node_sum": int, "step_sum": int}}`.',
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


# ---------------------------------------------------------------------------
# 6. Rust Boundary Checkpoints (10 train / 2 eval across 3 repos)
# ---------------------------------------------------------------------------

def _rust_fsm_tasks() -> list[tuple[str, str, Any]]:
    repo = "eugene-babichenko/rust-fsm"
    lib_rs = read_repo_file("A_rust", repo, "rust-fsm/src/lib.rs")
    # 5 distinct deterministic FSM scenarios using verbatim rust_fsm::StateMachine!
    scenarios = [
        ("w39_a_rs_fsm_01", "rust_fsm_circuit_breaker", ["Unsuccessful", "TimerTriggered", "Successful", "Unsuccessful", "TimerTriggered", "Unsuccessful"]),
        ("w39_a_rs_fsm_02", "rust_fsm_recovery", ["Successful", "Unsuccessful", "Successful", "TimerTriggered", "Successful", "Successful"]),
        ("w39_a_rs_fsm_03", "rust_fsm_repeated_open", ["Unsuccessful", "Unsuccessful", "TimerTriggered", "Unsuccessful", "TimerTriggered"]),
        ("w39_a_rs_fsm_04", "rust_fsm_steady_closed", ["Successful", "Successful", "Unsuccessful", "TimerTriggered", "Successful"]),
        ("w39_a_rs_fsm_05", "rust_fsm_oscillate", ["Unsuccessful", "TimerTriggered", "Successful", "Unsuccessful", "TimerTriggered", "Successful", "Unsuccessful"]),
    ]
    out = []
    for tid, sub, inputs in scenarios:
        def _make(tid=tid, sub=sub, inputs=inputs):
            in_list = ", ".join(f"CbIn::{x}" for x in inputs)
            main_rs = """use rust_fsm::{StateMachine, StateMachineImpl};

#[derive(Debug, Clone, Copy, PartialEq)]
enum CbIn { Successful, Unsuccessful, TimerTriggered }

#[derive(Debug, Clone, Copy, PartialEq)]
enum CbState { Closed, HalfOpen, Open }

#[derive(Debug, Clone, Copy, PartialEq)]
enum CbOut { SetupTimer }

struct CircuitBreaker;

impl StateMachineImpl for CircuitBreaker {
    type Input = CbIn;
    type State = CbState;
    type Output = CbOut;
    const INITIAL_STATE: Self::State = CbState::Closed;

    fn transition(state: &Self::State, input: &Self::Input) -> Option<Self::State> {
        match (state, input) {
            (CbState::Closed, CbIn::Unsuccessful) => Some(CbState::Open),
            (CbState::Open, CbIn::TimerTriggered) => Some(CbState::HalfOpen),
            (CbState::HalfOpen, CbIn::Successful) => Some(CbState::Closed),
            (CbState::HalfOpen, CbIn::Unsuccessful) => Some(CbState::Open),
            _ => None,
        }
    }

    fn output(state: &Self::State, input: &Self::Input) -> Option<Self::Output> {
        match (state, input) {
            (CbState::Closed, CbIn::Unsuccessful) => Some(CbOut::SetupTimer),
            (CbState::HalfOpen, CbIn::Unsuccessful) => Some(CbOut::SetupTimer),
            _ => None,
        }
    }
}

fn main() {
    let mut sm: StateMachine<CircuitBreaker> = StateMachine::new();
    let seq = [__SEQ__];
    let mut evs: Vec<String> = Vec::new();
    let mut ok_cnt = 0usize;
    let mut timers = 0usize;
    for inp in seq {
        match sm.consume(&inp) {
            Ok(out) => {
                ok_cnt += 1;
                let out_s = match out {
                    Some(CbOut::SetupTimer) => { timers += 1; "\\"SetupTimer\\"" }
                    None => "null",
                };
                evs.push(format!("{{\\"fn\\":\\"consume\\",\\"state\\":{{\\"ok\\":true,\\"state\\":\\"{:?}\\",\\"out\\":{}}}}}", sm.state(), out_s));
            }
            Err(_) => {
                evs.push(format!("{{\\"fn\\":\\"consume\\",\\"state\\":{{\\"ok\\":false,\\"state\\":\\"{:?}\\",\\"out\\":null}}}}", sm.state()));
            }
        }
    }
    println!("{{\\"events\\":[{}],\\"final\\":{{\\"state\\":\\"{:?}\\",\\"ok_count\\":{},\\"timers\\":{}}}}}", evs.join(","), sm.state(), ok_cnt, timers);
}
""".replace("__SEQ__", in_list)
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="rust",
                bucket="A_rust",
                oss_repo=repo,
                oss_files=["rust-fsm/src/lib.rs"],
                workspace_files={"rust_fsm.rs": lib_rs, "main.rs": main_rs},
                run_config={
                    "entry": "main.rs",
                    "rust_libs": [{"crate": "rust_fsm", "src": "rust_fsm.rs", "edition": "2018"}],
                },
                schema_description='JSON object `{"events": [{"fn": "consume", "state": {"ok": bool, "out": str|null, "state": str}}, ...], "final": {"ok_count": int, "state": str, "timers": int}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _rust_trie_tasks() -> list[tuple[str, str, Any]]:
    repo = "aserebryakov/trie-rs"
    lib_rs = read_repo_file("A_rust", repo, "src/lib.rs")
    node_rs = read_repo_file("A_rust", repo, "src/trie_node.rs")
    cases = [
        (
            "w39_a_rs_trie_01",
            "rust_trie_insert_lookup",
            [("ins", "cat", 1), ("ins", "car", 2), ("get", "cat", 0), ("has", "ca", 0), ("set", "car", 9), ("get", "car", 0)],
        ),
        (
            "w39_a_rs_trie_02",
            "rust_trie_prefix_overlap",
            [("ins", "to", 10), ("ins", "tea", 20), ("ins", "ted", 30), ("get", "to", 0), ("set", "tea", 25), ("get", "tea", 0)],
        ),
        (
            "w39_a_rs_trie_03",
            "rust_trie_clear_reinsert",
            [("ins", "go", 4), ("ins", "goal", 8), ("clear", "", 0), ("has", "go", 0), ("ins", "go", 12), ("get", "go", 0)],
        ),
        (
            "w39_a_rs_trie_04",
            "rust_trie_set_missing",
            [("ins", "alpha", 1), ("set", "beta", 2), ("set", "alpha", 7), ("get", "alpha", 0), ("has", "beta", 0)],
        ),
        (
            "w39_a_rs_trie_05",
            "rust_trie_empty_transitions",
            [("ins", "x", 5), ("clear", "", 0), ("has", "x", 0), ("ins", "xy", 6), ("get", "xy", 0)],
        ),
    ]
    out = []
    for tid, sub, ops in cases:
        def _make(tid=tid, sub=sub, ops=ops):
            body_lines = []
            for op, key, val in ops:
                if op == "ins":
                    body_lines.append('    t.insert("' + key + '".chars(), ' + str(val) + '); evs.push(format!("{{\\"fn\\":\\"insert\\",\\"state\\":{{\\"k\\":\\"' + key + '\\",\\"has\\":{},\\"empty\\":{}}}}}", t.contains_key("' + key + '".chars()), t.is_empty()));')
                elif op == "get":
                    body_lines.append('    let g = if t.contains_key("' + key + '".chars()) { t.get_value("' + key + '".chars()) } else { None }; let gs = g.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string()); evs.push(format!("{{\\"fn\\":\\"get_value\\",\\"state\\":{{\\"k\\":\\"' + key + '\\",\\"val\\":{}}}}}", gs));')
                elif op == "set":
                    body_lines.append('    let ok = t.set_value("' + key + '".chars(), ' + str(val) + ').is_ok(); evs.push(format!("{{\\"fn\\":\\"set_value\\",\\"state\\":{{\\"k\\":\\"' + key + '\\",\\"ok\\":{}}}}}", ok));')
                elif op == "clear":
                    body_lines.append('    t.clear(); evs.push(format!("{{\\"fn\\":\\"clear\\",\\"state\\":{{\\"empty\\":{}}}}}", t.is_empty()));')
                elif op == "has":
                    body_lines.append('    evs.push(format!("{{\\"fn\\":\\"contains_key\\",\\"state\\":{{\\"k\\":\\"' + key + '\\",\\"has\\":{}}}}}", t.contains_key("' + key + '".chars())));')
            main_rs = (
                "use gtrie::Trie;\n\nfn main() {\n"
                "    let mut t: Trie<char, i32> = Trie::new();\n"
                "    let mut evs: Vec<String> = Vec::new();\n"
                + "\n".join(body_lines)
                + '\n    println!("{{\\"events\\":[{}],\\"final\\":{{\\"empty\\":{},\\"count\\":{}}}}}", evs.join(","), t.is_empty(), evs.len());\n}\n'
            )
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_BOUNDARY,
                language="rust",
                bucket="A_rust",
                oss_repo=repo,
                oss_files=["src/lib.rs", "src/trie_node.rs"],
                workspace_files={"gtrie/lib.rs": lib_rs, "gtrie/trie_node.rs": node_rs, "main.rs": main_rs},
                run_config={
                    "entry": "main.rs",
                    "rust_libs": [{"crate": "gtrie", "src": "gtrie/lib.rs", "edition": "2018"}],
                },
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": {"count": int, "empty": bool}}`.',
                subtopic=sub,
            )
        out.append((tid, "train", _make))
    return out


def _rust_lruslab_eval_tasks() -> list[tuple[str, str, Any]]:
    repo = "Ralith/lru-slab"
    lib_rs = read_repo_file("A_rust", repo, "src/lib.rs")
    drivers = [
        (
            "w39_a_rs_eval_lruslab_01",
            "rust_lruslab_recency_evict",
            """use lru_slab::LruSlab;

fn opt_u32(v: Option<u32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string())
}

fn main() {
    let mut slab: LruSlab<i32> = LruSlab::with_capacity(4);
    let mut evs: Vec<String> = Vec::new();
    let s0 = slab.insert(10);
    let s1 = slab.insert(20);
    let s2 = slab.insert(30);
    evs.push(format!("{{\\"fn\\":\\"insert\\",\\"state\\":{{\\"slots\\":[{},{},{}],\\"len\\":{},\\"lru\\":{}}}}}", s0, s1, s2, slab.len(), opt_u32(slab.lru())));
    *slab.get_mut(s0) = 15;
    evs.push(format!("{{\\"fn\\":\\"get_mut\\",\\"state\\":{{\\"slot\\":{},\\"val\\":{},\\"lru\\":{}}}}}", s0, slab.peek(s0), opt_u32(slab.lru())));
    let rem = slab.remove(s1);
    evs.push(format!("{{\\"fn\\":\\"remove\\",\\"state\\":{{\\"slot\\":{},\\"val\\":{},\\"len\\":{},\\"lru\\":{}}}}}", s1, rem, slab.len(), opt_u32(slab.lru())));
    let s3 = slab.insert(40);
    evs.push(format!("{{\\"fn\\":\\"insert\\",\\"state\\":{{\\"slot\\":{},\\"len\\":{},\\"lru\\":{}}}}}", s3, slab.len(), opt_u32(slab.lru())));
    let order: Vec<String> = slab.iter().map(|(_, x)| x.to_string()).collect();
    println!("{{\\"events\\":[{}],\\"final\\":{{\\"len\\":{},\\"lru\\":{},\\"iter\\":[{}]}}}}", evs.join(","), slab.len(), opt_u32(slab.lru()), order.join(","));
}
""",
        ),
        (
            "w39_a_rs_eval_lruslab_02",
            "rust_lruslab_drain_refill",
            """use lru_slab::LruSlab;

fn opt_u32(v: Option<u32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string())
}

fn main() {
    let mut slab: LruSlab<i32> = LruSlab::with_capacity(3);
    let mut evs: Vec<String> = Vec::new();
    let a = slab.insert(100);
    let b = slab.insert(200);
    evs.push(format!("{{\\"fn\\":\\"insert\\",\\"state\\":{{\\"len\\":{},\\"lru\\":{}}}}}", slab.len(), opt_u32(slab.lru())));
    let _ = slab.get_mut(a);
    evs.push(format!("{{\\"fn\\":\\"touch\\",\\"state\\":{{\\"slot\\":{},\\"lru\\":{}}}}}", a, opt_u32(slab.lru())));
    let lru1 = slab.lru().unwrap();
    let v1 = slab.remove(lru1);
    evs.push(format!("{{\\"fn\\":\\"evict_lru\\",\\"state\\":{{\\"slot\\":{},\\"val\\":{},\\"len\\":{}}}}}", lru1, v1, slab.len()));
    let c = slab.insert(300);
    evs.push(format!("{{\\"fn\\":\\"insert\\",\\"state\\":{{\\"slot\\":{},\\"len\\":{},\\"lru\\":{}}}}}", c, slab.len(), opt_u32(slab.lru())));
    let order: Vec<String> = slab.iter().map(|(_, x)| x.to_string()).collect();
    println!("{{\\"events\\":[{}],\\"final\\":{{\\"len\\":{},\\"lru\\":{},\\"iter\\":[{}]}}}}", evs.join(","), slab.len(), opt_u32(slab.lru()), order.join(","));
}
""",
        ),
    ]
    out = []
    for tid, sub, drv in drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_BOUNDARY,
                language="rust",
                bucket="A_rust",
                oss_repo=repo,
                oss_files=["src/lib.rs"],
                workspace_files={"lru_slab.rs": lib_rs, "main.rs": drv},
                run_config={
                    "entry": "main.rs",
                    "rust_libs": [{"crate": "lru_slab", "src": "lru_slab.rs", "edition": "2021"}],
                },
                schema_description='JSON object `{"events": [{"fn": str, "state": object}, ...], "final": {"iter": list[int], "len": int, "lru": int|null}}`.',
                subtopic=sub,
            )
        out.append((tid, "eval", _make))
    return out


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    tasks: list[tuple[str, str, Any]] = []
    # C: 12 train + 3 eval
    tasks.extend(_c_ring_buffer_tasks())
    tasks.extend(_c_js0n_tasks())
    tasks.extend(_c_base64_tasks())
    tasks.extend(_c_tiny_compiler_eval_tasks())
    # JS: 12 train + 3 eval
    tasks.extend(_js_tiny_emitter_tasks())
    tasks.extend(_js_lyric_parser_tasks())
    tasks.extend(_js_url_tasks())
    tasks.extend(_js_component_emitter_eval_tasks())
    # Lua: 10 train + 2 eval
    tasks.extend(_lua_thealgorithms_tasks())
    tasks.extend(_lua_algorithms_tasks())
    tasks.extend(_lua_graph_eval_tasks())
    # Python: 10 train + 2 eval
    tasks.extend(_py_lru_tasks())
    tasks.extend(_py_ryanmcdermott_tasks())
    tasks.extend(_py_unionfind_eval_tasks())
    # Go: 10 train + 2 eval
    tasks.extend(_go_yourbasic_bit_tasks())
    tasks.extend(_go_hashlru_tasks())
    tasks.extend(_go_snowflake_eval_tasks())
    # Rust: 10 train + 2 eval
    tasks.extend(_rust_fsm_tasks())
    tasks.extend(_rust_trie_tasks())
    tasks.extend(_rust_lruslab_eval_tasks())
    return _run_safely(tasks)
