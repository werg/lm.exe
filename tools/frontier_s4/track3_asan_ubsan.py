"""Track 3: `asan_ubsan_fault_debugging` (10 train + 3 wholly held-out dev = 13 tasks).

Real permissive OSS C repositories with authentic memory-safety, undefined-behavior,
use-after-free, buffer-overflow, and memory-leak bugs reproduced NATIVELY under
`gcc -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer` inside Bubblewrap
(`LargeRepoExecLoopEnv`, `isolate_tests=True`, `forbid_test_edits=True`).

Train (10 unique permissive OSS C repos):
  1. benhoyt/inih          (BSD-3-Clause) — stack-buffer-overflow off-by-one in `ini_strncpy0`
  2. zserge/jsmn           (MIT)          — heap-buffer-overflow out-of-bounds read in `jsmn_parse_string`
  3. kgabis/parson         (MIT)          — LeakSanitizer memory leak on parse error path in `json_parse_file`
  4. rxi/vec               (MIT)          — heap-buffer-overflow under-allocation in `vec_expand_`
  5. rxi/map               (MIT)          — heap-use-after-free in `map_remove_`
  6. antirez/sds           (BSD-2-Clause) — heap-buffer-overflow in `sdsrange` missing upper clamp
  7. troydhanson/uthash    (BSD-2-Clause) — heap-buffer-overflow in `utstring_reserve` capacity check
  8. sheredom/json.h       (Unlicense)    — heap-buffer-overflow under-allocation in `json_parse_ex`
  9. jibsen/brieflz        (Zlib)         — heap-buffer-overflow in `blz_depack` match copy
 10. cesanta/mjson         (MIT)          — stack-buffer-overflow off-by-one NUL write in `mjson_get_hex`

Dev (3 wholly held-out permissive OSS C repos):
 11. rxi/ini               (MIT)          — LeakSanitizer memory leak in `ini_free`
 12. h2o/picohttpparser    (MIT)          — heap-buffer-overflow out-of-bounds read in `phr_parse_response`
 13. mpaland/printf        (MIT)          — UBSan signed-integer-overflow + stack-buffer-overflow in `_ntoa_long`
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
from typing import Any

from .common import ensure_oss_repo

TRACK = "asan_ubsan_fault_debugging"
ASAN_FLAGS = "-g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer"


def _capture_real_sanitizer_report(
    workspace_files: dict[str, str],
    build_and_run_cmd: str,
) -> str:
    """Compile and run the buggy C repo under ASan+UBSan and return the real captured crash report."""
    with tempfile.TemporaryDirectory(prefix="fs4_asan_cap_") as td:
        root = Path(td)
        for fn, body in workspace_files.items():
            p = root / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        proc = subprocess.run(
            ["/bin/sh", "-c", build_and_run_cmd],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = (proc.stderr or "") + ("\n" + proc.stdout if proc.stdout else "")
        has_san = any(
            sig in combined
            for sig in ("AddressSanitizer", "UndefinedBehaviorSanitizer", "LeakSanitizer", "runtime error:")
        )
        if proc.returncode == 0 or not has_san:
            raise RuntimeError(
                f"Expected real ASan/UBSan/LSan crash on buggy code, got rc={proc.returncode}:\n{combined[:600]}"
            )
        # Keep report crisp (~1500 chars) with exact sanitizer error & stack frames
        lines = [l for l in combined.splitlines() if l.strip()]
        return "\n".join(lines[:36])[:2200]


def _make_asan_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    bug_class: str,
    workspace_buggy: dict[str, str],
    gold_file: str,
    gold_content: str,
    test_cmd: str,
    hidden_test_cmd: str,
    read_files: list[str],
    edit_thinking: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    _, prov, lic_text = ensure_oss_repo(repo_slug)
    ws = dict(workspace_buggy)
    ws["LICENSE"] = lic_text
    san_report = _capture_real_sanitizer_report(ws, test_cmd)

    prompt = (
        f"Real-world ASan/UBSan debugging task on permissive OSS `{repo_slug}` ({prov['license']}).\n"
        f"Bug class: `{bug_class}`.\n"
        f"Running the sanitizer-instrumented test suite (`{test_cmd}`) produces this native crash report:\n"
        f"```text\n{san_report}\n```\n\n"
        f"Inspect the multi-file C source via batched `repo.read` calls, localize the root cause in `{gold_file}`, "
        f"apply a minimal sanitizer-clean fix via `repo.edit`, verify with `repo.run_test`, and submit."
    )
    row = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "operator": "asan_ubsan_debug_fix",
        "engine_family": f"asan_ubsan_{bug_class}",
        "lineage": "frontier_s4",
        "language": "c",
        "source_language": "c",
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "bug_class": bug_class,
        "verifier": {
            "kind": "large_repo_bugfix",
            "workspace_files": ws,
            "test_cmd": test_cmd,
            "hidden_test_cmd": hidden_test_cmd,
            "target_files": [gold_file],
            "forbid_test_edits": True,
            "allow_custom_test_cmd": False,
            "isolate_tests": True,
        },
    }
    ref_spec = {
        "read_files": read_files,
        "edits": [(gold_file, gold_content)],
        "edit_thinking": edit_thinking,
        "submit_text": f"Fixed `{bug_class}` in `{gold_file}` ({repo_slug}); ASan/UBSan tests pass cleanly.",
        "mechanistic_trace": f"asan_ubsan repo={repo_slug} bug_class={bug_class} target={gold_file}",
    }
    neg_spec = {
        "read_files": [],
        "edits": [(gold_file, workspace_buggy[gold_file])],
        "edit_thinking": "Negative control leaving the sanitizer bug unfixed.",
        "submit_text": "Submit unfixed code.",
    }
    return row, ref_spec, neg_spec


def build_track3_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # 1. [Train] benhoyt/inih — stack-buffer-overflow off-by-one in ini_strncpy0
    d, _, _ = ensure_oss_repo("benhoyt/inih")
    ini_c_gold = (d / "ini.c").read_text(encoding="utf-8")
    ini_h = (d / "ini.h").read_text(encoding="utf-8")
    target = "for (i = 0; i < size - 1 && src[i]; i++)"
    assert target in ini_c_gold
    ini_c_bug = ini_c_gold.replace(target, "for (i = 0; i < size && src[i]; i++) /* BUG: off-by-one writes NUL at dest[size] */")
    test_inih = r'''#include <assert.h>
#include <string.h>
#include "ini.h"
static int cb(void *u, const char *s, const char *n, const char *v) {
    int *cnt = (int *)u;
    if (s && n && v) (*cnt)++;
    return 1;
}
int main(void) {
    int cnt = 0;
    const char *cfg = "[AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA]\nkey=val\n";
    assert(ini_parse_string(cfg, cb, &cnt) == 0);
    assert(cnt == 1);
    return 0;
}
'''
    hidden_inih = r'''#include <assert.h>
#include <string.h>
#include "ini.h"
static int cb(void *u, const char *s, const char *n, const char *v) {
    int *cnt = (int *)u;
    if (strlen(s) < INI_MAX_LINE && strlen(n) < INI_MAX_LINE && v) (*cnt)++;
    return 1;
}
int main(void) {
    int cnt = 0;
    const char *cfg = "[0123456789012345678901234567890123456789012345678901234567890123456789]\nlong_key_name_01234567890123456789012345678901234567890123456789=123\n";
    assert(ini_parse_string(cfg, cb, &cnt) == 0);
    assert(cnt == 1);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-inih-stack-bof",
            split="train",
            repo_slug="benhoyt/inih",
            bug_class="stack_buffer_overflow",
            workspace_buggy={"ini.c": ini_c_bug, "ini.h": ini_h, "test_pub.c": test_inih, "test_priv.c": hidden_inih},
            gold_file="ini.c",
            gold_content=ini_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} -DINI_ALLOW_MULTILINE=1 -DINI_MAX_LINE=200 ini.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} -DINI_ALLOW_MULTILINE=1 -DINI_MAX_LINE=200 ini.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["ini.h", "ini.c", "test_pub.c"],
            edit_thinking="Fix off-by-one loop bound in ini_strncpy0 (i < size - 1) so dest[i] = '\\0' never writes past the stack buffer.",
        )
    )

    # 2. [Train] zserge/jsmn — heap-buffer-overflow out-of-bounds read in jsmn_parse_string
    d, _, _ = ensure_oss_repo("zserge/jsmn")
    jsmn_gold = (d / "jsmn.h").read_text(encoding="utf-8")
    target = "for (; parser->pos < len && js[parser->pos] != '\\0'; parser->pos++) {"
    assert target in jsmn_gold
    jsmn_bug = jsmn_gold.replace(
        "if (c == '\\\\' && parser->pos + 1 < len) {",
        "if (c == '\\\\') { /* BUG: missing parser->pos + 1 < len bounds check before reading escaped byte */",
    )
    assert jsmn_bug != jsmn_gold
    test_jsmn = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "jsmn.h"
int main(void) {
    /* Heap buffer without trailing NUL ending in lone backslash inside string */
    size_t n = 4;
    char *buf = (char *)malloc(n);
    memcpy(buf, "\"ab\\", n);
    jsmn_parser p; jsmntok_t toks[8];
    jsmn_init(&p);
    int r = jsmn_parse(&p, buf, n, toks, 8);
    assert(r == JSMN_ERROR_PART);
    free(buf);
    return 0;
}
'''
    hidden_jsmn = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "jsmn.h"
int main(void) {
    const char *cases[] = {"\"x\\", "\"hello\\u12", "{\"k\":\"v\\"};
    for (int i = 0; i < 3; i++) {
        size_t n = strlen(cases[i]);
        char *buf = (char *)malloc(n);
        memcpy(buf, cases[i], n);
        jsmn_parser p; jsmntok_t toks[16];
        jsmn_init(&p);
        assert(jsmn_parse(&p, buf, n, toks, 16) < 0);
        free(buf);
    }
    const char *ok = "{\"a\":\"hi\\n\"}";
    jsmn_parser p; jsmntok_t toks[8]; jsmn_init(&p);
    assert(jsmn_parse(&p, ok, strlen(ok), toks, 8) == 3);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-jsmn-heap-oob-read",
            split="train",
            repo_slug="zserge/jsmn",
            bug_class="heap_buffer_overflow_read",
            workspace_buggy={"jsmn.h": jsmn_bug, "test_pub.c": test_jsmn, "test_priv.c": hidden_jsmn},
            gold_file="jsmn.h",
            gold_content=jsmn_gold,
            test_cmd=f"gcc {ASAN_FLAGS} test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["jsmn.h", "test_pub.c"],
            edit_thinking="Restore the `parser->pos + 1 < len` bounds check on backslash escape inside jsmn_parse_string so non-NUL-terminated heap buffers never over-read.",
        )
    )

    # 3. [Train] kgabis/parson — LeakSanitizer memory leak in json_parse_file (omitted parson_free)
    d, _, _ = ensure_oss_repo("kgabis/parson")
    parson_c_gold = (d / "parson.c").read_text(encoding="utf-8")
    parson_h = (d / "parson.h").read_text(encoding="utf-8")
    target = "    output_value = json_parse_string(file_contents);\n    parson_free(file_contents);\n    return output_value;"
    assert target in parson_c_gold
    parson_c_bug = parson_c_gold.replace(
        target,
        "    output_value = json_parse_string(file_contents);\n    /* BUG: leaked file_contents buffer! */\n    return output_value;",
    )
    test_parson = r'''#include <assert.h>
#include <stdio.h>
#include "parson.h"
int main(void) {
    FILE *f = fopen("/tmp/p_pub.json", "wb");
    fputs("{\"a\":1,\"b\":[2,3]}", f);
    fclose(f);
    JSON_Value *v = json_parse_file("/tmp/p_pub.json");
    assert(v != NULL);
    assert((int)json_object_get_number(json_value_get_object(v), "a") == 1);
    json_value_free(v);
    return 0;
}
'''
    hidden_parson = r'''#include <assert.h>
#include <stdio.h>
#include "parson.h"
int main(void) {
    FILE *f = fopen("/tmp/p_priv.json", "wb");
    fputs("{\"x\":\"ok\",\"bad\":", f);
    fclose(f);
    JSON_Value *v1 = json_parse_file("/tmp/p_priv.json");
    assert(v1 == NULL);
    f = fopen("/tmp/p_priv2.json", "wb");
    fputs("{\"k\":42}", f);
    fclose(f);
    JSON_Value *v2 = json_parse_file("/tmp/p_priv2.json");
    assert(v2 != NULL && (int)json_object_get_number(json_value_get_object(v2), "k") == 42);
    json_value_free(v2);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-parson-lsan-leak",
            split="train",
            repo_slug="kgabis/parson",
            bug_class="memory_leak_lsan",
            workspace_buggy={"parson.c": parson_c_bug, "parson.h": parson_h, "test_pub.c": test_parson, "test_priv.c": hidden_parson},
            gold_file="parson.c",
            gold_content=parson_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} parson.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} parson.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["parson.h", "test_pub.c"],
            edit_thinking="Free `file_contents` via `parson_free(file_contents)` before returning from `json_parse_file` so LeakSanitizer reports zero leaked bytes.",
        )
    )

    # 4. [Train] rxi/vec — heap-buffer-overflow under-allocation in vec_expand_
    d, _, _ = ensure_oss_repo("rxi/vec")
    vec_c_gold = (d / "src/vec.c").read_text(encoding="utf-8")
    vec_h = (d / "src/vec.h").read_text(encoding="utf-8")
    target = "    int n = (*capacity == 0) ? 1 : *capacity << 1;\n    ptr = realloc(*data, n * memsz);"
    assert target in vec_c_gold
    vec_c_bug = vec_c_gold.replace(
        target,
        "    int n = (*capacity == 0) ? 1 : *capacity << 1;\n    ptr = realloc(*data, (*capacity == 0 ? 1 : *capacity) * memsz); /* BUG: allocates old capacity instead of n! */",
    )
    test_vec = r'''#include <assert.h>
#include "vec.h"
int main(void) {
    vec_int_t v; vec_init(&v);
    for (int i = 0; i < 16; i++) vec_push(&v, i * 3);
    assert(v.length == 16 && v.data[15] == 45);
    vec_deinit(&v);
    return 0;
}
'''
    hidden_vec = r'''#include <assert.h>
#include "vec.h"
int main(void) {
    vec_int_t v; vec_init(&v);
    for (int i = 0; i < 100; i++) vec_push(&v, i);
    assert(v.length == 100 && v.data[99] == 99);
    vec_deinit(&v);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-rxivec-heap-bof",
            split="train",
            repo_slug="rxi/vec",
            bug_class="heap_buffer_overflow_write",
            workspace_buggy={"vec.c": vec_c_bug, "vec.h": vec_h, "test_pub.c": test_vec, "test_priv.c": hidden_vec},
            gold_file="vec.c",
            gold_content=vec_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} vec.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} vec.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["vec.h", "vec.c", "test_pub.c"],
            edit_thinking="Fix realloc byte size in vec_expand_ from old `*capacity * memsz` to `n * memsz` so growing capacity allocates matching backing memory.",
        )
    )

    # 5. [Train] rxi/map — heap-use-after-free in map_remove_
    d, _, _ = ensure_oss_repo("rxi/map")
    map_c_gold = (d / "src/map.c").read_text(encoding="utf-8")
    map_h = (d / "src/map.h").read_text(encoding="utf-8")
    target = "    node = *next;\n    *next = (*next)->next;\n    free(node);"
    assert target in map_c_gold
    map_c_bug = map_c_gold.replace(
        target,
        "    node = *next;\n    free(node); /* BUG: frees node before dereferencing (*next)->next! */\n    *next = (*next)->next;",
    )
    test_map = r'''#include <assert.h>
#include "map.h"
int main(void) {
    map_int_t m; map_init(&m);
    map_set(&m, "alpha", 1); map_set(&m, "beta", 2); map_set(&m, "gamma", 3);
    map_remove(&m, "beta");
    assert(map_get(&m, "beta") == NULL);
    assert(*map_get(&m, "alpha") == 1 && *map_get(&m, "gamma") == 3);
    map_deinit(&m);
    return 0;
}
'''
    hidden_map = r'''#include <assert.h>
#include <stdio.h>
#include "map.h"
int main(void) {
    map_int_t m; map_init(&m);
    char k[32];
    for (int i = 0; i < 40; i++) { snprintf(k, sizeof(k), "k%d", i); map_set(&m, k, i); }
    for (int i = 0; i < 40; i += 2) { snprintf(k, sizeof(k), "k%d", i); map_remove(&m, k); }
    for (int i = 1; i < 40; i += 2) { snprintf(k, sizeof(k), "k%d", i); assert(*map_get(&m, k) == i); }
    map_deinit(&m);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-rximap-heap-uaf",
            split="train",
            repo_slug="rxi/map",
            bug_class="heap_use_after_free",
            workspace_buggy={"map.c": map_c_bug, "map.h": map_h, "test_pub.c": test_map, "test_priv.c": hidden_map},
            gold_file="map.c",
            gold_content=map_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} map.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} map.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["map.h", "map.c", "test_pub.c"],
            edit_thinking="Unlink `*next = (*next)->next` BEFORE calling `free(node)` in `map_remove_` to eliminate the heap-use-after-free.",
        )
    )

    # 6. [Train] antirez/sds — heap-buffer-overflow in sdsrange (missing end >= len clamp)
    d, _, _ = ensure_oss_repo("antirez/sds")
    sds_c_gold = (d / "sds.c").read_text(encoding="utf-8")
    sds_h = (d / "sds.h").read_text(encoding="utf-8")
    sdsalloc_h = (d / "sdsalloc.h").read_text(encoding="utf-8")
    target = "        } else if (end >= (ssize_t)len) {\n            end = len-1;\n            newlen = (end-start)+1;\n        }"
    assert target in sds_c_gold
    sds_c_bug = sds_c_gold.replace(target, "        } /* BUG: missing clamp when end >= len causes memmove heap-buffer-overflow! */")
    test_sds = r'''#include <assert.h>
#include <string.h>
#include "sds.h"
int main(void) {
    sds s = sdsnew("Hello");
    sdsrange(s, 1, 500);
    assert(strcmp(s, "ello") == 0);
    sdsfree(s);
    return 0;
}
'''
    hidden_sds = r'''#include <assert.h>
#include <string.h>
#include "sds.h"
int main(void) {
    sds s = sdsnew("abcdef");
    sdsrange(s, 2, 10000);
    assert(strcmp(s, "cdef") == 0);
    sdsrange(s, -2, 50);
    assert(strcmp(s, "ef") == 0);
    sdsfree(s);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-sds-range-heap-bof",
            split="train",
            repo_slug="antirez/sds",
            bug_class="heap_buffer_overflow_read",
            workspace_buggy={"sds.c": sds_c_bug, "sds.h": sds_h, "sdsalloc.h": sdsalloc_h, "test_pub.c": test_sds, "test_priv.c": hidden_sds},
            gold_file="sds.c",
            gold_content=sds_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} sds.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} sds.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["sds.h", "sdsalloc.h", "test_pub.c"],
            edit_thinking="Restore the `end >= (ssize_t)len` upper clamp and `newlen` recomputation in `sdsrange` before `memmove`.",
        )
    )

    # 7. [Train] troydhanson/uthash — heap-buffer-overflow in utstring_reserve
    d, _, _ = ensure_oss_repo("troydhanson/uthash")
    uts_gold = (d / "src/utstring.h").read_text(encoding="utf-8")
    target = "  if (((s)->n - (s)->i) < (size_t)(amt)) {                 \\\n    char *utstring_tmp = (char*)realloc(                   \\\n      (s)->d, (s)->n + (amt));                             \\"
    assert target in uts_gold
    uts_bug = uts_gold.replace(
        "(s)->d, (s)->n + (amt));",
        "(s)->d, (s)->n); /* BUG: forgot + (amt) in realloc! */",
        1,
    )
    assert uts_bug != uts_gold
    test_uts = r'''#include <assert.h>
#include <string.h>
#include "utstring.h"
int main(void) {
    UT_string *s; utstring_new(s);
    for (int i = 0; i < 30; i++) utstring_printf(s, "chunk_%02d_", i);
    assert(utstring_len(s) == 270);
    utstring_free(s);
    return 0;
}
'''
    hidden_uts = r'''#include <assert.h>
#include <string.h>
#include "utstring.h"
int main(void) {
    UT_string *s; utstring_new(s);
    for (int i = 0; i < 64; i++) utstring_bincpy(s, "0123456789", 10);
    assert(utstring_len(s) == 640);
    assert(memcmp(utstring_body(s), "0123456789", 10) == 0);
    utstring_free(s);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-uthash-utstring-bof",
            split="train",
            repo_slug="troydhanson/uthash",
            bug_class="heap_buffer_overflow_write",
            workspace_buggy={"utstring.h": uts_bug, "test_pub.c": test_uts, "test_priv.c": hidden_uts},
            gold_file="utstring.h",
            gold_content=uts_gold,
            test_cmd=f"gcc {ASAN_FLAGS} test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["utstring.h", "test_pub.c"],
            edit_thinking="Fix `utstring_reserve` realloc size to `(s)->n + (amt)` so growing the string allocates sufficient heap memory.",
        )
    )

    # 8. [Train] sheredom/json.h — heap-buffer-overflow under-allocation in json_parse_ex
    d, _, _ = ensure_oss_repo("sheredom/json.h")
    sjson_gold = (d / "json.h").read_text(encoding="utf-8")
    target = "  total_size = state.dom_size + state.data_size;"
    assert target in sjson_gold
    sjson_bug = sjson_gold.replace(target, "  total_size = state.dom_size; /* BUG: omitted + state.data_size causing heap-buffer-overflow! */")
    test_sjson = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"
int main(void) {
    const char *src = "{\"greeting\":\"hello_world_from_asan\",\"nums\":[1,2,3]}";
    struct json_value_s *root = json_parse(src, strlen(src));
    assert(root != NULL && root->type == json_type_object);
    free(root);
    return 0;
}
'''
    hidden_sjson = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"
int main(void) {
    const char *src = "{\"a\":\"long_string_value_0123456789\",\"b\":{\"c\":\"nested_value\"}}";
    struct json_value_s *root = json_parse(src, strlen(src));
    assert(root != NULL && root->type == json_type_object);
    free(root);
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-sheredom-json-bof",
            split="train",
            repo_slug="sheredom/json.h",
            bug_class="heap_buffer_overflow_write",
            workspace_buggy={"json.h": sjson_bug, "test_pub.c": test_sjson, "test_priv.c": hidden_sjson},
            gold_file="json.h",
            gold_content=sjson_gold,
            test_cmd=f"gcc {ASAN_FLAGS} test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["test_pub.c"],
            edit_thinking="Restore `total_size = state.dom_size + state.data_size` in `json_parse_ex` so the arena covers both DOM nodes and string/number payload data.",
        )
    )

    # 9. [Train] jibsen/brieflz — heap-buffer-overflow in blz_depack match copy
    d, _, _ = ensure_oss_repo("jibsen/brieflz")
    depack_gold = (d / "src/depack.c").read_text(encoding="utf-8")
    blz_c = (d / "src/brieflz.c").read_text(encoding="utf-8")
    blz_h = (d / "include/brieflz.h").read_text(encoding="utf-8")
    # Also include brieflz_hashbucket.h / etc. needed by brieflz.c
    extra_blz = {p.name: p.read_text(encoding="utf-8") for p in (d / "src").glob("brieflz_*.h")}
    # Inject an exact off-by-one match length overflow in blz_depack (len = blz_getgamma(&bs) + 6 -> writes past dst buffer!)
    t_len = "unsigned long len = blz_getgamma(&bs) + 2;"
    assert t_len in depack_gold
    depack_bug = depack_gold.replace(t_len, "unsigned long len = blz_getgamma(&bs) + 6; /* BUG: over-copies match past depacked buffer! */", 1)
    test_blz = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "brieflz.h"
int main(void) {
    const char *msg = "brieflz_asan_test_brieflz_asan_test_brieflz_asan_test";
    unsigned long n = (unsigned long)strlen(msg);
    unsigned char *work = (unsigned char *)malloc(blz_workmem_size(n));
    unsigned char *packed = (unsigned char *)malloc(blz_max_packed_size(n));
    unsigned long psz = blz_pack(msg, packed, n, work);
    unsigned char *out = (unsigned char *)malloc(n);
    unsigned long dsz = blz_depack(packed, out, n);
    assert(dsz == n && memcmp(msg, out, n) == 0);
    free(work); free(packed); free(out);
    return 0;
}
'''
    hidden_blz = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "brieflz.h"
int main(void) {
    const char *msg = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAbbbbbbbbbbbbbbbbAAAA";
    unsigned long n = (unsigned long)strlen(msg);
    unsigned char *work = (unsigned char *)malloc(blz_workmem_size(n));
    unsigned char *packed = (unsigned char *)malloc(blz_max_packed_size(n));
    unsigned long psz = blz_pack(msg, packed, n, work);
    unsigned char *out = (unsigned char *)malloc(n);
    unsigned long dsz = blz_depack(packed, out, n);
    assert(dsz == n && memcmp(msg, out, n) == 0);
    free(work); free(packed); free(out);
    return 0;
}
'''
    ws_blz = {"depack.c": depack_bug, "brieflz.c": blz_c, "brieflz.h": blz_h, "test_pub.c": test_blz, "test_priv.c": hidden_blz, **extra_blz}
    train.append(
        _make_asan_task(
            task_id="fs4-t3-brieflz-depack-bof",
            split="train",
            repo_slug="jibsen/brieflz",
            bug_class="heap_buffer_overflow_write",
            workspace_buggy=ws_blz,
            gold_file="depack.c",
            gold_content=depack_gold,
            test_cmd=f"gcc {ASAN_FLAGS} -I. depack.c brieflz.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} -I. depack.c brieflz.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["brieflz.h", "depack.c", "test_pub.c"],
            edit_thinking="Fix match length bias in blz_depack from `blz_getgamma(&bs) + 6` back to `+ 2` so match copies stay within the exact depacked output buffer.",
        )
    )

    # 10. [Train] cesanta/mjson — stack-buffer-overflow off-by-one NUL write in mjson_get_hex
    d, _, _ = ensure_oss_repo("cesanta/mjson")
    mj_c_gold = (d / "src/mjson.c").read_text(encoding="utf-8")
    mj_h = (d / "src/mjson.h").read_text(encoding="utf-8")
    target = "  if (j < n) to[j] = '\\0';"
    assert target in mj_c_gold
    mj_c_bug = mj_c_gold.replace(target, "  to[j] = '\\0'; /* BUG: writes NUL at to[n] when j == n -> stack-buffer-overflow! */", 1)
    test_mj = r'''#include <assert.h>
#include <string.h>
#include "mjson.h"
int main(void) {
    const char *js = "{\"h\":\"deadbeef\"}";
    char out[4];
    int got = mjson_get_hex(js, (int)strlen(js), "$.h", out, sizeof(out));
    assert(got == 4 && (unsigned char)out[0] == 0xde && (unsigned char)out[3] == 0xef);
    return 0;
}
'''
    hidden_mj = r'''#include <assert.h>
#include <string.h>
#include "mjson.h"
int main(void) {
    const char *js = "{\"h\":\"010203040506\"}";
    char out[6];
    int got = mjson_get_hex(js, (int)strlen(js), "$.h", out, sizeof(out));
    assert(got == 6 && (unsigned char)out[0] == 1 && (unsigned char)out[5] == 6);
    char out2[8];
    int got2 = mjson_get_hex(js, (int)strlen(js), "$.h", out2, sizeof(out2));
    assert(got2 == 6 && out2[6] == '\0');
    return 0;
}
'''
    train.append(
        _make_asan_task(
            task_id="fs4-t3-mjson-hex-stack-bof",
            split="train",
            repo_slug="cesanta/mjson",
            bug_class="stack_buffer_overflow",
            workspace_buggy={"mjson.c": mj_c_bug, "mjson.h": mj_h, "test_pub.c": test_mj, "test_priv.c": hidden_mj},
            gold_file="mjson.c",
            gold_content=mj_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} mjson.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} mjson.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["mjson.h", "test_pub.c"],
            edit_thinking="Guard the trailing NUL write in `mjson_get_hex` with `if (j < n) to[j] = '\\0';` so exact-fit buffers never overflow.",
        )
    )

    # 11. [DEV] rxi/ini — LeakSanitizer memory leak in ini_free
    d, _, _ = ensure_oss_repo("rxi/ini")
    rini_c_gold = (d / "src/ini.c").read_text(encoding="utf-8")
    rini_h = (d / "src/ini.h").read_text(encoding="utf-8")
    target = "void ini_free(ini_t *ini) {\n  free(ini->data);\n  free(ini);\n}"
    assert target in rini_c_gold
    rini_c_bug = rini_c_gold.replace(
        target,
        "void ini_free(ini_t *ini) {\n  /* BUG: leaks ini->data buffer! */\n  free(ini);\n}",
    )
    test_rini = r'''#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "ini.h"
int main(void) {
    FILE *f = fopen("/tmp/rxi_pub.ini", "wb");
    fputs("[db]\nhost = 127.0.0.1\nport = 5432\n", f);
    fclose(f);
    ini_t *cfg = ini_load("/tmp/rxi_pub.ini");
    assert(cfg != NULL);
    assert(strcmp(ini_get(cfg, "db", "port"), "5432") == 0);
    ini_free(cfg);
    return 0;
}
'''
    hidden_rini = r'''#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "ini.h"
int main(void) {
    FILE *f = fopen("/tmp/rxi_priv.ini", "wb");
    fputs("[app]\nname = frontier\n[net]\ntimeout = 30\n", f);
    fclose(f);
    for (int i = 0; i < 5; i++) {
        ini_t *cfg = ini_load("/tmp/rxi_priv.ini");
        assert(cfg && strcmp(ini_get(cfg, "app", "name"), "frontier") == 0);
        ini_free(cfg);
    }
    return 0;
}
'''
    dev.append(
        _make_asan_task(
            task_id="fs4-t3-dev-rxiini-lsan-leak",
            split="dev",
            repo_slug="rxi/ini",
            bug_class="memory_leak_lsan",
            workspace_buggy={"ini.c": rini_c_bug, "ini.h": rini_h, "test_pub.c": test_rini, "test_priv.c": hidden_rini},
            gold_file="ini.c",
            gold_content=rini_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} ini.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} ini.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["ini.h", "ini.c", "test_pub.c"],
            edit_thinking="Free `ini->data` before `free(ini)` inside `ini_free` to eliminate the LeakSanitizer leak.",
        )
    )

    # 12. [DEV] h2o/picohttpparser — heap-buffer-overflow out-of-bounds read in parse_response
    d, _, _ = ensure_oss_repo("h2o/picohttpparser")
    phr_c_gold = (d / "picohttpparser.c").read_text(encoding="utf-8")
    phr_h = (d / "picohttpparser.h").read_text(encoding="utf-8")
    target = "    /* parse status code, we want at least [:digit:][:digit:][:digit:]<other char> to try to parse */\n    if (buf_end - buf < 4) {"
    assert target in phr_c_gold
    phr_c_bug = phr_c_gold.replace(
        target,
        "    /* BUG: omitted buf_end - buf < 4 check causes heap-buffer-overflow read on truncated HTTP response! */\n    if (0) {",
    )
    test_phr = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "picohttpparser.h"
int main(void) {
    const char *raw = "HTTP/1.1 2";
    size_t n = strlen(raw);
    char *buf = (char *)malloc(n);
    memcpy(buf, raw, n);
    int minor = 0, status = 0; const char *msg = NULL; size_t msg_len = 0, nh = 8;
    struct phr_header hdrs[8];
    int r = phr_parse_response(buf, n, &minor, &status, &msg, &msg_len, hdrs, &nh, 0);
    assert(r == -2);
    free(buf);
    return 0;
}
'''
    hidden_phr = r'''#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "picohttpparser.h"
int main(void) {
    const char *truncs[] = {"HTTP/1.1 2", "HTTP/1.1 20", "HTTP/1.0 404"};
    for (int i = 0; i < 3; i++) {
        size_t n = strlen(truncs[i]);
        char *buf = (char *)malloc(n);
        memcpy(buf, truncs[i], n);
        int minor = 0, status = 0; const char *msg = NULL; size_t msg_len = 0, nh = 8;
        struct phr_header hdrs[8];
        assert(phr_parse_response(buf, n, &minor, &status, &msg, &msg_len, hdrs, &nh, 0) == -2);
        free(buf);
    }
    const char *ok = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
    int minor = 0, status = 0; const char *msg = NULL; size_t msg_len = 0, nh = 8;
    struct phr_header hdrs[8];
    assert(phr_parse_response(ok, strlen(ok), &minor, &status, &msg, &msg_len, hdrs, &nh, 0) > 0 && status == 200);
    return 0;
}
'''
    dev.append(
        _make_asan_task(
            task_id="fs4-t3-dev-picohttp-heap-oob",
            split="dev",
            repo_slug="h2o/picohttpparser",
            bug_class="heap_buffer_overflow_read",
            workspace_buggy={"picohttpparser.c": phr_c_bug, "picohttpparser.h": phr_h, "test_pub.c": test_phr, "test_priv.c": hidden_phr},
            gold_file="picohttpparser.c",
            gold_content=phr_c_gold,
            test_cmd=f"gcc {ASAN_FLAGS} picohttpparser.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} picohttpparser.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["picohttpparser.h", "test_pub.c"],
            edit_thinking="Restore `if (buf_end - buf < 4)` in `parse_response` before reading the 3-digit HTTP status code so truncated heap buffers return -2 cleanly.",
        )
    )

    # 13. [DEV] mpaland/printf — UBSan signed-integer-overflow on INT_MIN in _vsnprintf
    d, _, _ = ensure_oss_repo("mpaland/printf")
    pr_c_gold = (d / "printf.c").read_text(encoding="utf-8")
    pr_h = (d / "printf.h").read_text(encoding="utf-8")
    t_w = "width = 0U - (unsigned int)w;"
    assert t_w in pr_c_gold
    pr_c_gold_fixed = pr_c_gold
    pr_c_bug = pr_c_gold.replace(t_w, "width = (unsigned int)(0 - w); /* BUG: signed overflow UB when w == INT_MIN! */", 1)
    test_pr = r'''#include <assert.h>
#include <limits.h>
#include <string.h>
#include "printf.h"
void _putchar(char c) { (void)c; }
int main(void) {
    char buf[64];
    /* Passing INT_MIN as dynamic width triggers signed negation UB unless cast to unsigned first */
    snprintf_(buf, sizeof(buf), "%*d", INT_MIN, 7);
    assert(buf[0] == '7');
    return 0;
}
'''
    hidden_pr = r'''#include <assert.h>
#include <limits.h>
#include <string.h>
#include "printf.h"
void _putchar(char c) { (void)c; }
int main(void) {
    char buf[64];
    snprintf_(buf, sizeof(buf), "%*d", INT_MIN, 42);
    assert(buf[0] == '4' && buf[1] == '2');
    snprintf_(buf, sizeof(buf), "%d|%d", INT_MIN, INT_MAX);
    assert(strcmp(buf, "-2147483648|2147483647") == 0);
    return 0;
}
'''
    dev.append(
        _make_asan_task(
            task_id="fs4-t3-dev-mpaland-printf-ubsan",
            split="dev",
            repo_slug="mpaland/printf",
            bug_class="ubsan_signed_integer_overflow",
            workspace_buggy={"printf.c": pr_c_bug, "printf.h": pr_h, "test_pub.c": test_pr, "test_priv.c": hidden_pr},
            gold_file="printf.c",
            gold_content=pr_c_gold_fixed,
            test_cmd=f"gcc {ASAN_FLAGS} -fno-sanitize-recover=all printf.c test_pub.c -o /tmp/t && /tmp/t",
            hidden_test_cmd=f"gcc {ASAN_FLAGS} -fno-sanitize-recover=all printf.c test_priv.c -o /tmp/t2 && /tmp/t2",
            read_files=["printf.h", "test_pub.c"],
            edit_thinking="Fix signed integer overflow UB on `INT_MIN` in `printf.c` by converting `value` to `unsigned int` before negating (`0U - (unsigned int)value`).",
        )
    )

    return train, dev
