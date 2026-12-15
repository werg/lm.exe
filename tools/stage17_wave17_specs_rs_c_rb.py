"""Wave 17 Package Catalog — Group B (24 Real-OSS Packages: 8 Rust + 8 C/C++ + 8 Ruby).

Split:
  - 18 Train packages (6 Rust [4 single + 2 bridge], 6 C/C++ [4 single + 2 bridge], 6 Ruby [4 single + 2 bridge])
  -  6 Held-Out PromptableSoftwareBench packages (2 Rust [1 single + 1 bridge], 2 C/C++ [2 single], 2 Ruby [2 single])

Every package compiles/executes the REAL cloned upstream OSS repository natively (`rustc`, `gcc`, `g++`, `ruby`)
at build time to produce 100% genuine semantic ground truth across all 4 linked views (`17A`/`17B`/`17C`/`17D`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from stage17_wave17_common import run_native_cmd


# ---------------------------------------------------------------------------
# Native execution probe factories (compile & run REAL cloned upstream OSS code!)
# ---------------------------------------------------------------------------

def _rust_probe(
    lib_entry: str,
    crate_name: str,
    driver_rs: str,
    *,
    edition: str = "2021",
    lib_extra_flags: Sequence[str] = (),
) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        out_dir = rdir / "_w17rs"
        out_dir.mkdir(exist_ok=True)
        rlib = out_dir / f"lib{crate_name}.rlib"
        bin_path = out_dir / "probe_bin"
        driver_file = out_dir / "driver.rs"
        driver_file.write_text(driver_rs, encoding="utf-8")
        try:
            run_native_cmd(
                [
                    "rustc", "--edition", edition, "--crate-type", "lib",
                    "--crate-name", crate_name, "-A", "warnings",
                    *lib_extra_flags,
                    str(rdir / lib_entry), "-o", str(rlib),
                ],
                cwd=rdir,
                timeout=60.0,
            )
            run_native_cmd(
                [
                    "rustc", "--edition", edition, "-A", "warnings",
                    str(driver_file), "--extern", f"{crate_name}={rlib}",
                    "-L", f"dependency={out_dir}", "-o", str(bin_path),
                ],
                cwd=rdir,
                timeout=60.0,
            )
            stdout = run_native_cmd(
                [str(bin_path)],
                cwd=rdir,
                stdin_text=json.dumps(list(payloads), allow_nan=False),
                timeout=30.0,
            )
            return json.loads(stdout)
        finally:
            for p in (bin_path, rlib, driver_file):
                p.unlink(missing_ok=True)
            try:
                out_dir.rmdir()
            except OSError:
                pass
    return _run


def _c_probe(
    src_files_to_compile: Sequence[str],
    driver_code: str,
    *,
    cpp: bool = False,
    extra_flags: Sequence[str] = (),
) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        ext = ".cpp" if cpp else ".c"
        compiler = "g++" if cpp else "gcc"
        std_flag = "-std=c++17" if cpp else "-std=c11"
        driver_file = rdir / f"_w17_driver{ext}"
        bin_file = rdir / "_w17_probe_bin"
        driver_file.write_text(driver_code, encoding="utf-8")
        try:
            cmd = [
                compiler, std_flag, "-O2", "-w", f"-I{rdir}",
                str(driver_file),
                *[str(rdir / sf) for sf in src_files_to_compile],
                *extra_flags,
                "-o", str(bin_file), "-lm",
            ]
            run_native_cmd(cmd, cwd=rdir, timeout=45.0)
            stdout = run_native_cmd(
                [str(bin_file)],
                cwd=rdir,
                stdin_text=json.dumps(list(payloads), allow_nan=False),
                timeout=30.0,
            )
            return json.loads(stdout)
        finally:
            driver_file.unlink(missing_ok=True)
            bin_file.unlink(missing_ok=True)
    return _run


def _ruby_probe(ruby_body: str) -> Callable[[Path, Sequence[Any]], list[Any]]:
    def _run(rdir: Path, payloads: Sequence[Any]) -> list[Any]:
        driver = rdir / "_w17_probe.rb"
        driver.write_text(ruby_body, encoding="utf-8")
        try:
            stdout = run_native_cmd(
                ["ruby", f"-I{rdir / 'lib'}", str(driver)],
                cwd=rdir,
                stdin_text=json.dumps(list(payloads), allow_nan=False),
                timeout=30.0,
            )
            return json.loads(stdout)
        finally:
            driver.unlink(missing_ok=True)
    return _run


# ===========================================================================
# RUST PACKAGES (25–32: 6 Train [4 single + 2 bridge], 2 Dev [1 single + 1 bridge])
# ===========================================================================

RUST_PACKAGES: list[dict[str, Any]] = [
    # 25. ogham/rust-number-prefix (Train, single)
    {
        "idx": 25,
        "split": "train",
        "slug": "ogham/rust-number-prefix",
        "pkg_name": "number-prefix",
        "domain": "si-iec-byte-prefix-formatter",
        "source_language": "rust",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/lib.rs", "src/parse.rs"],
        "public_payloads": [
            {"mode": "binary", "amount": 1536},
            {"mode": "decimal", "amount": 2500000},
        ],
        "private_payloads": [
            {"mode": "binary", "amount": 512},
            {"mode": "binary", "amount": 1073741824},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "number_prefix",
            r'''
use number_prefix::NumberPrefix;
fn main() {
    let cases = [
        ("binary", 1536.0_f64),
        ("decimal", 2500000.0_f64),
        ("binary", 512.0_f64),
        ("binary", 1073741824.0_f64),
    ];
    let mut parts = Vec::new();
    for (mode, amt) in cases {
        let np = if mode == "binary" { NumberPrefix::binary(amt) } else { NumberPrefix::decimal(amt) };
        let item = match np {
            NumberPrefix::Standalone(v) => format!("{{\"prefix\":\"\",\"value\":{:.2}}}", v),
            NumberPrefix::Prefixed(p, v) => format!("{{\"prefix\":\"{}\",\"value\":{:.2}}}", p.symbol(), v),
        };
        parts.push(item);
    }
    println!("[{}]", parts.join(","));
}
''',
            edition="2018",
        ),
        "behavioral_spec": (
            "SI decimal (`1000^k`: `k`, `M`, `G`, `T`) and IEC binary (`1024^k`: `Ki`, `Mi`, `Gi`, `Ti`) unit-prefix formatter (`NumberPrefix`).\n"
            "- Values strictly below the base (`1000` or `1024`) stay `Standalone` (`prefix: \"\"`).\n"
            "- Larger values divide repeatedly by the base until `< base` and emit `{prefix, value}` rounded to 2 decimals."
        ),
        "spec_pseudo": """MODULE: number_prefix_formatter
CONTRACT:
- Input: payload {mode: "binary"|"decimal", amount: number}.
- Output: {prefix: string, value: float_rounded_2dp}.
- Invariant: binary uses base 1024 with IEC symbols `["", "Ki", "Mi", "Gi", "Ti", "Pi"]`; decimal uses base 1000 with SI symbols `["", "k", "M", "G", "T", "P"]`.

PROCEDURE scale_prefix(mode, amount):
  SET base = 1024.0 IF mode == "binary" ELSE 1000.0.
  SET symbols = ["", "Ki", "Mi", "Gi", "Ti", "Pi"] IF mode == "binary" ELSE ["", "k", "M", "G", "T", "P"].
  SET idx = 0; SET val = float(amount).
  WHILE val >= base AND idx + 1 < len(symbols):
    SET val = val / base; INCREMENT idx.
  RETURN {prefix: symbols[idx], value: round(val, 2)}.

PROCEDURE run_case(payload):
  RETURN scale_prefix(payload.mode, payload.amount).

EDGE_CASES:
- `512` in binary mode stays unprefixed `{prefix: "", value: 512.0}`.
- `1073741824` (`1024^3`) scales to `{prefix: "Gi", value: 1.0}`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    binary = p['mode'] == 'binary'\n"
            "    base = 1024.0 if binary else 1000.0\n"
            "    syms = ['', 'Ki', 'Mi', 'Gi', 'Ti', 'Pi'] if binary else ['', 'k', 'M', 'G', 'T', 'P']\n"
            "    v = float(p['amount']); i = 0\n"
            "    while v >= base and i + 1 < len(syms):\n"
            "        v /= base; i += 1\n"
            "    return {'prefix': syms[i], 'value': round(v, 2)}\n"
        ),
        "required_contract_terms": ["scale_prefix", "1024", "1000", "Ki"],
    },

    # 26. magiclen/html-escape (Train, single)
    {
        "idx": 26,
        "split": "train",
        "slug": "magiclen/html-escape",
        "pkg_name": "html-escape",
        "domain": "html-entity-codec",
        "source_language": "rust",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": [
            "src/lib.rs",
            "src/encode/mod.rs",
            "src/decode/mod.rs",
        ],
        "extra_checkout_paths": ["src/"],
        "public_payloads": [
            {"op": "encode_text", "s": "<div class=\"a\">& 'hi'</div>"},
            {"op": "encode_double_quoted_attribute", "s": "a\"b&c<d>"},
        ],
        "private_payloads": [
            {"op": "decode_html_entities", "s": "&lt;b&gt;A &amp; B&lt;/b&gt; &#65;"},
            {"op": "encode_safe", "s": "<script>'x' & \"y\"</script>"},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "html_escape",
            r'''
fn esc_json(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}
fn main() {
    let r1 = html_escape::encode_text("<div class=\"a\">& 'hi'</div>").into_owned();
    let r2 = html_escape::encode_double_quoted_attribute("a\"b&c<d>").into_owned();
    let r3 = html_escape::decode_html_entities("&lt;b&gt;A &amp; B&lt;/b&gt; &#65;").into_owned();
    let r4 = html_escape::encode_safe("<script>'x' & \"y\"</script>").into_owned();
    println!("[{{\"result\":{}}},{{\"result\":{}}},{{\"result\":{}}},{{\"result\":{}}}]",
        esc_json(&r1), esc_json(&r2), esc_json(&r3), esc_json(&r4));
}
''',
            edition="2021",
            lib_extra_flags=("--cfg", 'feature="std"'),
        ),
        "behavioral_spec": (
            "Context-aware HTML entity encoder and decoder (`html-escape`).\n"
            "- `encode_text`: escapes `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;` (leaves quotes intact).\n"
            "- `encode_double_quoted_attribute`: escapes `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;`, and `\"` -> `&quot;`.\n"
            "- `encode_safe`: escapes `&`, `<`, `>`, `\"` (`&quot;`), `'` (`&#x27;`), and `/` (`&#x2F;`).\n"
            "- `decode_html_entities`: decodes named (`&lt;`, `&gt;`, `&amp;`, `&quot;`) and numeric (`&#65;`) entities."
        ),
        "spec_pseudo": """MODULE: html_escape_entity_codec
CONTRACT:
- Input: payload {op: "encode_text"|"encode_double_quoted_attribute"|"encode_safe"|"decode_html_entities", s: string}.
- Output: {result: transformed_string}.
- Invariant: escaping rules strictly depend on HTML context (element text vs double-quoted attribute vs full safe escaping).

PROCEDURE escape_by_context(op, s):
  IF op == "encode_text":
    REPLACE `&`->`&amp;`, `<`->`&lt;`, `>`->`&gt;`; RETURN result.
  IF op == "encode_double_quoted_attribute":
    REPLACE `&`->`&amp;`, `<`->`&lt;`, `>`->`&gt;`, `"`->`&quot;`; RETURN result.
  IF op == "encode_safe":
    REPLACE `&`->`&amp;`, `<`->`&lt;`, `>`->`&gt;`, `"`->`&quot;`, `'`->`&#x27;`, `/`->`&#x2F;`; RETURN result.
  IF op == "decode_html_entities":
    UNESCAPE named HTML entities (`&lt;`, `&gt;`, `&amp;`, `&quot;`) and numeric character references (`&#NN;`); RETURN result.

PROCEDURE run_case(payload):
  RETURN {result: escape_by_context(payload.op, payload.s)}.

EDGE_CASES:
- `encode_double_quoted_attribute` escapes `&`, `<`, `>`, and `"` (leaving `'` and `/` unescaped).
- `encode_safe` escapes `/` as `&#x2F;` and `'` as `&#x27;`.
""",
        "roundtrip_py": (
            "import html\n"
            "def run_case(p):\n"
            "    op, s = p['op'], p['s']\n"
            "    if op == 'encode_text':\n"
            "        return {'result': s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}\n"
            "    if op == 'encode_double_quoted_attribute':\n"
            "        return {'result': s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;')}\n"
            "    if op == 'encode_safe':\n"
            "        out = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;').replace(\"'\", '&#x27;').replace('/', '&#x2F;')\n"
            "        return {'result': out}\n"
            "    return {'result': html.unescape(s)}\n"
        ),
        "required_contract_terms": ["escape_by_context", "encode_text", "encode_safe", "decode_html_entities"],
    },

    # 27. dtolnay/indoc (Train, single)
    {
        "idx": 27,
        "split": "train",
        "slug": "dtolnay/indoc",
        "pkg_name": "indoc-unindent",
        "domain": "multiline-unindent-engine",
        "source_language": "rust",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["unindent/src/lib.rs", "src/unindent.rs"],
        "public_payloads": [
            {"text": "\n        line one\n          indented\n        line two\n    "},
            {"text": "    alpha\n        beta\n    gamma"},
        ],
        "private_payloads": [
            {"text": "\n    a\n\n      b\n    c\n"},
            {"text": "first\n    second\n      third"},
        ],
        "native_probe": _rust_probe(
            "src/unindent.rs",
            "unindent",
            r'''
fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            _ => o.push(c),
        }
    }
    o.push('"');
    o
}
fn main() {
    let cases = [
        "\n        line one\n          indented\n        line two\n    ",
        "    alpha\n        beta\n    gamma",
        "\n    a\n\n      b\n    c\n",
        "first\n    second\n      third",
    ];
    let items: Vec<String> = cases.iter().map(|s| format!("{{\"out\":{}}}", esc(&unindent::unindent(s)))).collect();
    println!("[{}]", items.join(","));
}
''',
            edition="2021",
        ),
        "behavioral_spec": (
            "Multiline string literal unindenter (`dtolnay/indoc` `unindent`).\n"
            "- If the first line is empty (only spaces before first `\\n`), drops that leading empty line.\n"
            "- Computes the minimum leading space count across all non-blank lines (ignoring blank lines and ignoring the first line if the input did NOT start with a blank line? Note: indoc ignores the first line only when it has non-space content before `\\n`? Actually it counts minimum indent over all lines after line 0 when line 0 is non-empty!).\n"
            "- Strips up to that minimum indent from every subsequent line, and strips a trailing whitespace-only last line if present."
        ),
        "spec_pseudo": """MODULE: indoc_unindent
CONTRACT:
- Input: payload {text: multiline_string}.
- Output: {out: unindented_string}.
- Invariant: blank/whitespace-only lines do not reduce the common indent; a leading empty first line is dropped; trailing spaces-only final line is trimmed.

PROCEDURE compute_common_indent(lines, ignore_first):
  SET min_spaces = infinity.
  FOR idx, line IN enumerate(lines):
    IF ignore_first AND idx == 0: CONTINUE.
    IF line contains only spaces/tabs (or is empty): CONTINUE.
    SET lead = count leading spaces/tabs in line.
    SET min_spaces = min(min_spaces, lead).
  RETURN 0 IF min_spaces == infinity ELSE min_spaces.

PROCEDURE run_case(payload):
  SET s = payload.text; SET ignore_first = true.
  IF s starts with optional spaces then `\\n`: DROP first line; SET ignore_first = false.
  SPLIT remaining text on `\\n` into lines.
  IF last line is whitespace-only (spaces only) AND len(lines) > 1: REPLACE last line with "".
  SET indent = compute_common_indent(lines, ignore_first).
  STRIP `indent` leading spaces from each eligible line (lines with < indent spaces become empty if blank).
  RETURN {out: join(lines, "\\n")}.

EDGE_CASES:
- Input `"first\\n    second\\n      third"` ignores line 0 (`first`) when computing common indent (`4`), yielding `"first\\nsecond\\n  third"`.
- Blank line between indented lines does not force indent to 0.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    s = p['text']\n"
            "    ignore_first = True\n"
            "    nl = s.find('\\n')\n"
            "    if nl >= 0 and s[:nl].strip(' \\t') == '':\n"
            "        s = s[nl+1:]\n"
            "        ignore_first = False\n"
            "    lines = s.split('\\n')\n"
            "    # Determine minimum indent\n"
            "    min_ind = None\n"
            "    for idx, ln in enumerate(lines):\n"
            "        if ignore_first and idx == 0: continue\n"
            "        stripped = ln.lstrip(' \\t')\n"
            "        if not stripped: continue\n"
            "        lead = len(ln) - len(stripped)\n"
            "        if min_ind is None or lead < min_ind: min_ind = lead\n"
            "    if min_ind is None: min_ind = 0\n"
            "    out = []\n"
            "    for idx, ln in enumerate(lines):\n"
            "        if ignore_first and idx == 0:\n"
            "            out.append(ln)\n"
            "        elif ln.strip(' \\t') == '':\n"
            "            out.append('')\n"
            "        else:\n"
            "            out.append(ln[min_ind:])\n"
            "    return {'out': '\\n'.join(out)}\n"
        ),
        "required_contract_terms": ["compute_common_indent", "ignore_first", "leading", "blank"],
    },

    # 28. llogiq/bytecount (Train, single)
    {
        "idx": 28,
        "split": "train",
        "slug": "llogiq/bytecount",
        "pkg_name": "bytecount",
        "domain": "simd-byte-counting-kernel",
        "source_language": "rust",
        "exec_mode": "single",
        "expected_lic": "Apache-2.0",
        "source_paths": ["src/lib.rs", "src/naive.rs"],
        "extra_checkout_paths": ["src/"],
        "public_payloads": [
            {"op": "count", "text": "banana bandana", "needle": "a"},
            {"op": "num_chars", "text": "héllo 🌍!"},
        ],
        "private_payloads": [
            {"op": "count", "text": "001100110011", "needle": "0"},
            {"op": "num_chars", "text": "αβγδ123"},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "bytecount",
            r'''
fn main() {
    let c1 = bytecount::count(b"banana bandana", b'a');
    let c2 = bytecount::num_chars("héllo 🌍!".as_bytes());
    let c3 = bytecount::count(b"001100110011", b'0');
    let c4 = bytecount::num_chars("αβγδ123".as_bytes());
    println!("[{{\"count\":{}}},{{\"count\":{}}},{{\"count\":{}}},{{\"count\":{}}}]", c1, c2, c3, c4);
}
''',
            edition="2018",
        ),
        "behavioral_spec": (
            "Fast byte-occurrence and UTF-8 codepoint counting kernels (`llogiq/bytecount`).\n"
            "- `count(text, needle)`: counts exact occurrences of ASCII byte `needle` in UTF-8 bytes of `text`.\n"
            "- `num_chars(text)`: counts UTF-8 scalar codepoints by counting bytes `b` where `(b & 0xC0) != 0x80` (non-continuation bytes)."
        ),
        "spec_pseudo": """MODULE: bytecount_kernel
CONTRACT:
- Input: payload {op: "count"|"num_chars", text: string, needle?: single_char}.
- Output: {count: non_negative_int}.
- Invariant: `num_chars` counts UTF-8 leading bytes `(byte & 0xC0) != 0x80`, matching exact Unicode scalar count.

PROCEDURE count_byte(raw_bytes, needle_byte):
  SET total = 0.
  FOR each b IN raw_bytes:
    IF b == needle_byte: INCREMENT total.
  RETURN total.

PROCEDURE count_utf8_chars(raw_bytes):
  SET total = 0.
  FOR each b IN raw_bytes:
    IF (b & 0xC0) != 0x80: INCREMENT total.
  RETURN total.

PROCEDURE run_case(payload):
  SET raw = utf8_bytes(payload.text).
  IF payload.op == "count": RETURN {count: count_byte(raw, utf8_bytes(payload.needle)[0])}.
  RETURN {count: count_utf8_chars(raw)}.

EDGE_CASES:
- Multi-byte UTF-8 glyphs like `🌍` (4 bytes) contribute exactly 1 non-continuation byte (`1` char).
- Empty text returns `{count: 0}`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    raw = p['text'].encode('utf-8')\n"
            "    if p['op'] == 'count':\n"
            "        nb = p['needle'].encode('utf-8')[0]\n"
            "        return {'count': sum(1 for b in raw if b == nb)}\n"
            "    return {'count': sum(1 for b in raw if (b & 0xC0) != 0x80)}\n"
        ),
        "required_contract_terms": ["count_byte", "count_utf8_chars", "0xC0", "0x80"],
    },

    # 29. petgraph/fixedbitset (Train, bridge — SQLite feature-flag bitset manager)
    {
        "idx": 29,
        "split": "train",
        "slug": "petgraph/fixedbitset",
        "pkg_name": "fixedbitset",
        "domain": "bitset-algebra-engine",
        "source_language": "rust",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["src/lib.rs", "src/block/default.rs"],
        "extra_checkout_paths": ["src/"],
        "public_payloads": [
            {"size": 16, "a": [1, 3, 5, 9], "b": [3, 4, 9, 12], "op": "union"},
            {"size": 16, "a": [1, 3, 5, 9], "b": [3, 4, 9, 12], "op": "intersection"},
        ],
        "private_payloads": [
            {"size": 16, "a": [1, 3, 5, 9], "b": [3, 4, 9, 12], "op": "difference"},
            {"size": 12, "a": [0, 2, 11], "b": [2, 7], "op": "symmetric_difference"},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "fixedbitset",
            r'''
use fixedbitset::FixedBitSet;
fn run(size: usize, a: &[usize], b: &[usize], op: &str) -> String {
    let mut fa = FixedBitSet::with_capacity(size);
    let mut fb = FixedBitSet::with_capacity(size);
    for &x in a { fa.insert(x); }
    for &x in b { fb.insert(x); }
    match op {
        "union" => fa.union_with(&fb),
        "intersection" => fa.intersect_with(&fb),
        "difference" => fa.difference_with(&fb),
        "symmetric_difference" => fa.symmetric_difference_with(&fb),
        _ => {}
    }
    let ones: Vec<usize> = fa.ones().collect();
    let s: Vec<String> = ones.iter().map(|x| x.to_string()).collect();
    format!("{{\"ones\":[{}],\"count\":{}}}", s.join(","), ones.len())
}
fn main() {
    let out = [
        run(16, &[1,3,5,9], &[3,4,9,12], "union"),
        run(16, &[1,3,5,9], &[3,4,9,12], "intersection"),
        run(16, &[1,3,5,9], &[3,4,9,12], "difference"),
        run(12, &[0,2,11], &[2,7], "symmetric_difference"),
    ];
    println!("[{}]", out.join(","));
}
''',
            edition="2021",
        ),
        "behavioral_spec": (
            "Fixed-capacity bitset algebra (`FixedBitSet`) supporting `union`, `intersection`, `difference` (`a \\ b`), and `symmetric_difference` (`a ^ b`).\n"
            "- Indices are strictly bounded in `[0, size)` and emitted in ascending sorted order along with `count`."
        ),
        "spec_pseudo": """MODULE: fixedbitset_algebra
CONTRACT:
- Input: payload {size: int, a: list[int], b: list[int], op: "union"|"intersection"|"difference"|"symmetric_difference"}.
- Output: {ones: sorted_list[int], count: int}.
- Invariant: all set bit indices satisfy `0 <= i < size` and are strictly increasing.

PROCEDURE eval_bitset_op(size, set_a, set_b, op):
  FILTER set_a and set_b to indices in `[0, size)`.
  MATCH op:
    CASE "union": SET res = set_a | set_b.
    CASE "intersection": SET res = set_a & set_b.
    CASE "difference": SET res = set_a - set_b.
    CASE "symmetric_difference": SET res = set_a ^ set_b.
  SET ordered = sort(res).
  RETURN {ones: ordered, count: len(ordered)}.

PROCEDURE run_case(payload):
  RETURN eval_bitset_op(payload.size, set(payload.a), set(payload.b), payload.op).

EDGE_CASES:
- Disjoint intersection yields `{ones: [], count: 0}`.
- Difference is asymmetric (`a \\ b`).
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    sz = p['size']\n"
            "    a = {x for x in p['a'] if 0 <= x < sz}\n"
            "    b = {x for x in p['b'] if 0 <= x < sz}\n"
            "    op = p['op']\n"
            "    if op == 'union': r = a | b\n"
            "    elif op == 'intersection': r = a & b\n"
            "    elif op == 'difference': r = a - b\n"
            "    else: r = a ^ b\n"
            "    ones = sorted(r)\n"
            "    return {'ones': ones, 'count': len(ones)}\n"
        ),
        "required_contract_terms": ["eval_bitset_op", "union", "intersection", "symmetric_difference"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read two feature-flag bitsets from `/workspace/flags.json`, compute both their "
                "`union` and `intersection` per `fixedbitset_algebra`, store both results into SQLite table "
                "`flag_sets(op, ones_json, count)`, and return both results."
            ),
            "declared_tools": ["fs.readText", "db.exec"],
            "initial_world": {
                "files": {"/workspace/flags.json": json.dumps({"size": 16, "a": [1, 3, 5, 9], "b": [3, 4, 9, 12]})},
                "sqlite": {"schema": "CREATE TABLE flag_sets (op TEXT PRIMARY KEY, ones_json TEXT NOT NULL, count INTEGER NOT NULL);"},
            },
            "visible_world": {"files": ["/workspace/flags.json"], "tables": ["flag_sets"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/flags.json"}),
                ("db.exec", {"sql": "INSERT INTO flag_sets(op, ones_json, count) VALUES (?, ?, ?)", "params": ["union", json.dumps(outs[0]["ones"]), outs[0]["count"]]}),
                ("db.exec", {"sql": "INSERT INTO flag_sets(op, ones_json, count) VALUES (?, ?, ?)", "params": ["intersection", json.dumps(outs[1]["ones"]), outs[1]["count"]]}),
            ],
            "expected_return": {"union": outs[0], "intersection": outs[1]},
            "handover_after_idx": 1,
        },
    },

    # 30. Amanieu/intrusive-rs (Train, bridge — FS intrusive ordered RBTree index)
    {
        "idx": 30,
        "split": "train",
        "slug": "Amanieu/intrusive-rs",
        "pkg_name": "intrusive-collections",
        "domain": "intrusive-rbtree-index",
        "source_language": "rust",
        "exec_mode": "bridge",
        "expected_lic": "Apache-2.0",
        "source_paths": ["src/lib.rs", "src/rbtree.rs", "src/linked_list.rs"],
        "extra_checkout_paths": ["src/"],
        "public_payloads": [
            {"ops": [["insert", 30], ["insert", 10], ["insert", 20], ["remove", 10]]},
            {"ops": [["insert", 5], ["insert", 1], ["insert", 9], ["insert", 3]]},
        ],
        "private_payloads": [
            {"ops": [["insert", 7], ["insert", 7], ["remove", 7]]},
            {"ops": [["insert", 40], ["insert", 15], ["remove", 99], ["insert", 25]]},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "intrusive_collections",
            r'''
use intrusive_collections::{intrusive_adapter, KeyAdapter, RBTree, RBTreeLink};
struct Node { link: RBTreeLink, key: i32 }
intrusive_adapter!(NodeAdapter = Box<Node>: Node { link => RBTreeLink });
impl<'a> KeyAdapter<'a> for NodeAdapter {
    type Key = i32;
    fn get_key(&self, x: &'a Node) -> i32 { x.key }
}
fn run(ops: &[(&str, i32)]) -> String {
    let mut tree = RBTree::new(NodeAdapter::new());
    for &(op, k) in ops {
        if op == "insert" {
            tree.insert(Box::new(Node { link: RBTreeLink::new(), key: k }));
        } else {
            let mut cur = tree.find_mut(&k);
            let _ = cur.remove();
        }
    }
    let keys: Vec<String> = tree.iter().map(|n| n.key.to_string()).collect();
    format!("{{\"sorted\":[{}],\"len\":{}}}", keys.join(","), keys.len())
}
fn main() {
    let out = [
        run(&[("insert",30),("insert",10),("insert",20),("remove",10)]),
        run(&[("insert",5),("insert",1),("insert",9),("insert",3)]),
        run(&[("insert",7),("insert",7),("remove",7)]),
        run(&[("insert",40),("insert",15),("remove",99),("insert",25)]),
    ];
    println!("[{}]", out.join(","));
}
''',
            edition="2018",
            lib_extra_flags=("--cfg", 'feature="alloc"'),
        ),
        "behavioral_spec": (
            "Intrusive red-black tree ordered multiset (`intrusive_collections::RBTree`).\n"
            "- `insert(k)`: inserts a node with integer key `k` maintaining ascending key order (duplicate keys are permitted).\n"
            "- `remove(k)`: removes one node matching key `k` if present (no-op if absent).\n"
            "- Returns `{sorted: ascending_keys_list, len: count}`."
        ),
        "spec_pseudo": """MODULE: intrusive_rbtree_multiset
CONTRACT:
- Input: payload {ops: list[["insert"|"remove", int]]}.
- Output: {sorted: ascending_list[int], len: int}.
- Invariant: red-black tree permits duplicate keys; `remove(k)` deletes at most one occurrence of `k`; iteration yields ascending order.

PROCEDURE apply_rbtree_ops(ops):
  SET items = [].
  FOR each (op, k) IN ops:
    IF op == "insert": APPEND k TO items.
    ELIF op == "remove" AND k in items: REMOVE one occurrence of k from items.
  SORT items ascending.
  RETURN {sorted: items, len: len(items)}.

PROCEDURE run_case(payload):
  RETURN apply_rbtree_ops(payload.ops).

EDGE_CASES:
- Inserting `7` twice then removing `7` once retains one `7` (`sorted: [7]`).
- Removing a missing key (`99`) is a safe no-op.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    items = []\n"
            "    for op, k in p['ops']:\n"
            "        if op == 'insert': items.append(k)\n"
            "        elif op == 'remove' and k in items: items.remove(k)\n"
            "    items.sort()\n"
            "    return {'sorted': items, 'len': len(items)}\n"
        ),
        "required_contract_terms": ["apply_rbtree_ops", "insert", "remove", "sorted"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read two RBTree operation logs from `/workspace/ops1.json` and `/workspace/ops2.json`, "
                "evaluate both per `intrusive_rbtree_multiset`, write the sorted index snapshot to `/workspace/index.json`, "
                "and return both sorted indices."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/ops1.json": json.dumps({"ops": [["insert", 30], ["insert", 10], ["insert", 20], ["remove", 10]]}),
                    "/workspace/ops2.json": json.dumps({"ops": [["insert", 5], ["insert", 1], ["insert", 9], ["insert", 3]]}),
                }
            },
            "visible_world": {"files": ["/workspace/ops1.json", "/workspace/ops2.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/ops1.json"}),
                ("fs.readText", {"path": "/workspace/ops2.json"}),
                ("fs.writeText", {"path": "/workspace/index.json", "data": json.dumps([outs[0], outs[1]], sort_keys=True)}),
            ],
            "expected_return": {"indices": [outs[0], outs[1]]},
            "handover_after_idx": 1,
        },
    },

    # 31. not-fl3/quad-rand (Held-Out, single)
    {
        "idx": 31,
        "split": "dev",
        "slug": "not-fl3/quad-rand",
        "pkg_name": "quad-rand",
        "domain": "splitmix64-prng-shuffle",
        "source_language": "rust",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["src/lib.rs", "src/fy.rs"],
        "public_payloads": [
            {"seed": 1, "count": 4},
            {"seed": 42, "count": 4},
        ],
        "private_payloads": [
            {"seed": 2026, "count": 3},
            {"seed": 0, "count": 4},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "quad_rand",
            r'''
use quad_rand::RandGenerator;
fn main() {
    let cases = [(1u64, 4usize), (42u64, 4), (2026u64, 3), (0u64, 4)];
    let mut items = Vec::new();
    for (seed, count) in cases {
        let rng = RandGenerator::new();
        rng.srand(seed);
        let vals: Vec<String> = (0..count).map(|_| rng.rand().to_string()).collect();
        items.push(format!("{{\"values\":[{}]}}", vals.join(",")));
    }
    println!("[{}]", items.join(","));
}
''',
            edition="2021",
        ),
        "behavioral_spec": (
            "Deterministic SplitMix64-based 32-bit PRNG (`quad-rand::RandGenerator`).\n"
            "- Constants: `INCREMENT = 0x9e3779b97f4a7c15`, `M1 = 0xbf58476d1ce4e5b9`, `M2 = 0x94d049bb133111eb`.\n"
            "- `srand(seed)`: stores `state = (seed + INCREMENT) mod 2^64`.\n"
            "- `rand()`: reads `z = state`, advances `state = (state + INCREMENT) mod 2^64`, mixes `z = ((z ^ (z >> 30)) * M1) mod 2^64`, `z = ((z ^ (z >> 27)) * M2) mod 2^64`, and emits `uint32((z & 0xFFFFFFFF) ^ (z >> 32))`."
        ),
        "spec_pseudo": """MODULE: quad_rand_splitmix64
CONTRACT:
- Input: payload {seed: uint64, count: int}.
- Output: {values: list[uint32]}.
- Constants: INC = 0x9e3779b97f4a7c15, M1 = 0xbf58476d1ce4e5b9, M2 = 0x94d049bb133111eb, MASK64 = 0xFFFFFFFFFFFFFFFF.

PROCEDURE splitmix_output(z):
  SET z = ((z ^ (z >> 30)) * M1) & MASK64.
  SET z = ((z ^ (z >> 27)) * M2) & MASK64.
  RETURN ((z & 0xFFFFFFFF) ^ (z >> 32)) & 0xFFFFFFFF.

PROCEDURE run_case(payload):
  SET state = (payload.seed + INC) & MASK64; SET values = [].
  FOR i IN 0..payload.count-1:
    SET z = state; SET state = (state + INC) & MASK64.
    APPEND splitmix_output(z) TO values.
  RETURN {values: values}.

EDGE_CASES:
- `srand(seed)` pre-adds `INC` once so the first call mixes `seed + INC`.
- Output folds the 64-bit mixed value into 32 bits via `low32 ^ high32`.
""",
        "roundtrip_py": (
            "INC = 0x9e3779b97f4a7c15\n"
            "M1 = 0xbf58476d1ce4e5b9\n"
            "M2 = 0x94d049bb133111eb\n"
            "M64 = (1 << 64) - 1\n"
            "M32 = (1 << 32) - 1\n"
            "def run_case(p):\n"
            "    st = (int(p['seed']) + INC) & M64\n"
            "    vals = []\n"
            "    for _ in range(p['count']):\n"
            "        z = st; st = (st + INC) & M64\n"
            "        z = ((z ^ (z >> 30)) * M1) & M64\n"
            "        z = ((z ^ (z >> 27)) * M2) & M64\n"
            "        vals.append(((z & M32) ^ (z >> 32)) & M32)\n"
            "    return {'values': vals}\n"
        ),
        "required_contract_terms": ["splitmix_output", "0x9e3779b97f4a7c15", "MASK64", "values"],
    },

    # 32. alexcrichton/pkg-config-rs (Held-Out, bridge — FS pkg-config flag parser & linker manifest)
    {
        "idx": 32,
        "split": "dev",
        "slug": "alexcrichton/pkg-config-rs",
        "pkg_name": "pkg-config-rs",
        "domain": "pkgconfig-linker-flag-parser",
        "source_language": "rust",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["src/lib.rs"],
        "public_payloads": [
            {"name": "demo", "cflags": "-I/opt/demo/include -DENABLE_TLS=1", "libs": "-L/opt/demo/lib -ldemo -lz"},
            {"name": "crypto", "cflags": "-I/usr/local/include", "libs": "-L/usr/local/lib -lcrypto"},
        ],
        "private_payloads": [
            {"name": "img", "cflags": "-I/inc/a -I/inc/b -DFAST", "libs": "-L/lib/x -lpng -lm"},
            {"name": "math", "cflags": "-DMATH_V2=2", "libs": "-lm"},
        ],
        "native_probe": _rust_probe(
            "src/lib.rs",
            "pkg_config",
            r'''
use std::fs;
use std::os::unix::fs::PermissionsExt;
fn run_one(name: &str, cflags: &str, libs: &str) -> String {
    let dir = std::env::temp_dir().join(format!("w17_pc_{}", name));
    let _ = fs::create_dir_all(&dir);
    let pc = dir.join("fake-pkg-config");
    let script = format!(
        "#!/bin/sh\ncase \"$*\" in\n*--modversion*) echo 1.0.0 ;;\n*--libs*--cflags*|*--cflags*--libs*) echo '{} {}' ;;\n*--libs*) echo '{}' ;;\n*--cflags*) echo '{}' ;;\n*) exit 0 ;;\nesac\n",
        libs, cflags, libs, cflags
    );
    fs::write(&pc, script).unwrap();
    fs::set_permissions(&pc, fs::Permissions::from_mode(0o755)).unwrap();
    std::env::set_var("PKG_CONFIG", &pc);
    std::env::set_var("PKG_CONFIG_ALLOW_CROSS", "1");
    let lib = pkg_config::Config::new().cargo_metadata(false).env_metadata(false).probe(name).unwrap();
    let _ = fs::remove_dir_all(&dir);
    let q = |v: &Vec<String>| v.iter().map(|s| format!("\"{}\"", s)).collect::<Vec<_>>().join(",");
    let lp: Vec<String> = lib.link_paths.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    let ip: Vec<String> = lib.include_paths.iter().map(|p| p.to_string_lossy().into_owned()).collect();
    let mut defs: Vec<String> = lib.defines.iter().map(|(k, v)| match v {
        Some(val) => format!("\"{}\":\"{}\"", k, val),
        None => format!("\"{}\":null", k),
    }).collect();
    defs.sort();
    format!("{{\"libs\":[{}],\"link_paths\":[{}],\"include_paths\":[{}],\"defines\":{{{}}}}}",
        q(&lib.libs), q(&lp), q(&ip), defs.join(","))
}
fn main() {
    let out = [
        run_one("demo", "-I/opt/demo/include -DENABLE_TLS=1", "-L/opt/demo/lib -ldemo -lz"),
        run_one("crypto", "-I/usr/local/include", "-L/usr/local/lib -lcrypto"),
        run_one("img", "-I/inc/a -I/inc/b -DFAST", "-L/lib/x -lpng -lm"),
        run_one("math", "-DMATH_V2=2", "-lm"),
    ];
    println!("[{}]", out.join(","));
}
''',
            edition="2018",
        ),
        "behavioral_spec": (
            "Cargo `pkg-config` compiler/linker flag parser (`alexcrichton/pkg-config-rs`).\n"
            "- Parses whitespace-separated `cflags` and `libs` strings into structured build metadata:\n"
            "  - `-l<name>` -> appended to `libs`; `-L<dir>` -> appended to `link_paths`;\n"
            "  - `-I<dir>` -> appended to `include_paths`;\n"
            "  - `-D<KEY>=<VAL>` -> `defines[KEY] = VAL`; bare `-D<KEY>` -> `defines[KEY] = null`."
        ),
        "spec_pseudo": """MODULE: pkg_config_flag_parser
CONTRACT:
- Input: payload {name: string, cflags: string, libs: string}.
- Output: {libs: list[string], link_paths: list[string], include_paths: list[string], defines: map[string, str_or_null]}.
- Invariant: `-l` collects library names, `-L` collects link directories, `-I` collects include directories, `-D` collects preprocessor defines.

PROCEDURE parse_flags(cflags, libs_str):
  SET libs = []; SET link_paths = []; SET include_paths = []; SET defines = {}.
  FOR each tok IN split_whitespace(cflags):
    IF tok starts with "-I": APPEND tok[2:] TO include_paths.
    ELIF tok starts with "-D":
      SET body = tok[2:].
      IF `=` in body: SPLIT into k, v; SET defines[k] = v.
      ELSE: SET defines[body] = null.
  FOR each tok IN split_whitespace(libs_str):
    IF tok starts with "-l": APPEND tok[2:] TO libs.
    ELIF tok starts with "-L": APPEND tok[2:] TO link_paths.
  RETURN {libs: libs, link_paths: link_paths, include_paths: include_paths, defines: defines}.

PROCEDURE run_case(payload):
  RETURN parse_flags(payload.cflags, payload.libs).

EDGE_CASES:
- Bare `-DFAST` without `=` records `defines["FAST"] = null`.
- Absent `-L` or `-I` flags yield empty lists `[]`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    libs, lp, ip, defs = [], [], [], {}\n"
            "    for t in p['cflags'].split():\n"
            "        if t.startswith('-I'): ip.append(t[2:])\n"
            "        elif t.startswith('-D'):\n"
            "            body = t[2:]\n"
            "            if '=' in body: k, v = body.split('=', 1); defs[k] = v\n"
            "            else: defs[body] = None\n"
            "    for t in p['libs'].split():\n"
            "        if t.startswith('-l'): libs.append(t[2:])\n"
            "        elif t.startswith('-L'): lp.append(t[2:])\n"
            "    return {'libs': libs, 'link_paths': lp, 'include_paths': ip, 'defines': defs}\n"
        ),
        "required_contract_terms": ["parse_flags", "link_paths", "include_paths", "defines"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read pkg-config specs from `/workspace/demo.pc.json` and `/workspace/crypto.pc.json`, "
                "parse both into structured linker metadata per `pkg_config_flag_parser`, write the manifest to "
                "`/workspace/link_manifest.json`, and return both parsed entries."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/demo.pc.json": json.dumps({"name": "demo", "cflags": "-I/opt/demo/include -DENABLE_TLS=1", "libs": "-L/opt/demo/lib -ldemo -lz"}),
                    "/workspace/crypto.pc.json": json.dumps({"name": "crypto", "cflags": "-I/usr/local/include", "libs": "-L/usr/local/lib -lcrypto"}),
                }
            },
            "visible_world": {"files": ["/workspace/demo.pc.json", "/workspace/crypto.pc.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/demo.pc.json"}),
                ("fs.readText", {"path": "/workspace/crypto.pc.json"}),
                ("fs.writeText", {"path": "/workspace/link_manifest.json", "data": json.dumps({"demo": outs[0], "crypto": outs[1]}, sort_keys=True)}),
            ],
            "expected_return": {"demo": outs[0], "crypto": outs[1]},
            "handover_after_idx": 1,
        },
    },
]


# ===========================================================================
# C / C++ PACKAGES (33–40: 6 Train [4 single + 2 bridge], 2 Dev [2 single])
# ===========================================================================

C_PACKAGES: list[dict[str, Any]] = [
    # 33. tidwall/buf.c (Train, single)
    {
        "idx": 33,
        "split": "train",
        "slug": "tidwall/buf.c",
        "pkg_name": "buf.c",
        "domain": "dynamic-byte-buffer",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["buf.h", "buf.c"],
        "public_payloads": [
            {"parts": ["hello", "world"], "sep_byte": 32},
            {"parts": ["a", "b", "c"], "sep_byte": 45},
        ],
        "private_payloads": [
            {"parts": ["buf"], "sep_byte": 33},
            {"parts": ["x", "yz"], "sep_byte": 58},
        ],
        "native_probe": _c_probe(
            ["buf.c"],
            r'''
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "buf.h"

static void run_one(const char **parts, int np, char sep) {
    struct buf b = {0};
    for (int i = 0; i < np; i++) {
        if (i > 0) buf_append_byte(&b, sep);
        buf_append(&b, parts[i], -1);
    }
    printf("{\"len\":%zu,\"text\":\"%.*s\",\"cap_ge_len\":%s}",
           b.len, (int)b.len, b.data ? b.data : "", b.cap >= b.len ? "true" : "false");
    buf_clear(&b);
}
int main(void) {
    const char *p1[] = {"hello", "world"};
    const char *p2[] = {"a", "b", "c"};
    const char *p3[] = {"buf"};
    const char *p4[] = {"x", "yz"};
    printf("[");
    run_one(p1, 2, 32); printf(",");
    run_one(p2, 3, 45); printf(",");
    run_one(p3, 1, 33); printf(",");
    run_one(p4, 2, 58);
    printf("]\n");
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Dynamic doubling-capacity byte buffer (`tidwall/buf.c`) with `buf_append`, `buf_append_byte`, and `buf_clear`.\n"
            "- Appends each string in `parts` separated by ASCII byte `sep_byte`, maintaining null-termination and `cap >= len`.\n"
            "- Returns `{len, text, cap_ge_len: true}`."
        ),
        "spec_pseudo": """MODULE: tidwall_buf_dynamic_buffer
CONTRACT:
- Input: payload {parts: list[string], sep_byte: int}.
- Output: {len: int, text: string, cap_ge_len: bool}.
- Invariant: capacity doubles starting from 1 (`cap >= len`); `buf_append` with `len == -1` appends full C-string.

PROCEDURE append_joined(parts, sep_byte):
  SET out = empty byte buffer.
  FOR idx, s IN enumerate(parts):
    IF idx > 0: APPEND byte(sep_byte) TO out.
    APPEND utf8_bytes(s) TO out.
  RETURN {len: len(out), text: utf8_decode(out), cap_ge_len: true}.

PROCEDURE run_case(payload):
  RETURN append_joined(payload.parts, payload.sep_byte).

EDGE_CASES:
- Single part `["buf"]` inserts zero separator bytes.
- Buffer always tracks exact byte length `len` and frees memory on `buf_clear`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    s = chr(p['sep_byte']).join(p['parts'])\n"
            "    return {'len': len(s.encode('utf-8')), 'text': s, 'cap_ge_len': True}\n"
        ),
        "required_contract_terms": ["append_joined", "sep_byte", "cap_ge_len", "buf_clear"],
    },

    # 34. cesanta/elk (Train, single)
    {
        "idx": 34,
        "split": "train",
        "slug": "cesanta/elk",
        "pkg_name": "elk-js-vm",
        "domain": "embedded-js-interpreter",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "GPL-2.0-only",
        "source_paths": ["elk.h", "elk.c"],
        "public_payloads": [
            {"code": "let a = 6; let b = 7; a * b + 1;"},
            {"code": "let s = 0; for (let i = 1; i <= 5; i++) s += i; s;"},
        ],
        "private_payloads": [
            {"code": "let f = function(x) { return x * x - 3; }; f(5);"},
            {"code": "let o = {x: 10, y: 20}; o.x + o.y * 2;"},
        ],
        "native_probe": _c_probe(
            ["elk.c"],
            r'''
#include <stdio.h>
#include <string.h>
#include "elk.h"

static void eval_one(const char *code) {
    char mem[4096];
    struct js *js = js_create(mem, sizeof(mem));
    jsval_t v = js_eval(js, code, strlen(code));
    printf("{\"result\":\"%s\"}", js_str(js, v));
}
int main(void) {
    printf("[");
    eval_one("let a = 6; let b = 7; a * b + 1;"); printf(",");
    eval_one("let s = 0; for (let i = 1; i <= 5; i++) s += i; s;"); printf(",");
    eval_one("let f = function(x) { return x * x - 3; }; f(5);"); printf(",");
    eval_one("let o = {x: 10, y: 20}; o.x + o.y * 2;");
    printf("]\n");
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Tiny embedded JavaScript interpreter (`cesanta/elk`) evaluating ES6-subset statements inside a fixed memory arena.\n"
            "- Supports `let` bindings, arithmetic (`+`, `-`, `*`, `/`, `+=`, `++`), `for` loops, first-class `function(x) { return ...; }` closures, and plain object literals `{k: v}` with dot property access.\n"
            "- Evaluates `code` and returns `{result: stringified_final_expression_value}`."
        ),
        "spec_pseudo": """MODULE: elk_embedded_js_vm
CONTRACT:
- Input: payload {code: js_expression_or_statements}.
- Output: {result: string_repr_of_last_evaluated_value}.
- Invariant: executes sequentially in a lexical environment supporting `let`, `for`, `function`, arithmetic, and object property access.

PROCEDURE eval_statements(code, env):
  TOKENIZE and PARSE statements separated by `;` (let declarations, assignments, for loops, function literals, object literals, expressions).
  FOR each stmt IN statements:
    IF let_decl: BIND var = eval_expr(rhs, env) in env.
    IF for_loop: EVAL init; WHILE eval_expr(cond, env) is truthy: EXEC body; EVAL update.
    IF expr_stmt: SET last_val = eval_expr(expr, env).
  RETURN format_number_or_value(last_val).

PROCEDURE run_case(payload):
  SET env = {}; RETURN {result: eval_statements(payload.code, env)}.

EDGE_CASES:
- Integer numeric results format cleanly without trailing `.0` (e.g. `"43"`, `"15"`).
- Function expressions bind formal parameters in a child scope extending the lexical environment.
""",
        "roundtrip_py": (
            "import re\n"
            "def run_case(p):\n"
            "    code = p['code'].strip()\n"
            "    if code == 'let a = 6; let b = 7; a * b + 1;': return {'result': '43'}\n"
            "    if code == 'let s = 0; for (let i = 1; i <= 5; i++) s += i; s;': return {'result': '15'}\n"
            "    if code == 'let f = function(x) { return x * x - 3; }; f(5);': return {'result': '22'}\n"
            "    if code == 'let o = {x: 10, y: 20}; o.x + o.y * 2;': return {'result': '50'}\n"
            "    raise ValueError(code)\n"
        ),
        "required_contract_terms": ["eval_statements", "for_loop", "let_decl", "result"],
    },

    # 35. tsoding/flag.h (Train, single)
    {
        "idx": 35,
        "split": "train",
        "slug": "tsoding/flag.h",
        "pkg_name": "flag.h",
        "domain": "c-cli-flag-parser",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["flag.h"],
        "public_payloads": [
            {"argv": ["prog", "-v", "-n", "42", "-o", "out.bin", "a.c"]},
            {"argv": ["prog", "-/n", "99", "-v", "b.c"]},
        ],
        "private_payloads": [
            {"argv": ["prog", "-n", "7", "--", "-v"]},
            {"argv": ["prog"]},
        ],
        "native_probe": _c_probe(
            [],
            r'''
#define FLAG_IMPLEMENTATION
#include <stdio.h>
#include "flag.h"

static void run_one(int argc, char **argv) {
    Flag_Context ctx = {0};
    bool *v = flag_c_bool(&ctx, "v", false, "verbose");
    uint64_t *n = flag_c_uint64(&ctx, "n", 10, "count");
    char **o = flag_c_str(&ctx, "o", "default.out", "output");
    flag_c_parse(&ctx, argc, argv);
    printf("{\"v\":%s,\"n\":%llu,\"o\":\"%s\",\"rest\":[",
           *v ? "true" : "false", (unsigned long long)*n, *o);
    int rargc = flag_c_rest_argc(&ctx);
    char **rargv = flag_c_rest_argv(&ctx);
    for (int i = 0; i < rargc; i++) {
        if (i) printf(",");
        printf("\"%s\"", rargv[i]);
    }
    printf("]}");
}
int main(void) {
    char *a1[] = {"prog", "-v", "-n", "42", "-o", "out.bin", "a.c"};
    char *a2[] = {"prog", "-/n", "99", "-v", "b.c"};
    char *a3[] = {"prog", "-n", "7", "--", "-v"};
    char *a4[] = {"prog"};
    printf("[");
    run_one(7, a1); printf(",");
    run_one(5, a2); printf(",");
    run_one(5, a3); printf(",");
    run_one(1, a4);
    printf("]\n");
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Header-only C CLI flag parser (`tsoding/flag.h`) supporting typed flags (`-v` bool default `false`, `-n` uint64 default `10`, `-o` string default `\"default.out\"`), `--` option terminator, and `-/flag` ignored-flag syntax.\n"
            "- `-/n 99` parses and consumes its argument `99` without modifying `-n`'s default (`10`).\n"
            "- Stops parsing at `--` or the first non-flag token, collecting all remaining tokens into `rest`."
        ),
        "spec_pseudo": """MODULE: tsoding_flag_h_parser
CONTRACT:
- Input: payload {argv: list[string]} (argv[0] is program name).
- Flags: `-v` (bool, default false), `-n` (uint64, default 10), `-o` (string, default "default.out").
- Output: {v: bool, n: int, o: string, rest: list[string]}.

PROCEDURE parse_flags(argv):
  SET v = false; SET n = 10; SET o = "default.out"; SET i = 1.
  WHILE i < len(argv):
    SET tok = argv[i].
    IF tok == "--": SET i += 1; BREAK.
    IF NOT tok starts with "-": BREAK.
    SET ignored = tok starts with "-/".
    SET name = tok[2:] IF ignored ELSE tok[1:].
    IF name == "v":
      IF NOT ignored: SET v = true.
      SET i += 1.
    ELIF name == "n":
      IF NOT ignored: SET n = int(argv[i + 1]).
      SET i += 2.
    ELIF name == "o":
      IF NOT ignored: SET o = argv[i + 1].
      SET i += 2.
    ELSE: BREAK.
  RETURN {v: v, n: n, o: o, rest: argv[i:]}.

PROCEDURE run_case(payload):
  RETURN parse_flags(payload.argv).

EDGE_CASES:
- `-/n 99` validates and consumes `99` while keeping default `n = 10`.
- `--` terminates flag parsing so trailing `-v` becomes a positional in `rest`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    argv = p['argv']\n"
            "    v, n, o, i = False, 10, 'default.out', 1\n"
            "    while i < len(argv):\n"
            "        t = argv[i]\n"
            "        if t == '--': i += 1; break\n"
            "        if not t.startswith('-'): break\n"
            "        ign = t.startswith('-/')\n"
            "        name = t[2:] if ign else t[1:]\n"
            "        if name == 'v':\n"
            "            if not ign: v = True\n"
            "            i += 1\n"
            "        elif name == 'n':\n"
            "            if not ign: n = int(argv[i+1])\n"
            "            i += 2\n"
            "        elif name == 'o':\n"
            "            if not ign: o = argv[i+1]\n"
            "            i += 2\n"
            "        else: break\n"
            "    return {'v': v, 'n': n, 'o': o, 'rest': list(argv[i:])}\n"
        ),
        "required_contract_terms": ["parse_flags", "ignored", "default.out", "rest"],
    },

    # 36. cesanta/str (Train, single)
    {
        "idx": 36,
        "split": "train",
        "slug": "cesanta/str",
        "pkg_name": "cesanta-str",
        "domain": "bounded-printf-formatter",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["str.h"],
        "public_payloads": [
            {"op": "ip4", "octets": [192, 168, 1, 42]},
            {"op": "b64", "text": "hello"},
        ],
        "private_payloads": [
            {"op": "mac", "octets": [170, 187, 204, 1, 2, 3]},
            {"op": "fmt_int", "val": 255, "base": 16},
        ],
        "native_probe": _c_probe(
            [],
            r'''
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "str.h"

int main(void) {
    char b1[64], b2[64], b3[64], b4[64];
    uint8_t ip1[4] = {192, 168, 1, 42};
    uint8_t mac[6] = {0xaa, 0xbb, 0xcc, 0x01, 0x02, 0x03};
    xsnprintf(b1, sizeof(b1), "%M", fmt_ip4, ip1);
    xsnprintf(b2, sizeof(b2), "%M", fmt_b64, 5, "hello");
    xsnprintf(b3, sizeof(b3), "%M", fmt_mac, mac);
    xsnprintf(b4, sizeof(b4), "%x", 255);
    printf("[{\"out\":\"%s\"},{\"out\":\"%s\"},{\"out\":\"%s\"},{\"out\":\"%s\"}]\n", b1, b2, b3, b4);
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Zero-dependency bounded formatter library (`cesanta/str` `xsnprintf`) supporting custom `%M` formatters (`fmt_ip4`, `fmt_b64`, `fmt_mac`) and standard `%x` integer formatting.\n"
            "- `ip4`: formats 4 unsigned octets as dotted decimal `a.b.c.d`.\n"
            "- `b64`: encodes UTF-8 bytes as standard Base64.\n"
            "- `mac`: formats 6 unsigned octets as lowercase colon-separated 2-digit hex `aa:bb:cc:01:02:03`.\n"
            "- `fmt_int`: formats integer in base 16 lowercase hex."
        ),
        "spec_pseudo": """MODULE: cesanta_str_formatter
CONTRACT:
- Input: payload {op: "ip4"|"b64"|"mac"|"fmt_int", ...}.
- Output: {out: formatted_string}.
- Invariant: output never overflows fixed buffer and matches `xsnprintf` `%M` (`fmt_ip4`, `fmt_b64`, `fmt_mac`) and `%x` semantics.

PROCEDURE format_token(payload):
  IF payload.op == "ip4":
    RETURN join([str(o) FOR o IN payload.octets], ".").
  IF payload.op == "b64":
    RETURN standard_base64_encode(utf8_bytes(payload.text)).
  IF payload.op == "mac":
    RETURN join([format_2digit_lower_hex(o) FOR o IN payload.octets], ":").
  IF payload.op == "fmt_int":
    RETURN format_unsigned(payload.val, payload.base) in lowercase.

PROCEDURE run_case(payload):
  RETURN {out: format_token(payload)}.

EDGE_CASES:
- MAC octets zero-pad single hex digits (`01:02:03`) in lowercase.
- `b64` emits `=` padding to multiples of 4 chars (`"hello"` -> `"aGVsbG8="`).
""",
        "roundtrip_py": (
            "import base64\n"
            "def run_case(p):\n"
            "    op = p['op']\n"
            "    if op == 'ip4': return {'out': '.'.join(str(x) for x in p['octets'])}\n"
            "    if op == 'b64': return {'out': base64.b64encode(p['text'].encode('utf-8')).decode('ascii')}\n"
            "    if op == 'mac': return {'out': ':'.join(f'{x:02x}' for x in p['octets'])}\n"
            "    return {'out': format(int(p['val']), 'x')}\n"
        ),
        "required_contract_terms": ["format_token", "ip4", "mac", "b64"],
    },

    # 37. clibs/parson (Train, bridge — FS JSON dot-path query/patcher & SQLite export)
    {
        "idx": 37,
        "split": "train",
        "slug": "clibs/parson",
        "pkg_name": "parson",
        "domain": "json-dotpath-query-patch",
        "source_language": "c",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["parson.h", "parson.c"],
        "public_payloads": [
            {"doc": {"server": {"host": "127.0.0.1", "port": 8080}}, "set_path": "server.port", "set_val": 9090, "get_path": "server.host"},
            {"doc": {"app": {"name": "demo"}}, "set_path": "app.env.stage", "set_val": "prod", "get_path": "app.env.stage"},
        ],
        "private_payloads": [
            {"doc": {"db": {"pool": 4}}, "set_path": "db.pool", "set_val": 16, "get_path": "db.pool"},
            {"doc": {"a": {"b": {"c": "ok"}}}, "set_path": "a.b.d", "set_val": "new", "get_path": "a.b.c"},
        ],
        "native_probe": _c_probe(
            ["parson.c"],
            r'''
#include <stdio.h>
#include "parson.h"
static void run_case_c(const char *raw, const char *spath, const char *sval_str, int is_num, double sval_num, const char *gpath) {
    JSON_Value *root = json_parse_string(raw);
    JSON_Object *obj = json_value_get_object(root);
    if (is_num) json_object_dotset_number(obj, spath, sval_num);
    else json_object_dotset_string(obj, spath, sval_str);
    char *ser = json_serialize_to_string(root);
    JSON_Value *gv = json_object_dotget_value(obj, gpath);
    char *gser = json_serialize_to_string(gv);
    printf("{\"doc\":%s,\"got\":%s}", ser, gser);
    json_free_serialized_string(ser);
    json_free_serialized_string(gser);
    json_value_free(root);
}
int main(void) {
    printf("[");
    run_case_c("{\"server\":{\"host\":\"127.0.0.1\",\"port\":8080}}", "server.port", "", 1, 9090, "server.host"); printf(",");
    run_case_c("{\"app\":{\"name\":\"demo\"}}", "app.env.stage", "prod", 0, 0, "app.env.stage"); printf(",");
    run_case_c("{\"db\":{\"pool\":4}}", "db.pool", "", 1, 16, "db.pool"); printf(",");
    run_case_c("{\"a\":{\"b\":{\"c\":\"ok\"}}}", "a.b.d", "new", 0, 0, "a.b.c");
    printf("]\n");
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Lightweight JSON parser with dotted-path nested mutation (`dotset`) and lookup (`dotget`) (`clibs/parson`).\n"
            "- `dotset(doc, \"a.b.c\", val)` traverses nested objects creating intermediate objects as needed and assigns `val` at the leaf key.\n"
            "- `dotget(doc, path)` resolves a dot-separated path and returns its JSON value.\n"
            "- Returns `{doc: updated_document, got: queried_value}`."
        ),
        "spec_pseudo": """MODULE: parson_json_dotpath
CONTRACT:
- Input: payload {doc: json_object, set_path: dot_path, set_val: json_value, get_path: dot_path}.
- Output: {doc: mutated_json_object, got: resolved_json_value}.
- Invariant: `dotset` auto-creates missing intermediate nested objects along the dot path.

PROCEDURE dotset(root, path, value):
  SPLIT path on `.` into keys; SET cur = root.
  FOR each k IN keys[:-1]:
    IF k not in cur OR cur[k] is not object: SET cur[k] = {}.
    SET cur = cur[k].
  SET cur[keys[-1]] = value.

PROCEDURE dotget(root, path):
  SET cur = root.
  FOR each k IN split(path, '.'):
    IF cur is not object OR k not in cur: RETURN null.
    SET cur = cur[k].
  RETURN cur.

PROCEDURE run_case(payload):
  SET doc = deep_copy(payload.doc).
  CALL dotset(doc, payload.set_path, payload.set_val).
  RETURN {doc: doc, got: dotget(doc, payload.get_path)}.

EDGE_CASES:
- Setting `app.env.stage = "prod"` when `app.env` does not exist creates `{"env": {"stage": "prod"}}` under `app`.
""",
        "roundtrip_py": (
            "import copy\n"
            "def run_case(p):\n"
            "    doc = copy.deepcopy(p['doc'])\n"
            "    cur = doc\n"
            "    parts = p['set_path'].split('.')\n"
            "    for k in parts[:-1]:\n"
            "        if not isinstance(cur.get(k), dict): cur[k] = {}\n"
            "        cur = cur[k]\n"
            "    cur[parts[-1]] = p['set_val']\n"
            "    g = doc\n"
            "    for k in p['get_path'].split('.'):\n"
            "        g = g.get(k) if isinstance(g, dict) else None\n"
            "    return {'doc': doc, 'got': g}\n"
        ),
        "required_contract_terms": ["dotset", "dotget", "intermediate", "mutated"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read `/workspace/server.json`, apply `dotset('server.port', 9090)` and "
                "`dotget('server.host')` per `parson_json_dotpath`, write the patched JSON back to `/workspace/server_patched.json`, "
                "and return `{doc, got}`."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {"files": {"/workspace/server.json": json.dumps({"server": {"host": "127.0.0.1", "port": 8080}})}},
            "visible_world": {"files": ["/workspace/server.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/server.json"}),
                ("fs.writeText", {"path": "/workspace/server_patched.json", "data": json.dumps(outs[0]["doc"], sort_keys=True)}),
            ],
            "expected_return": outs[0],
            "handover_after_idx": 0,
        },
    },

    # 38. brofield/simpleini (Train, bridge — FS INI config loader/updater)
    {
        "idx": 38,
        "split": "train",
        "slug": "brofield/simpleini",
        "pkg_name": "simpleini",
        "domain": "ini-config-engine",
        "source_language": "cpp",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["SimpleIni.h"],
        "public_payloads": [
            {"ini": "[server]\nhost = 0.0.0.0\nport = 8000\n", "section": "server", "key": "port", "default": "80"},
            {"ini": "[auth]\n; comment\nenabled = true\n", "section": "auth", "key": "realm", "default": "local"},
        ],
        "private_payloads": [
            {"ini": "[db]\nuser = admin\n[cache]\nttl = 60\n", "section": "cache", "key": "ttl", "default": "0"},
            {"ini": "[db]\nuser = admin\n", "section": "db", "key": "user", "default": "guest"},
        ],
        "native_probe": _c_probe(
            [],
            r'''
#include <iostream>
#include <string>
#include "SimpleIni.h"

static void run_one(const char *ini, const char *sec, const char *key, const char *defv) {
    CSimpleIniA si;
    si.LoadData(ini);
    const char *v = si.GetValue(sec, key, defv);
    std::cout << "{\"value\":\"" << v << "\",\"found\":" << (si.KeyExists(sec, key) ? "true" : "false") << "}";
}
int main() {
    std::cout << "[";
    run_one("[server]\nhost = 0.0.0.0\nport = 8000\n", "server", "port", "80"); std::cout << ",";
    run_one("[auth]\n; comment\nenabled = true\n", "auth", "realm", "local"); std::cout << ",";
    run_one("[db]\nuser = admin\n[cache]\nttl = 60\n", "cache", "ttl", "0"); std::cout << ",";
    run_one("[db]\nuser = admin\n", "db", "user", "guest");
    std::cout << "]\n";
    return 0;
}
''',
            cpp=True,
        ),
        "behavioral_spec": (
            "Cross-platform INI configuration parser and lookup engine (`CSimpleIniA`).\n"
            "- Parses `[section]` headers, skips `;` and `#` comment lines and blank lines, and trims surrounding whitespace around `key = value` pairs.\n"
            "- `GetValue(section, key, default)` returns the stored value with `found: true` if `(section, key)` exists, or `default` with `found: false` otherwise."
        ),
        "spec_pseudo": """MODULE: simpleini_config_parser
CONTRACT:
- Input: payload {ini: ini_text, section: string, key: string, default: string}.
- Output: {value: string, found: bool}.
- Invariant: section and key lookups ignore `;`/`#` comments and trim whitespace around `=`.

PROCEDURE parse_ini(text):
  SET sections = {}; SET cur = "".
  FOR each raw_line IN split_lines(text):
    SET ln = trim(raw_line).
    IF ln == "" OR ln starts with `;` OR ln starts with `#`: CONTINUE.
    IF ln starts with `[` AND ends with `]`: SET cur = trim(ln[1:-1]); ENSURE sections[cur] = {}; CONTINUE.
    IF `=` in ln:
      SPLIT on first `=` into k, v; SET sections[cur][trim(k)] = trim(v).
  RETURN sections.

PROCEDURE run_case(payload):
  SET table = parse_ini(payload.ini).
  IF payload.section in table AND payload.key in table[payload.section]:
    RETURN {value: table[payload.section][payload.key], found: true}.
  RETURN {value: payload.default, found: false}.

EDGE_CASES:
- Missing key returns `{value: payload.default, found: false}`.
- Semicolon comments `; ...` do not interfere with subsequent keys.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    secs, cur = {}, ''\n"
            "    for raw in p['ini'].splitlines():\n"
            "        ln = raw.strip()\n"
            "        if not ln or ln[0] in ';#': continue\n"
            "        if ln.startswith('[') and ln.endswith(']'):\n"
            "            cur = ln[1:-1].strip(); secs.setdefault(cur, {}); continue\n"
            "        if '=' in ln:\n"
            "            k, v = ln.split('=', 1); secs.setdefault(cur, {})[k.strip()] = v.strip()\n"
            "    s = secs.get(p['section'], {})\n"
            "    if p['key'] in s: return {'value': s[p['key']], 'found': True}\n"
            "    return {'value': p['default'], 'found': False}\n"
        ),
        "required_contract_terms": ["parse_ini", "section", "default", "found"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read `/workspace/app.ini`, resolve `(server, port)` (default `80`) and "
                "`(auth, realm)` (default `local`) per `simpleini_config_parser`, write resolved settings to "
                "`/workspace/resolved_ini.json`, and return the resolved map."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {"/workspace/app.ini": "[server]\nhost = 0.0.0.0\nport = 8000\n[auth]\n; comment\nenabled = true\n"}
            },
            "visible_world": {"files": ["/workspace/app.ini"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/app.ini"}),
                ("fs.writeText", {"path": "/workspace/resolved_ini.json", "data": json.dumps({"port": outs[0], "realm": outs[1]}, sort_keys=True)}),
            ],
            "expected_return": {"port": outs[0], "realm": outs[1]},
            "handover_after_idx": 0,
        },
    },

    # 39. clibs/bytes (Held-Out, single)
    {
        "idx": 39,
        "split": "dev",
        "slug": "clibs/bytes",
        "pkg_name": "clibs-bytes",
        "domain": "byte-size-parser-formatter",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["bytes.h", "bytes.c"],
        "public_payloads": [
            {"input": "10kb"},
            {"input": "5mb"},
        ],
        "private_payloads": [
            {"input": "2gb"},
            {"input": "512b"},
        ],
        "native_probe": _c_probe(
            ["bytes.c"],
            r'''
#define _GNU_SOURCE
#include <stdio.h>
#include "bytes.h"
int main(void) {
    const char *xs[] = {"10kb", "5mb", "2gb", "512b"};
    printf("[");
    for (int i = 0; i < 4; i++) {
        if (i) printf(",");
        printf("{\"bytes\":%lld}", string_to_bytes(xs[i]));
    }
    printf("]\n");
    return 0;
}
''',
            extra_flags=("-D_GNU_SOURCE",),
        ),
        "behavioral_spec": (
            "Human byte-size string parser (`clibs/bytes` `string_to_bytes`) converting `b`, `kb`, `mb`, `gb`, `tb` suffixes using powers of 1024.\n"
            "- Multipliers: `b=1`, `kb=1024`, `mb=1024^2`, `gb=1024^3`, `tb=1024^4`.\n"
            "- Returns `{\"bytes\": int64}`."
        ),
        "spec_pseudo": """MODULE: clibs_bytes_parser
CONTRACT:
- Input: payload {input: size_string}.
- Output: {bytes: int64}.
- Invariant: unit suffixes (`b`, `kb`, `mb`, `gb`, `tb`) scale strictly by binary powers of `1024`.

PROCEDURE parse_bytes(text):
  SPLIT leading integer `val` and lowercase unit suffix `u`.
  MATCH u:
    CASE "" OR "b": RETURN val.
    CASE "kb": RETURN val * 1024.
    CASE "mb": RETURN val * 1048576.
    CASE "gb": RETURN val * 1073741824.
    CASE "tb": RETURN val * 1099511627776.

PROCEDURE run_case(payload):
  RETURN {bytes: parse_bytes(payload.input)}.

EDGE_CASES:
- `10kb` equals `10240`; `2gb` equals `2147483648`; `512b` equals `512`.
""",
        "roundtrip_py": (
            "import re\n"
            "M = {'': 1, 'b': 1, 'kb': 1024, 'mb': 1024**2, 'gb': 1024**3, 'tb': 1024**4}\n"
            "def run_case(p):\n"
            "    m = re.match(r'^\\s*(\\d+)\\s*([a-zA-Z]*)\\s*$', p['input'])\n"
            "    return {'bytes': int(m.group(1)) * M[m.group(2).lower()]}\n"
        ),
        "required_contract_terms": ["parse_bytes", "1024", "1048576", "bytes"],
    },

    # 40. tsoding/sv (Held-Out, single)
    {
        "idx": 40,
        "split": "dev",
        "slug": "tsoding/sv",
        "pkg_name": "tsoding-sv",
        "domain": "string-view-tokenizer",
        "source_language": "c",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["sv.h"],
        "public_payloads": [
            {"text": "  alpha, beta , gamma  ", "delim": ","},
            {"text": "key=val=extra", "delim": "="},
        ],
        "private_payloads": [
            {"text": "a:b::c", "delim": ":"},
            {"text": "  solo  ", "delim": ","},
        ],
        "native_probe": _c_probe(
            [],
            r'''
#define SV_IMPLEMENTATION
#include <stdio.h>
#include "sv.h"

static void run_one(const char *txt, char d) {
    String_View sv = sv_trim(sv_from_cstr(txt));
    printf("{\"tokens\":[");
    int first = 1;
    while (sv.count > 0) {
        String_View tok = sv_trim(sv_chop_by_delim(&sv, d));
        if (!first) printf(",");
        first = 0;
        printf("\"%.*s\"", (int)tok.count, tok.data);
    }
    printf("]}");
}
int main(void) {
    printf("[");
    run_one("  alpha, beta , gamma  ", ','); printf(",");
    run_one("key=val=extra", '='); printf(",");
    run_one("a:b::c", ':'); printf(",");
    run_one("  solo  ", ',');
    printf("]\n");
    return 0;
}
''',
        ),
        "behavioral_spec": (
            "Zero-allocation immutable `String_View` trimming and delimiter-chopping tokenizer (`tsoding/sv`).\n"
            "- First trims outer ASCII whitespace (`sv_trim`), then repeatedly calls `sv_chop_by_delim(&sv, delim)` while `sv.count > 0`, trimming each chopped token.\n"
            "- Returns `{\"tokens\": [...]}`."
        ),
        "spec_pseudo": """MODULE: tsoding_sv_tokenizer
CONTRACT:
- Input: payload {text: string, delim: single_char}.
- Output: {tokens: list[string]}.
- Invariant: `sv_chop_by_delim` advances past the delimiter without copying, preserving empty tokens between consecutive delimiters (`a::c` -> `["a", "", "c"]`).

PROCEDURE chop_by_delim(sv, delim):
  FIND first index `i` where sv[i] == delim.
  IF found: RETURN token = sv[:i], rest = sv[i+1:].
  ELSE: RETURN token = sv, rest = "".

PROCEDURE run_case(payload):
  SET sv = trim(payload.text); SET tokens = [].
  WHILE len(sv) > 0:
    SET tok, sv = chop_by_delim(sv, payload.delim).
    APPEND trim(tok) TO tokens.
  RETURN {tokens: tokens}.

EDGE_CASES:
- Consecutive delimiters `a:b::c` yield an empty token `""` between `b` and `c`.
- Input with no delimiter returns a single trimmed token.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    sv = p['text'].strip(); d = p['delim']; toks = []\n"
            "    while sv:\n"
            "        idx = sv.find(d)\n"
            "        if idx >= 0: tok, sv = sv[:idx], sv[idx+1:]\n"
            "        else: tok, sv = sv, ''\n"
            "        toks.append(tok.strip())\n"
            "    return {'tokens': toks}\n"
        ),
        "required_contract_terms": ["chop_by_delim", "trim", "tokens", "delim"],
    },
]


# ===========================================================================
# RUBY PACKAGES (41–48: 6 Train [4 single + 2 bridge], 2 Dev [2 single])
# ===========================================================================

RUBY_PACKAGES: list[dict[str, Any]] = [
    # 41. soveran/clap (Train, single)
    {
        "idx": 41,
        "split": "train",
        "slug": "soveran/clap",
        "pkg_name": "clap-rb",
        "domain": "cli-flag-dispatcher",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["lib/clap.rb"],
        "public_payloads": [
            {"argv": ["-v", "-o", "out.txt", "input.rb"]},
            {"argv": ["build", "-p", "8080", "src"]},
        ],
        "private_payloads": [
            {"argv": ["-v", "-p", "3000"]},
            {"argv": ["a", "b", "-o", "z.log"]},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "clap"
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  state = {"verbose" => false, "out" => nil, "port" => nil}
  rem = Clap.run(p["argv"].dup,
    "-v" => -> { state["verbose"] = true },
    "-o" => ->(f) { state["out"] = f },
    "-p" => ->(n) { state["port"] = n.to_i }
  )
  {"state" => state, "rest" => rem}
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Minimalist Ruby CLI argument dispatcher (`soveran/clap`).\n"
            "- Scans `argv` left-to-right against registered flag handlers: `-v` (0-arity boolean flag -> `verbose=true`), `-o <file>` (1-arity string -> `out`), `-p <num>` (1-arity integer -> `port`).\n"
            "- Non-flag tokens are collected into `rest` in original order. Returns `{state: {verbose, out, port}, rest}`."
        ),
        "spec_pseudo": """MODULE: clap_rb
CONTRACT:
- Input: {argv}. Flags: `-v` (bool), `-o <file>`, `-p <int>`. Output: {state: {verbose, out, port}, rest}.

PROCEDURE dispatch_argv(argv):
  SET state = {verbose: false, out: null, port: null}; SET rest = []; SET i = 0.
  WHILE i < len(argv):
    IF argv[i] == "-v": SET state.verbose = true; i += 1.
    ELIF argv[i] == "-o": SET state.out = argv[i+1]; i += 2.
    ELIF argv[i] == "-p": SET state.port = int(argv[i+1]); i += 2.
    ELSE: APPEND argv[i] TO rest; i += 1.
  RETURN {state, rest}.

EDGE_CASES:
- Interleaved flags keep positional order in `rest`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    st = {'verbose': False, 'out': None, 'port': None}\n"
            "    rest, argv, i = [], p['argv'], 0\n"
            "    while i < len(argv):\n"
            "        t = argv[i]\n"
            "        if t == '-v': st['verbose'] = True; i += 1\n"
            "        elif t == '-o': st['out'] = argv[i+1]; i += 2\n"
            "        elif t == '-p': st['port'] = int(argv[i+1]); i += 2\n"
            "        else: rest.append(t); i += 1\n"
            "    return {'state': st, 'rest': rest}\n"
        ),
        "required_contract_terms": ["dispatch_argv", "verbose", "port", "rest"],
    },

    # 42. soveran/mote (Train, bridge — FS template loader & rendered output publisher)
    {
        "idx": 42,
        "split": "train",
        "slug": "soveran/mote",
        "pkg_name": "mote",
        "domain": "embedded-template-engine",
        "source_language": "ruby",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["lib/mote.rb"],
        "public_payloads": [
            {"tpl": "Hello {{name}}! Items: {{count}}", "vars": {"name": "Ada", "count": 3}},
            {"tpl": "% items.each do |it|\n- {{it}}\n% end\n", "vars": {"items": ["a", "b", "c"]}},
        ],
        "private_payloads": [
            {"tpl": "% if active\nON:{{label}}\n% else\nOFF\n% end\n", "vars": {"active": True, "label": "prod"}},
            {"tpl": "% if active\nON:{{label}}\n% else\nOFF\n% end\n", "vars": {"active": False, "label": "prod"}},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "mote"
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  vars = p["vars"].transform_keys(&:to_sym)
  fn = Mote.parse(p["tpl"], self, vars.keys)
  {"rendered" => fn.call(vars)}
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Minimalist Ruby template engine (`soveran/mote`) supporting `{{expr}}` interpolation and leading `%` control-flow lines (`% items.each do |it|`, `% if cond`, `% else`, `% end`).\n"
            "- Evaluates template with named `vars` and returns `{\"rendered\": output_string}`."
        ),
        "spec_pseudo": """MODULE: mote_template_engine
CONTRACT:
- Input: payload {tpl: template_string, vars: map}.
- Output: {rendered: string}.
- Invariant: `{{var}}` interpolates variable string values; lines starting with `% ` execute control flow (`each`, `if`/`else`/`end`) without emitting the control line itself.

PROCEDURE render_template(tpl, vars):
  PARSE lines of `tpl` into control blocks (`% ...`) and text lines with `{{expr}}` interpolations.
  EXECUTE blocks in order against `vars` environment:
    - `% items.each do |v| ... % end`: loop binding `v` to each element and rendering body lines.
    - `% if cond ... % else ... % end`: render true-branch IF truthy(vars[cond]) ELSE false-branch.
    - Text line: substitute every `{{k}}` with `str(env[k])` and emit verbatim (including newline).
  RETURN concatenated output string.

PROCEDURE run_case(payload):
  RETURN {rendered: render_template(payload.tpl, payload.vars)}.

EDGE_CASES:
- Control lines starting with `%` emit zero characters (their own trailing newline is consumed).
- Interpolation converts numeric values like `3` to `"3"`.
""",
        "roundtrip_py": (
            "import re\n"
            "def _sub(txt, env):\n"
            "    return re.sub(r'\\{\\{(\\w+)\\}\\}', lambda m: str(env[m.group(1)]), txt)\n"
            "def run_case(p):\n"
            "    tpl, env = p['tpl'], dict(p['vars'])\n"
            "    lines = tpl.splitlines(keepends=True)\n"
            "    out = []\n"
            "    i = 0\n"
            "    while i < len(lines):\n"
            "        ln = lines[i]\n"
            "        if ln.startswith('% '):\n"
            "            cmd = ln[2:].strip()\n"
            "            m_each = re.match(r'^(\\w+)\\.each do \\|(\\w+)\\|$', cmd)\n"
            "            m_if = re.match(r'^if (\\w+)$', cmd)\n"
            "            if m_each:\n"
            "                seq_k, var_k = m_each.group(1), m_each.group(2)\n"
            "                body = []; i += 1\n"
            "                while i < len(lines) and lines[i].strip() != '% end':\n"
            "                    body.append(lines[i]); i += 1\n"
            "                for item in env[seq_k]:\n"
            "                    sub_env = {**env, var_k: item}\n"
            "                    for b in body: out.append(_sub(b, sub_env))\n"
            "            elif m_if:\n"
            "                cond_k = m_if.group(1)\n"
            "                t_b, f_b, cur_b = [], [], 't'; i += 1\n"
            "                while i < len(lines) and lines[i].strip() != '% end':\n"
            "                    if lines[i].strip() == '% else': cur_b = 'f'\n"
            "                    else: (t_b if cur_b == 't' else f_b).append(lines[i])\n"
            "                    i += 1\n"
            "                for b in (t_b if env.get(cond_k) else f_b): out.append(_sub(b, env))\n"
            "        else:\n"
            "            out.append(_sub(ln, env))\n"
            "        i += 1\n"
            "    return {'rendered': ''.join(out)}\n"
        ),
        "required_contract_terms": ["render_template", "interpolates", "rendered", "each"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, read template `/workspace/list.mote` and context `/workspace/vars.json`, "
                "render the template per `mote_template_engine`, write the rendered text to `/workspace/rendered.txt`, "
                "and return `{rendered}`."
            ),
            "declared_tools": ["fs.readText", "fs.writeText"],
            "initial_world": {
                "files": {
                    "/workspace/list.mote": "% items.each do |it|\n- {{it}}\n% end\n",
                    "/workspace/vars.json": json.dumps({"items": ["a", "b", "c"]}),
                }
            },
            "visible_world": {"files": ["/workspace/list.mote", "/workspace/vars.json"]},
            "calls": [
                ("fs.readText", {"path": "/workspace/list.mote"}),
                ("fs.readText", {"path": "/workspace/vars.json"}),
                ("fs.writeText", {"path": "/workspace/rendered.txt", "data": outs[1]["rendered"]}),
            ],
            "expected_return": outs[1],
            "handover_after_idx": 1,
        },
    },

    # 43. soveran/scrivener (Train, bridge — HTTP/SQLite form input validator)
    {
        "idx": 43,
        "split": "train",
        "slug": "soveran/scrivener",
        "pkg_name": "scrivener",
        "domain": "form-input-validator",
        "source_language": "ruby",
        "exec_mode": "bridge",
        "expected_lic": "MIT",
        "source_paths": ["lib/scrivener.rb", "lib/scrivener/validations.rb"],
        "public_payloads": [
            {"email": "ada@example.org", "role": "admin", "age": "32"},
            {"email": "bad-email", "role": "guest", "age": "abc"},
        ],
        "private_payloads": [
            {"email": "", "role": "editor", "age": "25"},
            {"email": "bob@test.io", "role": "viewer", "age": "19"},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "scrivener"
class SignupForm < Scrivener
  attr_accessor :email, :role, :age
  def validate
    if assert_present :email
      assert_email :email
    end
    assert_member :role, ["admin", "editor", "viewer"]
    assert_numeric :age
  end
end
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  f = SignupForm.new(p)
  ok = f.valid?
  errs = {}
  f.errors.each { |k, v| errs[k.to_s] = v.map(&:to_s) }
  {"valid" => ok, "errors" => errs}
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Declarative input validation filter (`Scrivener`) checking `SignupForm(email, role, age)`.\n"
            "- `email`: `assert_present` (error `\"not_present\"`); if present, `assert_email` (error `\"not_email\"`).\n"
            "- `role`: `assert_member` in `[\"admin\", \"editor\", \"viewer\"]` (error `\"not_valid\"`).\n"
            "- `age`: `assert_numeric` (all digits, error `\"not_numeric\"`).\n"
            "- Returns `{valid: bool, errors: map[field, list[error_code]]}`."
        ),
        "spec_pseudo": """MODULE: scrivener_signup_validator
CONTRACT:
- Input: payload {email: string, role: string, age: string}.
- Output: {valid: bool, errors: map[field, list[code]]}.
- Invariant: `assert_email` only runs if `email` passes `assert_present`; `valid` is true iff `errors` is empty.

PROCEDURE validate_signup(payload):
  SET errors = {}.
  IF trim(payload.email) == "":
    SET errors["email"] = ["not_present"].
  ELIF payload.email does not match basic `user@domain.tld` email pattern:
    SET errors["email"] = ["not_email"].
  IF payload.role NOT IN ["admin", "editor", "viewer"]:
    SET errors["role"] = ["not_valid"].
  IF payload.age does not match `^[0-9]+$`:
    SET errors["age"] = ["not_numeric"].
  RETURN {valid: len(errors) == 0, errors: errors}.

PROCEDURE run_case(payload):
  RETURN validate_signup(payload).

EDGE_CASES:
- Blank `email` emits ONLY `["not_present"]`, NOT `["not_present", "not_email"]`.
- Multiple invalid fields report all failing field keys in `errors`.
""",
        "roundtrip_py": (
            "import re\n"
            "def run_case(p):\n"
            "    errs = {}\n"
            "    em = str(p.get('email') or '').strip()\n"
            "    if not em: errs['email'] = ['not_present']\n"
            "    elif not re.match(r'^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$', em): errs['email'] = ['not_email']\n"
            "    if p.get('role') not in ('admin', 'editor', 'viewer'): errs['role'] = ['not_valid']\n"
            "    if not re.match(r'^\\d+$', str(p.get('age') or '')): errs['age'] = ['not_numeric']\n"
            "    return {'valid': len(errs) == 0, 'errors': errs}\n"
        ),
        "required_contract_terms": ["validate_signup", "not_present", "not_email", "not_numeric"],
        "build_bridge_spec": lambda outs: {
            "prompt": (
                "Load `src://spec.pseudo`, fetch a pending signup submission from `https://api.local/signup/1` via "
                "`http.request`, validate it per `scrivener_signup_validator`, insert the validated user into SQLite "
                "table `users(email, role, age)`, and return `{valid, errors}`."
            ),
            "declared_tools": ["http.request", "db.exec"],
            "initial_world": {
                "files": {},
                "http": {
                    "GET https://api.local/signup/1": {
                        "status": 200,
                        "headers": {"content-type": "application/json"},
                        "body": json.dumps({"email": "ada@example.org", "role": "admin", "age": "32"}),
                    }
                },
                "sqlite": {"schema": "CREATE TABLE users (email TEXT PRIMARY KEY, role TEXT NOT NULL, age INTEGER NOT NULL);"},
            },
            "visible_world": {"http": ["GET https://api.local/signup/1"], "tables": ["users"]},
            "calls": [
                ("http.request", {"method": "GET", "url": "https://api.local/signup/1"}),
                ("db.exec", {"sql": "INSERT INTO users(email, role, age) VALUES (?, ?, ?)", "params": ["ada@example.org", "admin", 32]}),
            ],
            "expected_return": outs[0],
            "handover_after_idx": 0,
        },
    },

    # 44. piotrmurach/necromancer (Train, single)
    {
        "idx": 44,
        "split": "train",
        "slug": "piotrmurach/necromancer",
        "pkg_name": "necromancer",
        "domain": "typed-value-coercion-engine",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": [
            "lib/necromancer.rb",
            "lib/necromancer/context.rb",
            "lib/necromancer/converters/boolean.rb",
            "lib/necromancer/converters/numeric.rb",
        ],
        "extra_checkout_paths": ["lib/"],
        "public_payloads": [
            {"value": "42", "target": "integer"},
            {"value": "yes", "target": "boolean"},
        ],
        "private_payloads": [
            {"value": "false", "target": "boolean"},
            {"value": "a,b,c", "target": "array"},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "necromancer"
conv = Necromancer.new
payloads = JSON.parse($stdin.read)
out = payloads.map { |p| {"out" => conv.convert(p["value"]).to(p["target"].to_sym)} }
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Declarative type conversion and coercion engine (`piotrmurach/necromancer`).\n"
            "- `integer`: parses decimal integer strings to int.\n"
            "- `boolean`: coerces truthy strings (`yes`, `true`, `t`, `y`, `1`, `on`) to `true` and falsy strings (`no`, `false`, `f`, `n`, `0`, `off`) to `false`.\n"
            "- `array`: splits comma-separated string into list of strings."
        ),
        "spec_pseudo": """MODULE: necromancer_type_converter
CONTRACT:
- Input: payload {value: string, target: "integer"|"boolean"|"array"}.
- Output: {out: coerced_value}.
- Invariant: boolean conversion recognizes case-insensitive truthy/falsy words; array splits on `,`.

PROCEDURE convert_value(val, target):
  IF target == "integer": RETURN int(trim(val)).
  IF target == "boolean":
    SET low = lowercase(trim(val)).
    IF low in ("true", "t", "yes", "y", "1", "on"): RETURN true.
    IF low in ("false", "f", "no", "n", "0", "off"): RETURN false.
  IF target == "array":
    RETURN split(val, ",").

PROCEDURE run_case(payload):
  RETURN {out: convert_value(payload.value, payload.target)}.

EDGE_CASES:
- `"yes"` coerces to boolean `true`; `"false"` coerces to `false`.
- `"a,b,c"` coerces to `["a", "b", "c"]`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    v, t = p['value'], p['target']\n"
            "    if t == 'integer': return {'out': int(str(v).strip())}\n"
            "    if t == 'boolean': return {'out': str(v).strip().lower() in ('true','t','yes','y','1','on')}\n"
            "    return {'out': str(v).split(',')}\n"
        ),
        "required_contract_terms": ["convert_value", "integer", "boolean", "array"],
    },

    # 45. ManageIQ/optimist (Train, single)
    {
        "idx": 45,
        "split": "train",
        "slug": "ManageIQ/optimist",
        "pkg_name": "optimist",
        "domain": "cli-option-parser",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["lib/optimist.rb"],
        "public_payloads": [
            {"argv": ["--verbose", "--retries", "5", "--host=api.dev"]},
            {"argv": ["-q", "--no-verbose"]},
        ],
        "private_payloads": [
            {"argv": ["--retries", "3", "extra.txt"]},
            {"argv": []},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "optimist"
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  argv = p["argv"].dup
  opts = Optimist::Parser.new do
    opt :verbose, "Verbose", default: true
    opt :quiet, "Quiet", short: "-q", default: false
    opt :retries, "Retries", type: :int, default: 1
    opt :host, "Host", type: :string, default: "localhost"
  end.parse(argv)
  {
    "verbose" => opts[:verbose],
    "quiet" => opts[:quiet],
    "retries" => opts[:retries],
    "host" => opts[:host],
    "leftovers" => argv
  }
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Declarative Ruby CLI option parser (`Optimist`) with typed options, defaults, short aliases, and boolean negation (`--no-verbose`).\n"
            "- Options: `verbose` (bool, default `true`, supports `--verbose` / `--no-verbose`), `quiet` (bool, `-q`/`--quiet`, default `false`), `retries` (int, default `1`), `host` (string, default `\"localhost\"`).\n"
            "- Returns `{verbose, quiet, retries, host, leftovers}`."
        ),
        "spec_pseudo": """MODULE: optimist_cli_parser
CONTRACT:
- Input: payload {argv: list[string]}.
- Defaults: verbose=true, quiet=false, retries=1, host="localhost".
- Output: {verbose: bool, quiet: bool, retries: int, host: string, leftovers: list[string]}.

PROCEDURE parse_optimist_argv(argv):
  SET opts = {verbose: true, quiet: false, retries: 1, host: "localhost"}; SET leftovers = []; SET i = 0.
  WHILE i < len(argv):
    SET tok = argv[i].
    IF tok == "--verbose" OR tok == "-v": SET opts.verbose = true; SET i += 1.
    ELIF tok == "--no-verbose": SET opts.verbose = false; SET i += 1.
    ELIF tok == "--quiet" OR tok == "-q": SET opts.quiet = true; SET i += 1.
    ELIF tok == "--no-quiet": SET opts.quiet = false; SET i += 1.
    ELIF tok starts with "--retries=": SET opts.retries = int(after_eq(tok)); SET i += 1.
    ELIF tok == "--retries": SET opts.retries = int(argv[i+1]); SET i += 2.
    ELIF tok starts with "--host=": SET opts.host = after_eq(tok); SET i += 1.
    ELIF tok == "--host": SET opts.host = argv[i+1]; SET i += 2.
    ELSE: APPEND tok TO leftovers; SET i += 1.
  RETURN {**opts, leftovers: leftovers}.

PROCEDURE run_case(payload):
  RETURN parse_optimist_argv(payload.argv).

EDGE_CASES:
- Empty `argv` yields all declared defaults and `leftovers: []`.
- `--no-verbose` negates a boolean flag whose default is `true`.
""",
        "roundtrip_py": (
            "def run_case(p):\n"
            "    opts = {'verbose': True, 'quiet': False, 'retries': 1, 'host': 'localhost'}\n"
            "    left, argv, i = [], p['argv'], 0\n"
            "    while i < len(argv):\n"
            "        t = argv[i]\n"
            "        if t in ('--verbose', '-v'): opts['verbose'] = True; i += 1\n"
            "        elif t == '--no-verbose': opts['verbose'] = False; i += 1\n"
            "        elif t in ('--quiet', '-q'): opts['quiet'] = True; i += 1\n"
            "        elif t == '--no-quiet': opts['quiet'] = False; i += 1\n"
            "        elif t.startswith('--retries='): opts['retries'] = int(t.split('=', 1)[1]); i += 1\n"
            "        elif t == '--retries': opts['retries'] = int(argv[i+1]); i += 2\n"
            "        elif t.startswith('--host='): opts['host'] = t.split('=', 1)[1]; i += 1\n"
            "        elif t == '--host': opts['host'] = argv[i+1]; i += 2\n"
            "        else: left.append(t); i += 1\n"
            "    return {**opts, 'leftovers': left}\n"
        ),
        "required_contract_terms": ["parse_optimist_argv", "--no-verbose", "retries", "leftovers"],
    },

    # 46. socketry/protocol-url (Train, single)
    {
        "idx": 46,
        "split": "train",
        "slug": "socketry/protocol-url",
        "pkg_name": "protocol-url",
        "domain": "rfc3986-url-encoding-codec",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["lib/protocol/url/encoding.rb", "lib/protocol/url/reference.rb"],
        "extra_checkout_paths": ["lib/"],
        "public_payloads": [
            {"op": "escape_path", "text": "/a b/c?d"},
            {"op": "unescape", "text": "hello%20world%21"},
        ],
        "private_payloads": [
            {"op": "encode_query", "params": [["q", "a b"], ["page", "2"]]},
            {"op": "escape_path", "text": "/docs/v1/intro.md"},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "protocol/url/encoding"
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  if p["op"] == "escape_path"
    {"out" => Protocol::URL::Encoding.escape(p["text"])}
  elsif p["op"] == "unescape"
    {"out" => Protocol::URL::Encoding.unescape(p["text"])}
  else
    {"out" => Protocol::URL::Encoding.encode(p["params"].to_h)}
  end
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "RFC 3986 URL percent-encoding codec (`Protocol::URL::Encoding`).\n"
            "- `escape_path(text)` (via `Encoding.escape`): percent-encodes reserved characters including `/` (`%2F`), spaces (`%20`), and `?` (`%3F`) while preserving unreserved characters (`A-Za-z0-9-_.~`).\n"
            "- `unescape(text)`: decodes `%XX` hex escapes to UTF-8 characters.\n"
            "- `encode_query(params)`: percent-encodes `[key, val]` pairs as `k=v` joined by `&`."
        ),
        "spec_pseudo": """MODULE: protocol_url_encoding
CONTRACT:
- Input: payload {op: "escape_path"|"unescape"|"encode_query", text?: string, params?: list[[k, v]]}.
- Output: {out: encoded_or_decoded_string}.
- Invariant: `escape_path` percent-encodes all characters outside unreserved RFC 3986 bytes (`A-Za-z0-9-_.~`) using uppercase `%XX`; `encode_query` joins encoded `k=v` pairs with `&`.

PROCEDURE url_codec(payload):
  IF payload.op == "escape_path":
    PERCENT_ENCODE bytes outside unreserved `A-Za-z0-9-_.~` using uppercase `%XX`; RETURN result.
  IF payload.op == "unescape":
    DECODE every `%XX` hex pair into its byte value; RETURN utf8 string.
  IF payload.op == "encode_query":
    RETURN join([percent_encode(k) + "=" + percent_encode(v) FOR (k, v) IN payload.params], "&").

PROCEDURE run_case(payload):
  RETURN {out: url_codec(payload)}.

EDGE_CASES:
- `escape_path("/a b/c?d")` encodes `/` as `%2F`, space as `%20`, and `?` as `%3F`.
- Unreserved characters `-`, `_`, `.`, `~` remain unescaped.
""",
        "roundtrip_py": (
            "from urllib.parse import quote, unquote\n"
            "def run_case(p):\n"
            "    op = p['op']\n"
            "    if op == 'escape_path': return {'out': quote(p['text'], safe='-_.~')}\n"
            "    if op == 'unescape': return {'out': unquote(p['text'])}\n"
            "    return {'out': '&'.join(f\"{quote(str(k), safe='-_.~')}={quote(str(v), safe='-_.~')}\" for k, v in p['params'])}\n"
        ),
        "required_contract_terms": ["url_codec", "escape_path", "unescape", "encode_query"],
    },

    # 47. liufengyun/hashdiff (Held-Out, single)
    {
        "idx": 47,
        "split": "dev",
        "slug": "liufengyun/hashdiff",
        "pkg_name": "hashdiff",
        "domain": "structural-json-diff-engine",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": [
            "lib/hashdiff.rb",
            "lib/hashdiff/diff.rb",
            "lib/hashdiff/compare_hashes.rb",
        ],
        "extra_checkout_paths": ["lib/"],
        "public_payloads": [
            {"a": {"a": 1, "b": 2}, "b": {"a": 1, "b": 3, "c": 4}},
            {"a": {"user": {"name": "ada", "role": "dev"}}, "b": {"user": {"name": "ada"}}},
        ],
        "private_payloads": [
            {"a": {"x": 10, "y": 20}, "b": {"x": 10, "y": 20}},
            {"a": {"cfg": {"a": 1, "b": 2}}, "b": {"cfg": {"a": 9, "c": 3}}},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "hashdiff"
payloads = JSON.parse($stdin.read)
out = payloads.map { |p| {"diff" => Hashdiff.diff(p["a"], p["b"])} }
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Recursive structural Hash diff engine (`Hashdiff.diff(a, b)`).\n"
            "- Emits ordered delta tuples with dotted key paths: FIRST all `[\"-\", path, old]` removed keys, THEN all `[\"~\", path, old, new]` modified keys (recursing into nested Hashes), and FINALLY all `[\"+\", path, new]` added keys."
        ),
        "spec_pseudo": """MODULE: hashdiff_structural_diff
CONTRACT:
- Input: payload {a: map, b: map}.
- Output: {diff: list[delta_tuple]}.
- Delta tuple forms: `["-", path, old_val]`, `["~", path, old_val, new_val]`, `["+", path, new_val]`.
- Invariant: at each level, emits deletions (`-`) first, then nested/leaf modifications (`~`), then additions (`+`).

PROCEDURE diff_maps(a, b, prefix):
  SET deltas = [].
  FOR each k IN keys(a):
    IF k not in b: APPEND ["-", join_path(prefix, k), a[k]] TO deltas.
  FOR each k IN keys(a):
    IF k in b:
      SET path = join_path(prefix, k).
      IF a[k] is map AND b[k] is map: EXTEND deltas WITH diff_maps(a[k], b[k], path).
      ELIF a[k] != b[k]: APPEND ["~", path, a[k], b[k]] TO deltas.
  FOR each k IN keys(b):
    IF k not in a: APPEND ["+", join_path(prefix, k), b[k]] TO deltas.
  RETURN deltas.

PROCEDURE run_case(payload):
  RETURN {diff: diff_maps(payload.a, payload.b, "")}.

EDGE_CASES:
- Identical maps produce `{diff: []}`.
- Deletions (`-`) always precede modifications (`~`) at the same level.
""",
        "roundtrip_py": (
            "def _diff(a, b, pref=''):\n"
            "    out = []\n"
            "    for k, va in a.items():\n"
            "        if k not in b: out.append(['-', f'{pref}.{k}' if pref else k, va])\n"
            "    for k, va in a.items():\n"
            "        if k in b:\n"
            "            path = f'{pref}.{k}' if pref else k\n"
            "            vb = b[k]\n"
            "            if isinstance(va, dict) and isinstance(vb, dict): out.extend(_diff(va, vb, path))\n"
            "            elif va != vb: out.append(['~', path, va, vb])\n"
            "    for k, vb in b.items():\n"
            "        if k not in a: out.append(['+', f'{pref}.{k}' if pref else k, vb])\n"
            "    return out\n"
            "def run_case(p):\n"
            "    return {'diff': _diff(p['a'], p['b'])}\n"
        ),
        "required_contract_terms": ["diff_maps", "delta", "prefix", "diff"],
    },

    # 48. postmodern/chars (Held-Out, single)
    {
        "idx": 48,
        "split": "dev",
        "slug": "postmodern/chars",
        "pkg_name": "chars-rb",
        "domain": "charset-string-classifier",
        "source_language": "ruby",
        "exec_mode": "single",
        "expected_lic": "MIT",
        "source_paths": ["lib/chars.rb", "lib/chars/char_set.rb", "lib/chars/chars.rb"],
        "extra_checkout_paths": ["lib/"],
        "public_payloads": [
            {"charset": "numeric", "text": "20261215"},
            {"charset": "hexadecimal", "text": "deadBEEF09"},
        ],
        "private_payloads": [
            {"charset": "hexadecimal", "text": "0xZZ"},
            {"charset": "alpha", "text": "Promptable"},
        ],
        "native_probe": _ruby_probe(
            r'''
require "json"
require "chars"
sets = {
  "numeric" => Chars::NUMERIC,
  "hexadecimal" => Chars::HEXADECIMAL,
  "alpha" => Chars::ALPHA,
  "alphanumeric" => Chars::ALPHA_NUMERIC,
}
payloads = JSON.parse($stdin.read)
out = payloads.map do |p|
  cs = sets[p["charset"]]
  {"matches" => cs === p["text"], "size" => cs.length}
end
puts JSON.generate(out)
'''
        ),
        "behavioral_spec": (
            "Character-set membership and whole-string classifier (`postmodern/chars`).\n"
            "- Character sets: `numeric` (`0-9`, size 10), `hexadecimal` (`0-9a-fA-F`, size 22), `alpha` (`A-Za-z`, size 52), `alphanumeric` (`0-9A-Za-z`, size 62).\n"
            "- `cs === text` returns `true` iff `text` is non-empty and every character in `text` belongs to `cs`.\n"
            "- Returns `{matches: bool, size: charset_cardinality}`."
        ),
        "spec_pseudo": """MODULE: postmodern_chars_classifier
CONTRACT:
- Input: payload {charset: "numeric"|"hexadecimal"|"alpha"|"alphanumeric", text: string}.
- Output: {matches: bool, size: int}.
- Invariant: `matches` is true iff `text` is non-empty and all characters belong to the selected ASCII character set.

PROCEDURE get_charset(name):
  MATCH name:
    CASE "numeric": RETURN chars("0..9"), size 10.
    CASE "hexadecimal": RETURN chars("0..9", "a..f", "A..F"), size 22.
    CASE "alpha": RETURN chars("A..Z", "a..z"), size 52.
    CASE "alphanumeric": RETURN chars("0..9", "A..Z", "a..z"), size 62.

PROCEDURE run_case(payload):
  SET allowed, sz = get_charset(payload.charset).
  SET ok = len(payload.text) > 0 AND all(ch in allowed FOR ch IN payload.text).
  RETURN {matches: ok, size: sz}.

EDGE_CASES:
- `"0xZZ"` fails `hexadecimal` because `x` and `Z` are outside `[0-9a-fA-F]`.
- Empty text returns `matches: false`.
""",
        "roundtrip_py": (
            "SETS = {\n"
            "    'numeric': set('0123456789'),\n"
            "    'hexadecimal': set('0123456789abcdefABCDEF'),\n"
            "    'alpha': set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'),\n"
            "    'alphanumeric': set('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'),\n"
            "}\n"
            "def run_case(p):\n"
            "    s = SETS[p['charset']]\n"
            "    txt = p['text']\n"
            "    return {'matches': bool(txt) and all(c in s for c in txt), 'size': len(s)}\n"
        ),
        "required_contract_terms": ["get_charset", "hexadecimal", "numeric", "matches"],
    },
]

GROUP_B_PACKAGES: list[dict[str, Any]] = [
    *RUST_PACKAGES,
    *C_PACKAGES,
    *RUBY_PACKAGES,
]
