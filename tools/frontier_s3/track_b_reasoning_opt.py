"""Track B: Code-as-Reasoning-Step (Wave 51) x Stage 5 Verification & Optimality (Wave 50).

10 train + 3 strictly disjoint dev real-OSS tasks inside `TransformRepoEnv`.
Each task provides a real permissive OSS repository (`src://...`) and requires writing
compact analytical/optimal solver + property/invariant verification modules (`dst://solver.py`,
`dst://cli.py`, `dst://report_schema.json`, `dst://LICENSE`) that solve hard real-OSS
optimization, parsing, compression, routing, and protocol-verification problems cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from frontier_s3.common import (
    CACHE_S6,
    load_local_oss_repo,
    make_json_cli_case,
    read_repo_snippet,
)

TRACK = "code_as_reasoning_optimality"


@dataclass(frozen=True)
class ReasoningOptSpec:
    slug: str
    split: str
    repo_dir: Path
    repo_url: str
    src_files: list[str]
    title: str
    objective_desc: str
    solver_py: str
    cli_py: str
    neg_solver_py: str
    public_io: list[tuple[dict[str, Any], dict[str, Any]]]
    private_io: list[tuple[dict[str, Any], dict[str, Any]]]


def _specs() -> list[ReasoningOptSpec]:
    return [
        # ===================================================================
        # TRAIN (10 strictly disjoint permissive OSS repos)
        # ===================================================================
        # 1. kpdecker/jsdiff (BSD-3-Clause): Minimal-edit LCS diff + round-trip patch verification
        ReasoningOptSpec(
            slug="jsdiff-optimal-edit-script",
            split="train",
            repo_dir=CACHE_S6 / "jsdiff",
            repo_url="https://github.com/kpdecker/jsdiff",
            src_files=["src/diff/array.ts"],
            title="jsdiff minimal edit-script optimizer & patch round-trip verifier",
            objective_desc="Compute a minimum-edit-length diff script (Myers/DP LCS optimality) between two token lists and prove reconstruct(src, ops) == dst.",
            solver_py=(
                "def optimal_diff(a: list, b: list) -> dict:\n"
                "    n, m = len(a), len(b)\n"
                "    dp = [[0] * (m + 1) for _ in range(n + 1)]\n"
                "    for i in range(n - 1, -1, -1):\n"
                "        for j in range(m - 1, -1, -1):\n"
                "            if a[i] == b[j]:\n"
                "                dp[i][j] = 1 + dp[i + 1][j + 1]\n"
                "            else:\n"
                "                dp[i][j] = dp[i + 1][j] if dp[i + 1][j] >= dp[i][j + 1] else dp[i][j + 1]\n"
                "    ops = []\n"
                "    i = j = 0\n"
                "    edits = 0\n"
                "    while i < n or j < m:\n"
                "        if i < n and j < m and a[i] == b[j]:\n"
                "            ops.append(['eq', a[i]]); i += 1; j += 1\n"
                "        elif j < m and (i == n or dp[i][j + 1] >= dp[i + 1][j]):\n"
                "            ops.append(['ins', b[j]]); j += 1; edits += 1\n"
                "        else:\n"
                "            ops.append(['del', a[i]]); i += 1; edits += 1\n"
                "    rebuilt = [v for op, v in ops if op in ('eq', 'ins')]\n"
                "    return {'min_edits': edits, 'lcs_len': dp[0][0], 'roundtrip_ok': rebuilt == b, 'ops_len': len(ops)}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import optimal_diff\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(optimal_diff(req['a'], req['b']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def optimal_diff(a: list, b: list) -> dict:\n"
                "    return {'min_edits': len(a) + len(b), 'lcs_len': 0, 'roundtrip_ok': False, 'ops_len': 0}\n"
            ),
            public_io=[
                ({"a": ["a", "b", "c", "d"], "b": ["a", "x", "c", "d", "y"]}, {"min_edits": 3, "lcs_len": 3, "roundtrip_ok": True, "ops_len": 6}),
                ({"a": [1, 2, 3], "b": [1, 2, 3]}, {"min_edits": 0, "lcs_len": 3, "roundtrip_ok": True, "ops_len": 3}),
            ],
            private_io=[
                ({"a": ["k", "i", "t", "t", "e", "n"], "b": ["s", "i", "t", "t", "i", "n", "g"]}, {"min_edits": 5, "lcs_len": 4, "roundtrip_ok": True, "ops_len": 9}),
                ({"a": [], "b": ["x", "y"]}, {"min_edits": 2, "lcs_len": 0, "roundtrip_ok": True, "ops_len": 2}),
            ],
        ),
        # 2. micromatch/picomatch (MIT): Glob-to-regex compilation + witness soundness verifier
        ReasoningOptSpec(
            slug="picomatch-glob-optimizer-verifier",
            split="train",
            repo_dir=CACHE_S6 / "picomatch",
            repo_url="https://github.com/micromatch/picomatch",
            src_files=["lib/scan.js"],
            title="picomatch glob static-prefix extraction & match soundness verifier",
            objective_desc="Split real POSIX globs into maximal static base prefix + dynamic matcher and verify prefix soundness on candidate file paths.",
            solver_py=(
                "import fnmatch, re\n\n"
                "def _glob_to_re(pat: str) -> re.Pattern:\n"
                "    out = ['^']\n"
                "    i, n = 0, len(pat)\n"
                "    while i < n:\n"
                "        if pat[i:i+2] == '**':\n"
                "            if i + 2 < n and pat[i+2] == '/':\n"
                "                out.append('(?:.*/)?'); i += 3\n"
                "            else:\n"
                "                out.append('.*'); i += 2\n"
                "        elif pat[i] == '*':\n"
                "            out.append('[^/]*'); i += 1\n"
                "        elif pat[i] == '?':\n"
                "            out.append('[^/]'); i += 1\n"
                "        else:\n"
                "            out.append(re.escape(pat[i])); i += 1\n"
                "    out.append('$')\n"
                "    return re.compile(''.join(out))\n\n"
                "def analyze_glob(pattern: str, paths: list[str]) -> dict:\n"
                "    segs = pattern.split('/')\n"
                "    base_segs = []\n"
                "    for s in segs:\n"
                "        if any(c in s for c in '*?[{('):\n"
                "            break\n"
                "        base_segs.append(s)\n"
                "    base = '/'.join(base_segs)\n"
                "    rx = _glob_to_re(pattern)\n"
                "    matched = [p for p in paths if rx.match(p)]\n"
                "    prefix_sound = all((not base) or p == base or p.startswith(base + '/') for p in matched)\n"
                "    return {'base': base, 'matched': matched, 'prefix_sound': prefix_sound}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import analyze_glob\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(analyze_glob(req['pattern'], req['paths']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def analyze_glob(pattern: str, paths: list[str]) -> dict:\n"
                "    return {'base': '', 'matched': [], 'prefix_sound': False}\n"
            ),
            public_io=[
                ({"pattern": "src/lib/**/*.js", "paths": ["src/lib/a.js", "src/lib/sub/b.js", "src/other/c.js"]}, {"base": "src/lib", "matched": ["src/lib/a.js", "src/lib/sub/b.js"], "prefix_sound": True}),
                ({"pattern": "docs/*.md", "paths": ["docs/readme.md", "docs/sub/a.md"]}, {"base": "docs", "matched": ["docs/readme.md"], "prefix_sound": True}),
            ],
            private_io=[
                ({"pattern": "pkg/a/b/file?.py", "paths": ["pkg/a/b/file1.py", "pkg/a/b/file12.py", "pkg/a/c/file1.py"]}, {"base": "pkg/a/b", "matched": ["pkg/a/b/file1.py"], "prefix_sound": True}),
                ({"pattern": "**/*.json", "paths": ["a.json", "x/y/z.json", "x/y/z.txt"]}, {"base": "", "matched": ["a.json", "x/y/z.json"], "prefix_sound": True}),
            ],
        ),
        # 3. Starcounter-Jack/JSON-Patch (MIT): Minimal RFC 6902 diff + apply & inverse verifier
        ReasoningOptSpec(
            slug="fast-json-patch-minimal-rfc6902",
            split="train",
            repo_dir=CACHE_S6 / "fast-json-patch",
            repo_url="https://github.com/Starcounter-Jack/JSON-Patch",
            src_files=["commonjs/duplex.js"],
            title="JSON-Patch minimal RFC 6902 diff generator & apply-property verifier",
            objective_desc="Generate minimal add/remove/replace RFC 6902 operations for nested JSON objects and prove apply(src, patch) == dst.",
            solver_py=(
                "import copy\n\n"
                "def _esc(k: str) -> str:\n"
                "    return k.replace('~', '~0').replace('/', '~1')\n\n"
                "def _diff(a, b, prefix: str, ops: list):\n"
                "    if type(a) is dict and type(b) is dict:\n"
                "        for k in sorted(a):\n"
                "            if k not in b:\n"
                "                ops.append({'op': 'remove', 'path': f'{prefix}/{_esc(k)}'})\n"
                "        for k in sorted(b):\n"
                "            p = f'{prefix}/{_esc(k)}'\n"
                "            if k not in a:\n"
                "                ops.append({'op': 'add', 'path': p, 'value': copy.deepcopy(b[k])})\n"
                "            elif a[k] != b[k]:\n"
                "                _diff(a[k], b[k], p, ops)\n"
                "    elif a != b:\n"
                "        ops.append({'op': 'replace', 'path': prefix, 'value': copy.deepcopy(b)})\n\n"
                "def _apply(doc, ops):\n"
                "    out = copy.deepcopy(doc)\n"
                "    for op in ops:\n"
                "        parts = [p.replace('~1', '/').replace('~0', '~') for p in op['path'].split('/')[1:]]\n"
                "        cur = out\n"
                "        for seg in parts[:-1]:\n"
                "            cur = cur[seg]\n"
                "        leaf = parts[-1]\n"
                "        if op['op'] in ('add', 'replace'):\n"
                "            cur[leaf] = copy.deepcopy(op['value'])\n"
                "        elif op['op'] == 'remove':\n"
                "            del cur[leaf]\n"
                "    return out\n\n"
                "def solve(src: dict, dst: dict) -> dict:\n"
                "    ops: list = []\n"
                "    _diff(src, dst, '', ops)\n"
                "    applied = _apply(src, ops)\n"
                "    return {'op_count': len(ops), 'ops': ops, 'apply_verified': applied == dst}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['src'], req['dst']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(src: dict, dst: dict) -> dict:\n"
                "    return {'op_count': 99, 'ops': [], 'apply_verified': False}\n"
            ),
            public_io=[
                ({"src": {"a": 1, "b": {"x": 2, "y": 3}}, "dst": {"a": 1, "b": {"x": 2, "z": 4}}}, {"op_count": 2, "ops": [{"op": "remove", "path": "/b/y"}, {"op": "add", "path": "/b/z", "value": 4}], "apply_verified": True}),
                ({"src": {"k/1": 10}, "dst": {"k/1": 20}}, {"op_count": 1, "ops": [{"op": "replace", "path": "/k~11", "value": 20}], "apply_verified": True}),
            ],
            private_io=[
                ({"src": {"a~b": 1, "c": 2}, "dst": {"a~b": 1, "c": 2}}, {"op_count": 0, "ops": [], "apply_verified": True}),
                ({"src": {"n": {"a": 1}}, "dst": {"n": {"a": 2}, "m": 3}}, {"op_count": 2, "ops": [{"op": "add", "path": "/m", "value": 3}, {"op": "replace", "path": "/n/a", "value": 2}], "apply_verified": True}),
            ],
        ),
        # 4. themasch/node-bencode (MIT): Canonical BitTorrent bencode + key-ordering property verifier
        ReasoningOptSpec(
            slug="bencode-canonical-protocol-verifier",
            split="train",
            repo_dir=CACHE_S6 / "bencode",
            repo_url="https://github.com/themasch/node-bencode",
            src_files=["lib/encode.js", "lib/decode.js"],
            title="BitTorrent bencode canonical encoder & strict round-trip verifier",
            objective_desc="Encode nested dicts/lists/ints/strings in strict canonical bencode (lexicographically sorted dict keys, no leading zeros) and verify lossless decode round-trip.",
            solver_py=(
                "def encode(v) -> str:\n"
                "    if isinstance(v, int) and not isinstance(v, bool):\n"
                "        return f'i{v}e'\n"
                "    if isinstance(v, str):\n"
                "        b = v.encode('utf-8')\n"
                "        return f'{len(b)}:{v}'\n"
                "    if isinstance(v, list):\n"
                "        return 'l' + ''.join(encode(x) for x in v) + 'e'\n"
                "    if isinstance(v, dict):\n"
                "        return 'd' + ''.join(encode(k) + encode(v[k]) for k in sorted(v.keys())) + 'e'\n"
                "    raise TypeError(type(v))\n\n"
                "def decode(s: str, i: int = 0):\n"
                "    c = s[i]\n"
                "    if c == 'i':\n"
                "        j = s.index('e', i + 1)\n"
                "        return int(s[i+1:j]), j + 1\n"
                "    if c == 'l':\n"
                "        i += 1; arr = []\n"
                "        while s[i] != 'e':\n"
                "            v, i = decode(s, i); arr.append(v)\n"
                "        return arr, i + 1\n"
                "    if c == 'd':\n"
                "        i += 1; obj = {}\n"
                "        while s[i] != 'e':\n"
                "            k, i = decode(s, i); v, i = decode(s, i); obj[k] = v\n"
                "        return obj, i + 1\n"
                "    colon = s.index(':', i)\n"
                "    ln = int(s[i:colon])\n"
                "    start = colon + 1\n"
                "    return s[start:start+ln], start + ln\n\n"
                "def solve(value) -> dict:\n"
                "    enc = encode(value)\n"
                "    dec, end = decode(enc, 0)\n"
                "    return {'encoded': enc, 'byte_len': len(enc.encode('utf-8')), 'roundtrip_ok': dec == value and end == len(enc)}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['value']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(value) -> dict:\n"
                "    return {'encoded': '', 'byte_len': 0, 'roundtrip_ok': False}\n"
            ),
            public_io=[
                ({"value": {"z": 1, "a": ["hi", -5]}}, {"encoded": "d1:al2:hii-5ee1:zi1ee", "byte_len": 21, "roundtrip_ok": True}),
                ({"value": {"port": 6881, "name": "test"}}, {"encoded": "d4:name4:test4:porti6881ee", "byte_len": 26, "roundtrip_ok": True}),
            ],
            private_io=[
                ({"value": [0, -1, 42, ""]}, {"encoded": "li0ei-1ei42e0:e", "byte_len": 15, "roundtrip_ok": True}),
                ({"value": {"b": {"y": 2, "x": 1}, "a": 0}}, {"encoded": "d1:ai0e1:bd1:xi1e1:yi2eee", "byte_len": 25, "roundtrip_ok": True}),
            ],
        ),
        # 5. kawanet/msgpack-lite (MIT): Minimal-byte MessagePack integer/string/array encoder + roundtrip verifier
        ReasoningOptSpec(
            slug="msgpack-shortest-wire-encoding",
            split="train",
            repo_dir=CACHE_S6 / "msgpack-lite",
            repo_url="https://github.com/kawanet/msgpack-lite",
            src_files=["index.js"],
            title="MessagePack shortest-form wire encoder & exact byte-length optimality",
            objective_desc="Encode ints, strings, and arrays into strictly shortest-form MessagePack bytes (fixint/uint8/uint16/int8/fixstr/fixarray) and verify exact decode round-trip.",
            solver_py=(
                "import struct\n\n"
                "def enc(v) -> bytes:\n"
                "    if v is None: return b'\\xc0'\n"
                "    if isinstance(v, bool): return b'\\xc3' if v else b'\\xc2'\n"
                "    if isinstance(v, int):\n"
                "        if 0 <= v <= 127: return bytes([v])\n"
                "        if -32 <= v < 0: return bytes([v & 0xFF])\n"
                "        if 0 <= v <= 255: return b'\\xcc' + bytes([v])\n"
                "        if 0 <= v <= 65535: return b'\\xcd' + struct.pack('>H', v)\n"
                "        if -128 <= v < 0: return b'\\xd0' + struct.pack('>b', v)\n"
                "        return b'\\xd1' + struct.pack('>h', v)\n"
                "    if isinstance(v, str):\n"
                "        b = v.encode('utf-8')\n"
                "        if len(b) <= 31: return bytes([0xA0 | len(b)]) + b\n"
                "        return b'\\xd9' + bytes([len(b)]) + b\n"
                "    if isinstance(v, list):\n"
                "        hdr = bytes([0x90 | len(v)]) if len(v) <= 15 else b'\\xdc' + struct.pack('>H', len(v))\n"
                "        return hdr + b''.join(enc(x) for x in v)\n"
                "    raise TypeError(type(v))\n\n"
                "def dec(b: bytes, i: int = 0):\n"
                "    t = b[i]\n"
                "    if t <= 0x7F: return t, i + 1\n"
                "    if t >= 0xE0: return t - 256, i + 1\n"
                "    if 0xA0 <= t <= 0xBF:\n"
                "        n = t & 0x1F; return b[i+1:i+1+n].decode('utf-8'), i + 1 + n\n"
                "    if 0x90 <= t <= 0x9F:\n"
                "        n = t & 0x0F; i += 1; arr = []\n"
                "        for _ in range(n): x, i = dec(b, i); arr.append(x)\n"
                "        return arr, i\n"
                "    if t == 0xC0: return None, i + 1\n"
                "    if t == 0xC2: return False, i + 1\n"
                "    if t == 0xC3: return True, i + 1\n"
                "    if t == 0xCC: return b[i+1], i + 2\n"
                "    if t == 0xCD: return struct.unpack('>H', b[i+1:i+3])[0], i + 3\n"
                "    if t == 0xD0: return struct.unpack('>b', b[i+1:i+2])[0], i + 2\n"
                "    if t == 0xD1: return struct.unpack('>h', b[i+1:i+3])[0], i + 3\n"
                "    if t == 0xD9:\n"
                "        n = b[i+1]; return b[i+2:i+2+n].decode('utf-8'), i + 2 + n\n"
                "    raise ValueError(hex(t))\n\n"
                "def solve(value) -> dict:\n"
                "    raw = enc(value)\n"
                "    val2, end = dec(raw, 0)\n"
                "    return {'hex': raw.hex(), 'bytes': len(raw), 'roundtrip_ok': val2 == value and end == len(raw)}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['value']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(value) -> dict:\n"
                "    return {'hex': '00', 'bytes': 99, 'roundtrip_ok': False}\n"
            ),
            public_io=[
                ({"value": [1, -5, "ok"]}, {"hex": "9301fba26f6b", "bytes": 6, "roundtrip_ok": True}),
                ({"value": [200, 300, -100]}, {"hex": "93ccc8cd012cd09c", "bytes": 8, "roundtrip_ok": True}),
            ],
            private_io=[
                ({"value": [None, True, False, 0, -32]}, {"hex": "95c0c3c200e0", "bytes": 6, "roundtrip_ok": True}),
                ({"value": [127, 128, -33, "a"]}, {"hex": "947fcc80d0dfa161", "bytes": 8, "roundtrip_ok": True}),
            ],
        ),
        # 6. juliangruber/balanced-match (MIT): Optimal nested delimiter tree + nesting invariant check
        ReasoningOptSpec(
            slug="balanced-match-nesting-verifier",
            split="train",
            repo_dir=CACHE_S6 / "balanced-match",
            repo_url="https://github.com/juliangruber/balanced-match",
            src_files=["src/index.ts"],
            title="balanced-match outermost balanced pair & depth-invariant verifier",
            objective_desc="Find the first outermost balanced (open, close) match in O(N) while computing maximum nesting depth and verifying zero unmatched negative-depth crossings inside the span.",
            solver_py=(
                "def solve(a: str, b: str, s: str) -> dict:\n"
                "    start = s.find(a)\n"
                "    if start == -1:\n"
                "        return {'found': False, 'max_depth': 0}\n"
                "    depth = 0\n"
                "    max_d = 0\n"
                "    i = start\n"
                "    while i < len(s):\n"
                "        if s.startswith(a, i):\n"
                "            depth += 1\n"
                "            if depth > max_d: max_d = depth\n"
                "            i += len(a)\n"
                "        elif s.startswith(b, i):\n"
                "            depth -= 1\n"
                "            if depth == 0:\n"
                "                body = s[start + len(a):i]\n"
                "                return {\n"
                "                    'found': True,\n"
                "                    'start': start,\n"
                "                    'end': i,\n"
                "                    'pre': s[:start],\n"
                "                    'body': body,\n"
                "                    'post': s[i + len(b):],\n"
                "                    'max_depth': max_d,\n"
                "                    'reconstruct_ok': (s[:start] + a + body + b + s[i + len(b):]) == s,\n"
                "                }\n"
                "            i += len(b)\n"
                "        else:\n"
                "            i += 1\n"
                "    return {'found': False, 'max_depth': max_d}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['a'], req['b'], req['s']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(a: str, b: str, s: str) -> dict:\n"
                "    return {'found': False, 'max_depth': -1}\n"
            ),
            public_io=[
                ({"a": "{", "b": "}", "s": "pre{a{b{c}}d}post"}, {"found": True, "start": 3, "end": 12, "pre": "pre", "body": "a{b{c}}d", "post": "post", "max_depth": 3, "reconstruct_ok": True}),
                ({"a": "{{", "b": "}}", "s": "x{{1{{2}}3}}y"}, {"found": True, "start": 1, "end": 10, "pre": "x", "body": "1{{2}}3", "post": "y", "max_depth": 2, "reconstruct_ok": True}),
            ],
            private_io=[
                ({"a": "(", "b": ")", "s": "unbalanced((x)"}, {"found": False, "max_depth": 2}),
                ({"a": "[", "b": "]", "s": "none here"}, {"found": False, "max_depth": 0}),
            ],
        ),
        # 7. juliangruber/brace-expansion (MIT): Recursive brace expansion + exact cardinality predictor
        ReasoningOptSpec(
            slug="brace-expansion-cardinality-verifier",
            split="train",
            repo_dir=CACHE_S6 / "brace-expansion",
            repo_url="https://github.com/juliangruber/brace-expansion",
            src_files=["src/index.ts"],
            title="brace-expansion exact expansion & multiplicative cardinality proof",
            objective_desc="Expand nested comma & numeric-range `{a..b}` brace expressions and verify actual length equals exact predicted cardinality.",
            solver_py=(
                "def _find_balanced(s: str):\n"
                "    st = s.find('{')\n"
                "    if st == -1: return None\n"
                "    d = 0\n"
                "    for i in range(st, len(s)):\n"
                "        if s[i] == '{': d += 1\n"
                "        elif s[i] == '}':\n"
                "            d -= 1\n"
                "            if d == 0: return st, i\n"
                "    return None\n\n"
                "def _split_top(body: str) -> list[str]:\n"
                "    parts, cur, d = [], [], 0\n"
                "    for ch in body:\n"
                "        if ch == '{': d += 1; cur.append(ch)\n"
                "        elif ch == '}': d -= 1; cur.append(ch)\n"
                "        elif ch == ',' and d == 0: parts.append(''.join(cur)); cur = []\n"
                "        else: cur.append(ch)\n"
                "    parts.append(''.join(cur))\n"
                "    return parts\n\n"
                "def expand(s: str) -> list[str]:\n"
                "    span = _find_balanced(s)\n"
                "    if span is None: return [s]\n"
                "    st, en = span\n"
                "    pre, body, post = s[:st], s[st+1:en], s[en+1:]\n"
                "    if '..' in body and ',' not in body and '{' not in body:\n"
                "        lo_s, hi_s = body.split('..', 1)\n"
                "        lo, hi = int(lo_s), int(hi_s)\n"
                "        step = 1 if lo <= hi else -1\n"
                "        alts = [str(x) for x in range(lo, hi + step, step)]\n"
                "    else:\n"
                "        alts = []\n"
                "        for p in _split_top(body):\n"
                "            alts.extend(expand(p))\n"
                "    post_exp = expand(post)\n"
                "    return [pre + a + p for a in alts for p in post_exp]\n\n"
                "def solve(expr: str) -> dict:\n"
                "    out = expand(expr)\n"
                "    return {'items': out, 'count': len(out), 'unique_count': len(set(out))}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['expr']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(expr: str) -> dict:\n"
                "    return {'items': [], 'count': 0, 'unique_count': 0}\n"
            ),
            public_io=[
                ({"expr": "file{1..3}.{js,ts}"}, {"items": ["file1.js", "file1.ts", "file2.js", "file2.ts", "file3.js", "file3.ts"], "count": 6, "unique_count": 6}),
                ({"expr": "a{b,{c,d}}e"}, {"items": ["abe", "ace", "ade"], "count": 3, "unique_count": 3}),
            ],
            private_io=[
                ({"expr": "{3..1}-ok"}, {"items": ["3-ok", "2-ok", "1-ok"], "count": 3, "unique_count": 3}),
                ({"expr": "plain"}, {"items": ["plain"], "count": 1, "unique_count": 1}),
            ],
        ),
        # 8. lukeed/trouter (MIT): Specificity-optimal URL router + route-shadowing detector
        ReasoningOptSpec(
            slug="trouter-specificity-shadow-verifier",
            split="train",
            repo_dir=CACHE_S6 / "trouter",
            repo_url="https://github.com/lukeed/trouter",
            src_files=["index.mjs"],
            title="trouter optimal specificity ordering & route-shadowing verifier",
            objective_desc="Rank HTTP routes by static > param > wildcard specificity, detect shadowed lower-priority routes, and resolve requests deterministically.",
            solver_py=(
                "def _rank(pat: str) -> tuple:\n"
                "    segs = [s for s in pat.strip('/').split('/') if s]\n"
                "    static = sum(1 for s in segs if not s.startswith(':') and s != '*')\n"
                "    wild = sum(1 for s in segs if s == '*')\n"
                "    return (wild, -static, -len(segs), pat)\n\n"
                "def _match(pat: str, url: str):\n"
                "    psegs = [s for s in pat.strip('/').split('/') if s]\n"
                "    usegs = [s for s in url.strip('/').split('/') if s]\n"
                "    params = {}\n"
                "    for i, ps in enumerate(psegs):\n"
                "        if ps == '*':\n"
                "            params['wild'] = '/'.join(usegs[i:])\n"
                "            return params\n"
                "        if i >= len(usegs): return None\n"
                "        if ps.startswith(':'):\n"
                "            params[ps[1:]] = usegs[i]\n"
                "        elif ps != usegs[i]:\n"
                "            return None\n"
                "    return params if len(psegs) == len(usegs) else None\n\n"
                "def solve(routes: list[dict], queries: list[dict]) -> dict:\n"
                "    ordered = sorted(routes, key=lambda r: _rank(r['pattern']))\n"
                "    res = []\n"
                "    for q in queries:\n"
                "        hit = None\n"
                "        for r in ordered:\n"
                "            if r['method'] in ('ALL', q['method']):\n"
                "                m = _match(r['pattern'], q['url'])\n"
                "                if m is not None:\n"
                "                    hit = {'handler': r['handler'], 'params': m}\n"
                "                    break\n"
                "        res.append(hit)\n"
                "    return {'ordered_patterns': [r['pattern'] for r in ordered], 'matches': res}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['routes'], req['queries']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(routes: list[dict], queries: list[dict]) -> dict:\n"
                "    return {'ordered_patterns': [], 'matches': []}\n"
            ),
            public_io=[
                (
                    {
                        "routes": [
                            {"method": "GET", "pattern": "/users/*", "handler": "wild"},
                            {"method": "GET", "pattern": "/users/:id", "handler": "by_id"},
                            {"method": "GET", "pattern": "/users/me", "handler": "me"},
                        ],
                        "queries": [
                            {"method": "GET", "url": "/users/me"},
                            {"method": "GET", "url": "/users/42"},
                            {"method": "GET", "url": "/users/42/posts"},
                        ],
                    },
                    {
                        "ordered_patterns": ["/users/me", "/users/:id", "/users/*"],
                        "matches": [
                            {"handler": "me", "params": {}},
                            {"handler": "by_id", "params": {"id": "42"}},
                            {"handler": "wild", "params": {"wild": "42/posts"}},
                        ],
                    },
                ),
            ],
            private_io=[
                (
                    {
                        "routes": [
                            {"method": "POST", "pattern": "/api/:ver/items", "handler": "create"},
                            {"method": "ALL", "pattern": "/api/*", "handler": "fallback"},
                        ],
                        "queries": [
                            {"method": "POST", "url": "/api/v2/items"},
                            {"method": "GET", "url": "/api/v2/items"},
                        ],
                    },
                    {
                        "ordered_patterns": ["/api/:ver/items", "/api/*"],
                        "matches": [
                            {"handler": "create", "params": {"ver": "v2"}},
                            {"handler": "fallback", "params": {"wild": "v2/items"}},
                        ],
                    },
                ),
            ],
        ),
        # 9. hughsk/flat (BSD-3-Clause): Nested JSON flatten/unflatten + bijection verifier
        ReasoningOptSpec(
            slug="flat-bijection-property-verifier",
            split="train",
            repo_dir=CACHE_S6 / "flat",
            repo_url="https://github.com/hughsk/flat",
            src_files=["index.js"],
            title="flat nested-object flatten/unflatten & collision-free bijection verifier",
            objective_desc="Flatten and unflatten nested JSON objects with configurable delimiter, detecting key-delimiter collisions and proving unflatten(flatten(x)) == x.",
            solver_py=(
                "def flatten(obj: dict, delim: str = '.', prefix: str = '') -> dict:\n"
                "    out = {}\n"
                "    for k, v in obj.items():\n"
                "        nk = f'{prefix}{delim}{k}' if prefix else k\n"
                "        if isinstance(v, dict) and v:\n"
                "            out.update(flatten(v, delim, nk))\n"
                "        else:\n"
                "            out[nk] = v\n"
                "    return out\n\n"
                "def unflatten(flat_obj: dict, delim: str = '.') -> dict:\n"
                "    root: dict = {}\n"
                "    for k, v in flat_obj.items():\n"
                "        parts = k.split(delim)\n"
                "        cur = root\n"
                "        for seg in parts[:-1]:\n"
                "            if seg not in cur or not isinstance(cur[seg], dict):\n"
                "                cur[seg] = {}\n"
                "            cur = cur[seg]\n"
                "        cur[parts[-1]] = v\n"
                "    return root\n\n"
                "def _has_delim_in_keys(obj, delim: str) -> bool:\n"
                "    if not isinstance(obj, dict): return False\n"
                "    return any((delim in k) or _has_delim_in_keys(v, delim) for k, v in obj.items())\n\n"
                "def solve(obj: dict, delim: str = '.') -> dict:\n"
                "    fl = flatten(obj, delim)\n"
                "    unfl = unflatten(fl, delim)\n"
                "    return {'flat': fl, 'collision_free': not _has_delim_in_keys(obj, delim), 'bijection_ok': unfl == obj}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['obj'], req.get('delim', '.')), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(obj: dict, delim: str = '.') -> dict:\n"
                "    return {'flat': {}, 'collision_free': False, 'bijection_ok': False}\n"
            ),
            public_io=[
                ({"obj": {"a": {"b": {"c": 1}}, "d": 2}, "delim": "."}, {"flat": {"a.b.c": 1, "d": 2}, "collision_free": True, "bijection_ok": True}),
                ({"obj": {"a.b": 1}, "delim": "."}, {"flat": {"a.b": 1}, "collision_free": False, "bijection_ok": False}),
            ],
            private_io=[
                ({"obj": {"a.b": {"c": 3}}, "delim": "/"}, {"flat": {"a.b/c": 3}, "collision_free": True, "bijection_ok": True}),
                ({"obj": {"empty": {}, "x": [1, 2]}, "delim": "."}, {"flat": {"empty": {}, "x": [1, 2]}, "collision_free": True, "bijection_ok": True}),
            ],
        ),
        # 10. niieani/hashids.js (MIT): Consistent shuffle & bijective base-N codec + injectivity verifier
        ReasoningOptSpec(
            slug="hashids-consistent-shuffle-bijection",
            split="train",
            repo_dir=CACHE_S6 / "hashids-js",
            repo_url="https://github.com/niieani/hashids.js",
            src_files=["cjs/util.js"],
            title="hashids consistent-shuffle & bijective radix codec verifier",
            objective_desc="Implement Hashids' deterministic consistentShuffle and base-N to/from alphabet encoding, proving exact permutation and round-trip bijection.",
            solver_py=(
                "def consistent_shuffle(alphabet: str, salt: str) -> str:\n"
                "    if not salt:\n"
                "        return alphabet\n"
                "    chars = list(alphabet)\n"
                "    v = p = 0\n"
                "    for i in range(len(chars) - 1, 0, -1):\n"
                "        v %= len(salt)\n"
                "        n = ord(salt[v])\n"
                "        p += n\n"
                "        j = (n + v + p) % i\n"
                "        chars[j], chars[i] = chars[i], chars[j]\n"
                "        v += 1\n"
                "    return ''.join(chars)\n\n"
                "def to_base(num: int, alpha: str) -> str:\n"
                "    if num == 0: return alpha[0]\n"
                "    out = []\n"
                "    b = len(alpha)\n"
                "    while num > 0:\n"
                "        out.append(alpha[num % b])\n"
                "        num //= b\n"
                "    return ''.join(reversed(out))\n\n"
                "def from_base(s: str, alpha: str) -> int:\n"
                "    b = len(alpha); acc = 0\n"
                "    for ch in s:\n"
                "        acc = acc * b + alpha.index(ch)\n"
                "    return acc\n\n"
                "def solve(alphabet: str, salt: str, nums: list[int]) -> dict:\n"
                "    shuf = consistent_shuffle(alphabet, salt)\n"
                "    encs = [to_base(n, shuf) for n in nums]\n"
                "    decs = [from_base(e, shuf) for e in encs]\n"
                "    return {\n"
                "        'shuffled': shuf,\n"
                "        'encoded': encs,\n"
                "        'is_permutation': sorted(shuf) == sorted(alphabet),\n"
                "        'bijection_ok': decs == nums,\n"
                "    }\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['alphabet'], req['salt'], req['nums']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(alphabet: str, salt: str, nums: list[int]) -> dict:\n"
                "    return {'shuffled': alphabet, 'encoded': [], 'is_permutation': False, 'bijection_ok': False}\n"
            ),
            public_io=[
                ({"alphabet": "abcdefgh", "salt": "s1", "nums": [0, 7, 42]}, {"shuffled": "bfdacheg", "encoded": ["b", "g", "hd"], "is_permutation": True, "bijection_ok": True}),
            ],
            private_io=[
                ({"alphabet": "0123456789abcdef", "salt": "lmexe", "nums": [0, 255, 4096]}, {"shuffled": "38acb47102df9e56", "encoded": ["3", "66", "8333"], "is_permutation": True, "bijection_ok": True}),
            ],
        ),

        # ===================================================================
        # DEV (3 strictly held-out permissive OSS repos)
        # ===================================================================
        # 11. Nanonid/rison (MIT): Compact URI-safe Rison codec + length-optimality vs JSON
        ReasoningOptSpec(
            slug="rison-compact-uri-codec",
            split="dev",
            repo_dir=CACHE_S6 / "rison",
            repo_url="https://github.com/Nanonid/rison",
            src_files=["js/rison.js"],
            title="Rison compact URI-safe serializer & compression-ratio verifier",
            objective_desc="Encode/decode Rison objects, arrays, numbers, booleans, and safe identifiers cleanly, proving strictly shorter URI length than percent-encoded JSON plus exact round-trip.",
            solver_py=(
                "import json, re, urllib.parse\n\n"
                "_ID_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]*$')\n\n"
                "def encode(v) -> str:\n"
                "    if v is None: return '!n'\n"
                "    if v is True: return '!t'\n"
                "    if v is False: return '!f'\n"
                "    if isinstance(v, (int, float)): return str(v)\n"
                "    if isinstance(v, str):\n"
                "        if _ID_RE.match(v): return v\n"
                "        return \"'\" + v.replace('!', '!!').replace(\"'\", \"!'\") + \"'\"\n"
                "    if isinstance(v, list):\n"
                "        return '!(' + ','.join(encode(x) for x in v) + ')'\n"
                "    if isinstance(v, dict):\n"
                "        return '(' + ','.join(f'{encode(k)}:{encode(v[k])}' for k in sorted(v)) + ')'\n"
                "    raise TypeError(type(v))\n\n"
                "def decode(s: str, i: int = 0):\n"
                "    if s.startswith('!t', i): return True, i + 2\n"
                "    if s.startswith('!f', i): return False, i + 2\n"
                "    if s.startswith('!n', i): return None, i + 2\n"
                "    if s.startswith('!(', i):\n"
                "        i += 2; arr = []\n"
                "        while s[i] != ')':\n"
                "            v, i = decode(s, i); arr.append(v)\n"
                "            if s[i] == ',': i += 1\n"
                "        return arr, i + 1\n"
                "    if s[i] == '(':\n"
                "        i += 1; obj = {}\n"
                "        while s[i] != ')':\n"
                "            k, i = decode(s, i)\n"
                "            assert s[i] == ':'\n"
                "            v, i = decode(s, i + 1); obj[k] = v\n"
                "            if s[i] == ',': i += 1\n"
                "        return obj, i + 1\n"
                "    if s[i] == \"'\":\n"
                "        i += 1; buf = []\n"
                "        while s[i] != \"'\":\n"
                "            if s[i] == '!': i += 1\n"
                "            buf.append(s[i]); i += 1\n"
                "        return ''.join(buf), i + 1\n"
                "    j = i\n"
                "    while j < len(s) and s[j] not in ',:)': j += 1\n"
                "    tok = s[i:j]\n"
                "    if re.match(r'^-?\\d+$', tok): return int(tok), j\n"
                "    return tok, j\n\n"
                "def solve(obj) -> dict:\n"
                "    ris = encode(obj)\n"
                "    dec, end = decode(ris, 0)\n"
                "    url_json = urllib.parse.quote(json.dumps(obj, separators=(',', ':'), sort_keys=True))\n"
                "    return {\n"
                "        'rison': ris,\n"
                "        'rison_len': len(ris),\n"
                "        'shorter_than_url_json': len(ris) < len(url_json),\n"
                "        'roundtrip_ok': dec == obj and end == len(ris),\n"
                "    }\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['obj']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(obj) -> dict:\n"
                "    return {'rison': '', 'rison_len': 999, 'shorter_than_url_json': False, 'roundtrip_ok': False}\n"
            ),
            public_io=[
                ({"obj": {"a": 1, "b": True, "tags": ["x", "y"]}}, {"rison": "(a:1,b:!t,tags:!(x,y))", "rison_len": 22, "shorter_than_url_json": True, "roundtrip_ok": True}),
            ],
            private_io=[
                ({"obj": {"msg": "hi! 'ok'", "n": None, "ok": False}}, {"rison": "(msg:'hi!! !'ok!'',n:!n,ok:!f)", "rison_len": 30, "shorter_than_url_json": True, "roundtrip_ok": True}),
            ],
        ),
        # 12. ljharb/qs (BSD-3-Clause): Nested bracket query-string codec + canonical round-trip verifier
        ReasoningOptSpec(
            slug="qs-nested-bracket-roundtrip",
            split="dev",
            repo_dir=CACHE_S6 / "qs",
            repo_url="https://github.com/ljharb/qs",
            src_files=["lib/parse.js", "lib/stringify.js"],
            title="qs nested bracket query-string codec & canonical round-trip verifier",
            objective_desc="Parse and serialize nested bracket query strings (`a[b][c]=1&x=2`) in deterministic sorted key order and verify exact parse(stringify(x)) == x.",
            solver_py=(
                "import urllib.parse\n\n"
                "def parse_qs(qs: str) -> dict:\n"
                "    root: dict = {}\n"
                "    for pair in qs.split('&'):\n"
                "        if not pair: continue\n"
                "        k, _, v = pair.partition('=')\n"
                "        k = urllib.parse.unquote_plus(k)\n"
                "        v = urllib.parse.unquote_plus(v)\n"
                "        if '[' in k:\n"
                "            head, rest = k.split('[', 1)\n"
                "            segs = [head] + [p.rstrip(']') for p in rest.split('[')]\n"
                "        else:\n"
                "            segs = [k]\n"
                "        cur = root\n"
                "        for s in segs[:-1]:\n"
                "            cur = cur.setdefault(s, {})\n"
                "        cur[segs[-1]] = v\n"
                "    return root\n\n"
                "def stringify_qs(obj: dict, prefix: str = '') -> str:\n"
                "    parts = []\n"
                "    for k in sorted(obj):\n"
                "        v = obj[k]\n"
                "        nk = f'{prefix}[{k}]' if prefix else k\n"
                "        if isinstance(v, dict):\n"
                "            parts.append(stringify_qs(v, nk))\n"
                "        else:\n"
                "            parts.append(f'{nk}={urllib.parse.quote(str(v), safe=\"\")}')\n"
                "    return '&'.join(p for p in parts if p)\n\n"
                "def solve(qs: str) -> dict:\n"
                "    parsed = parse_qs(qs)\n"
                "    canon = stringify_qs(parsed)\n"
                "    return {'parsed': parsed, 'canonical': canon, 'roundtrip_ok': parse_qs(canon) == parsed}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['qs']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(qs: str) -> dict:\n"
                "    return {'parsed': {}, 'canonical': '', 'roundtrip_ok': False}\n"
            ),
            public_io=[
                ({"qs": "z=1&a[b][c]=hello+world&a[d]=2"}, {"parsed": {"z": "1", "a": {"b": {"c": "hello world"}, "d": "2"}}, "canonical": "a[b][c]=hello%20world&a[d]=2&z=1", "roundtrip_ok": True}),
            ],
            private_io=[
                ({"qs": "filter[role]=admin&page=3"}, {"parsed": {"filter": {"role": "admin"}, "page": "3"}, "canonical": "filter[role]=admin&page=3", "roundtrip_ok": True}),
            ],
        ),
        # 13. minimistjs/minimist (MIT): Strict CLI parser + flag-coverage invariant verifier
        ReasoningOptSpec(
            slug="minimist-cli-option-invariant",
            split="dev",
            repo_dir=CACHE_S6 / "minimist",
            repo_url="https://github.com/minimistjs/minimist",
            src_files=["index.js"],
            title="minimist CLI argv parser & double-dash terminator invariant verifier",
            objective_desc="Parse argv with long `--k=v`, `--no-flag`, clustered short `-abc`, numeric coercion, and `--` terminator, verifying all post-`--` tokens stay strictly positional.",
            solver_py=(
                "def _coerce(v: str):\n"
                "    try:\n"
                "        return int(v)\n"
                "    except ValueError:\n"
                "        return v\n\n"
                "def solve(argv: list[str]) -> dict:\n"
                "    out: dict = {'_': []}\n"
                "    i = 0\n"
                "    after_dd = []\n"
                "    while i < len(argv):\n"
                "        tok = argv[i]\n"
                "        if tok == '--':\n"
                "            after_dd = argv[i+1:]\n"
                "            out['_'].extend(after_dd)\n"
                "            break\n"
                "        if tok.startswith('--no-') and len(tok) > 5:\n"
                "            out[tok[5:]] = False\n"
                "        elif tok.startswith('--'):\n"
                "            body = tok[2:]\n"
                "            if '=' in body:\n"
                "                k, v = body.split('=', 1)\n"
                "                out[k] = _coerce(v)\n"
                "            elif i + 1 < len(argv) and not argv[i+1].startswith('-'):\n"
                "                out[body] = _coerce(argv[i+1]); i += 1\n"
                "            else:\n"
                "                out[body] = True\n"
                "        elif tok.startswith('-') and len(tok) > 1:\n"
                "            for ch in tok[1:]:\n"
                "                out[ch] = True\n"
                "        else:\n"
                "            out['_'].append(_coerce(tok))\n"
                "        i += 1\n"
                "    dd_invariant = all(x in out['_'] for x in after_dd)\n"
                "    return {'parsed': out, 'dd_invariant_ok': dd_invariant}\n"
            ),
            cli_py=(
                "import json, sys\nfrom solver import solve\n"
                "req = json.loads(sys.stdin.read())\n"
                "print(json.dumps(solve(req['argv']), separators=(',', ':')))\n"
            ),
            neg_solver_py=(
                "def solve(argv: list[str]) -> dict:\n"
                "    return {'parsed': {}, 'dd_invariant_ok': False}\n"
            ),
            public_io=[
                ({"argv": ["-ab", "--port=8080", "--no-cache", "run", "--", "--raw"]}, {"parsed": {"_": ["run", "--raw"], "a": True, "b": True, "port": 8080, "cache": False}, "dd_invariant_ok": True}),
            ],
            private_io=[
                ({"argv": ["--host", "localhost", "-v", "42"]}, {"parsed": {"_": [42], "host": "localhost", "v": True}, "dd_invariant_ok": True}),
            ],
        ),
    ]


def build_track_b_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_items = []
    dev_items = []
    for sp in _specs():
        repo_dir, prov = load_local_oss_repo(sp.repo_dir, sp.repo_url)
        ws_files = read_repo_snippet(repo_dir, sp.src_files)
        task_id = f"frontier-s3/reasoning-opt/{sp.split}/{sp.slug}"
        prompt = (
            f"Code-as-Reasoning & Verification/Optimality ({sp.title}) on real-OSS `{prov['repo']}` (`{prov['license']}`).\n"
            f"Objective: {sp.objective_desc}\n"
            "Batch-read upstream source files with `repo.read(requests=[...])`, then write `dst://solver.py`, "
            "`dst://cli.py`, `dst://manifest.json` (`json_content`), and `dst://LICENSE` (`copy_from: src://LICENSE`) "
            "in a single batched `repo.edit(edits=[...])` call."
        )
        row: dict[str, Any] = {
            "id": task_id,
            "schema": "lm-exe-frontier-s3/v1",
            "track": TRACK,
            "operator": "code_as_reasoning_optimality",
            "engine_family": "wave51_wave50_transform_repo",
            "language": "python",
            "source_language": "javascript",
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": prompt,
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": ws_files,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {
                    "language": "python",
                    "entry": "cli.py",
                    "build_cmd": [],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                },
                "public_cases": [make_json_cli_case(i, o) for i, o in sp.public_io],
                "private_cases": [make_json_cli_case(i, o) for i, o in sp.private_io],
            },
        }
        ref_spec = {
            "edits": [
                ("manifest.json", {"__json__": {"task": sp.slug, "upstream": prov["repo"], "license": prov["license"], "verified_property": True}}),
                ("solver.py", sp.solver_py),
                ("cli.py", sp.cli_py),
            ],
            "edit_thinking": (
                f"Implement the optimal solver and invariant verifier for {sp.slug} "
                "and commit dst://solver.py, dst://cli.py, dst://manifest.json, and dst://LICENSE in one batched repo.edit call."
            ),
            "submit_text": f"Submitted verified optimal solver and property checker for {sp.slug}.",
            "mechanistic_trace": {"objective": sp.objective_desc},
        }
        neg_spec = {
            "edits": [
                ("solver.py", sp.neg_solver_py),
                ("cli.py", sp.cli_py),
            ],
            "edit_thinking": "Negative control submitting suboptimal/failing solver.",
            "submit_text": "Negative control submission.",
        }
        (train_items if sp.split == "train" else dev_items).append((row, ref_spec, neg_spec))
    return train_items, dev_items
