#!/usr/bin/env python3
"""Wave 29B Python 3 Real-OSS Function-Boundary Task Catalog (30 Train / 9 Eval).

Strictly repo-disjoint:
  Train (10 repos x 3 = 30):
    1. mahmoud/boltons        (boltons/mathutils.py, boltons/strutils.py, boltons/iterutils.py)
    2. Suor/funcy             (funcy/seqs.py, funcy/colls.py, funcy/tree.py)
    3. pallets/itsdangerous   (src/itsdangerous/encoding.py, src/itsdangerous/signer.py)
    4. jmespath/jmespath.py   (jmespath/lexer.py, jmespath/parser.py, jmespath/visitor.py)
    5. pypa/packaging         (src/packaging/version.py, src/packaging/utils.py, src/packaging/specifiers.py)
    6. python-hyper/hpack     (src/hpack/hpack.py, src/hpack/huffman.py)
    7. python-hyper/hyperframe (src/hyperframe/frame.py, src/hyperframe/flags.py)
    8. kjd/idna               (idna/core.py)
    9. andialbrecht/sqlparse  (sqlparse/lexer.py, sqlparse/sql.py, sqlparse/filters/tokens.py)
   10. pyeve/cerberus         (cerberus/validator.py, cerberus/utils.py)

  Eval (4 repos: 3 + 2 + 2 + 2 = 9):
    1. lepture/mistune        (src/mistune/util.py, src/mistune/inline_parser.py)
    2. msiemens/tinydb        (tinydb/queries.py, tinydb/operations.py)
    3. sdispater/tomlkit      (tomlkit/_utils.py, tomlkit/parser.py)
    4. python-hyper/h11       (h11/_receivebuffer.py, h11/_readers.py, h11/_state.py)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PY_REPO_PATHS: dict[str, Path] = {
    "mahmoud/boltons": Path("/tmp/py-oss-repos-65k/boltons"),
    "Suor/funcy": Path("/tmp/py-oss-repos-65k/funcy"),
    "pallets/itsdangerous": Path("/tmp/py-oss-repos-65k/itsdangerous"),
    "jmespath/jmespath.py": Path("/tmp/py-oss-repos-65k/jmespath.py"),
    "pypa/packaging": Path("/tmp/py-oss-repos-65k/packaging"),
    "python-hyper/hpack": Path("/tmp/py-oss-repos-65k-batch2/hpack"),
    "python-hyper/hyperframe": Path("/tmp/py-oss-repos-65k-batch2/hyperframe"),
    "kjd/idna": Path("/tmp/py-oss-repos-65k-batch2/idna"),
    "andialbrecht/sqlparse": Path("/tmp/py-oss-repos-65k/sqlparse"),
    "pyeve/cerberus": Path("/tmp/py-oss-repos-65k-batch2/cerberus"),
    # Eval (4)
    "lepture/mistune": Path("/tmp/py-oss-repos-65k/mistune"),
    "msiemens/tinydb": Path("/tmp/py-oss-repos-65k-batch2/tinydb"),
    "sdispater/tomlkit": Path("/tmp/py-oss-repos-65k/tomlkit"),
    "python-hyper/h11": Path("/tmp/py-oss-repos-65k/h11"),
}


@dataclass
class PyTaskSpec:
    task_id: str
    split: str
    oss_repo: str
    family: str
    description: str
    prompt_files: list[str]         # relative paths inside repo shown verbatim in prompt
    observed_functions: list[str]
    target_files: list[str]         # basenames matched in sys.setprofile
    setup_code: str
    run_code: str


def repo_dir_for(oss_repo: str) -> Path:
    return PY_REPO_PATHS[oss_repo]


def sys_path_for(oss_repo: str) -> str:
    d = PY_REPO_PATHS[oss_repo]
    if (d / "src").is_dir():
        return str(d / "src")
    return str(d)


def load_py_prompt_files(spec: PyTaskSpec) -> dict[str, str]:
    rdir = repo_dir_for(spec.oss_repo)
    out: dict[str, str] = {}
    for rel in spec.prompt_files:
        p = rdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Python OSS file {p}")
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
    return out


def get_py_specs() -> list[PyTaskSpec]:
    specs: list[PyTaskSpec] = []

    # ------------------------------------------------------------------
    # TRAIN REPO 1: mahmoud/boltons (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-boltons-math",
        split="train",
        oss_repo="mahmoud/boltons",
        family="py-boltons-math",
        description="boltons.mathutils clamp, ceil, floor, and Bits bitwise operations",
        prompt_files=["boltons/mathutils.py"],
        observed_functions=["clamp", "ceil", "floor", "as_hex", "as_bin"],
        target_files=["mathutils.py"],
        setup_code="from boltons.mathutils import clamp, ceil, floor, Bits",
        run_code=(
            "a = clamp(25, 0, 16)\n"
            "b = ceil(11, [1, 5, 10, 20])\n"
            "c = floor(11, [1, 5, 10, 20])\n"
            "bits = Bits(a + b + c)\n"
            "return [a, b, c, bits.as_hex(), bits.as_bin()]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-boltons-str",
        split="train",
        oss_repo="mahmoud/boltons",
        family="py-boltons-str",
        description="boltons.strutils camel2under, under2camel, slugify, and ordinalize pipeline",
        prompt_files=["boltons/strutils.py"],
        observed_functions=["camel2under", "under2camel", "slugify", "ordinalize", "pluralize"],
        target_files=["strutils.py"],
        setup_code="from boltons.strutils import camel2under, under2camel, slugify, ordinalize, pluralize",
        run_code=(
            "s1 = camel2under('HTTPResponseCode')\n"
            "s2 = under2camel(s1)\n"
            "s3 = slugify('Wave 29B: Boundary Check!')\n"
            "s4 = ordinalize(23)\n"
            "s5 = pluralize('index')\n"
            "return [s1, s2, s3, s4, s5]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-boltons-iter",
        split="train",
        oss_repo="mahmoud/boltons",
        family="py-boltons-iter",
        description="boltons.iterutils chunked, windowed, unique, and remap boundaries",
        prompt_files=["boltons/iterutils.py"],
        observed_functions=["chunked", "windowed", "unique", "partition"],
        target_files=["iterutils.py"],
        setup_code="from boltons.iterutils import chunked, windowed, unique, partition",
        run_code=(
            "u = unique([3, 1, 4, 1, 5, 9, 2, 6, 5])\n"
            "ch = chunked(u, 3)\n"
            "win = windowed([10, 20, 30, 40], 2)\n"
            "evens, odds = partition(u, key=lambda x: x % 2 == 0)\n"
            "return [u, ch, win, evens, odds]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 2: Suor/funcy (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-funcy-seqs",
        split="train",
        oss_repo="Suor/funcy",
        family="py-funcy-seqs",
        description="funcy.seqs lflatten, ldistinct, take, lchunks, and lwithout boundaries",
        prompt_files=["funcy/seqs.py"],
        observed_functions=["lflatten", "ldistinct", "take", "lchunks", "lwithout"],
        target_files=["seqs.py"],
        setup_code="from funcy.seqs import lflatten, ldistinct, take, lchunks, lwithout",
        run_code=(
            "flat = lflatten([1, [2, 3], [2, [4, 5]]])\n"
            "uniq = ldistinct(flat)\n"
            "head = take(4, uniq)\n"
            "rem = lwithout(uniq, 2, 4)\n"
            "ch = lchunks(2, head)\n"
            "return [uniq, head, rem, ch]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-funcy-colls",
        split="train",
        oss_repo="Suor/funcy",
        family="py-funcy-colls",
        description="funcy.colls merge, project, omit, and walk_values dictionary pipeline",
        prompt_files=["funcy/colls.py"],
        observed_functions=["merge", "project", "omit", "walk_values", "flip"],
        target_files=["colls.py"],
        setup_code="from funcy.colls import merge, project, omit, walk_values, flip",
        run_code=(
            "m = merge({'a': 1, 'b': 2}, {'b': 20, 'c': 3})\n"
            "p = project(m, ['a', 'c'])\n"
            "o = omit(m, ['a'])\n"
            "w = walk_values(lambda v: v * 2, o)\n"
            "f = flip(p)\n"
            "return [m, w, f]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-funcy-tree",
        split="train",
        oss_repo="Suor/funcy",
        family="py-funcy-tree",
        description="funcy.tree tree_leaves and tree_nodes recursive traversal boundaries",
        prompt_files=["funcy/tree.py"],
        observed_functions=["itertree", "tree_leaves", "lmap_tree"],
        target_files=["tree.py"],
        setup_code="from funcy.tree import tree_leaves, tree_nodes",
        run_code=(
            "t = [1, [2, [3, 4]], 5]\n"
            "leaves = list(tree_leaves(t))\n"
            "t2 = [10, [20, 30]]\n"
            "leaves2 = list(tree_leaves(t2))\n"
            "return [leaves, leaves2]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 3: pallets/itsdangerous (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-itsd-encoding",
        split="train",
        oss_repo="pallets/itsdangerous",
        family="py-itsdangerous-enc",
        description="itsdangerous.encoding int_to_bytes, bytes_to_int, and base64 roundtrip",
        prompt_files=["src/itsdangerous/encoding.py"],
        observed_functions=["want_bytes", "int_to_bytes", "bytes_to_int", "base64_encode", "base64_decode"],
        target_files=["encoding.py"],
        setup_code="from itsdangerous.encoding import int_to_bytes, bytes_to_int, base64_encode, base64_decode",
        run_code=(
            "raw = int_to_bytes(65537)\n"
            "b64 = base64_encode(raw)\n"
            "dec = base64_decode(b64)\n"
            "num = bytes_to_int(dec)\n"
            "return [raw.hex(), b64.decode(), num]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-itsd-signer",
        split="train",
        oss_repo="pallets/itsdangerous",
        family="py-itsdangerous-signer",
        description="itsdangerous.Signer key derivation, signing, and unsigning boundaries",
        prompt_files=["src/itsdangerous/encoding.py", "src/itsdangerous/signer.py"],
        observed_functions=["derive_key", "get_signature", "sign", "verify_signature", "unsign"],
        target_files=["signer.py"],
        setup_code="import hashlib\nfrom itsdangerous.signer import Signer\ns = Signer('secret-29b', salt='auth', digest_method=hashlib.sha256)",
        run_code=(
            "signed = s.sign('payload-42')\n"
            "unsigned = s.unsign(signed)\n"
            "return [signed.decode(), unsigned.decode()]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-itsd-serializer",
        split="train",
        oss_repo="pallets/itsdangerous",
        family="py-itsdangerous-signer",
        description="itsdangerous.URLSafeSerializer dump/load with base64 and signature boundaries",
        prompt_files=["src/itsdangerous/encoding.py", "src/itsdangerous/url_safe.py"],
        observed_functions=["base64_encode", "base64_decode", "dump_payload", "load_payload"],
        target_files=["encoding.py", "url_safe.py"],
        setup_code="import hashlib\nfrom itsdangerous.url_safe import URLSafeSerializer\nser = URLSafeSerializer('k-29b', salt='s', signer_kwargs={'digest_method': hashlib.sha256})",
        run_code=(
            "tok = ser.dumps({'id': 7, 'ok': True})\n"
            "obj = ser.loads(tok)\n"
            "return [tok, obj]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 4: jmespath/jmespath.py (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-jmes-lexer",
        split="train",
        oss_repo="jmespath/jmespath.py",
        family="py-jmespath",
        description="jmespath.Lexer tokenization helper boundaries on filter/index expression",
        prompt_files=["jmespath/lexer.py"],
        observed_functions=["_consume_number", "_consume_raw_string_literal", "_match_or_else", "_consume_literal"],
        target_files=["lexer.py"],
        setup_code="from jmespath.lexer import Lexer\nlex = Lexer()",
        run_code=(
            "toks = list(lex.tokenize(\"items[12].name == 'ok' && active == `true`\"))\n"
            "return [[t['type'], t['value']] for t in toks]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-jmes-search",
        split="train",
        oss_repo="jmespath/jmespath.py",
        family="py-jmespath",
        description="jmespath TreeInterpreter visitor boundaries on projection and filter query",
        prompt_files=["jmespath/visitor.py"],
        observed_functions=["visit_field", "visit_subexpression", "visit_filter_projection", "visit_comparator", "visit_literal"],
        target_files=["visitor.py"],
        setup_code="import jmespath\nexpr = jmespath.compile('users[?age > `20`].name')",
        run_code=(
            "data = {'users': [{'name': 'Ada', 'age': 28}, {'name': 'Bob', 'age': 17}, {'name': 'Cy', 'age': 31}]}\n"
            "return expr.search(data)"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-jmes-funcs",
        split="train",
        oss_repo="jmespath/jmespath.py",
        family="py-jmespath",
        description="jmespath built-in functions (sort, reverse, join, length) evaluation boundaries",
        prompt_files=["jmespath/functions.py"],
        observed_functions=["_func_sort", "_func_reverse", "_func_join", "_func_length", "_func_max"],
        target_files=["functions.py"],
        setup_code="import jmespath",
        run_code=(
            "data = {'tags': ['c', 'a', 'b'], 'nums': [4, 19, 7]}\n"
            "r1 = jmespath.search(\"join('-', reverse(sort(tags)))\", data)\n"
            "r2 = jmespath.search('length(nums)', data)\n"
            "r3 = jmespath.search('max(nums)', data)\n"
            "return [r1, r2, r3]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 5: pypa/packaging (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-pkg-version",
        split="train",
        oss_repo="pypa/packaging",
        family="py-packaging",
        description="packaging.version parsing prerelease, local segment, and cmpkey boundaries",
        prompt_files=["src/packaging/version.py"],
        observed_functions=["_parse_letter_version", "_parse_local_version", "_cmpkey"],
        target_files=["version.py"],
        setup_code="from packaging.version import Version",
        run_code=(
            "v1 = Version('1.2.3rc1+dev.4')\n"
            "v2 = Version('1.2.3.post2')\n"
            "return [str(v1), str(v2), v1 < v2]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-pkg-specifier",
        split="train",
        oss_repo="pypa/packaging",
        family="py-packaging",
        description="packaging.specifiers compatible (~=) and range comparisons boundaries",
        prompt_files=["src/packaging/specifiers.py"],
        observed_functions=["_compare_compatible", "_compare_greater_than_equal", "_compare_less_than", "contains"],
        target_files=["specifiers.py"],
        setup_code="from packaging.specifiers import SpecifierSet\nss = SpecifierSet('~=2.3.1,<2.5')",
        run_code=(
            "vs = ['2.3.0', '2.3.4', '2.4.9', '2.5.0']\n"
            "return [ss.contains(v) for v in vs]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-pkg-utils",
        split="train",
        oss_repo="pypa/packaging",
        family="py-packaging",
        description="packaging.utils canonicalize_name, canonicalize_version, and wheel filename parsing",
        prompt_files=["src/packaging/utils.py"],
        observed_functions=["canonicalize_name", "canonicalize_version", "parse_wheel_filename", "parse_sdist_filename"],
        target_files=["utils.py"],
        setup_code="from packaging.utils import canonicalize_name, canonicalize_version, parse_wheel_filename, parse_sdist_filename",
        run_code=(
            "n = canonicalize_name('My__Cool.Pkg')\n"
            "cv = canonicalize_version('1.0.0')\n"
            "wname, wver, _, _ = parse_wheel_filename('demo_lib-2.1.0-py3-none-any.whl')\n"
            "sname, sver = parse_sdist_filename('demo-lib-2.1.0.tar.gz')\n"
            "return [n, cv, wname, str(wver), sname, str(sver)]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 6: python-hyper/hpack (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hpack-int",
        split="train",
        oss_repo="python-hyper/hpack",
        family="py-hpack",
        description="hpack RFC 7541 prefix-integer encode_integer and decode_integer boundaries",
        prompt_files=["src/hpack/hpack.py"],
        observed_functions=["encode_integer", "decode_integer"],
        target_files=["hpack.py"],
        setup_code="from hpack.hpack import encode_integer, decode_integer",
        run_code=(
            "out = []\n"
            "for val, bits in [(10, 5), (1337, 5), (42, 8)]:\n"
            "    enc = bytes(encode_integer(val, bits))\n"
            "    dec, consumed = decode_integer(enc, bits)\n"
            "    out.append([enc.hex(), dec, consumed])\n"
            "return out"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hpack-huffman",
        split="train",
        oss_repo="python-hyper/hpack",
        family="py-hpack",
        description="hpack HuffmanEncoder and Decoder string compression boundaries",
        prompt_files=["src/hpack/huffman.py", "src/hpack/hpack.py"],
        observed_functions=["encode", "_encode_literal", "encode_integer"],
        target_files=["huffman.py", "hpack.py"],
        setup_code="from hpack.hpack import Encoder\nenc = Encoder()",
        run_code=(
            "raw = enc.encode([(':method', 'GET'), (':path', '/v1'), ('x-id', '7')], huffman=True)\n"
            "return [raw.hex(), len(raw)]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hpack-roundtrip",
        split="train",
        oss_repo="python-hyper/hpack",
        family="py-hpack",
        description="hpack Encoder + Decoder roundtrip with dynamic header table indexing",
        prompt_files=["src/hpack/hpack.py"],
        observed_functions=["_encode_indexed", "_encode_indexed_literal", "_decode_indexed", "_decode_literal_header", "encode", "decode"],
        target_files=["hpack.py"],
        setup_code="from hpack.hpack import Encoder, Decoder\nenc = Encoder()\ndec = Decoder()",
        run_code=(
            "b1 = enc.encode([(':method', 'POST'), ('x-tok', 'abc')], huffman=False)\n"
            "h1 = dec.decode(b1)\n"
            "b2 = enc.encode([(':method', 'POST'), ('x-tok', 'abc')], huffman=False)\n"
            "h2 = dec.decode(b2)\n"
            "return [len(b1), len(b2), h2]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 7: python-hyper/hyperframe (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hframe-data",
        split="train",
        oss_repo="python-hyper/hyperframe",
        family="py-hyperframe",
        description="hyperframe HTTP/2 DataFrame serialize and parse_frame_header roundtrip",
        prompt_files=["src/hyperframe/frame.py"],
        observed_functions=["serialize_body", "serialize", "parse_frame_header", "parse_flags", "parse_body"],
        target_files=["frame.py"],
        setup_code="from hyperframe.frame import DataFrame, Frame",
        run_code=(
            "f = DataFrame(stream_id=3, data=b'hello', flags=['END_STREAM'])\n"
            "raw = f.serialize()\n"
            "parsed, length = Frame.parse_frame_header(memoryview(raw[:9]))\n"
            "parsed.parse_body(memoryview(raw[9:9+length]))\n"
            "return [raw.hex(), parsed.stream_id, parsed.data.decode(), sorted(parsed.flags)]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hframe-settings",
        split="train",
        oss_repo="python-hyper/hyperframe",
        family="py-hyperframe",
        description="hyperframe HTTP/2 SettingsFrame and PingFrame serialize/parse boundaries",
        prompt_files=["src/hyperframe/frame.py"],
        observed_functions=["serialize_body", "serialize", "parse_frame_header", "parse_body"],
        target_files=["frame.py"],
        setup_code="from hyperframe.frame import SettingsFrame, PingFrame, Frame",
        run_code=(
            "sf = SettingsFrame(settings={SettingsFrame.MAX_CONCURRENT_STREAMS: 64})\n"
            "r1 = sf.serialize()\n"
            "p1, l1 = Frame.parse_frame_header(memoryview(r1[:9]))\n"
            "p1.parse_body(memoryview(r1[9:9+l1]))\n"
            "pf = PingFrame(flags=['ACK'], opaque_data=b'12345678')\n"
            "r2 = pf.serialize()\n"
            "return [dict(p1.settings), r2.hex()]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-hframe-window",
        split="train",
        oss_repo="python-hyper/hyperframe",
        family="py-hyperframe",
        description="hyperframe HTTP/2 WindowUpdateFrame and RstStreamFrame boundaries",
        prompt_files=["src/hyperframe/frame.py"],
        observed_functions=["serialize_body", "serialize", "parse_frame_header", "parse_body"],
        target_files=["frame.py"],
        setup_code="from hyperframe.frame import WindowUpdateFrame, RstStreamFrame, Frame",
        run_code=(
            "wf = WindowUpdateFrame(stream_id=5, window_increment=4096)\n"
            "rw = wf.serialize()\n"
            "pw, lw = Frame.parse_frame_header(memoryview(rw[:9]))\n"
            "pw.parse_body(memoryview(rw[9:9+lw]))\n"
            "rf = RstStreamFrame(stream_id=5, error_code=2)\n"
            "rr = rf.serialize()\n"
            "return [pw.window_increment, rr.hex()]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 8: kjd/idna (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-idna-encode",
        split="train",
        oss_repo="kjd/idna",
        family="py-kjd-idna",
        description="kjd/idna A-label Punycode encoding boundaries on internationalized domain",
        prompt_files=["idna/core.py"],
        observed_functions=["_punycode", "alabel", "valid_label_length", "encode"],
        target_files=["core.py"],
        setup_code="import idna",
        run_code=(
            "a1 = idna.encode('bücher.example')\n"
            "a2 = idna.encode('café.org')\n"
            "return [a1.decode(), a2.decode()]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-idna-decode",
        split="train",
        oss_repo="kjd/idna",
        family="py-kjd-idna",
        description="kjd/idna U-label decoding and roundtrip boundaries",
        prompt_files=["idna/core.py"],
        observed_functions=["ulabel", "alabel", "valid_label_length", "decode"],
        target_files=["core.py"],
        setup_code="import idna",
        run_code=(
            "u1 = idna.decode('xn--bcher-kva.example')\n"
            "u2 = idna.decode('xn--caf-dma.org')\n"
            "return [u1, u2]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-idna-uts46",
        split="train",
        oss_repo="kjd/idna",
        family="py-kjd-idna",
        description="kjd/idna UTS46 normalization + Punycode encode + decode roundtrip",
        prompt_files=["idna/core.py"],
        observed_functions=["uts46_remap", "_punycode", "alabel", "ulabel", "encode", "decode"],
        target_files=["core.py"],
        setup_code="import idna",
        run_code=(
            "enc = idna.encode('MÜNCHEN.DE', uts46=True)\n"
            "dec = idna.decode(enc)\n"
            "return [enc.decode(), dec]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 9: andialbrecht/sqlparse (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-sqlparse-split",
        split="train",
        oss_repo="andialbrecht/sqlparse",
        family="py-sqlparse",
        description="sqlparse statement splitting and statement type classification boundaries",
        prompt_files=["sqlparse/__init__.py", "sqlparse/sql.py"],
        observed_functions=["split", "parse", "get_type"],
        target_files=["__init__.py", "sql.py"],
        setup_code="import sqlparse",
        run_code=(
            "stmts = sqlparse.split('SELECT a FROM t; INSERT INTO t VALUES (1);')\n"
            "types = [sqlparse.parse(s)[0].get_type() for s in stmts]\n"
            "return [stmts, types]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-sqlparse-format",
        split="train",
        oss_repo="andialbrecht/sqlparse",
        family="py-sqlparse",
        description="sqlparse keyword case formatting, comment stripping, and identifier case boundaries",
        prompt_files=["sqlparse/__init__.py", "sqlparse/filters/others.py"],
        observed_functions=["format", "process"],
        target_files=["__init__.py", "others.py"],
        setup_code="import sqlparse",
        run_code=(
            "q1 = sqlparse.format('select id, name from users -- note\\nwhere id = 1', keyword_case='upper', strip_comments=True)\n"
            "q2 = sqlparse.format('update t set x=2', keyword_case='upper')\n"
            "return [q1.strip(), q2]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-sqlparse-tokens",
        split="train",
        oss_repo="andialbrecht/sqlparse",
        family="py-sqlparse",
        description="sqlparse Identifier extraction (get_real_name, get_alias) boundaries",
        prompt_files=["sqlparse/sql.py"],
        observed_functions=["get_type", "get_real_name", "get_alias", "has_alias"],
        target_files=["sql.py"],
        setup_code="import sqlparse\nfrom sqlparse.sql import Identifier\nstmt = sqlparse.parse('SELECT u.email AS mail, count FROM users AS u')[0]",
        run_code=(
            "ids = [t for t in stmt.tokens if isinstance(t, Identifier)]\n"
            "out = [[i.get_real_name(), i.get_alias(), i.has_alias()] for i in ids]\n"
            "return [stmt.get_type(), out]"
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 10: pyeve/cerberus (3 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-cerberus-valid",
        split="train",
        oss_repo="pyeve/cerberus",
        family="py-cerberus",
        description="cerberus Validator min, max, and allowed constraint boundaries",
        prompt_files=["cerberus/validator.py"],
        observed_functions=["validate", "_validate_min", "_validate_max", "_validate_allowed"],
        target_files=["validator.py"],
        setup_code=(
            "from cerberus import Validator\n"
            "v = Validator({'age': {'type': 'integer', 'min': 18, 'max': 99}, 'role': {'type': 'string', 'allowed': ['admin', 'user']}})"
        ),
        run_code=(
            "ok1 = v.validate({'age': 25, 'role': 'user'})\n"
            "ok2 = v.validate({'age': 12, 'role': 'guest'})\n"
            "return [ok1, ok2, sorted(v.errors.keys())]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-cerberus-norm",
        split="train",
        oss_repo="pyeve/cerberus",
        family="py-cerberus",
        description="cerberus Validator coercion and default value normalization boundaries",
        prompt_files=["cerberus/validator.py"],
        observed_functions=["normalized", "_normalize_coerce", "_normalize_default_fields", "_validate_type"],
        target_files=["validator.py"],
        setup_code=(
            "from cerberus import Validator\n"
            "v = Validator({'port': {'type': 'integer', 'coerce': int}, 'host': {'type': 'string', 'default': 'localhost'}})"
        ),
        run_code=(
            "d1 = v.normalized({'port': '8080'})\n"
            "d2 = v.normalized({'port': '443', 'host': 'db'})\n"
            "return [d1, d2]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-tr-cerberus-regex",
        split="train",
        oss_repo="pyeve/cerberus",
        family="py-cerberus",
        description="cerberus Validator regex, minlength, and required field boundaries",
        prompt_files=["cerberus/validator.py"],
        observed_functions=["validate", "_validate_regex", "_validate_minlength", "_validate_required_fields"],
        target_files=["validator.py"],
        setup_code=(
            "from cerberus import Validator\n"
            "v = Validator({'code': {'type': 'string', 'required': True, 'minlength': 4, 'regex': '^[A-Z]+[0-9]+$'}})"
        ),
        run_code=(
            "r1 = v.validate({'code': 'AB12'})\n"
            "r2 = v.validate({'code': 'a1'})\n"
            "r3 = v.validate({})\n"
            "return [r1, r2, r3]"
        ),
    ))

    # ==================================================================
    # EVAL REPO 1: lepture/mistune (3 tasks)
    # ==================================================================
    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-mistune-util",
        split="eval",
        oss_repo="lepture/mistune",
        family="py-eval-mistune",
        description="mistune.util escape, escape_url, striptags, and expand_tab boundaries",
        prompt_files=["src/mistune/util.py"],
        observed_functions=["escape", "escape_url", "striptags", "expand_tab", "unikey"],
        target_files=["util.py"],
        setup_code="from mistune.util import escape, escape_url, striptags, expand_tab, unikey",
        run_code=(
            "a = escape('<a href=\"x\">1 & 2</a>')\n"
            "b = escape_url('https://ex.io/a b?q=1&2')\n"
            "c = striptags('<p>Hello <b>World</b></p>')\n"
            "d = expand_tab('\\thi')\n"
            "e = unikey('  Ref   Link  ')\n"
            "return [a, b, c, d, e]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-mistune-inline",
        split="eval",
        oss_repo="lepture/mistune",
        family="py-eval-mistune",
        description="mistune Markdown inline parsing (codespan, link, text) boundaries",
        prompt_files=["src/mistune/util.py", "src/mistune/inline_parser.py"],
        observed_functions=["parse_codespan", "parse_link", "escape", "escape_url"],
        target_files=["util.py", "inline_parser.py"],
        setup_code="import mistune\nmd = mistune.create_markdown()",
        run_code=(
            "html = md('Use `x < 2` at [docs](https://ex.io/a b)')\n"
            "return html.strip()"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-mistune-block",
        split="eval",
        oss_repo="lepture/mistune",
        family="py-eval-mistune",
        description="mistune Markdown block parsing (heading, thematic break, codespan) boundaries",
        prompt_files=["src/mistune/block_parser.py", "src/mistune/util.py"],
        observed_functions=["parse_atx_heading", "parse_thematic_break", "parse_fenced_code", "escape"],
        target_files=["block_parser.py", "util.py"],
        setup_code="import mistune\nmd = mistune.create_markdown()",
        run_code=(
            "html = md('# Title\\n\\n---\\n\\n```py\\nx = 1 < 2\\n```')\n"
            "return html.strip()"
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 2: msiemens/tinydb (2 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-tinydb-query",
        split="eval",
        oss_repo="msiemens/tinydb",
        family="py-eval-tinydb",
        description="tinydb Query evaluation, insert, search, and update boundaries in MemoryStorage",
        prompt_files=["tinydb/table.py", "tinydb/operations.py"],
        observed_functions=["insert", "search", "update", "count"],
        target_files=["table.py"],
        setup_code=(
            "from tinydb import TinyDB, Query\n"
            "from tinydb.storages import MemoryStorage\n"
            "from tinydb.operations import increment\n"
            "db = TinyDB(storage=MemoryStorage)\n"
            "User = Query()"
        ),
        run_code=(
            "db.insert({'name': 'Ada', 'score': 10})\n"
            "db.insert({'name': 'Lin', 'score': 20})\n"
            "db.update(increment('score'), User.name == 'Ada')\n"
            "found = db.search(User.score >= 11)\n"
            "cnt = db.count(User.score > 15)\n"
            "return [len(found), cnt, [r['score'] for r in found]]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-tinydb-crud",
        split="eval",
        oss_repo="msiemens/tinydb",
        family="py-eval-tinydb",
        description="tinydb upsert, contains, remove, and get document boundaries",
        prompt_files=["tinydb/table.py"],
        observed_functions=["insert", "upsert", "contains", "remove", "get"],
        target_files=["table.py"],
        setup_code=(
            "from tinydb import TinyDB, Query\n"
            "from tinydb.storages import MemoryStorage\n"
            "db = TinyDB(storage=MemoryStorage)\n"
            "Item = Query()"
        ),
        run_code=(
            "db.insert({'k': 'a', 'v': 1})\n"
            "db.upsert({'k': 'a', 'v': 9}, Item.k == 'a')\n"
            "db.upsert({'k': 'b', 'v': 2}, Item.k == 'b')\n"
            "has_b = db.contains(Item.k == 'b')\n"
            "db.remove(Item.k == 'a')\n"
            "doc = db.get(Item.k == 'b')\n"
            "return [has_b, dict(doc)]"
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 3: sdispater/tomlkit (2 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-tomlkit-utils",
        split="eval",
        oss_repo="sdispater/tomlkit",
        family="py-eval-tomlkit",
        description="tomlkit._utils escape_string, parse_rfc3339, and merge_dicts boundaries",
        prompt_files=["tomlkit/_utils.py"],
        observed_functions=["escape_string", "parse_rfc3339", "merge_dicts"],
        target_files=["_utils.py"],
        setup_code="from tomlkit._utils import escape_string, parse_rfc3339, merge_dicts",
        run_code=(
            "e1 = escape_string('hi\\n\"ok\"')\n"
            "e2 = escape_string('a\\tb')\n"
            "dt = parse_rfc3339('2026-05-01')\n"
            "d1 = {'a': {'x': 1}, 'b': 2}\n"
            "merge_dicts(d1, {'a': {'y': 3}, 'c': 4})\n"
            "return [e1, e2, str(dt), d1]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-tomlkit-parse",
        split="eval",
        oss_repo="sdispater/tomlkit",
        family="py-eval-tomlkit",
        description="tomlkit Parser _parse_number, _parse_basic_string, and _parse_array boundaries",
        prompt_files=["tomlkit/parser.py"],
        observed_functions=["_parse_number", "_parse_basic_string", "_parse_array", "parse"],
        target_files=["parser.py"],
        setup_code="import tomlkit",
        run_code=(
            "doc = tomlkit.parse('name = \"demo\"\\nnums = [10, 20]\\nport = 8080\\n')\n"
            "return [doc['name'], list(doc['nums']), doc['port']]"
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 4: python-hyper/h11 (2 tasks)
    # ------------------------------------------------------------------
    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-h11-recvbuf",
        split="eval",
        oss_repo="python-hyper/h11",
        family="py-eval-h11",
        description="h11 ReceiveBuffer framing (maybe_extract_lines, maybe_extract_at_most) boundaries",
        prompt_files=["h11/_receivebuffer.py"],
        observed_functions=["maybe_extract_lines", "maybe_extract_at_most", "_extract"],
        target_files=["_receivebuffer.py"],
        setup_code="from h11._receivebuffer import ReceiveBuffer",
        run_code=(
            "buf = ReceiveBuffer()\n"
            "buf += b'GET / HTTP/1.1\\r\\nHost: x\\r\\n\\r\\nBODY'\n"
            "lines = buf.maybe_extract_lines()\n"
            "body = buf.maybe_extract_at_most(4)\n"
            "return [[bytes(l).decode() for l in lines], bytes(body).decode(), len(buf)]"
        ),
    ))

    specs.append(PyTaskSpec(
        task_id="w29b-py-ev-h11-conn",
        split="eval",
        oss_repo="python-hyper/h11",
        family="py-eval-h11",
        description="h11 HTTP/1.1 Connection client/server request-response state machine boundaries",
        prompt_files=["h11/_state.py", "h11/_connection.py"],
        observed_functions=["process_event", "send", "next_event"],
        target_files=["_state.py", "_connection.py"],
        setup_code="import h11\ncli = h11.Connection(h11.CLIENT)\nsrv = h11.Connection(h11.SERVER)",
        run_code=(
            "wire = cli.send(h11.Request(method='GET', target='/ping', headers=[('Host', 'ex')]))\n"
            "wire += cli.send(h11.EndOfMessage())\n"
            "srv.receive_data(wire)\n"
            "ev1 = srv.next_event()\n"
            "ev2 = srv.next_event()\n"
            "return [ev1.method.decode(), ev1.target.decode(), type(ev2).__name__]"
        ),
    ))

    return specs
