#!/usr/bin/env python3
"""Wave 29B JavaScript (Node.js) Real-OSS Function-Boundary Task Catalog (30 Train / 9 Eval).

Strictly repo-disjoint:
  Train (10 repos x 3 = 30):
    1. beatgammit/base64-js          (index.js)
    2. cryptocoinjs/base-x           (src/esm/index.js)
    3. feross/ieee754                (index.js)
    4. emn178/js-sha256              (build/sha256.js)
    5. npm/node-semver               (classes/semver.js + internal deps)
    6. minimistjs/minimist           (index.js)
    7. jonschlinkert/to-regex-range  (index.js)
    8. micromatch/picomatch          (lib/picomatch.js + lib/parse.js + lib/scan.js + lib/utils.js + lib/constants.js)
    9. lukeed/matchit                (src/index.js)
   10. lukeed/dequal                 (src/index.js)

  Eval (4 repos: 3 + 2 + 2 + 2 = 9):
    1. mapbox/earcut                 (src/earcut.js)
    2. emn178/js-md5                 (build/md5.js)
    3. mathiasbynens/punycode.js     (punycode.js)
    4. mourner/tinyqueue             (index.js)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

OSS_ROOT = Path("/tmp/wave29b_oss_repos")


@dataclass
class JsTaskSpec:
    task_id: str
    split: str
    oss_repo: str
    family: str
    description: str
    repo_files: list[str]
    observed_functions: list[str]
    setup_code: str
    run_code: str
    prompt_files: list[str] | None = None


def repo_dir_for(oss_repo: str) -> Path:
    return OSS_ROOT / oss_repo.replace("/", "__")


def load_js_files(spec: JsTaskSpec) -> dict[str, str]:
    rdir = repo_dir_for(spec.oss_repo)
    files: dict[str, str] = {}
    for rel in spec.repo_files:
        p = rdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing JS OSS file {p}")
        files[rel] = p.read_text(encoding="utf-8", errors="replace")
    return files


def get_js_specs() -> list[JsTaskSpec]:
    specs: list[JsTaskSpec] = []

    # ------------------------------------------------------------------
    # TRAIN REPO 1: beatgammit/base64-js (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-b64js-roundtrip",
        split="train",
        oss_repo="beatgammit/base64-js",
        family="js-base64-js",
        description="base64-js encode and decode [72, 105, 33] tracing internal helpers",
        repo_files=["index.js"],
        observed_functions=["tripletToBase64", "encodeChunk", "fromByteArray", "getLens", "_byteLength", "toByteArray"],
        setup_code='const b64 = __loadModuleWithWraps("index.js", ["tripletToBase64", "encodeChunk", "fromByteArray", "getLens", "_byteLength", "toByteArray"]);',
        run_code=(
            'const enc = b64.fromByteArray(new Uint8Array([72, 105, 33]));\n'
            'const dec = b64.toByteArray(enc);\n'
            'return [enc, Array.from(dec)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-b64js-padded",
        split="train",
        oss_repo="beatgammit/base64-js",
        family="js-base64-js",
        description="base64-js padded 5-byte encoding and byteLength calculation",
        repo_files=["index.js"],
        observed_functions=["tripletToBase64", "encodeChunk", "fromByteArray", "getLens", "byteLength", "toByteArray"],
        setup_code='const b64 = __loadModuleWithWraps("index.js", ["tripletToBase64", "encodeChunk", "fromByteArray", "getLens", "byteLength", "toByteArray"]);',
        run_code=(
            'const enc = b64.fromByteArray(new Uint8Array([65, 66, 67, 68, 69]));\n'
            'const bl = b64.byteLength(enc);\n'
            'const dec = b64.toByteArray(enc);\n'
            'return [enc, bl, Array.from(dec)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-b64js-multi",
        split="train",
        oss_repo="beatgammit/base64-js",
        family="js-base64-js",
        description="base64-js decoding two padded strings and re-encoding combined bytes",
        repo_files=["index.js"],
        observed_functions=["getLens", "_byteLength", "toByteArray", "tripletToBase64", "fromByteArray"],
        setup_code='const b64 = __loadModuleWithWraps("index.js", ["getLens", "_byteLength", "toByteArray", "tripletToBase64", "fromByteArray"]);',
        run_code=(
            'const a = b64.toByteArray("TQ==");\n'
            'const b = b64.toByteArray("TWE=");\n'
            'const merged = new Uint8Array([...a, ...b]);\n'
            'return [Array.from(a), Array.from(b), b64.fromByteArray(merged)];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 2: cryptocoinjs/base-x (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-basex-b58",
        split="train",
        oss_repo="cryptocoinjs/base-x",
        family="js-base-x",
        description="base-x Base58 encode and decode roundtrip over two byte arrays",
        repo_files=["src/esm/index.js"],
        observed_functions=["encode", "decode", "decodeUnsafe"],
        setup_code=(
            'const base = __loadModuleWithWraps("src/esm/index.js", []);\n'
            'const b58 = base("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz");\n'
            'b58.encode = __wrap("encode", b58.encode);\n'
            'b58.decode = __wrap("decode", b58.decode);\n'
            'b58.decodeUnsafe = __wrap("decodeUnsafe", b58.decodeUnsafe);'
        ),
        run_code=(
            'const s1 = b58.encode(new Uint8Array([0, 1, 2]));\n'
            'const d1 = b58.decode(s1);\n'
            'const s2 = b58.encode(new Uint8Array([72, 105]));\n'
            'const d2 = b58.decodeUnsafe(s2);\n'
            'return [s1, Array.from(d1), s2, Array.from(d2)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-basex-hex-b36",
        split="train",
        oss_repo="cryptocoinjs/base-x",
        family="js-base-x",
        description="base-x Base16 and Base36 codecs encoding/decoding and invalid char handling",
        repo_files=["src/esm/index.js"],
        observed_functions=["encode", "decode", "decodeUnsafe"],
        setup_code=(
            'const base = __loadModuleWithWraps("src/esm/index.js", []);\n'
            'const hex = base("0123456789abcdef");\n'
            'const b36 = base("0123456789abcdefghijklmnopqrstuvwxyz");\n'
            'for (const c of [hex, b36]) {\n'
            '  c.encode = __wrap("encode", c.encode);\n'
            '  c.decode = __wrap("decode", c.decode);\n'
            '  c.decodeUnsafe = __wrap("decodeUnsafe", c.decodeUnsafe);\n'
            '}'
        ),
        run_code=(
            'const h = hex.encode(new Uint8Array([0x0f, 0xa0]));\n'
            'const hd = hex.decode(h);\n'
            'const s = b36.encode(hd);\n'
            'const bad = b36.decodeUnsafe("!!!");\n'
            'return [h, s, bad === undefined];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-basex-zeros",
        split="train",
        oss_repo="cryptocoinjs/base-x",
        family="js-base-x",
        description="base-x leading-zero preservation across Base58 encode/decode boundaries",
        repo_files=["src/esm/index.js"],
        observed_functions=["encode", "decode", "decodeUnsafe"],
        setup_code=(
            'const base = __loadModuleWithWraps("src/esm/index.js", []);\n'
            'const b58 = base("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz");\n'
            'b58.encode = __wrap("encode", b58.encode);\n'
            'b58.decode = __wrap("decode", b58.decode);\n'
            'b58.decodeUnsafe = __wrap("decodeUnsafe", b58.decodeUnsafe);'
        ),
        run_code=(
            'const s1 = b58.encode(new Uint8Array([0, 0, 255]));\n'
            'const d1 = b58.decode(s1);\n'
            'const s2 = b58.encode(new Uint8Array([0, 0, 0]));\n'
            'const d2 = b58.decodeUnsafe(s2);\n'
            'return [s1, Array.from(d1), s2, Array.from(d2)];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 3: feross/ieee754 (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-ieee754-f32",
        split="train",
        oss_repo="feross/ieee754",
        family="js-ieee754",
        description="feross/ieee754 float32 big-endian and little-endian write/read roundtrips",
        repo_files=["index.js"],
        observed_functions=["write", "read"],
        setup_code=(
            'const ieee = __loadModuleWithWraps("index.js", []);\n'
            'ieee.write = __wrap("write", ieee.write);\n'
            'ieee.read = __wrap("read", ieee.read);'
        ),
        run_code=(
            'const b1 = new Uint8Array(4);\n'
            'ieee.write(b1, 1.5, 0, false, 23, 4);\n'
            'const r1 = ieee.read(b1, 0, false, 23, 4);\n'
            'const b2 = new Uint8Array(4);\n'
            'ieee.write(b2, -6.25, 0, true, 23, 4);\n'
            'const r2 = ieee.read(b2, 0, true, 23, 4);\n'
            'return [Array.from(b1), r1, Array.from(b2), r2];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-ieee754-f64",
        split="train",
        oss_repo="feross/ieee754",
        family="js-ieee754",
        description="feross/ieee754 float64 subnormal and normal write/read boundaries",
        repo_files=["index.js"],
        observed_functions=["write", "read"],
        setup_code=(
            'const ieee = __loadModuleWithWraps("index.js", []);\n'
            'ieee.write = __wrap("write", ieee.write);\n'
            'ieee.read = __wrap("read", ieee.read);'
        ),
        run_code=(
            'const b = new Uint8Array(16);\n'
            'ieee.write(b, 42.5, 0, false, 52, 8);\n'
            'ieee.write(b, -0.125, 8, true, 52, 8);\n'
            'const v1 = ieee.read(b, 0, false, 52, 8);\n'
            'const v2 = ieee.read(b, 8, true, 52, 8);\n'
            'return [v1, v2, b[0], b[15]];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-ieee754-f16",
        split="train",
        oss_repo="feross/ieee754",
        family="js-ieee754",
        description="feross/ieee754 binary16 (half-precision) write/read boundaries",
        repo_files=["index.js"],
        observed_functions=["write", "read"],
        setup_code=(
            'const ieee = __loadModuleWithWraps("index.js", []);\n'
            'ieee.write = __wrap("write", ieee.write);\n'
            'ieee.read = __wrap("read", ieee.read);'
        ),
        run_code=(
            'const buf = new Uint8Array(6);\n'
            'ieee.write(buf, 1.0, 0, false, 10, 2);\n'
            'ieee.write(buf, -2.5, 2, false, 10, 2);\n'
            'ieee.write(buf, 0.5, 4, true, 10, 2);\n'
            'return [ieee.read(buf, 0, false, 10, 2), ieee.read(buf, 2, false, 10, 2), ieee.read(buf, 4, true, 10, 2), Array.from(buf)];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 4: emn178/js-sha256 (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-sha256-stream",
        split="train",
        oss_repo="emn178/js-sha256",
        family="js-sha256",
        description="emn178/js-sha256 streaming update, finalize, and hex digest boundaries",
        repo_files=["build/sha256.js"],
        observed_functions=["update", "finalize", "hex"],
        setup_code=(
            'const mod = __loadModuleWithWraps("build/sha256.js", []);\n'
            'const h = mod.sha256.create();\n'
            'const proto = Object.getPrototypeOf(h);\n'
            'proto.update = __wrap("update", proto.update);\n'
            'proto.finalize = __wrap("finalize", proto.finalize);\n'
            'proto.hex = __wrap("hex", proto.hex);'
        ),
        run_code=(
            'const a = mod.sha256.create();\n'
            'a.update("hello ");\n'
            'a.update("world");\n'
            'const d = a.hex();\n'
            'return d;'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-sha256-224",
        split="train",
        oss_repo="emn178/js-sha256",
        family="js-sha256",
        description="emn178/js-sha256 SHA-224 vs SHA-256 streaming update and digest boundaries",
        repo_files=["build/sha256.js"],
        observed_functions=["update", "finalize", "hex"],
        setup_code=(
            'const mod = __loadModuleWithWraps("build/sha256.js", []);\n'
            'const proto = Object.getPrototypeOf(mod.sha256.create());\n'
            'proto.update = __wrap("update", proto.update);\n'
            'proto.finalize = __wrap("finalize", proto.finalize);\n'
            'proto.hex = __wrap("hex", proto.hex);'
        ),
        run_code=(
            'const h1 = mod.sha224.create();\n'
            'h1.update("abc");\n'
            'const d1 = h1.hex();\n'
            'const h2 = mod.sha256.create();\n'
            'h2.update("abc");\n'
            'const d2 = h2.hex();\n'
            'return [d1.slice(0, 16), d2.slice(0, 16)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-sha256-hmac",
        split="train",
        oss_repo="emn178/js-sha256",
        family="js-sha256",
        description="emn178/js-sha256 HMAC-SHA256 streaming update, finalize, and hex boundaries",
        repo_files=["build/sha256.js"],
        observed_functions=["update", "finalize", "hex"],
        setup_code=(
            'const mod = __loadModuleWithWraps("build/sha256.js", []);\n'
            'const hm = mod.sha256.hmac.create("secret");\n'
            'const proto = Object.getPrototypeOf(hm);\n'
            'proto.update = __wrap("update", proto.update);\n'
            'proto.finalize = __wrap("finalize", proto.finalize);\n'
            'proto.hex = __wrap("hex", proto.hex);'
        ),
        run_code=(
            'const h = mod.sha256.hmac.create("key29b");\n'
            'h.update("part1:");\n'
            'h.update("part2");\n'
            'return h.hex().slice(0, 24);'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 5: npm/node-semver (3 tasks)
    # ------------------------------------------------------------------
    _semver_files = [
        "internal/constants.js",
        "internal/debug.js",
        "internal/re.js",
        "internal/parse-options.js",
        "internal/identifiers.js",
        "classes/semver.js",
    ]
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-semver-compare",
        split="train",
        oss_repo="npm/node-semver",
        family="js-node-semver",
        description="npm/node-semver SemVer.compare, compareMain, and comparePre boundaries",
        repo_files=_semver_files,
        prompt_files=["internal/identifiers.js", "classes/semver.js"],
        observed_functions=["compare", "compareMain", "comparePre"],
        setup_code=(
            'const SemVer = require("./classes/semver.js");\n'
            'SemVer.prototype.compare = __wrap("compare", SemVer.prototype.compare);\n'
            'SemVer.prototype.compareMain = __wrap("compareMain", SemVer.prototype.compareMain);\n'
            'SemVer.prototype.comparePre = __wrap("comparePre", SemVer.prototype.comparePre);'
        ),
        run_code=(
            'const a = new SemVer("1.2.3-alpha.2");\n'
            'const b = new SemVer("1.2.3-alpha.10");\n'
            'const c = new SemVer("1.2.3");\n'
            'return [a.compare(b), b.compare(c), c.compare(a)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-semver-inc",
        split="train",
        oss_repo="npm/node-semver",
        family="js-node-semver",
        description="npm/node-semver SemVer.inc (patch, minor, prerelease) and format boundaries",
        repo_files=_semver_files,
        prompt_files=["classes/semver.js"],
        observed_functions=["inc", "format"],
        setup_code=(
            'const SemVer = require("./classes/semver.js");\n'
            'SemVer.prototype.inc = __wrap("inc", SemVer.prototype.inc);\n'
            'SemVer.prototype.format = __wrap("format", SemVer.prototype.format);'
        ),
        run_code=(
            'const v = new SemVer("2.1.0");\n'
            'v.inc("prerelease", "rc");\n'
            'const s1 = v.version;\n'
            'v.inc("prerelease", "rc");\n'
            'const s2 = v.version;\n'
            'v.inc("minor");\n'
            'return [s1, s2, v.version];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-semver-build",
        split="train",
        oss_repo="npm/node-semver",
        family="js-node-semver",
        description="npm/node-semver SemVer.compareBuild and compareMain boundaries",
        repo_files=_semver_files,
        prompt_files=["internal/identifiers.js", "classes/semver.js"],
        observed_functions=["compareMain", "comparePre", "compareBuild", "format"],
        setup_code=(
            'const SemVer = require("./classes/semver.js");\n'
            'SemVer.prototype.compareMain = __wrap("compareMain", SemVer.prototype.compareMain);\n'
            'SemVer.prototype.comparePre = __wrap("comparePre", SemVer.prototype.comparePre);\n'
            'SemVer.prototype.compareBuild = __wrap("compareBuild", SemVer.prototype.compareBuild);\n'
            'SemVer.prototype.format = __wrap("format", SemVer.prototype.format);'
        ),
        run_code=(
            'const a = new SemVer("3.0.0-beta.1+build.2");\n'
            'const b = new SemVer("3.0.0-beta.1+build.10");\n'
            'return [a.compareMain(b), a.comparePre(b), a.compareBuild(b), a.format()];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 6: minimistjs/minimist (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-minimist-nums",
        split="train",
        oss_repo="minimistjs/minimist",
        family="js-minimist",
        description="minimist CLI parser tracing isNumber and hasKey boundaries on numeric flags",
        repo_files=["index.js"],
        observed_functions=["isNumber", "hasKey"],
        setup_code='const minimist = __loadModuleWithWraps("index.js", ["isNumber", "hasKey"]);',
        run_code='return minimist(["-a", "42", "--rate=0.5", "--name", "dev", "file.txt"]);',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-minimist-nested",
        split="train",
        oss_repo="minimistjs/minimist",
        family="js-minimist",
        description="minimist dot-notation nested key flags and boolean options boundaries",
        repo_files=["index.js"],
        observed_functions=["isNumber", "hasKey", "isConstructorOrProto"],
        setup_code='const minimist = __loadModuleWithWraps("index.js", ["isNumber", "hasKey", "isConstructorOrProto"]);',
        run_code='return minimist(["--db.port=5432", "--db.host=local", "--no-tls"], { boolean: ["tls"] });',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-minimist-alias",
        split="train",
        oss_repo="minimistjs/minimist",
        family="js-minimist",
        description="minimist aliased flags, hex/float number parsing, and '--' stop marker",
        repo_files=["index.js"],
        observed_functions=["isNumber", "hasKey"],
        setup_code='const minimist = __loadModuleWithWraps("index.js", ["isNumber", "hasKey"]);',
        run_code='return minimist(["-n", "0x10", "-x", "7", "--k", "3.5", "--m=9", "--", "-y", "9"], { alias: { n: "num" } });',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 7: jonschlinkert/to-regex-range (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-torange-basic",
        split="train",
        oss_repo="jonschlinkert/to-regex-range",
        family="js-to-regex-range",
        description="to-regex-range numeric range (15..95) splitToRanges and rangeToPattern trace",
        repo_files=["index.js"],
        observed_functions=["splitToRanges", "rangeToPattern", "splitToPatterns", "toCharacterClass"],
        setup_code='const toRegexRange = __loadModuleWithWraps("index.js", ["splitToRanges", "rangeToPattern", "splitToPatterns", "toCharacterClass"]);',
        run_code='return toRegexRange(15, 95);',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-torange-neg",
        split="train",
        oss_repo="jonschlinkert/to-regex-range",
        family="js-to-regex-range",
        description="to-regex-range signed range (-10..12) collatePatterns and splitToRanges trace",
        repo_files=["index.js"],
        observed_functions=["collatePatterns", "splitToRanges", "rangeToPattern", "splitToPatterns"],
        setup_code='const toRegexRange = __loadModuleWithWraps("index.js", ["collatePatterns", "splitToRanges", "rangeToPattern", "splitToPatterns"]);',
        run_code='return toRegexRange(-10, 12);',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-torange-quant",
        split="train",
        oss_repo="jonschlinkert/to-regex-range",
        family="js-to-regex-range",
        description="to-regex-range multi-digit range (1..1000) countNines and toQuantifier trace",
        repo_files=["index.js"],
        observed_functions=["splitToRanges", "countNines", "countZeros", "toQuantifier", "splitToPatterns"],
        setup_code='const toRegexRange = __loadModuleWithWraps("index.js", ["splitToRanges", "countNines", "countZeros", "toQuantifier", "splitToPatterns"]);',
        run_code='return toRegexRange(1, 1000);',
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 8: micromatch/picomatch (3 tasks)
    # ------------------------------------------------------------------
    _pico_files = [
        "lib/constants.js",
        "lib/utils.js",
        "lib/scan.js",
        "lib/parse.js",
        "lib/picomatch.js",
    ]
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-pico-scan",
        split="train",
        oss_repo="micromatch/picomatch",
        family="js-picomatch",
        description="picomatch scan and makeRe boundaries across glob patterns",
        repo_files=_pico_files,
        prompt_files=["lib/picomatch.js"],
        observed_functions=["scan", "makeRe", "isMatch"],
        setup_code=(
            'const pm = require("./lib/picomatch.js");\n'
            'pm.scan = __wrap("scan", pm.scan);\n'
            'pm.makeRe = __wrap("makeRe", pm.makeRe);\n'
            'pm.isMatch = __wrap("isMatch", pm.isMatch);'
        ),
        run_code=(
            'const s1 = pm.scan("src/**/*.js");\n'
            'const re = pm.makeRe("src/*.js");\n'
            'const m1 = pm.isMatch("src/app.js", "src/*.js");\n'
            'const m2 = pm.isMatch("src/a/app.js", "src/*.js");\n'
            'return [s1.base, s1.glob, s1.isGlob, String(re), m1, m2];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-pico-extglob",
        split="train",
        oss_repo="micromatch/picomatch",
        family="js-picomatch",
        description="picomatch extglob and negation matching boundaries",
        repo_files=_pico_files,
        prompt_files=["lib/picomatch.js"],
        observed_functions=["scan", "isMatch", "makeRe"],
        setup_code=(
            'const pm = require("./lib/picomatch.js");\n'
            'pm.scan = __wrap("scan", pm.scan);\n'
            'pm.isMatch = __wrap("isMatch", pm.isMatch);\n'
            'pm.makeRe = __wrap("makeRe", pm.makeRe);'
        ),
        run_code=(
            'const pat = "!(foo|bar).txt";\n'
            'const sc = pm.scan(pat);\n'
            'const r1 = pm.isMatch("baz.txt", pat);\n'
            'const r2 = pm.isMatch("foo.txt", pat);\n'
            'const r3 = pm.isMatch("bar.txt", pat);\n'
            'return [sc.negated, sc.isGlob, r1, r2, r3];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-pico-utils",
        split="train",
        oss_repo="micromatch/picomatch",
        family="js-picomatch",
        description="picomatch lib/utils hasMagic, removeBackslashes, and escapeLast boundaries",
        repo_files=["lib/constants.js", "lib/utils.js"],
        prompt_files=["lib/utils.js"],
        observed_functions=["removeBackslashes", "escapeLast", "removePrefix", "wrapOutput"],
        setup_code=(
            'const u = require("./lib/utils.js");\n'
            'u.removeBackslashes = __wrap("removeBackslashes", u.removeBackslashes);\n'
            'u.escapeLast = __wrap("escapeLast", u.escapeLast);\n'
            'u.removePrefix = __wrap("removePrefix", u.removePrefix);\n'
            'u.wrapOutput = __wrap("wrapOutput", u.wrapOutput);'
        ),
        run_code=(
            'const a = u.removeBackslashes("a\\\\b\\\\*c");\n'
            'const b = u.escapeLast("foo.bar.baz", ".");\n'
            'const c = u.removePrefix("./src/app.js");\n'
            'const d = u.wrapOutput("abc", {}, {});\n'
            'return [a, b, c, d];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 9: chrisdickinson/varint (3 tasks)
    # ------------------------------------------------------------------
    _varint_files = ["encode.js", "decode.js", "length.js", "index.js"]
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-varint-basic",
        split="train",
        oss_repo="chrisdickinson/varint",
        family="js-varint",
        description="chrisdickinson/varint LEB128 encode, decode, and encodingLength for 1-3 byte ints",
        repo_files=_varint_files,
        observed_functions=["encode", "decode", "encodingLength"],
        setup_code=(
            'const v = require("./index.js");\n'
            'v.encode = __wrap("encode", v.encode);\n'
            'v.decode = __wrap("decode", v.decode);\n'
            'v.encodingLength = __wrap("encodingLength", v.encodingLength);'
        ),
        run_code=(
            'const e1 = v.encode(300);\n'
            'const d1 = v.decode(e1);\n'
            'const l1 = v.encodingLength(300);\n'
            'const e2 = v.encode(16384);\n'
            'const d2 = v.decode(e2);\n'
            'return [e1, d1, l1, e2, d2];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-varint-stream",
        split="train",
        oss_repo="chrisdickinson/varint",
        family="js-varint",
        description="chrisdickinson/varint sequential offset packing and unpacking in shared buffer",
        repo_files=_varint_files,
        observed_functions=["encode", "decode", "encodingLength"],
        setup_code=(
            'const v = require("./index.js");\n'
            'v.encode = __wrap("encode", v.encode);\n'
            'v.decode = __wrap("decode", v.decode);\n'
            'v.encodingLength = __wrap("encodingLength", v.encodingLength);'
        ),
        run_code=(
            'const buf = [];\n'
            'v.encode(127, buf, 0);\n'
            'const off1 = v.encodingLength(127);\n'
            'v.encode(128, buf, off1);\n'
            'const off2 = off1 + v.encodingLength(128);\n'
            'v.encode(65535, buf, off2);\n'
            'return [buf, v.decode(buf, 0), v.decode(buf, off1), v.decode(buf, off2)];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-varint-large",
        split="train",
        oss_repo="chrisdickinson/varint",
        family="js-varint",
        description="chrisdickinson/varint 32-bit+ boundary values (2^31 and 2^35) encode/decode",
        repo_files=_varint_files,
        observed_functions=["encode", "decode", "encodingLength"],
        setup_code=(
            'const v = require("./index.js");\n'
            'v.encode = __wrap("encode", v.encode);\n'
            'v.decode = __wrap("decode", v.decode);\n'
            'v.encodingLength = __wrap("encodingLength", v.encodingLength);'
        ),
        run_code=(
            'const n1 = 2147483648;\n'
            'const n2 = 34359738368;\n'
            'const b1 = v.encode(n1);\n'
            'const b2 = v.encode(n2);\n'
            'return [b1, v.decode(b1), v.encodingLength(n1), b2, v.decode(b2)];'
        ),
    ))

    # ------------------------------------------------------------------
    # TRAIN REPO 10: lukeed/dequal (3 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-dequal-nested",
        split="train",
        oss_repo="lukeed/dequal",
        family="js-lukeed-dequal",
        description="lukeed/dequal recursive deep equality on nested objects and arrays",
        repo_files=["src/index.js"],
        observed_functions=["dequal"],
        setup_code='const mod = __loadModuleWithWraps("src/index.js", ["dequal"]);',
        run_code=(
            'const a = { x: [1, { y: 2 }], z: "ok" };\n'
            'const b = { x: [1, { y: 2 }], z: "ok" };\n'
            'return mod.dequal(a, b);'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-dequal-mismatch",
        split="train",
        oss_repo="lukeed/dequal",
        family="js-lukeed-dequal",
        description="lukeed/dequal recursive deep equality short-circuit on nested mismatch",
        repo_files=["src/index.js"],
        observed_functions=["dequal"],
        setup_code='const mod = __loadModuleWithWraps("src/index.js", ["dequal"]);',
        run_code=(
            'const a = { k: [10, 20, { deep: true }], tag: "a" };\n'
            'const b = { k: [10, 20, { deep: false }], tag: "a" };\n'
            'return mod.dequal(a, b);'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-tr-dequal-set-map",
        split="train",
        oss_repo="lukeed/dequal",
        family="js-lukeed-dequal",
        description="lukeed/dequal recursive equality with Map and Set using internal find()",
        repo_files=["src/index.js"],
        observed_functions=["dequal", "find"],
        setup_code='const mod = __loadModuleWithWraps("src/index.js", ["dequal", "find"]);',
        run_code=(
            'const s1 = new Set([{ a: 1 }, { a: 2 }]);\n'
            'const s2 = new Set([{ a: 2 }, { a: 1 }]);\n'
            'return mod.dequal(s1, s2);'
        ),
    ))

    # ==================================================================
    # EVAL REPO 1: mapbox/earcut (3 tasks)
    # ==================================================================
    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-earcut-square",
        split="eval",
        oss_repo="mapbox/earcut",
        family="js-eval-earcut",
        description="mapbox/earcut polygon triangulation of unit square tracing helper boundaries",
        repo_files=["src/earcut.js"],
        observed_functions=["earcut", "linkedList", "filterPoints", "earcutLinked", "isEar", "signedArea"],
        setup_code='const earcut = __loadModuleWithWraps("src/earcut.js", ["earcut", "linkedList", "filterPoints", "earcutLinked", "isEar", "signedArea"]);',
        run_code='return earcut([0, 0, 10, 0, 10, 10, 0, 10]);',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-earcut-pentagon",
        split="eval",
        oss_repo="mapbox/earcut",
        family="js-eval-earcut",
        description="mapbox/earcut triangulation of concave L-shape polygon boundaries",
        repo_files=["src/earcut.js"],
        observed_functions=["earcut", "linkedList", "filterPoints", "earcutLinked", "isEar"],
        setup_code='const earcut = __loadModuleWithWraps("src/earcut.js", ["earcut", "linkedList", "filterPoints", "earcutLinked", "isEar"]);',
        run_code='return earcut([0, 0, 4, 0, 4, 2, 2, 2, 2, 4, 0, 4]);',
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-earcut-hole",
        split="eval",
        oss_repo="mapbox/earcut",
        family="js-eval-earcut",
        description="mapbox/earcut polygon with square hole tracing eliminateHoles and area boundaries",
        repo_files=["src/earcut.js"],
        observed_functions=["earcut", "linkedList", "eliminateHoles", "eliminateHole", "earcutLinked"],
        setup_code='const earcut = __loadModuleWithWraps("src/earcut.js", ["earcut", "linkedList", "eliminateHoles", "eliminateHole", "earcutLinked"]);',
        run_code='return earcut([0,0, 10,0, 10,10, 0,10,  3,3, 7,3, 7,7, 3,7], [4]);',
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 2: emn178/js-md5 (2 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-md5-stream",
        split="eval",
        oss_repo="emn178/js-md5",
        family="js-eval-js-md5",
        description="emn178/js-md5 streaming update, finalize, and hex digest boundaries",
        repo_files=["build/md5.js"],
        observed_functions=["update", "finalize", "hex"],
        setup_code=(
            'const md5 = __loadModuleWithWraps("build/md5.js", []);\n'
            'const proto = Object.getPrototypeOf(md5.create());\n'
            'proto.update = __wrap("update", proto.update);\n'
            'proto.finalize = __wrap("finalize", proto.finalize);\n'
            'proto.hex = __wrap("hex", proto.hex);'
        ),
        run_code=(
            'const h = md5.create();\n'
            'h.update("wave");\n'
            'h.update("29b");\n'
            'return h.hex();'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-md5-multi",
        split="eval",
        oss_repo="emn178/js-md5",
        family="js-eval-js-md5",
        description="emn178/js-md5 digesting empty and short strings with streaming boundaries",
        repo_files=["build/md5.js"],
        observed_functions=["update", "finalize", "hex"],
        setup_code=(
            'const md5 = __loadModuleWithWraps("build/md5.js", []);\n'
            'const proto = Object.getPrototypeOf(md5.create());\n'
            'proto.update = __wrap("update", proto.update);\n'
            'proto.finalize = __wrap("finalize", proto.finalize);\n'
            'proto.hex = __wrap("hex", proto.hex);'
        ),
        run_code=(
            'const a = md5.create(); a.update(""); const d1 = a.hex();\n'
            'const b = md5.create(); b.update("abc"); const d2 = b.hex();\n'
            'return [d1, d2];'
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 3: mathiasbynens/punycode.js (2 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-punycode-encode",
        split="eval",
        oss_repo="mathiasbynens/punycode.js",
        family="js-eval-punycode",
        description="punycode.js RFC 3492 encode and toASCII tracing ucs2decode and mapDomain boundaries",
        repo_files=["punycode.js"],
        observed_functions=["ucs2decode", "mapDomain", "toASCII", "encode"],
        setup_code=(
            'const pc = __loadModuleWithWraps("punycode.js", ["ucs2decode", "mapDomain"]);\n'
            'pc.toASCII = __wrap("toASCII", pc.toASCII);\n'
            'pc.encode = __wrap("encode", pc.encode);'
        ),
        run_code=(
            'const a = pc.toASCII("mañana.com");\n'
            'const b = pc.encode("café");\n'
            'return [a, b];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-punycode-decode",
        split="eval",
        oss_repo="mathiasbynens/punycode.js",
        family="js-eval-punycode",
        description="punycode.js RFC 3492 decode and toUnicode tracing mapDomain and decode boundaries",
        repo_files=["punycode.js"],
        observed_functions=["mapDomain", "map", "toUnicode", "decode"],
        setup_code=(
            'const pc = __loadModuleWithWraps("punycode.js", ["mapDomain", "map"]);\n'
            'pc.toUnicode = __wrap("toUnicode", pc.toUnicode);\n'
            'pc.decode = __wrap("decode", pc.decode);'
        ),
        run_code=(
            'const a = pc.toUnicode("xn--maana-pta.com");\n'
            'const b = pc.decode("caf-dma");\n'
            'return [a, b];'
        ),
    ))

    # ------------------------------------------------------------------
    # EVAL REPO 4: mourner/tinyqueue (2 tasks)
    # ------------------------------------------------------------------
    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-tinyqueue-min",
        split="eval",
        oss_repo="mourner/tinyqueue",
        family="js-eval-tinyqueue",
        description="mourner/tinyqueue min-heap push, pop, _up, and _down boundaries",
        repo_files=["index.js"],
        observed_functions=["push", "pop", "_up", "_down"],
        setup_code=(
            'const TinyQueue = __loadModuleWithWraps("index.js", []);\n'
            'TinyQueue.prototype.push = __wrap("push", TinyQueue.prototype.push);\n'
            'TinyQueue.prototype.pop = __wrap("pop", TinyQueue.prototype.pop);\n'
            'TinyQueue.prototype._up = __wrap("_up", TinyQueue.prototype._up);\n'
            'TinyQueue.prototype._down = __wrap("_down", TinyQueue.prototype._down);'
        ),
        run_code=(
            'const q = new TinyQueue([7, 3, 9]);\n'
            'q.push(1);\n'
            'q.push(5);\n'
            'return [q.pop(), q.pop(), q.peek()];'
        ),
    ))

    specs.append(JsTaskSpec(
        task_id="w29b-js-ev-tinyqueue-objs",
        split="eval",
        oss_repo="mourner/tinyqueue",
        family="js-eval-tinyqueue",
        description="mourner/tinyqueue custom priority comparator on task objects",
        repo_files=["index.js"],
        observed_functions=["push", "pop", "_up", "_down"],
        setup_code=(
            'const TinyQueue = __loadModuleWithWraps("index.js", []);\n'
            'TinyQueue.prototype.push = __wrap("push", TinyQueue.prototype.push);\n'
            'TinyQueue.prototype.pop = __wrap("pop", TinyQueue.prototype.pop);\n'
            'TinyQueue.prototype._up = __wrap("_up", TinyQueue.prototype._up);\n'
            'TinyQueue.prototype._down = __wrap("_down", TinyQueue.prototype._down);'
        ),
        run_code=(
            'const q = new TinyQueue([{id: "a", p: 5}, {id: "b", p: 2}], (x, y) => x.p - y.p);\n'
            'q.push({id: "c", p: 1});\n'
            'q.push({id: "d", p: 4});\n'
            'return [q.pop().id, q.pop().id, q.pop().id];'
        ),
    ))

    return specs
