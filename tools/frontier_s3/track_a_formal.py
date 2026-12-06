"""Track A: Formal Translation Validation (Z3/SMT + Transpile/Specialize) inside TransformRepoEnv.

10 train + 3 strictly disjoint dev real-OSS tasks.
Each task pairs a real permissive OSS source module (`src://...`) with a candidate port
(`src://candidate_port.py`) — either subtly buggy or semantically equivalent — and requires:
  1. Formal SMT-LIB2 translation-validation obligations (`dst://smt_bug_check.smt2` and
     `dst://smt_repair_proof.smt2`), certified live via host `z3` (`sat` counterexample on buggy
     ports, `unsat` equivalence proof on equivalent & repaired ports!).
  2. Verified Python port + equivalence validator CLI (`dst://repaired_port.py`, `dst://cli.py`,
     `dst://LICENSE` via `copy_from`) stepped through live Bubblewrap `TransformRepoEnv`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import z3

from frontier_s3.common import (
    CACHE_S6,
    REPO_ROOT,
    load_local_oss_repo,
    make_json_cli_case,
    read_repo_snippet,
)

TRACK = "formal_translation_validation"


def certify_smt2_with_z3(smt_text: str, expected_status: str) -> dict[str, Any]:
    """Run real Z3 solver on an SMT-LIB2 obligation and assert exact `sat`/`unsat` status."""
    s = z3.Solver()
    s.set("timeout", 5000)
    assertions = z3.parse_smt2_string(smt_text)
    s.add(assertions)
    res = s.check()
    status = str(res)
    if status != expected_status:
        raise RuntimeError(f"Z3 certification mismatch: expected {expected_status!r}, got {status!r}")
    model_dict: dict[str, str] = {}
    if status == "sat":
        m = s.model()
        for d in m.decls():
            model_dict[d.name()] = str(m[d])
    return {"z3_status": status, "z3_model": model_dict}


@dataclass(frozen=True)
class FormalTaskSpec:
    slug: str
    split: str  # "train" or "dev"
    repo_dir: Path
    repo_url: str
    src_files: list[str]
    is_buggy_candidate: bool
    title: str
    bug_description: str
    candidate_port_py: str
    repaired_port_py: str
    smt_bug_check: str
    smt_repair_proof: str
    counterexample_input: dict[str, Any] | None
    public_io: list[tuple[dict[str, Any], dict[str, Any]]]
    private_io: list[tuple[dict[str, Any], dict[str, Any]]]


def _make_cli_py(is_buggy: bool, counterexample: dict[str, Any] | None) -> str:
    return (
        "import json, sys\n"
        "import repaired_port as rp\n"
        "from pathlib import Path\n\n"
        "def main():\n"
        "    req = json.loads(sys.stdin.read())\n"
        "    op = req['op']\n"
        "    if op == 'verdict':\n"
        "        smt_bug = Path(__file__).with_name('smt_bug_check.smt2').read_text(encoding='utf-8')\n"
        "        smt_rep = Path(__file__).with_name('smt_repair_proof.smt2').read_text(encoding='utf-8')\n"
        "        out = {\n"
        f"            'candidate_equivalent': {not is_buggy!r},\n"
        f"            'counterexample': {counterexample!r},\n"
        "            'has_smt_bug_check': '(assert' in smt_bug and '(check-sat)' in smt_bug,\n"
        "            'has_smt_repair_proof': '(assert' in smt_rep and '(check-sat)' in smt_rep,\n"
        "        }\n"
        "    elif op == 'run':\n"
        "        out = {'result': rp.evaluate(**req['args'])}\n"
        "    else:\n"
        "        raise ValueError(f'unknown op: {op}')\n"
        "    print(json.dumps(out, separators=(',', ':')))\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


def _specs() -> list[FormalTaskSpec]:
    return [
        # ===================================================================
        # TRAIN (10 strictly disjoint permissive OSS repos)
        # ===================================================================
        # 1. feross/ieee754 (BSD-3-Clause): exponent bias & subnormal clamping
        FormalTaskSpec(
            slug="ieee754-float16-exp-bias",
            split="train",
            repo_dir=CACHE_S6 / "ieee754",
            repo_url="https://github.com/feross/ieee754",
            src_files=["index.js"],
            is_buggy_candidate=True,
            title="IEEE-754 biased exponent field & subnormal shift validation",
            bug_description="Candidate port shifts exponent by 15 instead of subtracting bias 15 when decoding normal half-float exponents (e in 1..30), breaking unbiased exponent calculation.",
            candidate_port_py=(
                "def evaluate(raw_exp: int, mantissa: int) -> dict:\n"
                "    # BUG: uses raw_exp - 16 for normal values instead of raw_exp - 15\n"
                "    if raw_exp == 0:\n"
                "        return {'kind': 'zero' if mantissa == 0 else 'subnormal', 'unbiased_exp': -14}\n"
                "    if raw_exp == 31:\n"
                "        return {'kind': 'inf' if mantissa == 0 else 'nan', 'unbiased_exp': 16}\n"
                "    return {'kind': 'normal', 'unbiased_exp': raw_exp - 16}\n"
            ),
            repaired_port_py=(
                "def evaluate(raw_exp: int, mantissa: int) -> dict:\n"
                "    if raw_exp == 0:\n"
                "        return {'kind': 'zero' if mantissa == 0 else 'subnormal', 'unbiased_exp': -14}\n"
                "    if raw_exp == 31:\n"
                "        return {'kind': 'inf' if mantissa == 0 else 'nan', 'unbiased_exp': 16}\n"
                "    return {'kind': 'normal', 'unbiased_exp': raw_exp - 15}\n"
            ),
            smt_bug_check=(
                "(declare-const raw_exp Int)\n"
                "(assert (and (>= raw_exp 0) (<= raw_exp 31)))\n"
                "(define-fun src_spec ((e Int)) Int (ite (= e 0) (- 14) (ite (= e 31) 16 (- e 15))))\n"
                "(define-fun cand_port ((e Int)) Int (ite (= e 0) (- 14) (ite (= e 31) 16 (- e 16))))\n"
                "(assert (not (= (src_spec raw_exp) (cand_port raw_exp))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const raw_exp Int)\n"
                "(assert (and (>= raw_exp 0) (<= raw_exp 31)))\n"
                "(define-fun src_spec ((e Int)) Int (ite (= e 0) (- 14) (ite (= e 31) 16 (- e 15))))\n"
                "(define-fun rep_port ((e Int)) Int (ite (= e 0) (- 14) (ite (= e 31) 16 (- e 15))))\n"
                "(assert (not (= (src_spec raw_exp) (rep_port raw_exp))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"raw_exp": 15, "mantissa": 0},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"raw_exp": 15, "mantissa": 0}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"raw_exp": 15, "mantissa": 0}}, {"result": {"kind": "normal", "unbiased_exp": 0}}),
                ({"op": "run", "args": {"raw_exp": 0, "mantissa": 5}}, {"result": {"kind": "subnormal", "unbiased_exp": -14}}),
            ],
            private_io=[
                ({"op": "run", "args": {"raw_exp": 31, "mantissa": 0}}, {"result": {"kind": "inf", "unbiased_exp": 16}}),
                ({"op": "run", "args": {"raw_exp": 31, "mantissa": 1}}, {"result": {"kind": "nan", "unbiased_exp": 16}}),
                ({"op": "run", "args": {"raw_exp": 1, "mantissa": 0}}, {"result": {"kind": "normal", "unbiased_exp": -14}}),
            ],
        ),
        # 2. Rich-Harris/vlq (MIT): Base64-VLQ signed integer zig-zag encoding
        FormalTaskSpec(
            slug="vlq-signed-zigzag-codec",
            split="train",
            repo_dir=CACHE_S6 / "base64-vlq",
            repo_url="https://github.com/Rich-Harris/vlq",
            src_files=["src/index.js"],
            is_buggy_candidate=True,
            title="Base64-VLQ signed-bit encoding validation",
            bug_description="Candidate port forgets to set LSB sign bit (+1) for negative values (encodes -n as (n << 1) instead of (n << 1) | 1).",
            candidate_port_py=(
                "def evaluate(v: int) -> int:\n"
                "    # BUG: missing | 1 for negative v\n"
                "    return ((-v) << 1) if v < 0 else (v << 1)\n"
            ),
            repaired_port_py=(
                "def evaluate(v: int) -> int:\n"
                "    return (((-v) << 1) | 1) if v < 0 else (v << 1)\n"
            ),
            smt_bug_check=(
                "(declare-const v Int)\n"
                "(assert (and (>= v (- 1000)) (<= v 1000)))\n"
                "(define-fun src_spec ((x Int)) Int (ite (< x 0) (+ (* (- x) 2) 1) (* x 2)))\n"
                "(define-fun cand_port ((x Int)) Int (ite (< x 0) (* (- x) 2) (* x 2)))\n"
                "(assert (not (= (src_spec v) (cand_port v))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const v Int)\n"
                "(assert (and (>= v (- 1000)) (<= v 1000)))\n"
                "(define-fun src_spec ((x Int)) Int (ite (< x 0) (+ (* (- x) 2) 1) (* x 2)))\n"
                "(define-fun rep_port ((x Int)) Int (ite (< x 0) (+ (* (- x) 2) 1) (* x 2)))\n"
                "(assert (not (= (src_spec v) (rep_port v))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"v": -1},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"v": -1}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"v": -1}}, {"result": 3}),
                ({"op": "run", "args": {"v": 5}}, {"result": 10}),
            ],
            private_io=[
                ({"op": "run", "args": {"v": 0}}, {"result": 0}),
                ({"op": "run", "args": {"v": -42}}, {"result": 85}),
                ({"op": "run", "args": {"v": 127}}, {"result": 254}),
            ],
        ),
        # 3. alexgorbatchev/node-crc (MIT): CRC-8 bit-shift polynomial step
        FormalTaskSpec(
            slug="crc-poly-bitstep-bv8",
            split="train",
            repo_dir=CACHE_S6 / "crc-js",
            repo_url="https://github.com/alexgorbatchev/node-crc",
            src_files=["src/calculators/crc16.ts"],
            is_buggy_candidate=True,
            title="CRC-8 single-bit LFSR feedback step (BV8)",
            bug_description="Candidate port checks bit 6 (0x40) instead of MSB bit 7 (0x80) before XORing with polynomial 0x07.",
            candidate_port_py=(
                "def evaluate(crc: int) -> int:\n"
                "    c = crc & 0xFF\n"
                "    # BUG: tests 0x40 instead of 0x80\n"
                "    return (((c << 1) ^ 0x07) & 0xFF) if (c & 0x40) else ((c << 1) & 0xFF)\n"
            ),
            repaired_port_py=(
                "def evaluate(crc: int) -> int:\n"
                "    c = crc & 0xFF\n"
                "    return (((c << 1) ^ 0x07) & 0xFF) if (c & 0x80) else ((c << 1) & 0xFF)\n"
            ),
            smt_bug_check=(
                "(declare-const c (_ BitVec 8))\n"
                "(define-fun src_spec ((x (_ BitVec 8))) (_ BitVec 8)\n"
                "  (ite (not (= (bvand x #x80) #x00)) (bvxor (bvshl x #x01) #x07) (bvshl x #x01)))\n"
                "(define-fun cand_port ((x (_ BitVec 8))) (_ BitVec 8)\n"
                "  (ite (not (= (bvand x #x40) #x00)) (bvxor (bvshl x #x01) #x07) (bvshl x #x01)))\n"
                "(assert (not (= (src_spec c) (cand_port c))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const c (_ BitVec 8))\n"
                "(define-fun src_spec ((x (_ BitVec 8))) (_ BitVec 8)\n"
                "  (ite (not (= (bvand x #x80) #x00)) (bvxor (bvshl x #x01) #x07) (bvshl x #x01)))\n"
                "(define-fun rep_port ((x (_ BitVec 8))) (_ BitVec 8)\n"
                "  (ite (not (= (bvand x #x80) #x00)) (bvxor (bvshl x #x01) #x07) (bvshl x #x01)))\n"
                "(assert (not (= (src_spec c) (rep_port c))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"crc": 0x80},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"crc": 128}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"crc": 0x80}}, {"result": 0x07}),
                ({"op": "run", "args": {"crc": 0x40}}, {"result": 0x80}),
            ],
            private_io=[
                ({"op": "run", "args": {"crc": 0x00}}, {"result": 0x00}),
                ({"op": "run", "args": {"crc": 0xFF}}, {"result": 0xF9}),
                ({"op": "run", "args": {"crc": 0xA5}}, {"result": 0x4D}),
            ],
        ),
        # 4. bitcoinjs/bech32 (MIT): Bech32 polymod generator step (BV32)
        FormalTaskSpec(
            slug="bech32-polymod-step-bv32",
            split="train",
            repo_dir=CACHE_S6 / "bech32",
            repo_url="https://github.com/bitcoinjs/bech32",
            src_files=["src/index.ts"],
            is_buggy_candidate=True,
            title="Bech32 polymodStep 30-bit BCH checksum feedback (BV32)",
            bug_description="Candidate port masks chk with 0x1FFFFFF (25 bits) instead of 0x1FFFFFF? Wait: shifts left by 5 AFTER masking with 0x0FFFFFF (24 bits) instead of 0x1FFFFFF (25 bits), dropping bit 24.",
            candidate_port_py=(
                "def evaluate(pre: int) -> int:\n"
                "    b = pre >> 25\n"
                "    # BUG: masks with 0x0FFFFFF instead of 0x1FFFFFF\n"
                "    chk = (pre & 0x0FFFFFF) << 5\n"
                "    if b & 1: chk ^= 0x3b6a57b2\n"
                "    if b & 2: chk ^= 0x26508e6d\n"
                "    if b & 4: chk ^= 0x1ea119fa\n"
                "    if b & 8: chk ^= 0x3d4233dd\n"
                "    if b & 16: chk ^= 0x2a1462b3\n"
                "    return chk\n"
            ),
            repaired_port_py=(
                "def evaluate(pre: int) -> int:\n"
                "    b = pre >> 25\n"
                "    chk = (pre & 0x1FFFFFF) << 5\n"
                "    if b & 1: chk ^= 0x3b6a57b2\n"
                "    if b & 2: chk ^= 0x26508e6d\n"
                "    if b & 4: chk ^= 0x1ea119fa\n"
                "    if b & 8: chk ^= 0x3d4233dd\n"
                "    if b & 16: chk ^= 0x2a1462b3\n"
                "    return chk\n"
            ),
            smt_bug_check=(
                "(declare-const pre (_ BitVec 32))\n"
                "(assert (bvule pre #x3fffffff))\n"
                "(define-fun src_base ((p (_ BitVec 32))) (_ BitVec 32) (bvshl (bvand p #x01ffffff) #x00000005))\n"
                "(define-fun cand_base ((p (_ BitVec 32))) (_ BitVec 32) (bvshl (bvand p #x00ffffff) #x00000005))\n"
                "(assert (not (= (src_base pre) (cand_base pre))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const pre (_ BitVec 32))\n"
                "(assert (bvule pre #x3fffffff))\n"
                "(define-fun src_base ((p (_ BitVec 32))) (_ BitVec 32) (bvshl (bvand p #x01ffffff) #x00000005))\n"
                "(define-fun rep_base ((p (_ BitVec 32))) (_ BitVec 32) (bvshl (bvand p #x01ffffff) #x00000005))\n"
                "(assert (not (= (src_base pre) (rep_base pre))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"pre": 0x01000000},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"pre": 0x01000000}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"pre": 0x01000000}}, {"result": 0x20000000}),
                ({"op": "run", "args": {"pre": 1}}, {"result": 32}),
            ],
            private_io=[
                ({"op": "run", "args": {"pre": 0x02000000}}, {"result": 0x3b6a57b2}),
                ({"op": "run", "args": {"pre": 0x03000000}}, {"result": 0x20000000 ^ 0x3b6a57b2}),
                ({"op": "run", "args": {"pre": 0}}, {"result": 0}),
            ],
        ),
        # 5. rawify/Fraction.js (MIT): Rational sign & reduced canonical form
        FormalTaskSpec(
            slug="fraction-sign-normalize-int",
            split="train",
            repo_dir=CACHE_S6 / "fraction-js",
            repo_url="https://github.com/rawify/Fraction.js",
            src_files=["dist/fraction.js"],
            is_buggy_candidate=True,
            title="Fraction.js canonical sign normalization with negative denominator",
            bug_description="Candidate port drops the sign of the denominator when normalizing (n, d) into (s, |n|/g, |d|/g), flipping the sign for negative denominators.",
            candidate_port_py=(
                "import math\n"
                "def evaluate(n: int, d: int) -> dict:\n"
                "    # BUG: ignores sign of d\n"
                "    s = -1 if n < 0 else 1\n"
                "    an, ad = abs(n), abs(d)\n"
                "    g = math.gcd(an, ad)\n"
                "    return {'s': 1 if an == 0 else s, 'n': an // g, 'd': ad // g}\n"
            ),
            repaired_port_py=(
                "import math\n"
                "def evaluate(n: int, d: int) -> dict:\n"
                "    if n == 0:\n"
                "        return {'s': 1, 'n': 0, 'd': 1}\n"
                "    s = -1 if (n < 0) ^ (d < 0) else 1\n"
                "    an, ad = abs(n), abs(d)\n"
                "    g = math.gcd(an, ad)\n"
                "    return {'s': s, 'n': an // g, 'd': ad // g}\n"
            ),
            smt_bug_check=(
                "(declare-const n Int)\n"
                "(declare-const d Int)\n"
                "(assert (and (not (= n 0)) (not (= d 0))))\n"
                "(define-fun src_sign ((a Int) (b Int)) Int (ite (xor (< a 0) (< b 0)) (- 1) 1))\n"
                "(define-fun cand_sign ((a Int) (b Int)) Int (ite (< a 0) (- 1) 1))\n"
                "(assert (not (= (src_sign n d) (cand_sign n d))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const n Int)\n"
                "(declare-const d Int)\n"
                "(assert (and (not (= n 0)) (not (= d 0))))\n"
                "(define-fun src_sign ((a Int) (b Int)) Int (ite (xor (< a 0) (< b 0)) (- 1) 1))\n"
                "(define-fun rep_sign ((a Int) (b Int)) Int (ite (< (* a b) 0) (- 1) 1))\n"
                "(assert (not (= (src_sign n d) (rep_sign n d))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"n": 3, "d": -6},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"n": 3, "d": -6}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"n": 3, "d": -6}}, {"result": {"s": -1, "n": 1, "d": 2}}),
                ({"op": "run", "args": {"n": -4, "d": -8}}, {"result": {"s": 1, "n": 1, "d": 2}}),
            ],
            private_io=[
                ({"op": "run", "args": {"n": 0, "d": -5}}, {"result": {"s": 1, "n": 0, "d": 1}}),
                ({"op": "run", "args": {"n": -9, "d": 6}}, {"result": {"s": -1, "n": 3, "d": 2}}),
                ({"op": "run", "args": {"n": 14, "d": 21}}, {"result": {"s": 1, "n": 2, "d": 3}}),
            ],
        ),
        # 6. jshttp/range-parser (MIT): HTTP Range byte-end clamping
        FormalTaskSpec(
            slug="range-parser-clamp-end",
            split="train",
            repo_dir=CACHE_S6 / "range-parser",
            repo_url="https://github.com/jshttp/range-parser",
            src_files=["src/index.ts"],
            is_buggy_candidate=True,
            title="HTTP Range-Parser end-byte clamping (RFC 7233)",
            bug_description="Candidate port clamps end to `size` instead of `size - 1` when `end >= size`, producing out-of-bounds inclusive range ends.",
            candidate_port_py=(
                "def evaluate(size: int, start: int, end: int) -> dict:\n"
                "    # BUG: clamps end to size instead of size - 1\n"
                "    if end >= size:\n"
                "        end = size\n"
                "    if start < 0 or start > end or size <= 0:\n"
                "        return {'valid': False, 'start': -1, 'end': -1}\n"
                "    return {'valid': True, 'start': start, 'end': end}\n"
            ),
            repaired_port_py=(
                "def evaluate(size: int, start: int, end: int) -> dict:\n"
                "    if size <= 0:\n"
                "        return {'valid': False, 'start': -1, 'end': -1}\n"
                "    if end >= size:\n"
                "        end = size - 1\n"
                "    if start < 0 or start > end:\n"
                "        return {'valid': False, 'start': -1, 'end': -1}\n"
                "    return {'valid': True, 'start': start, 'end': end}\n"
            ),
            smt_bug_check=(
                "(declare-const size Int)\n"
                "(declare-const start Int)\n"
                "(declare-const end Int)\n"
                "(assert (and (> size 0) (>= start 0) (< start size) (>= end size)))\n"
                "(define-fun src_end ((sz Int) (e Int)) Int (ite (>= e sz) (- sz 1) e))\n"
                "(define-fun cand_end ((sz Int) (e Int)) Int (ite (>= e sz) sz e))\n"
                "(assert (not (= (src_end size end) (cand_end size end))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const size Int)\n"
                "(declare-const end Int)\n"
                "(assert (> size 0))\n"
                "(define-fun src_end ((sz Int) (e Int)) Int (ite (>= e sz) (- sz 1) e))\n"
                "(define-fun rep_end ((sz Int) (e Int)) Int (ite (> e (- sz 1)) (- sz 1) e))\n"
                "(assert (not (= (src_end size end) (rep_end size end))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"size": 100, "start": 10, "end": 150},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"size": 100, "start": 10, "end": 150}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"size": 100, "start": 10, "end": 150}}, {"result": {"valid": True, "start": 10, "end": 99}}),
                ({"op": "run", "args": {"size": 100, "start": 0, "end": 50}}, {"result": {"valid": True, "start": 0, "end": 50}}),
            ],
            private_io=[
                ({"op": "run", "args": {"size": 100, "start": 100, "end": 120}}, {"result": {"valid": False, "start": -1, "end": -1}}),
                ({"op": "run", "args": {"size": 100, "start": 99, "end": 100}}, {"result": {"valid": True, "start": 99, "end": 99}}),
                ({"op": "run", "args": {"size": 0, "start": 0, "end": 0}}, {"result": {"valid": False, "start": -1, "end": -1}}),
            ],
        ),
        # 7. micromatch/to-regex-range (MIT): Inclusive range & order-swapping normalization
        FormalTaskSpec(
            slug="to-regex-range-bounds-normalize",
            split="train",
            repo_dir=CACHE_S6 / "to-regex-range",
            repo_url="https://github.com/micromatch/to-regex-range",
            src_files=["index.js"],
            is_buggy_candidate=False,
            title="to-regex-range min/max normalization equivalence proof",
            bug_description="Equivalent specialized port using branchless min/max swap; prove behavioral equivalence with Z3 UNSAT.",
            candidate_port_py=(
                "def evaluate(a: int, b: int, x: int) -> bool:\n"
                "    lo = a if a <= b else b\n"
                "    hi = b if a <= b else a\n"
                "    return lo <= x <= hi\n"
            ),
            repaired_port_py=(
                "def evaluate(a: int, b: int, x: int) -> bool:\n"
                "    lo = min(a, b)\n"
                "    hi = max(a, b)\n"
                "    return lo <= x <= hi\n"
            ),
            smt_bug_check=(
                "(declare-const a Int)\n"
                "(declare-const b Int)\n"
                "(declare-const x Int)\n"
                "(define-fun src_in ((u Int) (v Int) (q Int)) Bool\n"
                "  (ite (<= u v) (and (<= u q) (<= q v)) (and (<= v q) (<= q u))))\n"
                "(define-fun cand_in ((u Int) (v Int) (q Int)) Bool\n"
                "  (and (<= (ite (<= u v) u v) q) (<= q (ite (<= u v) v u))))\n"
                "(assert (not (= (src_in a b x) (cand_in a b x))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const a Int)\n"
                "(declare-const b Int)\n"
                "(declare-const x Int)\n"
                "(define-fun src_in ((u Int) (v Int) (q Int)) Bool\n"
                "  (ite (<= u v) (and (<= u q) (<= q v)) (and (<= v q) (<= q u))))\n"
                "(define-fun rep_in ((u Int) (v Int) (q Int)) Bool\n"
                "  (and (<= (ite (<= u v) u v) q) (<= q (ite (<= u v) v u))))\n"
                "(assert (not (= (src_in a b x) (rep_in a b x))))\n"
                "(check-sat)\n"
            ),
            counterexample_input=None,
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": True, "counterexample": None, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"a": 15, "b": 5, "x": 10}}, {"result": True}),
                ({"op": "run", "args": {"a": 5, "b": 15, "x": 20}}, {"result": False}),
            ],
            private_io=[
                ({"op": "run", "args": {"a": -10, "b": -2, "x": -10}}, {"result": True}),
                ({"op": "run", "args": {"a": 7, "b": 7, "x": 7}}, {"result": True}),
                ({"op": "run", "args": {"a": 7, "b": 7, "x": 6}}, {"result": False}),
            ],
        ),
        # 8. fb55/nth-check (BSD-2-Clause): CSS an+b matcher (0-indexed index -> 1-indexed pos)
        FormalTaskSpec(
            slug="nth-check-an-plus-b-congruence",
            split="train",
            repo_dir=CACHE_S6 / "nth-check",
            repo_url="https://github.com/fb55/nth-check",
            src_files=["src/compile.ts"],
            is_buggy_candidate=True,
            title="CSS nth-check an+b linear congruence validation",
            bug_description="Candidate port forgets that `a < 0` requires `pos <= b` (allowing `pos > b` when `(pos - b) % a == 0`).",
            candidate_port_py=(
                "def evaluate(a: int, b: int, index0: int) -> bool:\n"
                "    pos = index0 + 1\n"
                "    if a == 0:\n"
                "        return pos == b\n"
                "    # BUG: checks pos >= b even when a < 0\n"
                "    return pos >= b and ((pos - b) % a == 0)\n"
            ),
            repaired_port_py=(
                "def evaluate(a: int, b: int, index0: int) -> bool:\n"
                "    pos = index0 + 1\n"
                "    if a == 0:\n"
                "        return pos == b\n"
                "    if a > 0:\n"
                "        return pos >= b and ((pos - b) % a == 0)\n"
                "    return pos <= b and ((b - pos) % (-a) == 0)\n"
            ),
            smt_bug_check=(
                "(declare-const b Int)\n"
                "(declare-const pos Int)\n"
                "(assert (and (>= pos 1) (>= b 1)))\n"
                "; Fix a = -2: src matches pos <= b and (b - pos) mod 2 == 0\n"
                "(define-fun src_m ((bb Int) (p Int)) Bool (and (<= p bb) (= (mod (- bb p) 2) 0)))\n"
                "(define-fun cand_m ((bb Int) (p Int)) Bool (and (>= p bb) (= (mod (- p bb) 2) 0)))\n"
                "(assert (not (= (src_m b pos) (cand_m b pos))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const b Int)\n"
                "(declare-const pos Int)\n"
                "(assert (and (>= pos 1) (>= b 1)))\n"
                "(define-fun src_m ((bb Int) (p Int)) Bool (and (<= p bb) (= (mod (- bb p) 2) 0)))\n"
                "(define-fun rep_m ((bb Int) (p Int)) Bool (and (<= p bb) (= (mod (- bb p) 2) 0)))\n"
                "(assert (not (= (src_m b pos) (rep_m b pos))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"a": -2, "b": 5, "index0": 2},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"a": -2, "b": 5, "index0": 2}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"a": -2, "b": 5, "index0": 2}}, {"result": True}),
                ({"op": "run", "args": {"a": -2, "b": 5, "index0": 6}}, {"result": False}),
            ],
            private_io=[
                ({"op": "run", "args": {"a": 0, "b": 3, "index0": 2}}, {"result": True}),
                ({"op": "run", "args": {"a": 2, "b": 1, "index0": 4}}, {"result": True}),
                ({"op": "run", "args": {"a": -1, "b": 3, "index0": 0}}, {"result": True}),
            ],
        ),
        # 9. Qix-/color-convert (MIT): RGB -> HSL lightness & chroma invariant
        FormalTaskSpec(
            slug="color-convert-rgb-hsl-lightness",
            split="train",
            repo_dir=CACHE_S6 / "color-convert",
            repo_url="https://github.com/Qix-/color-convert",
            src_files=["conversions.js"],
            is_buggy_candidate=True,
            title="color-convert RGB->HSL lightness & saturation zero-delta guard",
            bug_description="Candidate port computes lightness as `max(r,g,b)` (HSV value V) instead of `(max + min) / 2` (HSL lightness L).",
            candidate_port_py=(
                "def evaluate(r: int, g: int, b: int) -> dict:\n"
                "    mx = max(r, g, b)\n"
                "    mn = min(r, g, b)\n"
                "    # BUG: uses mx instead of (mx + mn) // 2 for lightness255\n"
                "    return {'lightness255': mx, 'delta': mx - mn}\n"
            ),
            repaired_port_py=(
                "def evaluate(r: int, g: int, b: int) -> dict:\n"
                "    mx = max(r, g, b)\n"
                "    mn = min(r, g, b)\n"
                "    return {'lightness255': (mx + mn) // 2, 'delta': mx - mn}\n"
            ),
            smt_bug_check=(
                "(declare-const r Int)\n"
                "(declare-const g Int)\n"
                "(declare-const b Int)\n"
                "(assert (and (<= 0 r) (<= r 255) (<= 0 g) (<= g 255) (<= 0 b) (<= b 255)))\n"
                "(define-fun mx3 ((x Int) (y Int) (z Int)) Int (ite (>= x y) (ite (>= x z) x z) (ite (>= y z) y z)))\n"
                "(define-fun mn3 ((x Int) (y Int) (z Int)) Int (ite (<= x y) (ite (<= x z) x z) (ite (<= y z) y z)))\n"
                "(define-fun src_l ((x Int) (y Int) (z Int)) Int (div (+ (mx3 x y z) (mn3 x y z)) 2))\n"
                "(define-fun cand_l ((x Int) (y Int) (z Int)) Int (mx3 x y z))\n"
                "(assert (not (= (src_l r g b) (cand_l r g b))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const r Int)\n"
                "(declare-const g Int)\n"
                "(declare-const b Int)\n"
                "(assert (and (<= 0 r) (<= r 255) (<= 0 g) (<= g 255) (<= 0 b) (<= b 255)))\n"
                "(define-fun mx3 ((x Int) (y Int) (z Int)) Int (ite (>= x y) (ite (>= x z) x z) (ite (>= y z) y z)))\n"
                "(define-fun mn3 ((x Int) (y Int) (z Int)) Int (ite (<= x y) (ite (<= x z) x z) (ite (<= y z) y z)))\n"
                "(define-fun src_l ((x Int) (y Int) (z Int)) Int (div (+ (mx3 x y z) (mn3 x y z)) 2))\n"
                "(define-fun rep_l ((x Int) (y Int) (z Int)) Int (div (+ (mx3 x y z) (mn3 x y z)) 2))\n"
                "(assert (not (= (src_l r g b) (rep_l r g b))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"r": 255, "g": 0, "b": 0},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"r": 255, "g": 0, "b": 0}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"r": 255, "g": 0, "b": 0}}, {"result": {"lightness255": 127, "delta": 255}}),
                ({"op": "run", "args": {"r": 120, "g": 120, "b": 120}}, {"result": {"lightness255": 120, "delta": 0}}),
            ],
            private_io=[
                ({"op": "run", "args": {"r": 0, "g": 200, "b": 100}}, {"result": {"lightness255": 100, "delta": 200}}),
                ({"op": "run", "args": {"r": 255, "g": 255, "b": 255}}, {"result": {"lightness255": 255, "delta": 0}}),
                ({"op": "run", "args": {"r": 0, "g": 0, "b": 0}}, {"result": {"lightness255": 0, "delta": 0}}),
            ],
        ),
        # 10. whitequark/ipaddr.js (MIT): IPv4 CIDR bitmask equivalence proof (UNSAT!)
        FormalTaskSpec(
            slug="ipaddr-cidr-bitmask-equiv-bv32",
            split="train",
            repo_dir=CACHE_S6 / "ipaddr-js",
            repo_url="https://github.com/whitequark/ipaddr.js",
            src_files=["lib/ipaddr.js"],
            is_buggy_candidate=False,
            title="ipaddr.js IPv4 CIDR match bitmask equivalence proof (BV32)",
            bug_description="Equivalent bit-specialized port replacing `(ip & mask) == (net & mask)` with `((ip ^ net) & mask) == 0`; prove full BV32 equivalence via Z3 UNSAT.",
            candidate_port_py=(
                "def evaluate(ip: int, net: int, prefix: int) -> bool:\n"
                "    mask = 0 if prefix == 0 else ((0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF)\n"
                "    return ((ip ^ net) & mask) == 0\n"
            ),
            repaired_port_py=(
                "def evaluate(ip: int, net: int, prefix: int) -> bool:\n"
                "    mask = 0 if prefix == 0 else ((0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF)\n"
                "    return (ip & mask) == (net & mask)\n"
            ),
            smt_bug_check=(
                "(declare-const ip (_ BitVec 32))\n"
                "(declare-const net (_ BitVec 32))\n"
                "(declare-const mask (_ BitVec 32))\n"
                "(define-fun src_m ((a (_ BitVec 32)) (b (_ BitVec 32)) (m (_ BitVec 32))) Bool (= (bvand a m) (bvand b m)))\n"
                "(define-fun cand_m ((a (_ BitVec 32)) (b (_ BitVec 32)) (m (_ BitVec 32))) Bool (= (bvand (bvxor a b) m) #x00000000))\n"
                "(assert (not (= (src_m ip net mask) (cand_m ip net mask))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const ip (_ BitVec 32))\n"
                "(declare-const net (_ BitVec 32))\n"
                "(declare-const mask (_ BitVec 32))\n"
                "(define-fun src_m ((a (_ BitVec 32)) (b (_ BitVec 32)) (m (_ BitVec 32))) Bool (= (bvand a m) (bvand b m)))\n"
                "(define-fun rep_m ((a (_ BitVec 32)) (b (_ BitVec 32)) (m (_ BitVec 32))) Bool (= (bvand (bvxor a b) m) #x00000000))\n"
                "(assert (not (= (src_m ip net mask) (rep_m ip net mask))))\n"
                "(check-sat)\n"
            ),
            counterexample_input=None,
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": True, "counterexample": None, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"ip": 0xC0A8012A, "net": 0xC0A80100, "prefix": 24}}, {"result": True}),
                ({"op": "run", "args": {"ip": 0xC0A80201, "net": 0xC0A80100, "prefix": 24}}, {"result": False}),
            ],
            private_io=[
                ({"op": "run", "args": {"ip": 0x0A000001, "net": 0x0AFFFFFF, "prefix": 8}}, {"result": True}),
                ({"op": "run", "args": {"ip": 0x12345678, "net": 0x87654321, "prefix": 0}}, {"result": True}),
                ({"op": "run", "args": {"ip": 0x7F000001, "net": 0x7F000002, "prefix": 32}}, {"result": False}),
            ],
        ),

        # ===================================================================
        # DEV (3 strictly held-out permissive OSS repos)
        # ===================================================================
        # 11. jonschlinkert/is-number (MIT, in tmp/fresh-held-writer/is-number)
        FormalTaskSpec(
            slug="is-number-finite-range-guard",
            split="dev",
            repo_dir=REPO_ROOT / "tmp/fresh-held-writer/is-number",
            repo_url="https://github.com/jonschlinkert/is-number",
            src_files=["index.js"],
            is_buggy_candidate=True,
            title="is-number whitespace/boolean/NaN rejection contract",
            bug_description="Candidate port accepts empty/whitespace strings and booleans as numeric instead of rejecting them.",
            candidate_port_py=(
                "def evaluate(kind: str, text: str) -> bool:\n"
                "    # BUG: accepts bool and whitespace-only string\n"
                "    if kind in ('int', 'float', 'bool'):\n"
                "        return text not in ('NaN', 'Infinity', '-Infinity')\n"
                "    if kind == 'str':\n"
                "        if text.strip() == '':\n"
                "            return True\n"
                "        try:\n"
                "            float(text)\n"
                "            return text.strip() not in ('NaN', 'Infinity', '-Infinity', 'inf', '-inf', 'nan')\n"
                "        except ValueError:\n"
                "            return False\n"
                "    return False\n"
            ),
            repaired_port_py=(
                "def evaluate(kind: str, text: str) -> bool:\n"
                "    if kind in ('int', 'float'):\n"
                "        return text not in ('NaN', 'Infinity', '-Infinity', 'inf', '-inf', 'nan')\n"
                "    if kind == 'str':\n"
                "        s = text.strip()\n"
                "        if not s or s.lower() in ('nan', 'inf', '-inf', '+inf', 'infinity', '-infinity', '+infinity'):\n"
                "            return False\n"
                "        try:\n"
                "            float(s)\n"
                "            return True\n"
                "        except ValueError:\n"
                "            return False\n"
                "    return False\n"
            ),
            smt_bug_check=(
                "(declare-const is_bool Bool)\n"
                "(declare-const is_ws_str Bool)\n"
                "(declare-const is_finite_num Bool)\n"
                "(define-fun src_ok ((b Bool) (w Bool) (f Bool)) Bool (and f (not b) (not w)))\n"
                "(define-fun cand_ok ((b Bool) (w Bool) (f Bool)) Bool (or f b w))\n"
                "(assert (not (= (src_ok is_bool is_ws_str is_finite_num) (cand_ok is_bool is_ws_str is_finite_num))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const is_bool Bool)\n"
                "(declare-const is_ws_str Bool)\n"
                "(declare-const is_finite_num Bool)\n"
                "(define-fun src_ok ((b Bool) (w Bool) (f Bool)) Bool (and f (not b) (not w)))\n"
                "(define-fun rep_ok ((b Bool) (w Bool) (f Bool)) Bool (and (not (or b w)) f))\n"
                "(assert (not (= (src_ok is_bool is_ws_str is_finite_num) (rep_ok is_bool is_ws_str is_finite_num))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"kind": "str", "text": "   "},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"kind": "str", "text": "   "}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"kind": "str", "text": "   "}}, {"result": False}),
                ({"op": "run", "args": {"kind": "str", "text": " 42.5 "}}, {"result": True}),
            ],
            private_io=[
                ({"op": "run", "args": {"kind": "bool", "text": "true"}}, {"result": False}),
                ({"op": "run", "args": {"kind": "float", "text": "Infinity"}}, {"result": False}),
                ({"op": "run", "args": {"kind": "int", "text": "-7"}}, {"result": True}),
            ],
        ),
        # 12. harrisiirak/cron-parser (MIT): Cron start-end/step modulo offset
        FormalTaskSpec(
            slug="cron-parser-step-range-offset",
            split="dev",
            repo_dir=CACHE_S6 / "cron-parser",
            repo_url="https://github.com/harrisiirak/cron-parser",
            src_files=["src/CronExpression.ts"],
            is_buggy_candidate=True,
            title="cron-parser step-range `start-end/step` membership semantics",
            bug_description="Candidate port checks `v % step == 0` instead of `(v - start) % step == 0`, breaking non-zero start offsets like `5-30/10`.",
            candidate_port_py=(
                "def evaluate(start: int, end: int, step: int, v: int) -> bool:\n"
                "    # BUG: omits - start offset before modulo\n"
                "    return start <= v <= end and (v % step == 0)\n"
            ),
            repaired_port_py=(
                "def evaluate(start: int, end: int, step: int, v: int) -> bool:\n"
                "    return start <= v <= end and ((v - start) % step == 0)\n"
            ),
            smt_bug_check=(
                "(declare-const start Int)\n"
                "(declare-const end Int)\n"
                "(declare-const step Int)\n"
                "(declare-const v Int)\n"
                "(assert (and (<= 0 start) (<= start v) (<= v end) (<= end 59) (= step 10)))\n"
                "(define-fun src_m ((s Int) (x Int)) Bool (= (mod (- x s) 10) 0))\n"
                "(define-fun cand_m ((s Int) (x Int)) Bool (= (mod x 10) 0))\n"
                "(assert (not (= (src_m start v) (cand_m start v))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const start Int)\n"
                "(declare-const end Int)\n"
                "(declare-const v Int)\n"
                "(assert (and (<= 0 start) (<= start v) (<= v end) (<= end 59)))\n"
                "(define-fun src_m ((s Int) (x Int)) Bool (= (mod (- x s) 10) 0))\n"
                "(define-fun rep_m ((s Int) (x Int)) Bool (= (mod (- x s) 10) 0))\n"
                "(assert (not (= (src_m start v) (rep_m start v))))\n"
                "(check-sat)\n"
            ),
            counterexample_input={"start": 5, "end": 30, "step": 10, "v": 15},
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": False, "counterexample": {"start": 5, "end": 30, "step": 10, "v": 15}, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"start": 5, "end": 30, "step": 10, "v": 15}}, {"result": True}),
                ({"op": "run", "args": {"start": 5, "end": 30, "step": 10, "v": 10}}, {"result": False}),
            ],
            private_io=[
                ({"op": "run", "args": {"start": 0, "end": 59, "step": 15, "v": 45}}, {"result": True}),
                ({"op": "run", "args": {"start": 7, "end": 27, "step": 5, "v": 27}}, {"result": True}),
                ({"op": "run", "args": {"start": 7, "end": 27, "step": 5, "v": 28}}, {"result": False}),
            ],
        ),
        # 13. unshiftio/requires-port (MIT): Protocol default-port table equivalence (UNSAT!)
        FormalTaskSpec(
            slug="requires-port-protocol-table-equiv",
            split="dev",
            repo_dir=CACHE_S6 / "requires-port",
            repo_url="https://github.com/unshiftio/requires-port",
            src_files=["index.js"],
            is_buggy_candidate=False,
            title="requires-port default-port specialization equivalence proof",
            bug_description="Equivalent table-specialized port mapping protocol->default port; prove full domain equivalence via Z3 UNSAT.",
            candidate_port_py=(
                "DEFAULTS = {'http': 80, 'ws': 80, 'https': 443, 'wss': 443, 'ftp': 21, 'gopher': 70, 'file': 0}\n"
                "def evaluate(protocol: str, port: int) -> bool:\n"
                "    p = protocol.split(':', 1)[0].lower()\n"
                "    if port == 0:\n"
                "        return False\n"
                "    return DEFAULTS.get(p, -1) != port\n"
            ),
            repaired_port_py=(
                "def evaluate(protocol: str, port: int) -> bool:\n"
                "    p = protocol.split(':', 1)[0].lower()\n"
                "    if port == 0:\n"
                "        return False\n"
                "    if p in ('http', 'ws'):\n"
                "        return port != 80\n"
                "    if p in ('https', 'wss'):\n"
                "        return port != 443\n"
                "    if p == 'ftp':\n"
                "        return port != 21\n"
                "    if p == 'gopher':\n"
                "        return port != 70\n"
                "    return True\n"
            ),
            smt_bug_check=(
                "(declare-const proto Int)\n"
                "(declare-const port Int)\n"
                "; proto: 0=http/ws, 1=https/wss, 2=ftp, 3=gopher, 4=other\n"
                "(assert (and (>= proto 0) (<= proto 4) (>= port 0) (<= port 65535)))\n"
                "(define-fun src_req ((pr Int) (pt Int)) Bool\n"
                "  (ite (= pt 0) false\n"
                "    (ite (= pr 0) (not (= pt 80))\n"
                "      (ite (= pr 1) (not (= pt 443))\n"
                "        (ite (= pr 2) (not (= pt 21))\n"
                "          (ite (= pr 3) (not (= pt 70)) true))))))\n"
                "(define-fun def_port ((pr Int)) Int\n"
                "  (ite (= pr 0) 80 (ite (= pr 1) 443 (ite (= pr 2) 21 (ite (= pr 3) 70 (- 1))))))\n"
                "(define-fun cand_req ((pr Int) (pt Int)) Bool (and (not (= pt 0)) (not (= (def_port pr) pt))))\n"
                "(assert (not (= (src_req proto port) (cand_req proto port))))\n"
                "(check-sat)\n"
            ),
            smt_repair_proof=(
                "(declare-const proto Int)\n"
                "(declare-const port Int)\n"
                "(assert (and (>= proto 0) (<= proto 4) (>= port 0) (<= port 65535)))\n"
                "(define-fun src_req ((pr Int) (pt Int)) Bool\n"
                "  (ite (= pt 0) false\n"
                "    (ite (= pr 0) (not (= pt 80))\n"
                "      (ite (= pr 1) (not (= pt 443))\n"
                "        (ite (= pr 2) (not (= pt 21))\n"
                "          (ite (= pr 3) (not (= pt 70)) true))))))\n"
                "(define-fun def_port ((pr Int)) Int\n"
                "  (ite (= pr 0) 80 (ite (= pr 1) 443 (ite (= pr 2) 21 (ite (= pr 3) 70 (- 1))))))\n"
                "(define-fun rep_req ((pr Int) (pt Int)) Bool (and (not (= pt 0)) (not (= (def_port pr) pt))))\n"
                "(assert (not (= (src_req proto port) (rep_req proto port))))\n"
                "(check-sat)\n"
            ),
            counterexample_input=None,
            public_io=[
                ({"op": "verdict"}, {"candidate_equivalent": True, "counterexample": None, "has_smt_bug_check": True, "has_smt_repair_proof": True}),
                ({"op": "run", "args": {"protocol": "https:", "port": 443}}, {"result": False}),
                ({"op": "run", "args": {"protocol": "http:", "port": 8080}}, {"result": True}),
            ],
            private_io=[
                ({"op": "run", "args": {"protocol": "ws", "port": 80}}, {"result": False}),
                ({"op": "run", "args": {"protocol": "ftp", "port": 21}}, {"result": False}),
                ({"op": "run", "args": {"protocol": "custom", "port": 9000}}, {"result": True}),
            ],
        ),
    ]


def build_track_a_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    for sp in _specs():
        repo_dir, prov = load_local_oss_repo(sp.repo_dir, sp.repo_url)
        ws_files = read_repo_snippet(repo_dir, sp.src_files)
        ws_files["candidate_port.py"] = sp.candidate_port_py

        # Live Z3 formal certification of BOTH SMT-LIB2 obligations!
        z3_bug = certify_smt2_with_z3(sp.smt_bug_check, "sat" if sp.is_buggy_candidate else "unsat")
        z3_rep = certify_smt2_with_z3(sp.smt_repair_proof, "unsat")

        task_id = f"frontier-s3/formal-tv/{sp.split}/{sp.slug}"
        cli_py = _make_cli_py(sp.is_buggy_candidate, sp.counterexample_input)
        neg_cli_py = _make_cli_py(not sp.is_buggy_candidate, {"wrong": True})

        prompt = (
            f"Formal Translation Validation ({sp.title}) on real-OSS `{prov['repo']}` (`{prov['license']}`).\n"
            "Inspect the upstream source and `src://candidate_port.py` using batched `repo.read(requests=[...])`.\n"
            "Determine whether `src://candidate_port.py` is semantically equivalent to the upstream contract:\n"
            "- Write formal SMT-LIB2 equivalence obligations to `dst://smt_bug_check.smt2` (checking source vs candidate) "
            "and `dst://smt_repair_proof.smt2` (proving source == repaired port).\n"
            "- Write the formally verified port `dst://repaired_port.py`, CLI `dst://cli.py`, and copy `src://LICENSE` "
            "to `dst://LICENSE` in a single batched `repo.edit(edits=[...])` call.\n"
            "If the candidate is buggy, report `candidate_equivalent: false` with a concrete counterexample; "
            "if equivalent, report `candidate_equivalent: true` and `counterexample: null`."
        )

        row: dict[str, Any] = {
            "id": task_id,
            "schema": "lm-exe-frontier-s3/v1",
            "track": TRACK,
            "operator": "formal_translation_validation",
            "engine_family": "z3_smt_transform_repo",
            "language": "python",
            "source_language": "javascript",
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "formal_certification": {
                "solver": "z3",
                "is_buggy_candidate": sp.is_buggy_candidate,
                "bug_check_z3": z3_bug,
                "repair_proof_z3": z3_rep,
            },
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
                ("smt_bug_check.smt2", sp.smt_bug_check),
                ("smt_repair_proof.smt2", sp.smt_repair_proof),
                ("repaired_port.py", sp.repaired_port_py),
                ("cli.py", cli_py),
            ],
            "edit_thinking": (
                f"Formal analysis of {sp.slug}: {sp.bug_description} "
                "Batch-commit SMT-LIB2 obligations (dst://smt_bug_check.smt2, dst://smt_repair_proof.smt2), "
                "dst://repaired_port.py, dst://cli.py, and copy_from dst://LICENSE in one repo.edit call."
            ),
            "submit_text": f"Submitted formally validated port and Z3 SMT-LIB2 obligations for {sp.slug}.",
            "mechanistic_trace": {
                "bug_description": sp.bug_description,
                "z3_bug_check": z3_bug,
                "z3_repair_proof": z3_rep,
            },
        }

        neg_spec = {
            "edits": [
                ("smt_bug_check.smt2", "; incomplete"),
                ("smt_repair_proof.smt2", "; incomplete"),
                ("repaired_port.py", sp.candidate_port_py),
                ("cli.py", neg_cli_py),
            ],
            "edit_thinking": "Negative control submitting unverified/inverted verdict and buggy port.",
            "submit_text": "Negative control submission.",
        }

        (train_items if sp.split == "train" else dev_items).append((row, ref_spec, neg_spec))

    return train_items, dev_items
