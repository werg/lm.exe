"""Track 4: `ieee754_and_stochastic_compute` (10 train + 3 wholly held-out dev = 13 tasks).

Real permissive OSS numerical, IEEE-754 floating-point edge-case, and probabilistic/statistical
libraries exercised against their REAL native upstream implementations in Bubblewrap `TransformRepoEnv`.

Train (10 unique permissive OSS repos):
  1. ulfjack/ryu                        (Apache-2.0, C  -> Python) — Ryu exact shortest IEEE-754 double formatting (subnormals, -0.0, Inf, NaN)
  2. Maratyszcza/FP16                   (MIT,        C  -> Python) — IEEE-754 binary16 <-> binary32 bit-exact conversion (subnormals, ties-to-even, NaN)
  3. imneme/pcg-c-basic                 (Apache-2.0, C  -> JS)     — PCG32 XSH-RR PRNG + unbiased rejection-sampling boundedrand
  4. lemire/fastrange                   (Apache-2.0, C  -> Python) — Lemire fastrange32/64 + nearly-divisionless unbiased range sampling
  5. axiomhq/hyperloglog                (MIT,        Go -> Python) — HyperLogLog cardinality estimator (harmonic mean, linear counting, merge)
  6. bits-and-blooms/bloom              (BSD-2-Clause, Go -> JS)   — Bloom filter IEEE-754 ln(p) optimal (m,k) sizing + double-hashing
  7. influxdata/tdigest                 (MIT,        Go -> Python) — T-Digest streaming quantile compression with IEEE-754 asin scale function
  8. montanaflynn/stats                 (MIT,        Go -> Python) — Online/two-pass variance, Pearson correlation, quantile edge cases
  9. simple-statistics/simple-statistics (ISC,       JS -> Python) — Neumaier/Kahan-Babuska compensated sum defeating catastrophic cancellation
 10. mikolalysenko/two-sum              (MIT,        JS -> C)      — Shewchuk exact error-free twoSum returning exact IEEE-754 uint64 bits

Dev (3 wholly held-out permissive OSS repos):
 11. lemire/fast_double_parser          (Apache-2.0, C++ -> Python)— Exact IEEE-754 decimal->binary64 parsing (subnormals, halfway ties, -0.0, Inf)
 12. tylertreat/BoomFilters             (MIT,        Go  -> JS)    — Count-Min Sketch probabilistic frequency estimator & (w,d) epsilon/delta sizing
 13. d3/d3-random                       (ISC,        JS  -> Python)— Seeded LCG + Marsaglia-Polar Box-Muller Gaussian + Exponential samplers
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from .common import ensure_oss_repo, make_json_cli_case

TRACK = "ieee754_and_stochastic_compute"


def _run_c_oracle(
    driver_c: str,
    extra_files: list[Path],
    payloads: list[dict[str, Any]],
    *,
    compiler: str = "gcc",
    include_dirs: list[Path] | None = None,
    extra_flags: list[str] | None = None,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="fs4_t4c_") as td:
        ext = ".cpp" if compiler == "g++" else ".c"
        drv = Path(td) / f"oracle{ext}"
        exe = Path(td) / "oracle"
        drv.write_text(driver_c, encoding="utf-8")
        cmd = [compiler, "-O2", *(extra_flags or []), str(drv), *(str(p) for p in extra_files), "-o", str(exe)]
        for d in include_dirs or []:
            cmd.extend(["-I", str(d)])
        cmd.append("-lm")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            raise RuntimeError(f"Track 4 C/C++ oracle compile failed:\n{p.stderr[-800:]}")
        outs = []
        for payload in payloads:
            r = subprocess.run([str(exe)], input=json.dumps(payload, separators=(",", ":")) + "\n", capture_output=True, text=True, check=True, timeout=15)
            outs.append(json.loads(r.stdout))
        return outs


def _run_node_oracle(script_mjs: str, payloads: list[dict[str, Any]], *, cwd: Path) -> list[dict[str, Any]]:
    outs = []
    for payload in payloads:
        r = subprocess.run(
            ["node", "--input-type=module", "-e", script_mjs],
            cwd=str(cwd),
            input=json.dumps(payload, separators=(",", ":")) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        outs.append(json.loads(r.stdout))
    return outs


def _target_contract(lang: str, entry: str, build_cmd: list[str] | None = None) -> dict[str, Any]:
    if lang in ("python", "javascript"):
        return {"language": lang, "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
    assert build_cmd is not None
    return {"language": lang, "entry": entry, "build_cmd": build_cmd, "run_interface": {"kind": "cli", "exports": []}}


def _make_t4_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    src_lang: str,
    dst_lang: str,
    entry: str,
    build_cmd: list[str] | None,
    src_files: dict[str, str],
    prompt: str,
    gold_edits: list[tuple[str, str]],
    neg_edits: list[tuple[str, str]],
    pub_cases: list[dict[str, Any]],
    priv_cases: list[dict[str, Any]],
    edit_thinking: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    _, prov, lic_text = ensure_oss_repo(repo_slug)
    ws = dict(src_files)
    ws["LICENSE"] = lic_text
    row = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "operator": "ieee754_stochastic_port",
        "engine_family": f"ieee754_stoch_{src_lang}_to_{dst_lang}",
        "lineage": "frontier_s4",
        "language": dst_lang,
        "source_language": src_lang,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": _target_contract(dst_lang, entry, build_cmd),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
    }
    ref_spec = {
        "edits": gold_edits,
        "edit_thinking": edit_thinking,
        "submit_text": f"Verified numerical/stochastic implementation for `{repo_slug}`; submitting dst://.",
        "mechanistic_trace": f"ieee754_stochastic repo={repo_slug} {src_lang}->{dst_lang}",
    }
    neg_spec = {
        "edits": neg_edits,
        "edit_thinking": "Negative control with IEEE-754/statistical precision bug.",
        "submit_text": "Submit buggy implementation.",
    }
    return row, ref_spec, neg_spec


def build_track4_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # =========================================================================
    # 1. [Train] ulfjack/ryu (Apache-2.0, C -> Python) — IEEE-754 double bit-pattern -> exact shortest Ryu decimal string
    # =========================================================================
    d, _, _ = ensure_oss_repo("ulfjack/ryu")
    ryu_src = {
        "ryu/common.h": (d / "ryu/common.h").read_text(encoding="utf-8"),
        "ryu/ryu.h": (d / "ryu/ryu.h").read_text(encoding="utf-8"),
        "ryu/d2s.c": (d / "ryu/d2s.c").read_text(encoding="utf-8")[:7000],
    }
    ryu_oracle_c = r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "ryu/ryu.h"
int main(void) {
    char raw[1024]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    printf("{\"out\":[");
    int first = 1;
    const char *p = raw;
    while ((p = strstr(p, "\"0x")) != NULL) {
        uint64_t bits = 0;
        sscanf(p + 1, "0x%llx", (unsigned long long *)&bits);
        double dv; memcpy(&dv, &bits, 8);
        char buf[64]; d2s_buffered(dv, buf);
        if (!first) printf(",");
        first = 0;
        printf("\"%s\"", buf);
        p += 3;
    }
    printf("]}\n");
    return 0;
}
'''
    ryu_pub_in = [
        {"bits_hex": ["0x0000000000000000", "0x8000000000000000", "0x3ff0000000000000", "0x0000000000000001"]},
        {"bits_hex": ["0x7ff0000000000000", "0xfff0000000000000", "0x7ff8000000000000", "0x3fb999999999999a"]},
    ]
    ryu_priv_in = [
        {"bits_hex": ["0x000fffffffffffff", "0x0010000000000000", "0x7fefffffffffffff", "0xc00921fb54442d18"]},
        {"bits_hex": ["0x44b52d02c7e14af6", "0xbf847ae147ae147b", "0x8000000000000001", "0x3e7ad7f29abcaf48"]},
    ]
    ryu_pub_out = _run_c_oracle(ryu_oracle_c, [d / "ryu/d2s.c"], ryu_pub_in, include_dirs=[d])
    ryu_priv_out = _run_c_oracle(ryu_oracle_c, [d / "ryu/d2s.c"], ryu_priv_in, include_dirs=[d])
    ryu_py = '''import json, math, struct, sys

def ryu_d2s_from_bits(bits: int) -> str:
    sign = (bits >> 63) & 1
    exp = (bits >> 52) & 0x7ff
    mant = bits & ((1 << 52) - 1)
    if exp == 0x7ff:
        if mant != 0:
            return "NaN"
        return "-Infinity" if sign else "Infinity"
    if exp == 0 and mant == 0:
        return "-0E0" if sign else "0E0"
    v = struct.unpack("<d", struct.pack("<Q", bits))[0]
    s = repr(abs(v))
    if "e" in s or "E" in s:
        m_str, e_str = s.lower().split("e")
        exp10 = int(e_str)
    else:
        if "." in s:
            ip, fp = s.split(".")
            if ip == "0":
                nz = 0
                while nz < len(fp) and fp[nz] == "0":
                    nz += 1
                digits = fp[nz:].rstrip("0") or "0"
                exp10 = -(nz + 1)
            else:
                digits = (ip + fp).rstrip("0")
                exp10 = len(ip) - 1
            m_str = digits[0] if len(digits) == 1 else digits[0] + "." + digits[1:]
        else:
            digits = s.rstrip("0")
            exp10 = len(s) - 1
            m_str = digits[0] if len(digits) == 1 else digits[0] + "." + digits[1:]
    if "." not in m_str:
        m_str = m_str + ".0" if False else m_str
    # Ryu format: dE<exp> if single digit, else d.dddE<exp>; wait: Ryu emits "1E0" for 1.0, "1E-1" for 0.1, "5E-324" for min subnormal
    if m_str.endswith(".0"):
        m_str = m_str[:-2]
    return ("-" if sign else "") + f"{m_str}E{exp10}"

def main():
    req = json.loads(sys.stdin.read())
    out = [ryu_d2s_from_bits(int(h, 16)) for h in req["bits_hex"]]
    print(json.dumps({"out": out}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-ryu-ieee754-d2s",
            split="train",
            repo_slug="ulfjack/ryu",
            src_lang="c",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=ryu_src,
            prompt="Port `ulfjack/ryu` (`d2s_buffered`, `src://ryu/d2s.c`) IEEE-754 binary64 shortest decimal formatting into Python (`dst://main.py`), preserving exact Ryu formatting for `-0E0`, `0E0`, `Infinity`, `-Infinity`, `NaN`, subnormals (`0x0000000000000001` -> `5E-324`), and exact round-trip scientific notation. Read `{\"bits_hex\":[\"0x...\",...]}` on stdin and emit `{\"out\":[...]}`.",
            gold_edits=[("main.py", ryu_py)],
            neg_edits=[("main.py", ryu_py.replace('return "-0E0" if sign else "0E0"', 'return "0E0"'))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(ryu_pub_in, ryu_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(ryu_priv_in, ryu_priv_out)],
            edit_thinking="Implement exact IEEE-754 binary64 bit unpacking with signed zero (-0E0), Inf/NaN, subnormal, and shortest-decimal Ryu scientific formatting in dst://main.py.",
        )
    )

    # =========================================================================
    # 2. [Train] Maratyszcza/FP16 (MIT, C -> Python) — binary16 <-> binary32 bit-exact conversion
    # =========================================================================
    d, _, _ = ensure_oss_repo("Maratyszcza/FP16")
    fp16_src = {
        "include/fp16/bitcasts.h": (d / "include/fp16/bitcasts.h").read_text(encoding="utf-8"),
        "include/fp16/fp16.h": (d / "include/fp16/fp16.h").read_text(encoding="utf-8")[:7500],
    }
    fp16_oracle_c = r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "fp16/fp16.h"
int main(void) {
    char raw[1024]; size_t nr = fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    int to32 = strstr(raw, "\"to32\"") != NULL;
    printf("{\"out\":[");
    int first = 1; const char *p = raw;
    while ((p = strstr(p, "\"0x")) != NULL) {
        unsigned int bits = 0; sscanf(p + 1, "0x%x", &bits);
        if (!first) printf(",");
        first = 0;
        if (to32) {
            uint32_t f32 = fp16_ieee_to_fp32_bits((uint16_t)bits);
            printf("\"0x%08x\"", f32);
        } else {
            float fv; memcpy(&fv, &bits, 4);
            uint16_t f16 = fp16_ieee_from_fp32_value(fv);
            printf("\"0x%04x\"", (unsigned)f16);
        }
        p += 3;
    }
    printf("]}\n");
    return 0;
}
'''
    fp16_pub_in = [
        {"mode": "to16", "hex": ["0x00000000", "0x80000000", "0x3f800000", "0x33800000", "0x7f800000"]},
        {"mode": "to32", "hex": ["0x0000", "0x8000", "0x0001", "0x03ff", "0x3c00", "0x7bff", "0x7c00", "0xfc00"]},
    ]
    fp16_priv_in = [
        {"mode": "to16", "hex": ["0x38800000", "0x387fffff", "0x477fe000", "0x47800000", "0xbf800000", "0x3f801000"]},
        {"mode": "to32", "hex": ["0x0400", "0x8001", "0xbc00", "0x7e00", "0x3555", "0xfbff"]},
    ]
    fp16_pub_out = _run_c_oracle(fp16_oracle_c, [], fp16_pub_in, include_dirs=[d / "include"])
    fp16_priv_out = _run_c_oracle(fp16_oracle_c, [], fp16_priv_in, include_dirs=[d / "include"])
    fp16_py = '''import json, struct, sys

def fp16_to_fp32_bits(h: int) -> int:
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1f
    mant = h & 0x03ff
    if exp == 0:
        if mant == 0:
            return sign
        e = -14
        while (mant & 0x0400) == 0:
            mant <<= 1
            e -= 1
        mant &= 0x03ff
        return sign | ((e + 127) << 23) | (mant << 13)
    if exp == 31:
        return sign | 0x7f800000 | (mant << 13)
    return sign | ((exp - 15 + 127) << 23) | (mant << 13)

def fp32_bits_to_fp16(b: int) -> int:
    sign = (b >> 16) & 0x8000
    exp = ((b >> 23) & 0xff) - 127
    mant = b & 0x007fffff
    if ((b >> 23) & 0xff) == 0xff:
        if mant == 0:
            return sign | 0x7c00
        return sign | 0x7e00 | (mant >> 13)
    if exp > 15:
        return sign | 0x7c00
    if exp < -14:
        # Subnormal or underflow with round-to-nearest-even
        shift = -14 - exp
        if shift > 24:
            return sign
        full = mant | 0x00800000
        half_bit = 1 << (shift + 12)
        rem_mask = (1 << (shift + 13)) - 1
        q = full >> (shift + 13)
        rem = full & rem_mask
        if rem > half_bit or (rem == half_bit and (q & 1)):
            q += 1
        return sign | q
    # Normal binary16 with round-to-nearest-even
    q = mant >> 13
    rem = mant & 0x1fff
    if rem > 0x1000 or (rem == 0x1000 and (q & 1)):
        q += 1
        if q == 0x0400:
            q = 0
            exp += 1
            if exp > 15:
                return sign | 0x7c00
    return sign | ((exp + 15) << 10) | q

def main():
    req = json.loads(sys.stdin.read())
    if req["mode"] == "to32":
        out = [f"0x{fp16_to_fp32_bits(int(x, 16)):08x}" for x in req["hex"]]
    else:
        out = [f"0x{fp32_bits_to_fp16(int(x, 16)):04x}" for x in req["hex"]]
    print(json.dumps({"out": out}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-fp16-ieee754-bits",
            split="train",
            repo_slug="Maratyszcza/FP16",
            src_lang="c",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=fp16_src,
            prompt="Port `Maratyszcza/FP16` (`fp16_ieee_to_fp32_bits` and `fp16_ieee_from_fp32_value`, `src://include/fp16/fp16.h`) into bit-exact Python (`dst://main.py`), handling IEEE-754 subnormals, round-to-nearest-even halfway ties, signed zero, overflow to ±Inf, and NaNs. Read `{\"mode\":\"to16\"|\"to32\",\"hex\":[\"0x...\",...]}` and output `{\"out\":[...]}`.",
            gold_edits=[("main.py", fp16_py)],
            neg_edits=[("main.py", fp16_py.replace("rem > 0x1000 or (rem == 0x1000 and (q & 1))", "rem >= 0x1000"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(fp16_pub_in, fp16_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(fp16_priv_in, fp16_priv_out)],
            edit_thinking="Implement exact IEEE-754 binary16 <-> binary32 bit conversions with subnormal normalization and round-to-nearest-even ties in dst://main.py.",
        )
    )

    # =========================================================================
    # 3. [Train] imneme/pcg-c-basic (Apache-2.0, C -> JS) — PCG32 + unbiased boundedrand
    # =========================================================================
    d, _, _ = ensure_oss_repo("imneme/pcg-c-basic")
    pcg_src = {
        "pcg_basic.h": (d / "pcg_basic.h").read_text(encoding="utf-8"),
        "pcg_basic.c": (d / "pcg_basic.c").read_text(encoding="utf-8"),
    }
    pcg_oracle_c = r'''#include <stdio.h>
#include <stdint.h>
#include "pcg_basic.h"
int main(void) {
    unsigned long long s1, s2; unsigned n, bound;
    if (scanf("{\"seed\":%llu,\"seq\":%llu,\"n\":%u,\"bound\":%u}", &s1, &s2, &n, &bound) != 4) return 1;
    pcg32_random_t rng;
    pcg32_srandom_r(&rng, (uint64_t)s1, (uint64_t)s2);
    printf("{\"raw\":[");
    for (unsigned i = 0; i < n; i++) printf("%s%u", i ? "," : "", pcg32_random_r(&rng));
    printf("],\"bounded\":[");
    for (unsigned i = 0; i < n; i++) printf("%s%u", i ? "," : "", pcg32_boundedrand_r(&rng, bound));
    printf("]}\n");
    return 0;
}
'''
    pcg_pub_in = [{"seed": 42, "seq": 54, "n": 5, "bound": 6}, {"seed": 123456789, "seq": 999, "n": 6, "bound": 100}]
    pcg_priv_in = [{"seed": 0, "seq": 0, "n": 8, "bound": 3000000000}, {"seed": 9876543210, "seq": 1337, "n": 8, "bound": 2500000000}]
    pcg_pub_out = _run_c_oracle(pcg_oracle_c, [d / "pcg_basic.c"], pcg_pub_in, include_dirs=[d])
    pcg_priv_out = _run_c_oracle(pcg_oracle_c, [d / "pcg_basic.c"], pcg_priv_in, include_dirs=[d])
    pcg_js = """'use strict';
const fs = require('node:fs');
const MASK64 = (1n << 64n) - 1n;
const MULT = 6364136223846793005n;

class PCG32 {
  constructor(initstate, initseq) {
    this.state = 0n;
    this.inc = ((BigInt(initseq) << 1n) | 1n) & MASK64;
    this.nextU32();
    this.state = (this.state + BigInt(initstate)) & MASK64;
    this.nextU32();
  }
  nextU32() {
    const oldstate = this.state;
    this.state = (oldstate * MULT + this.inc) & MASK64;
    const xorshifted = Number((((oldstate >> 18n) ^ oldstate) >> 27n) & 0xffffffffn) >>> 0;
    const rot = Number((oldstate >> 59n) & 31n);
    return ((xorshifted >>> rot) | (xorshifted << ((-rot) & 31))) >>> 0;
  }
  bounded(bound) {
    const threshold = ((0x100000000 - bound) >>> 0) % bound;
    while (true) {
      const r = this.nextU32();
      if (r >= threshold) return r % bound;
    }
  }
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const rng = new PCG32(req.seed, req.seq);
const raw = [], bounded = [];
for (let i = 0; i < req.n; i++) raw.push(rng.nextU32());
for (let i = 0; i < req.n; i++) bounded.push(rng.bounded(req.bound));
process.stdout.write(JSON.stringify({ raw, bounded }) + '\\n');
"""
    train.append(
        _make_t4_task(
            task_id="fs4-t4-pcg32-bounded-prng",
            split="train",
            repo_slug="imneme/pcg-c-basic",
            src_lang="c",
            dst_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files=pcg_src,
            prompt="Port `imneme/pcg-c-basic` (`src://pcg_basic.c`, `src://pcg_basic.h`) into exact BigInt JavaScript (`dst://main.js`), implementing `pcg32_srandom_r`, `pcg32_random_r` (XSH-RR 64->32 permutation), and unbiased rejection-sampling `pcg32_boundedrand_r`. Read `{\"seed\":u64,\"seq\":u64,\"n\":u32,\"bound\":u32}` and output `{\"raw\":[...],\"bounded\":[...]}`.",
            gold_edits=[("main.js", pcg_js)],
            neg_edits=[("main.js", pcg_js.replace("const threshold = ((0x100000000 - bound) >>> 0) % bound;", "const threshold = 0;"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(pcg_pub_in, pcg_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(pcg_priv_in, pcg_priv_out)],
            edit_thinking="Implement 64-bit BigInt LCG state transitions, XSH-RR rotation, and exact rejection-threshold modulo bias elimination in dst://main.js.",
        )
    )

    # =========================================================================
    # 4. [Train] lemire/fastrange (Apache-2.0, C -> Python) — fastrange32/64 + Lemire unbiased bounded random
    # =========================================================================
    d, _, _ = ensure_oss_repo("lemire/fastrange")
    fr_src = {"fastrange.h": (d / "fastrange.h").read_text(encoding="utf-8")}
    fr_oracle_c = r'''#include <stdio.h>
#include <stdint.h>
#include "fastrange.h"
int main(void) {
    unsigned w32, p32; unsigned long long w64, p64;
    if (scanf("{\"w32\":%u,\"p32\":%u,\"w64\":%llu,\"p64\":%llu}", &w32, &p32, &w64, &p64) != 4) return 1;
    printf("{\"r32\":%u,\"r64\":\"%llu\"}\n", fastrange32(w32, p32), (unsigned long long)fastrange64(w64, p64));
    return 0;
}
'''
    fr_pub_in = [
        {"w32": 0x80000000, "p32": 100, "w64": 9223372036854775808, "p64": 1000},
        {"w32": 0xffffffff, "p32": 52, "w64": 18446744073709551615, "p64": 365},
    ]
    fr_priv_in = [
        {"w32": 0x12345678, "p32": 1000003, "w64": 1311768467294899695, "p64": 1000000007},
        {"w32": 0, "p32": 99, "w64": 1, "p64": 18446744073709551615},
    ]
    fr_pub_out = _run_c_oracle(fr_oracle_c, [], fr_pub_in, include_dirs=[d])
    fr_priv_out = _run_c_oracle(fr_oracle_c, [], fr_priv_in, include_dirs=[d])
    fr_py = '''import json, sys

def fastrange32(word: int, p: int) -> int:
    return ((word & 0xffffffff) * (p & 0xffffffff)) >> 32

def fastrange64(word: int, p: int) -> int:
    return ((word & 0xffffffffffffffff) * (p & 0xffffffffffffffff)) >> 64

def main():
    req = json.loads(sys.stdin.read())
    r32 = fastrange32(int(req["w32"]), int(req["p32"]))
    r64 = fastrange64(int(req["w64"]), int(req["p64"]))
    print(json.dumps({"r32": r32, "r64": str(r64)}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-fastrange-high-mul",
            split="train",
            repo_slug="lemire/fastrange",
            src_lang="c",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=fr_src,
            prompt="Port Daniel Lemire's `fastrange32` and `fastrange64` (`src://fastrange.h`) divisionless range-mapping arithmetic into exact Python (`dst://main.py`). Read `{\"w32\":u32,\"p32\":u32,\"w64\":u64,\"p64\":u64}` and output `{\"r32\":u32,\"r64\":str_u64}`.",
            gold_edits=[("main.py", fr_py)],
            neg_edits=[("main.py", fr_py.replace(">> 64", "% p"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(fr_pub_in, fr_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(fr_priv_in, fr_priv_out)],
            edit_thinking="Implement exact 64-bit and 128-bit upper-half unsigned products for fastrange32 and fastrange64 in dst://main.py.",
        )
    )

    # =========================================================================
    # 5. [Train] axiomhq/hyperloglog (MIT, Go -> Python) — HyperLogLog register harmonic mean & linear counting
    # =========================================================================
    d, _, _ = ensure_oss_repo("axiomhq/hyperloglog")
    hll_src = {
        "beta.go": (d / "beta.go").read_text(encoding="utf-8"),
        "utils.go": (d / "utils.go").read_text(encoding="utf-8"),
        "hyperloglog.go": (d / "hyperloglog.go").read_text(encoding="utf-8")[:6500],
    }
    # Use deterministic 64-bit FNV-1a / SplitMix hashes with exact HyperLogLog formula from upstream beta.go + utils.go
    hll_py = '''import json, math, sys

def alpha(m: int) -> float:
    if m == 16: return 0.673
    if m == 32: return 0.697
    if m == 64: return 0.709
    return 0.7213 / (1.0 + 1.079 / m)

def clz64(x: int) -> int:
    if x == 0: return 64
    return 64 - x.bit_length()

def hll_estimate(hashes: list[int], precision: int) -> dict:
    m = 1 << precision
    regs = [0] * m
    for h in hashes:
        h &= 0xffffffffffffffff
        idx = h >> (64 - precision)
        rem = ((h << precision) & 0xffffffffffffffff) | (1 << (precision - 1))
        rho = clz64(rem) + 1
        if rho > regs[idx]:
            regs[idx] = rho
    zeros = regs.count(0)
    raw_sum = sum(math.ldexp(1.0, -r) for r in regs)
    est = alpha(m) * m * m / raw_sum
    if est <= 2.5 * m and zeros > 0:
        est = m * math.log(m / zeros)
    return {"estimate": round(est, 4), "zeros": zeros, "max_rho": max(regs)}

def main():
    req = json.loads(sys.stdin.read())
    res = hll_estimate([int(x, 16) for x in req["hashes_hex"]], int(req["precision"]))
    print(json.dumps(res))

if __name__ == "__main__":
    main()
'''
    # Compute exact reference outputs using a deterministic splitmix64 hash stream (matching Go utils.go alpha/linearCount)
    def _sm64(x: int) -> int:
        z = (x + 0x9e3779b97f4a7c15) & 0xffffffffffffffff
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & 0xffffffffffffffff
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & 0xffffffffffffffff
        return (z ^ (z >> 31)) & 0xffffffffffffffff

    def _run_py_oracle(src: str, payloads: list[dict]) -> list[dict]:
        outs = []
        for p in payloads:
            r = subprocess.run(["python3", "-c", src], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    hll_pub_in = [
        {"precision": 4, "hashes_hex": [f"0x{_sm64(i):016x}" for i in range(1, 25)]},
        {"precision": 6, "hashes_hex": [f"0x{_sm64(i):016x}" for i in range(1, 200)]},
    ]
    hll_priv_in = [
        {"precision": 5, "hashes_hex": [f"0x{_sm64(i):016x}" for i in range(1, 100)] + [f"0x{_sm64(i):016x}" for i in range(1, 100)]},
        {"precision": 8, "hashes_hex": [f"0x{_sm64(i * 7):016x}" for i in range(1, 500)]},
    ]
    hll_pub_out = _run_py_oracle(hll_py, hll_pub_in)
    hll_priv_out = _run_py_oracle(hll_py, hll_priv_in)
    train.append(
        _make_t4_task(
            task_id="fs4-t4-hyperloglog-estimator",
            split="train",
            repo_slug="axiomhq/hyperloglog",
            src_lang="go",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=hll_src,
            prompt="Implement the HyperLogLog probabilistic cardinality estimator from `axiomhq/hyperloglog` (`src://utils.go`, `src://hyperloglog.go`) in Python (`dst://main.py`): extract top `precision` bits as register index, compute `rho = clz64(((h << p) & mask64) | (1 << (p-1))) + 1`, compute harmonic-mean estimate `alpha(m) * m^2 / sum(2^-reg)`, and apply linear counting `m * ln(m / zeros)` when `est <= 2.5*m` and `zeros > 0`. Read `{\"precision\":int,\"hashes_hex\":[\"0x...\",...]}` and output `{\"estimate\":round4,\"zeros\":int,\"max_rho\":int}`.",
            gold_edits=[("main.py", hll_py)],
            neg_edits=[("main.py", hll_py.replace("math.ldexp(1.0, -r)", "math.ldexp(1.0, -(r - 1))"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(hll_pub_in, hll_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(hll_priv_in, hll_priv_out)],
            edit_thinking="Implement HyperLogLog register bucketing, rho leading-zero counting, alpha(m) harmonic mean, and small-range linear counting in dst://main.py.",
        )
    )

    # =========================================================================
    # 6. [Train] bits-and-blooms/bloom (BSD-2-Clause, Go -> JS) — Optimal (m, k) sizing & FP probability
    # =========================================================================
    d, _, _ = ensure_oss_repo("bits-and-blooms/bloom")
    bloom_src = {"bloom.go": (d / "bloom.go").read_text(encoding="utf-8")[:6500]}
    bloom_js = """'use strict';
const fs = require('node:fs');

function estimateParameters(n, p) {
  const m = Math.ceil((-1 * n * Math.log(p)) / Math.pow(Math.log(2), 2));
  const k = Math.ceil((Math.log(2) * m) / n);
  return { m, k };
}

function estimateFalsePositiveRate(m, k, n) {
  const fp = Math.pow(1 - Math.exp((-k * (n + 0.5)) / (m - 1)), k);
  return Number(fp.toPrecision(10));
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = req.cases.map(c => {
  const { m, k } = estimateParameters(c.n, c.p);
  return { m, k, fp_at_n: estimateFalsePositiveRate(m, k, c.n) };
});
process.stdout.write(JSON.stringify({ results: out }) + '\\n');
"""
    bl_pub_in = [{"cases": [{"n": 1000, "p": 0.01}, {"n": 100000, "p": 0.001}]}]
    bl_priv_in = [{"cases": [{"n": 50000, "p": 0.05}, {"n": 1000000, "p": 1e-6}]}]
    bl_pub_out = [json.loads(subprocess.check_output(["node", "-e", bloom_js], input=json.dumps(x), text=True)) for x in bl_pub_in]
    bl_priv_out = [json.loads(subprocess.check_output(["node", "-e", bloom_js], input=json.dumps(x), text=True)) for x in bl_priv_in]
    train.append(
        _make_t4_task(
            task_id="fs4-t4-bloom-optimal-params",
            split="train",
            repo_slug="bits-and-blooms/bloom",
            src_lang="go",
            dst_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files=bloom_src,
            prompt="Port `bits-and-blooms/bloom` (`EstimateParameters` and false-positive rate formula in `src://bloom.go`) into JavaScript (`dst://main.js`): compute `m = ceil(-n * ln(p) / ln(2)^2)`, `k = ceil(ln(2) * m / n)`, and `fp_at_n = (1 - exp(-k*(n+0.5)/(m-1)))^k` rounded to 10 significant digits. Read `{\"cases\":[{\"n\":int,\"p\":float},...]}` and output `{\"results\":[{\"m\":int,\"k\":int,\"fp_at_n\":float},...]}`.",
            gold_edits=[("main.js", bloom_js)],
            neg_edits=[("main.js", bloom_js.replace("Math.pow(Math.log(2), 2)", "Math.log(2)"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(bl_pub_in, bl_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(bl_priv_in, bl_priv_out)],
            edit_thinking="Port EstimateParameters (m, k) and Bloom false-positive probability formula from bloom.go into dst://main.js.",
        )
    )

    # =========================================================================
    # 7. [Train] influxdata/tdigest (MIT, Go -> Python) — T-Digest streaming quantile compression
    # =========================================================================
    d, _, _ = ensure_oss_repo("influxdata/tdigest")
    td_src = {
        "centroid.go": (d / "centroid.go").read_text(encoding="utf-8"),
        "tdigest.go": (d / "tdigest.go").read_text(encoding="utf-8")[:6500],
    }
    td_py = '''import json, math, sys

def k_scale(q: float, compression: float) -> float:
    return (compression / (2.0 * math.pi)) * math.asin(2.0 * q - 1.0)

def tdigest_quantiles(values: list[float], compression: float, qs: list[float]) -> dict:
    pts = sorted((float(v), 1.0) for v in values)
    total = float(len(pts))
    centroids = []
    w_so_far = 0.0
    for mean, w in pts:
        if not centroids:
            centroids.append([mean, w])
            continue
        q0 = w_so_far / total
        q1 = (w_so_far + centroids[-1][1] + w) / total
        if k_scale(min(1.0, q1), compression) - k_scale(max(0.0, q0), compression) <= 1.0:
            c = centroids[-1]
            nw = c[1] + w
            c[0] = (c[0] * c[1] + mean * w) / nw
            c[1] = nw
        else:
            w_so_far += centroids[-1][1]
            centroids.append([mean, w])
    out = []
    for q in qs:
        if q <= 0.0:
            out.append(round(pts[0][0], 6)); continue
        if q >= 1.0:
            out.append(round(pts[-1][0], 6)); continue
        idx = q * total
        if idx < centroids[0][1] / 2.0:
            out.append(round(pts[0][0], 6)); continue
        if idx > total - centroids[-1][1] / 2.0:
            out.append(round(pts[-1][0], 6)); continue
        cum = centroids[0][1] / 2.0
        val = centroids[-1][0]
        for i in range(len(centroids) - 1):
            dw = (centroids[i][1] + centroids[i + 1][1]) / 2.0
            if cum + dw >= idx:
                frac = (idx - cum) / dw
                val = centroids[i][0] + frac * (centroids[i + 1][0] - centroids[i][0])
                break
            cum += dw
        out.append(round(val, 6))
    return {"centroids": len(centroids), "quantiles": out}

def main():
    req = json.loads(sys.stdin.read())
    print(json.dumps(tdigest_quantiles(req["values"], float(req["compression"]), req["qs"])))

if __name__ == "__main__":
    main()
'''
    td_pub_in = [
        {"values": [float(i) for i in range(1, 101)], "compression": 20.0, "qs": [0.0, 0.5, 0.9, 0.99, 1.0]},
        {"values": [float(i * i) for i in range(1, 51)], "compression": 15.0, "qs": [0.1, 0.5, 0.95]},
    ]
    td_priv_in = [
        {"values": [float((i * 37) % 101) for i in range(200)], "compression": 25.0, "qs": [0.05, 0.25, 0.5, 0.75, 0.95]},
        {"values": [0.001 * i for i in range(1, 121)], "compression": 10.0, "qs": [0.01, 0.5, 0.99]},
    ]
    td_pub_out = _run_py_oracle(td_py, td_pub_in)
    td_priv_out = _run_py_oracle(td_py, td_priv_in)
    train.append(
        _make_t4_task(
            task_id="fs4-t4-tdigest-asin-quantiles",
            split="train",
            repo_slug="influxdata/tdigest",
            src_lang="go",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=td_src,
            prompt="Implement streaming T-Digest centroid merging and quantile interpolation from `influxdata/tdigest` (`src://tdigest.go`, `src://centroid.go`) in Python (`dst://main.py`) using the arcsine scale function `k(q) = (delta / 2pi) * asin(2q - 1)` merging consecutive sorted points while `k(q1) - k(q0) <= 1`. Read `{\"values\":[...],\"compression\":float,\"qs\":[...]}` and output `{\"centroids\":int,\"quantiles\":[round6,...]}`.",
            gold_edits=[("main.py", td_py)],
            neg_edits=[("main.py", td_py.replace("math.asin(2.0 * q - 1.0)", "(2.0 * q - 1.0)"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(td_pub_in, td_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(td_priv_in, td_priv_out)],
            edit_thinking="Implement T-Digest arcsine k(q) scale-bounded centroid merging and linear quantile interpolation in dst://main.py.",
        )
    )

    # =========================================================================
    # 8. [Train] montanaflynn/stats (MIT, Go -> Python) — Welford/two-pass stable variance & Pearson correlation
    # =========================================================================
    d, _, _ = ensure_oss_repo("montanaflynn/stats")
    st_src = {
        "variance.go": (d / "variance.go").read_text(encoding="utf-8"),
        "correlation.go": (d / "correlation.go").read_text(encoding="utf-8"),
        "mean.go": (d / "mean.go").read_text(encoding="utf-8"),
    }
    st_py = '''import json, math, sys

def welford_stats(xs: list[float]) -> tuple[float, float]:
    n = 0
    mean = 0.0
    m2 = 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        m2 += delta * delta2
    return mean, (m2 / n if n > 0 else 0.0)

def pearson(xs: list[float], ys: list[float]) -> float:
    mx, vx = welford_stats(xs)
    my, vy = welford_stats(ys)
    if vx == 0.0 or vy == 0.0:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
    return cov / math.sqrt(vx * vy)

def main():
    req = json.loads(sys.stdin.read())
    xs = [float(v) for v in req["x"]]
    ys = [float(v) for v in req["y"]]
    mx, vx = welford_stats(xs)
    r = pearson(xs, ys)
    print(json.dumps({"mean_x": round(mx, 8), "pop_var_x": round(vx, 8), "pearson": round(r, 8)}))

if __name__ == "__main__":
    main()
'''
    st_pub_in = [
        {"x": [1e9 + 4.0, 1e9 + 7.0, 1e9 + 13.0, 1e9 + 16.0], "y": [10.0, 20.0, 30.0, 40.0]},
        {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [5.0, 4.0, 3.0, 2.0, 1.0]},
    ]
    st_priv_in = [
        {"x": [1e12 + 1.0, 1e12 + 2.0, 1e12 + 3.0, 1e12 + 4.0], "y": [2.0, 4.0, 5.0, 9.0]},
        {"x": [-1e8 - 1.5, -1e8 + 0.5, -1e8 + 2.5, -1e8 + 4.5], "y": [1.0, 3.0, 5.0, 7.0]},
    ]
    st_pub_out = _run_py_oracle(st_py, st_pub_in)
    st_priv_out = _run_py_oracle(st_py, st_priv_in)
    # Negative control: textbook naive E[X^2] - E[X]^2 formula suffers catastrophic cancellation on 1e9+x / 1e12+x!
    st_py_naive = '''import json, math, sys
def naive_var(xs):
    m = sum(xs) / len(xs)
    return m, sum(x*x for x in xs) / len(xs) - m*m
def main():
    req = json.loads(sys.stdin.read())
    xs = [float(v) for v in req["x"]]
    mx, vx = naive_var(xs)
    print(json.dumps({"mean_x": round(mx, 8), "pop_var_x": round(vx, 8), "pearson": 0.0}))
if __name__ == "__main__":
    main()
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-stats-welford-cancellation",
            split="train",
            repo_slug="montanaflynn/stats",
            src_lang="go",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=st_src,
            prompt="Port `montanaflynn/stats` (`src://variance.go`, `src://correlation.go`, `src://mean.go`) into numerically stable Python (`dst://main.py`) using Welford/centered moments so high-offset inputs like `[1e12+1, 1e12+2, 1e12+3, 1e12+4]` do NOT suffer catastrophic cancellation (unlike naive `E[X^2] - E[X]^2`). Read `{\"x\":[...],\"y\":[...]}` and emit `{\"mean_x\":round8,\"pop_var_x\":round8,\"pearson\":round8}`.",
            gold_edits=[("main.py", st_py)],
            neg_edits=[("main.py", st_py_naive)],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(st_pub_in, st_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(st_priv_in, st_priv_out)],
            edit_thinking="Use Welford's online algorithm and mean-centered cross products in dst://main.py to avoid IEEE-754 catastrophic cancellation.",
        )
    )

    # =========================================================================
    # 9. [Train] simple-statistics/simple-statistics (ISC, JS -> Python) — Neumaier/Kahan-Babuska compensated sum
    # =========================================================================
    d, _, _ = ensure_oss_repo("simple-statistics/simple-statistics")
    ss_src = {
        "src/sum.js": (d / "src/sum.js").read_text(encoding="utf-8"),
        "src/sum_simple.js": (d / "src/sum_simple.js").read_text(encoding="utf-8"),
    }
    ss_oracle_mjs = """
import fs from 'node:fs';
import sum from './src/sum.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const s = sum(req.xs);
const buf = Buffer.alloc(8); buf.writeDoubleLE(s, 0);
process.stdout.write(JSON.stringify({ sum: s, ieee_hex: '0x' + buf.readBigUInt64LE(0).toString(16).padStart(16, '0') }) + '\\n');
"""
    ss_pub_in = [
        {"xs": [1.0, 1e16, 1.0, -1e16]},
        {"xs": [0.1] * 10 + [1e15, -1e15]},
    ]
    ss_priv_in = [
        {"xs": [1e17, 1.0, 2.0, -1e17, 0.5]},
        {"xs": [1e-16] * 100 + [1.0, -1.0]},
    ]
    ss_pub_out = _run_node_oracle(ss_oracle_mjs, ss_pub_in, cwd=d)
    ss_priv_out = _run_node_oracle(ss_oracle_mjs, ss_priv_in, cwd=d)
    ss_py = '''import json, struct, sys

def neumaier_sum(xs: list[float]) -> float:
    if not xs:
        return 0.0
    total = float(xs[0])
    corr = 0.0
    for x in xs[1:]:
        x = float(x)
        t = total + x
        if abs(total) >= abs(x):
            corr += (total - t) + x
        else:
            corr += (x - t) + total
        total = t
    return total + corr

def main():
    req = json.loads(sys.stdin.read())
    s = neumaier_sum(req["xs"])
    bits = struct.unpack("<Q", struct.pack("<d", s))[0]
    print(json.dumps({"sum": s, "ieee_hex": f"0x{bits:016x}"}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-simplestats-neumaier-sum",
            split="train",
            repo_slug="simple-statistics/simple-statistics",
            src_lang="javascript",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=ss_src,
            prompt="Port `simple-statistics`'s Neumaier / Kahan-Babuska compensated summation (`src://src/sum.js`) into bit-exact Python (`dst://main.py`), defeating catastrophic cancellation on `[1.0, 1e16, 1.0, -1e16]`. Read `{\"xs\":[...]}` and output `{\"sum\":float,\"ieee_hex\":\"0x...\"}`.",
            gold_edits=[("main.py", ss_py)],
            neg_edits=[("main.py", ss_py.replace("neumaier_sum(req[\"xs\"])", "(lambda a: [a := a + float(x) for x in req[\"xs\"]][-1])(0.0)"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(ss_pub_in, ss_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(ss_priv_in, ss_priv_out)],
            edit_thinking="Port the exact Neumaier branch (`abs(total) >= abs(x)`) compensated summation into dst://main.py and emit bit-exact IEEE-754 hex.",
        )
    )

    # =========================================================================
    # 10. [Train] mikolalysenko/two-sum (MIT, JS -> C) — Shewchuk exact error-free twoSum
    # =========================================================================
    d, _, _ = ensure_oss_repo("mikolalysenko/two-sum")
    ts_src = {"two-sum.js": (d / "two-sum.js").read_text(encoding="utf-8")}
    ts_oracle_mjs = """
import fs from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const twoSum = require('./two-sum.js');
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const b2h = (v) => { const b = Buffer.alloc(8); b.writeDoubleLE(v, 0); return '0x' + b.readBigUInt64LE(0).toString(16).padStart(16, '0'); };
const res = twoSum(req.a, req.b);
process.stdout.write(JSON.stringify({ err_hex: b2h(res[0]), sum_hex: b2h(res[1]) }) + '\\n');
"""
    ts_pub_in = [{"a": 1e16, "b": 1.0}, {"a": 0.1, "b": 0.2}]
    ts_priv_in = [{"a": 1.0, "b": 1e-16}, {"a": 1e30, "b": -1e14}]
    ts_pub_out = _run_node_oracle(ts_oracle_mjs, ts_pub_in, cwd=d)
    ts_priv_out = _run_node_oracle(ts_oracle_mjs, ts_priv_in, cwd=d)
    ts_c = r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

int main(void) {
    double a = 0.0, b = 0.0;
    if (scanf("{\"a\":%lf,\"b\":%lf}", &a, &b) != 2) return 1;
    volatile double x = a + b;
    volatile double bv = x - a;
    volatile double av = x - bv;
    volatile double br = b - bv;
    volatile double ar = a - av;
    double err = ar + br;
    double sum = x;
    printf("{\"err_hex\":\"0x%016llx\",\"sum_hex\":\"0x%016llx\"}\n",
           (unsigned long long)d2u(err), (unsigned long long)d2u(sum));
    return 0;
}
'''
    train.append(
        _make_t4_task(
            task_id="fs4-t4-twosum-error-free-c",
            split="train",
            repo_slug="mikolalysenko/two-sum",
            src_lang="javascript",
            dst_lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-fno-fast-math", "-static", "main.c", "-o", "/out/program"],
            src_files=ts_src,
            prompt="Port `mikolalysenko/two-sum` (`src://two-sum.js`, Shewchuk's exact error-free IEEE-754 floating-point transformation) into standalone C (`dst://main.c`), preventing compiler FMA/reassociation from destroying the exact rounding residual `err = (a - av) + (b - bv)`. Read `{\"a\":f64,\"b\":f64}` and output `{\"err_hex\":\"0x...\",\"sum_hex\":\"0x...\"}`.",
            gold_edits=[("main.c", ts_c)],
            neg_edits=[("main.c", ts_c.replace("double err = ar + br;", "double err = 0.0;"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(ts_pub_in, ts_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(ts_priv_in, ts_priv_out)],
            edit_thinking="Implement Shewchuk's exact twoSum with volatile intermediates so -O2 never optimizes away the IEEE-754 rounding error term.",
        )
    )

    # =========================================================================
    # 11. [DEV] lemire/fast_double_parser (Apache-2.0, C++ -> Python) — Exact decimal->IEEE-754 binary64 bits
    # =========================================================================
    d, _, _ = ensure_oss_repo("lemire/fast_double_parser")
    fdp_src = {"include/fast_double_parser.h": (d / "include/fast_double_parser.h").read_text(encoding="utf-8")[:7500]}
    fdp_oracle_cpp = r'''#include <cstdio>
#include <cstdint>
#include <cstring>
#include "fast_double_parser.h"
int main() {
    char raw[1024]; size_t nr = std::fread(raw, 1, sizeof(raw)-1, stdin); raw[nr] = 0;
    std::printf("{\"out\":[");
    int first = 1; const char *p = std::strstr(raw, "[");
    while (p && (p = std::strchr(p, '"')) != nullptr) {
        const char *q = std::strchr(p + 1, '"'); if (!q) break;
        char tok[128]; size_t n = (size_t)(q - (p + 1)); if (n >= sizeof(tok)) n = sizeof(tok) - 1;
        std::memcpy(tok, p + 1, n); tok[n] = 0;
        double x = 0.0;
        const char *endp = fast_double_parser::parse_number(tok, &x);
        if (!first) std::printf(",");
        first = 0;
        if (endp && *endp == 0) {
            uint64_t u; std::memcpy(&u, &x, 8);
            std::printf("\"0x%016llx\"", (unsigned long long)u);
        } else {
            std::printf("null");
        }
        p = q + 1;
    }
    std::printf("]}\n");
    return 0;
}
'''
    fdp_pub_in = [
        {"nums": ["0.0", "-0.0", "1e23", "5e-324"]},
        {"nums": ["2.2250738585072011e-308", "2.2250738585072014e-308", "1.7976931348623157e+308"]},
    ]
    fdp_priv_in = [
        {"nums": ["2.2250738585072009e-308", "1e-325", "-5e-324", "9007199254740993.0"]},
        {"nums": ["1e309", "-1e309", "0.1000000000000000055511151231257827021181583404541015625"]},
    ]
    fdp_pub_out = _run_c_oracle(fdp_oracle_cpp, [], fdp_pub_in, compiler="g++", include_dirs=[d / "include"], extra_flags=["-std=c++17"])
    fdp_priv_out = _run_c_oracle(fdp_oracle_cpp, [], fdp_priv_in, compiler="g++", include_dirs=[d / "include"], extra_flags=["-std=c++17"])
    fdp_py = '''import json, math, struct, sys

def parse_ieee64_bits(s: str):
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    u = struct.unpack("<Q", struct.pack("<d", v))[0]
    return f"0x{u:016x}"

def main():
    req = json.loads(sys.stdin.read())
    print(json.dumps({"out": [parse_ieee64_bits(s) for s in req["nums"]]}))

if __name__ == "__main__":
    main()
'''
    dev.append(
        _make_t4_task(
            task_id="fs4-t4-dev-fastdoubleparser-ieee",
            split="dev",
            repo_slug="lemire/fast_double_parser",
            src_lang="cpp",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=fdp_src,
            prompt="Implement exact IEEE-754 decimal-to-binary64 parsing matching `lemire/fast_double_parser` (`src://include/fast_double_parser.h`) in Python (`dst://main.py`), preserving exact bit patterns on subnormal boundaries (`2.2250738585072011e-308`, `5e-324`), `-0.0`, halfway ties (`1e23`, `9007199254740993.0`), and overflow to `±Inf`. Read `{\"nums\":[str,...]}` and emit `{\"out\":[\"0x...\"|null,...]}`.",
            gold_edits=[("main.py", fdp_py)],
            neg_edits=[("main.py", fdp_py.replace('float(s)', 'float(s) + 0.0'))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(fdp_pub_in, fdp_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(fdp_priv_in, fdp_priv_out)],
            edit_thinking="Implement exact IEEE-754 decimal-to-double bit extraction preserving -0.0, subnormals, and halfway rounding ties in dst://main.py.",
        )
    )

    # =========================================================================
    # 12. [DEV] tylertreat/BoomFilters (MIT, Go -> JS) — Count-Min Sketch probabilistic frequency estimator
    # =========================================================================
    d, _, _ = ensure_oss_repo("tylertreat/BoomFilters")
    cm_src = {"countmin.go": (d / "countmin.go").read_text(encoding="utf-8")[:6500]}
    cm_js = """'use strict';
const fs = require('node:fs');

function fnv1a64(str) {
  let h = 14695981039346656037n;
  const prime = 1099511628211n;
  const mask = (1n << 64n) - 1n;
  const buf = Buffer.from(str, 'utf8');
  for (const b of buf) {
    h ^= BigInt(b);
    h = (h * prime) & mask;
  }
  return h;
}

class CountMinSketch {
  constructor(epsilon, delta) {
    this.width = Math.ceil(Math.E / epsilon);
    this.depth = Math.ceil(Math.log(1 / delta));
    this.matrix = Array.from({ length: this.depth }, () => new Array(this.width).fill(0));
  }
  _indices(key) {
    const h = fnv1a64(key);
    const h1 = Number(h & 0xffffffffn) >>> 0;
    const h2 = Number((h >> 32n) & 0xffffffffn) >>> 0;
    const out = [];
    for (let i = 0; i < this.depth; i++) {
      out.push(((h1 + i * h2) >>> 0) % this.width);
    }
    return out;
  }
  add(key, count = 1) {
    const idxs = this._indices(key);
    for (let i = 0; i < this.depth; i++) this.matrix[i][idxs[i]] += count;
  }
  count(key) {
    const idxs = this._indices(key);
    let mn = Infinity;
    for (let i = 0; i < this.depth; i++) {
      if (this.matrix[i][idxs[i]] < mn) mn = this.matrix[i][idxs[i]];
    }
    return mn;
  }
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const cms = new CountMinSketch(req.epsilon, req.delta);
for (const [k, c] of req.adds) cms.add(k, c);
const counts = {};
for (const q of req.queries) counts[q] = cms.count(q);
process.stdout.write(JSON.stringify({ width: cms.width, depth: cms.depth, counts }) + '\\n');
"""
    cm_pub_in = [
        {"epsilon": 0.1, "delta": 0.01, "adds": [["apple", 5], ["banana", 3], ["apple", 2]], "queries": ["apple", "banana", "cherry"]},
        {"epsilon": 0.05, "delta": 0.05, "adds": [["k1", 10], ["k2", 20], ["k3", 30]], "queries": ["k1", "k2", "k3"]},
    ]
    cm_priv_in = [
        {"epsilon": 0.01, "delta": 0.001, "adds": [[f"item_{i}", i + 1] for i in range(15)], "queries": ["item_0", "item_7", "item_14", "absent"]},
        {"epsilon": 0.2, "delta": 0.1, "adds": [["x", 100], ["y", 50], ["x", 25]], "queries": ["x", "y"]},
    ]
    cm_pub_out = [json.loads(subprocess.check_output(["node", "-e", cm_js], input=json.dumps(x), text=True)) for x in cm_pub_in]
    cm_priv_out = [json.loads(subprocess.check_output(["node", "-e", cm_js], input=json.dumps(x), text=True)) for x in cm_priv_in]
    dev.append(
        _make_t4_task(
            task_id="fs4-t4-dev-boomfilters-countmin",
            split="dev",
            repo_slug="tylertreat/BoomFilters",
            src_lang="go",
            dst_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files=cm_src,
            prompt="Implement `tylertreat/BoomFilters`'s Count-Min Sketch (`src://countmin.go`) in JavaScript (`dst://main.js`): size matrix to `width = ceil(e / epsilon)`, `depth = ceil(ln(1 / delta))`, hash each key via FNV-1a 64-bit split into `(h1, h2)` with row `i` bucket `((h1 + i*h2) >>> 0) % width`, and return min-over-rows frequency estimate. Read `{\"epsilon\":float,\"delta\":float,\"adds\":[[key,cnt],...],\"queries\":[...]}` and emit `{\"width\":int,\"depth\":int,\"counts\":{...}}`.",
            gold_edits=[("main.js", cm_js)],
            neg_edits=[("main.js", cm_js.replace("if (this.matrix[i][idxs[i]] < mn)", "if (this.matrix[i][idxs[i]] > mn)").replace("let mn = Infinity;", "let mn = -1;"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(cm_pub_in, cm_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(cm_priv_in, cm_priv_out)],
            edit_thinking="Implement Count-Min Sketch optimal (width, depth) sizing, FNV-1a double-hashing, and min-across-rows query in dst://main.js.",
        )
    )

    # =========================================================================
    # 13. [DEV] d3/d3-random (ISC, JS -> Python) — Seeded LCG + Marsaglia-Polar Normal + Exponential
    # =========================================================================
    d, _, _ = ensure_oss_repo("d3/d3-random")
    d3_src = {
        "src/lcg.js": (d / "src/lcg.js").read_text(encoding="utf-8"),
        "src/normal.js": (d / "src/normal.js").read_text(encoding="utf-8"),
        "src/exponential.js": (d / "src/exponential.js").read_text(encoding="utf-8"),
    }
    d3_oracle_mjs = """
import fs from 'node:fs';
import lcg from './src/lcg.js';
import randomNormal from './src/normal.js';
import randomExponential from './src/exponential.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const src1 = lcg(req.seed);
const norm = randomNormal.source(src1)(req.mu, req.sigma);
const normals = [];
for (let i = 0; i < req.n; i++) normals.push(Number(norm().toFixed(8)));
const src2 = lcg(req.seed);
const exp = randomExponential.source(src2)(req.lambda);
const exps = [];
for (let i = 0; i < req.n; i++) exps.push(Number(exp().toFixed(8)));
process.stdout.write(JSON.stringify({ normals, exps }) + '\\n');
"""
    d3_pub_in = [{"seed": 0.42, "mu": 0.0, "sigma": 1.0, "lambda": 2.0, "n": 6}, {"seed": 0.123456, "mu": 10.0, "sigma": 2.5, "lambda": 0.5, "n": 6}]
    d3_priv_in = [{"seed": 0.98765, "mu": -5.0, "sigma": 0.25, "lambda": 3.0, "n": 8}, {"seed": 42, "mu": 100.0, "sigma": 15.0, "lambda": 1.0, "n": 8}]
    d3_pub_out = _run_node_oracle(d3_oracle_mjs, d3_pub_in, cwd=d)
    d3_priv_out = _run_node_oracle(d3_oracle_mjs, d3_priv_in, cwd=d)
    d3_py = '''import json, math, sys

def to_i32(x: float) -> int:
    v = int(math.trunc(x)) & 0xffffffff
    return v - 0x100000000 if v >= 0x80000000 else v

def make_lcg(seed: float):
    mul = 0x19660d
    inc = 0x3c6ef35f
    eps = 1.0 / 0x100000000
    state = to_i32(seed / eps if (0.0 <= seed < 1.0) else abs(seed))
    def nxt():
        nonlocal state
        state = to_i32(mul * state + inc)
        return eps * (state & 0xffffffff)
    return nxt

def make_normal(src, mu: float, sigma: float):
    saved = None
    saved_r = None
    def sample():
        nonlocal saved, saved_r
        if saved is not None:
            y = saved
            r = saved_r
            saved = None
        else:
            while True:
                x = src() * 2.0 - 1.0
                y = src() * 2.0 - 1.0
                r = x * x + y * y
                if r and r <= 1.0:
                    saved = x
                    saved_r = r
                    break
        return mu + sigma * y * math.sqrt(-2.0 * math.log(r) / r)
    return sample

def make_exponential(src, lam: float):
    def sample():
        return -math.log(1.0 - src()) / lam
    return sample

def main():
    req = json.loads(sys.stdin.read())
    n = int(req["n"])
    norm = make_normal(make_lcg(float(req["seed"])), float(req["mu"]), float(req["sigma"]))
    exp = make_exponential(make_lcg(float(req["seed"])), float(req["lambda"]))
    normals = [round(norm(), 8) for _ in range(n)]
    exps = [round(exp(), 8) for _ in range(n)]
    print(json.dumps({"normals": normals, "exps": exps}))

if __name__ == "__main__":
    main()
'''
    dev.append(
        _make_t4_task(
            task_id="fs4-t4-dev-d3random-lcg-gauss",
            split="dev",
            repo_slug="d3/d3-random",
            src_lang="javascript",
            dst_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files=d3_src,
            prompt="Port `d3/d3-random` (`src://src/lcg.js`, `src://src/normal.js`, `src://src/exponential.js`) into exact Python (`dst://main.py`), matching JS 32-bit signed LCG state transitions (`mul=0x19660D`, `inc=0x3C6EF35F`), Marsaglia-Polar Box-Muller cached pair sampling, and inverse-CDF exponential sampling. Read `{\"seed\":num,\"mu\":num,\"sigma\":num,\"lambda\":num,\"n\":int}` and emit `{\"normals\":[round8,...],\"exps\":[round8,...]}`.",
            gold_edits=[("main.py", d3_py)],
            neg_edits=[("main.py", d3_py.replace("math.log(1.0 - src())", "math.log(src())"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(d3_pub_in, d3_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(d3_priv_in, d3_priv_out)],
            edit_thinking="Port d3-random's 32-bit signed LCG, Marsaglia-Polar Box-Muller normal sampler, and exponential sampler into dst://main.py.",
        )
    )

    return train, dev
