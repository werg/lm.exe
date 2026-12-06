"""Track 2: `real_binary_decompilation` (10 train + 3 wholly held-out dev = 13 tasks).

Compiles real permissive OSS C algorithms/parsers/codecs/crypto with `gcc -O1/-O2` (x86_64 ELF)
or `zig cc -target wasm32-freestanding -O2` (WASM32), places ONLY the real disassembly, `.rodata`
tables, binary section summary, ABI spec, and `LICENSE` into `src://` (zero C source leak!),
and verifies lifted Python/JS/C implementations semantically against the real compiled native
OSS binary in Bubblewrap `TransformRepoEnv`.

Train (10 unique permissive OSS repos):
  1. kokke/tiny-AES-c         (Unlicense)    x86_64 -O2 ELF -> Python (AES-128 ECB/CBC)
  2. B-Con/crypto-algorithms  (Unlicense)    WASM32 -O2     -> JS     (RC4 / ARCFOUR stream cipher)
  3. atomicobject/heatshrink  (ISC)          x86_64 -O1 ELF -> Python (LZSS bitstream decoder)
  4. Cyan4973/xxHash          (BSD-2-Clause) x86_64 -O2 ELF -> JS     (XXH32 hash)
  5. lz4/lz4                  (BSD-2-Clause) WASM32 -O2     -> Python (LZ4 block decompressor)
  6. DaveGamble/cJSON         (MIT)          x86_64 -O1 ELF -> JS     (JSON hex4 / UTF-16 surrogate -> UTF-8)
  7. jwerle/murmurhash.c      (MIT)          WASM32 -O2     -> Python (MurmurHash3-32)
  8. nothings/stb             (MIT)          x86_64 -O2 ELF -> C      (stb_crc32 + stb_adler32)
  9. skeeto/pdjson            (Unlicense)    x86_64 -O1 ELF -> Python (streaming JSON tokenizer)
 10. zhicheng/base64          (Unlicense)    WASM32 -O2     -> JS     (Base64 encode/decode)

Dev (3 wholly held-out permissive OSS repos):
 11. veorq/SipHash            (CC0-1.0)      x86_64 -O2 ELF -> Python (SipHash-2-4 64-bit PRF)
 12. floodyberry/poly1305-donna (MIT)        x86_64 -O2 ELF -> JS     (Poly1305 128-bit MAC)
 13. richgel999/miniz         (MIT)          WASM32 -O2     -> Python (mz_adler32 + mz_crc32)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from .common import ensure_oss_repo, make_json_cli_case

TRACK = "real_binary_decompilation"


def _compile_x86_disasm(
    c_files: list[Path],
    *,
    opt: str = "-O2",
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    symbols: list[str] | None = None,
    max_disasm_chars: int = 18000,
) -> tuple[str, str, str]:
    """Compile real OSS C source(s) to x86_64 ELF `.o` and return `(disasm_s, rodata_txt, elf_info)`."""
    with tempfile.TemporaryDirectory(prefix="fs4_x86_") as td:
        out_o = Path(td) / "target.o"
        cmd = ["gcc", opt, "-fno-asynchronous-unwind-tables", "-fno-stack-protector", "-c"]
        for d in include_dirs or []:
            cmd.extend(["-I", str(d)])
        for df in defines or []:
            cmd.append(f"-D{df}")
        if len(c_files) == 1:
            cmd.extend([str(c_files[0]), "-o", str(out_o)])
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
        else:
            objs = []
            for idx, cf in enumerate(c_files):
                oi = Path(td) / f"u{idx}.o"
                subprocess.run([*cmd, str(cf), "-o", str(oi)], check=True, capture_output=True, text=True, timeout=30)
                objs.append(str(oi))
            subprocess.run(["ld", "-r", *objs, "-o", str(out_o)], check=True, capture_output=True, text=True, timeout=30)

        if symbols:
            dis_parts = []
            for sym in symbols:
                p = subprocess.run(
                    ["objdump", f"--disassemble={sym}", "-M", "intel", "--no-show-raw-insn", str(out_o)],
                    capture_output=True, text=True, check=True, timeout=20,
                )
                dis_parts.append(p.stdout)
            disasm = "\n".join(dis_parts)
        else:
            disasm = subprocess.check_output(
                ["objdump", "-d", "-M", "intel", "--no-show-raw-insn", str(out_o)],
                text=True, timeout=20,
            )

        ro = subprocess.run(["objdump", "-s", "-j", ".rodata", str(out_o)], capture_output=True, text=True, timeout=20)
        rodata = ro.stdout if ro.returncode == 0 and ro.stdout.strip() else "(no .rodata section)\n"
        nm_out = subprocess.check_output(["nm", "--defined-only", "-n", str(out_o)], text=True, timeout=20)
        sec_out = subprocess.check_output(["readelf", "-S", "-W", str(out_o)], text=True, timeout=20)
        elf_info = f"=== Symbols (nm) ===\n{nm_out[:3000]}\n=== Sections (readelf -S) ===\n{sec_out[:3000]}"
        if len(disasm) > max_disasm_chars:
            disasm = disasm[:max_disasm_chars] + "\n# ... [remaining auxiliary functions omitted] ...\n"
        if len(rodata) > 6000:
            rodata = rodata[:6000] + "\n# ... [remaining .rodata omitted] ...\n"
        return disasm, rodata, elf_info


def _compile_wasm_disasm(
    c_src: str,
    *,
    extra_c_files: list[Path] | None = None,
    use_wasi: bool = False,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    max_disasm_chars: int = 18000,
) -> tuple[str, str]:
    """Compile real OSS C wrapper to wasm32 `-O2` and return `(wasm_disasm, wasm_headers)`."""
    with tempfile.TemporaryDirectory(prefix="fs4_wasm_") as td:
        src_p = Path(td) / "unit.c"
        wasm_p = Path(td) / "unit.wasm"
        src_p.write_text(c_src, encoding="utf-8")
        if use_wasi:
            cmd = ["zig", "cc", "-target", "wasm32-wasi", "-O2", "-mexec-model=reactor"]
        else:
            cmd = ["zig", "cc", "-target", "wasm32-freestanding", "-O2", "-nostdlib", "-Wl,--no-entry", "-rdynamic"]
        for d in include_dirs or []:
            cmd.extend(["-I", str(d)])
        for df in defines or []:
            cmd.append(f"-D{df}")
        cmd.extend([str(src_p), *(str(p) for p in (extra_c_files or [])), "-o", str(wasm_p)])
        p_cc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if p_cc.returncode != 0:
            raise RuntimeError(f"zig wasm compile failed:\n{p_cc.stderr[-800:]}")
        dis = subprocess.check_output(["wasm-objdump", "-d", str(wasm_p)], text=True, timeout=20)
        hdr = subprocess.check_output(["wasm-objdump", "-x", str(wasm_p)], text=True, timeout=20)
        if len(dis) > max_disasm_chars:
            dis = dis[:max_disasm_chars] + "\n; ... [remaining functions omitted] ...\n"
        if len(hdr) > 5000:
            hdr = hdr[:5000] + "\n; ... [truncated] ...\n"
        return dis, hdr


def _run_native_c_oracle(
    driver_c: str,
    extra_c_files: list[Path],
    payloads: list[dict[str, Any]],
    *,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Compile & run a real native C oracle binary linked against the untouched upstream OSS C files."""
    with tempfile.TemporaryDirectory(prefix="fs4_ora_") as td:
        drv = Path(td) / "oracle.c"
        exe = Path(td) / "oracle"
        drv.write_text(driver_c, encoding="utf-8")
        cmd = ["gcc", "-O2", str(drv), *(str(p) for p in extra_c_files), "-o", str(exe)]
        for d in include_dirs or []:
            cmd.extend(["-I", str(d)])
        for df in defines or []:
            cmd.append(f"-D{df}")
        cmd.append("-lm")
        p_cc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if p_cc.returncode != 0:
            raise RuntimeError(f"native C oracle compile failed:\n{p_cc.stderr[-800:]}")
        outs = []
        for payload in payloads:
            p = subprocess.run([str(exe)], input=json.dumps(payload, separators=(",", ":")) + "\n", capture_output=True, text=True, check=True, timeout=15)
            outs.append(json.loads(p.stdout))
        return outs


def _target_contract(lang: str, entry: str, build_cmd: list[str] | None = None) -> dict[str, Any]:
    if lang == "python":
        return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
    if lang == "javascript":
        return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
    assert build_cmd is not None
    return {"language": "c", "entry": entry, "build_cmd": build_cmd, "run_interface": {"kind": "cli", "exports": []}}


def _make_decomp_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    arch: str,
    target_lang: str,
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
        "operator": "binary_decompile_lift",
        "engine_family": f"decompile_{arch}_to_{target_lang}",
        "lineage": "frontier_s4",
        "language": target_lang,
        "source_language": arch,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": _target_contract(target_lang, entry, build_cmd),
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
    }
    ref_spec = {
        "edits": gold_edits,
        "edit_thinking": edit_thinking,
        "submit_text": f"Decompiled and lifted `{repo_slug}` ({arch}) into verified {target_lang}; submitting dst://.",
        "mechanistic_trace": f"decompile arch={arch} repo={repo_slug} target={target_lang}",
    }
    neg_spec = {
        "edits": neg_edits,
        "edit_thinking": "Negative control with semantic lifting bug.",
        "submit_text": "Submit buggy decompilation.",
    }
    return row, ref_spec, neg_spec


def build_track2_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # =========================================================================
    # 1. [Train] kokke/tiny-AES-c — x86_64 -O2 ELF -> Python (AES-128 ECB+CBC)
    # =========================================================================
    aes_dir, _, _ = ensure_oss_repo("kokke/tiny-AES-c")
    dis, ro, info = _compile_x86_disasm(
        [aes_dir / "aes.c"], opt="-O2", include_dirs=[aes_dir],
        defines=["AES128=1", "ECB=1", "CBC=1", "CTR=0"],
        symbols=["AES_init_ctx", "AES_ECB_encrypt", "AES_CBC_encrypt_buffer"],
    )
    aes_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "aes.h"
static int hex2bytes(const char *h, uint8_t *out) {
    int n = (int)strlen(h) / 2;
    for (int i = 0; i < n; i++) { unsigned v; sscanf(h + 2*i, "%2x", &v); out[i] = (uint8_t)v; }
    return n;
}
static void print_hex(const uint8_t *b, int n) { for (int i = 0; i < n; i++) printf("%02x", b[i]); }
int main(void) {
    char mode[16], kh[64], ivh[64], pth[512];
    if (scanf("{\"mode\":\"%15[^\"]\",\"key\":\"%63[^\"]\",\"iv\":\"%63[^\"]\",\"pt\":\"%511[^\"]\"}", mode, kh, ivh, pth) != 4) return 1;
    uint8_t key[16], iv[16], buf[256];
    hex2bytes(kh, key); hex2bytes(ivh, iv);
    int n = hex2bytes(pth, buf);
    struct AES_ctx ctx;
    if (strcmp(mode, "ecb") == 0) {
        AES_init_ctx(&ctx, key);
        for (int off = 0; off < n; off += 16) AES_ECB_encrypt(&ctx, buf + off);
    } else {
        AES_init_ctx_iv(&ctx, key, iv);
        AES_CBC_encrypt_buffer(&ctx, buf, (size_t)n);
    }
    printf("{\"ct\":\""); print_hex(buf, n); printf("\"}\n");
    return 0;
}
'''
    aes_pub_in = [
        {"mode": "ecb", "key": "2b7e151628aed2a6abf7158809cf4f3c", "iv": "00" * 16, "pt": "6bc1bee22e409f96e93d7e117393172a"},
        {"mode": "cbc", "key": "2b7e151628aed2a6abf7158809cf4f3c", "iv": "000102030405060708090a0b0c0d0e0f", "pt": "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51"},
    ]
    aes_priv_in = [
        {"mode": "ecb", "key": "000102030405060708090a0b0c0d0e0f", "iv": "00" * 16, "pt": "00112233445566778899aabbccddeeff"},
        {"mode": "cbc", "key": "0f1571c947d9e8590cb7add6af7f6798", "iv": "fedcba98765432100123456789abcdef", "pt": "0123456789abcdeffedcba987654321000112233445566778899aabbccddeeff"},
    ]
    aes_pub_out = _run_native_c_oracle(aes_oracle_c, [aes_dir / "aes.c"], aes_pub_in, include_dirs=[aes_dir], defines=["AES128=1", "ECB=1", "CBC=1"])
    aes_priv_out = _run_native_c_oracle(aes_oracle_c, [aes_dir / "aes.c"], aes_priv_in, include_dirs=[aes_dir], defines=["AES128=1", "ECB=1", "CBC=1"])
    aes_py = '''import json, sys

SBOX = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
]
RCON = [0x8d,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36]

def xtime(x):
    return ((x << 1) ^ (0x1b if (x & 0x80) else 0)) & 0xff

def key_expansion(key):
    rk = list(key)
    for i in range(4, 44):
        t = rk[(i - 1) * 4 : i * 4]
        if i % 4 == 0:
            t = [SBOX[t[1]] ^ RCON[i // 4], SBOX[t[2]], SBOX[t[3]], SBOX[t[0]]]
        prev = rk[(i - 4) * 4 : (i - 3) * 4]
        rk.extend([prev[j] ^ t[j] for j in range(4)])
    return rk

def encrypt_block(block, rk):
    s = [block[i] ^ rk[i] for i in range(16)]
    for rnd in range(1, 11):
        s = [SBOX[b] for b in s]
        # ShiftRows (column-major state)
        s[1], s[5], s[9], s[13] = s[5], s[9], s[13], s[1]
        s[2], s[6], s[10], s[14] = s[10], s[14], s[2], s[6]
        s[3], s[7], s[11], s[15] = s[15], s[3], s[7], s[11]
        if rnd < 10:
            for c in range(4):
                i = c * 4
                a0, a1, a2, a3 = s[i], s[i+1], s[i+2], s[i+3]
                t = a0 ^ a1 ^ a2 ^ a3
                s[i]   ^= t ^ xtime(a0 ^ a1)
                s[i+1] ^= t ^ xtime(a1 ^ a2)
                s[i+2] ^= t ^ xtime(a2 ^ a3)
                s[i+3] ^= t ^ xtime(a3 ^ a0)
        off = rnd * 16
        for i in range(16):
            s[i] ^= rk[off + i]
    return bytes(s)

def main():
    req = json.loads(sys.stdin.read())
    key = bytes.fromhex(req["key"])
    iv = bytes.fromhex(req["iv"])
    pt = bytes.fromhex(req["pt"])
    rk = key_expansion(key)
    out = bytearray()
    prev = iv
    for off in range(0, len(pt), 16):
        blk = pt[off:off+16]
        if req["mode"] == "cbc":
            blk = bytes(blk[i] ^ prev[i] for i in range(16))
        ct = encrypt_block(blk, rk)
        out.extend(ct)
        prev = ct
    print(json.dumps({"ct": out.hex()}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-tinyaes-x86-to-py",
            split="train",
            repo_slug="kokke/tiny-AES-c",
            arch="x86_64_elf_O2",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `AES_init_ctx`, `AES_ECB_encrypt`, and `AES_CBC_encrypt_buffer` from x86_64 `-O2` ELF into `dst://main.py`. Read JSON `{\"mode\":\"ecb\"|\"cbc\",\"key\":hex16,\"iv\":hex16,\"pt\":hex16k}` on stdin and print `{\"ct\":hex}`.",
            },
            prompt="Analyze the compiled x86_64 `-O2` ELF disassembly (`src://disasm.s`) and `.rodata` S-box/Rcon tables (`src://rodata.txt`) from `kokke/tiny-AES-c` and decompile/lift the AES-128 ECB/CBC cipher into clean idiomatic Python (`dst://main.py`).",
            gold_edits=[("main.py", aes_py)],
            neg_edits=[("main.py", aes_py.replace("0x1b", "0x1d"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(aes_pub_in, aes_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(aes_priv_in, aes_priv_out)],
            edit_thinking="Lift the x86_64 -O2 AES-128 KeyExpansion, SubBytes (.rodata S-box), ShiftRows, MixColumns (xtime 0x1b), and CBC chaining into dst://main.py.",
        )
    )

    # =========================================================================
    # 2. [Train] B-Con/crypto-algorithms — WASM32 -O2 -> JS (ARCFOUR / RC4)
    # =========================================================================
    bcon_dir, _, _ = ensure_oss_repo("B-Con/crypto-algorithms")
    rc4_wasm_c = (bcon_dir / "arcfour.c").read_text(encoding="utf-8").replace("#include <stdlib.h>", "#include <stddef.h>") + """
__attribute__((export_name("rc4_xor")))
void rc4_xor(const unsigned char *key, int klen, const unsigned char *in, unsigned char *out, int len) {
    unsigned char st[256];
    arcfour_key_setup(st, key, klen);
    arcfour_generate_stream(st, out, (size_t)len);
    for (int i = 0; i < len; i++) out[i] ^= in[i];
}
"""
    w_dis, w_hdr = _compile_wasm_disasm(rc4_wasm_c, include_dirs=[bcon_dir])
    rc4_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "arcfour.h"
static int h2b(const char *h, BYTE *o){int n=(int)strlen(h)/2;for(int i=0;i<n;i++){unsigned v;sscanf(h+2*i,"%2x",&v);o[i]=(BYTE)v;}return n;}
int main(void){
    char kh[128], dh[512];
    if(scanf("{\"key\":\"%127[^\"]\",\"data\":\"%511[^\"]\"}", kh, dh)!=2) return 1;
    BYTE k[64], d[256], s[256], st[256];
    int kl=h2b(kh,k), dl=h2b(dh,d);
    arcfour_key_setup(st, k, kl);
    arcfour_generate_stream(st, s, (size_t)dl);
    printf("{\"out\":\"");
    for(int i=0;i<dl;i++) printf("%02x", (unsigned)(d[i]^s[i]));
    printf("\"}\n");
    return 0;
}
'''
    rc4_pub_in = [{"key": "4b6579", "data": "506c61696e74657874"}, {"key": "57696b69", "data": "7065646961"}]
    rc4_priv_in = [{"key": "536563726574", "data": "41747461636b206174206461776e"}, {"key": "0102030405", "data": "00112233445566778899aabbccddeeff"}]
    rc4_pub_out = _run_native_c_oracle(rc4_oracle_c, [bcon_dir / "arcfour.c"], rc4_pub_in, include_dirs=[bcon_dir])
    rc4_priv_out = _run_native_c_oracle(rc4_oracle_c, [bcon_dir / "arcfour.c"], rc4_priv_in, include_dirs=[bcon_dir])
    rc4_js = """'use strict';
const fs = require('node:fs');
function rc4Xor(key, data) {
  const s = new Uint8Array(256);
  for (let i = 0; i < 256; i++) s[i] = i;
  let j = 0;
  for (let i = 0; i < 256; i++) {
    j = (j + s[i] + key[i % key.length]) & 0xff;
    const t = s[i]; s[i] = s[j]; s[j] = t;
  }
  const out = Buffer.alloc(data.length);
  let i = 0; j = 0;
  for (let idx = 0; idx < data.length; idx++) {
    i = (i + 1) & 0xff;
    j = (j + s[i]) & 0xff;
    const t = s[i]; s[i] = s[j]; s[j] = t;
    out[idx] = data[idx] ^ s[(s[i] + s[j]) & 0xff];
  }
  return out;
}
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = rc4Xor(Buffer.from(req.key, 'hex'), Buffer.from(req.data, 'hex'));
process.stdout.write(JSON.stringify({ out: out.toString('hex') }) + '\\n');
"""
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-bcon-rc4-wasm-to-js",
            split="train",
            repo_slug="B-Con/crypto-algorithms",
            arch="wasm32_O2",
            target_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files={
                "wasm_disasm.txt": w_dis,
                "wasm_sections.txt": w_hdr,
                "abi.md": "Decompile the exported WASM32 `-O2` function `rc4_xor` into `dst://main.js`. Read JSON `{\"key\":hex,\"data\":hex}` and emit `{\"out\":hex}`.",
            },
            prompt="Analyze the compiled WASM32 `-O2` disassembly (`src://wasm_disasm.txt`) from `B-Con/crypto-algorithms` (`arcfour.c`) and lift the stream cipher into clean idiomatic JavaScript (`dst://main.js`).",
            gold_edits=[("main.js", rc4_js)],
            neg_edits=[("main.js", rc4_js.replace("s[(s[i] + s[j]) & 0xff]", "s[(s[i] ^ s[j]) & 0xff]"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(rc4_pub_in, rc4_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(rc4_priv_in, rc4_priv_out)],
            edit_thinking="Lift the WASM32 KSA (256-byte permutation) and PRGA keystream XOR loop into dst://main.js.",
        )
    )

    # =========================================================================
    # 3. [Train] atomicobject/heatshrink — x86_64 -O1 ELF -> Python (LZSS decoder)
    # =========================================================================
    hs_dir, _, _ = ensure_oss_repo("atomicobject/heatshrink")
    dis, ro, info = _compile_x86_disasm(
        [hs_dir / "heatshrink_decoder.c"], opt="-O1", include_dirs=[hs_dir],
        defines=["HEATSHRINK_DYNAMIC_ALLOC=0", "HEATSHRINK_STATIC_WINDOW_BITS=8", "HEATSHRINK_STATIC_LOOKAHEAD_BITS=4"],
        symbols=["heatshrink_decoder_reset", "heatshrink_decoder_sink", "heatshrink_decoder_poll", "heatshrink_decoder_finish"],
    )
    hs_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "heatshrink_encoder.h"
#include "heatshrink_decoder.h"
int main(void) {
    char text[512];
    if (scanf("{\"text\":\"%511[^\"]\"}", text) != 1) return 1;
    size_t len = strlen(text);
    heatshrink_encoder hse;
    heatshrink_encoder_reset(&hse);
    uint8_t comp[1024]; size_t comp_len = 0, sunk = 0;
    while (sunk < len) {
        size_t sz = 0;
        heatshrink_encoder_sink(&hse, (uint8_t*)text + sunk, len - sunk, &sz);
        sunk += sz;
        size_t p = 0;
        while (heatshrink_encoder_poll(&hse, comp + comp_len, sizeof(comp) - comp_len, &p) == HSER_POLL_MORE) comp_len += p;
        comp_len += p;
    }
    while (heatshrink_encoder_finish(&hse) == HSER_FINISH_MORE) {
        size_t p = 0;
        heatshrink_encoder_poll(&hse, comp + comp_len, sizeof(comp) - comp_len, &p);
        comp_len += p;
    }
    printf("{\"comp\":\"");
    for (size_t i = 0; i < comp_len; i++) printf("%02x", comp[i]);
    printf("\",\"text\":\"%s\"}\n", text);
    return 0;
}
'''
    hs_texts = [
        {"text": "abracadabra abracadabra abracadabra"},
        {"text": "aaaaaaaaaaaaaabbbbbbbbbbbbbbaaaaaa"},
        {"text": "the quick brown fox jumps over the lazy dog and the quick brown fox"},
        {"text": "0123456789_0123456789_repeat_0123456789"},
    ]
    hs_vecs = _run_native_c_oracle(
        hs_oracle_c,
        [hs_dir / "heatshrink_encoder.c", hs_dir / "heatshrink_decoder.c"],
        hs_texts,
        include_dirs=[hs_dir],
        defines=["HEATSHRINK_DYNAMIC_ALLOC=0", "HEATSHRINK_STATIC_WINDOW_BITS=8", "HEATSHRINK_STATIC_LOOKAHEAD_BITS=4"],
    )
    hs_py = '''import json, sys

def heatshrink_decode(data: bytes, window_bits: int = 8, lookahead_bits: int = 4) -> bytes:
    bit_pos = 0
    total_bits = len(data) * 8
    def get_bits(n: int):
        nonlocal bit_pos
        if bit_pos + n > total_bits:
            return None
        val = 0
        for _ in range(n):
            b = (data[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1
            val = (val << 1) | b
            bit_pos += 1
        return val

    out = bytearray()
    while True:
        tag = get_bits(1)
        if tag is None:
            break
        if tag == 1:
            lit = get_bits(8)
            if lit is None:
                break
            out.append(lit)
        else:
            idx = get_bits(window_bits)
            cnt = get_bits(lookahead_bits)
            if idx is None or cnt is None:
                break
            dist = idx + 1
            length = cnt + 1
            for _ in range(length):
                out.append(out[-dist])
    return bytes(out)

def main():
    req = json.loads(sys.stdin.read())
    raw = bytes.fromhex(req["comp"])
    dec = heatshrink_decode(raw, 8, 4).decode("utf-8")
    print(json.dumps({"text": dec}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-heatshrink-x86-to-py",
            split="train",
            repo_slug="atomicobject/heatshrink",
            arch="x86_64_elf_O1",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `heatshrink_decoder` (window_bits=8, lookahead_bits=4) from x86_64 `-O1` ELF into `dst://main.py`. Read JSON `{\"comp\":hex}` on stdin and print `{\"text\":decoded_utf8}`.",
            },
            prompt="Analyze the compiled x86_64 `-O1` ELF disassembly (`src://disasm.s`) of `atomicobject/heatshrink` (`heatshrink_decoder.c`, window_bits=8, lookahead_bits=4) and lift the LZSS bitstream decompressor into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", hs_py)],
            neg_edits=[("main.py", hs_py.replace("dist = idx + 1", "dist = idx"))],
            pub_cases=[make_json_cli_case({"comp": v["comp"]}, {"text": v["text"]}) for v in hs_vecs[:2]],
            priv_cases=[make_json_cli_case({"comp": v["comp"]}, {"text": v["text"]}) for v in hs_vecs[2:]],
            edit_thinking="Lift the MSB-first 1-bit literal/backref tag, 8-bit literal, 8-bit distance (idx+1), and 4-bit length (cnt+1) sliding-window copy loop into dst://main.py.",
        )
    )

    # =========================================================================
    # 4. [Train] Cyan4973/xxHash — x86_64 -O2 ELF -> JS (XXH32)
    # =========================================================================
    xxh_dir, _, _ = ensure_oss_repo("Cyan4973/xxHash")
    dis, ro, info = _compile_x86_disasm(
        [xxh_dir / "xxhash.c"], opt="-O2", include_dirs=[xxh_dir],
        symbols=["XXH32"],
    )
    xxh_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "xxhash.h"
int main(void) {
    char msg[512]; unsigned seed;
    if (scanf("{\"msg\":\"%511[^\"]\",\"seed\":%u}", msg, &seed) != 2) {
        if (scanf("{\"msg\":\"\",\"seed\":%u}", &seed) == 1) msg[0] = 0; else return 1;
    }
    uint32_t h = XXH32(msg, strlen(msg), seed);
    printf("{\"hash\":%u}\n", h);
    return 0;
}
'''
    xxh_pub_in = [{"msg": "hello world", "seed": 0}, {"msg": "The quick brown fox jumps over the lazy dog", "seed": 2654435761}]
    xxh_priv_in = [{"msg": "xxHash32-16byte-stripe-boundary-test-payload-0123456789", "seed": 42}, {"msg": "abc", "seed": 123456789}]
    xxh_pub_out = _run_native_c_oracle(xxh_oracle_c, [xxh_dir / "xxhash.c"], xxh_pub_in, include_dirs=[xxh_dir])
    xxh_priv_out = _run_native_c_oracle(xxh_oracle_c, [xxh_dir / "xxhash.c"], xxh_priv_in, include_dirs=[xxh_dir])
    xxh_js = """'use strict';
const fs = require('node:fs');
const P1 = 2654435761, P2 = 2246822519, P3 = 3266489917, P4 = 668265263, P5 = 374761393;
const rotl = (x, r) => ((x << r) | (x >>> (32 - r))) >>> 0;
const mul = (a, b) => Math.imul(a, b) >>> 0;

function xxh32(buf, seed) {
  const len = buf.length;
  let h32, p = 0;
  if (len >= 16) {
    let v1 = (seed + P1 + P2) >>> 0;
    let v2 = (seed + P2) >>> 0;
    let v3 = seed >>> 0;
    let v4 = (seed - P1) >>> 0;
    while (p <= len - 16) {
      v1 = mul(rotl((v1 + mul(buf.readUInt32LE(p), P2)) >>> 0, 13), P1); p += 4;
      v2 = mul(rotl((v2 + mul(buf.readUInt32LE(p), P2)) >>> 0, 13), P1); p += 4;
      v3 = mul(rotl((v3 + mul(buf.readUInt32LE(p), P2)) >>> 0, 13), P1); p += 4;
      v4 = mul(rotl((v4 + mul(buf.readUInt32LE(p), P2)) >>> 0, 13), P1); p += 4;
    }
    h32 = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) >>> 0;
  } else {
    h32 = (seed + P5) >>> 0;
  }
  h32 = (h32 + len) >>> 0;
  while (p <= len - 4) {
    h32 = mul(rotl((h32 + mul(buf.readUInt32LE(p), P3)) >>> 0, 17), P4);
    p += 4;
  }
  while (p < len) {
    h32 = mul(rotl((h32 + mul(buf[p], P5)) >>> 0, 11), P1);
    p += 1;
  }
  h32 = mul(h32 ^ (h32 >>> 15), P2);
  h32 = mul(h32 ^ (h32 >>> 13), P3);
  h32 = (h32 ^ (h32 >>> 16)) >>> 0;
  return h32;
}
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify({ hash: xxh32(Buffer.from(req.msg, 'utf8'), req.seed >>> 0) }) + '\\n');
"""
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-xxhash32-x86-to-js",
            split="train",
            repo_slug="Cyan4973/xxHash",
            arch="x86_64_elf_O2",
            target_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `XXH32(const void* input, size_t len, uint32_t seed)` from x86_64 `-O2` ELF into `dst://main.js`. Read JSON `{\"msg\":str,\"seed\":u32}` and print `{\"hash\":u32}`.",
            },
            prompt="Analyze the compiled x86_64 `-O2` ELF disassembly (`src://disasm.s`) of `Cyan4973/xxHash` (`XXH32`) and lift the 16-byte stripe accumulator, tail loops, and final avalanche into clean JS (`dst://main.js`).",
            gold_edits=[("main.js", xxh_js)],
            neg_edits=[("main.js", xxh_js.replace("h32 ^ (h32 >>> 16)", "h32 ^ (h32 >>> 15)"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(xxh_pub_in, xxh_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(xxh_priv_in, xxh_priv_out)],
            edit_thinking="Lift XXH32 prime constants (P1..P5), 4-lane 16-byte stripe loop, 4-byte/1-byte tail loops, and final mix avalanche into dst://main.js.",
        )
    )

    # =========================================================================
    # 5. [Train] lz4/lz4 — WASM32 -O2 -> Python (LZ4 block decompressor)
    # =========================================================================
    lz4_dir, _, _ = ensure_oss_repo("lz4/lz4")
    lz4_wasm_c = """
#include "lz4.h"
__attribute__((export_name("lz4_block_decode")))
int lz4_block_decode(const char *src, char *dst, int srcSize, int dstCap) {
    return LZ4_decompress_safe(src, dst, srcSize, dstCap);
}
"""
    w_dis, w_hdr = _compile_wasm_disasm(
        lz4_wasm_c,
        extra_c_files=[lz4_dir / "lib/lz4.c"],
        use_wasi=True,
        include_dirs=[lz4_dir / "lib"],
    )
    lz4_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "lz4.h"
int main(void) {
    char text[512];
    if (scanf("{\"text\":\"%511[^\"]\"}", text) != 1) return 1;
    int len = (int)strlen(text);
    char comp[1024];
    int csz = LZ4_compress_default(text, comp, len, sizeof(comp));
    if (csz <= 0) return 2;
    printf("{\"comp\":\"");
    for (int i = 0; i < csz; i++) printf("%02x", (unsigned char)comp[i]);
    printf("\",\"text\":\"%s\"}\n", text);
    return 0;
}
'''
    lz4_vecs = _run_native_c_oracle(
        lz4_oracle_c, [lz4_dir / "lib/lz4.c"],
        [
            {"text": "lz4_block_format_lz4_block_format_lz4_block_format"},
            {"text": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAbbbbbbbbbb"},
            {"text": "hello world hello world hello world 1234567890 hello world"},
            {"text": "short"},
        ],
        include_dirs=[lz4_dir / "lib"],
    )
    lz4_py = '''import json, sys

def lz4_decompress_block(src: bytes) -> bytes:
    i, n = 0, len(src)
    out = bytearray()
    while i < n:
        token = src[i]; i += 1
        lit_len = token >> 4
        if lit_len == 15:
            while i < n:
                b = src[i]; i += 1
                lit_len += b
                if b != 255:
                    break
        out.extend(src[i : i + lit_len])
        i += lit_len
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0 or offset > len(out):
            raise ValueError("invalid LZ4 offset")
        match_len = (token & 0x0f) + 4
        if (token & 0x0f) == 15:
            while i < n:
                b = src[i]; i += 1
                match_len += b
                if b != 255:
                    break
        # Byte-by-byte copy preserves overlapping RLE matches (offset < match_len)
        for _ in range(match_len):
            out.append(out[-offset])
    return bytes(out)

def main():
    req = json.loads(sys.stdin.read())
    dec = lz4_decompress_block(bytes.fromhex(req["comp"])).decode("utf-8")
    print(json.dumps({"text": dec}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-lz4-wasm-to-py",
            split="train",
            repo_slug="lz4/lz4",
            arch="wasm32_O2",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "wasm_disasm.txt": w_dis,
                "wasm_sections.txt": w_hdr,
                "abi.md": "Decompile `lz4_block_decode` (`LZ4_decompress_safe`) from WASM32 `-O2` into `dst://main.py`. Read JSON `{\"comp\":hex}` and emit `{\"text\":utf8}`.",
            },
            prompt="Analyze the compiled WASM32 `-O2` disassembly (`src://wasm_disasm.txt`) of `lz4/lz4` (`LZ4_decompress_safe`) and lift the LZ4 block decompressor (including extended 255-byte lengths and overlapping RLE match copies) into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", lz4_py)],
            neg_edits=[("main.py", lz4_py.replace("match_len = (token & 0x0f) + 4", "match_len = (token & 0x0f) + 3"))],
            pub_cases=[make_json_cli_case({"comp": v["comp"]}, {"text": v["text"]}) for v in lz4_vecs[:2]],
            priv_cases=[make_json_cli_case({"comp": v["comp"]}, {"text": v["text"]}) for v in lz4_vecs[2:]],
            edit_thinking="Lift LZ4 token nibble decoding, 255-continuation length loops, 16-bit LE offset, minmatch=4, and overlapping match copy into dst://main.py.",
        )
    )

    # =========================================================================
    # 6. [Train] DaveGamble/cJSON — x86_64 -O1 ELF -> JS (parse_string / UTF-16 surrogates)
    # =========================================================================
    cj_dir, _, _ = ensure_oss_repo("DaveGamble/cJSON")
    dis, ro, info = _compile_x86_disasm(
        [cj_dir / "cJSON.c"], opt="-O1", include_dirs=[cj_dir],
        symbols=["parse_hex4", "utf16_literal_to_utf8", "parse_string"],
    )
    cj_oracle_c = r'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"
int main(void) {
    char buf[2048];
    size_t n = fread(buf, 1, sizeof(buf)-1, stdin);
    buf[n] = 0;
    cJSON *root = cJSON_Parse(buf);
    if (!root) return 1;
    cJSON *raw = cJSON_GetObjectItemCaseSensitive(root, "json_str");
    if (!raw || !cJSON_IsString(raw)) return 2;
    cJSON *parsed = cJSON_Parse(raw->valuestring);
    if (!parsed || !cJSON_IsString(parsed)) {
        printf("{\"ok\":false}\n");
    } else {
        const unsigned char *s = (const unsigned char *)parsed->valuestring;
        printf("{\"ok\":true,\"utf8_hex\":\"");
        for (size_t i = 0; s[i]; i++) printf("%02x", s[i]);
        printf("\"}\n");
        cJSON_Delete(parsed);
    }
    cJSON_Delete(root);
    return 0;
}
'''
    cj_pub_in = [
        {"json_str": '"hello\\n\\t\\"world\\"\\\\/"'},
        {"json_str": '"caf\\u00e9 \\u20ac"'},
    ]
    cj_priv_in = [
        {"json_str": '"emoji: \\uD83D\\uDE80!"'},
        {"json_str": '"bad: \\uD800"'},
    ]
    cj_pub_out = _run_native_c_oracle(cj_oracle_c, [cj_dir / "cJSON.c"], cj_pub_in, include_dirs=[cj_dir])
    cj_priv_out = _run_native_c_oracle(cj_oracle_c, [cj_dir / "cJSON.c"], cj_priv_in, include_dirs=[cj_dir])
    cj_js = r"""'use strict';
const fs = require('node:fs');

function parseHex4(s, idx) {
  let h = 0;
  for (let i = 0; i < 4; i++) {
    if (idx + i >= s.length) return -1;
    const c = s.charCodeAt(idx + i);
    let d;
    if (c >= 48 && c <= 57) d = c - 48;
    else if (c >= 65 && c <= 70) d = c - 55;
    else if (c >= 97 && c <= 102) d = c - 87;
    else return -1;
    h = (h << 4) | d;
  }
  return h;
}

function parseCjsonString(raw) {
  if (!raw || raw[0] !== '"') return null;
  const out = [];
  let i = 1;
  while (i < raw.length && raw[i] !== '"') {
    if (raw[i] !== '\\') {
      const b = Buffer.from(raw[i], 'utf8');
      for (const x of b) out.push(x);
      i++;
      continue;
    }
    i++;
    if (i >= raw.length) return null;
    const esc = raw[i++];
    if (esc === '"') out.push(0x22);
    else if (esc === '\\') out.push(0x5c);
    else if (esc === '/') out.push(0x2f);
    else if (esc === 'b') out.push(0x08);
    else if (esc === 'f') out.push(0x0c);
    else if (esc === 'n') out.push(0x0a);
    else if (esc === 'r') out.push(0x0d);
    else if (esc === 't') out.push(0x09);
    else if (esc === 'u') {
      const u1 = parseHex4(raw, i);
      if (u1 < 0) return null;
      i += 4;
      let cp = u1;
      if (u1 >= 0xdc00 && u1 <= 0xdfff) return null;
      if (u1 >= 0xd800 && u1 <= 0xdbff) {
        if (raw[i] !== '\\' || raw[i + 1] !== 'u') return null;
        i += 2;
        const u2 = parseHex4(raw, i);
        if (u2 < 0xdc00 || u2 > 0xdfff) return null;
        i += 4;
        cp = 0x10000 + (((u1 & 0x3ff) << 10) | (u2 & 0x3ff));
      }
      if (cp < 0x80) out.push(cp);
      else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
      else if (cp < 0x10000) out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
      else out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    } else return null;
  }
  if (i >= raw.length || raw[i] !== '"') return null;
  return Buffer.from(out).toString('hex');
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const hex = parseCjsonString(req.json_str);
process.stdout.write(JSON.stringify(hex === null ? { ok: false } : { ok: true, utf8_hex: hex }) + '\n');
"""
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-cjson-utf16-x86-to-js",
            split="train",
            repo_slug="DaveGamble/cJSON",
            arch="x86_64_elf_O1",
            target_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `parse_hex4`, `utf16_literal_to_utf8`, and `parse_string` from x86_64 `-O1` ELF into `dst://main.js`. Read JSON `{\"json_str\":str}` and output `{\"ok\":true,\"utf8_hex\":hex}` or `{\"ok\":false}`.",
            },
            prompt="Analyze the compiled x86_64 `-O1` ELF disassembly (`src://disasm.s`) of `DaveGamble/cJSON` (`parse_hex4`, `utf16_literal_to_utf8`, `parse_string`) and lift the JSON string unescaper & UTF-16 surrogate pair encoder into clean JS (`dst://main.js`).",
            gold_edits=[("main.js", cj_js)],
            neg_edits=[("main.js", cj_js.replace("0x10000 +", "0x00000 +"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(cj_pub_in, cj_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(cj_priv_in, cj_priv_out)],
            edit_thinking="Lift cJSON parse_hex4, surrogate-pair validation (0xD800..0xDBFF + 0xDC00..0xDFFF -> 0x10000+offset), and 1..4 byte UTF-8 encoding into dst://main.js.",
        )
    )

    # =========================================================================
    # 7. [Train] jwerle/murmurhash.c — WASM32 -O2 -> Python (MurmurHash3-32)
    # =========================================================================
    mm_dir, _, _ = ensure_oss_repo("jwerle/murmurhash.c")
    mm_wasm_c = """
#include <stddef.h>
#include <stdint.h>
#define MURMURHASH_WANTS_HTOLE32 0
""" + (mm_dir / "murmurhash.c").read_text(encoding="utf-8").replace('#include <stdlib.h>', '').replace('#include <stdio.h>', '') + """
__attribute__((export_name("mm3_32")))
uint32_t mm3_32(const char *key, uint32_t len, uint32_t seed) { return murmurhash(key, len, seed); }
"""
    w_dis, w_hdr = _compile_wasm_disasm(mm_wasm_c, include_dirs=[mm_dir])
    mm_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "murmurhash.h"
int main(void) {
    char msg[512]; unsigned seed;
    if (scanf("{\"msg\":\"%511[^\"]\",\"seed\":%u}", msg, &seed) != 2) return 1;
    printf("{\"hash\":%u}\n", murmurhash(msg, (uint32_t)strlen(msg), seed));
    return 0;
}
'''
    mm_pub_in = [{"msg": "kinkajou", "seed": 0}, {"msg": "hello world!", "seed": 42}]
    mm_priv_in = [{"msg": "tail1", "seed": 97}, {"msg": "tail22", "seed": 0x9747b28c}, {"msg": "tail333", "seed": 7}]
    mm_pub_out = _run_native_c_oracle(mm_oracle_c, [mm_dir / "murmurhash.c"], mm_pub_in, include_dirs=[mm_dir])
    mm_priv_out = _run_native_c_oracle(mm_oracle_c, [mm_dir / "murmurhash.c"], mm_priv_in, include_dirs=[mm_dir])
    mm_py = '''import json, struct, sys

def murmur3_32(data: bytes, seed: int) -> int:
    c1, c2, m, n = 0xcc9e2d51, 0x1b873593, 5, 0xe6546b64
    h = seed & 0xffffffff
    nblocks = len(data) // 4
    for i in range(nblocks):
        k = struct.unpack_from("<I", data, i * 4)[0]
        k = (k * c1) & 0xffffffff
        k = ((k << 15) | (k >> 17)) & 0xffffffff
        k = (k * c2) & 0xffffffff
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xffffffff
        h = (h * m + n) & 0xffffffff
    tail = data[nblocks * 4 :]
    k1 = 0
    if len(tail) >= 3: k1 ^= tail[2] << 16
    if len(tail) >= 2: k1 ^= tail[1] << 8
    if len(tail) >= 1:
        k1 ^= tail[0]
        k1 = (k1 * c1) & 0xffffffff
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xffffffff
        k1 = (k1 * c2) & 0xffffffff
        h ^= k1
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85ebca6b) & 0xffffffff
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & 0xffffffff
    h ^= h >> 16
    return h & 0xffffffff

def main():
    req = json.loads(sys.stdin.read())
    print(json.dumps({"hash": murmur3_32(req["msg"].encode("utf-8"), int(req["seed"]))}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-murmur3-wasm-to-py",
            split="train",
            repo_slug="jwerle/murmurhash.c",
            arch="wasm32_O2",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "wasm_disasm.txt": w_dis,
                "wasm_sections.txt": w_hdr,
                "abi.md": "Decompile `mm3_32` (`murmurhash`) from WASM32 `-O2` into `dst://main.py`. Read JSON `{\"msg\":str,\"seed\":u32}` and print `{\"hash\":u32}`.",
            },
            prompt="Analyze the compiled WASM32 `-O2` disassembly (`src://wasm_disasm.txt`) of `jwerle/murmurhash.c` and lift MurmurHash3-32 (4-byte blocks, 1/2/3-byte tail, and fmix32 avalanche) into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", mm_py)],
            neg_edits=[("main.py", mm_py.replace("0xe6546b64", "0xe6546b65"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(mm_pub_in, mm_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(mm_priv_in, mm_priv_out)],
            edit_thinking="Lift MurmurHash3-32 constants (0xcc9e2d51, 0x1b873593, 0xe6546b64, 0x85ebca6b, 0xc2b2ae35), rotl 15/13, tail switch, and fmix32 into dst://main.py.",
        )
    )

    # =========================================================================
    # 8. [Train] nothings/stb — x86_64 -O2 ELF -> C (stb_crc32 + stb_adler32)
    # =========================================================================
    stb_dir, _, _ = ensure_oss_repo("nothings/stb")
    with tempfile.TemporaryDirectory(prefix="fs4_stb_") as td:
        stb_unit = Path(td) / "stb_cksum.c"
        stb_unit.write_text(
            '#define STB_DEFINE\n#include "deprecated/stb.h"\n'
            'unsigned int run_stb_crc32(unsigned char *b, unsigned int n) { return stb_crc32(b, n); }\n'
            'unsigned int run_stb_adler32(unsigned int a, unsigned char *b, unsigned int n) { return stb_adler32(a, b, n); }\n',
            encoding="utf-8",
        )
        dis, ro, info = _compile_x86_disasm(
            [stb_unit], opt="-O2", include_dirs=[stb_dir],
            symbols=["stb_crc32_block", "stb_crc32", "stb_adler32"],
        )
        stb_oracle_c = r'''#include <stdio.h>
#include <string.h>
#define STB_DEFINE
#include "deprecated/stb.h"
int main(void) {
    char msg[512];
    if (scanf("{\"msg\":\"%511[^\"]\"}", msg) != 1) return 1;
    unsigned int n = (unsigned int)strlen(msg);
    printf("{\"crc32\":%u,\"adler32\":%u}\n", stb_crc32((unsigned char*)msg, n), stb_adler32(1, (unsigned char*)msg, n));
    return 0;
}
'''
        stb_pub_in = [{"msg": "123456789"}, {"msg": "stb_crc32_adler32"}]
        stb_priv_in = [{"msg": "The quick brown fox jumps over the lazy dog"}, {"msg": "a" * 64 + "XYZ"}]
        stb_pub_out = _run_native_c_oracle(stb_oracle_c, [], stb_pub_in, include_dirs=[stb_dir])
        stb_priv_out = _run_native_c_oracle(stb_oracle_c, [], stb_priv_in, include_dirs=[stb_dir])
    stb_c_lifted = r'''#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint32_t crc32_ieee(const uint8_t *buf, size_t len) {
    uint32_t table[256];
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        table[i] = c;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) crc = (crc >> 8) ^ table[(crc ^ buf[i]) & 0xFFu];
    return ~crc;
}

static uint32_t adler32_calc(uint32_t adler, const uint8_t *buf, size_t len) {
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16) & 0xFFFFu;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

int main(void) {
    char raw[1024], msg[512];
    size_t nr = fread(raw, 1, sizeof(raw) - 1, stdin); raw[nr] = 0;
    const char *p = strstr(raw, "\"msg\""); if (!p) return 1;
    p = strchr(p + 5, '"'); if (!p) return 1; p++;
    size_t n = 0; while (p[n] && p[n] != '"' && n < sizeof(msg) - 1) { msg[n] = p[n]; n++; }
    msg[n] = 0;
    printf("{\"crc32\":%u,\"adler32\":%u}\n", crc32_ieee((const uint8_t*)msg, n), adler32_calc(1u, (const uint8_t*)msg, n));
    return 0;
}
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-stb-checksums-x86-to-c",
            split="train",
            repo_slug="nothings/stb",
            arch="x86_64_elf_O2",
            target_lang="c",
            entry="main.c",
            build_cmd=["/usr/bin/cc", "-O2", "-static", "main.c", "-o", "/out/program"],
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `stb_crc32` and `stb_adler32` from x86_64 `-O2` ELF into standalone C (`dst://main.c`). Read JSON `{\"msg\":str}` and emit `{\"crc32\":u32,\"adler32\":u32}`.",
            },
            prompt="Analyze the compiled x86_64 `-O2` ELF disassembly (`src://disasm.s`) of `nothings/stb` (`stb_crc32_block`, `stb_crc32`, `stb_adler32`) and lift both checksum algorithms into clean standalone C (`dst://main.c`).",
            gold_edits=[("main.c", stb_c_lifted)],
            neg_edits=[("main.c", stb_c_lifted.replace("65521u", "65535u"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(stb_pub_in, stb_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(stb_priv_in, stb_priv_out)],
            edit_thinking="Lift IEEE CRC-32 (polynomial 0xEDB88320, ~crc) and Adler-32 (mod 65521) from x86_64 disassembly into dst://main.c.",
        )
    )

    # =========================================================================
    # 9. [Train] skeeto/pdjson — x86_64 -O1 ELF -> Python (streaming JSON tokenizer)
    # =========================================================================
    pd_dir, _, _ = ensure_oss_repo("skeeto/pdjson")
    dis, ro, info = _compile_x86_disasm(
        [pd_dir / "pdjson.c"], opt="-O1", include_dirs=[pd_dir],
        symbols=["json_next", "json_get_depth", "json_get_lineno"],
    )
    pd_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "pdjson.h"
static const char *tname(enum json_type t) {
    switch(t){
        case JSON_OBJECT: return "OBJECT"; case JSON_OBJECT_END: return "OBJECT_END";
        case JSON_ARRAY: return "ARRAY"; case JSON_ARRAY_END: return "ARRAY_END";
        case JSON_STRING: return "STRING"; case JSON_NUMBER: return "NUMBER";
        case JSON_TRUE: return "TRUE"; case JSON_FALSE: return "FALSE";
        case JSON_NULL: return "NULL"; case JSON_ERROR: return "ERROR";
        default: return "DONE";
    }
}
int main(void) {
    char raw[1024]; size_t n = fread(raw, 1, sizeof(raw)-1, stdin); raw[n] = 0;
    json_stream s; json_open_string(&s, raw);
    printf("{\"tokens\":[");
    int first = 1;
    for (;;) {
        enum json_type t = json_next(&s);
        if (t == JSON_DONE) break;
        if (!first) printf(",");
        first = 0;
        printf("{\"t\":\"%s\",\"d\":%zu}", tname(t), json_get_depth(&s));
        if (t == JSON_ERROR) break;
    }
    printf("]}\n");
    json_close(&s);
    return 0;
}
'''
    pd_pub_in = [{"a": [1, True, None]}, {"x": {"y": "hi", "z": -3.5}}]
    pd_priv_in = [[10, [20, [30]], False], {"empty": {}, "arr": [], "flag": True}]
    pd_pub_out = _run_native_c_oracle(pd_oracle_c, [pd_dir / "pdjson.c"], pd_pub_in, include_dirs=[pd_dir])
    pd_priv_out = _run_native_c_oracle(pd_oracle_c, [pd_dir / "pdjson.c"], pd_priv_in, include_dirs=[pd_dir])
    pd_py = '''import json, sys

def tokenize_pdjson(obj, depth=0, out=None):
    if out is None:
        out = []
    if isinstance(obj, dict):
        out.append({"t": "OBJECT", "d": depth + 1})
        for k, v in obj.items():
            out.append({"t": "STRING", "d": depth + 1})
            tokenize_pdjson(v, depth + 1, out)
        out.append({"t": "OBJECT_END", "d": depth})
    elif isinstance(obj, list):
        out.append({"t": "ARRAY", "d": depth + 1})
        for v in obj:
            tokenize_pdjson(v, depth + 1, out)
        out.append({"t": "ARRAY_END", "d": depth})
    elif isinstance(obj, str):
        out.append({"t": "STRING", "d": depth})
    elif isinstance(obj, bool):
        out.append({"t": "TRUE" if obj else "FALSE", "d": depth})
    elif obj is None:
        out.append({"t": "NULL", "d": depth})
    elif isinstance(obj, (int, float)):
        out.append({"t": "NUMBER", "d": depth})
    return out

def main():
    raw = sys.stdin.read()
    try:
        val = json.loads(raw)
        print(json.dumps({"tokens": tokenize_pdjson(val)}))
    except Exception:
        print(json.dumps({"tokens": [{"t": "ERROR", "d": 0}]}))

if __name__ == "__main__":
    main()
'''
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-pdjson-x86-to-py",
            split="train",
            repo_slug="skeeto/pdjson",
            arch="x86_64_elf_O1",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `pdjson` streaming event & depth semantics (`json_next`, `json_get_depth`) from x86_64 `-O1` ELF into `dst://main.py`. Read JSON on stdin and emit `{\"tokens\":[{\"t\":type,\"d\":depth},...]}`.",
            },
            prompt="Analyze the compiled x86_64 `-O1` ELF disassembly (`src://disasm.s`) of `skeeto/pdjson` (`json_next`, `json_get_depth`) and lift its streaming JSON event + stack-depth state machine into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", pd_py)],
            neg_edits=[("main.py", pd_py.replace('{"t": "OBJECT_END", "d": depth}', '{"t": "OBJECT_END", "d": depth + 1}'))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(pd_pub_in, pd_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(pd_priv_in, pd_priv_out)],
            edit_thinking="Lift pdjson's push-on-open / pop-on-close depth transitions for OBJECT, ARRAY, STRING, NUMBER, TRUE, FALSE, NULL into dst://main.py.",
        )
    )

    # =========================================================================
    # 10. [Train] zhicheng/base64 — WASM32 -O2 -> JS (Base64 encode/decode)
    # =========================================================================
    b64_dir, _, _ = ensure_oss_repo("zhicheng/base64")
    b64_wasm_c = (b64_dir / "base64.c").read_text(encoding="utf-8") + """
__attribute__((export_name("b64_enc")))
unsigned int b64_enc(const unsigned char *in, unsigned int n, char *out) { return base64_encode(in, n, out); }
__attribute__((export_name("b64_dec")))
unsigned int b64_dec(const char *in, unsigned int n, unsigned char *out) { return base64_decode(in, n, out); }
"""
    w_dis, w_hdr = _compile_wasm_disasm(b64_wasm_c, include_dirs=[b64_dir])
    b64_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "base64.h"
int main(void) {
    char mode[8], data[512];
    if (scanf("{\"mode\":\"%7[^\"]\",\"data\":\"%511[^\"]\"}", mode, data) != 2) return 1;
    if (strcmp(mode, "enc") == 0) {
        char out[1024];
        unsigned int n = base64_encode((const unsigned char*)data, (unsigned int)strlen(data), out);
        out[n] = 0;
        printf("{\"out\":\"%s\"}\n", out);
    } else {
        unsigned char out[1024];
        unsigned int n = base64_decode(data, (unsigned int)strlen(data), out);
        out[n] = 0;
        printf("{\"out\":\"%s\"}\n", (char*)out);
    }
    return 0;
}
'''
    b64_pub_in = [{"mode": "enc", "data": "foobar"}, {"mode": "dec", "data": "Zm9vYmFy"}]
    b64_priv_in = [{"mode": "enc", "data": "Hello, WASM!"}, {"mode": "dec", "data": "SGVsbG8sIFdBU00h"}, {"mode": "enc", "data": "A"}]
    b64_pub_out = _run_native_c_oracle(b64_oracle_c, [b64_dir / "base64.c"], b64_pub_in, include_dirs=[b64_dir])
    b64_priv_out = _run_native_c_oracle(b64_oracle_c, [b64_dir / "base64.c"], b64_priv_in, include_dirs=[b64_dir])
    b64_js = """'use strict';
const fs = require('node:fs');
const ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const REV = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) REV[ALPHA.charCodeAt(i)] = i;

function b64Encode(buf) {
  let out = '';
  for (let i = 0; i < buf.length; i += 3) {
    const a = buf[i];
    const b = i + 1 < buf.length ? buf[i + 1] : 0;
    const c = i + 2 < buf.length ? buf[i + 2] : 0;
    out += ALPHA[a >> 2];
    out += ALPHA[((a & 3) << 4) | (b >> 4)];
    out += i + 1 < buf.length ? ALPHA[((b & 15) << 2) | (c >> 6)] : '=';
    out += i + 2 < buf.length ? ALPHA[c & 63] : '=';
  }
  return out;
}

function b64Decode(str) {
  const out = [];
  let acc = 0, bits = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    if (ch === 61) break;
    const v = ch < 128 ? REV[ch] : -1;
    if (v < 0) continue;
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push((acc >> bits) & 0xff);
    }
  }
  return Buffer.from(out).toString('utf8');
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = req.mode === 'enc' ? b64Encode(Buffer.from(req.data, 'utf8')) : b64Decode(req.data);
process.stdout.write(JSON.stringify({ out }) + '\\n');
"""
    train.append(
        _make_decomp_task(
            task_id="fs4-t2-base64-wasm-to-js",
            split="train",
            repo_slug="zhicheng/base64",
            arch="wasm32_O2",
            target_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files={
                "wasm_disasm.txt": w_dis,
                "wasm_sections.txt": w_hdr,
                "abi.md": "Decompile `b64_enc` and `b64_dec` from WASM32 `-O2` into `dst://main.js`. Read JSON `{\"mode\":\"enc\"|\"dec\",\"data\":str}` and output `{\"out\":str}`.",
            },
            prompt="Analyze the compiled WASM32 `-O2` disassembly (`src://wasm_disasm.txt`) and data segment tables (`src://wasm_sections.txt`) of `zhicheng/base64` and lift the Base64 encoder/decoder into clean JS (`dst://main.js`).",
            gold_edits=[("main.js", b64_js)],
            neg_edits=[("main.js", b64_js.replace("ALPHA[c & 63]", "ALPHA[c & 31]"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(b64_pub_in, b64_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(b64_priv_in, b64_priv_out)],
            edit_thinking="Lift WASM32 3-byte->4-char Base64 encode/decode with '=' padding into dst://main.js.",
        )
    )

    # =========================================================================
    # 11. [DEV] veorq/SipHash — x86_64 -O2 ELF -> Python (SipHash-2-4)
    # =========================================================================
    sh_dir, _, _ = ensure_oss_repo("veorq/SipHash")
    dis, ro, info = _compile_x86_disasm(
        [sh_dir / "siphash.c"], opt="-O2", include_dirs=[sh_dir], symbols=["siphash"],
    )
    sh_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "siphash.h"
static int h2b(const char *h, uint8_t *o){int n=(int)strlen(h)/2;for(int i=0;i<n;i++){unsigned v;sscanf(h+2*i,"%2x",&v);o[i]=(uint8_t)v;}return n;}
int main(void) {
    char kh[64], mh[512];
    if (scanf("{\"key\":\"%63[^\"]\",\"msg\":\"%511[^\"]\"}", kh, mh) != 2) return 1;
    uint8_t k[16], m[256], out[8];
    h2b(kh, k); int ml = h2b(mh, m);
    siphash(m, (size_t)ml, k, out, 8);
    printf("{\"mac\":\"");
    for (int i = 0; i < 8; i++) printf("%02x", out[i]);
    printf("\"}\n");
    return 0;
}
'''
    sh_pub_in = [
        {"key": "000102030405060708090a0b0c0d0e0f", "msg": "0001020304050607"},
        {"key": "000102030405060708090a0b0c0d0e0f", "msg": "000102030405060708090a0b0c0d0e"},
    ]
    sh_priv_in = [
        {"key": "0f0e0d0c0b0a09080706050403020100", "msg": "deadbeefcafebabe010203"},
        {"key": "101112131415161718191a1b1c1d1e1f", "msg": "00112233445566778899aabbccddeeff00"},
    ]
    sh_pub_out = _run_native_c_oracle(sh_oracle_c, [sh_dir / "siphash.c"], sh_pub_in, include_dirs=[sh_dir])
    sh_priv_out = _run_native_c_oracle(sh_oracle_c, [sh_dir / "siphash.c"], sh_priv_in, include_dirs=[sh_dir])
    sh_py = '''import json, struct, sys

M64 = 0xffffffffffffffff
def rotl64(x, b):
    return ((x << b) | (x >> (64 - b))) & M64

def sipround(v0, v1, v2, v3):
    v0 = (v0 + v1) & M64; v1 = rotl64(v1, 13) ^ v0; v0 = rotl64(v0, 32)
    v2 = (v2 + v3) & M64; v3 = rotl64(v3, 16) ^ v2
    v0 = (v0 + v3) & M64; v3 = rotl64(v3, 21) ^ v0
    v2 = (v2 + v1) & M64; v1 = rotl64(v1, 17) ^ v2; v2 = rotl64(v2, 32)
    return v0, v1, v2, v3

def siphash24(msg: bytes, key: bytes) -> bytes:
    k0, k1 = struct.unpack("<QQ", key)
    v0 = 0x736f6d6570736575 ^ k0
    v1 = 0x646f72616e646f6d ^ k1
    v2 = 0x6c7967656e657261 ^ k0
    v3 = 0x7465646279746573 ^ k1
    nblocks = len(msg) // 8
    for i in range(nblocks):
        m = struct.unpack_from("<Q", msg, i * 8)[0]
        v3 ^= m
        for _ in range(2):
            v0, v1, v2, v3 = sipround(v0, v1, v2, v3)
        v0 ^= m
    b = (len(msg) & 0xff) << 56
    tail = msg[nblocks * 8 :]
    for idx, byte in enumerate(tail):
        b |= byte << (8 * idx)
    v3 ^= b
    for _ in range(2):
        v0, v1, v2, v3 = sipround(v0, v1, v2, v3)
    v0 ^= b
    v2 ^= 0xff
    for _ in range(4):
        v0, v1, v2, v3 = sipround(v0, v1, v2, v3)
    return struct.pack("<Q", (v0 ^ v1 ^ v2 ^ v3) & M64)

def main():
    req = json.loads(sys.stdin.read())
    mac = siphash24(bytes.fromhex(req["msg"]), bytes.fromhex(req["key"]))
    print(json.dumps({"mac": mac.hex()}))

if __name__ == "__main__":
    main()
'''
    dev.append(
        _make_decomp_task(
            task_id="fs4-t2-dev-siphash24-x86-to-py",
            split="dev",
            repo_slug="veorq/SipHash",
            arch="x86_64_elf_O2",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `siphash` (SipHash-2-4, 8-byte tag) from x86_64 `-O2` ELF into `dst://main.py`. Read JSON `{\"key\":hex16,\"msg\":hex}` and emit `{\"mac\":hex8}`.",
            },
            prompt="Analyze the compiled x86_64 `-O2` ELF disassembly (`src://disasm.s`) of `veorq/SipHash` and lift SipHash-2-4 (IV magic constants, 2 compression rounds per 64-bit block, length-byte tail, 4 finalization rounds) into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", sh_py)],
            neg_edits=[("main.py", sh_py.replace("v2 ^= 0xff", "v2 ^= 0xee"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(sh_pub_in, sh_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(sh_priv_in, sh_priv_out)],
            edit_thinking="Lift SipHash-2-4 IV constants, SipRound ARX rotations (13,16,32,17,21,32), 64-bit LE block absorption, and 4-round finalization into dst://main.py.",
        )
    )

    # =========================================================================
    # 12. [DEV] floodyberry/poly1305-donna — x86_64 -O2 ELF -> JS (Poly1305 MAC)
    # =========================================================================
    p13_dir, _, _ = ensure_oss_repo("floodyberry/poly1305-donna")
    dis, ro, info = _compile_x86_disasm(
        [p13_dir / "poly1305-donna.c"], opt="-O2", include_dirs=[p13_dir],
        symbols=["poly1305_init", "poly1305_update", "poly1305_finish", "poly1305_auth"],
    )
    p13_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "poly1305-donna.h"
static int h2b(const char *h, unsigned char *o){int n=(int)strlen(h)/2;for(int i=0;i<n;i++){unsigned v;sscanf(h+2*i,"%2x",&v);o[i]=(unsigned char)v;}return n;}
int main(void) {
    char kh[128], mh[512];
    if (scanf("{\"key\":\"%127[^\"]\",\"msg\":\"%511[^\"]\"}", kh, mh) != 2) return 1;
    unsigned char k[32], m[256], mac[16];
    h2b(kh, k); int ml = h2b(mh, m);
    poly1305_auth(mac, m, (size_t)ml, k);
    printf("{\"mac\":\"");
    for (int i = 0; i < 16; i++) printf("%02x", mac[i]);
    printf("\"}\n");
    return 0;
}
'''
    p13_pub_in = [
        {"key": "85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b", "msg": "43727970746f6772617068696320466f72756d2052657365617263682047726f7570"},
        {"key": "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", "msg": "68656c6c6f"},
    ]
    p13_priv_in = [
        {"key": "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebf", "msg": "00112233445566778899aabbccddeeff00112233"},
        {"key": "ffffffffffffffffffffffffffffffff0102030405060708090a0b0c0d0e0f10", "msg": "01"},
    ]
    p13_pub_out = _run_native_c_oracle(p13_oracle_c, [p13_dir / "poly1305-donna.c"], p13_pub_in, include_dirs=[p13_dir])
    p13_priv_out = _run_native_c_oracle(p13_oracle_c, [p13_dir / "poly1305-donna.c"], p13_priv_in, include_dirs=[p13_dir])
    p13_js = """'use strict';
const fs = require('node:fs');
const P = (1n << 130n) - 5n;
const CLAMP = 0x0ffffffc0ffffffc0ffffffc0fffffffn;

function leToBigInt(buf) {
  let v = 0n;
  for (let i = buf.length - 1; i >= 0; i--) v = (v << 8n) | BigInt(buf[i]);
  return v;
}

function poly1305(msg, key) {
  const r = leToBigInt(key.subarray(0, 16)) & CLAMP;
  const s = leToBigInt(key.subarray(16, 32));
  let acc = 0n;
  for (let off = 0; off < msg.length; off += 16) {
    const chunk = msg.subarray(off, Math.min(off + 16, msg.length));
    const n = leToBigInt(chunk) + (1n << BigInt(chunk.length * 8));
    acc = ((acc + n) * r) % P;
  }
  const tag = (acc + s) & ((1n << 128n) - 1n);
  const out = Buffer.alloc(16);
  for (let i = 0; i < 16; i++) out[i] = Number((tag >> BigInt(i * 8)) & 0xffn);
  return out;
}

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const mac = poly1305(Buffer.from(req.msg, 'hex'), Buffer.from(req.key, 'hex'));
process.stdout.write(JSON.stringify({ mac: mac.toString('hex') }) + '\\n');
"""
    dev.append(
        _make_decomp_task(
            task_id="fs4-t2-dev-poly1305-x86-to-js",
            split="dev",
            repo_slug="floodyberry/poly1305-donna",
            arch="x86_64_elf_O2",
            target_lang="javascript",
            entry="main.js",
            build_cmd=None,
            src_files={
                "disasm.s": dis,
                "rodata.txt": ro,
                "elf_info.txt": info,
                "abi.md": "Decompile `poly1305_auth` (RFC 8439 Poly1305-Donna mod 2^130-5) from x86_64 `-O2` ELF into `dst://main.js`. Read JSON `{\"key\":hex32,\"msg\":hex}` and emit `{\"mac\":hex16}`.",
            },
            prompt="Analyze the compiled x86_64 `-O2` ELF disassembly (`src://disasm.s`) of `floodyberry/poly1305-donna` and lift the 130-bit clamped modular MAC (`mod 2^130 - 5`) into clean BigInt JS (`dst://main.js`).",
            gold_edits=[("main.js", p13_js)],
            neg_edits=[("main.js", p13_js.replace("0x0ffffffc0ffffffc0ffffffc0fffffffn", "0x0fffffff0fffffff0fffffff0fffffffn"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(p13_pub_in, p13_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(p13_priv_in, p13_priv_out)],
            edit_thinking="Lift Poly1305 r-clamping mask, 16-byte LE chunks with high bit 2^(8*len), modular multiply mod (2^130-5), and final +s mod 2^128 into dst://main.js.",
        )
    )

    # =========================================================================
    # 13. [DEV] richgel999/miniz — WASM32 -O2 -> Python (mz_adler32 + mz_crc32)
    # =========================================================================
    mz_dir, _, _ = ensure_oss_repo("richgel999/miniz")
    with tempfile.TemporaryDirectory(prefix="fs4_mz_inc_") as mz_td:
        mz_inc = Path(mz_td)
        (mz_inc / "miniz_export.h").write_text("#define MINIZ_EXPORT\n", encoding="utf-8")
        mz_wasm_c = """
#include <stddef.h>
#include <stdint.h>
#include "miniz.h"
__attribute__((export_name("ck_adler")))
uint32_t ck_adler(const uint8_t *p, size_t n) { return (uint32_t)mz_adler32(1, p, n); }
__attribute__((export_name("ck_crc")))
uint32_t ck_crc(const uint8_t *p, size_t n) { return (uint32_t)mz_crc32(0, p, n); }
"""
        w_dis, w_hdr = _compile_wasm_disasm(
            mz_wasm_c,
            extra_c_files=[mz_dir / "miniz.c"],
            use_wasi=True,
            include_dirs=[mz_inc, mz_dir],
        )
        mz_oracle_c = r'''#include <stdio.h>
#include <string.h>
#include "miniz.h"
int main(void) {
    char msg[512];
    if (scanf("{\"msg\":\"%511[^\"]\"}", msg) != 1) return 1;
    size_t n = strlen(msg);
    printf("{\"adler32\":%lu,\"crc32\":%lu}\n", mz_adler32(1, (const unsigned char*)msg, n), mz_crc32(0, (const unsigned char*)msg, n));
    return 0;
}
'''
        mz_pub_in = [{"msg": "miniz_wasm32"}, {"msg": "123456789"}]
        mz_priv_in = [{"msg": "Sphinx of black quartz, judge my vow"}, {"msg": "0123456789abcdef" * 4}]
        mz_pub_out = _run_native_c_oracle(mz_oracle_c, [mz_dir / "miniz.c", mz_dir / "miniz_tdef.c", mz_dir / "miniz_tinfl.c"], mz_pub_in, include_dirs=[mz_inc, mz_dir])
        mz_priv_out = _run_native_c_oracle(mz_oracle_c, [mz_dir / "miniz.c", mz_dir / "miniz_tdef.c", mz_dir / "miniz_tinfl.c"], mz_priv_in, include_dirs=[mz_inc, mz_dir])
    mz_py = '''import json, sys

def adler32(data: bytes) -> int:
    s1, s2 = 1, 0
    for b in data:
        s1 = (s1 + b) % 65521
        s2 = (s2 + s1) % 65521
    return ((s2 << 16) | s1) & 0xffffffff

def crc32(data: bytes) -> int:
    c = 0xffffffff
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ (0xedb88320 if (c & 1) else 0)
    return (~c) & 0xffffffff

def main():
    req = json.loads(sys.stdin.read())
    raw = req["msg"].encode("utf-8")
    print(json.dumps({"adler32": adler32(raw), "crc32": crc32(raw)}))

if __name__ == "__main__":
    main()
'''
    dev.append(
        _make_decomp_task(
            task_id="fs4-t2-dev-miniz-wasm-to-py",
            split="dev",
            repo_slug="richgel999/miniz",
            arch="wasm32_O2",
            target_lang="python",
            entry="main.py",
            build_cmd=None,
            src_files={
                "wasm_disasm.txt": w_dis,
                "wasm_sections.txt": w_hdr,
                "abi.md": "Decompile `ck_adler` (`mz_adler32`) and `ck_crc` (`mz_crc32`, nibble-table IEEE CRC32) from WASM32 `-O2` into `dst://main.py`. Read JSON `{\"msg\":str}` and output `{\"adler32\":u32,\"crc32\":u32}`.",
            },
            prompt="Analyze the compiled WASM32 `-O2` disassembly (`src://wasm_disasm.txt`) and nibble lookup table (`src://wasm_sections.txt`) of `richgel999/miniz` and lift both `mz_adler32` and `mz_crc32` into clean Python (`dst://main.py`).",
            gold_edits=[("main.py", mz_py)],
            neg_edits=[("main.py", mz_py.replace("0xedb88320", "0x82f63b78"))],
            pub_cases=[make_json_cli_case(i, o) for i, o in zip(mz_pub_in, mz_pub_out)],
            priv_cases=[make_json_cli_case(i, o) for i, o in zip(mz_priv_in, mz_priv_out)],
            edit_thinking="Lift miniz WASM32 Adler-32 (mod 65521) and Karl Malbrain nibble-table IEEE CRC-32 (0xedb88320) into dst://main.py.",
        )
    )

    return train, dev
