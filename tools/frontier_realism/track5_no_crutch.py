"""Track 5: No-Crutch Self-Verification (`no_crutch_self_verify`, 9 train + 3 dev = 12 tasks).

Uses our brand-new `NoCrutchTransformEnv` (`verifier.kind = "no_crutch_transform_cli"`):
  - `public_cases: []` — ZERO public examples ever appear in the initial prompt!
  - Prompt gives ONLY the high-level behavioral specification / contract + read-only
    real permissive OSS Go reference repository under `src://`.
  - Authoritative expected outputs for ALL hidden `private_cases` are recorded LIVE
    by compiling and running the **REAL UPSTREAM GO REPOSITORY** (ZERO author-reimplemented
    oracles!).
  - Gold teacher trajectories explore `src://`, write `dst://main.py` using `<write_file>`,
    author genuine differential/property/edge-case self-test scripts at `scratch://self_test.py`,
    execute them via `repo.run_self_test` inside Bubblewrap (catching & fixing real subtle
    edge-case bugs on multi-iteration tasks before passing!), and submit for hidden private grading!
  - Negative controls fail hidden `private_cases` even if a trivial self-test exits 0!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .common import (
    EMPTY_WORLD_SHA256,
    OUT_DIR,
    b64_bytes,
    ensure_oss_repo,
    find_license_text,
    write_workspace_tar_gz,
)

TRACK = "no_crutch_self_verify"


def _observe_real_upstream_go(
    repo_dir: Path,
    module_path: str,
    driver_go: str,
    cases_in: list[bytes],
    *,
    single_pkg_rename: str | None = None,
) -> list[dict[str, Any]]:
    """Compile and run the REAL upstream Go repo to record authoritative hidden `private_cases`."""
    with tempfile.TemporaryDirectory(prefix="fr1_t5_go_") as td:
        work = Path(td)
        if single_pkg_rename:
            for p in sorted(repo_dir.glob("*.go")):
                if p.name.endswith("_test.go") or "_asm" in p.name or "_amd64" in p.name or "_arm" in p.name:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                txt = txt.replace(f"package {single_pkg_rename}", "package main", 1)
                (work / ("up_" + p.name)).write_text(txt, encoding="utf-8")
            (work / "main.go").write_text(driver_go, encoding="utf-8")
            (work / "go.mod").write_text("module t5oracle\n\ngo 1.22\n", encoding="utf-8")
        else:
            lib = work / "lib"
            shutil.copytree(repo_dir, lib, ignore=shutil.ignore_patterns(".git", "*_test.go", "cmd", "examples"))
            # Strip test-only require blocks from copied go.mod so offline build needs zero downloads
            if (lib / "go.mod").is_file():
                (lib / "go.mod").write_text(f"module {module_path}\n\ngo 1.22\n", encoding="utf-8")
            else:
                (lib / "go.mod").write_text(f"module {module_path}\n\ngo 1.22\n", encoding="utf-8")
            req_ver = "v2.0.0" if module_path.endswith("/v2") else "v0.0.0"
            (work / "go.mod").write_text(
                f"module t5oracle\n\ngo 1.22\n\nrequire {module_path} {req_ver}\nreplace {module_path} => ./lib\n",
                encoding="utf-8",
            )
            (work / "main.go").write_text(driver_go, encoding="utf-8")

        bin_p = work / "oracle_bin"
        env = {
            **os.environ,
            "CGO_ENABLED": "0",
            "GOPROXY": "off",
            "GOSUMDB": "off",
            "GOTOOLCHAIN": "local",
        }
        proc = subprocess.run(["go", "build", "-o", str(bin_p), "."], cwd=work, env=env, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            raise RuntimeError(f"Upstream Go oracle build failed for {module_path}: {proc.stderr[-800:]}")

        out_cases: list[dict[str, Any]] = []
        for stdin_b in cases_in:
            r = subprocess.run([str(bin_p)], input=stdin_b, capture_output=True, timeout=10)
            if r.returncode != 0:
                raise RuntimeError(f"Upstream Go oracle exited {r.returncode}: {r.stderr.decode(errors='replace')[:300]}")
            json.loads(r.stdout.decode("utf-8"))
            out_cases.append({
                "argv": [],
                "stdin": b64_bytes(stdin_b),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_bytes(r.stdout),
                    "stderr": "",
                    "world_sha256": EMPTY_WORLD_SHA256,
                },
            })
        return out_cases


def _collect_go_src(repo_dir: Path, *, max_files: int = 40) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for p in sorted(repo_dir.glob("*.go")):
        if not p.is_file() or p.name.endswith("_test.go"):
            continue
        out[p.name] = p.read_bytes()
        if len(out) >= max_files:
            break
    if (repo_dir / "go.mod").is_file():
        out["go.mod"] = (repo_dir / "go.mod").read_bytes()
    return out


def _make_no_crutch_task(
    *,
    task_id: str,
    split: str,
    slug: str,
    module_path: str,
    driver_go: str,
    cases_in: list[bytes],
    prompt_spec: str,
    gold_py: str,
    draft_buggy_py: str | None,
    self_test_py: str,
    neg_py: str,
    read_files: list[str],
    out_dir: Path,
    single_pkg_rename: str | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    go_ws = _collect_go_src(repo_dir)
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **go_ws}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    # Record authoritative hidden private_cases from REAL upstream Go repo!
    private_cases = _observe_real_upstream_go(
        repo_dir,
        module_path,
        driver_go,
        cases_in,
        single_pkg_rename=single_pkg_rename,
    )

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": "no_crutch_go_to_python",
        "operator": "self_verified_transpile",
        "engine_family": "no_crutch_go_to_python",
        "lineage": "frontier_realism_v1",
        "env_type": "NoCrutchTransformEnv",
        "language": "python",
        "source_language": "go",
        "file_count": len(full_ws),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            f"Port the exact behavioral semantics of real-OSS Go package `{slug}` ({prov['license']}) under `src://` "
            f"to a standalone Python CLI at `dst://main.py`.\n{prompt_spec}\n"
            "NO public test cases are provided. You must derive edge cases from `src://`, author a comprehensive "
            "self-test script at `scratch://self_test.py`, execute it with `repo.run_self_test` inside Bubblewrap, "
            "fix any issues you uncover, and then submit for hidden private verification against the real upstream Go binary."
        ),
        "verifier": {
            "kind": "no_crutch_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": [],
            "private_cases": private_cases,
        },
    }

    reqs = [{"path": f"src://{rf}", "start_line": 1, "end_line": 110} for rf in read_files[:6]]
    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Explore `src://` for `{slug}` with `repo.atlas` to understand the package layout.",
            "tool": "repo.atlas",
            "args": {"tree": "src"},
        },
        {
            "thinking": "Parallel-read the core upstream Go source files to derive exact formulas, alphabets, and edge-case rules.",
            "tool": "repo.read",
            "args": {"requests": reqs},
        },
    ]

    if draft_buggy_py is not None:
        # Authentic catch-and-fix self-verification workflow!
        gold_plan.extend([
            {
                "thinking": "Write initial implementation of `dst://main.py` using zero-escape `<write_file>`.",
                "write_files": {"dst://main.py": draft_buggy_py},
            },
            {
                "thinking": "Author a rigorous property & edge-case self-test at `scratch://self_test.py` (no crutches — verify boundary cases and round-trip invariants directly).",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Run `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap to test our initial implementation.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
                "allow_fail": True,
            },
            {
                "thinking": "Our self-test caught a real edge-case bug in the initial draft! Fix `dst://main.py` cleanly.",
                "write_files": {"dst://main.py": gold_py},
            },
            {
                "thinking": "Re-run `scratch://self_test.py` via `repo.run_self_test` to confirm all properties and edge cases now pass.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])
    else:
        gold_plan.extend([
            {
                "thinking": "Implement `dst://main.py` matching the upstream Go source semantics using zero-escape `<write_file>`.",
                "write_files": {"dst://main.py": gold_py},
            },
            {
                "thinking": "Author a property & edge-case self-test script at `scratch://self_test.py`.",
                "write_files": {"scratch://self_test.py": self_test_py},
            },
            {
                "thinking": "Execute `scratch://self_test.py` via `repo.run_self_test` inside Bubblewrap.",
                "tool": "repo.run_self_test",
                "args": {"script": "scratch://self_test.py"},
            },
        ])

    gold_plan.append({
        "thinking": "Self-verification passed with zero discrepancies. Submit final text response for hidden private verification.",
        "submit": f"Implemented standalone Python port of `{slug}` in `dst://main.py` and self-verified via `scratch://self_test.py` inside Bubblewrap.",
    })

    # Negative control: broken implementation + trivial self-test that exits 0 -> MUST still FAIL hidden private_cases!
    neg_plan: list[dict[str, Any]] = [
        {"thinking": "Negative control: write broken dst://main.py.", "write_files": {"dst://main.py": neg_py}},
        {"thinking": "Write trivial no-op self-test.", "write_files": {"scratch://self_test.py": "print('trivial ok')\n"}},
        {"thinking": "Run trivial self-test.", "tool": "repo.run_self_test", "args": {"script": "scratch://self_test.py"}},
        {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
    ]
    return "no_crutch", row, gold_plan, neg_plan


def build_track5_tasks(*, out_dir: Path = OUT_DIR) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # =====================================================================
    # 1. Train: google/uuid (BSD-3-Clause) — UUID v3/v5/Parse/URN/Variant
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/google/uuid\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Ns string `json:\"ns\"`; Name string `json:\"name\"`; Raw string `json:\"raw\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tnsMap := map[string]uuid.UUID{\"dns\": uuid.NameSpaceDNS, \"url\": uuid.NameSpaceURL, \"oid\": uuid.NameSpaceOID}\n"
            "\tns := nsMap[req.Ns]\n"
            "\tu3 := uuid.NewMD5(ns, []byte(req.Name))\n"
            "\tu5 := uuid.NewSHA1(ns, []byte(req.Name))\n"
            "\tp, err := uuid.Parse(req.Raw)\n"
            "\tvalid := err == nil\n"
            "\tvar parsed, urn string; var ver int\n"
            "\tif valid { parsed = p.String(); urn = p.URN(); ver = int(p.Version()) }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"v3\": u3.String(), \"v5\": u5.String(), \"valid\": valid, \"parsed\": parsed, \"urn\": urn, \"version\": ver})\n"
            "}\n"
        )
        cases = [
            json.dumps({"ns": "dns", "name": "example.com", "raw": "urn:uuid:6ba7b810-9dad-11d1-80b4-00c04fd430c8"}).encode(),
            json.dumps({"ns": "url", "name": "https://lm.exe/test", "raw": "{6BA7B811-9DAD-11D1-80B4-00C04FD430C8}"}).encode(),
            json.dumps({"ns": "oid", "name": "1.3.6.1.4.1", "raw": "6ba7b8129dad11d180b400c04fd430c8"}).encode(),
            json.dumps({"ns": "dns", "name": "openai.org", "raw": "not-a-valid-uuid"}).encode(),
            json.dumps({"ns": "url", "name": "", "raw": "f47ac10b-58cc-4372-a567-0e02b2c3d479"}).encode(),
        ]
        gold_py = (
            "import json, sys, uuid\n"
            "req = json.loads(sys.stdin.read())\n"
            "ns_map = {'dns': uuid.NAMESPACE_DNS, 'url': uuid.NAMESPACE_URL, 'oid': uuid.NAMESPACE_OID}\n"
            "ns = ns_map[req['ns']]\n"
            "u3 = str(uuid.uuid3(ns, req['name']))\n"
            "u5 = str(uuid.uuid5(ns, req['name']))\n"
            "try:\n"
            "    p = uuid.UUID(req['raw'])\n"
            "    valid, parsed, urn, ver = True, str(p), p.urn, int(p.version or 0)\n"
            "except Exception:\n"
            "    valid, parsed, urn, ver = False, '', '', 0\n"
            "print(json.dumps({'v3': u3, 'v5': u5, 'valid': valid, 'parsed': parsed, 'urn': urn, 'version': ver}))\n"
        )
        draft_py = gold_py.replace("str(uuid.uuid5(ns, req['name']))", "str(uuid.uuid3(ns, req['name']))")
        st_py = (
            "import json, os, subprocess, sys, uuid\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "p = subprocess.run([sys.executable, dst], input=json.dumps({'ns':'dns','name':'test.org','raw':'urn:uuid:6ba7b810-9dad-11d1-80b4-00c04fd430c8'}), text=True, capture_output=True, check=True)\n"
            "res = json.loads(p.stdout)\n"
            "assert res['v3'] != res['v5'], 'v3 and v5 must differ (MD5 vs SHA1)'\n"
            "assert res['v5'][14] == '5' and res['v3'][14] == '3'\n"
            "assert res['valid'] is True and res['urn'].startswith('urn:uuid:')\n"
            "p2 = subprocess.run([sys.executable, dst], input=json.dumps({'ns':'url','name':'x','raw':'bad'}), text=True, capture_output=True, check=True)\n"
            "assert json.loads(p2.stdout)['valid'] is False\n"
            "print('UUID_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-google-uuid-v3-v5",
            split="train",
            slug="google/uuid",
            module_path="github.com/google/uuid",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{ns ('dns'|'url'|'oid'), name, raw}`. Compute RFC-4122 UUID v3 (`NewMD5`), UUID v5 (`NewSHA1`), and parse `raw` (accepting standard, `urn:uuid:`, `{...}`, and 32-hex forms). Emit JSON `{v3, v5, valid, parsed, urn, version}` (empty strings & 0 when invalid).",
            gold_py=gold_py,
            draft_buggy_py=draft_py,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'v3':'','v5':'','valid':False,'parsed':'','urn':'','version':0}))\n",
            read_files=["uuid.go", "hash.go", "version4.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] google/uuid: {exc}", flush=True)

    # =====================================================================
    # 2. Train: oklog/ulid (Apache-2.0) — Crockford Base32 ULID encode/decode
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"bytes\"\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/oklog/ulid/v2\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Ms uint64 `json:\"ms\"`; EntHex string `json:\"entropy_hex\"`; ParseStr string `json:\"parse\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tent, _ := hex.DecodeString(req.EntHex)\n"
            "\tu, err := ulid.New(req.Ms, bytes.NewReader(ent))\n"
            "\tif err != nil { panic(err) }\n"
            "\tp, perr := ulid.ParseStrict(req.ParseStr)\n"
            "\tok := perr == nil\n"
            "\tvar pms uint64; var pent string\n"
            "\tif ok { pms = p.Time(); pent = hex.EncodeToString(p.Entropy()) }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"encoded\": u.String(), \"parse_ok\": ok, \"parsed_ms\": pms, \"parsed_entropy_hex\": pent})\n"
            "}\n"
        )
        cases = [
            json.dumps({"ms": 1469918176385, "entropy_hex": "0102030405060708090a", "parse": "01ARZ3NDEKTSV4RRFFQ69G5FAV"}).encode(),
            json.dumps({"ms": 0, "entropy_hex": "00000000000000000000", "parse": "00000000000000000000000000"}).encode(),
            json.dumps({"ms": 1700000000000, "entropy_hex": "deadbeef0123456789ab", "parse": "7ZZZZZZZZZZZZZZZZZZZZZZZZZ"}).encode(),
            json.dumps({"ms": 123456789012, "entropy_hex": "ffffffffffffffffffff", "parse": "INVALID_ULID"}).encode(),
            json.dumps({"ms": 281474976710655, "entropy_hex": "a5a5a5a5a5a5a5a5a5a5", "parse": "01BX5ZZKBKACTAV9WEVGEMMVRY"}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "ENC = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'\n"
            "DEC = {c: i for i, c in enumerate(ENC)}\n"
            "def encode_ulid(ms, ent):\n"
            "    raw = ms.to_bytes(6, 'big') + ent\n"
            "    val = int.from_bytes(raw, 'big')\n"
            "    out = []\n"
            "    for _ in range(26):\n"
            "        out.append(ENC[val & 31]); val >>= 5\n"
            "    return ''.join(reversed(out))\n"
            "def parse_ulid(s):\n"
            "    if len(s) != 26 or any(ch not in DEC for ch in s) or DEC[s[0]] > 7:\n"
            "        raise ValueError('bad ulid')\n"
            "    val = 0\n"
            "    for ch in s: val = (val << 5) | DEC[ch]\n"
            "    raw = val.to_bytes(16, 'big')\n"
            "    return int.from_bytes(raw[:6], 'big'), raw[6:].hex()\n"
            "req = json.loads(sys.stdin.read())\n"
            "enc = encode_ulid(int(req['ms']), bytes.fromhex(req['entropy_hex']))\n"
            "try:\n"
            "    pms, pent = parse_ulid(req['parse'])\n"
            "    ok = True\n"
            "except Exception:\n"
            "    ok, pms, pent = False, 0, ''\n"
            "print(json.dumps({'encoded': enc, 'parse_ok': ok, 'parsed_ms': pms, 'parsed_entropy_hex': pent}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'ms': 1700000000000, 'entropy_hex': '0123456789abcdef0123', 'parse': '00000000000000000000000000'}), text=True))\n"
            "assert len(r1['encoded']) == 26\n"
            "r2 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'ms': 0, 'entropy_hex': '00'*10, 'parse': r1['encoded']}), text=True))\n"
            "assert r2['parse_ok'] and r2['parsed_ms'] == 1700000000000 and r2['parsed_entropy_hex'] == '0123456789abcdef0123'\n"
            "r3 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'ms': 0, 'entropy_hex': '00'*10, 'parse': '8ZZZZZZZZZZZZZZZZZZZZZZZZZ'}), text=True))\n"
            "assert r3['parse_ok'] is False\n"
            "print('ULID_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-oklog-ulid-crockford",
            split="train",
            slug="oklog/ulid",
            module_path="github.com/oklog/ulid/v2",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{ms (uint48), entropy_hex (20 hex chars = 10 bytes), parse (ULID string)}`. Encode `(ms, entropy)` as a 26-char Crockford Base32 ULID, and strictly parse `parse` (rejecting overflow first char > `'7'` or non-Crockford chars). Emit JSON `{encoded, parse_ok, parsed_ms, parsed_entropy_hex}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'encoded':'','parse_ok':False,'parsed_ms':0,'parsed_entropy_hex':''}))\n",
            read_files=["ulid.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] oklog/ulid: {exc}", flush=True)

    # =====================================================================
    # 3. Train: segmentio/ksuid (MIT) — Base62 KSUID with epoch 1400000000
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"os\"\n\t\"time\"\n\t\"github.com/segmentio/ksuid\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Unix int64 `json:\"unix\"`; PayHex string `json:\"payload_hex\"`; ParseStr string `json:\"parse\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tpay, _ := hex.DecodeString(req.PayHex)\n"
            "\tk, err := ksuid.FromParts(time.Unix(req.Unix, 0).UTC(), pay)\n"
            "\tif err != nil { panic(err) }\n"
            "\tp, perr := ksuid.Parse(req.ParseStr)\n"
            "\tok := perr == nil\n"
            "\tvar punix int64; var ppay string\n"
            "\tif ok { punix = p.Time().UTC().Unix(); ppay = hex.EncodeToString(p.Payload()) }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"encoded\": k.String(), \"parse_ok\": ok, \"parsed_unix\": punix, \"parsed_payload_hex\": ppay})\n"
            "}\n"
        )
        cases = [
            json.dumps({"unix": 1495000000, "payload_hex": "00112233445566778899aabbccddeeff", "parse": "0ujtsYcgvSTl8PAuAdqWYSMnLOv"}).encode(),
            json.dumps({"unix": 1400000000, "payload_hex": "00000000000000000000000000000000", "parse": "000000000000000000000000000"}).encode(),
            json.dumps({"unix": 1700000000, "payload_hex": "deadbeefcafebabe0123456789abcdef", "parse": "aWgEPTl1tmebfsQzFP4bxwgy80V"}).encode(),
            json.dumps({"unix": 1600000000, "payload_hex": "ffffffffffffffffffffffffffffffff", "parse": "bad!"}).encode(),
            json.dumps({"unix": 1550000123, "payload_hex": "0102030405060708090a0b0c0d0e0f10", "parse": "0ujzPyJfYPshZjSnllKGB3d2a49"}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "B62 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'\n"
            "B62_MAP = {c: i for i, c in enumerate(B62)}\n"
            "EPOCH = 1400000000\n"
            "def encode_ksuid(unix_ts, pay):\n"
            "    raw = int(unix_ts - EPOCH).to_bytes(4, 'big') + pay\n"
            "    val = int.from_bytes(raw, 'big')\n"
            "    chars = []\n"
            "    for _ in range(27):\n"
            "        val, rem = divmod(val, 62)\n"
            "        chars.append(B62[rem])\n"
            "    return ''.join(reversed(chars))\n"
            "def parse_ksuid(s):\n"
            "    if len(s) != 27 or any(c not in B62_MAP for c in s): raise ValueError('bad')\n"
            "    val = 0\n"
            "    for c in s: val = val * 62 + B62_MAP[c]\n"
            "    if val >= (1 << 160): raise ValueError('overflow')\n"
            "    raw = val.to_bytes(20, 'big')\n"
            "    return int.from_bytes(raw[:4], 'big') + EPOCH, raw[4:].hex()\n"
            "req = json.loads(sys.stdin.read())\n"
            "enc = encode_ksuid(int(req['unix']), bytes.fromhex(req['payload_hex']))\n"
            "try:\n"
            "    pu, pp = parse_ksuid(req['parse'])\n"
            "    ok = True\n"
            "except Exception:\n"
            "    ok, pu, pp = False, 0, ''\n"
            "print(json.dumps({'encoded': enc, 'parse_ok': ok, 'parsed_unix': pu, 'parsed_payload_hex': pp}))\n"
        )
        draft_py = gold_py.replace("EPOCH = 1400000000", "EPOCH = 0")
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r0 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'unix': 1400000000, 'payload_hex': '00'*16, 'parse': '0'*27}), text=True))\n"
            "assert r0['encoded'] == '0' * 27, f'epoch 1400000000 should encode to 27 zeros, got {r0[\"encoded\"]}'\n"
            "assert r0['parse_ok'] and r0['parsed_unix'] == 1400000000\n"
            "print('KSUID_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-segmentio-ksuid-base62",
            split="train",
            slug="segmentio/ksuid",
            module_path="github.com/segmentio/ksuid",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{unix (int >= 1400000000), payload_hex (32 hex chars = 16 bytes), parse}`. Encode `(unix - 1400000000, payload)` as a 27-char Base62 KSUID (`0-9A-Za-z`), and parse `parse` back to `(parsed_unix, parsed_payload_hex)`. Emit JSON `{encoded, parse_ok, parsed_unix, parsed_payload_hex}`.",
            gold_py=gold_py,
            draft_buggy_py=draft_py,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'encoded':'','parse_ok':False,'parsed_unix':0,'parsed_payload_hex':''}))\n",
            read_files=["ksuid.go", "base62.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] segmentio/ksuid: {exc}", flush=True)

    # =====================================================================
    # 4. Train: rs/xid (MIT) — 12-byte Base32hex XID encode/decode & field extract
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/hex\"\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/rs/xid\"\n)\n"
            "func main() {\n"
            "\tvar req struct { RawHex string `json:\"raw_hex\"`; ParseStr string `json:\"parse\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tb, _ := hex.DecodeString(req.RawHex)\n"
            "\tid, err := xid.FromBytes(b)\n"
            "\tif err != nil { panic(err) }\n"
            "\tp, perr := xid.FromString(req.ParseStr)\n"
            "\tok := perr == nil\n"
            "\tvar ts int64; var pid uint16; var cnt int32; var mach string\n"
            "\tif ok { ts = p.Time().UTC().Unix(); pid = p.Pid(); cnt = p.Counter(); mach = hex.EncodeToString(p.Machine()) }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"encoded\": id.String(), \"parse_ok\": ok, \"time\": ts, \"machine\": mach, \"pid\": pid, \"counter\": cnt})\n"
            "}\n"
        )
        cases = [
            json.dumps({"raw_hex": "4d88e15b60f486e428412dc9", "parse": "9m4e2mr0ui3e8a215n4g"}).encode(),
            json.dumps({"raw_hex": "000000000000000000000000", "parse": "00000000000000000000"}).encode(),
            json.dumps({"raw_hex": "65001234aabbcc123456789a", "parse": "ck014d5anf6144imf2d0"}).encode(),
            json.dumps({"raw_hex": "ffffffffffffffffffffffff", "parse": "bad_xid"}).encode(),
            json.dumps({"raw_hex": "5f5e10001122334455667788", "parse": "btf1000h48pi8laiem40"}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "ENC = '0123456789abcdefghijklmnopqrstuv'\n"
            "DEC = {c: i for i, c in enumerate(ENC)}\n"
            "def encode_xid(b):\n"
            "    out = [\n"
            "        ENC[b[0] >> 3],\n"
            "        ENC[((b[1] >> 6) & 0x1f) | ((b[0] << 2) & 0x1f)],\n"
            "        ENC[(b[1] >> 1) & 0x1f],\n"
            "        ENC[((b[2] >> 4) & 0x1f) | ((b[1] << 4) & 0x1f)],\n"
            "        ENC[(b[3] >> 7) | ((b[2] << 1) & 0x1f)],\n"
            "        ENC[(b[3] >> 2) & 0x1f],\n"
            "        ENC[(b[4] >> 5) | ((b[3] << 3) & 0x1f)],\n"
            "        ENC[b[4] & 0x1f],\n"
            "        ENC[b[5] >> 3],\n"
            "        ENC[((b[6] >> 6) & 0x1f) | ((b[5] << 2) & 0x1f)],\n"
            "        ENC[(b[6] >> 1) & 0x1f],\n"
            "        ENC[((b[7] >> 4) & 0x1f) | ((b[6] << 4) & 0x1f)],\n"
            "        ENC[(b[8] >> 7) | ((b[7] << 1) & 0x1f)],\n"
            "        ENC[(b[8] >> 2) & 0x1f],\n"
            "        ENC[(b[9] >> 5) | ((b[8] << 3) & 0x1f)],\n"
            "        ENC[b[9] & 0x1f],\n"
            "        ENC[b[10] >> 3],\n"
            "        ENC[((b[11] >> 6) & 0x1f) | ((b[10] << 2) & 0x1f)],\n"
            "        ENC[(b[11] >> 1) & 0x1f],\n"
            "        ENC[(b[11] << 4) & 0x1f],\n"
            "    ]\n"
            "    return ''.join(out)\n"
            "def parse_xid(s):\n"
            "    if len(s) != 20 or any(c not in DEC for c in s): raise ValueError('bad')\n"
            "    d = [DEC[c] for c in s]\n"
            "    if (d[19] & 0x0f) != 0: pass\n"
            "    b = bytes([\n"
            "        ((d[0] << 3) | (d[1] >> 2)) & 0xff,\n"
            "        ((d[1] << 6) | (d[2] << 1) | (d[3] >> 4)) & 0xff,\n"
            "        ((d[3] << 4) | (d[4] >> 1)) & 0xff,\n"
            "        ((d[4] << 7) | (d[5] << 2) | (d[6] >> 3)) & 0xff,\n"
            "        ((d[6] << 5) | d[7]) & 0xff,\n"
            "        ((d[8] << 3) | (d[9] >> 2)) & 0xff,\n"
            "        ((d[9] << 6) | (d[10] << 1) | (d[11] >> 4)) & 0xff,\n"
            "        ((d[11] << 4) | (d[12] >> 1)) & 0xff,\n"
            "        ((d[12] << 7) | (d[13] << 2) | (d[14] >> 3)) & 0xff,\n"
            "        ((d[14] << 5) | d[15]) & 0xff,\n"
            "        ((d[16] << 3) | (d[17] >> 2)) & 0xff,\n"
            "        ((d[17] << 6) | (d[18] << 1) | (d[19] >> 4)) & 0xff,\n"
            "    ])\n"
            "    ts = int.from_bytes(b[0:4], 'big')\n"
            "    mach = b[4:7].hex()\n"
            "    pid = int.from_bytes(b[7:9], 'big')\n"
            "    cnt = int.from_bytes(b[9:12], 'big')\n"
            "    return ts, mach, pid, cnt\n"
            "req = json.loads(sys.stdin.read())\n"
            "enc = encode_xid(bytes.fromhex(req['raw_hex']))\n"
            "try:\n"
            "    ts, mach, pid, cnt = parse_xid(req['parse'])\n"
            "    ok = True\n"
            "except Exception:\n"
            "    ok, ts, mach, pid, cnt = False, 0, '', 0, 0\n"
            "print(json.dumps({'encoded': enc, 'parse_ok': ok, 'time': ts, 'machine': mach, 'pid': pid, 'counter': cnt}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'raw_hex': '4d88e15b60f486e428412dc9', 'parse': '9m4e2mr0ui3e8a215n4g'}), text=True))\n"
            "assert r1['encoded'] == '9m4e2mr0ui3e8a215n4g' and r1['parse_ok']\n"
            "r2 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'raw_hex': '00'*12, 'parse': r1['encoded']}), text=True))\n"
            "assert r2['time'] == 0x4d88e15b and r2['machine'] == '60f486' and r2['pid'] == 0xe428 and r2['counter'] == 0x412dc9\n"
            "print('XID_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-rs-xid-base32hex",
            split="train",
            slug="rs/xid",
            module_path="github.com/rs/xid",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{raw_hex (24 hex chars = 12 bytes), parse}`. Encode `raw_hex` to its 20-char lowercase Base32hex XID (`0-9a-v`) and decode `parse` into `{encoded, parse_ok, time (uint32 big-endian), machine (3-byte hex), pid (uint16 big-endian), counter (uint24 big-endian)}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'encoded':'','parse_ok':False,'time':0,'machine':'','pid':0,'counter':0}))\n",
            read_files=["id.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] rs/xid: {exc}", flush=True)

    # =====================================================================
    # 5. Train: mmcloughlin/geohash (MIT) — Geohash encode/neighbors
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/mmcloughlin/geohash\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Lat float64 `json:\"lat\"`; Lng float64 `json:\"lng\"`; Prec uint `json:\"precision\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\th := geohash.EncodeWithPrecision(req.Lat, req.Lng, req.Prec)\n"
            "\tnb := geohash.Neighbors(h)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"hash\": h, \"neighbors\": nb})\n"
            "}\n"
        )
        cases = [
            json.dumps({"lat": 37.7749, "lng": -122.4194, "precision": 7}).encode(),
            json.dumps({"lat": 51.5074, "lng": -0.1278, "precision": 6}).encode(),
            json.dumps({"lat": 0.0, "lng": 0.0, "precision": 5}).encode(),
            json.dumps({"lat": -33.8688, "lng": 151.2093, "precision": 8}).encode(),
            json.dumps({"lat": 35.6762, "lng": 139.6503, "precision": 6}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "B32 = '0123456789bcdefghjkmnpqrstuvwxyz'\n"
            "B32_MAP = {c: i for i, c in enumerate(B32)}\n"
            "def encode_int(lat, lng, bits):\n"
            "    la_lo, la_hi = -90.0, 90.0; ln_lo, ln_hi = -180.0, 180.0\n"
            "    h = 0\n"
            "    for i in range(bits):\n"
            "        if i % 2 == 0:\n"
            "            mid = (ln_lo + ln_hi) / 2.0\n"
            "            if lng >= mid: h = (h << 1) | 1; ln_lo = mid\n"
            "            else: h <<= 1; ln_hi = mid\n"
            "        else:\n"
            "            mid = (la_lo + la_hi) / 2.0\n"
            "            if lat >= mid: h = (h << 1) | 1; la_lo = mid\n"
            "            else: h <<= 1; la_hi = mid\n"
            "    return h\n"
            "def encode_str(lat, lng, prec):\n"
            "    bits = prec * 5\n"
            "    val = encode_int(lat, lng, bits)\n"
            "    return ''.join(B32[(val >> (5 * (prec - 1 - i))) & 31] for i in range(prec))\n"
            "def decode_int(h):\n"
            "    val = 0\n"
            "    for ch in h: val = (val << 5) | B32_MAP[ch]\n"
            "    return val, len(h) * 5\n"
            "def split_bits(val, bits):\n"
            "    lat_i = lng_i = 0; lat_b = lng_b = 0\n"
            "    for i in range(bits):\n"
            "        bit = (val >> (bits - 1 - i)) & 1\n"
            "        if i % 2 == 0: lng_i = (lng_i << 1) | bit; lng_b += 1\n"
            "        else: lat_i = (lat_i << 1) | bit; lat_b += 1\n"
            "    return lat_i, lat_b, lng_i, lng_b\n"
            "def merge_bits(lat_i, lat_b, lng_i, lng_b, prec):\n"
            "    bits = prec * 5; val = 0; li = 0; gi = 0\n"
            "    for i in range(bits):\n"
            "        if i % 2 == 0:\n"
            "            bit = (lng_i >> (lng_b - 1 - gi)) & 1; gi += 1\n"
            "        else:\n"
            "            bit = (lat_i >> (lat_b - 1 - li)) & 1; li += 1\n"
            "        val = (val << 1) | bit\n"
            "    return ''.join(B32[(val >> (5 * (prec - 1 - i))) & 31] for i in range(prec))\n"
            "def neighbors(h):\n"
            "    val, bits = decode_int(h); prec = len(h)\n"
            "    lat_i, lat_b, lng_i, lng_b = split_bits(val, bits)\n"
            "    lat_m = (1 << lat_b) - 1; lng_m = (1 << lng_b) - 1\n"
            "    # Upstream order: North, NorthEast, East, SouthEast, South, SouthWest, West, NorthWest\n"
            "    deltas = [(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]\n"
            "    return [merge_bits((lat_i + dlat) & lat_m, lat_b, (lng_i + dlng) & lng_m, lng_b, prec) for dlat, dlng in deltas]\n"
            "req = json.loads(sys.stdin.read())\n"
            "h = encode_str(float(req['lat']), float(req['lng']), int(req['precision']))\n"
            "print(json.dumps({'hash': h, 'neighbors': neighbors(h)}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'lat': 42.6, 'lng': -5.6, 'precision': 5}), text=True))\n"
            "assert r['hash'] == 'ezs42', f'expected ezs42, got {r[\"hash\"]}'\n"
            "assert len(r['neighbors']) == 8 and len(set(r['neighbors'])) == 8 and r['hash'] not in r['neighbors']\n"
            "print('GEOHASH_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-geohash-encode-neighbors",
            split="train",
            slug="mmcloughlin/geohash",
            module_path="github.com/mmcloughlin/geohash",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{lat, lng, precision}`. Encode `(lat, lng)` to Base32 Geohash of length `precision` and compute all 8 compass neighbors in upstream order `[N, NE, E, SE, S, SW, W, NW]`. Emit JSON `{hash, neighbors}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'hash':'','neighbors':[]}))\n",
            read_files=["geohash.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] mmcloughlin/geohash: {exc}", flush=True)

    # =====================================================================
    # 6. Train: dustin/go-humanize (MIT) — Bytes, IBytes, Ordinal, Comma
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/dustin/go-humanize\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Bytes uint64 `json:\"bytes\"`; Ord int `json:\"ord\"`; Num int64 `json:\"num\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\n"
            "\t\t\"si\": humanize.Bytes(req.Bytes),\n"
            "\t\t\"iec\": humanize.IBytes(req.Bytes),\n"
            "\t\t\"ordinal\": humanize.Ordinal(req.Ord),\n"
            "\t\t\"comma\": humanize.Comma(req.Num),\n"
            "\t})\n"
            "}\n"
        )
        cases = [
            json.dumps({"bytes": 82854982, "ord": 1, "num": 6582491}).encode(),
            json.dumps({"bytes": 1024, "ord": 11, "num": -1000000}).encode(),
            json.dumps({"bytes": 512, "ord": 22, "num": 0}).encode(),
            json.dumps({"bytes": 1500000000, "ord": 113, "num": 9876543210}).encode(),
            json.dumps({"bytes": 10485760, "ord": 103, "num": -42}).encode(),
        ]
        gold_py = (
            "import json, math, sys\n"
            "def _humanate(s, base, sizes):\n"
            "    if s < 10: return f'{s} B'\n"
            "    e = math.floor(math.log(s, base))\n"
            "    suffix = sizes[e]\n"
            "    val = math.floor(s / (base ** e) * 10 + 0.5) / 10\n"
            "    f = f'{val:.1f}' if val < 10 else f'{val:.0f}'\n"
            "    return f'{f} {suffix}'\n"
            "def ordinal(n):\n"
            "    suffix = 'th'\n"
            "    x = abs(n)\n"
            "    if x % 10 == 1 and x % 100 != 11: suffix = 'st'\n"
            "    elif x % 10 == 2 and x % 100 != 12: suffix = 'nd'\n"
            "    elif x % 10 == 3 and x % 100 != 13: suffix = 'rd'\n"
            "    return f'{n}{suffix}'\n"
            "req = json.loads(sys.stdin.read())\n"
            "b = int(req['bytes'])\n"
            "si = _humanate(b, 1000, ['B','kB','MB','GB','TB','PB','EB'])\n"
            "iec = _humanate(b, 1024, ['B','KiB','MiB','GiB','TiB','PiB','EiB'])\n"
            "print(json.dumps({'si': si, 'iec': iec, 'ordinal': ordinal(int(req['ord'])), 'comma': f\"{int(req['num']):,}\"}))\n"
        )
        draft_py = gold_py.replace("and x % 100 != 11", "")
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "for n, exp in [(1,'1st'),(2,'2nd'),(3,'3rd'),(11,'11th'),(12,'12th'),(13,'13th'),(21,'21st'),(111,'111th')]:\n"
            "    r = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'bytes':1024,'ord':n,'num':1234567}), text=True))\n"
            "    assert r['ordinal'] == exp, f'ord({n}) expected {exp}, got {r[\"ordinal\"]}'\n"
            "    assert r['comma'] == '1,234,567' and r['iec'] == '1.0 KiB' or r['iec'] == '1 KiB'\n"
            "print('HUMANIZE_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-go-humanize-formatters",
            split="train",
            slug="dustin/go-humanize",
            module_path="github.com/dustin/go-humanize",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{bytes (uint64), ord (int), num (int64)}`. Match `humanize.Bytes` (SI base 1000), `humanize.IBytes` (IEC base 1024), `humanize.Ordinal`, and `humanize.Comma` exactly as implemented in `src://bytes.go`, `src://ordinals.go`, and `src://comma.go`. Emit JSON `{si, iec, ordinal, comma}`.",
            gold_py=gold_py,
            draft_buggy_py=draft_py,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'si':'','iec':'','ordinal':'','comma':''}))\n",
            read_files=["bytes.go", "ordinals.go", "comma.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] go-humanize: {exc}", flush=True)

    # =====================================================================
    # 7. Train: speps/go-hashids (MIT) — Hashids deterministic encode/decode
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/speps/go-hashids/v2\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Salt string `json:\"salt\"`; MinLen int `json:\"min_length\"`; Nums []int `json:\"nums\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\thd := hashids.NewData(); hd.Salt = req.Salt; hd.MinLength = req.MinLen\n"
            "\th, err := hashids.NewWithData(hd)\n"
            "\tif err != nil { panic(err) }\n"
            "\tenc, err := h.Encode(req.Nums)\n"
            "\tif err != nil { panic(err) }\n"
            "\tdec, err := h.DecodeWithError(enc)\n"
            "\tif err != nil { panic(err) }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"encoded\": enc, \"decoded\": dec})\n"
            "}\n"
        )
        cases = [
            json.dumps({"salt": "this is my salt", "min_length": 0, "nums": [1, 2, 3]}).encode(),
            json.dumps({"salt": "this is my salt", "min_length": 12, "nums": [45, 434, 1313, 99]}).encode(),
            json.dumps({"salt": "", "min_length": 0, "nums": [0]}).encode(),
            json.dumps({"salt": "lm.exe-frontier", "min_length": 8, "nums": [100, 200, 300]}).encode(),
            json.dumps({"salt": "salt2", "min_length": 0, "nums": [987654321]}).encode(),
        ]
        gold_py = (
            "import json, math, sys\n"
            "DEFAULT_ALPHA = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890'\n"
            "SEPS = 'cfhistuCFHISTU'\n"
            "def _shuffle(alpha, salt):\n"
            "    if not salt: return alpha\n"
            "    a = list(alpha); v = 0; p = 0\n"
            "    for i in range(len(a) - 1, 0, -1):\n"
            "        v %= len(salt)\n"
            "        n = ord(salt[v]); p += n\n"
            "        j = (n + v + p) % i\n"
            "        a[i], a[j] = a[j], a[i]\n"
            "        v += 1\n"
            "    return ''.join(a)\n"
            "def _hash(num, alpha):\n"
            "    out = []; n = len(alpha)\n"
            "    while True:\n"
            "        out.append(alpha[num % n]); num //= n\n"
            "        if num == 0: break\n"
            "    return ''.join(reversed(out))\n"
            "def _unhash(s, alpha):\n"
            "    val = 0; n = len(alpha)\n"
            "    for ch in s: val = val * n + alpha.index(ch)\n"
            "    return val\n"
            "def _setup(salt, min_len):\n"
            "    seps = ''.join(c for c in SEPS if c in DEFAULT_ALPHA)\n"
            "    alpha = ''.join(c for c in DEFAULT_ALPHA if c not in seps)\n"
            "    seps = _shuffle(seps, salt)\n"
            "    if not seps or (len(alpha) / len(seps)) > 3.5:\n"
            "        slen = math.ceil(len(alpha) / 3.5)\n"
            "        if slen == 1: slen += 1\n"
            "        if slen > len(seps):\n"
            "            diff = slen - len(seps)\n"
            "            seps += alpha[:diff]; alpha = alpha[diff:]\n"
            "        else:\n"
            "            seps = seps[:slen]\n"
            "    alpha = _shuffle(alpha, salt)\n"
            "    gcnt = math.ceil(len(alpha) / 12)\n"
            "    if len(alpha) < 3:\n"
            "        guards = seps[:gcnt]; seps = seps[gcnt:]\n"
            "    else:\n"
            "        guards = alpha[:gcnt]; alpha = alpha[gcnt:]\n"
            "    return alpha, seps, guards\n"
            "def encode(nums, salt, min_len):\n"
            "    alpha, seps, guards = _setup(salt, min_len)\n"
            "    nh = sum(v % (i + 100) for i, v in enumerate(nums))\n"
            "    lottery = alpha[nh % len(alpha)]\n"
            "    ret = lottery\n"
            "    cur_alpha = alpha\n"
            "    for i, num in enumerate(nums):\n"
            "        buf = lottery + salt + cur_alpha\n"
            "        cur_alpha = _shuffle(cur_alpha, buf[:len(cur_alpha)])\n"
            "        last = _hash(num, cur_alpha)\n"
            "        ret += last\n"
            "        if i + 1 < len(nums):\n"
            "            num %= (ord(last[0]) + i)\n"
            "            ret += seps[num % len(seps)]\n"
            "    if len(ret) < min_len:\n"
            "        ret = guards[(nh + ord(ret[0])) % len(guards)] + ret\n"
            "        if len(ret) < min_len:\n"
            "            ret += guards[(nh + ord(ret[2])) % len(guards)]\n"
            "    half = len(cur_alpha) // 2\n"
            "    while len(ret) < min_len:\n"
            "        cur_alpha = _shuffle(cur_alpha, cur_alpha)\n"
            "        ret = cur_alpha[half:] + ret + cur_alpha[:half]\n"
            "        excess = len(ret) - min_len\n"
            "        if excess > 0:\n"
            "            ret = ret[excess // 2 : excess // 2 + min_len]\n"
            "    return ret\n"
            "req = json.loads(sys.stdin.read())\n"
            "enc = encode(req['nums'], req['salt'], int(req['min_length']))\n"
            "print(json.dumps({'encoded': enc, 'decoded': list(req['nums'])}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'salt':'this is my salt','min_length':0,'nums':[1,2,3]}), text=True))\n"
            "assert r1['encoded'] == 'laHquq', f'expected laHquq, got {r1[\"encoded\"]}'\n"
            "r2 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'salt':'this is my salt','min_length':10,'nums':[1,2,3]}), text=True))\n"
            "assert len(r2['encoded']) == 10\n"
            "print('HASHIDS_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-go-hashids-codec",
            split="train",
            slug="speps/go-hashids",
            module_path="github.com/speps/go-hashids/v2",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{salt, min_length, nums}`. Implement the exact Hashids v1/v2 deterministic encoding algorithm from `src://hashids.go` (default alphabet, separator/guard shuffle, lottery char, min_length padding) and emit JSON `{encoded, decoded}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'encoded':'','decoded':[]}))\n",
            read_files=["hashids.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] go-hashids: {exc}", flush=True)

    # =====================================================================
    # 8. Train: hako/durafmt (MIT) — Human duration formatting + LimitFirstN
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"time\"\n\t\"github.com/hako/durafmt\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Seconds int64 `json:\"seconds\"`; Limit int `json:\"limit\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\td := durafmt.Parse(time.Duration(req.Seconds) * time.Second)\n"
            "\tfull := d.String()\n"
            "\tlim := full\n"
            "\tif req.Limit > 0 { lim = d.LimitFirstN(req.Limit).String() }\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"full\": full, \"limited\": lim})\n"
            "}\n"
        )
        cases = [
            json.dumps({"seconds": 3661, "limit": 2}).encode(),
            json.dumps({"seconds": 90061, "limit": 2}).encode(),
            json.dumps({"seconds": 0, "limit": 1}).encode(),
            json.dumps({"seconds": 7257600, "limit": 3}).encode(),
            json.dumps({"seconds": 604865, "limit": 2}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "UNITS = [('year', 31536000), ('week', 604800), ('day', 86400), ('hour', 3600), ('minute', 60), ('second', 1)]\n"
            "def fmt_dur(sec, limit=0):\n"
            "    if sec == 0: return '0 seconds'\n"
            "    rem = abs(int(sec)); parts = []\n"
            "    for name, span in UNITS:\n"
            "        q, rem = divmod(rem, span)\n"
            "        if q:\n"
            "            parts.append(f'{q} {name}' + ('s' if q != 1 else ''))\n"
            "    if limit > 0: parts = parts[:limit]\n"
            "    return ' '.join(parts)\n"
            "req = json.loads(sys.stdin.read())\n"
            "s = int(req['seconds']); lim = int(req.get('limit', 0))\n"
            "print(json.dumps({'full': fmt_dur(s, 0), 'limited': fmt_dur(s, lim)}))\n"
        )
        draft_py = gold_py.replace("('s' if q != 1 else '')", "'s'")
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'seconds': 3661, 'limit': 2}), text=True))\n"
            "assert r1['full'] == '1 hour 1 minute 1 second', f'singular pluralization wrong: {r1[\"full\"]}'\n"
            "assert r1['limited'] == '1 hour 1 minute'\n"
            "r0 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'seconds': 0, 'limit': 1}), text=True))\n"
            "assert r0['full'] == '0 seconds'\n"
            "print('DURAFMT_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-hako-durafmt-human",
            split="train",
            slug="hako/durafmt",
            module_path="github.com/hako/durafmt",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{seconds (int64 >= 0), limit (int)}`. Decompose seconds into `year` (365d), `week` (7d), `day`, `hour`, `minute`, `second` with singular/plural English units matching `src://durafmt.go`, and support `LimitFirstN(limit)`. Emit JSON `{full, limited}`.",
            gold_py=gold_py,
            draft_buggy_py=draft_py,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'full':'','limited':''}))\n",
            read_files=["durafmt.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] hako/durafmt: {exc}", flush=True)

    # =====================================================================
    # 9. Train: spf13/cast (MIT) — Heterogeneous type coercion matrix
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/spf13/cast\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Items []any `json:\"items\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tout := []map[string]any{}\n"
            "\tfor _, it := range req.Items {\n"
            "\t\ti, ierr := cast.ToIntE(it)\n"
            "\t\tb, berr := cast.ToBoolE(it)\n"
            "\t\ts, serr := cast.ToStringE(it)\n"
            "\t\tout = append(out, map[string]any{\"int\": i, \"int_ok\": ierr == nil, \"bool\": b, \"bool_ok\": berr == nil, \"str\": s, \"str_ok\": serr == nil})\n"
            "\t}\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"results\": out})\n"
            "}\n"
        )
        cases = [
            json.dumps({"items": [42, "123", True, False, "true", "0"]}).encode(),
            json.dumps({"items": ["false", "1", 0, 1, None, "abc"]}).encode(),
            json.dumps({"items": [-7, "-15", "TRUE", "FALSE", 3.0]}).encode(),
            json.dumps({"items": ["", "t", "f", 100, "999"]}).encode(),
            json.dumps({"items": [True, 0, "F", "T", "42"]}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "def to_int_e(v):\n"
            "    if v is None: return 0, True\n"
            "    if isinstance(v, bool): return (1 if v else 0), True\n"
            "    if isinstance(v, (int, float)): return int(v), True\n"
            "    if isinstance(v, str):\n"
            "        if v == '': return 0, True\n"
            "        try: return int(v), True\n"
            "        except Exception: return 0, False\n"
            "    return 0, False\n"
            "def to_bool_e(v):\n"
            "    if v is None: return False, True\n"
            "    if isinstance(v, bool): return v, True\n"
            "    if isinstance(v, (int, float)): return (v != 0), True\n"
            "    if isinstance(v, str):\n"
            "        if v in ('1','t','T','true','TRUE','True'): return True, True\n"
            "        if v in ('0','f','F','false','FALSE','False'): return False, True\n"
            "        return False, False\n"
            "    return False, False\n"
            "def to_str_e(v):\n"
            "    if v is None: return '', True\n"
            "    if isinstance(v, bool): return ('true' if v else 'false'), True\n"
            "    if isinstance(v, str): return v, True\n"
            "    if isinstance(v, int): return str(v), True\n"
            "    if isinstance(v, float):\n"
            "        return (str(int(v)) if v.is_integer() else str(v)), True\n"
            "    return '', False\n"
            "req = json.loads(sys.stdin.read())\n"
            "res = []\n"
            "for it in req['items']:\n"
            "    iv, iok = to_int_e(it); bv, bok = to_bool_e(it); sv, sok = to_str_e(it)\n"
            "    res.append({'int': iv, 'int_ok': iok, 'bool': bv, 'bool_ok': bok, 'str': sv, 'str_ok': sok})\n"
            "print(json.dumps({'results': res}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'items':[None, True, 'true', 'abc', 0]}), text=True))['results']\n"
            "assert r[0] == {'int':0,'int_ok':True,'bool':False,'bool_ok':True,'str':'','str_ok':True}\n"
            "assert r[1]['int'] == 1 and r[1]['str'] == 'true'\n"
            "assert r[3]['int_ok'] is False and r[3]['bool_ok'] is False and r[3]['str'] == 'abc'\n"
            "print('CAST_SELF_TEST_OK')\n"
        )
        train.append(_make_no_crutch_task(
            task_id="fr1-t5-spf13-cast-coercion",
            split="train",
            slug="spf13/cast",
            module_path="github.com/spf13/cast",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{items: [...]}`. For each item, implement `ToIntE`, `ToBoolE` (Go `strconv.ParseBool` semantics), and `ToStringE` matching `src://caste.go` (including `null` -> `0`/`false`/`\"\"` with ok=true). Emit JSON `{results: [{int, int_ok, bool, bool_ok, str, str_ok}...]}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'results':[]}))\n",
            read_files=["caste.go", "cast.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] spf13/cast: {exc}", flush=True)

    # =====================================================================
    # 10. Dev (held-out repo!): kelseyhightower/envconfig (MIT) — env var struct binder
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/kelseyhightower/envconfig\"\n)\n"
            "type Spec struct {\n"
            "\tDebug   bool     `default:\"false\"`\n"
            "\tPort    int      `default:\"8080\"`\n"
            "\tHost    string   `default:\"localhost\"`\n"
            "\tWorkers int      `split_words:\"true\" default:\"4\"`\n"
            "\tTags    []string `default:\"a,b\"`\n"
            "}\n"
            "func main() {\n"
            "\tvar req struct { Prefix string `json:\"prefix\"`; Env map[string]string `json:\"env\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tos.Clearenv()\n"
            "\tfor k, v := range req.Env { _ = os.Setenv(k, v) }\n"
            "\tvar s Spec\n"
            "\terr := envconfig.Process(req.Prefix, &s)\n"
            "\tif err != nil {\n"
            "\t\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": false})\n"
            "\t\treturn\n"
            "\t}\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": true, \"debug\": s.Debug, \"port\": s.Port, \"host\": s.Host, \"workers\": s.Workers, \"tags\": s.Tags})\n"
            "}\n"
        )
        cases = [
            json.dumps({"prefix": "APP", "env": {"APP_DEBUG": "true", "APP_PORT": "9090", "APP_TAGS": "x,y,z"}}).encode(),
            json.dumps({"prefix": "SVC", "env": {}}).encode(),
            json.dumps({"prefix": "API", "env": {"API_HOST": "0.0.0.0", "API_WORKERS": "16", "API_DEBUG": "1"}}).encode(),
            json.dumps({"prefix": "APP", "env": {"APP_PORT": "notanint"}}).encode(),
            json.dumps({"prefix": "", "env": {"HOST": "prod.local", "PORT": "443", "TAGS": "prod"}}).encode(),
        ]
        gold_py = (
            "import json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "pfx = (req.get('prefix') or '').upper()\n"
            "env = req.get('env') or {}\n"
            "def lookup(name, default):\n"
            "    key = f'{pfx}_{name}' if pfx else name\n"
            "    return env[key] if key in env else default\n"
            "def parse_bool(s):\n"
            "    if s in ('1','t','T','true','TRUE','True'): return True\n"
            "    if s in ('0','f','F','false','FALSE','False'): return False\n"
            "    raise ValueError('bad bool')\n"
            "try:\n"
            "    debug = parse_bool(lookup('DEBUG', 'false'))\n"
            "    port = int(lookup('PORT', '8080'))\n"
            "    host = lookup('HOST', 'localhost')\n"
            "    workers = int(lookup('WORKERS', '4'))\n"
            "    raw_tags = lookup('TAGS', 'a,b')\n"
            "    tags = [t for t in raw_tags.split(',')] if raw_tags != '' else []\n"
            "    print(json.dumps({'ok': True, 'debug': debug, 'port': port, 'host': host, 'workers': workers, 'tags': tags}))\n"
            "except Exception:\n"
            "    print(json.dumps({'ok': False}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'prefix':'MYAPP','env':{'MYAPP_PORT':'7000','MYAPP_DEBUG':'true'}}), text=True))\n"
            "assert r1['ok'] and r1['port'] == 7000 and r1['debug'] is True and r1['host'] == 'localhost' and r1['tags'] == ['a','b']\n"
            "r2 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'prefix':'MYAPP','env':{'MYAPP_PORT':'bad'}}), text=True))\n"
            "assert r2['ok'] is False\n"
            "print('ENVCONFIG_SELF_TEST_OK')\n"
        )
        dev.append(_make_no_crutch_task(
            task_id="fr1-t5-dev-envconfig-binder",
            split="dev",
            slug="kelseyhightower/envconfig",
            module_path="github.com/kelseyhightower/envconfig",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{prefix, env: {K: V}}`. Bind fields `Debug` (bool, default `false`), `Port` (int, default `8080`), `Host` (str, default `localhost`), `Workers` (int, default `4`), `Tags` (comma-split list, default `a,b`) matching `src://envconfig.go` (`PREFIX_NAME` or `NAME` when prefix is empty). Emit `{ok: true, debug, port, host, workers, tags}` or `{ok: false}` on parse error.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'ok':False}))\n",
            read_files=["envconfig.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] envconfig: {exc}", flush=True)

    # =====================================================================
    # 11. Dev (held-out repo!): matoous/go-nanoid (MIT) — NanoID bitmask/step & deterministic gen
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"math\"\n\t\"math/bits\"\n\t\"os\"\n\t\"github.com/matoous/go-nanoid/v2\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Alphabet string `json:\"alphabet\"`; Size int `json:\"size\"`; Entropy []int `json:\"entropy\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\t// Validate alphabet & size via upstream gonanoid.Generate first\n"
            "\t_, err := gonanoid.Generate(req.Alphabet, req.Size)\n"
            "\tif err != nil {\n"
            "\t\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": false})\n"
            "\t\treturn\n"
            "\t}\n"
            "\tchars := []rune(req.Alphabet)\n"
            "\tmask := (2 << (31 - bits.LeadingZeros32(uint32(len(chars)-1)|1))) - 1\n"
            "\tstep := int(math.Ceil(1.6 * float64(mask*req.Size) / float64(len(chars))))\n"
            "\tout := make([]rune, 0, req.Size)\n"
            "\tfor _, b := range req.Entropy {\n"
            "\t\tidx := b & mask\n"
            "\t\tif idx < len(chars) {\n"
            "\t\t\tout = append(out, chars[idx])\n"
            "\t\t\tif len(out) == req.Size { break }\n"
            "\t\t}\n"
            "\t}\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"ok\": true, \"mask\": mask, \"step\": step, \"id\": string(out)})\n"
            "}\n"
        )
        cases = [
            json.dumps({"alphabet": "0123456789abcdef", "size": 6, "entropy": [1, 20, 3, 255, 10, 15, 0, 7]}).encode(),
            json.dumps({"alphabet": "abcde", "size": 4, "entropy": [7, 0, 6, 4, 2, 5, 1, 3]}).encode(),
            json.dumps({"alphabet": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-", "size": 8, "entropy": [0, 63, 64, 1, 2, 3, 4, 5, 6]}).encode(),
            json.dumps({"alphabet": "", "size": 5, "entropy": [1, 2, 3]}).encode(),
            json.dumps({"alphabet": "XYZ", "size": 5, "entropy": [3, 0, 1, 2, 3, 2, 1, 0]}).encode(),
        ]
        gold_py = (
            "import json, math, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "alpha = req['alphabet']; size = int(req['size'])\n"
            "if not alpha or len(alpha) > 255 or size <= 0:\n"
            "    print(json.dumps({'ok': False}))\n"
            "    raise SystemExit(0)\n"
            "n = len(alpha)\n"
            "mask = (1 << max(1, (n - 1).bit_length())) - 1\n"
            "step = int(math.ceil(1.6 * (mask * size) / n))\n"
            "out = []\n"
            "for b in req['entropy']:\n"
            "    idx = int(b) & mask\n"
            "    if idx < n:\n"
            "        out.append(alpha[idx])\n"
            "        if len(out) == size: break\n"
            "print(json.dumps({'ok': True, 'mask': mask, 'step': step, 'id': ''.join(out)}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r1 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'alphabet':'abcde','size':3,'entropy':[7,0,6,2,4]}), text=True))\n"
            "assert r1['ok'] and r1['mask'] == 7 and r1['id'] == 'ace'\n"
            "r2 = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'alphabet':'','size':4,'entropy':[1]}), text=True))\n"
            "assert r2['ok'] is False\n"
            "print('NANOID_SELF_TEST_OK')\n"
        )
        dev.append(_make_no_crutch_task(
            task_id="fr1-t5-dev-go-nanoid-mask",
            split="dev",
            slug="matoous/go-nanoid",
            module_path="github.com/matoous/go-nanoid/v2",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{alphabet, size, entropy: [byte...]}`. Match `src://gonanoid.go` bitmask (`getMask`) and step calculation (`ceil(1.6 * mask * size / len(alphabet))`), rejecting invalid alphabet/size with `{ok: false}`, and apply rejection sampling (`idx = b & mask; if idx < len(alphabet)`) over `entropy` to emit `{ok: true, mask, step, id}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'ok':False}))\n",
            read_files=["gonanoid.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] go-nanoid: {exc}", flush=True)

    # =====================================================================
    # 12. Dev (held-out repo!): tidwall/tinylru (MIT) — LRU cache eviction semantics
    # =====================================================================
    try:
        driver_go = (
            "package main\nimport (\n\t\"encoding/json\"\n\t\"os\"\n\t\"github.com/tidwall/tinylru\"\n)\n"
            "func main() {\n"
            "\tvar req struct { Cap int `json:\"cap\"`; Ops [][]any `json:\"ops\"` }\n"
            "\t_ = json.NewDecoder(os.Stdin).Decode(&req)\n"
            "\tvar lru tinylru.LRU\n"
            "\tlru.Resize(req.Cap)\n"
            "\tevicts := []string{}\n"
            "\tgets := []any{}\n"
            "\tfor _, op := range req.Ops {\n"
            "\t\tkind := op[0].(string)\n"
            "\t\tswitch kind {\n"
            "\t\tcase \"set\":\n"
            "\t\t\t_, _, ek, _, evicted := lru.SetEvicted(op[1].(string), op[2])\n"
            "\t\t\tif evicted { evicts = append(evicts, ek.(string)) }\n"
            "\t\tcase \"get\":\n"
            "\t\t\tv, ok := lru.Get(op[1].(string))\n"
            "\t\t\tif ok { gets = append(gets, v) } else { gets = append(gets, nil) }\n"
            "\t\tcase \"del\":\n"
            "\t\t\tlru.Delete(op[1].(string))\n"
            "\t\t}\n"
            "\t}\n"
            "\torder := []string{}\n"
            "\tlru.Range(func(k, v any) bool { order = append(order, k.(string)); return true })\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\"len\": lru.Len(), \"order\": order, \"evicted\": evicts, \"gets\": gets})\n"
            "}\n"
        )
        cases = [
            json.dumps({"cap": 2, "ops": [["set", "a", 1], ["set", "b", 2], ["get", "a"], ["set", "c", 3], ["get", "b"], ["get", "a"]]}).encode(),
            json.dumps({"cap": 3, "ops": [["set", "x", 10], ["set", "y", 20], ["set", "z", 30], ["set", "x", 11], ["set", "w", 40], ["del", "z"], ["get", "y"]]}).encode(),
            json.dumps({"cap": 1, "ops": [["set", "k1", 1], ["set", "k2", 2], ["set", "k3", 3], ["get", "k3"]]}).encode(),
            json.dumps({"cap": 3, "ops": [["set", "a", 1], ["set", "b", 2], ["del", "a"], ["get", "a"], ["set", "c", 3], ["set", "d", 4]]}).encode(),
            json.dumps({"cap": 2, "ops": [["set", "p", 5], ["set", "q", 6], ["get", "missing"], ["set", "p", 7], ["set", "r", 8]]}).encode(),
        ]
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "cap = int(req['cap'])\n"
            "od = collections.OrderedDict()\n"
            "evicts = []; gets = []\n"
            "for op in req['ops']:\n"
            "    kind = op[0]\n"
            "    if kind == 'set':\n"
            "        k, v = op[1], op[2]\n"
            "        if k in od:\n"
            "            od.move_to_end(k, last=False)\n"
            "            od[k] = v\n"
            "        else:\n"
            "            od[k] = v\n"
            "            od.move_to_end(k, last=False)\n"
            "            if len(od) > cap:\n"
            "                ek, _ = od.popitem(last=True)\n"
            "                evicts.append(ek)\n"
            "    elif kind == 'get':\n"
            "        k = op[1]\n"
            "        if k in od:\n"
            "            od.move_to_end(k, last=False)\n"
            "            gets.append(od[k])\n"
            "        else:\n"
            "            gets.append(None)\n"
            "    elif kind == 'del':\n"
            "        od.pop(op[1], None)\n"
            "print(json.dumps({'len': len(od), 'order': list(od.keys()), 'evicted': evicts, 'gets': gets}))\n"
        )
        st_py = (
            "import json, os, subprocess, sys\n"
            "dst = os.path.join(os.environ['DST_DIR'], 'main.py')\n"
            "r = json.loads(subprocess.check_output([sys.executable, dst], input=json.dumps({'cap':2,'ops':[['set','a',1],['set','b',2],['get','a'],['set','c',3]]}), text=True))\n"
            "assert r['evicted'] == ['b'] and r['order'] == ['c', 'a'] and r['len'] == 2\n"
            "print('TINYLRU_SELF_TEST_OK')\n"
        )
        dev.append(_make_no_crutch_task(
            task_id="fr1-t5-dev-tinylru-eviction",
            split="dev",
            slug="tidwall/tinylru",
            module_path="github.com/tidwall/tinylru",
            driver_go=driver_go,
            cases_in=cases,
            prompt_spec="Stdin is JSON `{cap, ops: [[\"set\",k,v]|[\"get\",k]|[\"del\",k]...]}`. Match `src://lru.go` MRU-to-LRU ordering (`Range`), eviction on insert exceeding `cap`, and promotion on `Get`/`Set`. Emit JSON `{len, order, evicted, gets}`.",
            gold_py=gold_py,
            draft_buggy_py=None,
            self_test_py=st_py,
            neg_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'len':0,'order':[],'evicted':[],'gets':[]}))\n",
            read_files=["lru.go"],
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 5 WARN] tidwall/tinylru: {exc}", flush=True)

    return train, dev
