#!/usr/bin/env python3
"""Wave 33 Python Real-OSS Bridge Side-Effect Task Builder (22 train / 4 eval across 6 disjoint MIT/BSD repos).

Train repos (6 + 6 + 6 + 4 = 22 rows, 11 counterfactual pairs):
  1. hynek/pem                  (MIT)          - PEM certificate/key parser & SHA-1 fingerprinter
  2. keis/base58                (MIT)          - Bitcoin/Ripple Base58 & Base58Check codec
  3. skorokithakis/shortuuid    (BSD-3-Clause) - Compact UUID base-alphabet encoder/decoder
  4. mdomke/python-ulid         (MIT)          - ULID parser, timestamp & Crockford Base32 codec

Eval repos (2 + 2 = 4 rows, 2 counterfactual pairs):
  5. bastikr/boolean.py         (BSD-2-Clause) - Symbolic Boolean algebra parser & simplifier
  6. ActiveState/appdirs        (MIT)          - XDG/OS standard application directory resolver
"""

from __future__ import annotations

from typing import Any

from wave33_common import (
    build_and_export_bridge_task,
    read_repo_files,
    verify_pair_divergence,
)


def _export_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    split: str,
    pair_id: str,
    features: list[str],
) -> list[dict[str, Any]]:
    row_a = build_and_export_bridge_task(
        task_a,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="a",
        features=features,
    )
    row_b = build_and_export_bridge_task(
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="b",
        features=features,
    )
    verify_pair_divergence(row_a, row_b)
    return [row_a, row_b]


# ---------------------------------------------------------------------------
# 1. hynek/pem (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

_SAMPLE_CERT_A = (
    "-----BEGIN CERTIFICATE-----\n"
    "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8A\n"
    "-----END CERTIFICATE-----\n"
)
_SAMPLE_KEY_A = (
    "-----BEGIN PRIVATE KEY-----\n"
    "MIGHAgEAMBMGByqGSM49AgEGCCqGSM49\n"
    "-----END PRIVATE KEY-----\n"
)
_SAMPLE_CERT_B = (
    "-----BEGIN CERTIFICATE-----\n"
    "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcD\n"
    "-----END CERTIFICATE-----\n"
)


def _build_pem() -> list[dict[str, Any]]:
    repo = "hynek/pem"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {
            "pem/_core.py": "src/pem/_core.py",
            "pem/_object_types.py": "src/pem/_object_types.py",
        },
    )
    vendor_files["pem/__init__.py"] = (
        "from ._core import parse, parse_file\n"
        "from ._object_types import Certificate, Key, PrivateKey, RSAPrivateKey\n"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import os
import sys
import urllib.request
from pathlib import Path
from pem import Certificate, parse, parse_file

base = os.getenv("API_BASE_URL")
certs_only = os.getenv("CERTS_ONLY") == "1"
bundle = sys.argv[1] if len(sys.argv) > 1 else "edge"

local_objs = parse_file("certs/local.pem")
remote_pem = urllib.request.urlopen(f"{base}/v1/pem-bundle?bundle={bundle}").read().decode("utf-8")
all_objs = local_objs + parse(remote_pem)
if certs_only:
    all_objs = [o for o in all_objs if isinstance(o, Certificate)]

lines = [f"{type(o).__name__}:{o.sha1_hexdigest}" for o in all_objs]
Path("out").mkdir(parents=True, exist_ok=True)
body = "\n".join(lines) + "\n"
Path("out/inventory.txt").write_text(body, encoding="utf-8")

req = urllib.request.Request(f"{base}/v1/pem-ack", data=body.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/pem.lock")
print(f"PY_PEM bundle={bundle} count={len(lines)} certs_only={certs_only} ack={ack}")
'''
    files1 = {**vendor_files, "main.py": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "CERTS_ONLY": "1"},
        "fs": {"certs/local.pem": _SAMPLE_CERT_A + _SAMPLE_KEY_A, "locks/pem.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-py-pem-cli-a",
            "family": "w33-py-pem-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "edge"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/pem-bundle", "query": {"bundle": "edge"}, "status": 200, "body": _SAMPLE_CERT_B},
                {"method": "POST", "path": "/v1/pem-ack", "status": 200, "body": "ok-certs"},
            ],
        },
        {
            "id": "w33-py-pem-cli-b",
            "family": "w33-py-pem-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "full"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "CERTS_ONLY": "0"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/pem-bundle", "query": {"bundle": "full"}, "status": 200, "body": _SAMPLE_CERT_B},
                {"method": "POST", "path": "/v1/pem-ack", "status": 200, "body": "ok-all"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-pem-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI stdin PEM splitter writing canonical normalized blocks
    main_cli2 = r'''import os
import sys
from pathlib import Path
from pem import parse

tag = os.getenv("BUNDLE_TAG", "default")
objs = parse(sys.stdin.read())
Path("out").mkdir(parents=True, exist_ok=True)
summary = [f"{tag}:{i}:{type(o).__name__}:{o.sha1_hexdigest[:12]}" for i, o in enumerate(objs)]
Path("out/blocks.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
os.unlink("tmp/pem.flag")
print(f"PEM_SPLIT tag={tag} count={len(summary)}")
'''
    files2 = {**vendor_files, "main.py": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-py-pem-split-a",
            "family": "w33-py-pem-split",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": _SAMPLE_CERT_A + _SAMPLE_KEY_A,
            "initialWorld": {"env": {"BUNDLE_TAG": "v1"}, "fs": {"tmp/pem.flag": "1"}},
        },
        {
            "id": "w33-py-pem-split-b",
            "family": "w33-py-pem-split",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": _SAMPLE_CERT_B,
            "initialWorld": {"env": {"BUNDLE_TAG": "v2"}, "fs": {"tmp/pem.flag": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-pem-split",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''from pathlib import Path
from pem import parse_file

def fingerprint_pem(in_path, out_path):
    objs = parse_file(in_path)
    items = [{"type": type(o).__name__, "sha1": o.sha1_hexdigest} for o in objs]
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(f"{x['type']}={x['sha1']}" for x in items) + "\n", encoding="utf-8")
    return {"count": len(items), "types": [x["type"] for x in items]}
'''
    files3 = {**vendor_files, "main.py": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-py-pem-fn-a",
            "family": "w33-py-pem-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "fingerprint_pem",
            "files": files3,
            "args": ["in/a.pem", "out/fp.txt"],
            "initialWorld": {"fs": {"in/a.pem": _SAMPLE_CERT_A}},
        },
        {
            "id": "w33-py-pem-fn-b",
            "family": "w33-py-pem-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "fingerprint_pem",
            "files": files3,
            "args": ["in/a.pem", "out/fp.txt"],
            "initialWorld": {"fs": {"in/a.pem": _SAMPLE_CERT_A + _SAMPLE_KEY_A}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-pem-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. keis/base58 (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_base58() -> list[dict[str, Any]]:
    repo = "keis/base58"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {"base58/__init__.py": "base58/__init__.py"},
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import os
import sys
import urllib.request
from pathlib import Path
import base58

base = os.getenv("API_BASE_URL")
use_check = os.getenv("USE_CHECK") == "1"
alpha_name = sys.argv[1] if len(sys.argv) > 1 else "bitcoin"
alphabet = base58.XRP_ALPHABET if alpha_name == "xrp" else base58.BITCOIN_ALPHABET

prefix = Path("data/prefix.txt").read_text(encoding="utf-8").strip()
remote = urllib.request.urlopen(f"{base}/v1/msg?alpha={alpha_name}").read().decode("utf-8").strip()
raw = f"{prefix}:{remote}".encode("utf-8")

if use_check:
    enc = base58.b58encode_check(raw, alphabet=alphabet).decode("ascii")
    dec = base58.b58decode_check(enc, alphabet=alphabet).decode("utf-8")
else:
    enc = base58.b58encode(raw, alphabet=alphabet).decode("ascii")
    dec = base58.b58decode(enc, alphabet=alphabet).decode("utf-8")

assert dec == f"{prefix}:{remote}"
Path("out").mkdir(parents=True, exist_ok=True)
Path("out/encoded.b58").write_text(enc + "\n", encoding="utf-8")
req = urllib.request.Request(f"{base}/v1/b58-ack", data=enc.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/b58.lock")
print(f"PY_B58 alpha={alpha_name} check={use_check} enc={enc} ack={ack}")
'''
    files1 = {**vendor_files, "main.py": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "USE_CHECK": "1"},
        "fs": {"data/prefix.txt": "py\n", "locks/b58.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-py-b58-cli-a",
            "family": "w33-py-b58-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "bitcoin"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/msg", "query": {"alpha": "bitcoin"}, "status": 200, "body": "wallet-9"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-btc"},
            ],
        },
        {
            "id": "w33-py-b58-cli-b",
            "family": "w33-py-b58-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "xrp"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "USE_CHECK": "0"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/msg", "query": {"alpha": "xrp"}, "status": 200, "body": "wallet-9"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-xrp"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-b58-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI b58decode_check checksum validation (valid vs corrupt -> exit 2)
    main_cli2 = r'''import os
import sys
from pathlib import Path
import base58

raw = Path("in/token.b58").read_text(encoding="utf-8").strip()
Path("out").mkdir(parents=True, exist_ok=True)
try:
    dec = base58.b58decode_check(raw).decode("utf-8")
    Path("out/status.txt").write_text(f"OK:{dec}\n", encoding="utf-8")
    os.unlink("in/token.lock")
    print(f"B58_CHECK ok=True val={dec}")
except ValueError as exc:
    Path("out/status.txt").write_text(f"ERR:{exc}\n", encoding="utf-8")
    os.unlink("in/token.lock")
    print("B58_CHECK ok=False")
    sys.exit(2)
'''
    files2 = {**vendor_files, "main.py": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-py-b58-chk-a",
            "family": "w33-py-b58-chk",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": {"fs": {"in/token.b58": "Artb5jnZd6rREuQosK\n", "in/token.lock": "1"}},
        },
        {
            "id": "w33-py-b58-chk-b",
            "family": "w33-py-b58-chk",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": {"fs": {"in/token.b58": "Artb5jnZd6rREuQosL\n", "in/token.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-b58-chk",
        features=["cli", "exit-code-branch", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''from pathlib import Path
import base58

def encode_ints(in_path, out_path):
    nums = [int(x.strip()) for x in Path(in_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    encs = [base58.b58encode_int(n).decode("ascii") for n in nums]
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(encs) + "\n", encoding="utf-8")
    return {"count": len(encs), "encoded": encs}
'''
    files3 = {**vendor_files, "main.py": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-py-b58-fn-a",
            "family": "w33-py-b58-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "encode_ints",
            "files": files3,
            "args": ["in/nums.txt", "out/encs.txt"],
            "initialWorld": {"fs": {"in/nums.txt": "58\n3364\n100000\n"}},
        },
        {
            "id": "w33-py-b58-fn-b",
            "family": "w33-py-b58-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "encode_ints",
            "files": files3,
            "args": ["in/nums.txt", "out/encs.txt"],
            "initialWorld": {"fs": {"in/nums.txt": "7\n512\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-b58-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. skorokithakis/shortuuid (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_shortuuid() -> list[dict[str, Any]]:
    repo = "skorokithakis/shortuuid"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {
            "shortuuid/__init__.py": "shortuuid/__init__.py",
            "shortuuid/main.py": "shortuuid/main.py",
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import os
import sys
import urllib.request
import uuid
from pathlib import Path
from shortuuid import ShortUUID

base = os.getenv("API_BASE_URL")
mode = sys.argv[1] if len(sys.argv) > 1 else "default"
su = ShortUUID(alphabet="0123456789abcdef") if mode == "hex" else ShortUUID()

local_name = Path("data/entity.txt").read_text(encoding="utf-8").strip()
remote_ns = urllib.request.urlopen(f"{base}/v1/ns?mode={mode}").read().decode("utf-8").strip()
sid = su.uuid(name=f"{remote_ns}/{local_name}")
decoded = str(su.decode(sid))

Path("out").mkdir(parents=True, exist_ok=True)
body = f"sid={sid}\nuuid={decoded}\n"
Path("out/shortid.txt").write_text(body, encoding="utf-8")
req = urllib.request.Request(f"{base}/v1/id-ack", data=sid.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/su.lock")
print(f"SU_OK mode={mode} sid={sid} uuid={decoded} ack={ack}")
'''
    files1 = {**vendor_files, "main.py": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/entity.txt": "user-42\n", "locks/su.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-py-su-cli-a",
            "family": "w33-py-su-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "default"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ns", "query": {"mode": "default"}, "status": 200, "body": "https://example.org"},
                {"method": "POST", "path": "/v1/id-ack", "status": 200, "body": "ok-def"},
            ],
        },
        {
            "id": "w33-py-su-cli-b",
            "family": "w33-py-su-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py", "hex"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ns", "query": {"mode": "hex"}, "status": 200, "body": "https://example.org"},
                {"method": "POST", "path": "/v1/id-ack", "status": 200, "body": "ok-hex"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-su-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI batch UUID encode/decode from stdin
    main_cli2 = r'''import os
import sys
import uuid
from pathlib import Path
from shortuuid import ShortUUID

pad = int(os.getenv("PAD_LEN", "22"))
su = ShortUUID()
lines = [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
out = [su.encode(uuid.UUID(u), pad_length=pad) for u in lines]
Path("out").mkdir(parents=True, exist_ok=True)
Path("out/encoded.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
os.unlink("tmp/su.flag")
print(f"SU_BATCH pad={pad} count={len(out)} first={out[0]}")
'''
    files2 = {**vendor_files, "main.py": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-py-su-batch-a",
            "family": "w33-py-su-batch",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": "00000000-0000-0000-0000-000000000001\n12345678-1234-5678-1234-567812345678\n",
            "initialWorld": {"env": {"PAD_LEN": "22"}, "fs": {"tmp/su.flag": "1"}},
        },
        {
            "id": "w33-py-su-batch-b",
            "family": "w33-py-su-batch",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files2,
            "argv": ["python3", "main.py"],
            "stdin": "00000000-0000-0000-0000-000000000001\n12345678-1234-5678-1234-567812345678\n",
            "initialWorld": {"env": {"PAD_LEN": "26"}, "fs": {"tmp/su.flag": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-su-batch",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''import uuid
from pathlib import Path
from shortuuid import ShortUUID

def convert_uuid(in_path, out_path, decode_mode):
    su = ShortUUID()
    raw = Path(in_path).read_text(encoding="utf-8").strip()
    res = str(su.decode(raw)) if decode_mode else su.encode(uuid.UUID(raw))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(res + "\n", encoding="utf-8")
    return {"decode": decode_mode, "value": res}
'''
    files3 = {**vendor_files, "main.py": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-py-su-fn-a",
            "family": "w33-py-su-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "convert_uuid",
            "files": files3,
            "args": ["in/u.txt", "out/u.txt", False],
            "initialWorld": {"fs": {"in/u.txt": "12345678-1234-5678-1234-567812345678\n"}},
        },
        {
            "id": "w33-py-su-fn-b",
            "family": "w33-py-su-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "convert_uuid",
            "files": files3,
            "args": ["in/u.txt", "out/u.txt", True],
            "initialWorld": {"fs": {"in/u.txt": "3b9zM33a44n43a44n43a44\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-su-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. mdomke/python-ulid (Train, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_python_ulid() -> list[dict[str, Any]]:
    repo = "mdomke/python-ulid"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {
            "ulid/__init__.py": "ulid/__init__.py",
            "ulid/base32.py": "ulid/base32.py",
            "ulid/constants.py": "ulid/constants.py",
        },
    )
    vendor_files["ulid/_version.py"] = '__version__ = "3.0.0"\n'
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import os
import urllib.request
from pathlib import Path
from ulid import ULID

base = os.getenv("API_BASE_URL")
fmt = os.getenv("OUT_FMT", "hex")
local_ids = [ULID.from_str(l.strip()) for l in Path("data/ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
remote_raw = urllib.request.urlopen(f"{base}/v1/ulid?fmt={fmt}").read().decode("utf-8").strip()
local_ids.append(ULID.from_str(remote_raw))
local_ids.sort()

lines = [f"{u.hex if fmt == 'hex' else str(u.to_uuid())}|{u.milliseconds}" for u in local_ids]
Path("out").mkdir(parents=True, exist_ok=True)
body = "\n".join(lines) + "\n"
Path("out/ulids.txt").write_text(body, encoding="utf-8")
req = urllib.request.Request(f"{base}/v1/ulid-ack", data=body.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/ulid.lock")
print(f"PY_ULID fmt={fmt} count={len(lines)} first_ms={local_ids[0].milliseconds} ack={ack}")
'''
    files1 = {**vendor_files, "main.py": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "OUT_FMT": "hex"},
        "fs": {"data/ids.txt": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n01BX5ZZKBKACTAV9WEVGEMMVRZ\n", "locks/ulid.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-py-ulid-cli-a",
            "family": "w33-py-ulid-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ulid", "query": {"fmt": "hex"}, "status": 200, "body": "01AN4Z07BY79KA1307SR9X4MV3"},
                {"method": "POST", "path": "/v1/ulid-ack", "status": 200, "body": "ok-hex"},
            ],
        },
        {
            "id": "w33-py-ulid-cli-b",
            "family": "w33-py-ulid-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files1,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "OUT_FMT": "uuid"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ulid", "query": {"fmt": "uuid"}, "status": 200, "body": "01D39ZY06FGSCTVN4T2V9PKHFZ"},
                {"method": "POST", "path": "/v1/ulid-ack", "status": 200, "body": "ok-uuid"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-ulid-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Function mode
    main_fn = r'''from pathlib import Path
from ulid import ULID

def inspect_ulid(in_path, out_path):
    u = ULID.from_str(Path(in_path).read_text(encoding="utf-8").strip())
    info = {"str": str(u), "ms": u.milliseconds, "uuid": str(u.to_uuid())}
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{info['str']},{info['ms']},{info['uuid']}\n", encoding="utf-8")
    return info
'''
    files2 = {**vendor_files, "main.py": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-py-ulid-fn-a",
            "family": "w33-py-ulid-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "inspect_ulid",
            "files": files2,
            "args": ["in/u.txt", "out/info.csv"],
            "initialWorld": {"fs": {"in/u.txt": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n"}},
        },
        {
            "id": "w33-py-ulid-fn-b",
            "family": "w33-py-ulid-fn",
            "language": "py",
            "executionKind": "function",
            "entryFile": "main.py",
            "entry": "inspect_ulid",
            "files": files2,
            "args": ["in/u.txt", "out/info.csv"],
            "initialWorld": {"fs": {"in/u.txt": "01BX5ZZKBKACTAV9WEVGEMMVRZ\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-py-ulid-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. bastikr/boolean.py (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_boolean_py() -> list[dict[str, Any]]:
    repo = "bastikr/boolean.py"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {
            "boolean/__init__.py": "boolean/__init__.py",
            "boolean/boolean.py": "boolean/boolean.py",
        },
    )
    main_cli = r'''import os
import urllib.request
from pathlib import Path
import boolean

base = os.getenv("API_BASE_URL")
form = os.getenv("NORMAL_FORM", "dnf")
alg = boolean.BooleanAlgebra()

local_expr = Path("data/rule.bool").read_text(encoding="utf-8").strip()
remote_expr = urllib.request.urlopen(f"{base}/v1/rule?form={form}").read().decode("utf-8").strip()
combined = alg.parse(f"({local_expr}) & ({remote_expr})", simplify=True)
norm = alg.cnf(combined) if form == "cnf" else alg.dnf(combined)
out_str = str(norm.simplify())

Path("out").mkdir(parents=True, exist_ok=True)
Path("out/rule.norm").write_text(out_str + "\n", encoding="utf-8")
req = urllib.request.Request(f"{base}/v1/rule-ack", data=out_str.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/bool.lock")
print(f"BOOL_OK form={form} expr={out_str} ack={ack}")
'''
    files = {**vendor_files, "main.py": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local", "NORMAL_FORM": "dnf"},
        "fs": {"data/rule.bool": "(a | b) & (a | ~b)\n", "locks/bool.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-py-bool-cli-a",
            "family": "w33-py-bool-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/rule", "query": {"form": "dnf"}, "status": 200, "body": "c | d"},
                {"method": "POST", "path": "/v1/rule-ack", "status": 200, "body": "ok-dnf"},
            ],
        },
        {
            "id": "w33-py-bool-cli-b",
            "family": "w33-py-bool-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": {**iw, "env": {"API_BASE_URL": "http://api.local", "NORMAL_FORM": "cnf"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/rule", "query": {"form": "cnf"}, "status": 200, "body": "c | d"},
                {"method": "POST", "path": "/v1/rule-ack", "status": 200, "body": "ok-cnf"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-py-bool-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


# ---------------------------------------------------------------------------
# 6. ActiveState/appdirs (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_appdirs() -> list[dict[str, Any]]:
    repo = "ActiveState/appdirs"
    vendor_files, meta, oss_files = read_repo_files(
        "py",
        repo,
        {"appdirs.py": "appdirs.py"},
    )
    main_cli = r'''import os
import urllib.request
from pathlib import Path
import appdirs

base = os.getenv("API_BASE_URL")
app_name = Path("data/app.txt").read_text(encoding="utf-8").strip()
version = urllib.request.urlopen(f"{base}/v1/app-ver").read().decode("utf-8").strip()

ad = appdirs.AppDirs(app_name, version=version)
lines = [
    f"config={ad.user_config_dir}",
    f"cache={ad.user_cache_dir}",
    f"data={ad.user_data_dir}",
    f"log={ad.user_log_dir}",
]
body = "\n".join(lines) + "\n"
Path("out").mkdir(parents=True, exist_ok=True)
Path("out/dirs.txt").write_text(body, encoding="utf-8")
req = urllib.request.Request(f"{base}/v1/dirs-ack", data=body.encode("utf-8"), method="POST", headers={"Content-Type": "text/plain"})
ack = urllib.request.urlopen(req).read().decode("utf-8").strip()
os.unlink("locks/appdirs.lock")
print(f"APPDIRS_OK app={app_name} ver={version} cfg={ad.user_config_dir} ack={ack}")
'''
    files = {**vendor_files, "main.py": main_cli}
    iw = {
        "env": {
            "API_BASE_URL": "http://api.local",
            "XDG_CONFIG_HOME": "/srv/cfg",
            "XDG_CACHE_HOME": "/srv/cache",
            "XDG_DATA_HOME": "/srv/data",
        },
        "fs": {"data/app.txt": "orion\n", "locks/appdirs.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-py-appdirs-cli-a",
            "family": "w33-py-appdirs-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/app-ver", "status": 200, "body": "1.0"},
                {"method": "POST", "path": "/v1/dirs-ack", "status": 200, "body": "ok-1"},
            ],
        },
        {
            "id": "w33-py-appdirs-cli-b",
            "family": "w33-py-appdirs-cli",
            "language": "py",
            "executionKind": "cli",
            "entryFile": "main.py",
            "files": files,
            "argv": ["python3", "main.py"],
            "stdin": "",
            "initialWorld": {
                **iw,
                "env": {
                    "API_BASE_URL": "http://api.local",
                    "XDG_CONFIG_HOME": "/opt/cfg",
                    "XDG_CACHE_HOME": "/opt/cache",
                    "XDG_DATA_HOME": "/opt/data",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/app-ver", "status": 200, "body": "2.4"},
                {"method": "POST", "path": "/v1/dirs-ack", "status": 200, "body": "ok-2"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-py-appdirs-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_py_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_pem())
    train.extend(_build_base58())
    train.extend(_build_shortuuid())
    train.extend(_build_python_ulid())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_boolean_py())
    ev.extend(_build_appdirs())
    return train, ev
