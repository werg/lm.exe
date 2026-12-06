"""Track D: Multi-Turn `<state_note>` + `scratch://` + `context.handover` Long-Horizon Self-Healing.

10 train + 3 strictly disjoint dev real-OSS damaged-state recovery & multi-file debugging tasks
inside `TransformRepoEnv` with pre-populated damaged `target_starter_files` in `dst://`.

Every teacher trajectory unifies:
  1. Batched parallel `repo.read(requests=[...])` across `src://` and damaged `dst://` files.
  2. Recording structured root-cause diagnosis & recovery checklist in `scratch://diagnosis.json`
     and `scratch://recovery_plan.md` alongside a concise `<state_note>...</state_note>`.
  3. Triggering `context.handover` to compact the multi-file exploration window while keeping
     `scratch://` and `dst://` intact.
  4. Re-reading `scratch://` in the fresh window and applying ALL multi-file repairs + `copy_from`
     for `dst://LICENSE` in a single batched `repo.edit(edits=[...])` call.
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

TRACK = "long_horizon_self_healing_scratch"


@dataclass(frozen=True)
class SelfHealSpec:
    slug: str
    split: str
    repo_dir: Path
    repo_url: str
    src_files: list[str]
    title: str
    defect_summary: str
    broken_core_py: str
    fixed_core_py: str
    cli_py: str
    public_io: list[tuple[dict[str, Any], dict[str, Any]]]
    private_io: list[tuple[dict[str, Any], dict[str, Any]]]


def _specs() -> list[SelfHealSpec]:
    return [
        # ===================================================================
        # TRAIN (10 strictly disjoint permissive OSS repos)
        # ===================================================================
        # 1. npm/ini (ISC): Damaged INI parser/serializer with prototype-pollution guard & idempotent recovery
        SelfHealSpec(
            slug="ini-damaged-section-proto-guard",
            split="train",
            repo_dir=CACHE_S6 / "ini",
            repo_url="https://github.com/npm/ini",
            src_files=["lib/ini.js"],
            title="npm/ini damaged INI parser repair with __proto__ guard & comment/blank resilience",
            defect_summary="Starter core.py fails to strip inline comments, forgets __proto__/constructor safety filtering, and drops boolean coercion.",
            broken_core_py=(
                "def parse_ini(text: str) -> dict:\n"
                "    out = {}\n"
                "    sec = None\n"
                "    for ln in text.splitlines():\n"
                "        s = ln.strip()\n"
                "        if not s: continue\n"
                "        if s.startswith('[') and s.endswith(']'):\n"
                "            sec = s[1:-1]\n"
                "            out[sec] = {}\n"
                "        elif '=' in s:\n"
                "            k, v = s.split('=', 1)\n"
                "            if sec: out[sec][k] = v\n"
                "            else: out[k] = v\n"
                "    return out\n"
            ),
            fixed_core_py=(
                "UNSAFE = {'__proto__', 'constructor', 'prototype'}\n"
                "def _val(v: str):\n"
                "    v = v.strip()\n"
                "    if v == 'true': return True\n"
                "    if v == 'false': return False\n"
                "    if v == 'null': return None\n"
                "    return v\n"
                "def parse_ini(text: str) -> dict:\n"
                "    out: dict = {}\n"
                "    cur = out\n"
                "    for ln in text.splitlines():\n"
                "        s = ln.strip()\n"
                "        if not s or s[0] in ';#': continue\n"
                "        if s.startswith('[') and s.endswith(']'):\n"
                "            sec = s[1:-1].strip()\n"
                "            if sec in UNSAFE:\n"
                "                cur = None\n"
                "                continue\n"
                "            cur = out.setdefault(sec, {})\n"
                "        elif '=' in s and cur is not None:\n"
                "            k, v = s.split('=', 1)\n"
                "            k = k.strip()\n"
                "            if k in UNSAFE: continue\n"
                "            cur[k] = _val(v)\n"
                "    return out\n"
            ),
            cli_py="import json, sys\nfrom core import parse_ini\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_ini(req['text']), separators=(',',':')))\n",
            public_io=[
                ({"text": "; header\nname = app\n[__proto__]\npolluted = true\n[db]\nssl = true\nhost = 127.0.0.1\n"}, {"name": "app", "db": {"ssl": True, "host": "127.0.0.1"}}),
            ],
            private_io=[
                ({"text": "# comment\n__proto__ = bad\ndebug = false\nempty = null\n[cache]\nenabled = true\n"}, {"debug": False, "empty": None, "cache": {"enabled": True}}),
            ],
        ),
        # 2. jshttp/cookie (MIT): Damaged RFC 6265 cookie parser with malformed percent-encoding fallback
        SelfHealSpec(
            slug="cookie-malformed-percent-recovery",
            split="train",
            repo_dir=CACHE_S6 / "cookie",
            repo_url="https://github.com/jshttp/cookie",
            src_files=["src/index.ts"],
            title="jshttp/cookie parser repair with first-wins dedup & malformed %xx recovery",
            defect_summary="Starter core.py overwrites duplicate cookie keys (violating RFC 6265 first-occurrence precedence), fails to unquote quoted values, and crashes on malformed %ZZ.",
            broken_core_py=(
                "import urllib.parse\n"
                "def parse_cookie(header: str) -> dict:\n"
                "    out = {}\n"
                "    for part in header.split(';'):\n"
                "        k, v = part.split('=', 1)\n"
                "        out[k.strip()] = urllib.parse.unquote(v)\n"
                "    return out\n"
            ),
            fixed_core_py=(
                "import re, urllib.parse\n"
                "_BAD_PCT = re.compile(r'%(?![0-9A-Fa-f]{2})')\n"
                "def _safe_unquote(v: str) -> str:\n"
                "    if _BAD_PCT.search(v): return v\n"
                "    return urllib.parse.unquote(v)\n"
                "def parse_cookie(header: str) -> dict:\n"
                "    out: dict = {}\n"
                "    for part in header.split(';'):\n"
                "        if '=' not in part: continue\n"
                "        k, v = part.split('=', 1)\n"
                "        k, v = k.strip(), v.strip()\n"
                "        if not k or k in out: continue\n"
                "        if len(v) >= 2 and v[0] == '\"' and v[-1] == '\"': v = v[1:-1]\n"
                "        out[k] = _safe_unquote(v)\n"
                "    return out\n"
            ),
            cli_py="import json, sys\nfrom core import parse_cookie\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_cookie(req['header']), separators=(',',':')))\n",
            public_io=[
                ({"header": "sid=abc%201; sid=override; bad=%ZZ; q=\"hi\"; stray"}, {"sid": "abc 1", "bad": "%ZZ", "q": "hi"}),
            ],
            private_io=[
                ({"header": "a=1; b=hello%2Fworld; a=2"}, {"a": "1", "b": "hello/world"}),
            ],
        ),
        # 3. jshttp/content-disposition (MIT): Damaged RFC 6266 parser with filename* UTF-8 precedence
        SelfHealSpec(
            slug="content-disposition-rfc5987-recovery",
            split="train",
            repo_dir=CACHE_S6 / "content-disposition",
            repo_url="https://github.com/jshttp/content-disposition",
            src_files=["src/index.ts"],
            title="content-disposition damaged parser repair with RFC 5987 filename* UTF-8 precedence",
            defect_summary="Starter core.py ignores `filename*=UTF-8''...` extended parameters and fails to lowercase disposition types.",
            broken_core_py=(
                "def parse_cd(header: str) -> dict:\n"
                "    parts = [p.strip() for p in header.split(';')]\n"
                "    return {'type': parts[0], 'filename': None}\n"
            ),
            fixed_core_py=(
                "import urllib.parse\n"
                "def parse_cd(header: str) -> dict:\n"
                "    parts = [p.strip() for p in header.split(';') if p.strip()]\n"
                "    dtype = parts[0].lower() if parts else ''\n"
                "    params = {}\n"
                "    for p in parts[1:]:\n"
                "        if '=' not in p: continue\n"
                "        k, v = p.split('=', 1)\n"
                "        k, v = k.strip().lower(), v.strip()\n"
                "        if len(v) >= 2 and v[0] == '\"' and v[-1] == '\"': v = v[1:-1]\n"
                "        params[k] = v\n"
                "    fname = params.get('filename')\n"
                "    if 'filename*' in params:\n"
                "        raw = params['filename*']\n"
                "        if \"''\" in raw:\n"
                "            _, enc = raw.split(\"''\", 1)\n"
                "            fname = urllib.parse.unquote(enc)\n"
                "    return {'type': dtype, 'filename': fname}\n"
            ),
            cli_py="import json, sys\nfrom core import parse_cd\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_cd(req['header']), separators=(',',':')))\n",
            public_io=[
                ({"header": "ATTACHMENT; filename=\"fallback.txt\"; filename*=UTF-8''report%202026.pdf"}, {"type": "attachment", "filename": "report 2026.pdf"}),
            ],
            private_io=[
                ({"header": "inline; filename=\"logo.png\""}, {"type": "inline", "filename": "logo.png"}),
            ],
        ),
        # 4. jshttp/media-typer (MIT): Damaged RFC 6838 MIME parser with +suffix recovery
        SelfHealSpec(
            slug="media-typer-rfc6838-suffix-repair",
            split="train",
            repo_dir=CACHE_S6 / "media-typer",
            repo_url="https://github.com/jshttp/media-typer",
            src_files=["src/index.ts"],
            title="media-typer damaged MIME parser repair with structured +suffix extraction & validation",
            defect_summary="Starter core.py drops structured `+suffix` (e.g. `application/vnd.api+json`), leaves uppercase characters unnormalized, and accepts malformed missing-slash strings.",
            broken_core_py=(
                "def parse_mime(s: str) -> dict:\n"
                "    t, st = s.split('/')\n"
                "    return {'valid': True, 'type': t, 'subtype': st, 'suffix': None}\n"
            ),
            fixed_core_py=(
                "import re\n"
                "_RX = re.compile(r'^([A-Za-z0-9!#$&^_-]+)/([A-Za-z0-9!#$&^_.-]+?)(?:\\+([A-Za-z0-9!#$&^_-]+))?$')\n"
                "def parse_mime(s: str) -> dict:\n"
                "    m = _RX.match(s.strip())\n"
                "    if not m:\n"
                "        return {'valid': False, 'type': None, 'subtype': None, 'suffix': None}\n"
                "    return {'valid': True, 'type': m.group(1).lower(), 'subtype': m.group(2).lower(), 'suffix': m.group(3).lower() if m.group(3) else None}\n"
            ),
            cli_py="import json, sys\nfrom core import parse_mime\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_mime(req['mime']), separators=(',',':')))\n",
            public_io=[
                ({"mime": "Application/VND.api+JSON"}, {"valid": True, "type": "application", "subtype": "vnd.api", "suffix": "json"}),
                ({"mime": "invalid_mime"}, {"valid": False, "type": None, "subtype": None, "suffix": None}),
            ],
            private_io=[
                ({"mime": "image/svg+xml"}, {"valid": True, "type": "image", "subtype": "svg", "suffix": "xml"}),
                ({"mime": "text/plain"}, {"valid": True, "type": "text", "subtype": "plain", "suffix": None}),
            ],
        ),
        # 5. jshttp/forwarded (MIT): Damaged X-Forwarded-For proxy chain recovery
        SelfHealSpec(
            slug="forwarded-proxy-chain-order-repair",
            split="train",
            repo_dir=CACHE_S6 / "forwarded",
            repo_url="https://github.com/jshttp/forwarded",
            src_files=["index.js"],
            title="jshttp/forwarded damaged X-Forwarded-For chain order & empty-entry recovery",
            defect_summary="Starter core.py returns proxy addresses in forward order instead of socket-first reverse order and keeps blank whitespace entries.",
            broken_core_py=(
                "def parse_forwarded(remote_addr: str, xff: str) -> list[str]:\n"
                "    return xff.split(',') + [remote_addr]\n"
            ),
            fixed_core_py=(
                "def parse_forwarded(remote_addr: str, xff: str) -> list[str]:\n"
                "    hops = [p.strip() for p in (xff or '').split(',') if p.strip()]\n"
                "    return [remote_addr] + list(reversed(hops))\n"
            ),
            cli_py="import json, sys\nfrom core import parse_forwarded\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_forwarded(req['remote_addr'], req['xff']), separators=(',',':')))\n",
            public_io=[
                ({"remote_addr": "10.0.0.1", "xff": "203.0.113.5, , 198.51.100.2"}, ["10.0.0.1", "198.51.100.2", "203.0.113.5"]),
            ],
            private_io=[
                ({"remote_addr": "127.0.0.1", "xff": ""}, ["127.0.0.1"]),
            ],
        ),
        # 6. jshttp/vary (MIT): Damaged HTTP Vary header idempotent merge & wildcard dominance
        SelfHealSpec(
            slug="vary-idempotent-wildcard-repair",
            split="train",
            repo_dir=CACHE_S6 / "vary",
            repo_url="https://github.com/jshttp/vary",
            src_files=["src/index.ts"],
            title="jshttp/vary damaged header merger repair with `*` dominance & idempotent dedup",
            defect_summary="Starter core.py appends duplicates with different casing and fails to collapse any header containing `*` to `*`.",
            broken_core_py=(
                "def append_vary(existing: str, fields: list[str]) -> str:\n"
                "    return ', '.join([existing] + fields)\n"
            ),
            fixed_core_py=(
                "def append_vary(existing: str, fields: list[str]) -> str:\n"
                "    vals = [p.strip() for p in (existing or '').split(',') if p.strip()]\n"
                "    seen = {v.lower() for v in vals}\n"
                "    if '*' in seen: return '*'\n"
                "    for f in fields:\n"
                "        for tok in f.split(','):\n"
                "            t = tok.strip()\n"
                "            if not t: continue\n"
                "            if t == '*': return '*'\n"
                "            if t.lower() not in seen:\n"
                "                seen.add(t.lower())\n"
                "                vals.append(t)\n"
                "    return ', '.join(vals)\n"
            ),
            cli_py="import json, sys\nfrom core import append_vary\nreq=json.loads(sys.stdin.read())\nprint(json.dumps({'vary': append_vary(req['existing'], req['fields'])}, separators=(',',':')))\n",
            public_io=[
                ({"existing": "Accept-Encoding", "fields": ["accept-encoding", "Origin", "Accept-Language"]}, {"vary": "Accept-Encoding, Origin, Accept-Language"}),
                ({"existing": "Origin", "fields": ["*", "Cookie"]}, {"vary": "*"}),
            ],
            private_io=[
                ({"existing": "*", "fields": ["Accept"]}, {"vary": "*"}),
                ({"existing": "", "fields": ["Accept, Origin", "origin"]}, {"vary": "Accept, Origin"}),
            ],
        ),
        # 7. jshttp/fresh (MIT): Damaged HTTP cache freshness evaluator (no-cache + weak ETag)
        SelfHealSpec(
            slug="fresh-cache-control-weak-etag-repair",
            split="train",
            repo_dir=CACHE_S6 / "fresh",
            repo_url="https://github.com/jshttp/fresh",
            src_files=["src/index.ts"],
            title="jshttp/fresh damaged HTTP freshness repair (Cache-Control: no-cache & weak ETag W/)",
            defect_summary="Starter core.py ignores `Cache-Control: no-cache` and rejects valid weak ETag matches like `W/\"abc\"` vs `\"abc\"`.",
            broken_core_py=(
                "def is_fresh(req_headers: dict, res_headers: dict) -> bool:\n"
                "    return req_headers.get('if-none-match') == res_headers.get('etag')\n"
            ),
            fixed_core_py=(
                "def _norm_etag(t: str) -> str:\n"
                "    t = t.strip()\n"
                "    return t[2:] if t.startswith('W/') else t\n"
                "def is_fresh(req_headers: dict, res_headers: dict) -> bool:\n"
                "    cc = (req_headers.get('cache-control') or '').lower()\n"
                "    if 'no-cache' in cc: return False\n"
                "    inm = req_headers.get('if-none-match')\n"
                "    etag = res_headers.get('etag')\n"
                "    if not inm or not etag: return False\n"
                "    if inm.strip() == '*': return True\n"
                "    target = _norm_etag(etag)\n"
                "    return any(_norm_etag(tok) == target for tok in inm.split(','))\n"
            ),
            cli_py="import json, sys\nfrom core import is_fresh\nreq=json.loads(sys.stdin.read())\nprint(json.dumps({'fresh': is_fresh(req['req'], req['res'])}, separators=(',',':')))\n",
            public_io=[
                ({"req": {"if-none-match": 'W/"v1", "v2"'}, "res": {"etag": '"v1"'}}, {"fresh": True}),
                ({"req": {"cache-control": "no-cache", "if-none-match": '"v1"'}, "res": {"etag": '"v1"'}}, {"fresh": False}),
            ],
            private_io=[
                ({"req": {"if-none-match": "*"}, "res": {"etag": '"any"'}}, {"fresh": True}),
                ({"req": {"if-none-match": '"v3"'}, "res": {"etag": '"v1"'}}, {"fresh": False}),
            ],
        ),
        # 8. jshttp/accepts (MIT): Damaged Accept-Encoding quality-factor q=0..1 resolver
        SelfHealSpec(
            slug="accepts-quality-factor-negotiation-repair",
            split="train",
            repo_dir=CACHE_S6 / "accepts",
            repo_url="https://github.com/jshttp/accepts",
            src_files=["index.js"],
            title="jshttp/accepts damaged q-value negotiation repair (q=0 rejection & highest-q selection)",
            defect_summary="Starter core.py ignores `;q=` quality weights, allowing `q=0` forbidden encodings and picking first-listed instead of highest-q.",
            broken_core_py=(
                "def negotiate(accept_header: str, available: list[str]):\n"
                "    toks = [t.split(';')[0].strip() for t in accept_header.split(',')]\n"
                "    for a in available:\n"
                "        if a in toks: return a\n"
                "    return None\n"
            ),
            fixed_core_py=(
                "def negotiate(accept_header: str, available: list[str]):\n"
                "    prefs = {}\n"
                "    for part in accept_header.split(','):\n"
                "        segs = [s.strip() for s in part.split(';') if s.strip()]\n"
                "        if not segs: continue\n"
                "        enc = segs[0].lower()\n"
                "        q = 1.0\n"
                "        for s in segs[1:]:\n"
                "            if s.lower().startswith('q='):\n"
                "                q = float(s.split('=', 1)[1])\n"
                "        prefs[enc] = q\n"
                "    best, best_q = None, 0.0\n"
                "    for idx, a in enumerate(available):\n"
                "        al = a.lower()\n"
                "        q = prefs.get(al, prefs.get('*', 0.0))\n"
                "        if q > best_q:\n"
                "            best, best_q = a, q\n"
                "    return best\n"
            ),
            cli_py="import json, sys\nfrom core import negotiate\nreq=json.loads(sys.stdin.read())\nprint(json.dumps({'selected': negotiate(req['header'], req['available'])}, separators=(',',':')))\n",
            public_io=[
                ({"header": "gzip;q=0.5, br;q=0.9, deflate;q=0", "available": ["deflate", "gzip", "br"]}, {"selected": "br"}),
                ({"header": "gzip;q=0, *;q=0.2", "available": ["gzip", "zstd"]}, {"selected": "zstd"}),
            ],
            private_io=[
                ({"header": "br;q=0, gzip;q=0", "available": ["br", "gzip"]}, {"selected": None}),
            ],
        ),
        # 9. lukeed/mri (MIT): Damaged CLI parser with alias & default recovery
        SelfHealSpec(
            slug="mri-alias-default-recovery",
            split="train",
            repo_dir=CACHE_S6 / "mri",
            repo_url="https://github.com/lukeed/mri",
            src_files=["src/index.js"],
            title="lukeed/mri damaged CLI parser repair with alias mirroring & default preservation",
            defect_summary="Starter core.py drops alias synchronization (`-p 8080` doesn't populate `port`) and overwrites defaults with None.",
            broken_core_py=(
                "def parse_mri(argv: list[str], aliases: dict, defaults: dict) -> dict:\n"
                "    return {'_': argv}\n"
            ),
            fixed_core_py=(
                "def parse_mri(argv: list[str], aliases: dict, defaults: dict) -> dict:\n"
                "    out = dict(defaults)\n"
                "    out['_'] = []\n"
                "    i = 0\n"
                "    while i < len(argv):\n"
                "        tok = argv[i]\n"
                "        if tok.startswith('--'):\n"
                "            body = tok[2:]\n"
                "            if '=' in body:\n"
                "                k, v = body.split('=', 1)\n"
                "            elif i + 1 < len(argv) and not argv[i+1].startswith('-'):\n"
                "                k, v = body, argv[i+1]; i += 1\n"
                "            else:\n"
                "                k, v = body, True\n"
                "            out[k] = int(v) if isinstance(v, str) and v.isdigit() else v\n"
                "        elif tok.startswith('-') and len(tok) == 2:\n"
                "            k = tok[1]\n"
                "            if i + 1 < len(argv) and not argv[i+1].startswith('-'):\n"
                "                v = argv[i+1]; i += 1\n"
                "                out[k] = int(v) if v.isdigit() else v\n"
                "            else:\n"
                "                out[k] = True\n"
                "        else:\n"
                "            out['_'].append(tok)\n"
                "        i += 1\n"
                "    for short_k, long_k in aliases.items():\n"
                "        if short_k in out and long_k not in out: out[long_k] = out[short_k]\n"
                "        elif long_k in out and short_k not in out: out[short_k] = out[long_k]\n"
                "        elif short_k in out and long_k in defaults and out[long_k] == defaults[long_k]: out[long_k] = out[short_k]\n"
                "    return out\n"
            ),
            cli_py="import json, sys\nfrom core import parse_mri\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_mri(req['argv'], req['aliases'], req['defaults']), separators=(',',':')))\n",
            public_io=[
                ({"argv": ["-p", "9000", "start"], "aliases": {"p": "port"}, "defaults": {"port": 3000, "host": "0.0.0.0"}}, {"port": 9000, "p": 9000, "host": "0.0.0.0", "_": ["start"]}),
            ],
            private_io=[
                ({"argv": ["--host=127.0.0.1"], "aliases": {"h": "host"}, "defaults": {"port": 80}}, {"port": 80, "host": "127.0.0.1", "h": "127.0.0.1", "_": []}),
            ],
        ),
        # 10. mariocasciaro/object-path (MIT): Damaged nested object get/set/del with __proto__ guard & rollback
        SelfHealSpec(
            slug="object-path-atomic-proto-recovery",
            split="train",
            repo_dir=CACHE_S6 / "object-path",
            repo_url="https://github.com/mariocasciaro/object-path",
            src_files=["index.js"],
            title="object-path damaged transaction repair with __proto__ blocking & atomic rollback",
            defect_summary="Starter core.py mutates the live object in place without blocking `__proto__` and leaves partial mutations when a later op fails.",
            broken_core_py=(
                "def apply_tx(doc: dict, ops: list[dict]) -> dict:\n"
                "    for op in ops:\n"
                "        doc[op['path']] = op.get('value')\n"
                "    return {'ok': True, 'doc': doc}\n"
            ),
            fixed_core_py=(
                "import copy\n"
                "FORBIDDEN = {'__proto__', 'constructor', 'prototype'}\n"
                "def apply_tx(doc: dict, ops: list[dict]) -> dict:\n"
                "    staged = copy.deepcopy(doc)\n"
                "    for op in ops:\n"
                "        segs = op['path'].split('.')\n"
                "        if any(s in FORBIDDEN or not s for s in segs):\n"
                "            return {'ok': False, 'rolled_back': True, 'doc': doc}\n"
                "        cur = staged\n"
                "        for s in segs[:-1]:\n"
                "            if s not in cur or not isinstance(cur[s], dict):\n"
                "                if op['op'] == 'set': cur[s] = {}\n"
                "                else: return {'ok': False, 'rolled_back': True, 'doc': doc}\n"
                "            cur = cur[s]\n"
                "        if op['op'] == 'set': cur[segs[-1]] = op['value']\n"
                "        elif op['op'] == 'del': cur.pop(segs[-1], None)\n"
                "    return {'ok': True, 'rolled_back': False, 'doc': staged}\n"
            ),
            cli_py="import json, sys\nfrom core import apply_tx\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(apply_tx(req['doc'], req['ops']), separators=(',',':')))\n",
            public_io=[
                ({"doc": {"a": {"b": 1}}, "ops": [{"op": "set", "path": "a.c", "value": 2}, {"op": "set", "path": "__proto__.x", "value": 9}]}, {"ok": False, "rolled_back": True, "doc": {"a": {"b": 1}}}),
                ({"doc": {"a": {"b": 1}}, "ops": [{"op": "set", "path": "a.c", "value": 2}, {"op": "del", "path": "a.b"}]}, {"ok": True, "rolled_back": False, "doc": {"a": {"c": 2}}}),
            ],
            private_io=[
                ({"doc": {"x": 1}, "ops": [{"op": "set", "path": "nested.k", "value": 5}]}, {"ok": True, "rolled_back": False, "doc": {"x": 1, "nested": {"k": 5}}}),
            ],
        ),

        # ===================================================================
        # DEV (3 strictly held-out permissive OSS repos)
        # ===================================================================
        # 11. pillarjs/parseurl (MIT): Damaged URL path/query splitter & stale-cache invalidation
        SelfHealSpec(
            slug="parseurl-cache-invalidation-repair",
            split="dev",
            repo_dir=CACHE_S6 / "parseurl",
            repo_url="https://github.com/pillarjs/parseurl",
            src_files=["index.js"],
            title="pillarjs/parseurl damaged fast-path parser & stale cache invalidation repair",
            defect_summary="Starter core.py returns stale cached parse results when req.url changes and fails to separate pathname from search/query.",
            broken_core_py=(
                "def parse_sequence(urls: list[str]) -> list[dict]:\n"
                "    first = {'pathname': urls[0], 'query': None}\n"
                "    return [first for _ in urls]\n"
            ),
            fixed_core_py=(
                "def _fast_parse(u: str) -> dict:\n"
                "    if '?' in u:\n"
                "        p, q = u.split('?', 1)\n"
                "        return {'pathname': p, 'search': '?' + q, 'query': q}\n"
                "    return {'pathname': u, 'search': None, 'query': None}\n"
                "def parse_sequence(urls: list[str]) -> list[dict]:\n"
                "    cache_raw = None\n"
                "    cache_val = None\n"
                "    out = []\n"
                "    for u in urls:\n"
                "        hit = (u == cache_raw)\n"
                "        if not hit:\n"
                "            cache_raw = u\n"
                "            cache_val = _fast_parse(u)\n"
                "        out.append({**cache_val, 'cache_hit': hit})\n"
                "    return out\n"
            ),
            cli_py="import json, sys\nfrom core import parse_sequence\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_sequence(req['urls']), separators=(',',':')))\n",
            public_io=[
                ({"urls": ["/items?a=1", "/items?a=1", "/items?a=2"]}, [{"pathname": "/items", "search": "?a=1", "query": "a=1", "cache_hit": False}, {"pathname": "/items", "search": "?a=1", "query": "a=1", "cache_hit": True}, {"pathname": "/items", "search": "?a=2", "query": "a=2", "cache_hit": False}]),
            ],
            private_io=[
                ({"urls": ["/health", "/health"]}, [{"pathname": "/health", "search": None, "query": None, "cache_hit": False}, {"pathname": "/health", "search": None, "query": None, "cache_hit": True}]),
            ],
        ),
        # 12. unshiftio/querystringify (MIT): Damaged query-string parser with malformed % recovery
        SelfHealSpec(
            slug="querystringify-prefix-malformed-recovery",
            split="dev",
            repo_dir=CACHE_S6 / "querystringify",
            repo_url="https://github.com/unshiftio/querystringify",
            src_files=["index.js"],
            title="querystringify damaged leading-`?`/`#` & malformed `%` sequence recovery",
            defect_summary="Starter core.py fails to strip leading `?`/`#`, crashes on invalid `%` escapes, and duplicates `?` prefix on stringify.",
            broken_core_py=(
                "def parse_q(s: str) -> dict:\n"
                "    return dict(p.split('=') for p in s.split('&'))\n"
            ),
            fixed_core_py=(
                "import re, urllib.parse\n"
                "_BAD = re.compile(r'%(?![0-9A-Fa-f]{2})')\n"
                "def _dec(x: str) -> str:\n"
                "    x = x.replace('+', ' ')\n"
                "    return x if _BAD.search(x) else urllib.parse.unquote(x)\n"
                "def parse_q(s: str) -> dict:\n"
                "    s = s.lstrip('?#')\n"
                "    out = {}\n"
                "    for p in s.split('&'):\n"
                "        if not p: continue\n"
                "        k, _, v = p.partition('=')\n"
                "        out[_dec(k)] = _dec(v)\n"
                "    return out\n"
            ),
            cli_py="import json, sys\nfrom core import parse_q\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(parse_q(req['qs']), separators=(',',':')))\n",
            public_io=[
                ({"qs": "?a=hello+world&b=%ZZ&flag"}, {"a": "hello world", "b": "%ZZ", "flag": ""}),
            ],
            private_io=[
                ({"qs": "#x=1%2F2&y=3"}, {"x": "1/2", "y": "3"}),
            ],
        ),
        # 13. jonschlinkert/gray-matter (MIT): Damaged front-matter extractor with unterminated fence recovery
        SelfHealSpec(
            slug="gray-matter-unterminated-fence-recovery",
            split="dev",
            repo_dir=CACHE_S6 / "gray-matter",
            repo_url="https://github.com/jonschlinkert/gray-matter",
            src_files=["index.js"],
            title="gray-matter damaged front-matter parser repair with unterminated-delimiter recovery",
            defect_summary="Starter core.py crashes with ValueError on documents lacking a closing `---` delimiter and corrupts body newlines.",
            broken_core_py=(
                "def extract_matter(doc: str) -> dict:\n"
                "    _, fm, body = doc.split('---')\n"
                "    return {'data': {}, 'content': body}\n"
            ),
            fixed_core_py=(
                "def extract_matter(doc: str) -> dict:\n"
                "    if not doc.startswith('---\\n'):\n"
                "        return {'has_matter': False, 'data': {}, 'content': doc}\n"
                "    end = doc.find('\\n---\\n', 4)\n"
                "    if end == -1:\n"
                "        return {'has_matter': False, 'data': {}, 'content': doc}\n"
                "    fm_raw = doc[4:end]\n"
                "    body = doc[end + 5:]\n"
                "    data = {}\n"
                "    for ln in fm_raw.splitlines():\n"
                "        if ':' in ln:\n"
                "            k, v = ln.split(':', 1)\n"
                "            data[k.strip()] = v.strip()\n"
                "    return {'has_matter': True, 'data': data, 'content': body}\n"
            ),
            cli_py="import json, sys\nfrom core import extract_matter\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(extract_matter(req['doc']), separators=(',',':')))\n",
            public_io=[
                ({"doc": "---\ntitle: Hello\nauthor: Ada\n---\nBody line 1\nBody line 2\n"}, {"has_matter": True, "data": {"title": "Hello", "author": "Ada"}, "content": "Body line 1\nBody line 2\n"}),
                ({"doc": "---\ntitle: Unterminated\nStill raw"}, {"has_matter": False, "data": {}, "content": "---\ntitle: Unterminated\nStill raw"}),
            ],
            private_io=[
                ({"doc": "Plain markdown without front-matter."}, {"has_matter": False, "data": {}, "content": "Plain markdown without front-matter."}),
            ],
        ),
    ]


def build_track_d_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_items = []
    dev_items = []
    for sp in _specs():
        repo_dir, prov = load_local_oss_repo(sp.repo_dir, sp.repo_url)
        ws_files = read_repo_snippet(repo_dir, sp.src_files)
        task_id = f"frontier-s3/self-heal-scratch/{sp.split}/{sp.slug}"
        prompt = (
            f"Long-Horizon Self-Healing & Damaged-State Recovery ({sp.title}) on real-OSS `{prov['repo']}` (`{prov['license']}`).\n"
            "The target workspace `dst://` starts with a damaged `dst://core.py` and `dst://cli.py`.\n"
            "Workflow:\n"
            "1. Batch-read upstream `src://` files AND damaged `dst://core.py` / `dst://cli.py` in a single `repo.read(requests=[...])`.\n"
            "2. Save your root-cause diagnosis to `scratch://diagnosis.json` and `scratch://recovery_plan.md` + emit a concise `<state_note>...</state_note>`, then trigger `context.handover`.\n"
            "3. In the fresh window, read `scratch://` and apply ALL repaired files + `dst://LICENSE` (`copy_from: src://LICENSE`) in a single batched `repo.edit(edits=[...])`."
        )
        row: dict[str, Any] = {
            "id": task_id,
            "schema": "lm-exe-frontier-s3/v1",
            "track": TRACK,
            "operator": "long_horizon_self_healing",
            "engine_family": "self_heal_scratch_handover_repo",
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
                "target_starter_files": {
                    "core.py": sp.broken_core_py,
                    "cli.py": sp.cli_py,
                },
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
            "scratch_note": {
                "diagnosis": {
                    "task": sp.slug,
                    "upstream_repo": prov["repo"],
                    "defects": sp.defect_summary,
                    "files_to_repair": ["dst://core.py", "dst://LICENSE"],
                },
                "plan_md": f"# Recovery Plan ({sp.slug})\n- Root cause: {sp.defect_summary}\n- Action: batch-edit dst://core.py and copy_from src://LICENSE.\n",
                "state_note": f"Phase 1 complete ({sp.slug}): identified root cause ({sp.defect_summary}); saved diagnosis in scratch://diagnosis.json; ready to handover and apply batched repair.",
                "handover_state": {
                    "phase": "ready_for_batched_repair",
                    "scratch_files": ["scratch://diagnosis.json", "scratch://recovery_plan.md"],
                    "target_files": ["dst://core.py", "dst://LICENSE"],
                },
                "use_handover": True,
            },
            "edits": [
                ("core.py", sp.fixed_core_py),
                ("cli.py", sp.cli_py),
            ],
            "edit_thinking": (
                f"Apply repaired dst://core.py, dst://cli.py, and copy_from src://LICENSE in one batched repo.edit call "
                f"fixing: {sp.defect_summary}"
            ),
            "submit_text": f"Submitted self-healed target artifact for {sp.slug} verified across handover and scratch://.",
            "mechanistic_trace": {"defect_summary": sp.defect_summary, "used_scratch_and_handover": True},
        }
        neg_spec = {
            "edits": [("core.py", sp.broken_core_py), ("cli.py", sp.cli_py)],
            "edit_thinking": "Negative control keeping damaged starter core.py.",
            "submit_text": "Negative control submission.",
        }
        (train_items if sp.split == "train" else dev_items).append((row, ref_spec, neg_spec))
    return train_items, dev_items
