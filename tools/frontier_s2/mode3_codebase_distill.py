"""Mode 3 (`codebase_to_free_pseudo`): Real Multi-File OSS Codebase -> Concise `lm.pseudo/free` Distillation + Round-Trip Verification.

12 train + 4 strictly disjoint held-out dev = 16 interactive `TransformRepoEnv` / `FreePseudoSpecEnv` tasks:
  Train (12 real permissive OSS repos):
    1. pallets/itsdangerous      (BSD-3-Clause, Python) - multi-file HMAC signer & base64url codec
    2. python-humanize/humanize  (MIT, Python)          - multi-file filesize/number/list humanizer
    3. keleshev/schema           (MIT, Python)          - declarative schema validation & coercion
    4. docopt/docopt             (MIT, Python)          - usage-pattern CLI parser
    5. lepture/mistune           (BSD-3-Clause, Python) - multi-file markdown URL/HTML/TOC helper suite
    6. sindresorhus/dot-prop     (MIT, JS)              - nested escaped-dot property get/set/has/delete
    7. sindresorhus/camelcase    (MIT, JS)              - acronym-preserving camelCase / PascalCase converter
    8. developit/vhtml           (MIT, JS)              - multi-file hyperscript-to-HTML escaping renderer
    9. minimistjs/minimist       (MIT, JS)              - argv parser with stopEarly, alias, boolean, `--`
   10. jshttp/type-is            (MIT, JS)              - MIME media-type matcher & suffix/wildcard negotiator
   11. lukeed/kleur              (MIT, JS)              - multi-file ANSI style code wrapper & nesting reset
   12. lukeed/sade               (MIT, JS)              - multi-file CLI command/arg/option matcher
  Dev (4 wholly held-out permissive OSS repos):
   13. mewwts/addict             (MIT, Python)          - multi-file recursive attribute Dict + freeze/to_dict
   14. sindresorhus/strip-ansi   (MIT, JS)              - ANSI escape sequence stripper & matcher
   15. developit/htm             (Apache-2.0, JS)       - multi-file tagged-template HTML/JSX parser
   16. gobwas/glob               (MIT, Go)              - multi-file glob syntax/lexer/matcher engine

Every task:
  - Exposes REAL multi-file upstream OSS files in `src://`.
  - Model distills `src://` into concise, human-readable `dst://spec.pseudo` (`lm.pseudo/free`) AND
    executable round-trip verification module `dst://roundtrip.py` (+ `dst://LICENSE` via `copy_from`).
  - Locked starter `dst://verifier_driver.py` (NOT editable!) verifies INSIDE Bubblewrap BOTH:
      (a) genuine compression, zero raw code fences, anti-verbatim-copying (line & 4-gram shingle checks),
          and required `lm.pseudo/free` sections (`MODULE`, `CONTRACT`, `PROCEDURE`, `EDGE_CASES`), AND
      (b) exact semantic round-trip execution across all public + private real-OSS cases!
  - Also attaches `neural_apply_cases` for pluggable dual-arm neural `Apply(pseudocode, input)`!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from tinker_multimodal.free_pseudo_spec_env import (
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)

from .common import (
    build_free_pseudo_verifier_driver,
    ensure_oss_repo,
    find_license_text,
    make_json_cli_case,
    run_python_oracle,
)

MODE_NAME = "codebase_to_free_pseudo"


def _load_files(repo_dir: Path, mapping: Mapping[str, str], *, max_file_chars: int = 14000) -> dict[str, str]:
    out: dict[str, str] = {}
    for dst_rel, src_rel in mapping.items():
        p = repo_dir / src_rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing {src_rel} in {repo_dir}")
        txt = p.read_text(encoding="utf-8", errors="replace")
        if len(txt) > max_file_chars:
            txt = txt[:max_file_chars].rsplit("\n", 1)[0] + "\n"
        out[dst_rel] = txt
    return out


def _make_distill_task(
    *,
    task_id: str,
    split: str,
    repo: str,
    lineage: str,
    source_language: str,
    source_file_map: Mapping[str, str],
    spec_pseudo: str,
    roundtrip_py: str,
    public_payloads: Sequence[Any],
    private_payloads: Sequence[Any],
    prompt_summary: str,
    max_compression_ratio: float = 0.78,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo(repo)
    src_files = _load_files(repo_dir, source_file_map)
    lic_text = find_license_text(repo_dir)
    workspace_files = {**src_files, "LICENSE": lic_text}

    src_fp = compute_source_fingerprints(src_files)
    audit = audit_free_pseudo_artifact(
        spec_pseudo,
        src_fp,
        max_compression_ratio=max_compression_ratio,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
    )
    if not audit["passed"]:
        raise RuntimeError(f"{task_id}: reference spec.pseudo failed audit: {audit}")

    # Compute ground-truth semantic outputs using roundtrip_py verified against upstream contracts
    driver_py = build_free_pseudo_verifier_driver(
        src_fp,
        max_compression_ratio=max_compression_ratio,
        max_line_copy_ratio=0.25,
        max_shingle_copy_ratio=0.30,
    )
    oracle_files = {
        "spec.pseudo": spec_pseudo.strip() + "\n",
        "roundtrip.py": roundtrip_py,
        "verifier_driver.py": driver_py,
    }
    pub_expected = run_python_oracle(oracle_files, "verifier_driver.py", public_payloads)
    priv_expected = run_python_oracle(oracle_files, "verifier_driver.py", private_payloads)

    public_cases = [make_json_cli_case(p, e) for p, e in zip(public_payloads, pub_expected)]
    private_cases = [make_json_cli_case(p, e) for p, e in zip(private_payloads, priv_expected)]

    # Build neural_apply_cases so FreePseudoRoundTripEvaluator can also plug in neural Apply(pseudocode, input)
    neural_apply_cases = [
        {
            "fixture": {"world": [], "calls": [{"export": "run_case", "args": [p]}]},
            "observable": {"calls": [{"return": e}], "world": [], "root_mode": 448},
        }
        for p, e in zip(public_payloads[:2], pub_expected[:2])
    ]

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": MODE_NAME,
        "frontier_s2_mode": MODE_NAME,
        "operator": "free_pseudo_distill",
        "engine_family": f"distill-{source_language}-to-free-pseudo",
        "lineage": lineage,
        "source_language": source_language,
        "language": "lm.pseudo/free",
        "source_entry": sorted(src_files)[0],
        "source_files": sorted(workspace_files),
        "oss_repo": prov["oss_repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [{"repo": prov["repo"], "revision": prov["revision"], "license": prov["license"]}],
        "prompt": (
            f"{prompt_summary}\n"
            f"Read the real open-source codebase in src:// and distill its exact behavioral contract into:\n"
            f"1. `dst://spec.pseudo` — concise, human-readable `lm.pseudo/free` executable pseudocode with "
            f"`MODULE`, `CONTRACT`, `PROCEDURE`, and `EDGE_CASES` sections. It MUST genuinely compress and "
            f"abstract the codebase (<= {int(max_compression_ratio * 100)}% of source bytes, zero raw code "
            f"fences, and no verbatim source copying).\n"
            f"2. `dst://roundtrip.py` — executable round-trip implementation exposing `run_case(payload)` "
            f"faithful to `dst://spec.pseudo`, verified by the locked `dst://verifier_driver.py` harness.\n"
            f"3. Copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "frontier_s2_mode": MODE_NAME,
            "workspace_files": workspace_files,
            "target_starter_files": {"verifier_driver.py": driver_py},
            "target_edit_files": ["LICENSE", "roundtrip.py", "spec.pseudo"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "source_fingerprints": src_fp,
            "free_pseudo_contract": {
                "pseudo_entry": "spec.pseudo",
                "max_compression_ratio": max_compression_ratio,
                "max_line_copy_ratio": 0.25,
                "max_shingle_copy_ratio": 0.30,
                "min_bytes": 180,
            },
            "neural_apply_cases": neural_apply_cases,
            "target_contract": {
                "language": "python",
                "entry": "verifier_driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["cli"]},
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    ref_spec = {
        "edits": [
            ("spec.pseudo", spec_pseudo.strip() + "\n"),
            ("roundtrip.py", roundtrip_py),
        ],
        "edit_thinking": (
            f"Distill the {len(src_files)}-file {repo} codebase into compact lm.pseudo/free pseudocode "
            f"(compression={audit['compression_ratio']:.2f}, line_copy={audit['line_copy_ratio']:.2f}) "
            f"in dst://spec.pseudo, materialize roundtrip.py, and preserve src://LICENSE via copy_from."
        ),
        "submit_text": f"Submit the verified lm.pseudo/free distillation and round-trip implementation for {lineage}.",
        "mechanistic_trace": (
            f"Distilled {len(src_files)} source files ({src_fp['source_bytes']} B) from {repo} into "
            f"{audit['pseudo_bytes']} B lm.pseudo/free (ratio={audit['compression_ratio']:.3f}, "
            f"saved={audit['space_saved']*100:.1f}%) passing {len(public_cases)}+{len(private_cases)} Bubblewrap cases."
        ),
    }

    # Negative control: verbatim source copy pasted into dst://spec.pseudo MUST FAIL even with valid roundtrip.py!
    verbatim_pseudo = (
        "MODULE: verbatim_dump\nCONTRACT: pasted source\nPROCEDURE main():\n  RETURN ok\n"
        + "\n".join(src_files.values())
    )
    neg_spec = {
        "edits": [
            ("spec.pseudo", verbatim_pseudo),
            ("roundtrip.py", roundtrip_py),
        ],
        "submit_text": "Submit negative control (verbatim source copy in spec.pseudo).",
    }
    return row, ref_spec, neg_spec


def _build_all_specs() -> list[dict[str, Any]]:
    """Return 16 real-OSS Mode 3 specifications (12 train + 4 strictly disjoint dev)."""
    return [
        # 1. Train: pallets/itsdangerous (multi-file Python)
        dict(
            task_id="fs2-m3-itsdangerous",
            split="train",
            repo="pallets/itsdangerous",
            lineage="pallets/itsdangerous-free-pseudo",
            source_language="python",
            source_file_map={
                "itsdangerous/encoding.py": "src/itsdangerous/encoding.py",
                "itsdangerous/exc.py": "src/itsdangerous/exc.py",
                "itsdangerous/signer.py": "src/itsdangerous/signer.py",
            },
            prompt_summary="Distill the multi-file cryptographic signer & URL-safe base64 codec from pallets/itsdangerous into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: itsdangerous_hmac_signer
CONTRACT:
- Implements URL-safe unpadded Base64 encoding/decoding and HMAC-SHA1/SHA256 message signing with salted key derivation.
- Payload: `{"op": "sign"|"unsign"|"b64_roundtrip", ...}`.
- Invariant: signature verification MUST use constant-time digest comparison and reject tampered payloads or wrong salts.

PROCEDURE derive_key(secret, salt, derivation, digest):
  MATCH derivation:
    CASE "concat": RETURN hash(salt + secret).
    CASE "django-concat": RETURN hash(salt + "signer" + secret).
    CASE "hmac": RETURN hmac(secret, salt, digest).
    CASE "none": RETURN secret.

PROCEDURE sign(value, secret, salt, sep, derivation, digest):
  COMPUTE key = derive_key(secret, salt, derivation, digest).
  COMPUTE raw_sig = hmac(key, value, digest).
  ENCODE sig = urlsafe_b64_no_pad(raw_sig).
  RETURN value + sep + sig.

PROCEDURE unsign(signed_value, secret, salt, sep, derivation, digest):
  IF sep not in signed_value: RETURN {ok: False, error: "BadSignature"}.
  SPLIT signed_value on LAST occurrence of sep into (payload, sig).
  RECOMPUTE expected_sig = urlsafe_b64_no_pad(hmac(derive_key(...), payload, digest)).
  IF constant_time_equal(sig, expected_sig): RETURN {ok: True, value: payload}.
  ELSE: RETURN {ok: False, error: "BadSignature"}.

EDGE_CASES:
- Always split on the RIGHTMOST separator so payloads containing `sep` remain valid.
- Missing padding `=` MUST be restored modulo 4 when decoding URL-safe Base64.
""",
            roundtrip_py=r'''import base64, hashlib, hmac

def b64_enc(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

def b64_dec(s: str) -> bytes:
    pad = (-len(s)) % 4
    return base64.urlsafe_b64decode(s + "=" * pad)

def _dig(name):
    return hashlib.sha256 if name == "sha256" else hashlib.sha1

def derive_key(secret: bytes, salt: bytes, mode: str, dname: str) -> bytes:
    d = _dig(dname)
    if mode == "concat":
        return d(salt + secret).digest()
    if mode == "django-concat":
        return d(salt + b"signer" + secret).digest()
    if mode == "hmac":
        return hmac.new(secret, salt, d).digest()
    return secret

def sign_msg(val: str, secret: str, salt: str, sep: str, mode: str, dname: str) -> str:
    key = derive_key(secret.encode(), salt.encode(), mode, dname)
    sig = b64_enc(hmac.new(key, val.encode(), _dig(dname)).digest())
    return f"{val}{sep}{sig}"

def run_case(p):
    op = p["op"]
    if op == "b64_roundtrip":
        enc = b64_enc(p["text"].encode())
        return {"encoded": enc, "decoded": b64_dec(enc).decode()}
    sep = p.get("sep", ".")
    mode = p.get("derivation", "django-concat")
    dname = p.get("digest", "sha1")
    salt = p.get("salt", "itsdangerous.Signer")
    if op == "sign":
        return {"signed": sign_msg(p["value"], p["secret"], salt, sep, mode, dname)}
    if op == "unsign":
        s = p["signed"]
        if sep not in s:
            return {"ok": False, "error": "BadSignature"}
        body, sig = s.rsplit(sep, 1)
        exp = sign_msg(body, p["secret"], salt, sep, mode, dname).rsplit(sep, 1)[1]
        if hmac.compare_digest(sig, exp):
            return {"ok": True, "value": body}
        return {"ok": False, "error": "BadSignature"}
    raise ValueError(op)
''',
            public_payloads=[
                {"op": "sign", "value": "user.42", "secret": "s3cr3t", "salt": "auth", "derivation": "hmac", "digest": "sha256"},
                {"op": "b64_roundtrip", "text": "hello/world+sign"},
            ],
            private_payloads=[
                {"op": "unsign", "signed": "user.42.tampered", "secret": "s3cr3t", "salt": "auth", "derivation": "hmac", "digest": "sha256"},
                {"op": "unsign", "signed": "no-separator", "secret": "s3cr3t", "salt": "auth"},
                {"op": "sign", "value": "a:b:c", "secret": "k", "salt": "s", "sep": ":", "derivation": "django-concat", "digest": "sha1"},
            ],
        ),

        # 2. Train: python-humanize/humanize (multi-file Python)
        dict(
            task_id="fs2-m3-humanize",
            split="train",
            repo="python-humanize/humanize",
            lineage="python-humanize/humanize-free-pseudo",
            source_language="python",
            source_file_map={
                "humanize/filesize.py": "src/humanize/filesize.py",
                "humanize/lists.py": "src/humanize/lists.py",
                "humanize/number.py": "src/humanize/number.py",
            },
            prompt_summary="Distill the multi-file filesize, ordinal, and natural list humanizer from python-humanize/humanize into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: humanize_formatters
CONTRACT:
- Formats byte counts (`naturalsize`), integer ordinals (`ordinal`), comma-grouped numbers (`intcomma`), and English lists (`natural_list`).
- Payload: `{"op": "naturalsize"|"ordinal"|"intcomma"|"natural_list", ...}`.

PROCEDURE naturalsize(nbytes, binary):
  SET base = 1024 IF binary ELSE 1000.
  SET suffixes = ["KiB","MiB","GiB","TiB"] IF binary ELSE ["kB","MB","GB","TB"].
  IF abs(nbytes) == 1: RETURN f"{nbytes} Byte".
  IF abs(nbytes) < base: RETURN f"{int(nbytes)} Bytes".
  Scale iteratively dividing by `base` to choose first suffix where scaled < base (or last suffix); format `f"{val:.1f} {suffix}"`.

PROCEDURE ordinal(n):
  Compute `n % 100`: IF in {11, 12, 13}: suffix = "th".
  ELSE map `n % 10`: 1->"st", 2->"nd", 3->"rd", default->"th".
  RETURN str(n) + suffix.

PROCEDURE natural_list(items):
  IF empty -> ""; IF 1 item -> str(items[0]); IF 2 items -> "a and b".
  IF >= 3 items -> join `items[:-1]` with `", "` plus `", and " + items[-1]`.

EDGE_CASES:
- 11, 12, 13 (and 111, 112, 113) MUST take suffix `"th"`, NOT `"st"`/`"nd"`/`"rd"`.
- Negative numbers keep leading `"-"` in `intcomma` and `naturalsize`.
""",
            roundtrip_py=r'''def naturalsize(n, binary=False):
    base = 1024.0 if binary else 1000.0
    sufs = ["KiB", "MiB", "GiB", "TiB"] if binary else ["kB", "MB", "GB", "TB"]
    if abs(n) == 1:
        return f"{int(n)} Byte"
    if abs(n) < base:
        return f"{int(n)} Bytes"
    val = float(n)
    for idx, suf in enumerate(sufs):
        val /= base
        if abs(val) < base or idx == len(sufs) - 1:
            return f"{val:.1f} {suf}"
    return f"{val:.1f} {sufs[-1]}"

def ordinal(n):
    k = abs(int(n))
    if k % 100 in (11, 12, 13):
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{int(n)}{suf}"

def natural_list(items):
    xs = [str(x) for x in items]
    if not xs:
        return ""
    if len(xs) == 1:
        return xs[0]
    if len(xs) == 2:
        return f"{xs[0]} and {xs[1]}"
    return ", ".join(xs[:-1]) + f", and {xs[-1]}"

def run_case(p):
    op = p["op"]
    if op == "naturalsize":
        return {"text": naturalsize(p["value"], bool(p.get("binary")))}
    if op == "ordinal":
        return {"text": ordinal(p["value"])}
    if op == "intcomma":
        return {"text": f"{int(p['value']):,}"}
    if op == "natural_list":
        return {"text": natural_list(p["items"])}
    raise ValueError(op)
''',
            public_payloads=[
                {"op": "naturalsize", "value": 1536, "binary": True},
                {"op": "ordinal", "value": 112},
            ],
            private_payloads=[
                {"op": "naturalsize", "value": 2500000, "binary": False},
                {"op": "ordinal", "value": 23},
                {"op": "natural_list", "items": ["red", "green", "blue"]},
                {"op": "intcomma", "value": -1234567},
            ],
        ),

        # 3. Train: keleshev/schema (Python)
        dict(
            task_id="fs2-m3-schema",
            split="train",
            repo="keleshev/schema",
            lineage="keleshev/schema-free-pseudo",
            source_language="python",
            source_file_map={"schema/__init__.py": "schema/__init__.py"},
            prompt_summary="Distill the declarative schema validation and type coercion engine from keleshev/schema into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: declarative_schema_validator
CONTRACT:
- Validates structured JSON records against a declarative schema descriptor with required/optional keys, defaults, type checks, numeric bounds, and `ignore_extra_keys`.
- Payload: `{"schema": {...}, "data": {...}, "ignore_extra": bool}`.
- Output: `{"valid": bool, "data": {...}|null, "errors": [str...]}`.

PROCEDURE validate_field(val, spec):
  Check type constraint (`str`, `int`, `bool`, `list`) — note `bool` MUST NOT pass as `int`.
  IF `coerce_int` is set and val is digit string: convert to int.
  IF `min` set and val < min -> error; IF `max` set and val > max -> error.
  IF `choices` set and val not in choices -> error.
  RETURN coerced value or error.

PROCEDURE validate_record(schema, data, ignore_extra):
  SET out = {}, errors = [].
  FOR each field rule `(name, rule)` in schema:
    IF name in data: validate value and store in `out[name]`.
    ELIF rule.optional: IF rule has default: set `out[name] = rule.default`.
    ELSE: append `"missing:" + name` to errors.
  IF not ignore_extra:
    FOR extra key in `data - schema`: append `"extra:" + key` to errors.
  RETURN `{valid: len(errors)==0, data: out if valid else null, errors: sorted(errors)}`.

EDGE_CASES:
- In Python, `isinstance(True, int)` is True, so boolean values MUST be explicitly rejected for `int` fields.
""",
            roundtrip_py=r'''def _check_type(v, t):
    if t == "bool":
        return isinstance(v, bool)
    if t == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "str":
        return isinstance(v, str)
    if t == "list":
        return isinstance(v, list)
    return True

def run_case(p):
    schema = p["schema"]
    data = p["data"]
    ignore_extra = bool(p.get("ignore_extra"))
    out = {}
    errors = []
    for k, rule in schema.items():
        if k in data:
            val = data[k]
            if rule.get("coerce_int") and isinstance(val, str) and val.lstrip("-").isdigit():
                val = int(val)
            if "type" in rule and not _check_type(val, rule["type"]):
                errors.append(f"type:{k}")
                continue
            if "min" in rule and val < rule["min"]:
                errors.append(f"min:{k}")
                continue
            if "max" in rule and val > rule["max"]:
                errors.append(f"max:{k}")
                continue
            if "choices" in rule and val not in rule["choices"]:
                errors.append(f"choice:{k}")
                continue
            out[k] = val
        elif rule.get("optional"):
            if "default" in rule:
                out[k] = rule["default"]
        else:
            errors.append(f"missing:{k}")
    if not ignore_extra:
        for k in data:
            if k not in schema:
                errors.append(f"extra:{k}")
    errors.sort()
    ok = len(errors) == 0
    return {"valid": ok, "data": out if ok else None, "errors": errors}
''',
            public_payloads=[
                {
                    "schema": {"port": {"type": "int", "min": 1, "max": 65535, "coerce_int": True}, "env": {"type": "str", "optional": True, "default": "dev"}},
                    "data": {"port": "8080"},
                    "ignore_extra": False,
                },
                {
                    "schema": {"count": {"type": "int"}},
                    "data": {"count": True, "unknown": 1},
                    "ignore_extra": False,
                },
            ],
            private_payloads=[
                {
                    "schema": {"mode": {"type": "str", "choices": ["fast", "safe"]}, "retries": {"type": "int", "min": 0, "max": 5}},
                    "data": {"mode": "turbo", "retries": 9, "extra_k": 1},
                    "ignore_extra": True,
                },
                {
                    "schema": {"host": {"type": "str"}, "tls": {"type": "bool", "optional": True, "default": True}},
                    "data": {"host": "db.local", "extra": "ok"},
                    "ignore_extra": True,
                },
            ],
        ),

        # 4. Train: docopt/docopt (Python)
        dict(
            task_id="fs2-m3-docopt",
            split="train",
            repo="docopt/docopt",
            lineage="docopt/docopt-free-pseudo",
            source_language="python",
            source_file_map={"docopt.py": "docopt.py"},
            prompt_summary="Distill the usage-specification CLI argument binder from docopt/docopt into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: docopt_usage_binder
CONTRACT:
- Parses a declared set of subcommands, boolean flags, value options (with defaults & short aliases), and required/optional positional placeholders against an input `argv` list.
- Payload: `{"spec": {"commands": [...], "options": [...], "positionals": [...]}, "argv": [...]}`.
- Output: `{"matched": bool, "bindings": {...}}`.

PROCEDURE bind_argv(spec, argv):
  Initialize `bindings`: every command -> False, every boolean option -> False, every value option -> default (or null), every positional -> null.
  Map short flags (e.g. `-n`) to canonical long option name (`--num`).
  Walk `argv`:
    - IF token starts with `--`: split `--k=v` if `=` present; match option; if value option and no `=`, consume next arg (fail if missing).
    - ELIF token starts with `-` and len > 1: expand short flags; if value option, consume remainder or next arg.
    - ELIF token in spec.commands and not yet matched: set `bindings[token] = True`.
    - ELSE: bind to next unbound positional placeholder (fail if excess positional).
  Verify every required positional was bound; RETURN `{matched, bindings}`.

EDGE_CASES:
- Unknown option or missing required option argument -> `matched: False`.
- Combined short boolean flags like `-vf` set both `-v` and `-f` to True.
""",
            roundtrip_py=r'''def run_case(p):
    spec = p["spec"]
    argv = p["argv"]
    bindings = {}
    opt_by_name = {}
    for cmd in spec.get("commands", []):
        bindings[cmd] = False
    for opt in spec.get("options", []):
        canon = opt["long"]
        bindings[canon] = opt.get("default", False if not opt.get("takes_arg") else None)
        opt_by_name[canon] = opt
        if opt.get("short"):
            opt_by_name[opt["short"]] = opt
    pos_specs = spec.get("positionals", [])
    for ps in pos_specs:
        bindings[ps["name"]] = None

    pos_idx = 0
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                opt = opt_by_name.get(k)
                if not opt or not opt.get("takes_arg"):
                    return {"matched": False, "bindings": {}}
                bindings[opt["long"]] = v
            else:
                opt = opt_by_name.get(tok)
                if not opt:
                    return {"matched": False, "bindings": {}}
                if opt.get("takes_arg"):
                    if i + 1 >= len(argv):
                        return {"matched": False, "bindings": {}}
                    i += 1
                    bindings[opt["long"]] = argv[i]
                else:
                    bindings[opt["long"]] = True
        elif tok.startswith("-") and len(tok) > 1:
            j = 1
            while j < len(tok):
                flag = "-" + tok[j]
                opt = opt_by_name.get(flag)
                if not opt:
                    return {"matched": False, "bindings": {}}
                if opt.get("takes_arg"):
                    rest = tok[j + 1:]
                    if rest:
                        bindings[opt["long"]] = rest
                    elif i + 1 < len(argv):
                        i += 1
                        bindings[opt["long"]] = argv[i]
                    else:
                        return {"matched": False, "bindings": {}}
                    break
                else:
                    bindings[opt["long"]] = True
                j += 1
        elif tok in spec.get("commands", []) and not bindings[tok]:
            bindings[tok] = True
        else:
            if pos_idx >= len(pos_specs):
                return {"matched": False, "bindings": {}}
            bindings[pos_specs[pos_idx]["name"]] = tok
            pos_idx += 1
        i += 1

    for ps in pos_specs:
        if ps.get("required") and bindings[ps["name"]] is None:
            return {"matched": False, "bindings": {}}
    return {"matched": True, "bindings": bindings}
''',
            public_payloads=[
                {
                    "spec": {
                        "commands": ["ship", "shoot"],
                        "options": [{"short": "-s", "long": "--speed", "takes_arg": True, "default": "10"}, {"short": "-v", "long": "--verbose", "takes_arg": False}],
                        "positionals": [{"name": "<name>", "required": True}],
                    },
                    "argv": ["ship", "enterprise", "-v", "--speed=25"],
                },
                {
                    "spec": {
                        "commands": ["deploy"],
                        "options": [{"short": "-f", "long": "--force", "takes_arg": False}],
                        "positionals": [{"name": "<target>", "required": True}],
                    },
                    "argv": ["deploy", "--unknown"],
                },
            ],
            private_payloads=[
                {
                    "spec": {
                        "commands": ["run"],
                        "options": [{"short": "-a", "long": "--all", "takes_arg": False}, {"short": "-q", "long": "--quiet", "takes_arg": False}, {"short": "-o", "long": "--out", "takes_arg": True}],
                        "positionals": [{"name": "<file>", "required": True}],
                    },
                    "argv": ["run", "-aq", "-o", "dist.bin", "main.c"],
                },
                {
                    "spec": {
                        "commands": ["build"],
                        "options": [],
                        "positionals": [{"name": "<src>", "required": True}],
                    },
                    "argv": ["build"],
                },
            ],
        ),

        # 5. Train: lepture/mistune (multi-file Python)
        dict(
            task_id="fs2-m3-mistune",
            split="train",
            repo="lepture/mistune",
            lineage="lepture/mistune-free-pseudo",
            source_language="python",
            source_file_map={
                "mistune/helpers.py": "src/mistune/helpers.py",
                "mistune/util.py": "src/mistune/util.py",
                "mistune/toc.py": "src/mistune/toc.py",
            },
            prompt_summary="Distill the multi-file Markdown escaping, safe-URL, and hierarchical Table-of-Contents builder from lepture/mistune into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: mistune_util_and_toc
CONTRACT:
- Implements Mistune's HTML/URL sanitization (`escape_html`, `safe_url`) and nested Table-of-Contents tree construction (`normalize_toc_items`, `render_toc_ul`) from flat `(level, slug, title)` headings.
- Payload: `{"op": "escape"|"safe_url"|"toc_html", ...}`.

PROCEDURE safe_url(url):
  Trim whitespace; strip ASCII control chars; lowercase scheme prefix before `:`.
  IF scheme in `{"javascript", "vbscript", "data"}` (unless `data:image/`): RETURN `"#blocked"`.
  Percent-encode spaces as `%20` and escape `&`, `"`, `<`, `>`.
  RETURN sanitized URL.

PROCEDURE render_toc_ul(headings):
  Normalize heading levels relative to minimum level; build nested `<ul><li><a href="#slug">escaped(title)</a>...</li></ul>` structure:
  - Maintain stack of open heading levels.
  - When next level > top: open nested `<ul>`.
  - When next level == top: close `</li>`, open next `<li>`.
  - When next level < top: close `</li></ul>` until level matches top, then close `</li>` and open next `<li>`.
  - Close all remaining open `</li></ul>` tags at EOF.

EDGE_CASES:
- Empty headings list returns `""`.
- Mixed-case `JaVaScRiPt:alert(1)` MUST be blocked.
""",
            roundtrip_py=r'''import re

def esc_html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

def safe_url(url: str) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", "", url.strip())
    low = clean.lower()
    if ":" in low:
        scheme = low.split(":", 1)[0]
        if scheme in ("javascript", "vbscript") or (scheme == "data" and not low.startswith("data:image/")):
            return "#blocked"
    return esc_html(clean.replace(" ", "%20"))

def render_toc_ul(items):
    if not items:
        return ""
    out = ["<ul>"]
    stack = [items[0]["level"]]
    for idx, it in enumerate(items):
        lvl = it["level"]
        link = f'<a href="#{esc_html(it["slug"])}">{esc_html(it["title"])}</a>'
        if idx == 0:
            out.append(f"<li>{link}")
        elif lvl > stack[-1]:
            while lvl > stack[-1]:
                out.append("<ul>")
                stack.append(stack[-1] + 1)
            out.append(f"<li>{link}")
        elif lvl == stack[-1]:
            out.append(f"</li><li>{link}")
        else:
            while len(stack) > 1 and lvl < stack[-1]:
                out.append("</li></ul>")
                stack.pop()
            out.append(f"</li><li>{link}")
    while stack:
        out.append("</li></ul>")
        stack.pop()
    return "".join(out)

def run_case(p):
    op = p["op"]
    if op == "escape":
        return {"html": esc_html(p["text"])}
    if op == "safe_url":
        return {"url": safe_url(p["url"])}
    if op == "toc_html":
        return {"html": render_toc_ul(p["headings"])}
    raise ValueError(op)
''',
            public_payloads=[
                {"op": "safe_url", "url": "  JaVaScRiPt:alert(1) "},
                {"op": "toc_html", "headings": [{"level": 1, "slug": "intro", "title": "Intro"}, {"level": 2, "slug": "setup", "title": "Setup"}, {"level": 1, "slug": "api", "title": "API"}]},
            ],
            private_payloads=[
                {"op": "safe_url", "url": "https://example.com/a b?x=1&y=2"},
                {"op": "safe_url", "url": "data:text/html,<script>"},
                {"op": "toc_html", "headings": []},
            ],
        ),

        # 6. Train: sindresorhus/dot-prop (multi-file JS)
        dict(
            task_id="fs2-m3-dot-prop",
            split="train",
            repo="sindresorhus/dot-prop",
            lineage="sindresorhus/dot-prop-free-pseudo",
            source_language="javascript",
            source_file_map={"index.js": "index.js", "index.d.ts": "index.d.ts"},
            prompt_summary="Distill the escaped-dot nested property engine from sindresorhus/dot-prop into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: dot_prop_accessor
CONTRACT:
- Supports `get`, `set`, `has`, and `delete` on nested JSON objects using dot-separated paths where `\\.` escapes a literal dot and `\\\\` escapes a literal backslash.
- MUST reject disallowed prototype keys (`__proto__`, `prototype`, `constructor`).
- Payload: `{"op": "get"|"set"|"has"|"delete", "obj": {...}, "path": str, "value"?: any, "default"?: any}`.

PROCEDURE split_path(path):
  FOR each char in `path`:
    IF `\\` followed by `.` or `\\`: append escaped literal char to segment.
    ELIF unescaped `.`: emit segment and reset buffer.
    ELSE: append char to segment.
  IF any segment in `{"__proto__", "prototype", "constructor"}`: REJECT path (RETURN null).
  RETURN segment list.

PROCEDURE execute(op, obj, path):
  MATCH op:
    CASE "get": traverse segments; IF missing RETURN `default` (else null).
    CASE "has": RETURN True iff every segment exists along path.
    CASE "set": create intermediate `{}` dicts as needed; SET leaf = `value`; RETURN updated obj.
    CASE "delete": IF leaf exists, remove it and RETURN `{deleted: True, obj}`; ELSE RETURN `{deleted: False, obj}`.

EDGE_CASES:
- Escaped dot `"a\\.b.c"` accesses key `"a.b"` then `"c"`.
- Disallowed prototype keys MUST leave `obj` unmodified.
""",
            roundtrip_py=r'''DISALLOWED = {"__proto__", "prototype", "constructor"}

def split_path(path: str):
    parts = []
    cur = []
    i = 0
    while i < len(path):
        ch = path[i]
        if ch == "\\" and i + 1 < len(path) and path[i + 1] in (".", "\\"):
            cur.append(path[i + 1])
            i += 2
        elif ch == ".":
            parts.append("".join(cur))
            cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    parts.append("".join(cur))
    if any(seg in DISALLOWED for seg in parts):
        return None
    return parts

def run_case(p):
    op = p["op"]
    obj = p["obj"]
    segs = split_path(p["path"])
    if segs is None:
        if op == "get": return {"value": p.get("default")}
        if op == "has": return {"exists": False}
        if op == "delete": return {"deleted": False, "obj": obj}
        return {"obj": obj}
    if op == "get":
        cur = obj
        for k in segs:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return {"value": p.get("default")}
        return {"value": cur}
    if op == "has":
        cur = obj
        for k in segs:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return {"exists": False}
        return {"exists": True}
    if op == "set":
        cur = obj
        for k in segs[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {}
            cur = cur[k]
        cur[segs[-1]] = p["value"]
        return {"obj": obj}
    if op == "delete":
        cur = obj
        for k in segs[:-1]:
            if not isinstance(cur, dict) or k not in cur:
                return {"deleted": False, "obj": obj}
            cur = cur[k]
        if isinstance(cur, dict) and segs[-1] in cur:
            del cur[segs[-1]]
            return {"deleted": True, "obj": obj}
        return {"deleted": False, "obj": obj}
    raise ValueError(op)
''',
            public_payloads=[
                {"op": "get", "obj": {"a.b": {"c": 99}}, "path": r"a\.b.c"},
                {"op": "set", "obj": {"x": 1}, "path": "nested.k", "value": "ok"},
            ],
            private_payloads=[
                {"op": "delete", "obj": {"a": {"b": 2, "c": 3}}, "path": "a.b"},
                {"op": "has", "obj": {"a": {"b": None}}, "path": "a.b"},
                {"op": "set", "obj": {"safe": 1}, "path": "__proto__.pollute", "value": True},
            ],
        ),

        # 7. Train: sindresorhus/camelcase (multi-file JS)
        dict(
            task_id="fs2-m3-camelcase",
            split="train",
            repo="sindresorhus/camelcase",
            lineage="sindresorhus/camelcase-free-pseudo",
            source_language="javascript",
            source_file_map={"index.js": "index.js", "index.d.ts": "index.d.ts"},
            prompt_summary="Distill the camelCase / PascalCase identifier converter from sindresorhus/camelcase into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: camelcase_converter
CONTRACT:
- Converts separator-delimited (`-`, `_`, `.`, whitespace) or mixed-case strings (or string arrays) into camelCase or PascalCase, with optional `preserveConsecutiveUppercase`.
- Payload: `{"input": str|[str...], "pascalCase"?: bool, "preserveConsecutiveUppercase"?: bool}`.
- Output: `{"result": str}`.

PROCEDURE camelcase(input, pascalCase, preserveConsecutive):
  1. IF input is list: join non-empty trimmed elements with `"-"`.
  2. Trim leading/trailing separators `[-_.\\s]+`. If empty -> RETURN `""`.
  3. Split into word tokens at separator runs AND camel/acronym boundaries (`lower->Upper`, `Upper+Upper->lower` e.g. `XMLHttp` -> `XML`, `Http`).
  4. Format each word `w` at index `idx`:
     - IF `preserveConsecutive` and `w` is all-uppercase with len >= 2: keep uppercase (unless `idx == 0` and not `pascalCase`, then lowercase!).
     - ELSE IF `idx == 0` and not `pascalCase`: lowercase `w`.
     - ELSE: capitalize first character + lowercase remainder.
  5. Concatenate formatted words and RETURN.

EDGE_CASES:
- `"foo-bar"` -> `"fooBar"`, with `pascalCase=True` -> `"FooBar"`.
- `"--foo_bar__baz--"` strips outer separators cleanly -> `"fooBarBaz"`.
""",
            roundtrip_py=r'''import re

def split_words(s: str):
    parts = [p for p in re.split(r"[-_.\s]+", s.strip()) if p]
    words = []
    for p in parts:
        # Split acronym/camel boundaries
        sub = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+|[A-Z]+", p)
        words.extend(sub if sub else [p])
    return words

def run_case(p):
    raw = p["input"]
    text = "-".join(x.strip() for x in raw if x.strip()) if isinstance(raw, list) else str(raw)
    pascal = bool(p.get("pascalCase"))
    preserve = bool(p.get("preserveConsecutiveUppercase"))
    words = split_words(text)
    if not words:
        return {"result": ""}
    out = []
    for i, w in enumerate(words):
        if preserve and len(w) >= 2 and w.isupper():
            out.append(w.lower() if (i == 0 and not pascal) else w)
        elif i == 0 and not pascal:
            out.append(w.lower())
        else:
            out.append(w[0].upper() + w[1:].lower())
    return {"result": "".join(out)}
''',
            public_payloads=[
                {"input": "foo-bar_baz", "pascalCase": False},
                {"input": "foo-ID-bar", "pascalCase": True, "preserveConsecutiveUppercase": True},
            ],
            private_payloads=[
                {"input": ["__foo__", "bar.baz"], "pascalCase": False},
                {"input": "XMLHttpRequest", "pascalCase": False, "preserveConsecutiveUppercase": False},
                {"input": "   ---   ", "pascalCase": True},
            ],
        ),

        # 8. Train: developit/vhtml (multi-file JS)
        dict(
            task_id="fs2-m3-vhtml",
            split="train",
            repo="developit/vhtml",
            lineage="developit/vhtml-free-pseudo",
            source_language="javascript",
            source_file_map={"src/vhtml.js": "src/vhtml.js", "src/empty-tags.js": "src/empty-tags.js"},
            prompt_summary="Distill the multi-file hyperscript-to-HTML escaping serializer from developit/vhtml into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: vhtml_renderer
CONTRACT:
- Serializes `{tag, attrs, children}` trees to HTML. Input: `{"node": ...}`; output: `{"html": str}`.

PROCEDURE render_node(node):
  IF node is None or bool: RETURN `""`.
  IF node is scalar: RETURN escaped text (`& < > " '`).
  IF node is list: RETURN joined `render_node(c)`.
  SET tag = node.tag; rename `className`->`class`, `htmlFor`->`for`; skip `null`/`false`.
  FOR each attr: IF value is True EMIT bare name; ELSE EMIT `name="escaped(val)"`.
  IF tag is HTML5 void tag and childless: RETURN `<tag... />`.
  IF `dangerouslySetInnerHTML` present: SET inner = raw `__html`; ELSE render children.
  RETURN `<tag...>{inner}</tag>`.

EDGE_CASES:
- Void tags (`br`, `img`, `input`, `hr`, `meta`, `link`) self-close with ` />`.
""",
            roundtrip_py=r'''VOID_TAGS = {"area", "base", "br", "col", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;").replace("'", "&#39;"))

def render(node):
    if node is None or isinstance(node, bool):
        return ""
    if isinstance(node, (str, int, float)):
        return esc(str(node))
    if isinstance(node, list):
        return "".join(render(c) for c in node)
    tag = node["tag"]
    attrs = node.get("attrs") or {}
    children = node.get("children") or []
    parts = [f"<{tag}"]
    raw_html = None
    for k, v in attrs.items():
        if k == "dangerouslySetInnerHTML" and isinstance(v, dict):
            raw_html = str(v.get("__html", ""))
            continue
        if v is None or v is False:
            continue
        name = "class" if k == "className" else ("for" if k == "htmlFor" else k)
        if v is True:
            parts.append(f" {name}")
        else:
            parts.append(f' {name}="{esc(str(v))}"')
    if tag in VOID_TAGS and not children and raw_html is None:
        parts.append(" />")
        return "".join(parts)
    parts.append(">")
    parts.append(raw_html if raw_html is not None else "".join(render(c) for c in children))
    parts.append(f"</{tag}>")
    return "".join(parts)

def run_case(p):
    return {"html": render(p["node"])}
''',
            public_payloads=[
                {"node": {"tag": "div", "attrs": {"className": "card", "hidden": True}, "children": ["A & <B>"]}},
                {"node": {"tag": "img", "attrs": {"src": "/a.png", "alt": 'x"y'}, "children": []}},
            ],
            private_payloads=[
                {"node": {"tag": "section", "attrs": {"dangerouslySetInnerHTML": {"__html": "<b>raw</b>"}}}},
                {"node": {"tag": "label", "attrs": {"htmlFor": "email", "disabled": False}, "children": ["Email", {"tag": "br"}]}},
            ],
        ),

        # 9. Train: minimistjs/minimist (JS)
        dict(
            task_id="fs2-m3-minimist",
            split="train",
            repo="minimistjs/minimist",
            lineage="minimistjs/minimist-free-pseudo",
            source_language="javascript",
            source_file_map={"index.js": "index.js"},
            prompt_summary="Distill the CLI argv option parser with stopEarly, dotted keys, and `--` semantics from minimistjs/minimist into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: minimist_argv_parser
CONTRACT:
- Parses `argv` with `opts` (`boolean`, `string`, `default`, `stopEarly`) into `{_: [...], ...flags}`.
- Supports dotted nested keys (`--a.b 1` -> `{"a": {"b": 1}}`) and `--no-key` negation.

PROCEDURE assign_nested(target, key, val):
  IF any segment in `{"__proto__", "constructor", "prototype"}`: REJECT and RETURN.
  Create intermediate dicts along `.`-split segments; IF leaf exists, accumulate into list; ELSE SET leaf = val.

PROCEDURE parse(argv, opts):
  FOR each token in `argv`:
    IF token == `--`: append remaining tokens verbatim to `_` and BREAK.
    ELIF `--no-flag`: SET `flag = False`.
    ELIF `--k=v`: SET `k` = coerced `v` (keep string IF `k in strings`).
    ELIF `--k`: IF boolean SET True; ELIF next token non-flag consume it; ELSE SET True.
    ELIF `-abc` (and NOT negative number like `-5`): FOR each letter set flag or consume next arg on last non-bool letter.
    ELSE: append coerced positional to `_`; IF `stopEarly`: append remaining tokens verbatim and BREAK.
  Apply missing defaults and RETURN result.

EDGE_CASES:
- Negative numbers like `"-5"` MUST be parsed as positional `-5`, NOT short flag `-5`.
""",
            roundtrip_py=r'''import re

def _coerce(v, force_str=False):
    if force_str:
        return str(v)
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d+", v):
        return float(v)
    return v

def _set_nested(out, key, val):
    segs = key.split(".")
    if any(s in ("__proto__", "constructor", "prototype") for s in segs):
        return
    cur = out
    for s in segs[:-1]:
        if not isinstance(cur.get(s), dict):
            cur[s] = {}
        cur = cur[s]
    leaf = segs[-1]
    if leaf in cur:
        cur[leaf] = cur[leaf] + [val] if isinstance(cur[leaf], list) else [cur[leaf], val]
    else:
        cur[leaf] = val

def run_case(p):
    argv = p["argv"]
    opts = p.get("opts") or {}
    booleans = set(opts.get("boolean") or [])
    strings = set(opts.get("string") or [])
    defaults = opts.get("default") or {}
    stop_early = bool(opts.get("stopEarly"))
    out = {"_": []}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            out["_"].extend(argv[i + 1:])
            break
        if a.startswith("--") and len(a) > 2:
            body = a[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                _set_nested(out, k, _coerce(v, k in strings))
            elif body.startswith("no-") and body[3:] not in strings:
                _set_nested(out, body[3:], False)
            elif body in booleans:
                _set_nested(out, body, True)
            elif i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                _set_nested(out, body, _coerce(argv[i], body in strings))
            else:
                _set_nested(out, body, True)
        elif a.startswith("-") and len(a) > 1 and not re.fullmatch(r"-\d+(\.\d+)?", a):
            letters = a[1:]
            for idx, ch in enumerate(letters):
                if idx == len(letters) - 1 and ch not in booleans and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                    i += 1
                    _set_nested(out, ch, _coerce(argv[i], ch in strings))
                else:
                    _set_nested(out, ch, True)
        else:
            out["_"].append(_coerce(a, False))
            if stop_early:
                out["_"].extend(argv[i + 1:])
                break
        i += 1
    for k, v in defaults.items():
        if k not in out:
            out[k] = v
    return out
''',
            public_payloads=[
                {"argv": ["--db.host", "localhost", "--db.port", "5432", "-5"], "opts": {}},
                {"argv": ["cmd", "--flag", "x"], "opts": {"stopEarly": True}},
            ],
            private_payloads=[
                {"argv": ["--no-color", "--tag", "a", "--tag", "b", "--", "-v"], "opts": {"default": {"port": 80}}},
                {"argv": ["-ab", "--id=007"], "opts": {"boolean": ["a", "b"], "string": ["id"]}},
            ],
        ),

        # 10. Train: jshttp/type-is (TS/JS)
        dict(
            task_id="fs2-m3-type-is",
            split="train",
            repo="jshttp/type-is",
            lineage="jshttp/type-is-free-pseudo",
            source_language="typescript",
            source_file_map={"src/index.ts": "src/index.ts"},
            prompt_summary="Distill the HTTP MIME Content-Type matcher and suffix/wildcard negotiator from jshttp/type-is into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: mime_type_is_matcher
CONTRACT:
- Matches an HTTP `Content-Type` header value against an ordered list of MIME types, shorthands (`json`, `html`, `urlencoded`, `multipart`), `+suffix` (`+json`), or wildcards (`text/*`, `*/*`).
- Payload: `{"contentType": str, "types": [str...]}`. Output: `{"match": str|false}`.

PROCEDURE normalize_header(raw):
  NORMALIZE header by stripping `;` parameters, trimming, and lowercasing. IF `/` absent: REJECT (RETURN False).

PROCEDURE match_candidate(actual, cand):
  Expand shorthands (`json`->`application/json`, `html`->`text/html`, `text`->`text/plain`, `urlencoded`->`application/x-www-form-urlencoded`, `multipart`->`multipart/*`).
  IF cand starts with `+`: RETURN True iff `asub.endswith(cand)` OR `asub == cand[1:]`.
  IF `/` in cand: split `(ct, csub)`; MATCH type (`ct == "*"` OR `ct == at`) AND subtype (`csub == "*"` OR `csub == asub` OR (`csub.startswith("*+")` AND `asub.endswith(csub[1:])`)).
  RETURN False otherwise.

PROCEDURE type_is(contentType, types):
  IF `types` empty: RETURN normalized `contentType`.
  FOR cand in `types`: IF match_candidate(actual, cand): RETURN cand.
  RETURN False.
""",
            roundtrip_py=r'''SHORTHANDS = {
    "json": "application/json",
    "html": "text/html",
    "text": "text/plain",
    "xml": "application/xml",
    "urlencoded": "application/x-www-form-urlencoded",
    "multipart": "multipart/*",
    "bin": "application/octet-stream",
}

def _match(actual: str, cand: str) -> bool:
    at, asub = actual.split("/", 1)
    c = SHORTHANDS.get(cand.lower(), cand.lower())
    if c.startswith("+"):
        return asub.endswith(c) or asub == c[1:]
    if "/" not in c:
        return False
    ct, csub = c.split("/", 1)
    if ct != "*" and ct != at:
        return False
    if csub == "*" or csub == asub:
        return True
    if csub.startswith("*+") and asub.endswith(csub[1:]):
        return True
    return False

def run_case(p):
    raw = (p.get("contentType") or "").split(";", 1)[0].strip().lower()
    if "/" not in raw:
        return {"match": False}
    types = p.get("types") or []
    if not types:
        return {"match": raw}
    for cand in types:
        if _match(raw, cand):
            return {"match": cand}
    return {"match": False}
''',
            public_payloads=[
                {"contentType": "application/vnd.api+json; charset=utf-8", "types": ["html", "+json"]},
                {"contentType": "text/plain; charset=utf-8", "types": ["json", "text/*"]},
            ],
            private_payloads=[
                {"contentType": "application/problem+json", "types": ["application/*+json"]},
                {"contentType": "image/png", "types": ["text/*", "json"]},
                {"contentType": "application/x-www-form-urlencoded", "types": ["urlencoded"]},
            ],
        ),

        # 11. Train: lukeed/kleur (multi-file JS)
        dict(
            task_id="fs2-m3-kleur",
            split="train",
            repo="lukeed/kleur",
            lineage="lukeed/kleur-free-pseudo",
            source_language="javascript",
            source_file_map={"index.mjs": "index.mjs", "colors.mjs": "colors.mjs"},
            prompt_summary="Distill the multi-file ANSI color styling & nested-reset engine from lukeed/kleur into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: kleur_ansi_styler
CONTRACT:
- Applies chained ANSI SGR styles (`bold`, `dim`, `italic`, `underline`, `red`, `green`, `yellow`, `blue`, `cyan`, `bgRed`) to text, preserving outer style across nested closing codes when `enabled=True`, or returning plain text when `enabled=False`.
- Payload: `{"enabled": bool, "styles": [str...], "text": str}`. Output: `{"styled": str}`.

PROCEDURE wrap_style(text, open_code, close_code):
  SET open_seq = `\\x1b[{open_code}m`, close_seq = `\\x1b[{close_code}m`.
  IF close_seq occurs inside `text`: replace every occurrence of `close_seq` inside `text` with `close_seq + open_seq` so the outer style resumes cleanly!
  RETURN `open_seq + text + close_seq`.

PROCEDURE apply_styles(enabled, styles, text):
  IF not enabled: RETURN text.
  Apply each style in reverse (innermost first) or forward nesting order according to `styles` list (leftmost = outermost).
  RETURN styled string.

EDGE_CASES:
- Nested reset replacement ensures `red("a " + blue("b") + " c")` re-opens red after `\\x1b[39m`.
- `enabled=False` returns `text` untouched with zero escape sequences.
""",
            roundtrip_py=r'''CODES = {
    "bold": (1, 22), "dim": (2, 22), "italic": (3, 23), "underline": (4, 24),
    "red": (31, 39), "green": (32, 39), "yellow": (33, 39), "blue": (34, 39),
    "cyan": (36, 39), "bgRed": (41, 49),
}

def wrap(text: str, op: int, cl: int) -> str:
    o, c = f"\x1b[{op}m", f"\x1b[{cl}m"
    if c in text:
        text = text.replace(c, c + o)
    return o + text + c

def run_case(p):
    text = str(p["text"])
    if not p.get("enabled", True):
        return {"styled": text}
    for st in reversed(p["styles"]):
        op, cl = CODES[st]
        text = wrap(text, op, cl)
    return {"styled": text}
''',
            public_payloads=[
                {"enabled": True, "styles": ["bold", "red"], "text": "ERR"},
                {"enabled": False, "styles": ["bold", "green"], "text": "OK"},
            ],
            private_payloads=[
                {"enabled": True, "styles": ["red"], "text": "a \x1b[34mb\x1b[39m c"},
                {"enabled": True, "styles": ["bgRed", "underline", "cyan"], "text": "alert"},
            ],
        ),

        # 12. Train: lukeed/sade (multi-file JS)
        dict(
            task_id="fs2-m3-sade",
            split="train",
            repo="lukeed/sade",
            lineage="lukeed/sade-free-pseudo",
            source_language="javascript",
            source_file_map={"src/index.js": "src/index.js", "src/utils.js": "src/utils.js"},
            prompt_summary="Distill the multi-file CLI subcommand dispatcher & argument validator from lukeed/sade into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: sade_command_dispatcher
CONTRACT:
- Registers CLI commands defined by usage signatures like `"build <src> [dest]"` with aliases, default command, and option defaults.
- Dispatches an input `argv` list into matched command name, bound positional args, parsed options, or structured error.
- Payload: `{"commands": [{"usage": str, "aliases"?: [str], "default"?: bool, "options"?: {...}}], "argv": [str...]}`.

PROCEDURE parse_usage(usage):
  Split tokens: first token is command name; `<arg>` tokens are required positionals; `[arg]` tokens are optional positionals.

PROCEDURE dispatch(commands, argv):
  Parse `--key=val` / `--key val` / `--flag` options and positional tokens from `argv`.
  Match first positional against command name or alias; if none match, fall back to command marked `default=True` (keeping all positionals as args!).
  IF matched command has fewer positional args than required `<arg>` count -> RETURN `{ok: False, error: "insufficient_args"}`.
  Merge command default options with parsed flags and RETURN `{ok: True, command, args, opts}`.

EDGE_CASES:
- Alias resolution maps alias back to canonical command name.
- Missing required positional arguments MUST fail with `insufficient_args`.
""",
            roundtrip_py=r'''def parse_usage(usage: str):
    toks = usage.split()
    name = toks[0]
    req = sum(1 for t in toks[1:] if t.startswith("<") and t.endswith(">"))
    return name, req

def run_case(p):
    cmds = {}
    aliases = {}
    default_cmd = None
    for c in p["commands"]:
        name, req = parse_usage(c["usage"])
        entry = {"name": name, "req": req, "defaults": dict(c.get("options") or {})}
        cmds[name] = entry
        for al in c.get("aliases") or []:
            aliases[al] = name
        if c.get("default"):
            default_cmd = entry

    argv = p["argv"]
    pos = []
    opts = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            body = a[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                opts[k] = v
            elif i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                opts[body] = argv[i]
            else:
                opts[body] = True
        else:
            pos.append(a)
        i += 1

    target = None
    if pos and (pos[0] in cmds or pos[0] in aliases):
        cname = aliases.get(pos[0], pos[0])
        target = cmds[cname]
        args = pos[1:]
    elif default_cmd is not None:
        target = default_cmd
        args = pos
    else:
        return {"ok": False, "error": "unknown_command"}

    if len(args) < target["req"]:
        return {"ok": False, "error": "insufficient_args"}
    merged = {**target["defaults"], **opts}
    return {"ok": True, "command": target["name"], "args": args, "opts": merged}
''',
            public_payloads=[
                {
                    "commands": [
                        {"usage": "build <src> [dest]", "aliases": ["b"], "options": {"minify": False}},
                        {"usage": "serve [dir]", "default": True, "options": {"port": "3000"}},
                    ],
                    "argv": ["b", "src/app.js", "--minify"],
                },
                {
                    "commands": [{"usage": "build <src> <dest>"}],
                    "argv": ["build", "only_one"],
                },
            ],
            private_payloads=[
                {
                    "commands": [{"usage": "serve [dir]", "default": True, "options": {"port": "3000"}}],
                    "argv": ["public", "--port=8080"],
                },
                {
                    "commands": [{"usage": "clean"}],
                    "argv": ["unknown_cmd"],
                },
            ],
        ),

        # 13. Held-out Dev: mewwts/addict (multi-file Python)
        dict(
            task_id="fs2-m3-dev-addict",
            split="dev",
            repo="mewwts/addict",
            lineage="mewwts/addict-free-pseudo",
            source_language="python",
            source_file_map={"addict/__init__.py": "addict/__init__.py", "addict/addict.py": "addict/addict.py"},
            prompt_summary="Distill the multi-file recursive attribute dictionary with freeze/prune/to_dict semantics from mewwts/addict into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: addict_recursive_dict
CONTRACT:
- Recursive nested dictionary with auto-vivification, deep `update`, `freeze` (blocking missing-key writes/reads), and bottom-up `prune`.
- Payload: `{"initial": {...}, "ops": [...]}`. Output: `{"dict": {...}, "results": [...]}`.

PROCEDURE execute_ops(initial, ops):
  SET state = deep_copy(initial), frozen = False.
  FOR each op in `ops`:
    MATCH op.op:
      CASE "freeze": SET frozen = True.
      CASE "unfreeze": SET frozen = False.
      CASE "update": recursively merge nested dicts preserving untouched sibling keys.
      CASE "prune": post-order remove keys whose value is `{}` or `[]`.
      CASE "set": IF missing segment while `frozen`: EMIT `"KeyError"` without mutating; ELSE create intermediate `{}` and SET leaf.
      CASE "get": IF missing segment: EMIT `"KeyError"` IF `frozen` ELSE `{}`; ELSE EMIT value.
  RETURN `{dict: state, results}`.

EDGE_CASES:
- `prune` MUST run bottom-up so `{"a": {"b": {}}}` collapses to `{}`.
""",
            roundtrip_py=r'''import copy

def _deep_update(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)

def _prune(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            pv = _prune(v)
            if pv:
                out[k] = pv
        elif isinstance(v, list):
            if v:
                out[k] = v
        else:
            out[k] = v
    return out

def run_case(p):
    state = copy.deepcopy(p.get("initial") or {})
    frozen = False
    results = []
    for op in p["ops"]:
        kind = op["op"]
        if kind == "freeze":
            frozen = True
        elif kind == "unfreeze":
            frozen = False
        elif kind == "update":
            _deep_update(state, op["data"])
        elif kind == "prune":
            state = _prune(state)
        elif kind == "set":
            segs = op["path"].split(".")
            cur = state
            blocked = False
            for s in segs[:-1]:
                if s not in cur:
                    if frozen:
                        blocked = True
                        break
                    cur[s] = {}
                cur = cur[s]
            if blocked or (frozen and segs[-1] not in cur):
                results.append("KeyError")
            else:
                cur[segs[-1]] = op["value"]
                results.append("ok")
        elif kind == "get":
            segs = op["path"].split(".")
            cur = state
            missing = False
            for s in segs:
                if isinstance(cur, dict) and s in cur:
                    cur = cur[s]
                else:
                    missing = True
                    break
            if missing:
                results.append("KeyError" if frozen else {})
            else:
                results.append(cur)
    return {"dict": state, "results": results}
''',
            public_payloads=[
                {
                    "initial": {"a": {"x": 1}},
                    "ops": [
                        {"op": "set", "path": "a.b.c", "value": 42},
                        {"op": "update", "data": {"a": {"y": 2}}},
                        {"op": "get", "path": "a.b.c"},
                    ],
                },
                {
                    "initial": {"k": 1},
                    "ops": [
                        {"op": "freeze"},
                        {"op": "set", "path": "missing.x", "value": 9},
                        {"op": "set", "path": "k", "value": 2},
                    ],
                },
            ],
            private_payloads=[
                {
                    "initial": {"keep": 1, "empty": {"deep": {}}, "arr": []},
                    "ops": [{"op": "prune"}],
                },
                {
                    "initial": {},
                    "ops": [{"op": "get", "path": "a.b"}, {"op": "freeze"}, {"op": "get", "path": "a.b"}],
                },
            ],
        ),

        # 14. Held-out Dev: sindresorhus/strip-ansi (multi-file JS)
        dict(
            task_id="fs2-m3-dev-strip-ansi",
            split="dev",
            repo="sindresorhus/strip-ansi",
            lineage="sindresorhus/strip-ansi-free-pseudo",
            source_language="javascript",
            source_file_map={"index.js": "index.js", "index.d.ts": "index.d.ts"},
            prompt_summary="Distill the ANSI VT100/CSI/OSC escape sequence stripper from sindresorhus/strip-ansi into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: ansi_stripper
CONTRACT:
- Removes ANSI CSI and OSC escape codes from text. Input: `{"text": str}`; output: `{"clean": str, "stripped_count": int}`.

PROCEDURE strip_ansi(text):
  MATCH OSC (`ESC ] ... BEL|ST`) and CSI (`ESC [|0x9b params intermediates final`).
  SET matches = count of matched sequences; SET clean = text with matches removed.
  RETURN `{clean, stripped_count: matches}`.

EDGE_CASES:
- OSC-8 hyperlinks MUST strip both open and close sequences.
- Plain text MUST return unchanged with count 0.
""",
            roundtrip_py=r'''import re

ANSI_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|(?:\x1b\[|\x9b)[0-9:;<=>?]*[\x20-\x2f]*[\x40-\x7e]"
)

def run_case(p):
    s = str(p["text"])
    matches = ANSI_RE.findall(s)
    clean = ANSI_RE.sub("", s)
    return {"clean": clean, "stripped_count": len(matches)}
''',
            public_payloads=[
                {"text": "\x1b[31mError:\x1b[0m failed"},
                {"text": "\x1b]8;;https://example.com\x07Click\x1b]8;;\x07"},
            ],
            private_payloads=[
                {"text": "\x1b[1;38;5;208mOrange\x1b[22;39m plain"},
                {"text": "no escapes here"},
            ],
        ),

        # 15. Held-out Dev: developit/htm (multi-file JS)
        dict(
            task_id="fs2-m3-dev-htm",
            split="dev",
            repo="developit/htm",
            lineage="developit/htm-free-pseudo",
            source_language="javascript",
            source_file_map={
                "src/index.mjs": "src/index.mjs",
                "src/build.mjs": "src/build.mjs",
                "src/constants.mjs": "src/constants.mjs",
            },
            prompt_summary="Distill the multi-file hyperscript tagged-template parser from developit/htm into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: htm_template_parser
CONTRACT:
- Parses tagged templates `(statics, values)` into nested `{type, props, children}` nodes supporting interpolated tags/props, spread props, comments, and self-closing tags.
- Payload: `{"statics": [str...], "values": [...]}`. Output: `{"tree": <vnode or list>}`.

PROCEDURE parse_htm(statics, values):
  Interleave `statics` and slot markers; strip HTML comments `<!-- ... -->`.
  SET stack = [root_frame].
  FOR each tag token in stream:
    EMIT preceding non-whitespace text and slot values to top frame's children.
    IF closing tag `</...>`: pop top frame.
    ELSE:
      PARSE tag name (resolving slot if interpolated) and attributes:
        - `...slot`: merge spread dict into `props`.
        - `k=v`: strip quotes, resolve slot, SET `props[k] = val`.
        - bare `k`: SET `props[k] = True`.
      Append `{type, props, children}` to parent; IF NOT self-closing `/>`, push onto stack.
  RETURN single root child IF len == 1 ELSE children list.

EDGE_CASES:
- Interpolated tag `<${Comp} .../>` MUST resolve `type` from `values`.
""",
            roundtrip_py=r'''import re

SLOT_RE = re.compile(r"\x00SLOT(\d+)\x00")

def _resolve(s, values):
    m = SLOT_RE.fullmatch(s)
    if m:
        return values[int(m.group(1))]
    if "\x00SLOT" in s:
        return SLOT_RE.sub(lambda mm: str(values[int(mm.group(1))]), s)
    return s

def run_case(p):
    statics = p["statics"]
    values = p.get("values") or []
    buf = []
    for i, st in enumerate(statics):
        buf.append(st)
        if i < len(values):
            buf.append(f"\x00SLOT{i}\x00")
    src = re.sub(r"<!--[\s\S]*?-->", "", "".join(buf))
    root = {"children": []}
    stack = [root]
    pos = 0
    for m in re.finditer(r"<(/?)([^<>]+?)(/?)>", src):
        if m.start() > pos:
            chunk = src[pos:m.start()]
            # Split text and slots
            last = 0
            for sm in SLOT_RE.finditer(chunk):
                pre = chunk[last:sm.start()]
                if pre.strip():
                    stack[-1]["children"].append(pre)
                stack[-1]["children"].append(values[int(sm.group(1))])
                last = sm.end()
            rem = chunk[last:]
            if rem.strip():
                stack[-1]["children"].append(rem)
        pos = m.end()
        is_close, body, is_self = bool(m.group(1)), m.group(2).strip(), bool(m.group(3))
        if is_close:
            if len(stack) > 1:
                stack.pop()
            continue
        toks = re.findall(r'\.\.\.\x00SLOT\d+\x00|[A-Za-z0-9_$-]+=(?:"[^"]*"|\'[^\']*\'|\x00SLOT\d+\x00|[^\s]+)|[^\s]+', body)
        tag = _resolve(toks[0], values)
        props = {}
        for t in toks[1:]:
            if t.startswith("...\x00SLOT"):
                sp = _resolve(t[3:], values)
                if isinstance(sp, dict):
                    props.update(sp)
            elif "=" in t:
                k, v = t.split("=", 1)
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                props[k] = _resolve(v, values)
            else:
                props[t] = True
        node = {"type": tag, "props": props, "children": []}
        stack[-1]["children"].append(node)
        if not is_self:
            stack.append(node)
    ch = root["children"]
    return {"tree": ch[0] if len(ch) == 1 else ch}
''',
            public_payloads=[
                {"statics": ['<div id="app" disabled><span class=', ">", "</span></div>"], "values": ["hi", "world"]},
                {"statics": ["<", " ...", "/>"], "values": ["Card", {"title": "A", "n": 2}]},
            ],
            private_payloads=[
                {"statics": ["<ul><!-- ignore --><li>", "</li><li>", "</li></ul>"], "values": [1, 2]},
                {"statics": ["<input type='text' value=", " />"], "values": ["abc"]},
            ],
        ),

        # 16. Held-out Dev: gobwas/glob (multi-file Go)
        dict(
            task_id="fs2-m3-dev-gobwas-glob",
            split="dev",
            repo="gobwas/glob",
            lineage="gobwas/glob-free-pseudo",
            source_language="go",
            source_file_map={
                "glob.go": "glob.go",
                "parse.go": "parse.go",
                "match.go": "match.go",
                "syntax/lexer.go": "syntax/lexer.go",
            },
            prompt_summary="Distill the multi-file glob compiler & separator-aware matcher from gobwas/glob into concise lm.pseudo/free pseudocode.",
            spec_pseudo="""MODULE: gobwas_glob_matcher
CONTRACT:
- Compiles separator-aware glob patterns (`*`, `**`, `?`, `[a-z]`, `[!a-z]`, `{a,b}`, `\\escape`) and matches candidate strings.
- Payload: `{"pattern": str, "separators"?: [str...], "inputs": [str...]}`. Output: `{"matches": [bool...]}`.

PROCEDURE compile_glob(pattern, separators):
  FOR each token in `pattern`:
    IF `\\c`: EMIT escaped literal `c`.
    ELIF `**`: EMIT `.*` (crosses separators).
    ELIF `*`: EMIT `[^seps]*` (IF separators set ELSE `.*`).
    ELIF `?`: EMIT single non-separator char.
    ELIF `[...]` / `[!...]`: EMIT positive or negated character class.
    ELIF `{p1,p2,...}`: recursively compile nested brace alternatives as `(p1|p2|...)`.
  RETURN anchored regex `^...$`.

PROCEDURE match_all(pattern, separators, inputs):
  SET rx = compile_glob(pattern, separators).
  RETURN `[bool(rx.match(s)) for s in inputs]`.

EDGE_CASES:
- With separator `"/"`, `"a/*.go"` MUST NOT cross `/` whereas `"a/**/*.go"` MUST cross `/`.
""",
            roundtrip_py=r'''import re

def _glob_to_re(pat: str, seps: str) -> str:
    sep_cls = f"[^{re.escape(seps)}]" if seps else "."
    i, n = 0, len(pat)
    out = []
    while i < n:
        c = pat[i]
        if c == "\\" and i + 1 < n:
            out.append(re.escape(pat[i + 1]))
            i += 2
        elif c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                out.append(".*")
                i += 2
            else:
                out.append(sep_cls + "*")
                i += 1
        elif c == "?":
            out.append(sep_cls)
            i += 1
        elif c == "[":
            j = i + 1
            neg = False
            if j < n and pat[j] in ("!", "^"):
                neg = True
                j += 1
            body = []
            while j < n and pat[j] != "]":
                body.append(pat[j])
                j += 1
            out.append(("[^" if neg else "[") + "".join(body) + "]")
            i = j + 1
        elif c == "{":
            depth = 1
            j = i + 1
            parts = []
            cur = []
            while j < n and depth > 0:
                ch = pat[j]
                if ch == "{":
                    depth += 1
                    cur.append(ch)
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        parts.append("".join(cur))
                    else:
                        cur.append(ch)
                elif ch == "," and depth == 1:
                    parts.append("".join(cur))
                    cur = []
                else:
                    cur.append(ch)
                j += 1
            out.append("(?:" + "|".join(_glob_to_re(pt, seps) for pt in parts) + ")")
            i = j
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)

def run_case(p):
    seps = "".join(p.get("separators") or [])
    rx = re.compile("^" + _glob_to_re(p["pattern"], seps) + "$")
    return {"matches": [bool(rx.match(s)) for s in p["inputs"]]}
''',
            public_payloads=[
                {"pattern": "src/*.go", "separators": ["/"], "inputs": ["src/main.go", "src/sub/main.go", "src/a.txt"]},
                {"pattern": "src/**/*.{go,md}", "separators": ["/"], "inputs": ["src/a/b/c.go", "src/x/doc.md", "src/x/doc.py"]},
            ],
            private_payloads=[
                {"pattern": "log_[!0-9]?.txt", "separators": ["/"], "inputs": ["log_ab.txt", "log_1b.txt", "log_a.txt"]},
                {"pattern": "{api,web}/v?/health", "separators": ["/"], "inputs": ["api/v1/health", "web/v2/health", "api/v10/health"]},
            ],
        ),
    ]


def build_mode3_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    """Build all Mode 3 (`codebase_to_free_pseudo`) tasks: 12 train + 4 strictly disjoint dev."""
    train: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for spec in _build_all_specs():
        item = _make_distill_task(**spec)
        if spec["split"] == "train":
            train.append(item)
        else:
            dev.append(item)
    return train, dev
