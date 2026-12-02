#!/usr/bin/env python3
"""Track C specs for Wave 34 (`wave34-security-audit-crypto`):
Real-OSS Security Sanitization, Parser Differentials & Auth/Crypto Edge Cases
across 6 languages (TypeScript/JS, Python, Go, Rust, PHP, Ruby) — 54 train /
12 eval = 66 rows across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave34_systems_protocols_security import (
    TRACK_C_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# TYPESCRIPT / NODE (9 train + 2 eval): ericnorris/striptags,
#   tsndr/cloudflare-worker-jwt, pillarjs/encodeurl (eval)
# ===========================================================================

def _build_ts_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: ericnorris/striptags (MIT) — HTML/XSS tag-stripping state machine (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "ericnorris/striptags"
    st_main = read_repo_file("typescript", repo1, "src/striptags.ts")
    st_states = read_repo_file("typescript", repo1, "src/states.ts")

    def st_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/striptags.ts": st_main,
            "src/states.ts": st_states,
            "driver.ts": driver_ts,
        }

    # C-ts-01 (exec): Stripping nested/malformed tags, comments, and stray delimiters
    _safe_add(train, errors, "w34_c_ts_striptags_01", lambda: build_exec_row(
        task_id="w34_c_ts_striptags_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/striptags.ts", "src/states.ts"],
        workspace_files=st_ws("""import striptags from "./src/striptags";

const c1 = striptags("<p>hello <b>world</b></p>");
const c2 = striptags("<script>alert(1)</script>safe");
const c3 = striptags("<!-- comment <b>hidden</b> -->ok");
const c4 = striptags("a < b && c > d");
const c5 = striptags('<a title="1 > 0">link</a>');
console.log(JSON.stringify({ c1, c2, c3, c4, c5 }));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with string keys `c1`, `c2`, `c3`, `c4`, `c5`.',
        subtopic="ts_html_striptags_basic",
    ))

    # C-ts-02 (exec): Allowlist vs disallowlist tag filtering & mixed-case tags
    _safe_add(train, errors, "w34_c_ts_striptags_02", lambda: build_exec_row(
        task_id="w34_c_ts_striptags_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/striptags.ts", "src/states.ts"],
        workspace_files=st_ws("""import striptags from "./src/striptags";

const sample = "<P>hi <B>bold</B> <ScRiPt>x()</ScRiPt> <img src='x'></P>";
const allow = striptags(sample, { allowedTags: new Set(["b", "p"]) });
const disallow = striptags(sample, { disallowedTags: new Set(["script", "img"]) });
const replaced = striptags("<div>one</div><span>two</span>", { tagReplacementText: " " });
console.log(JSON.stringify({ allow, disallow, replaced }));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with string keys `allow`, `disallow`, `replaced`.',
        subtopic="ts_html_allow_disallow_case",
    ))

    # C-ts-03 (exec): Streaming chunked StateMachine across split tag & quoted attribute boundaries
    _safe_add(train, errors, "w34_c_ts_striptags_03", lambda: build_exec_row(
        task_id="w34_c_ts_striptags_03",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/striptags.ts", "src/states.ts"],
        workspace_files=st_ws("""import { StateMachine } from "./src/striptags";

const sm = new StateMachine({ allowedTags: new Set(["em"]) });
const chunks = ["hi <scr", "ipt data='a>b'>", "bad", "</scri", "pt><em data='x<y'>ok</em>"];
const outs = chunks.map((c) => sm.consume(c));
console.log(JSON.stringify({ chunk_outputs: outs, combined: outs.join("") }));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with keys `chunk_outputs` (list of 5 strings), `combined` (string).',
        subtopic="ts_html_streaming_state_machine",
    ))

    # C-ts-04 (bugfix): Missing case-folding in tag allow/disallow check in src/states.ts
    _safe_add(train, errors, "w34_c_ts_striptags_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_ts_striptags_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/striptags.ts", "src/states.ts"],
        clean_workspace_files=st_ws("""import striptags from "./src/striptags";

const out = striptags("<SCRIPT>x</SCRIPT><B>ok</B>", { disallowedTags: new Set(["script"]) });
if (out !== "x<B>ok</B>") {
  console.error("Mixed-case script tag bypassed disallowlist:", out);
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="src/states.ts",
        bug_old="    private isNameBufferAnAllowedTag(): boolean {\n        const tagName = this.nameBuffer.toLowerCase();",
        bug_new="    private isNameBufferAnAllowedTag(): boolean {\n        const tagName = this.nameBuffer;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_striptags_case_bypass_bugfix",
    ))

    # C-ts-05 (bugfix): Plaintext '>' encoding bypass in InPlaintextState in src/states.ts
    _safe_add(train, errors, "w34_c_ts_striptags_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_ts_striptags_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/striptags.ts", "src/states.ts"],
        clean_workspace_files=st_ws("""import striptags from "./src/striptags";

const out = striptags("1 < 2 && 3 > 1");
if (out !== "1 &lt; 2 && 3 &gt; 1") {
  console.error("Plaintext delimiter encoding failed:", out);
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="src/states.ts",
        bug_old="        } else if (character == TAG_END && this.options.encodePlaintextTagDelimiters) {\n            return ENCODED_TAG_END;\n        }",
        bug_new="        } else if (character == TAG_END && !this.options.encodePlaintextTagDelimiters) {\n            return ENCODED_TAG_END;\n        }",
        run_config={"entry": "driver.ts"},
        subtopic="ts_striptags_delimiter_encode_bugfix",
    ))

    # --- Train Repo 2: tsndr/cloudflare-worker-jwt (MIT) — WebCrypto JWT/HMAC verifier (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "tsndr/cloudflare-worker-jwt"
    jwt_idx = read_repo_file("typescript", repo2, "src/index.ts")
    jwt_utl = read_repo_file("typescript", repo2, "src/utils.ts")

    def jwt_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/index.ts": jwt_idx,
            "src/utils.ts": jwt_utl,
            "driver.ts": driver_ts,
        }

    jwt_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # C-ts-06 (exec): HS256 sign/verify + alg=none downgrade rejection + tampered payload rejection
    _safe_add(train, errors, "w34_c_ts_jwt_06", lambda: build_exec_row(
        task_id="w34_c_ts_jwt_06",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/index.ts", "src/utils.ts"],
        workspace_files=jwt_ws("""import jwt from "./src/index";

async function main() {
  const secret = "s3cr3t-hmac-key";
  const tok = await jwt.sign({ sub: "alice", role: "user", iat: 1700000000 }, secret, { algorithm: "HS256" });
  const ok = await jwt.verify(tok, secret, { algorithm: "HS256" });
  const wrongKey = await jwt.verify(tok, "other-key", { algorithm: "HS256" });
  const noneTok = await jwt.sign({ sub: "admin", iat: 1700000000 }, undefined, { algorithm: "none" });
  const algDowngrade = await jwt.verify(noneTok, secret, { algorithm: "HS256" });
  const parts = tok.split(".");
  const tamperedPayload = Buffer.from(JSON.stringify({ sub: "admin", role: "root", iat: 1700000000 })).toString("base64url");
  const tampered = `${parts[0]}.${tamperedPayload}.${parts[2]}`;
  const tamperRes = await jwt.verify(tampered, secret, { algorithm: "HS256" });
  console.log(JSON.stringify({
    valid_ok: Boolean(ok),
    valid_sub: (ok?.payload as any)?.sub ?? null,
    wrong_key_rejected: wrongKey === undefined,
    alg_none_rejected: algDowngrade === undefined,
    tampered_rejected: tamperRes === undefined,
  }));
}
main();
"""),
        run_config=jwt_cfg,
        schema_description='JSON object with keys `valid_ok` (bool), `valid_sub` (string), `wrong_key_rejected` (bool), `alg_none_rejected` (bool), `tampered_rejected` (bool).',
        subtopic="ts_jwt_hmac_alg_none",
    ))

    # C-ts-07 (exec): JWT exp / nbf / clockTolerance verification semantics
    _safe_add(train, errors, "w34_c_ts_jwt_07", lambda: build_exec_row(
        task_id="w34_c_ts_jwt_07",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/index.ts", "src/utils.ts"],
        workspace_files=jwt_ws("""import jwt from "./src/index";

async function main() {
  const secret = "clock-key";
  const now = Math.floor(Date.now() / 1000);
  const expiredTok = await jwt.sign({ sub: "old", iat: now - 100, exp: now - 10 }, secret, "HS256");
  const futureTok = await jwt.sign({ sub: "future", iat: now, nbf: now + 60, exp: now + 300 }, secret, "HS256");
  const activeTok = await jwt.sign({ sub: "now", iat: now - 5, nbf: now - 5, exp: now + 300 }, secret, "HS256");

  async function checkErr(tok: string, tol: number): Promise<string> {
    try {
      const r = await jwt.verify(tok, secret, { algorithm: "HS256", clockTolerance: tol, throwError: true });
      return r ? "OK" : "NONE";
    } catch (e: any) {
      return String(e.message);
    }
  }
  console.log(JSON.stringify({
    expired_strict: await checkErr(expiredTok, 0),
    expired_with_tol30: await checkErr(expiredTok, 30),
    future_strict: await checkErr(futureTok, 0),
    active_strict: await checkErr(activeTok, 0),
  }));
}
main();
"""),
        run_config=jwt_cfg,
        schema_description='JSON object with keys `expired_strict`, `expired_with_tol30`, `future_strict`, `active_strict` (status strings).',
        subtopic="ts_jwt_exp_nbf_tolerance",
    ))

    # C-ts-08 (bugfix): Header alg mismatch check removed -> alg=none confusion bypass in src/index.ts
    _safe_add(train, errors, "w34_c_ts_jwt_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_ts_jwt_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/index.ts", "src/utils.ts"],
        clean_workspace_files=jwt_ws("""import jwt from "./src/index";

async function main() {
  const secret = "k123";
  const tokHS256 = await jwt.sign({ sub: "u", iat: 1700000000 }, secret, "HS256");
  const confused = await jwt.verify(tokHS256, secret, "none");
  if (confused !== undefined) {
    console.error("Algorithm confusion: HS256 token accepted under alg=none!");
    process.exit(1);
  }
  const ok = await jwt.verify(tokHS256, secret, "HS256");
  if (!ok) {
    console.error("Valid HS256 token rejected");
    process.exit(1);
  }
  console.log("WAVE34_PASS");
}
main();
"""),
        bug_file="src/index.ts",
        bug_old='        if (decodedToken.header?.alg !== options.algorithm)\n            throw new Error("INVALID_SIGNATURE")',
        bug_new='        if (decodedToken.header?.alg === "BROKEN_NEVER")\n            throw new Error("INVALID_SIGNATURE")',
        run_config=jwt_cfg,
        subtopic="ts_jwt_alg_confusion_bugfix",
    ))

    # C-ts-09 (bugfix): JWT expiration check inverted in src/index.ts
    _safe_add(train, errors, "w34_c_ts_jwt_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_ts_jwt_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/index.ts", "src/utils.ts"],
        clean_workspace_files=jwt_ws("""import jwt from "./src/index";

async function main() {
  const secret = "exp-key";
  const now = Math.floor(Date.now() / 1000);
  const expired = await jwt.sign({ sub: "a", iat: now - 100, exp: now - 5 }, secret, "HS256");
  const valid = await jwt.sign({ sub: "b", iat: now - 5, exp: now + 300 }, secret, "HS256");
  if (await jwt.verify(expired, secret, "HS256") !== undefined) {
    console.error("Expired JWT was accepted!");
    process.exit(1);
  }
  if (!(await jwt.verify(valid, secret, "HS256"))) {
    console.error("Valid JWT was rejected!");
    process.exit(1);
  }
  console.log("WAVE34_PASS");
}
main();
"""),
        bug_file="src/index.ts",
        bug_old='            if (decodedToken.payload.exp && (now - decodedToken.payload.exp) >= (options.clockTolerance ?? 0))\n                throw new Error("EXPIRED")',
        bug_new='            if (decodedToken.payload.exp && (decodedToken.payload.exp - now) >= (options.clockTolerance ?? 0))\n                throw new Error("EXPIRED")',
        run_config=jwt_cfg,
        subtopic="ts_jwt_exp_check_bugfix",
    ))

    # --- Eval Repo: pillarjs/encodeurl (MIT) — RFC 3986 safe URL encoder (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "pillarjs/encodeurl"
    eu_idx = read_repo_file("typescript", repo3, "src/index.ts")

    # C-ts-eval-01 (exec): Preserving valid %XX while escaping bare %, angle brackets, quotes, control chars & surrogates
    _safe_add(eval_, errors, "w34_c_ts_encodeurl_eval_01", lambda: build_exec_row(
        task_id="w34_c_ts_encodeurl_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo3,
        oss_files=["src/index.ts"],
        workspace_files={
            "src/index.ts": eu_idx,
            "driver.ts": """import { encodeUrl } from "./src/index";

console.log(JSON.stringify({
  already_encoded: encodeUrl("https://ex.io/a%20b?x=%2F1"),
  bare_percent: encodeUrl("/search?q=100%pure&v=%ZZ"),
  xss_chars: encodeUrl('/p/<script>"x"`y`'),
  ctrl_crlf: encodeUrl("/redir\\r\\nSet-Cookie: a=1"),
  unpaired_surrogate: encodeUrl("/u/\\uD800/end"),
}));
""",
        },
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with string keys `already_encoded`, `bare_percent`, `xss_chars`, `ctrl_crlf`, `unpaired_surrogate`.',
        subtopic="ts_encodeurl_edge_cases",
    ))

    # C-ts-eval-02 (bugfix): Angle brackets / quotes missing from ENCODE_CHARS_REGEXP in src/index.ts
    _safe_add(eval_, errors, "w34_c_ts_encodeurl_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_ts_encodeurl_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo3,
        oss_files=["src/index.ts"],
        clean_workspace_files={
            "src/index.ts": eu_idx,
            "driver.ts": """import { encodeUrl } from "./src/index";

const got = encodeUrl('/go?x=<img src="1">');
if (got.includes("<") || got.includes(">") || got.includes('"')) {
  console.error("Unsafe HTML characters left unencoded in URL:", got);
  process.exit(1);
}
if (encodeUrl("/a%20b") !== "/a%20b") {
  console.error("Valid percent-encoding was double-encoded");
  process.exit(1);
}
console.log("WAVE34_PASS");
""",
        },
        bug_file="src/index.ts",
        bug_old='  /(?:[\\x00-\\x20"<>`{}\\x7F-\\uFFFF]+|%+(?![0-9A-Fa-f]{2})){1,1024}/g;',
        bug_new='  /(?:[\\x00-\\x20`{}\\x7F-\\uFFFF]+|%+(?![0-9A-Fa-f]{2})){1,1024}/g;',
        run_config={"entry": "driver.ts"},
        subtopic="ts_encodeurl_xss_chars_bugfix",
    ))


# ===========================================================================
# PYTHON (9 train + 2 eval): sunu/url-normalizer, susam/mintotp,
#                            ksze/filename-sanitizer (eval)
# ===========================================================================

def _build_python_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: sunu/url-normalizer (MIT) — RFC 3986 URL normalizer (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "sunu/url-normalizer"
    un_init = read_repo_file("python", repo1, "normalizer/__init__.py")
    un_norm = read_repo_file("python", repo1, "normalizer/normalizer.py")
    un_utl = read_repo_file("python", repo1, "normalizer/utils.py")

    def un_ws(driver_py: str) -> dict[str, str]:
        return {
            "normalizer/__init__.py": un_init,
            "normalizer/normalizer.py": un_norm,
            "normalizer/utils.py": un_utl,
            "driver.py": driver_py,
        }

    # C-py-01 (exec): Path traversal dot-segment collapse, double slash, default ports, case normalization
    _safe_add(train, errors, "w34_c_py_urlnorm_01", lambda: build_exec_row(
        task_id="w34_c_py_urlnorm_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["normalizer/__init__.py", "normalizer/normalizer.py", "normalizer/utils.py"],
        workspace_files=un_ws("""import json
from normalizer import normalize_url

print(json.dumps({
    "dot_collapse": normalize_url("HTTPS://EXAMPLE.COM:443/a/b/../c/./d"),
    "proto_rel": normalize_url("//sub.Example.Org:80//x//y#frag"),
    "keep_port": normalize_url("http://example.com:8080/api"),
    "invalid_url": normalize_url("not a url at all"),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `dot_collapse`, `proto_rel`, `keep_port`, `invalid_url` (string or null).',
        subtopic="py_url_dot_port_normalizer",
    ))

    # C-py-02 (exec): Preserving encoded %2f/%3f/%23 delimiters vs unquoting safe characters + query sorting
    _safe_add(train, errors, "w34_c_py_urlnorm_02", lambda: build_exec_row(
        task_id="w34_c_py_urlnorm_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["normalizer/__init__.py", "normalizer/normalizer.py", "normalizer/utils.py"],
        workspace_files=un_ws("""import json
from normalizer import normalize_url

print(json.dumps({
    "enc_slash": normalize_url("https://api.test/files/a%2fb%3fc%23d"),
    "sorted_query": normalize_url("https://api.test/search?z=1&a=2&m=hello%20world", extra_query_args=[("b", "3")]),
    "keep_frag": normalize_url("https://api.test/doc#sec1", drop_fragments=False),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with string keys `enc_slash`, `sorted_query`, `keep_frag`.',
        subtopic="py_url_reserved_pct_query",
    ))

    # C-py-03 (exec): Traversal clamping at root + auth credentials preservation + trailing dot host
    _safe_add(train, errors, "w34_c_py_urlnorm_03", lambda: build_exec_row(
        task_id="w34_c_py_urlnorm_03",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["normalizer/__init__.py", "normalizer/normalizer.py", "normalizer/utils.py"],
        workspace_files=un_ws("""import json
from normalizer import normalize_url

print(json.dumps({
    "root_clamp": normalize_url("https://safe.example/../../../../etc/passwd"),
    "trailing_dot": normalize_url("https://Example.COM.:443/v1"),
    "with_auth": normalize_url("http://user:pw@HOST.LOCAL:80/panel"),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with string keys `root_clamp`, `trailing_dot`, `with_auth`.',
        subtopic="py_url_traversal_auth_host",
    ))

    # C-py-04 (bugfix): Missing double-leading-slash normalization in normalizer.py
    _safe_add(train, errors, "w34_c_py_urlnorm_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_py_urlnorm_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["normalizer/__init__.py", "normalizer/normalizer.py", "normalizer/utils.py"],
        clean_workspace_files=un_ws("""import sys
from normalizer import normalize_url

got = normalize_url("https://example.com//evil.com/path")
if got != "https://example.com/evil.com/path":
    print(f"Double leading slash not collapsed: {got!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="normalizer/normalizer.py",
        bug_old='    if path.startswith("//"):\n        path = "/" + path.lstrip("/")',
        bug_new='    if path.startswith("///"):\n        path = "/" + path.lstrip("/")',
        run_config={"entry": "driver.py"},
        subtopic="py_urlnorm_double_slash_bugfix",
    ))

    # C-py-05 (bugfix): Reserved %2f decoded into literal slash (path differential) in normalizer.py
    _safe_add(train, errors, "w34_c_py_urlnorm_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_py_urlnorm_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["normalizer/__init__.py", "normalizer/normalizer.py", "normalizer/utils.py"],
        clean_workspace_files=un_ws("""import sys
from normalizer import normalize_url

got = normalize_url("https://example.com/item/foo%2fbar")
if got != "https://example.com/item/foo%2Fbar":
    print(f"Encoded slash was unquoted: {got!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="normalizer/normalizer.py",
        bug_old="    for reserved in ('2f', '2F', '3f', '3F', '23'):",
        bug_new="    for reserved in ('3f', '3F', '23'):",
        run_config={"entry": "driver.py"},
        subtopic="py_urlnorm_encoded_slash_bugfix",
    ))

    # --- Train Repo 2: susam/mintotp (MIT) — RFC 4226 / RFC 6238 HOTP/TOTP (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "susam/mintotp"
    mt_py = read_repo_file("python", repo2, "mintotp.py")

    # C-py-06 (exec): RFC 4226 official HOTP test vectors + SHA-256 8-digit TOTP
    _safe_add(train, errors, "w34_c_py_mintotp_06", lambda: build_exec_row(
        task_id="w34_c_py_mintotp_06",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mintotp.py"],
        workspace_files={
            "mintotp.py": mt_py,
            "driver.py": """import json
import mintotp

# RFC 4226 secret "12345678901234567890" in base32
secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
rfc_vecs = [mintotp.hotp(secret, c, digits=6, digest="sha1") for c in range(5)]
sha256_8 = mintotp.hotp(secret, 59 // 30, digits=8, digest="sha256")
unpadded = mintotp.hotp("JBSWY3DPEHPK3PXP", 42)
print(json.dumps({
    "rfc4226_0_to_4": rfc_vecs,
    "sha256_8digit": sha256_8,
    "unpadded_c42": unpadded,
}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `rfc4226_0_to_4` (list of 5 strings), `sha256_8digit` (string), `unpadded_c42` (string).',
        subtopic="py_mintotp_rfc4226_vectors",
    ))

    # C-py-07 (exec): Constant-time HMAC OTP verification with +/-1 time-step drift window
    _safe_add(train, errors, "w34_c_py_mintotp_07", lambda: build_exec_row(
        task_id="w34_c_py_mintotp_07",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mintotp.py"],
        workspace_files={
            "mintotp.py": mt_py,
            "driver.py": """import hmac, json
import mintotp

secret = "MFRGGZDFMZTWQ2LK"
step = 1700000000 // 30
code_prev = mintotp.hotp(secret, step - 1)
code_cur = mintotp.hotp(secret, step)
code_old = mintotp.hotp(secret, step - 2)

def verify_window(code: str, cur_step: int, window: int = 1) -> bool:
    matched = False
    for delta in range(-window, window + 1):
        cand = mintotp.hotp(secret, cur_step + delta)
        matched |= hmac.compare_digest(code, cand)
    return matched

print(json.dumps({
    "code_cur": code_cur,
    "prev_accepted": verify_window(code_prev, step),
    "cur_accepted": verify_window(code_cur, step),
    "old_rejected": not verify_window(code_old, step),
    "leading_zero_preserved": len(code_cur) == 6,
}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `code_cur` (string), `prev_accepted` (bool), `cur_accepted` (bool), `old_rejected` (bool), `leading_zero_preserved` (bool).',
        subtopic="py_mintotp_consttime_window",
    ))

    # C-py-08 (bugfix): Dynamic truncation sign-bit mask (0x7fffffff) missing in mintotp.py
    _safe_add(train, errors, "w34_c_py_mintotp_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_py_mintotp_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mintotp.py"],
        clean_workspace_files={
            "mintotp.py": mt_py,
            "driver.py": """import sys
import mintotp

secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
expected = ["755224", "287082", "359152", "969429", "338314"]
got = [mintotp.hotp(secret, i) for i in range(5)]
if got != expected:
    print(f"HOTP mismatch: {got} != {expected}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
""",
        },
        bug_file="mintotp.py",
        bug_old="    binary = struct.unpack('>L', mac[offset:offset+4])[0] & 0x7fffffff",
        bug_new="    binary = struct.unpack('>L', mac[offset:offset+4])[0] & 0xffffffff",
        run_config={"entry": "driver.py"},
        subtopic="py_mintotp_truncation_mask_bugfix",
    ))

    # C-py-09 (bugfix): Base32 padding calculation off-by-one for unpadded secrets in mintotp.py
    _safe_add(train, errors, "w34_c_py_mintotp_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_py_mintotp_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mintotp.py"],
        clean_workspace_files={
            "mintotp.py": mt_py,
            "driver.py": """import sys
import mintotp

# 10-char unpadded base32 secret ("hello!" -> NBSWY3DPEE)
got = mintotp.hotp("nbswy3dpee", 1)
if got != "985280":
    print(f"Unpadded secret mismatch: {got!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
""",
        },
        bug_file="mintotp.py",
        bug_old="    key = base64.b32decode(key.upper() + '=' * ((8 - len(key)) % 8))",
        bug_new="    key = base64.b32decode(key.upper())",
        run_config={"entry": "driver.py"},
        subtopic="py_mintotp_b32_padding_bugfix",
    ))

    # --- Eval Repo: ksze/filename-sanitizer (BSD-2-Clause) — Cross-FS filename sanitizer (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "ksze/filename-sanitizer"
    fs_init = read_repo_file("python", repo3, "filename_sanitizer/__init__.py")

    def fs_ws(driver_py: str) -> dict[str, str]:
        return {
            "filename_sanitizer/__init__.py": fs_init,
            "driver.py": driver_py,
        }

    # C-py-eval-01 (exec): Traversal slashes, null/control bytes, Windows reserved names, trailing dot/space
    _safe_add(eval_, errors, "w34_c_py_fnsan_eval_01", lambda: build_exec_row(
        task_id="w34_c_py_fnsan_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["filename_sanitizer/__init__.py"],
        workspace_files=fs_ws("""import json
from filename_sanitizer import sanitize_path_fragment

bad_rep = False
try:
    sanitize_path_fragment("ok", replacement="/")
except ValueError:
    bad_rep = True

print(json.dumps({
    "traversal": sanitize_path_fragment("../../etc/passwd"),
    "null_ctrl": sanitize_path_fragment("rep\\x00ort\\n:1*?.txt"),
    "reserved_con": sanitize_path_fragment("CON"),
    "trailing_dots": sanitize_path_fragment("report.txt.. "),
    "bad_replacement_rejected": bad_rep,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `traversal` (string), `null_ctrl` (string), `reserved_con` (string), `trailing_dots` (string), `bad_replacement_rejected` (bool).',
        subtopic="py_fnsan_traversal_reserved",
    ))

    # C-py-eval-02 (bugfix): Trailing dot/space sanitization loop broken in filename_sanitizer/__init__.py
    _safe_add(eval_, errors, "w34_c_py_fnsan_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_py_fnsan_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["filename_sanitizer/__init__.py"],
        clean_workspace_files=fs_ws("""import sys
from filename_sanitizer import sanitize_path_fragment

g1 = sanitize_path_fragment("secret.txt..", replacement="")
g2 = sanitize_path_fragment("report   ", replacement="")
if g1.endswith(".") or g1.endswith(" ") or g2.endswith(".") or g2.endswith(" "):
    print(f"Trailing dot/space survived: {g1!r}, {g2!r}", file=sys.stderr)
    sys.exit(1)
if g1 != "secret.txt" or g2 != "report":
    print(f"Unexpected sanitized output: {g1!r}, {g2!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="filename_sanitizer/__init__.py",
        bug_old="            while (sanitized_fragment.endswith('.') or sanitized_fragment.endswith(' ')):\n                sanitized_fragment = sanitized_fragment[:-1] + replacement",
        bug_new="            if (sanitized_fragment.endswith('.') or sanitized_fragment.endswith(' ')):\n                sanitized_fragment = sanitized_fragment[:-1] + replacement",
        run_config={"entry": "driver.py"},
        subtopic="py_fnsan_trailing_dot_bugfix",
    ))


# ===========================================================================
# GO (9 train + 2 eval): alessio/shellescape, mattn/go-zglob, ryanuber/go-glob (eval)
# ===========================================================================

def _build_go_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: alessio/shellescape (MIT) — POSIX shell quoting & control stripping (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "alessio/shellescape"
    se_go = read_repo_file("go", repo1, "shellescape.go")
    se_mod = "module wave34se\n\ngo 1.24\n"

    def se_ws(main_go: str) -> dict[str, str]:
        return {"go.mod": se_mod, "shellescape/shellescape.go": se_go, "cmd/main.go": main_go}

    # C-go-01 (exec): POSIX shell quoting of command-injection metacharacters, single quotes, empty strings
    _safe_add(train, errors, "w34_c_go_shellesc_01", lambda: build_exec_row(
        task_id="w34_c_go_shellesc_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["shellescape.go"],
        workspace_files=se_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34se/shellescape"
)

func main() {
\tout := map[string]any{
\t\t"empty":     shellescape.Quote(""),
\t\t"safe":      shellescape.Quote("file_01-a.txt"),
\t\t"semicolon": shellescape.Quote("a;id"),
\t\t"squote":    shellescape.Quote("it's$(x)"),
\t\t"cmd":       shellescape.QuoteCommand([]string{"grep", "-F", "a'b;c", "/var/log/app.log"}),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with string keys `empty`, `safe`, `semicolon`, `squote`, `cmd`.',
        subtopic="go_shellescape_quoting",
    ))

    # C-go-02 (exec): StripUnsafe control-char removal & StripSpaces
    _safe_add(train, errors, "w34_c_go_shellesc_02", lambda: build_exec_row(
        task_id="w34_c_go_shellesc_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["shellescape.go"],
        workspace_files=se_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34se/shellescape"
)

func main() {
\traw := "ok\\x1b[31m\\x00\\x07hi\\tthere\\n"
\tout := map[string]any{
\t\t"strip_unsafe": shellescape.StripUnsafe(raw),
\t\t"strip_spaces": shellescape.StripSpaces("a b\\tc\\nd"),
\t\t"chained":      shellescape.Quote(shellescape.StripUnsafe("rm\\x00 -rf 'x'")),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with string keys `strip_unsafe`, `strip_spaces`, `chained`.',
        subtopic="go_shellescape_strip_control",
    ))

    # C-go-03 (exec): Null-delimited ScanTokens safe argv parsing
    _safe_add(train, errors, "w34_c_go_shellesc_03", lambda: build_exec_row(
        task_id="w34_c_go_shellesc_03",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["shellescape.go"],
        workspace_files=se_ws("""package main

import (
\t"bufio"
\t"bytes"
\t"encoding/json"
\t"fmt"
\t"wave34se/shellescape"
)

func main() {
\tdata := []byte("alpha\\x00beta;gamma\\x00it's\\x00tail")
\tsc := bufio.NewScanner(bytes.NewReader(data))
\tsc.Split(shellescape.ScanTokens)
\tvar toks []string
\tfor sc.Scan() {
\t\ttoks = append(toks, sc.Text())
\t}
\tout := map[string]any{
\t\t"tokens": toks,
\t\t"quoted": shellescape.QuoteCommand(toks),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `tokens` (list of strings), `quoted` (string).',
        subtopic="go_shellescape_null_tokens",
    ))

    # C-go-04 (bugfix): Single-quote breakout escape defect in shellescape.go
    _safe_add(train, errors, "w34_c_go_shellesc_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_go_shellesc_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["shellescape.go"],
        clean_workspace_files=se_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34se/shellescape"
)

func main() {
\tgot := shellescape.Quote("a'b")
\twant := `'a'"'"'b'`
\tif got != want {
\t\tfmt.Printf("Quote mismatch: got=%s want=%s\\n", got, want)
\t\tos.Exit(1)
\t}
\tif shellescape.Quote("") != "''" {
\t\tfmt.Println("Empty quote wrong")
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="shellescape/shellescape.go",
        bug_old="\tif pattern.MatchString(s) {\n\t\treturn \"'\" + strings.ReplaceAll(s, \"'\", \"'\\\"'\\\"'\") + \"'\"\n\t}",
        bug_new="\tif pattern.MatchString(s) {\n\t\treturn \"'\" + s + \"'\"\n\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_shellescape_squote_bugfix",
    ))

    # C-go-05 (bugfix): StripUnsafe keeps non-printable control bytes in shellescape.go
    _safe_add(train, errors, "w34_c_go_shellesc_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_go_shellesc_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["shellescape.go"],
        clean_workspace_files=se_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34se/shellescape"
)

func main() {
\tgot := shellescape.StripUnsafe("safe\\x00\\x07\\x1btext")
\tif got != "safetext" {
\t\tfmt.Printf("Control bytes survived: %q\\n", got)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="shellescape/shellescape.go",
        bug_old="\t\tif unicode.IsPrint(r) {\n\t\t\treturn r\n\t\t}\n\n\t\treturn -1",
        bug_new="\t\tif !unicode.IsPrint(r) {\n\t\t\treturn r\n\t\t}\n\n\t\treturn -1",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_shellescape_stripunsafe_bugfix",
    ))

    # --- Train Repo 2: mattn/go-zglob (MIT) — Globstar/ACL path matcher (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "mattn/go-zglob"
    zg_go = read_repo_file("go", repo2, "zglob.go")
    fw_go = read_repo_file("go", repo2, "fastwalk/fastwalk.go")
    fw_ux = read_repo_file("go", repo2, "fastwalk/fastwalk_unix.go")
    fw_in = read_repo_file("go", repo2, "fastwalk/fastwalk_dirent_ino.go")
    zg_mod = "module github.com/mattn/go-zglob\n\ngo 1.24\n"

    def zg_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": zg_mod,
            "zglob.go": zg_go,
            "fastwalk/fastwalk.go": fw_go,
            "fastwalk/fastwalk_unix.go": fw_ux,
            "fastwalk/fastwalk_dirent_ino.go": fw_in,
            "cmd/main.go": main_go,
        }

    # C-go-06 (exec): ACL path matching with **, *, ?, brace alternations, and traversal boundary
    _safe_add(train, errors, "w34_c_go_zglob_06", lambda: build_exec_row(
        task_id="w34_c_go_zglob_06",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["zglob.go", "fastwalk/fastwalk.go", "fastwalk/fastwalk_unix.go", "fastwalk/fastwalk_dirent_ino.go"],
        workspace_files=zg_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"github.com/mattn/go-zglob"
)

func m(pat, s string) bool {
\tok, err := zglob.Match(pat, s)
\tif err != nil {
\t\tpanic(err)
\t}
\treturn ok
}

func main() {
\tout := map[string]any{
\t\t"star_same_dir":   m("/api/*.json", "/api/users.json"),
\t\t"star_no_slash":   m("/api/*.json", "/api/v1/users.json"),
\t\t"globstar_nested": m("/api/**/*.json", "/api/v1/v2/users.json"),
\t\t"brace_match":     m("/static/*.{png,jpg}", "/static/logo.png"),
\t\t"brace_miss":      m("/static/*.{png,jpg}", "/static/app.js"),
\t\t"traversal_miss":  m("/public/**", "/private/secret"),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with boolean keys `star_same_dir`, `star_no_slash`, `globstar_nested`, `brace_match`, `brace_miss`, `traversal_miss`.',
        subtopic="go_zglob_acl_patterns",
    ))

    # C-go-07 (exec): Character classes, negation, and compiled matcher reuse
    _safe_add(train, errors, "w34_c_go_zglob_07", lambda: build_exec_row(
        task_id="w34_c_go_zglob_07",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["zglob.go", "fastwalk/fastwalk.go", "fastwalk/fastwalk_unix.go", "fastwalk/fastwalk_dirent_ino.go"],
        workspace_files=zg_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"github.com/mattn/go-zglob"
)

func main() {
\tz, err := zglob.New("logs/app-[0-9]?.log")
\tif err != nil {
\t\tpanic(err)
\t}
\tout := map[string]any{
\t\t"m1": z.Match("logs/app-42.log"),
\t\t"m2": z.Match("logs/app-4a.log"),
\t\t"m3": z.Match("logs/app-a2.log"),
\t\t"m4": z.Match("logs/app-420.log"),
\t\t"m5": z.Match("logs/sub/app-42.log"),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with boolean keys `m1`, `m2`, `m3`, `m4`, `m5`.',
        subtopic="go_zglob_charclass_acl",
    ))

    # C-go-08 (bugfix): Missing ^/$ anchors in compiled regex allowing substring ACL bypass in zglob.go
    _safe_add(train, errors, "w34_c_go_zglob_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_go_zglob_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["zglob.go", "fastwalk/fastwalk.go", "fastwalk/fastwalk_unix.go", "fastwalk/fastwalk_dirent_ino.go"],
        clean_workspace_files=zg_ws("""package main

import (
\t"fmt"
\t"os"
\t"github.com/mattn/go-zglob"
)

func main() {
\tok1, _ := zglob.Match("public/*.txt", "public/readme.txt")
\tok2, _ := zglob.Match("public/*.txt", "admin/public/readme.txt")
\tok3, _ := zglob.Match("public/*.txt", "public/readme.txt.exe")
\tif !ok1 || ok2 || ok3 {
\t\tfmt.Printf("Anchor bypass: ok1=%v ok2=%v ok3=%v\\n", ok1, ok2, ok3)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="zglob.go",
        bug_old='\t\tpat = "^" + filemask.String() + "$"',
        bug_new='\t\tpat = filemask.String()',
        run_config={"go_pkg": "./cmd"},
        subtopic="go_zglob_anchor_bypass_bugfix",
    ))

    # C-go-09 (bugfix): Single * allowed to cross '/' path boundary in zglob.go
    _safe_add(train, errors, "w34_c_go_zglob_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_go_zglob_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["zglob.go", "fastwalk/fastwalk.go", "fastwalk/fastwalk_unix.go", "fastwalk/fastwalk_dirent_ino.go"],
        clean_workspace_files=zg_ws("""package main

import (
\t"fmt"
\t"os"
\t"github.com/mattn/go-zglob"
)

func main() {
\tok1, _ := zglob.Match("docs/*.md", "docs/intro.md")
\tok2, _ := zglob.Match("docs/*.md", "docs/secret/key.md")
\tif !ok1 || ok2 {
\t\tfmt.Printf("Single wildcard crossed slash: ok1=%v ok2=%v\\n", ok1, ok2)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="zglob.go",
        bug_old='\t\t\t} else {\n\t\t\t\tfilemask.WriteString("[^/]*")\n\t\t\t}',
        bug_new='\t\t\t} else {\n\t\t\t\tfilemask.WriteString(".*")\n\t\t\t}',
        run_config={"go_pkg": "./cmd"},
        subtopic="go_zglob_slash_boundary_bugfix",
    ))

    # --- Eval Repo: ryanuber/go-glob (MIT) — Wildcard ACL matcher (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "ryanuber/go-glob"
    gg_go = read_repo_file("go", repo3, "glob.go")
    gg_mod = "module wave34gg\n\ngo 1.24\n"

    def gg_ws(main_go: str) -> dict[str, str]:
        return {"go.mod": gg_mod, "glob/glob.go": gg_go, "cmd/main.go": main_go}

    # C-go-eval-01 (exec): Prefix, suffix, multi-wildcard, and exact ACL matching edge cases
    _safe_add(eval_, errors, "w34_c_go_goglob_eval_01", lambda: build_exec_row(
        task_id="w34_c_go_goglob_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["glob.go"],
        workspace_files=gg_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34gg/glob"
)

func main() {
\tout := map[string]any{
\t\t"exact_ok":     glob.Glob("admin:read", "admin:read"),
\t\t"exact_miss":   glob.Glob("admin:read", "admin:read:all"),
\t\t"prefix_ok":    glob.Glob("svc:*:read", "svc:billing:read"),
\t\t"prefix_miss":  glob.Glob("svc:*:read", "other:svc:billing:read"),
\t\t"suffix_miss":  glob.Glob("svc:*:read", "svc:billing:read:extra"),
\t\t"wild_only":    glob.Glob("*", "anything"),
\t\t"empty_pat":    glob.Glob("", "nonempty"),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with boolean keys `exact_ok`, `exact_miss`, `prefix_ok`, `prefix_miss`, `suffix_miss`, `wild_only`, `empty_pat`.',
        subtopic="go_goglob_acl_matching",
    ))

    # C-go-eval-02 (bugfix): Missing leading-anchor check allowing prefix bypass in glob.go
    _safe_add(eval_, errors, "w34_c_go_goglob_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_go_goglob_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["glob.go"],
        clean_workspace_files=gg_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34gg/glob"
)

func main() {
\tif !glob.Glob("prod:*", "prod:db") {
\t\tfmt.Println("valid prefix failed")
\t\tos.Exit(1)
\t}
\tif glob.Glob("prod:*", "dev:prod:db") {
\t\tfmt.Println("ACL prefix bypass: dev:prod:db matched prod:*")
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="glob/glob.go",
        bug_old="\t\t\tif !leadingGlob && idx != 0 {\n\t\t\t\treturn false\n\t\t\t}",
        bug_new="\t\t\tif !leadingGlob && idx < 0 {\n\t\t\t\treturn false\n\t\t\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_goglob_leading_anchor_bugfix",
    ))


# ===========================================================================
# RUST (9 train + 2 eval): becheran/wildmatch, gjtorikian/escapist,
#                          devashishdxt/hescape (eval)
# ===========================================================================

def _build_rust_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: becheran/wildmatch (MIT) — Wildcard/ACL matcher (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "becheran/wildmatch"
    wm_lib = read_repo_file("rust", repo1, "src/lib.rs")
    wm_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "wildmatch",
        "rust_lib_edition": "2021",
    }

    def wm_ws(main_rs: str) -> dict[str, str]:
        return {"lib/lib.rs": wm_lib, "src/main.rs": main_rs}

    # C-rs-01 (exec): ACL wildcard matching, backtracking, case sensitivity, Unicode chars
    _safe_add(train, errors, "w34_c_rs_wildmatch_01", lambda: build_exec_row(
        task_id="w34_c_rs_wildmatch_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=wm_ws("""use wildmatch::WildMatch;

fn main() {
    let p = WildMatch::new("role:*:read?");
    let ci = WildMatch::new_case_insensitive("Admin-*");
    println!(
        "{{\\"m1\\":{},\\"m2\\":{},\\"m3\\":{},\\"ci_ok\\":{},\\"cs_no\\":{}}}",
        p.matches("role:billing:read1"),
        p.matches("role:billing:read"),
        p.matches("role:a:b:readX"),
        ci.matches("aDmIn-ops"),
        WildMatch::new("Admin-*").matches("admin-ops")
    );
}
"""),
        run_config=wm_cfg,
        schema_description='JSON object with boolean keys `m1`, `m2`, `m3`, `ci_ok`, `cs_no`.',
        subtopic="rs_wildmatch_acl_case",
    ))

    # C-rs-02 (exec): Custom SQL-LIKE wildcards ('%', '_') + adversarial backtracking pattern (linear time)
    _safe_add(train, errors, "w34_c_rs_wildmatch_02", lambda: build_exec_row(
        task_id="w34_c_rs_wildmatch_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=wm_ws("""use wildmatch::{WildMatch, WildMatchPattern};

fn main() {
    let sql = WildMatchPattern::<'%', '_'>::new("usr_%_v_");
    // Adversarial pattern that blows up naive recursive matchers
    let adv = WildMatch::new("*a*a*a*a*a*a*b");
    let long_a = "a".repeat(80);
    println!(
        "{{\\"sql_ok\\":{},\\"sql_no\\":{},\\"adv_false\\":{},\\"adv_true\\":{}}}",
        sql.matches("usr_alice_v2"),
        sql.matches("usr_alice_v20"),
        adv.matches(&long_a),
        adv.matches(&(long_a + "b"))
    );
}
"""),
        run_config=wm_cfg,
        schema_description='JSON object with boolean keys `sql_ok`, `sql_no`, `adv_false`, `adv_true`.',
        subtopic="rs_wildmatch_custom_redos",
    ))

    # C-rs-03 (exec): Multi-rule ACL allow/deny policy evaluator built on WildMatch
    _safe_add(train, errors, "w34_c_rs_wildmatch_03", lambda: build_exec_row(
        task_id="w34_c_rs_wildmatch_03",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=wm_ws("""use wildmatch::WildMatch;

fn eval(path: &str) -> &'static str {
    let deny = [WildMatch::new("*/.env*"), WildMatch::new("/admin/*")];
    let allow = [WildMatch::new("/public/*"), WildMatch::new("/api/v?/items*")];
    if deny.iter().any(|p| p.matches(path)) {
        return "deny";
    }
    if allow.iter().any(|p| p.matches(path)) {
        return "allow";
    }
    "default_deny"
}

fn main() {
    let paths = [
        "/public/index.html",
        "/public/.env.local",
        "/api/v2/items/42",
        "/api/v10/items/42",
        "/admin/users",
    ];
    let res: Vec<String> = paths.iter().map(|p| format!("\\"{}\\"", eval(p))).collect();
    println!("{{\\"decisions\\":[{}]}}", res.join(","));
}
"""),
        run_config=wm_cfg,
        schema_description='JSON object with key `decisions` (list of 5 decision strings).',
        subtopic="rs_wildmatch_acl_policy",
    ))

    # C-rs-04 (bugfix): Trailing wildcards check broken at end of matches() in lib/lib.rs
    _safe_add(train, errors, "w34_c_rs_wildmatch_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_rs_wildmatch_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=wm_ws("""use wildmatch::WildMatch;

fn main() {
    assert!(WildMatch::new("abc*").matches("abc"));
    assert!(WildMatch::new("abc***").matches("abc"));
    assert!(!WildMatch::new("abc?").matches("abc"));
    assert!(!WildMatch::new("abc*d").matches("abc"));
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="        while pattern_idx < self.pattern.len() && self.pattern[pattern_idx] == MULTI_WILDCARD {\n            pattern_idx += 1;\n        }\n\n        // If we have reached the end of both the pattern and the text, the pattern matches the text.\n        pattern_idx == self.pattern.len()",
        bug_new="        while pattern_idx < self.pattern.len() && self.pattern[pattern_idx] == MULTI_WILDCARD {\n            pattern_idx += 1;\n        }\n\n        // If we have reached the end of both the pattern and the text, the pattern matches the text.\n        pattern_idx <= self.pattern.len()",
        run_config=wm_cfg,
        subtopic="rs_wildmatch_tail_check_bugfix",
    ))

    # C-rs-05 (bugfix): Case-insensitive character matching broken in lib/lib.rs
    _safe_add(train, errors, "w34_c_rs_wildmatch_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_rs_wildmatch_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=wm_ws("""use wildmatch::WildMatch;

fn main() {
    let cs = WildMatch::new("Secret-*");
    let ci = WildMatch::new_case_insensitive("Secret-*");
    assert!(cs.matches("Secret-1"));
    assert!(!cs.matches("secret-1"));
    assert!(ci.matches("SECRET-1"));
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="        if pattern_char.is_ascii() && input_char.is_ascii() {\n            return pattern_char.eq_ignore_ascii_case(&input_char);\n        }",
        bug_new="        if pattern_char.is_ascii() && input_char.is_ascii() {\n            return pattern_char == input_char;\n        }",
        run_config=wm_cfg,
        subtopic="rs_wildmatch_case_bugfix",
    ))

    # --- Train Repo 2: gjtorikian/escapist (MIT) — HTML & href XSS escaper (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "gjtorikian/escapist"
    esc_html = read_repo_file("rust", repo2, "src/escape/html.rs")
    esc_href = read_repo_file("rust", repo2, "src/escape/href.rs")
    esc_mod = read_repo_file("rust", repo2, "src/escape/mod.rs")
    # Minimal lib.rs wrapper exposing StrWrite & escape module (without unescape's external `entities` crate)
    esc_lib_shim = """use std::io;
pub mod escape;
pub use escape::{escape_href, escape_html};

pub trait StrWrite {
    fn write_str(&mut self, s: &str) -> io::Result<()>;
    fn write_fmt(&mut self, args: std::fmt::Arguments) -> io::Result<()>;
}

impl StrWrite for String {
    fn write_str(&mut self, s: &str) -> io::Result<()> {
        self.push_str(s);
        Ok(())
    }
    fn write_fmt(&mut self, args: std::fmt::Arguments) -> io::Result<()> {
        std::fmt::Write::write_fmt(self, args).map_err(|_| io::Error::new(io::ErrorKind::Other, "fmt"))
    }
}

impl<W: StrWrite + ?Sized> StrWrite for &mut W {
    fn write_str(&mut self, s: &str) -> io::Result<()> {
        (**self).write_str(s)
    }
    fn write_fmt(&mut self, args: std::fmt::Arguments) -> io::Result<()> {
        (**self).write_fmt(args)
    }
}
"""
    esc_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "escapist",
        "rust_lib_edition": "2021",
    }

    def esc_ws(main_rs: str) -> dict[str, str]:
        return {
            "lib/lib.rs": esc_lib_shim,
            "lib/escape/mod.rs": esc_mod,
            "lib/escape/html.rs": esc_html,
            "lib/escape/href.rs": esc_href,
            "src/main.rs": main_rs,
        }

    # C-rs-06 (exec): escape_html vs escape_href differential on XSS attribute & URL payloads
    _safe_add(train, errors, "w34_c_rs_escapist_06", lambda: build_exec_row(
        task_id="w34_c_rs_escapist_06",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/escape/mod.rs", "src/escape/html.rs", "src/escape/href.rs"],
        workspace_files=esc_ws("""use escapist::{escape_href, escape_html};

fn main() {
    let mut h1 = String::new();
    escape_html(&mut h1, r#"<img src="x" onerror=alert(1)>&"#).unwrap();
    let mut u1 = String::new();
    escape_href(&mut u1, "https://ex.io/p?a=1&b='x' <y>").unwrap();
    println!(
        "{{\\"html\\":\\"{}\\",\\"href\\":\\"{}\\"}}",
        h1.replace('"', "\\\\\\""),
        u1.replace('"', "\\\\\\"")
    );
}
"""),
        run_config=esc_cfg,
        schema_description='JSON object with string keys `html`, `href`.',
        subtopic="rs_escapist_html_href_diff",
    ))

    # C-rs-07 (exec): escape_href non-ASCII UTF-8 & control-byte percent encoding
    _safe_add(train, errors, "w34_c_rs_escapist_07", lambda: build_exec_row(
        task_id="w34_c_rs_escapist_07",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/escape/mod.rs", "src/escape/html.rs", "src/escape/href.rs"],
        workspace_files=esc_ws("""use escapist::escape_href;

fn main() {
    let mut u_ctrl = String::new();
    escape_href(&mut u_ctrl, "/a\\x00\\r\\nb").unwrap();
    let mut u_utf8 = String::new();
    escape_href(&mut u_utf8, "/café").unwrap();
    let mut u_quote = String::new();
    escape_href(&mut u_quote, r#"/a'b"c&d"#).unwrap();
    println!(
        "{{\\"ctrl\\":\\"{}\\",\\"utf8\\":\\"{}\\",\\"quotes\\":\\"{}\\"}}",
        u_ctrl, u_utf8, u_quote
    );
}
"""),
        run_config=esc_cfg,
        schema_description='JSON object with string keys `ctrl`, `utf8`, `quotes`.',
        subtopic="rs_escapist_href_ctrl_utf8",
    ))

    # C-rs-08 (bugfix): Double-quote escape entry missing from HTML_ESCAPE_TABLE in escape/html.rs
    _safe_add(train, errors, "w34_c_rs_escapist_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_rs_escapist_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/escape/mod.rs", "src/escape/html.rs", "src/escape/href.rs"],
        clean_workspace_files=esc_ws("""use escapist::escape_html;

fn main() {
    let mut out = String::new();
    escape_html(&mut out, r#"a"b<c>&"#).unwrap();
    assert_eq!(out, "a&quot;b&lt;c&gt;&amp;");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/escape/html.rs",
        bug_old="    table[b'\"' as usize] = 1;",
        bug_new="    table[b'\"' as usize] = 0;",
        run_config=esc_cfg,
        subtopic="rs_escapist_html_quote_bugfix",
    ))

    # C-rs-09 (bugfix): Single-quote escaping in href.rs bypassed
    _safe_add(train, errors, "w34_c_rs_escapist_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_rs_escapist_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/escape/mod.rs", "src/escape/html.rs", "src/escape/href.rs"],
        clean_workspace_files=esc_ws("""use escapist::escape_href;

fn main() {
    let mut out = String::new();
    escape_href(&mut out, "https://ex.io/?q='x'&y=1").unwrap();
    assert_eq!(out, "https://ex.io/?q=&#x27;x&#x27;&amp;y=1");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/escape/href.rs",
        bug_old="                b'\\'' => {\n                    w.write_str(SINGLE_QUOTE_ESCAPE)?;\n                }",
        bug_new="                b'\\'' => {\n                    w.write_str(\"'\")?;\n                }",
        run_config=esc_cfg,
        subtopic="rs_escapist_href_squote_bugfix",
    ))

    # --- Eval Repo: devashishdxt/hescape (Apache-2.0) — HTML special-char escaper (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "devashishdxt/hescape"
    he_esc = read_repo_file("rust", repo3, "src/escape.rs")
    he_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/escape.rs",
        "rust_lib_name": "hescape",
        "rust_lib_edition": "2021",
    }

    def he_ws(main_rs: str) -> dict[str, str]:
        return {"lib/escape.rs": he_esc, "src/main.rs": main_rs}

    # C-rs-eval-01 (exec): Escaping all 5 OWASP HTML chars + fast-path preservation
    _safe_add(eval_, errors, "w34_c_rs_hescape_eval_01", lambda: build_exec_row(
        task_id="w34_c_rs_hescape_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/escape.rs"],
        workspace_files=he_ws("""use hescape::escape;

fn main() {
    let s1 = escape(r#"<script>alert('xss' & "1")</script>"#);
    let s2 = escape("plain-text-123");
    let s3 = escape("&&<>''\\\"\\\"");
    println!(
        "{{\\"s1\\":\\"{}\\",\\"s2\\":\\"{}\\",\\"s3\\":\\"{}\\"}}",
        s1, s2, s3
    );
}
"""),
        run_config=he_cfg,
        schema_description='JSON object with string keys `s1`, `s2`, `s3`.',
        subtopic="rs_hescape_owasp5",
    ))

    # C-rs-eval-02 (bugfix): Fast-path misses single quote allowing attribute breakout in escape.rs
    _safe_add(eval_, errors, "w34_c_rs_hescape_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_rs_hescape_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/escape.rs"],
        clean_workspace_files=he_ws("""use hescape::escape;

fn main() {
    assert_eq!(escape("it's"), "it&#39;s");
    assert_eq!(escape("<b>'x'</b>"), "&lt;b&gt;&#39;x&#39;&lt;/b&gt;");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/escape.rs",
        bug_old="        .any(|b| matches!(b, b'&' | b'<' | b'>' | b'\"' | b'\\''))",
        bug_new="        .any(|b| matches!(b, b'&' | b'<' | b'>' | b'\"'))",
        run_config=he_cfg,
        subtopic="rs_hescape_fastpath_squote_bugfix",
    ))


# ===========================================================================
# PHP (9 train + 2 eval): adhocore/php-jwt, ircmaxell/Stauros, phprouter/main (eval)
# ===========================================================================

def _build_php_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: adhocore/php-jwt (MIT) — Standalone PHP JWT/HMAC verifier (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "adhocore/php-jwt"
    jwt_exc = read_repo_file("php", repo1, "src/JWTException.php")
    jwt_val = read_repo_file("php", repo1, "src/ValidatesJWT.php")
    jwt_php = read_repo_file("php", repo1, "src/JWT.php")

    def php_jwt_ws(driver_php: str) -> dict[str, str]:
        return {
            "src/JWTException.php": jwt_exc,
            "src/ValidatesJWT.php": jwt_val,
            "src/JWT.php": jwt_php,
            "driver.php": driver_php,
        }

    # C-php-01 (exec): HS256 encode/decode, signature tampering, alg mismatch rejection
    _safe_add(train, errors, "w34_c_php_jwt_01", lambda: build_exec_row(
        task_id="w34_c_php_jwt_01",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo1,
        oss_files=["src/JWTException.php", "src/ValidatesJWT.php", "src/JWT.php"],
        workspace_files=php_jwt_ws("""<?php
declare(strict_types=1);
require_once __DIR__ . '/src/JWTException.php';
require_once __DIR__ . '/src/ValidatesJWT.php';
require_once __DIR__ . '/src/JWT.php';

use Ahc\\Jwt\\JWT;
use Ahc\\Jwt\\JWTException;

$jwt = (new JWT('super-secret', 'HS256', 3600, 0))->setTestTimestamp(1700000000);
$tok = $jwt->encode(['uid' => 42, 'role' => 'user']);
$ok = $jwt->decode($tok);

// Tamper payload
$parts = explode('.', $tok);
$evilPayload = rtrim(strtr(base64_encode(json_encode(['uid' => 1, 'role' => 'admin', 'exp' => 1700003600])), '+/', '-_'), '=');
$tamperCode = 0;
try { $jwt->decode($parts[0] . '.' . $evilPayload . '.' . $parts[2]); } catch (JWTException $e) { $tamperCode = $e->getCode(); }

// Alg confusion (HS512 token checked by HS256 verifier)
$jwt512 = (new JWT('super-secret', 'HS512', 3600, 0))->setTestTimestamp(1700000000);
$tok512 = $jwt512->encode(['uid' => 42]);
$algCode = 0;
try { $jwt->decode($tok512); } catch (JWTException $e) { $algCode = $e->getCode(); }

echo json_encode([
    'decoded_uid' => $ok['uid'],
    'decoded_role' => $ok['role'],
    'decoded_exp' => $ok['exp'],
    'tamper_code' => $tamperCode,
    'alg_mismatch_code' => $algCode,
]) . "\\n";
"""),
        run_config={"entry": "driver.php"},
        schema_description='JSON object with keys `decoded_uid` (int), `decoded_role` (string), `decoded_exp` (int), `tamper_code` (int), `alg_mismatch_code` (int).',
        subtopic="php_jwt_sig_and_alg",
    ))

    # C-php-02 (exec): Timestamp exp/nbf/leeway validation & key-rotation via kid
    _safe_add(train, errors, "w34_c_php_jwt_02", lambda: build_exec_row(
        task_id="w34_c_php_jwt_02",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo1,
        oss_files=["src/JWTException.php", "src/ValidatesJWT.php", "src/JWT.php"],
        workspace_files=php_jwt_ws("""<?php
declare(strict_types=1);
require_once __DIR__ . '/src/JWTException.php';
require_once __DIR__ . '/src/ValidatesJWT.php';
require_once __DIR__ . '/src/JWT.php';

use Ahc\\Jwt\\JWT;
use Ahc\\Jwt\\JWTException;

$jwt = (new JWT('default-key', 'HS256', 60, 10))->registerKeys(['k1' => 'alpha-key', 'k2' => 'beta-key']);
$jwt->setTestTimestamp(1700000000);
$tok = $jwt->encode(['sub' => 'svc', 'nbf' => 1700000000, 'exp' => 1700000060], ['kid' => 'k2']);

// At +65s (within leeway=10): accepted!
$jwt->setTestTimestamp(1700000065);
$withinLeeway = $jwt->decode($tok)['sub'] === 'svc';

// At +75s (beyond leeway=10): expired!
$jwt->setTestTimestamp(1700000075);
$expCode = 0;
try { $jwt->decode($tok); } catch (JWTException $e) { $expCode = $e->getCode(); }

// Unknown kid rejected
$jwt->setTestTimestamp(1700000000);
$badKid = false;
try { $jwt->encode(['sub' => 'x'], ['kid' => 'unknown']); } catch (JWTException $e) { $badKid = true; }

echo json_encode([
    'within_leeway' => $withinLeeway,
    'expired_code' => $expCode,
    'unknown_kid_rejected' => $badKid,
]) . "\\n";
"""),
        run_config={"entry": "driver.php"},
        schema_description='JSON object with keys `within_leeway` (bool), `expired_code` (int), `unknown_kid_rejected` (bool).',
        subtopic="php_jwt_leeway_and_kid",
    ))

    # C-php-03 (exec): Malformed segment count & alg=none header rejection
    _safe_add(train, errors, "w34_c_php_jwt_03", lambda: build_exec_row(
        task_id="w34_c_php_jwt_03",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo1,
        oss_files=["src/JWTException.php", "src/ValidatesJWT.php", "src/JWT.php"],
        workspace_files=php_jwt_ws("""<?php
declare(strict_types=1);
require_once __DIR__ . '/src/JWTException.php';
require_once __DIR__ . '/src/ValidatesJWT.php';
require_once __DIR__ . '/src/JWT.php';

use Ahc\\Jwt\\JWT;
use Ahc\\Jwt\\JWTException;

$jwt = (new JWT('sec', 'HS256', 60, 0))->setTestTimestamp(1700000000);
$b64 = fn($x) => rtrim(strtr(base64_encode(json_encode($x)), '+/', '-_'), '=');
$noneTok = $b64(['typ' => 'JWT', 'alg' => 'none']) . '.' . $b64(['sub' => 'admin', 'exp' => 1700000060]) . '.';

$err = function(string $t) use ($jwt): int {
    try { $jwt->decode($t); return 0; } catch (JWTException $e) { return $e->getCode(); }
};
echo json_encode([
    'alg_none_code' => $err($noneTok),
    'one_part_code' => $err('onlyone'),
    'two_part_code' => $err('a.b'),
    'unverified_sub' => $jwt->decode($noneTok, false)['sub'],
]) . "\\n";
"""),
        run_config={"entry": "driver.php"},
        schema_description='JSON object with keys `alg_none_code` (int), `one_part_code` (int), `two_part_code` (int), `unverified_sub` (string).',
        subtopic="php_jwt_malformed_none",
    ))

    # C-php-04 (bugfix): Signature verification bypassed in src/JWT.php
    _safe_add(train, errors, "w34_c_php_jwt_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_php_jwt_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo1,
        oss_files=["src/JWTException.php", "src/ValidatesJWT.php", "src/JWT.php"],
        clean_workspace_files=php_jwt_ws("""<?php
declare(strict_types=1);
require_once __DIR__ . '/src/JWTException.php';
require_once __DIR__ . '/src/ValidatesJWT.php';
require_once __DIR__ . '/src/JWT.php';

use Ahc\\Jwt\\JWT;
use Ahc\\Jwt\\JWTException;

$jwt = (new JWT('key1', 'HS256', 3600, 0))->setTestTimestamp(1700000000);
$tok = $jwt->encode(['sub' => 'alice']);
$parts = explode('.', $tok);
$bad = $parts[0] . '.' . $parts[1] . '.INVALID_SIG';
$rejected = false;
try { $jwt->decode($bad); } catch (JWTException $e) { $rejected = true; }
if (!$rejected) { fwrite(STDERR, "Invalid signature accepted!\\n"); exit(1); }
if ($jwt->decode($tok)['sub'] !== 'alice') { fwrite(STDERR, "Valid token failed!\\n"); exit(1); }
echo "WAVE34_PASS\\n";
"""),
        bug_file="src/JWT.php",
        bug_old="        if (!$this->verify($token[0] . '.' . $token[1], $token[2])) {\n            throw new JWTException('Invalid token: Signature failed', static::ERROR_SIGNATURE_FAILED);\n        }",
        bug_new="        if ($this->verify($token[0] . '.' . $token[1], $token[2]) === null) {\n            throw new JWTException('Invalid token: Signature failed', static::ERROR_SIGNATURE_FAILED);\n        }",
        run_config={"entry": "driver.php"},
        subtopic="php_jwt_sig_bypass_bugfix",
    ))

    # C-php-05 (bugfix): Missing segment count check in src/JWT.php
    _safe_add(train, errors, "w34_c_php_jwt_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_php_jwt_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo1,
        oss_files=["src/JWTException.php", "src/ValidatesJWT.php", "src/JWT.php"],
        clean_workspace_files=php_jwt_ws("""<?php
declare(strict_types=1);
require_once __DIR__ . '/src/JWTException.php';
require_once __DIR__ . '/src/ValidatesJWT.php';
require_once __DIR__ . '/src/JWT.php';

use Ahc\\Jwt\\JWT;
use Ahc\\Jwt\\JWTException;

$jwt = (new JWT('key1', 'HS256', 3600, 0))->setTestTimestamp(1700000000);
$rejected = false;
try { $jwt->decode('eyJzdWIiOiJhIn0.eyJzdWIiOiJiIn0', false); } catch (JWTException $e) { $rejected = true; }
if (!$rejected) { fwrite(STDERR, "2-segment token accepted!\\n"); exit(1); }
echo "WAVE34_PASS\\n";
"""),
        bug_file="src/JWT.php",
        bug_old="        if (\\substr_count($token, '.') < 2) {",
        bug_new="        if (\\substr_count($token, '.') < 1) {",
        run_config={"entry": "driver.php"},
        subtopic="php_jwt_segments_bugfix",
    ))

    # --- Train Repo 2: ircmaxell/Stauros (MIT) — State-machine HTML/XSS sanitizer (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "ircmaxell/Stauros"
    st_php = read_repo_file("php", repo2, "lib/Stauros/Stauros.php")
    st_cfg = read_repo_file("php", repo2, "lib/Stauros/HTML/Config.php")
    st_scn = read_repo_file("php", repo2, "lib/Stauros/HTML/Scanner.php")
    st_stt = read_repo_file("php", repo2, "lib/Stauros/HTML/State.php")

    def stauros_ws(driver_php: str) -> dict[str, str]:
        return {
            "lib/Stauros/HTML/State.php": st_stt,
            "lib/Stauros/HTML/Config.php": st_cfg,
            "lib/Stauros/HTML/Scanner.php": st_scn,
            "lib/Stauros/Stauros.php": st_php,
            "driver.php": driver_php,
        }

    # C-php-06 (exec): Stauros XSS filtering of <script>, onerror=, javascript:, and entity-encoded javascript:
    _safe_add(train, errors, "w34_c_php_stauros_06", lambda: build_exec_row(
        task_id="w34_c_php_stauros_06",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo2,
        oss_files=["lib/Stauros/Stauros.php", "lib/Stauros/HTML/Config.php", "lib/Stauros/HTML/Scanner.php", "lib/Stauros/HTML/State.php"],
        workspace_files=stauros_ws("""<?php
error_reporting(E_ALL & ~E_DEPRECATED);
require_once __DIR__ . '/lib/Stauros/HTML/State.php';
require_once __DIR__ . '/lib/Stauros/HTML/Config.php';
require_once __DIR__ . '/lib/Stauros/HTML/Scanner.php';
require_once __DIR__ . '/lib/Stauros/Stauros.php';

$s = new Stauros\\Stauros();
echo json_encode([
    'safe_link' => $s->scanHTML('<a href="https://example.org" title="hi">go</a>'),
    'js_scheme' => $s->scanHTML('<a href="javascript:alert(1)">click</a>'),
    'entity_js' => $s->scanHTML('<a href="&#106;avascript:alert(1)">click</a>'),
    'script_tag' => $s->scanHTML('<p>ok<script>evil()</script>done</p>'),
    'event_attr' => $s->scanHTML('<img src="https://ex.io/a.png" onerror="evil()">'),
]) . "\\n";
"""),
        run_config={"entry": "driver.php"},
        schema_description='JSON object with string keys `safe_link`, `js_scheme`, `entity_js`, `script_tag`, `event_attr`.',
        subtopic="php_stauros_xss_filtering",
    ))

    # C-php-07 (exec): Stauros custom attributeCallback & streaming multi-chunk scan
    _safe_add(train, errors, "w34_c_php_stauros_07", lambda: build_exec_row(
        task_id="w34_c_php_stauros_07",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo2,
        oss_files=["lib/Stauros/Stauros.php", "lib/Stauros/HTML/Config.php", "lib/Stauros/HTML/Scanner.php", "lib/Stauros/HTML/State.php"],
        workspace_files=stauros_ws("""<?php
error_reporting(E_ALL & ~E_DEPRECATED);
require_once __DIR__ . '/lib/Stauros/HTML/State.php';
require_once __DIR__ . '/lib/Stauros/HTML/Config.php';
require_once __DIR__ . '/lib/Stauros/HTML/Scanner.php';
require_once __DIR__ . '/lib/Stauros/Stauros.php';

$cfg = new Stauros\\HTML\\Config();
$cfg->addAttributeCallback(function($attr, $val) {
    return !str_contains($val, 'evil.test');
});
$scanner = new Stauros\\HTML\\Scanner($cfg);
$p1 = $scanner->scan('<a href="https://good.');
$p2 = $scanner->scan('example/">ok</a><a href="https://evil.test/x">bad</a>');
$end = $scanner->end();
echo json_encode([
    'combined' => $p1 . $p2 . $end,
    'blocked_evil' => !str_contains($p1 . $p2 . $end, 'evil.test'),
    'kept_good' => str_contains($p1 . $p2 . $end, 'https://good.example/'),
]) . "\\n";
"""),
        run_config={"entry": "driver.php"},
        schema_description='JSON object with keys `combined` (string), `blocked_evil` (bool), `kept_good` (bool).',
        subtopic="php_stauros_callback_stream",
    ))

    # C-php-08 (bugfix): Missing htmlspecialchars output escaping in processValue allowing attribute XSS breakout in Scanner.php
    _safe_add(train, errors, "w34_c_php_stauros_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_php_stauros_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo2,
        oss_files=["lib/Stauros/Stauros.php", "lib/Stauros/HTML/Config.php", "lib/Stauros/HTML/Scanner.php", "lib/Stauros/HTML/State.php"],
        clean_workspace_files=stauros_ws("""<?php
error_reporting(E_ALL & ~E_DEPRECATED);
require_once __DIR__ . '/lib/Stauros/HTML/State.php';
require_once __DIR__ . '/lib/Stauros/HTML/Config.php';
require_once __DIR__ . '/lib/Stauros/HTML/Scanner.php';
require_once __DIR__ . '/lib/Stauros/Stauros.php';

$s = new Stauros\\Stauros();
$out = $s->scanHTML('<a href="https://example.org" title="&lt;script&gt;alert(1)&lt;/script&gt;">ok</a>');
if (strpos($out, '<script>') !== false || strpos($out, '&lt;script&gt;') === false) {
    fwrite(STDERR, "Decoded HTML angle brackets leaked unescaped in attribute: $out\\n");
    exit(1);
}
echo "WAVE34_PASS\\n";
"""),
        bug_file="lib/Stauros/HTML/Scanner.php",
        bug_old="        return sprintf(' %s=\"%s\"', $this->currentAttr, htmlspecialchars($value, ENT_HTML5, $this->config->charset));",
        bug_new="        return sprintf(' %s=\"%s\"', $this->currentAttr, $value);",
        run_config={"entry": "driver.php"},
        subtopic="php_stauros_attr_escape_bugfix",
    ))

    # C-php-09 (bugfix): Missing strtolower on URI scheme check allowing JaVaScRiPt: bypass in Scanner.php
    _safe_add(train, errors, "w34_c_php_stauros_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_php_stauros_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo2,
        oss_files=["lib/Stauros/Stauros.php", "lib/Stauros/HTML/Config.php", "lib/Stauros/HTML/Scanner.php", "lib/Stauros/HTML/State.php"],
        clean_workspace_files=stauros_ws("""<?php
error_reporting(E_ALL & ~E_DEPRECATED);
require_once __DIR__ . '/lib/Stauros/HTML/State.php';
require_once __DIR__ . '/lib/Stauros/HTML/Config.php';
require_once __DIR__ . '/lib/Stauros/HTML/Scanner.php';
require_once __DIR__ . '/lib/Stauros/Stauros.php';

$s = new Stauros\\Stauros();
$good = $s->scanHTML('<a href="HTTPS://example.org/ok">ok</a>');
$bad = $s->scanHTML('<a href="JaVaScRiPt:alert(1)">bad</a>');
if (strpos($good, 'HTTPS://example.org/ok') === false) {
    fwrite(STDERR, "Valid uppercase HTTPS rejected: $good\\n");
    exit(1);
}
if (stripos($bad, 'javascript') !== false) {
    fwrite(STDERR, "Mixed-case javascript: accepted: $bad\\n");
    exit(1);
}
echo "WAVE34_PASS\\n";
"""),
        bug_file="lib/Stauros/HTML/Scanner.php",
        bug_old="            if (!isset($parts['scheme']) || !isset($this->config->uriAllowedSchemes[strtolower($parts['scheme'])])) {",
        bug_new="            if (!isset($parts['scheme']) || !isset($this->config->uriAllowedSchemes[$parts['scheme']])) {",
        run_config={"entry": "driver.php"},
        subtopic="php_stauros_scheme_case_bugfix",
    ))

    # --- Eval Repo: phprouter/main (MIT) — XSS out() & CSRF validation helper (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "phprouter/main"
    pr_php = read_repo_file("php", repo3, "router.php")

    # C-php-eval-01 (exec): XSS output escaping + CSRF session token validation
    _safe_add(eval_, errors, "w34_c_php_router_eval_01", lambda: build_exec_row(
        task_id="w34_c_php_router_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo3,
        oss_files=["router.php"],
        workspace_files={
            "router.php": pr_php,
            "driver.php": """<?php
ini_set('session.save_path', sys_get_temp_dir());
require_once __DIR__ . '/router.php';

ob_start();
out('<script>alert("xss")</script>');
$escaped = ob_get_clean();

ob_start();
set_csrf();
$hidden = ob_get_clean();
$tok = $_SESSION['csrf'];

$_POST['csrf'] = $tok;
$validMatch = is_csrf_valid();
$_POST['csrf'] = 'wrong-token';
$wrongRejected = !is_csrf_valid();
unset($_POST['csrf']);
$missingRejected = !is_csrf_valid();

echo json_encode([
    'escaped' => $escaped,
    'tok_len' => strlen($tok),
    'valid_match' => $validMatch,
    'wrong_rejected' => $wrongRejected,
    'missing_rejected' => $missingRejected,
]) . "\\n";
""",
        },
        run_config={"entry": "driver.php"},
        schema_description='JSON object with keys `escaped` (string), `tok_len` (int), `valid_match` (bool), `wrong_rejected` (bool), `missing_rejected` (bool).',
        subtopic="php_router_xss_csrf",
    ))

    # C-php-eval-02 (bugfix): Missing htmlspecialchars in out() allowing raw XSS in router.php
    _safe_add(eval_, errors, "w34_c_php_router_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_php_router_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="php",
        oss_repo=repo3,
        oss_files=["router.php"],
        clean_workspace_files={
            "router.php": pr_php,
            "driver.php": """<?php
require_once __DIR__ . '/router.php';

ob_start();
out('<img src=x onerror=alert(1)>');
$got = ob_get_clean();
if (strpos($got, '<img') !== false || strpos($got, '&lt;img') === false) {
    fwrite(STDERR, "out() did not HTML-escape payload: $got\\n");
    exit(1);
}
echo "WAVE34_PASS\\n";
""",
        },
        bug_file="router.php",
        bug_old="function out($text)\n{\n\techo htmlspecialchars($text);\n}",
        bug_new="function out($text)\n{\n\techo $text;\n}",
        run_config={"entry": "driver.php"},
        subtopic="php_router_xss_escape_bugfix",
    ))


# ===========================================================================
# RUBY (9 train + 2 eval): madrobby/zaru, jtdowney/hkdf,
#                          shrinerb/content_disposition (eval)
# ===========================================================================

def _build_ruby_track_c(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: madrobby/zaru (MIT) — Cross-OS filename/traversal sanitizer (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "madrobby/zaru"
    zaru_rb = read_repo_file("ruby", repo1, "lib/zaru.rb")

    def zaru_ws(driver_rb: str) -> dict[str, str]:
        return {"lib/zaru.rb": zaru_rb, "driver.rb": driver_rb}

    # C-rb-01 (exec): Path traversal, control bytes, hidden dotfiles, and blank fallback sanitization
    _safe_add(train, errors, "w34_c_rb_zaru_01", lambda: build_exec_row(
        task_id="w34_c_rb_zaru_01",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo1,
        oss_files=["lib/zaru.rb"],
        workspace_files=zaru_ws("""require "json"
require "zaru"

puts JSON.generate({
  traversal: Zaru.sanitize!("../../etc/passwd"),
  ctrl_null: Zaru.sanitize!("doc\\x00\\x07\\n.pdf"),
  dotfile: Zaru.sanitize!(".bashrc"),
  only_bad: Zaru.sanitize!("///\\\\:*?\\"<>|"),
  custom_fb: Zaru.sanitize!("", fallback: "upload"),
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with string keys `traversal`, `ctrl_null`, `dotfile`, `only_bad`, `custom_fb`.',
        subtopic="rb_zaru_traversal_dotfile",
    ))

    # C-rb-02 (exec): Windows reserved device names (CON, NUL, COM1, LPT1) with extensions & case
    _safe_add(train, errors, "w34_c_rb_zaru_02", lambda: build_exec_row(
        task_id="w34_c_rb_zaru_02",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo1,
        oss_files=["lib/zaru.rb"],
        workspace_files=zaru_ws("""require "json"
require "zaru"

puts JSON.generate({
  con_lower: Zaru.sanitize!("con"),
  nul_ext: Zaru.sanitize!("NUL.txt"),
  com1_multi: Zaru.sanitize!("com1.tar.gz"),
  safe_prefix: Zaru.sanitize!("console.log"),
  dots_only: Zaru.sanitize!("..."),
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with string keys `con_lower`, `nul_ext`, `com1_multi`, `safe_prefix`, `dots_only`.',
        subtopic="rb_zaru_windows_reserved",
    ))

    # C-rb-03 (exec): Unicode whitespace collapsing & 255-char truncation with padding
    _safe_add(train, errors, "w34_c_rb_zaru_03", lambda: build_exec_row(
        task_id="w34_c_rb_zaru_03",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo1,
        oss_files=["lib/zaru.rb"],
        workspace_files=zaru_ws("""require "json"
require "zaru"

long_name = "a" * 300
t_default = Zaru.sanitize!(long_name)
t_pad10 = Zaru.sanitize!(long_name, padding: 10)
ws = Zaru.sanitize!("  hello\\t\\n   world  ")
puts JSON.generate({
  default_len: t_default.length,
  pad10_len: t_pad10.length,
  ws_collapsed: ws,
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with keys `default_len` (int), `pad10_len` (int), `ws_collapsed` (string).',
        subtopic="rb_zaru_truncate_whitespace",
    ))

    # C-rb-04 (bugfix): Leading dotfile prefix guard missing in lib/zaru.rb
    _safe_add(train, errors, "w34_c_rb_zaru_04_bf", lambda: build_bugfix_row(
        task_id="w34_c_rb_zaru_04_bf",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo1,
        oss_files=["lib/zaru.rb"],
        clean_workspace_files=zaru_ws("""require "zaru"

got = Zaru.sanitize!(".htaccess")
if got != "file.htaccess"
  warn "Dotfile not prefixed: #{got.inspect}"
  exit 1
end
puts "WAVE34_PASS"
"""),
        bug_file="lib/zaru.rb",
        bug_old='  def filter_dot(filename)\n    filename.start_with?(\'.\') ? "#{fallback}#{filename}" : filename\n  end',
        bug_new="  def filter_dot(filename)\n    filename\n  end",
        run_config={"entry": "driver.rb"},
        subtopic="rb_zaru_dotfile_bugfix",
    ))

    # C-rb-05 (bugfix): Windows reserved device name check case-sensitive bypass in lib/zaru.rb
    _safe_add(train, errors, "w34_c_rb_zaru_05_bf", lambda: build_bugfix_row(
        task_id="w34_c_rb_zaru_05_bf",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo1,
        oss_files=["lib/zaru.rb"],
        clean_workspace_files=zaru_ws("""require "zaru"

got = Zaru.sanitize!("con.txt")
if got != "file.txt"
  warn "Lowercase reserved Windows name bypassed filter: #{got.inspect}"
  exit 1
end
puts "WAVE34_PASS"
"""),
        bug_file="lib/zaru.rb",
        bug_old="    if WINDOWS_RESERVED_NAMES.include?(parts[0].upcase)",
        bug_new="    if WINDOWS_RESERVED_NAMES.include?(parts[0])",
        run_config={"entry": "driver.rb"},
        subtopic="rb_zaru_reserved_case_bugfix",
    ))

    # --- Train Repo 2: jtdowney/hkdf (MIT) — RFC 5869 HKDF/HMAC key derivation (4 tasks: 2 exec, 2 bugfix) ---
    repo2 = "jtdowney/hkdf"
    hkdf_rb = read_repo_file("ruby", repo2, "lib/hkdf.rb")
    hkdf_ver = read_repo_file("ruby", repo2, "lib/hkdf/version.rb")

    def hkdf_ws(driver_rb: str) -> dict[str, str]:
        return {
            "lib/hkdf.rb": hkdf_rb,
            "lib/hkdf/version.rb": hkdf_ver,
            "driver.rb": driver_rb,
        }

    # C-rb-06 (exec): RFC 5869 Test Case 1 (SHA-256) + Test Case 3 (empty salt & info)
    _safe_add(train, errors, "w34_c_rb_hkdf_06", lambda: build_exec_row(
        task_id="w34_c_rb_hkdf_06",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo2,
        oss_files=["lib/hkdf.rb", "lib/hkdf/version.rb"],
        workspace_files=hkdf_ws("""require "json"
require "hkdf"

ikm = ["0b" * 22].pack("H*")
salt = ["000102030405060708090a0b0c"].pack("H*")
info = ["f0f1f2f3f4f5f6f7f8f9"].pack("H*")
tc1 = HKDF.new(ikm, salt: salt, info: info, algorithm: "SHA256").read_hex(42)
tc3 = HKDF.new(ikm, algorithm: "SHA256").read_hex(42)
puts JSON.generate({
  tc1_okm: tc1,
  tc3_okm: tc3,
  tc1_rfc_match: tc1 == "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with keys `tc1_okm` (string), `tc3_okm` (string), `tc1_rfc_match` (bool).',
        subtopic="rb_hkdf_rfc5869_vectors",
    ))

    # C-rb-07 (exec): HKDF streaming seek/rewind/chunked read equivalence & max_length RangeError
    _safe_add(train, errors, "w34_c_rb_hkdf_07", lambda: build_exec_row(
        task_id="w34_c_rb_hkdf_07",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo2,
        oss_files=["lib/hkdf.rb", "lib/hkdf/version.rb"],
        workspace_files=hkdf_ws("""require "json"
require "hkdf"

h = HKDF.new("master-secret", salt: "s1", info: "ctx:v1", algorithm: "SHA256")
p1 = h.read_hex(16)
p2 = h.read_hex(24)
h.rewind
whole = h.read_hex(40)
h.seek(16)
seek_p2 = h.read_hex(24)
over = false
begin
  h.read(h.max_length + 1)
rescue RangeError
  over = true
end
puts JSON.generate({
  max_len: h.max_length,
  chunked_eq_whole: (p1 + p2) == whole,
  seek_eq_p2: seek_p2 == p2,
  over_max_rejected: over,
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with keys `max_len` (int), `chunked_eq_whole` (bool), `seek_eq_p2` (bool), `over_max_rejected` (bool).',
        subtopic="rb_hkdf_seek_maxlen",
    ))

    # C-rb-08 (bugfix): HKDF max_length enforcement missing in seek() in lib/hkdf.rb
    _safe_add(train, errors, "w34_c_rb_hkdf_08_bf", lambda: build_bugfix_row(
        task_id="w34_c_rb_hkdf_08_bf",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo2,
        oss_files=["lib/hkdf.rb", "lib/hkdf/version.rb"],
        clean_workspace_files=hkdf_ws("""require "hkdf"

h = HKDF.new("secret", algorithm: "SHA256")
raised = false
begin
  h.seek(h.max_length + 1)
rescue RangeError
  raised = true
end
unless raised
  warn "HKDF failed to reject seek beyond max_length!"
  exit 1
end
puts "WAVE34_PASS"
"""),
        bug_file="lib/hkdf.rb",
        bug_old='    raise RangeError, "cannot seek past #{max_length}" if position > max_length',
        bug_new='    raise RangeError, "cannot seek past #{max_length}" if position > max_length * 2',
        run_config={"entry": "driver.rb"},
        subtopic="rb_hkdf_maxlen_bugfix",
    ))

    # C-rb-09 (bugfix): Default empty-salt zero-byte length bug in lib/hkdf.rb
    _safe_add(train, errors, "w34_c_rb_hkdf_09_bf", lambda: build_bugfix_row(
        task_id="w34_c_rb_hkdf_09_bf",
        split="train",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo2,
        oss_files=["lib/hkdf.rb", "lib/hkdf/version.rb"],
        clean_workspace_files=hkdf_ws("""require "hkdf"

ikm = ["0b" * 22].pack("H*")
got = HKDF.new(ikm, algorithm: "SHA256").read_hex(42)
# RFC 5869 Test Case 3 expected OKM
want = "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"
if got != want
  warn "RFC 5869 TC3 mismatch: #{got} != #{want}"
  exit 1
end
puts "WAVE34_PASS"
"""),
        bug_file="lib/hkdf.rb",
        bug_old="    salt = 0.chr * @digest.digest_length if salt.nil? || salt.empty?",
        bug_new="    salt = \"1\" * @digest.digest_length if salt.nil? || salt.empty?",
        run_config={"entry": "driver.rb"},
        subtopic="rb_hkdf_default_salt_bugfix",
    ))

    # --- Eval Repo: shrinerb/content_disposition (MIT) — RFC 6266 HTTP header escaping (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "shrinerb/content_disposition"
    cd_rb = read_repo_file("ruby", repo3, "lib/content_disposition.rb")
    cd_ver = read_repo_file("ruby", repo3, "lib/content_disposition/version.rb")

    def cd_ws(driver_rb: str) -> dict[str, str]:
        return {
            "lib/content_disposition.rb": cd_rb,
            "lib/content_disposition/version.rb": cd_ver,
            "driver.rb": driver_rb,
        }

    # C-rb-eval-01 (exec): Escaping header-injection quotes/CRLF/semicolons & UTF-8 RFC 5987 encoding
    _safe_add(eval_, errors, "w34_c_rb_cdisp_eval_01", lambda: build_exec_row(
        task_id="w34_c_rb_cdisp_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo3,
        oss_files=["lib/content_disposition.rb", "lib/content_disposition/version.rb"],
        workspace_files=cd_ws("""require "json"
require "content_disposition"

bad_disp = false
begin
  ContentDisposition.format(disposition: "evil\\r\\nX: 1", filename: "a.txt")
rescue ArgumentError
  bad_disp = true
end

puts JSON.generate({
  quote_crlf: ContentDisposition.attachment('a"b;\\r\\nc.txt'),
  utf8_name: ContentDisposition.inline("café report.pdf"),
  no_filename: ContentDisposition.attachment,
  bad_disp_rejected: bad_disp,
})
"""),
        run_config={"entry": "driver.rb"},
        schema_description='JSON object with keys `quote_crlf` (string), `utf8_name` (string), `no_filename` (string), `bad_disp_rejected` (bool).',
        subtopic="rb_cdisp_header_escape",
    ))

    # C-rb-eval-02 (bugfix): Disposition allowlist check removed allowing CRLF header injection in content_disposition.rb
    _safe_add(eval_, errors, "w34_c_rb_cdisp_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_c_rb_cdisp_eval_02_bf",
        split="eval",
        track=TRACK_C_NAME,
        language="ruby",
        oss_repo=repo3,
        oss_files=["lib/content_disposition.rb", "lib/content_disposition/version.rb"],
        clean_workspace_files=cd_ws("""require "content_disposition"

raised = false
begin
  ContentDisposition.format(disposition: "attachment\\r\\nSet-Cookie: a=1", filename: "x.txt")
rescue ArgumentError
  raised = true
end
unless raised
  warn "Arbitrary disposition bypassed allowlist!"
  exit 1
end
unless ContentDisposition.inline("a.txt").start_with?("inline; ")
  warn "Valid inline failed"
  exit 1
end
puts "WAVE34_PASS"
"""),
        bug_file="lib/content_disposition.rb",
        bug_old='    unless [ATTACHMENT, INLINE].include?(disposition.to_s)\n      fail ArgumentError, "unknown disposition: #{disposition.inspect}"\n    end',
        bug_new='    if disposition.to_s.empty?\n      fail ArgumentError, "unknown disposition: #{disposition.inspect}"\n    end',
        run_config={"entry": "driver.rb"},
        subtopic="rb_cdisp_allowlist_bugfix",
    ))


def build_track_c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    _build_ts_track_c(train, eval_, errors)
    _build_python_track_c(train, eval_, errors)
    _build_go_track_c(train, eval_, errors)
    _build_rust_track_c(train, eval_, errors)
    _build_php_track_c(train, eval_, errors)
    _build_ruby_track_c(train, eval_, errors)
    return train, eval_, errors
