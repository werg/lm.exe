#!/usr/bin/env python3
"""Wave 30 TypeScript Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new MIT TypeScript repositories compiled natively with `tsc` -> `node`:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. blakeembrey/change-case  (camel/snake/kebab/pascal/title/dot/path/object key conversion)
    2. egoist/cac               (full multi-file CLI parser: options, subcommands, mri, negations)
    3. tinylibs/tinyspy         (multi-file spy/spyOn/mock/next/restoreAll runtime engine)
    4. radashi-org/radashi      (multi-file typed array/object/deep-equality utilities)
    5. sindresorhus/p-queue     (binary-search lowerBound & priority queue with head compaction)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. antfu/quansync           (sync/async dual-mode generator runner)
    7. unjs/unctx               (sync & AsyncLocalStorage context manager)
    8. Rich-Harris/magic-string (BitSet, Chunk, guessIndent, getRelativePath)
    9. jridgewell/trace-mapping (sourcemap binarySearch, sort, stripFilename)
   10. tinylibs/tinyrainbow     (ANSI color/style code generator)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave30_common import (  # noqa: E402
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
)


def _load_ts_files(repo: str, rels: list[str]) -> tuple[dict[str, str], list[str]]:
    ws: dict[str, str] = {}
    for rf in rels:
        ws[rf] = read_repo_file("typescript", repo, rf)
    return ws, list(rels)


# ---------------------------------------------------------------------------
# 1. blakeembrey/change-case (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_change_case(split: str) -> list[dict[str, Any]]:
    repo = "blakeembrey/change-case"
    rels = [
        "packages/change-case/src/index.ts",
        "packages/change-case/src/keys.ts",
        "packages/title-case/src/index.ts",
    ]
    base_ws, oss_files = _load_ts_files(repo, rels)
    cfg = {"entry": "driver.ts"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "core_case_matrix",
            "Read identifiers from data/names.json and convert each to camelCase, snakeCase, kebabCase, and pascalCase.",
            '["HTTPResponseCode", "user_profile_id", "max-retry-count", "XML2JSONParser"]',
            '''import * as fs from "fs";
import { camelCase, snakeCase, kebabCase, pascalCase } from "./packages/change-case/src/index";

const names: string[] = JSON.parse(fs.readFileSync("data/names.json", "utf8"));
const out = {
  exit_code: 0,
  camel: names.map((s) => camelCase(s)),
  snake: names.map((s) => snakeCase(s)),
  kebab: names.map((s) => kebabCase(s)),
  pascal: names.map((s) => pascalCase(s)),
};
console.log(JSON.stringify(out));
''',
            'JSON object with keys: `exit_code` (int), `camel`, `snake`, `kebab`, `pascal` (each a list of 4 strings).',
        ),
        (
            "nested_object_keys",
            "Recursively convert nested JSON config object keys with change-case `keys.ts` (`camelCase` and `snakeCase`, depth=2).",
            '{"api_endpoint":"/v2","retry_policy":{"max_attempts":3,"backoff_ms":250}}',
            '''import * as fs from "fs";
import * as keys from "./packages/change-case/src/keys";

const obj = JSON.parse(fs.readFileSync("data/cfg.json", "utf8"));
const camelObj: any = keys.camelCase(obj, 2);
const snakeAgain: any = keys.snakeCase(camelObj, 2);
console.log(JSON.stringify({
  exit_code: 0,
  camel_top_keys: Object.keys(camelObj).sort(),
  camel_nested_keys: Object.keys(camelObj.retryPolicy).sort(),
  roundtrip_eq: JSON.stringify(snakeAgain) === JSON.stringify(obj),
}));
''',
            'JSON object with keys: `exit_code` (int), `camel_top_keys` (sorted list of 2 strings), `camel_nested_keys` (sorted list of 2 strings), `roundtrip_eq` (bool).',
        ),
        (
            "title_case_headlines",
            "Format headlines from data/titles.json with `titleCase` (default and `sentenceCase: true`).",
            '["a tale of two cities", "the quick brown fox in the forest", "how to use HTTP and JSON"]',
            '''import * as fs from "fs";
import { titleCase } from "./packages/title-case/src/index";

const lines: string[] = JSON.parse(fs.readFileSync("data/titles.json", "utf8"));
console.log(JSON.stringify({
  exit_code: 0,
  titled: lines.map((s) => titleCase(s)),
  sentenced: lines.map((s) => titleCase(s, { sentenceCase: true })),
}));
''',
            'JSON object with keys: `exit_code` (int), `titled` (list of 3 strings), `sentenced` (list of 3 strings).',
        ),
        (
            "prefix_suffix_and_delimiters",
            "Test `constantCase`, `dotCase`, `pathCase`, `trainCase`, and `prefixCharacters`/`suffixCharacters` preservation.",
            '["__private_field__", "myServiceName", "v2_api_key"]',
            '''import * as fs from "fs";
import { constantCase, dotCase, pathCase, trainCase, camelCase } from "./packages/change-case/src/index";

const items: string[] = JSON.parse(fs.readFileSync("data/items.json", "utf8"));
console.log(JSON.stringify({
  exit_code: 0,
  constant: items.map((s) => constantCase(s)),
  dot: items.map((s) => dotCase(s)),
  path: items.map((s) => pathCase(s)),
  train: items.map((s) => trainCase(s)),
  preserved_prefix: camelCase(items[0], { prefixCharacters: "_", suffixCharacters: "_" }),
}));
''',
            'JSON object with keys: `exit_code` (int), `constant`, `dot`, `path`, `train` (each list of 3 strings), `preserved_prefix` (string).',
        ),
        (
            "custom_split_and_capital",
            "Apply `capitalCase`, `sentenceCase`, and `camelCase` with `mergeAmbiguousCharacters: true` on alphanumeric tokens.",
            '["version2Release", "sha256Hash", "order_item_99"]',
            '''import * as fs from "fs";
import { capitalCase, sentenceCase, camelCase } from "./packages/change-case/src/index";

const toks: string[] = JSON.parse(fs.readFileSync("data/toks.json", "utf8"));
console.log(JSON.stringify({
  exit_code: 0,
  capital: toks.map((s) => capitalCase(s)),
  sentence: toks.map((s) => sentenceCase(s)),
  merged_camel: toks.map((s) => camelCase(s, { mergeAmbiguousCharacters: true })),
}));
''',
            'JSON object with keys: `exit_code` (int), `capital`, `sentence`, `merged_camel` (each list of 3 strings).',
        ),
    ]

    data_files = ["data/names.json", "data/cfg.json", "data/titles.json", "data/items.json", "data/toks.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.ts"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-ts-exec-changecase-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "camel_first_word_upper",
            "packages/change-case/src/index.ts",
            "if (index === 0) return lower(word);",
            "if (index === 0) return upper(word);",
            "camelCase uppercased the first word (`upper(word)`) instead of lowercasing it.",
            '''import { camelCase } from "./packages/change-case/src/index";
const got = camelCase("hello_world_test");
if (got !== "helloWorldTest") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "kebab_delimiter",
            "packages/change-case/src/index.ts",
            'export function kebabCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: "-", ...options });\n}',
            'export function kebabCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: "_", ...options });\n}',
            "kebabCase used `'_'` instead of `'-'` as delimiter.",
            '''import { kebabCase } from "./packages/change-case/src/index";
const got = kebabCase("userProfileName");
if (got !== "user-profile-name") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "snake_delimiter",
            "packages/change-case/src/index.ts",
            'export function snakeCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: "_", ...options });\n}',
            'export function snakeCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: ".", ...options });\n}',
            "snakeCase used `'.'` instead of `'_'` as delimiter.",
            '''import { snakeCase } from "./packages/change-case/src/index";
const got = snakeCase("parseJsonBody");
if (got !== "parse_json_body") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "path_delimiter",
            "packages/change-case/src/index.ts",
            'export function pathCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: "/", ...options });\n}',
            'export function pathCase(input: string, options?: Options) {\n  return noCase(input, { delimiter: "-", ...options });\n}',
            "pathCase used `'-'` instead of `'/'` as delimiter.",
            '''import { pathCase } from "./packages/change-case/src/index";
const got = pathCase("apiUsersList");
if (got !== "api/users/list") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "train_delimiter",
            "packages/change-case/src/index.ts",
            'export function trainCase(input: string, options?: Options) {\n  return capitalCase(input, { delimiter: "-", ...options });\n}',
            'export function trainCase(input: string, options?: Options) {\n  return capitalCase(input, { delimiter: "_", ...options });\n}',
            "trainCase used `'_'` instead of `'-'` as delimiter.",
            '''import { trainCase } from "./packages/change-case/src/index";
const got = trainCase("content_type_header");
if (got !== "Content-Type-Header") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.ts"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-ts-bugfix-changecase-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.ts"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. egoist/cac (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_cac(split: str) -> list[dict[str, Any]]:
    repo = "egoist/cac"
    rels = ["src/cac.ts", "src/command.ts", "src/index.ts", "src/mri.ts", "src/option.ts", "src/runtime.ts", "src/utils.ts"]
    base_ws, oss_files = _load_ts_files(repo, rels)
    cfg = {"entry": "driver.ts"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "subcommand_and_options",
            "Parse CLI arguments from data/argv.json against a cac `deploy <env> [...files]` command with typed/default options.",
            '["node", "cli", "deploy", "prod", "a.yml", "b.yml", "--retries", "5", "--dry-run"]',
            '''import * as fs from "fs";
import cac from "./src/index";

const cli = cac("cli");
let captured: any = null;
cli
  .command("deploy <env> [...files]", "Deploy files")
  .option("--retries <n>", "Retry count", { default: 2 })
  .option("--dry-run", "Dry run", { default: false })
  .action((env: string, files: string[], opts: any) => {
    captured = { env, files, retries: opts.retries, dry_run: opts.dryRun };
  });

const argv: string[] = JSON.parse(fs.readFileSync("data/argv.json", "utf8"));
cli.parse(argv);
console.log(JSON.stringify({ exit_code: 0, ...captured }));
''',
            'JSON object with keys: `exit_code` (int), `env` (string), `files` (list of 2 strings), `retries` (int), `dry_run` (bool).',
        ),
        (
            "negated_and_dot_options",
            "Parse `--no-cache` negation and dot-nested `--env.host` / `--env.port` options via cac.",
            '["node", "app", "--no-cache", "--env.host", "db.local", "--env.port", "5432"]',
            '''import * as fs from "fs";
import cac from "./src/index";

const cli = cac("app");
cli.option("--no-cache", "Disable cache");
cli.option("--env.* [value]", "Environment variables");
const argv: string[] = JSON.parse(fs.readFileSync("data/argv.json", "utf8"));
const parsed = cli.parse(argv, { run: false });
console.log(JSON.stringify({
  exit_code: 0,
  cache: parsed.options.cache,
  host: parsed.options.env.host,
  port: parsed.options.env.port,
}));
''',
            'JSON object with keys: `exit_code` (int), `cache` (bool), `host` (string), `port` (int).',
        ),
        (
            "aliases_and_array_type",
            "Parse short aliases (`-t`), repeated array options (`type: [String]`), and global options on a subcommand.",
            '["node", "tool", "build", "-t", "es2022", "-t", "cjs", "-v"]',
            '''import * as fs from "fs";
import cac from "./src/index";

const cli = cac("tool");
cli.option("-v, --verbose", "Verbose logging", { default: false });
let res: any = null;
cli
  .command("build", "Build project")
  .option("-t, --target <t>", "Target", { type: [String] })
  .action((opts: any) => {
    res = { targets: opts.target, verbose: opts.verbose };
  });
const argv: string[] = JSON.parse(fs.readFileSync("data/argv.json", "utf8"));
cli.parse(argv);
console.log(JSON.stringify({ exit_code: 0, ...res }));
''',
            'JSON object with keys: `exit_code` (int), `targets` (list of 2 strings), `verbose` (bool).',
        ),
        (
            "double_dash_passthrough",
            "Parse positional arguments before and after `--` separator with cac.",
            '["node", "runner", "test", "unit", "--", "--grep", "auth"]',
            '''import * as fs from "fs";
import cac from "./src/index";

const cli = cac("runner");
let out: any = null;
cli.command("test <suite>", "Run suite").action((suite: string, opts: any) => {
  out = { suite, passthrough: opts["--"] };
});
const argv: string[] = JSON.parse(fs.readFileSync("data/argv.json", "utf8"));
cli.parse(argv);
console.log(JSON.stringify({ exit_code: 0, ...out }));
''',
            'JSON object with keys: `exit_code` (int), `suite` (string), `passthrough` (list of 2 strings).',
        ),
        (
            "missing_required_arg_error",
            "Verify cac throws CACError when a required positional arg is missing and succeeds when provided.",
            '["node", "svc", "rm"]',
            '''import * as fs from "fs";
import cac from "./src/index";

const cli = cac("svc");
cli.command("rm <target>", "Remove target").action(() => {});
const argv: string[] = JSON.parse(fs.readFileSync("data/argv.json", "utf8"));
let errName = "";
let threw = false;
try {
  cli.parse(argv);
} catch (e: any) {
  threw = true;
  errName = e.name;
}
console.log(JSON.stringify({ exit_code: 0, threw, error_name: errName }));
''',
            'JSON object with keys: `exit_code` (int), `threw` (bool), `error_name` (string).',
        ),
    ]

    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws["data/argv.json"] = data_txt
        ws["driver.ts"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-ts-exec-cac-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "option_negated_prefix",
            "src/option.ts",
            "if (name.startsWith('no-')) {\n          this.negated = true\n          name = name.replace(NEGATED_PREFIX_RE, '')\n        }",
            "if (name.startsWith('no-')) {\n          this.negated = false\n          name = name.replace(NEGATED_PREFIX_RE, '')\n        }",
            "Option constructor set `this.negated = false` instead of `true` when parsing `--no-*` flags.",
            '''import cac from "./src/index";
const cli = cac("app");
cli.option("--no-color", "Disable color");
const parsed = cli.parse(["node", "app"], { run: false });
if (parsed.options.color !== true) {
  console.error("FAIL: default for --no-color should be true, got", parsed.options.color);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "mri_bool_false_str",
            "src/mri.ts",
            "if (val === 'false') {\n      next = false\n    } else if (val === 'true') {\n      next = true",
            "if (val === 'false') {\n      next = true\n    } else if (val === 'true') {\n      next = false",
            "mri `toVal` swapped `true` and `false` when parsing explicit boolean option strings.",
            '''import cac from "./src/index";
const cli = cac("app");
cli.option("--debug", "Debug");
const p1 = cli.parse(["node", "app", "--debug=false"], { run: false });
const p2 = cli.parse(["node", "app", "--debug=true"], { run: false });
if (p1.options.debug !== false || p2.options.debug !== true) {
  console.error("FAIL:", p1.options, p2.options);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "option_required_angle_bracket",
            "src/option.ts",
            "if (rawName.includes('<')) {\n      this.required = true\n    }",
            "if (rawName.includes('<')) {\n      this.required = false\n    }",
            "Option constructor set `this.required = false` instead of `true` for `<required>` angle-bracket options.",
            '''import cac from "./src/index";
const cli = cac("app");
cli.command("run", "Run").option("--out <file>", "Output file").action(() => {});
let threw = false;
try {
  cli.parse(["node", "app", "run", "--out"]);
} catch (e) {
  threw = true;
}
if (!threw) {
  console.error("FAIL: missing required <file> must throw");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "utils_camelcase_option",
            "src/utils.ts",
            "export function camelcase(input: string): string {\n  return input.replaceAll(/([a-z])-([a-z])/g, (_, p1, p2) => {\n    return p1 + p2.toUpperCase()\n  })\n}",
            "export function camelcase(input: string): string {\n  return input.replaceAll(/([a-z])-([a-z])/g, (_, p1, p2) => {\n    return p1 + p2.toLowerCase()\n  })\n}",
            "camelcase lowercased `p2` instead of uppercasing it when converting hyphenated CLI flags.",
            '''import cac from "./src/index";
const cli = cac("app");
cli.option("--max-depth <n>", "Max depth");
const p = cli.parse(["node", "app", "--max-depth", "4"], { run: false });
if (p.options.maxDepth !== 4) {
  console.error("FAIL: maxDepth=", p.options.maxDepth, p.options);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "command_missing_arg_check",
            "src/command.ts",
            "if (this.cli.args.length < minimalArgsCount) {",
            "if (this.cli.args.length > minimalArgsCount) {",
            "Command.checkRequiredArgs inverted `<` to `>`, failing to catch missing required positional arguments.",
            '''import cac from "./src/index";
const cli = cac("app");
cli.command("copy <src> <dst>", "Copy").action(() => {});
let threw = false;
try {
  cli.parse(["node", "app", "copy", "only_one"]);
} catch (e) {
  threw = true;
}
if (!threw) {
  console.error("FAIL: missing <dst> must throw");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.ts"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-ts-bugfix-cac-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.ts"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. tinylibs/tinyspy (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_tinyspy(split: str) -> list[dict[str, Any]]:
    repo = "tinylibs/tinyspy"
    rels = [
        "optional-types.d.ts", "src/constants.ts", "src/index.ts",
        "src/internal.ts", "src/restoreAll.ts", "src/spy.ts",
        "src/spyOn.ts", "src/utils.ts",
    ]
    base_ws, oss_files = _load_ts_files(repo, rels)
    cfg = {"entry": "driver.ts"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "spy_calls_and_returns",
            "Wrap a pure multiplier function with `spy`, invoke it on inputs from data/inputs.json, and inspect `callCount`, `calls`, and `returns`.",
            '[[2,3],[5,4],[7,1]]',
            '''import * as fs from "fs";
import { spy } from "./src/index";

const pairs: [number, number][] = JSON.parse(fs.readFileSync("data/inputs.json", "utf8"));
const fn = spy((a: number, b: number) => a * b);
for (const [a, b] of pairs) fn(a, b);
console.log(JSON.stringify({
  exit_code: 0,
  called: fn.called,
  call_count: fn.callCount,
  returns: fn.returns,
  last_args: fn.calls[fn.calls.length - 1],
}));
''',
            'JSON object with keys: `exit_code` (int), `called` (bool), `call_count` (int), `returns` (list of 3 ints), `last_args` (list of 2 ints).',
        ),
        (
            "spyon_and_restore",
            "Spy on an object method with a mock implementation, verify call tracking, call `restore()`, and verify original method returns.",
            '{"base":10,"deltas":[3,5]}',
            '''import * as fs from "fs";
import { spyOn } from "./src/index";

const cfg = JSON.parse(fs.readFileSync("data/cfg.json", "utf8"));
const calc = {
  add(x: number) { return cfg.base + x; },
};
const s = spyOn(calc, "add", (x: number) => x * 10);
const mocked = cfg.deltas.map((d: number) => calc.add(d));
const countBefore = s.callCount;
s.restore();
const realVal = calc.add(cfg.deltas[0]);
console.log(JSON.stringify({
  exit_code: 0,
  mocked,
  count_before: countBefore,
  called: s.called,
  real_val: realVal,
}));
''',
            'JSON object with keys: `exit_code` (int), `mocked` (list of 2 ints), `count_before` (int), `called` (bool), `real_val` (int).',
        ),
        (
            "next_queue_override",
            "Queue one-shot return overrides with `spy.nextResult(...)` and `spy.nextError(...)` and observe fallback to the base implementation.",
            '[100, 200]',
            '''import * as fs from "fs";
import { spy } from "./src/index";

const queued: number[] = JSON.parse(fs.readFileSync("data/next.json", "utf8"));
const s = spy((x: number) => x + 1);
s.nextResult(queued[0]);
s.nextError(new Error("boom"));
s.nextResult(queued[1]);
const r1 = s(1);
let errMsg = "";
try { s(2); } catch (e: any) { errMsg = e.message; }
const r3 = s(3);
const r4 = s(4);
console.log(JSON.stringify({
  exit_code: 0,
  r1,
  err_msg: errMsg,
  r3,
  r4,
  call_count: s.callCount,
}));
''',
            'JSON object with keys: `exit_code` (int), `r1` (int), `err_msg` (string), `r3` (int), `r4` (int), `call_count` (int).',
        ),
        (
            "reset_and_restore_all",
            "Create two `spyOn` instances across two services, reset one spy's history, then invoke `restoreAll()` and verify original behavior.",
            '{"x":4}',
            '''import * as fs from "fs";
import { spyOn, restoreAll } from "./src/index";

const { x } = JSON.parse(fs.readFileSync("data/x.json", "utf8"));
const svc = {
  inc(n: number) { return n + 1; },
  dbl(n: number) { return n * 2; },
};
const s1 = spyOn(svc, "inc", () => 99);
const s2 = spyOn(svc, "dbl", () => 88);
const m1 = svc.inc(x);
const m2 = svc.dbl(x);
s1.reset();
const countAfterReset = s1.callCount;
restoreAll();
console.log(JSON.stringify({
  exit_code: 0,
  mocked: [m1, m2],
  count_after_reset: countAfterReset,
  after_restore: [svc.inc(x), svc.dbl(x)],
}));
''',
            'JSON object with keys: `exit_code` (int), `mocked` (list of 2 ints), `count_after_reset` (int), `after_restore` (list of 2 ints).',
        ),
        (
            "will_call_swap",
            "Swap a spy's implementation dynamically via `willCall(...)` and track all results across calls.",
            '[2, 3, 4]',
            '''import * as fs from "fs";
import { spyOn } from "./src/index";

const xs: number[] = JSON.parse(fs.readFileSync("data/xs.json", "utf8"));
const obj = { calc(n: number) { return n + 10; } };
const s = spyOn(obj, "calc");
const a = obj.calc(xs[0]);
s.willCall((n: number) => n * n);
const b = obj.calc(xs[1]);
const c = obj.calc(xs[2]);
console.log(JSON.stringify({
  exit_code: 0,
  outputs: [a, b, c],
  returns: s.returns,
  length: s.length,
}));
''',
            'JSON object with keys: `exit_code` (int), `outputs` (list of 3 ints), `returns` (list of 3 ints), `length` (int).',
        ),
    ]

    data_files = ["data/inputs.json", "data/cfg.json", "data/next.json", "data/x.json", "data/xs.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.ts"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-ts-exec-tinyspy-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "callcount_increment",
            "src/internal.ts",
            "state.called = true\n    state.callCount++",
            "state.called = true\n    state.callCount += 2",
            "createInternalSpy incremented `state.callCount` by 2 instead of 1 on each invocation.",
            '''import { spy } from "./src/index";
const s = spy(() => 1);
s();
s();
if (s.callCount !== 2) {
  console.error("FAIL: callCount=", s.callCount);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "next_pop_instead_of_shift",
            "src/internal.ts",
            "const next = state.next.shift()",
            "const next = state.next.pop()",
            "createInternalSpy used `state.next.pop()` (LIFO) instead of `shift()` (FIFO) for queued one-shot results.",
            '''import { spy } from "./src/index";
const s = spy(() => 0);
s.nextResult(10);
s.nextResult(20);
if (s() !== 10 || s() !== 20) {
  console.error("FAIL: nextResult order wrong");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "reset_keeps_calls",
            "src/internal.ts",
            "state.called = false\n  state.callCount = 0\n  state.calls = []\n  state.results = []",
            "state.called = false\n  state.callCount = 0\n  state.calls = state.calls || []\n  state.results = []",
            "reset() forgot to clear `state.calls = []`, leaving stale argument history after reset.",
            '''import { spy } from "./src/index";
const s = spy((x: number) => x);
s(42);
s.reset();
if (s.calls.length !== 0) {
  console.error("FAIL: calls not cleared:", s.calls);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "returns_maps_type_not_result",
            "src/internal.ts",
            "get: () => state.results.map(([, r]) => r),",
            "get: () => state.results.map(([t]) => t),",
            "populateSpy mapped `returns` to the status tag (`'ok'`) instead of the return value `r`.",
            '''import { spy } from "./src/index";
const s = spy((x: number) => x * 3);
s(5);
if (s.returns[0] !== 15) {
  console.error("FAIL: returns=", s.returns);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "restore_all_noop",
            "src/restoreAll.ts",
            "export function restoreAll() {\n  for (let fn of spies) {\n    fn.restore()\n  }\n  spies.clear()\n}",
            "export function restoreAll() {\n  spies.clear()\n}",
            "restoreAll() cleared the `spies` set without calling `fn.restore()` on registered spies.",
            '''import { spyOn, restoreAll } from "./src/index";
const obj = { f: () => "orig" };
spyOn(obj, "f", () => "mock");
restoreAll();
if (obj.f() !== "orig") {
  console.error("FAIL: not restored, got", obj.f());
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.ts"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-ts-bugfix-tinyspy-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.ts"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. radashi-org/radashi (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_radashi(split: str) -> list[dict[str, Any]]:
    repo = "radashi-org/radashi"
    rels = [
        "src/array/cluster.ts", "src/array/group.ts", "src/array/fork.ts",
        "src/array/boil.ts", "src/array/counting.ts", "src/array/unique.ts",
        "src/object/omit.ts", "src/object/shake.ts", "src/typed/isEqual.ts",
    ]
    base_ws, oss_files = _load_ts_files(repo, rels)
    cfg = {"entry": "driver.ts"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "cluster_and_fork",
            "Cluster numbers from data/nums.json into size-3 chunks and fork even vs odd elements.",
            '[1, 2, 3, 4, 5, 6, 7]',
            '''import * as fs from "fs";
import { cluster } from "./src/array/cluster";
import { fork } from "./src/array/fork";

const nums: number[] = JSON.parse(fs.readFileSync("data/nums.json", "utf8"));
const [evens, odds] = fork(nums, (n) => n % 2 === 0);
console.log(JSON.stringify({
  exit_code: 0,
  chunks: cluster(nums, 3),
  evens,
  odds,
}));
''',
            'JSON object with keys: `exit_code` (int), `chunks` (list of lists of ints), `evens` (list of ints), `odds` (list of ints).',
        ),
        (
            "group_and_counting",
            "Group and count task records loaded from data/tasks.json by status and find the highest-priority item with `boil`.",
            '[{"id":1,"status":"open","prio":3},{"id":2,"status":"done","prio":5},{"id":3,"status":"open","prio":9},{"id":4,"status":"done","prio":1}]',
            '''import * as fs from "fs";
import { group } from "./src/array/group";
import { counting } from "./src/array/counting";
import { boil } from "./src/array/boil";

const tasks: { id: number; status: string; prio: number }[] = JSON.parse(fs.readFileSync("data/tasks.json", "utf8"));
const grouped = group(tasks, (t) => t.status);
const counts = counting(tasks, (t) => t.status);
const top = boil(tasks, (a, b) => (a.prio > b.prio ? a : b));
console.log(JSON.stringify({
  exit_code: 0,
  open_ids: (grouped.open || []).map((t) => t.id),
  counts: { done: counts.done, open: counts.open },
  top_id: top?.id,
}));
''',
            'JSON object with keys: `exit_code` (int), `open_ids` (list of ints), `counts` (object `{done, open}`), `top_id` (int).',
        ),
        (
            "omit_and_shake",
            "Remove sensitive keys via `omit` and strip nullish values via `shake` on a user profile JSON object.",
            '{"id":7,"name":"Ada","secret":"x","bio":null,"role":"admin"}',
            '''import * as fs from "fs";
import { omit } from "./src/object/omit";
import { shake } from "./src/object/shake";

const raw = JSON.parse(fs.readFileSync("data/user.json", "utf8"));
const pub = omit(raw, ["secret"]);
const clean = shake(pub, (v) => v === null);
console.log(JSON.stringify({
  exit_code: 0,
  keys: Object.keys(clean).sort(),
  has_secret: "secret" in clean,
  has_bio: "bio" in clean,
}));
''',
            'JSON object with keys: `exit_code` (int), `keys` (sorted list of 3 strings), `has_secret` (bool), `has_bio` (bool).',
        ),
        (
            "unique_by_key",
            "Deduplicate events from data/events.json using `unique` with a key selector while preserving first-seen order.",
            '[{"k":"a","v":1},{"k":"b","v":2},{"k":"a","v":9},{"k":"c","v":3},{"k":"b","v":8}]',
            '''import * as fs from "fs";
import { unique } from "./src/array/unique";

const evs: { k: string; v: number }[] = JSON.parse(fs.readFileSync("data/events.json", "utf8"));
const dedup = unique(evs, (e) => e.k);
console.log(JSON.stringify({
  exit_code: 0,
  keys: dedup.map((e) => e.k),
  vals: dedup.map((e) => e.v),
}));
''',
            'JSON object with keys: `exit_code` (int), `keys` (list of 3 strings), `vals` (list of 3 ints).',
        ),
        (
            "deep_is_equal",
            "Run `isEqual` across nested objects, arrays, Dates, and mismatched types loaded from data/eq.json.",
            '{"a":{"x":[1,2],"y":{"z":true}},"b":{"y":{"z":true},"x":[1,2]},"c":{"x":[1,3],"y":{"z":true}}}',
            '''import * as fs from "fs";
import { isEqual } from "./src/typed/isEqual";

const d = JSON.parse(fs.readFileSync("data/eq.json", "utf8"));
console.log(JSON.stringify({
  exit_code: 0,
  ab: isEqual(d.a, d.b),
  ac: isEqual(d.a, d.c),
  date_eq: isEqual(new Date(1000), new Date(1000)),
  date_ne: isEqual(new Date(1000), new Date(2000)),
  nan_eq: isEqual(NaN, NaN),
}));
''',
            'JSON object with keys: `exit_code` (int), `ab` (bool), `ac` (bool), `date_eq` (bool), `date_ne` (bool), `nan_eq` (bool).',
        ),
    ]

    data_files = ["data/nums.json", "data/tasks.json", "data/user.json", "data/events.json", "data/eq.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.ts"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-ts-exec-radashi-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "cluster_step_stride",
            "src/array/cluster.ts",
            "for (let i = 0; i < array.length; i += size) {\n      clusters.push(array.slice(i, i + size))\n    }",
            "for (let i = 0; i < array.length; i += size) {\n      clusters.push(array.slice(i, i + size - 1))\n    }",
            "cluster sliced `i + size - 1` instead of `i + size`, dropping the last element of every chunk.",
            '''import { cluster } from "./src/array/cluster";
const got = cluster([1, 2, 3, 4], 2);
if (JSON.stringify(got) !== "[[1,2],[3,4]]") {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "fork_bucket_swap",
            "src/array/fork.ts",
            "forked[condition(item) ? 0 : 1].push(item)",
            "forked[condition(item) ? 1 : 0].push(item)",
            "fork swapped bucket indices (`1 : 0` instead of `0 : 1`), putting truthy items into the second tuple slot.",
            '''import { fork } from "./src/array/fork";
const [evens, odds] = fork([1, 2, 3, 4], (n) => n % 2 === 0);
if (JSON.stringify(evens) !== "[2,4]" || JSON.stringify(odds) !== "[1,3]") {
  console.error("FAIL:", evens, odds);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "counting_overwrite",
            "src/array/counting.ts",
            "acc[id] = (acc[id] ?? 0) + 1",
            "acc[id] = 1",
            "counting assigned `1` instead of incrementing `(acc[id] ?? 0) + 1`.",
            '''import { counting } from "./src/array/counting";
const got = counting(["a", "b", "a", "a"], (x) => x);
if (got.a !== 3 || got.b !== 1) {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "omit_mutates_skipped",
            "src/object/omit.ts",
            "delete acc[key]\n      return acc",
            "return acc",
            "omit failed to delete `acc[key]`, returning an unmodified copy of the object.",
            '''import { omit } from "./src/object/omit";
const got = omit({ a: 1, b: 2, c: 3 }, ["b"]);
if ("b" in got || got.a !== 1 || got.c !== 3) {
  console.error("FAIL:", got);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "isequal_null_guard",
            "src/typed/isEqual.ts",
            "if (Object.is(x, y)) {\n    return true\n  }",
            "if (Object.is(x, y)) {\n    return false\n  }",
            "isEqual returned `false` on `Object.is(x, y)` identical values.",
            '''import { isEqual } from "./src/typed/isEqual";
if (!isEqual(42, 42) || !isEqual({ a: 1 }, { a: 1 }) || isEqual({ a: 1 }, { a: 2 })) {
  console.error("FAIL: isEqual broken");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.ts"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-ts-bugfix-radashi-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.ts"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. sindresorhus/p-queue (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_pqueue(split: str) -> list[dict[str, Any]]:
    repo = "sindresorhus/p-queue"
    rels = ["source/lower-bound.ts", "source/priority-queue.ts", "source/queue.ts", "source/options.ts"]
    base_ws, oss_files = _load_ts_files(repo, rels)
    cfg = {"entry": "driver.ts"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "priority_dequeue_order",
            "Enqueue labeled tasks with priorities from data/jobs.json into PriorityQueue and drain in priority/FIFO order.",
            '[{"name":"low","p":1},{"name":"high1","p":10},{"name":"mid","p":5},{"name":"high2","p":10},{"name":"zero","p":0}]',
            '''import * as fs from "fs";
import PriorityQueue from "./source/priority-queue";

const jobs: { name: string; p: number }[] = JSON.parse(fs.readFileSync("data/jobs.json", "utf8"));
const q = new PriorityQueue();
const order: string[] = [];
for (const j of jobs) {
  q.enqueue(async () => { order.push(j.name); }, { priority: j.p });
}
(async () => {
  while (q.size > 0) {
    const fn = q.dequeue();
    if (fn) await fn();
  }
  console.log(JSON.stringify({ exit_code: 0, order, final_size: q.size }));
})();
''',
            'JSON object with keys: `exit_code` (int), `order` (list of 5 job names in highest-priority-first, FIFO tie-break order), `final_size` (int).',
        ),
        (
            "set_priority_promotion",
            "Enqueue tasks with IDs, promote a low-priority task via `setPriority(id, newPriority)`, and record drain order.",
            '[{"id":"t1","p":2},{"id":"t2","p":5},{"id":"t3","p":1}]',
            '''import * as fs from "fs";
import PriorityQueue from "./source/priority-queue";

const jobs: { id: string; p: number }[] = JSON.parse(fs.readFileSync("data/jobs.json", "utf8"));
const q = new PriorityQueue();
const order: string[] = [];
for (const j of jobs) {
  q.enqueue(async () => { order.push(j.id); }, { id: j.id, priority: j.p });
}
q.setPriority("t3", 9);
(async () => {
  while (q.size > 0) await q.dequeue()!();
  console.log(JSON.stringify({ exit_code: 0, order }));
})();
''',
            'JSON object with keys: `exit_code` (int), `order` (list of 3 task IDs after promoting `t3` to priority 9).',
        ),
        (
            "filter_by_priority",
            "Query `filter({ priority })` counts and interleaved enqueue/dequeue compaction on PriorityQueue.",
            '[1, 5, 5, 2, 9, 5]',
            '''import * as fs from "fs";
import PriorityQueue from "./source/priority-queue";

const prios: number[] = JSON.parse(fs.readFileSync("data/prios.json", "utf8"));
const q = new PriorityQueue();
for (const p of prios) q.enqueue(async () => {}, { priority: p });
const count5 = q.filter({ priority: 5 }).length;
const count9 = q.filter({ priority: 9 }).length;
q.dequeue();
const count9After = q.filter({ priority: 9 }).length;
console.log(JSON.stringify({ exit_code: 0, count5, count9, count9_after: count9After, remaining: q.size }));
''',
            'JSON object with keys: `exit_code` (int), `count5` (int), `count9` (int), `count9_after` (int), `remaining` (int).',
        ),
        (
            "lower_bound_positions",
            "Compute insertion indices using `lowerBound` on a sorted array for multiple probe values.",
            '{"arr":[10,20,20,30,40],"probes":[5,20,25,40,50]}',
            '''import * as fs from "fs";
import lowerBound from "./source/lower-bound";

const d = JSON.parse(fs.readFileSync("data/lb.json", "utf8"));
const idxs = d.probes.map((v: number) => lowerBound(d.arr, v, (a: number, b: number) => a - b));
console.log(JSON.stringify({ exit_code: 0, indices: idxs }));
''',
            'JSON object with keys: `exit_code` (int), `indices` (list of 5 ints).',
        ),
        (
            "empty_reuse_cycle",
            "Drain PriorityQueue completely, check `dequeue()` returns undefined when empty, then enqueue a second wave with negative priorities.",
            '[[-5,"neg"],[0,"zero"],[3,"pos"]]',
            '''import * as fs from "fs";
import PriorityQueue from "./source/priority-queue";

const items: [number, string][] = JSON.parse(fs.readFileSync("data/wave.json", "utf8"));
const q = new PriorityQueue();
q.enqueue(async () => {}, { priority: 1 });
q.dequeue();
const emptyDeq = q.dequeue() === undefined;
const order: string[] = [];
for (const [p, name] of items) {
  q.enqueue(async () => { order.push(name); }, { priority: p });
}
(async () => {
  while (q.size > 0) await q.dequeue()!();
  console.log(JSON.stringify({ exit_code: 0, empty_deq_undef: emptyDeq, order }));
})();
''',
            'JSON object with keys: `exit_code` (int), `empty_deq_undef` (bool), `order` (list of 3 strings).',
        ),
    ]

    data_files = ["data/jobs.json", "data/jobs.json", "data/prios.json", "data/lb.json", "data/wave.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.ts"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-ts-exec-pqueue-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "lowerbound_comparator_sign",
            "source/lower-bound.ts",
            "if (comparator(array[it]!, value) <= 0) {",
            "if (comparator(array[it]!, value) < 0) {",
            "lowerBound used strict `< 0` instead of `<= 0`, breaking FIFO ordering for equal-priority items.",
            '''import PriorityQueue from "./source/priority-queue";
const q = new PriorityQueue();
const out: string[] = [];
q.enqueue(async () => { out.push("p5_first"); }, { priority: 5 });
q.enqueue(async () => { out.push("p1"); }, { priority: 1 });
q.enqueue(async () => { out.push("p5_second"); }, { priority: 5 });
(async () => {
  while (q.size > 0) await q.dequeue()!();
  if (JSON.stringify(out) !== '["p5_first","p5_second","p1"]') {
    console.error("FAIL:", out);
    process.exit(1);
  }
  console.log("WAVE30_ALL_TESTS_PASSED");
})();
''',
        ),
        (
            "tail_fastpath_direction",
            "source/priority-queue.ts",
            "if (this.#queue.at(-1)!.priority! >= priority) {",
            "if (this.#queue.at(-1)!.priority! <= priority) {",
            "PriorityQueue.enqueue reversed the tail fast-path comparison (`<=` instead of `>=`), appending higher-priority items at the back.",
            '''import PriorityQueue from "./source/priority-queue";
const q = new PriorityQueue();
const out: string[] = [];
q.enqueue(async () => { out.push("low"); }, { priority: 1 });
q.enqueue(async () => { out.push("high"); }, { priority: 10 });
(async () => {
  while (q.size > 0) await q.dequeue()!();
  if (out[0] !== "high") {
    console.error("FAIL:", out);
    process.exit(1);
  }
  console.log("WAVE30_ALL_TESTS_PASSED");
})();
''',
        ),
        (
            "dequeue_head_advance",
            "source/priority-queue.ts",
            "this.#queue[this.#head] = undefined;\n\t\tthis.#head++;",
            "this.#queue[this.#head] = undefined;",
            "PriorityQueue.dequeue forgot `this.#head++`, leaving `size` unchanged and returning `undefined` on subsequent dequeues.",
            '''import PriorityQueue from "./source/priority-queue";
const q = new PriorityQueue();
q.enqueue(async () => {}, { priority: 1 });
q.enqueue(async () => {}, { priority: 2 });
q.dequeue();
if (q.size !== 1 || q.dequeue() === undefined) {
  console.error("FAIL: size=", q.size);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "size_formula",
            "source/priority-queue.ts",
            "get size(): number {\n\t\treturn this.#queue.length - this.#head;\n\t}",
            "get size(): number {\n\t\treturn this.#queue.length;\n\t}",
            "PriorityQueue.size returned `this.#queue.length` instead of `this.#queue.length - this.#head`.",
            '''import PriorityQueue from "./source/priority-queue";
const q = new PriorityQueue();
q.enqueue(async () => {}, { priority: 1 });
q.enqueue(async () => {}, { priority: 2 });
q.dequeue();
if (q.size !== 1) {
  console.error("FAIL: size=", q.size);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
        (
            "lowerbound_step_calc",
            "source/lower-bound.ts",
            "first = ++it;\n\t\t\tcount -= step + 1;",
            "first = ++it;\n\t\t\tcount -= step + 2;",
            "lowerBound subtracted `step + 2` instead of `step + 1` from `count`, skipping elements in the right half.",
            '''import lowerBound from "./source/lower-bound";
const idx = lowerBound([1, 2, 3, 4, 5, 6], 6, (a, b) => a - b);
if (idx !== 6) {
  console.error("FAIL: idx=", idx, "want 6");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.ts"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-ts-bugfix-pqueue-{idx:02d}-{slug}",
                split=split,
                language="typescript",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.ts"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New TypeScript Repos (1 Track A + 1 Track B each = 10 rows)
# ---------------------------------------------------------------------------

def _build_ts_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cfg = {"entry": "driver.ts"}

    # Eval 1: antfu/quansync
    r1 = "antfu/quansync"
    ws1, f1 = _load_ts_files(r1, ["src/index.ts", "src/types.ts"])
    ws1_a = dict(ws1)
    ws1_a["data/vals.json"] = "[3, 7]"
    ws1_a["driver.ts"] = '''import * as fs from "fs";
import { quansync } from "./src/index";

const [a, b]: number[] = JSON.parse(fs.readFileSync("data/vals.json", "utf8"));
const addOne = quansync({
  sync: (x: number) => x + 1,
  async: async (x: number) => x + 10,
});
const pipeline = quansync(function* (x: number, y: number) {
  const rx: number = yield* addOne(x);
  const ry: number = yield* addOne(y);
  return rx + ry;
});
(async () => {
  const syncVal = pipeline.sync(a, b);
  const asyncVal = await pipeline.async(a, b);
  console.log(JSON.stringify({ exit_code: 0, sync_val: syncVal, async_val: asyncVal }));
})();
'''
    rows.append(
        build_track_a_row(
            task_id="w30-ts-exec-quansync-01-dualmode",
            split="eval",
            language="typescript",
            oss_repo=r1,
            oss_files=f1,
            workspace_files=ws1_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `sync_val` (int), `async_val` (int).',
            scenario_summary="Run a composed antfu/quansync generator pipeline in both `.sync()` and `.async()` modes.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["driver.ts"] = '''import { quansync } from "./src/index";
const fn = quansync({
  sync: (x: number) => x + 1,
  async: async (x: number) => x + 100,
});
const wrap = quansync(function* (x: number) {
  return yield* fn(x);
});
(async () => {
  if (wrap.sync(5) !== 6 || (await wrap.async(5)) !== 105) {
    console.error("FAIL:", wrap.sync(5), await wrap.async(5));
    process.exit(1);
  }
  console.log("WAVE30_ALL_TESTS_PASSED");
})();
'''
    rows.append(
        build_track_b_row(
            task_id="w30-ts-bugfix-quansync-01-isasync",
            split="eval",
            language="typescript",
            oss_repo=r1,
            oss_files=f1,
            clean_workspace_files=ws1_b,
            bug_file="src/index.ts",
            bug_old="if (isAsync)\n      return yield options.async.apply(this, args)\n    return options.sync.apply(this, args)",
            bug_new="if (!isAsync)\n      return yield options.async.apply(this, args)\n    return options.sync.apply(this, args)",
            bug_description="fromObject inverted `isAsync`, dispatching async calls to `options.sync` and vice versa.",
            protected_files=["driver.ts"],
            run_config=cfg,
        )
    )

    # Eval 2: unjs/unctx
    r2 = "unjs/unctx"
    ws2, f2 = _load_ts_files(r2, ["src/index.ts"])
    ws2_a = dict(ws2)
    ws2_a["data/ctx.json"] = '{"reqId":"req-99","role":"admin"}'
    ws2_a["driver.ts"] = '''import * as fs from "fs";
import { AsyncLocalStorage } from "node:async_hooks";
import { createContext } from "./src/index";

const payload = JSON.parse(fs.readFileSync("data/ctx.json", "utf8"));
const ctx = createContext<{ reqId: string; role: string }>({
  asyncContext: true,
  AsyncLocalStorage,
});
const before = ctx.tryUse();
const inside = ctx.call(payload, () => ctx.use().reqId + ":" + ctx.use().role);
const after = ctx.tryUse();
console.log(JSON.stringify({ exit_code: 0, before, inside, after }));
'''
    rows.append(
        build_track_a_row(
            task_id="w30-ts-exec-unctx-01-als",
            split="eval",
            language="typescript",
            oss_repo=r2,
            oss_files=f2,
            workspace_files=ws2_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `before` (null), `inside` (string), `after` (null).',
            scenario_summary="Propagate request context through unjs/unctx with AsyncLocalStorage and verify scoping.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["driver.ts"] = '''import { createContext } from "./src/index";
const ctx = createContext<number>();
if (ctx.tryUse() !== null) {
  console.error("FAIL: empty tryUse must be null");
  process.exit(1);
}
ctx.set(10);
let conflictThrew = false;
try {
  ctx.set(20);
} catch (e) {
  conflictThrew = true;
}
if (!conflictThrew) {
  console.error("FAIL: conflicting set without replace must throw");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
'''
    rows.append(
        build_track_b_row(
            task_id="w30-ts-bugfix-unctx-01-conflict",
            split="eval",
            language="typescript",
            oss_repo=r2,
            oss_files=f2,
            clean_workspace_files=ws2_b,
            bug_file="src/index.ts",
            bug_old="if (currentInstance && currentInstance !== instance) {\n      throw new Error(\"Context conflict\");\n    }",
            bug_new="if (currentInstance && currentInstance === instance) {\n      throw new Error(\"Context conflict\");\n    }",
            bug_description="checkConflict checked `===` instead of `!==`, throwing on identical instance and allowing silent overwrites.",
            protected_files=["driver.ts"],
            run_config=cfg,
        )
    )

    # Eval 3: Rich-Harris/magic-string
    r3 = "Rich-Harris/magic-string"
    ws3, f3 = _load_ts_files(r3, [
        "src/BitSet.ts", "src/Chunk.ts", "src/MagicStringError.ts",
        "src/utils/guessIndent.ts", "src/utils/getRelativePath.ts",
    ])
    ws3_a = dict(ws3)
    ws3_a["data/code.txt"] = "function f() {\n  const x = 1;\n  return x;\n}\n"
    ws3_a["driver.ts"] = '''import * as fs from "fs";
import { BitSet } from "./src/BitSet";
import { guessIndent } from "./src/utils/guessIndent";
import { getRelativePath } from "./src/utils/getRelativePath";

const src = fs.readFileSync("data/code.txt", "utf8");
const bs = new BitSet();
for (const n of [0, 5, 31, 32, 65]) bs.add(n);
const seen: number[] = [];
bs.forEach((n) => seen.push(n));
console.log(JSON.stringify({
  exit_code: 0,
  seen,
  has32: bs.has(32),
  has33: bs.has(33),
  indent_len: guessIndent(src).length,
  rel_path: getRelativePath("a/b/c.js", "a/d/e.js"),
}));
'''
    rows.append(
        build_track_a_row(
            task_id="w30-ts-exec-magicstring-01-bitset",
            split="eval",
            language="typescript",
            oss_repo=r3,
            oss_files=f3,
            workspace_files=ws3_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `seen` (list of 5 ints), `has32` (bool), `has33` (bool), `indent_len` (int), `rel_path` (string).',
            scenario_summary="Exercise Rich-Harris/magic-string BitSet (32-bit word packing), guessIndent, and getRelativePath.",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["driver.ts"] = '''import { BitSet } from "./src/BitSet";
const bs = new BitSet();
bs.add(0);
bs.add(32);
bs.add(63);
const out: number[] = [];
bs.forEach((n) => out.push(n));
if (JSON.stringify(out) !== "[0,32,63]") {
  console.error("FAIL: out=", out);
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
'''
    rows.append(
        build_track_b_row(
            task_id="w30-ts-bugfix-magicstring-01-bitset-clz",
            split="eval",
            language="typescript",
            oss_repo=r3,
            oss_files=f3,
            clean_workspace_files=ws3_b,
            bug_file="src/BitSet.ts",
            bug_old="fn((w << 5) + 31 - Math.clz32(lowest))",
            bug_new="fn((w << 5) + 32 - Math.clz32(lowest))",
            bug_description="BitSet.forEach used `32 - Math.clz32(lowest)` instead of `31 - Math.clz32(lowest)`, shifting every bit index by +1.",
            protected_files=["driver.ts"],
            run_config=cfg,
        )
    )

    # Eval 4: jridgewell/trace-mapping
    r4 = "jridgewell/trace-mapping"
    ws4, f4 = _load_ts_files(r4, ["src/binary-search.ts", "src/sort.ts", "src/strip-filename.ts", "src/sourcemap-segment.ts"])
    ws4_a = dict(ws4)
    ws4_a["data/segs.json"] = "[[10,0,0,0],[2,0,0,0],[25,0,0,0],[15,0,0,0]]"
    ws4_a["driver.ts"] = '''import * as fs from "fs";
import { binarySearch, found } from "./src/binary-search";
import maybeSort from "./src/sort";
import stripFilename from "./src/strip-filename";
import type { SourceMapSegment } from "./src/sourcemap-segment";

const segs: SourceMapSegment[] = JSON.parse(fs.readFileSync("data/segs.json", "utf8"));
const sorted = maybeSort([segs], false)[0];
const idx15 = binarySearch(sorted, 15, 0, sorted.length - 1);
const found15 = found;
const idx99 = binarySearch(sorted, 99, 0, sorted.length - 1);
const found99 = found;
console.log(JSON.stringify({
  exit_code: 0,
  sorted_cols: sorted.map((s) => s[0]),
  idx15,
  found15,
  found99,
  stripped: stripFilename("pkg/src/app.ts"),
}));
'''
    rows.append(
        build_track_a_row(
            task_id="w30-ts-exec-tracemapping-01-bsearch",
            split="eval",
            language="typescript",
            oss_repo=r4,
            oss_files=f4,
            workspace_files=ws4_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `sorted_cols` (list of 4 ints), `idx15` (int), `found15` (bool), `found99` (bool), `stripped` (string).',
            scenario_summary="Sort sourcemap segments with maybeSort, run binarySearch on generated columns, and call stripFilename.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["driver.ts"] = '''import { binarySearch } from "./src/binary-search";
import type { SourceMapSegment } from "./src/sourcemap-segment";
const segs: SourceMapSegment[] = [[0, 0, 0, 0], [5, 0, 0, 0], [12, 0, 0, 0], [20, 0, 0, 0]];
if (binarySearch(segs, 12, 0, segs.length - 1) !== 2) {
  console.error("FAIL: binarySearch(12) wrong");
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
'''
    rows.append(
        build_track_b_row(
            task_id="w30-ts-bugfix-tracemapping-01-bsearch-dir",
            split="eval",
            language="typescript",
            oss_repo=r4,
            oss_files=f4,
            clean_workspace_files=ws4_b,
            bug_file="src/binary-search.ts",
            bug_old="if (cmp < 0) {\n      low = mid + 1;\n    } else {\n      high = mid - 1;\n    }",
            bug_new="if (cmp > 0) {\n      low = mid + 1;\n    } else {\n      high = mid - 1;\n    }",
            bug_description="binarySearch inverted `cmp < 0` to `cmp > 0`, searching the wrong half of the sorted segment array.",
            protected_files=["driver.ts"],
            run_config=cfg,
        )
    )

    # Eval 5: tinylibs/tinyrainbow
    r5 = "tinylibs/tinyrainbow"
    ws5, f5 = _load_ts_files(r5, ["src/index.ts"])
    ws5_a = dict(ws5)
    ws5_a["data/msg.txt"] = "OK"
    ws5_a["driver.ts"] = '''import * as fs from "fs";
import { createColors } from "./src/index";

const msg = fs.readFileSync("data/msg.txt", "utf8").trim();
const cOn = createColors({ force: true });
const styled = cOn.bold(cOn.green(msg));
console.log(JSON.stringify({
  exit_code: 0,
  is_supported: cOn.isColorSupported,
  styled_codes: Array.from(styled).map((ch) => ch.charCodeAt(0)),
  has_reset: styled.endsWith("\\x1b[22m"),
}));
'''
    rows.append(
        build_track_a_row(
            task_id="w30-ts-exec-tinyrainbow-01-ansi",
            split="eval",
            language="typescript",
            oss_repo=r5,
            oss_files=f5,
            workspace_files=ws5_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `is_supported` (bool), `styled_codes` (list of char code ints), `has_reset` (bool).',
            scenario_summary="Compose nested ANSI bold+green escape sequences with tinylibs/tinyrainbow `createColors({ force: true })`.",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["driver.ts"] = '''import { createColors } from "./src/index";
const c = createColors({ force: true });
const out = c.red("err");
if (out !== "\\x1b[31merr\\x1b[39m") {
  console.error("FAIL: got", JSON.stringify(out));
  process.exit(1);
}
console.log("WAVE30_ALL_TESTS_PASSED");
'''
    rows.append(
        build_track_b_row(
            task_id="w30-ts-bugfix-tinyrainbow-01-force",
            split="eval",
            language="typescript",
            oss_repo=r5,
            oss_files=f5,
            clean_workspace_files=ws5_b,
            bug_file="src/index.ts",
            bug_old="const enabled = force || isSupported()",
            bug_new="const enabled = Boolean(force && false)",
            bug_description="createColors disabled color output even when `force: true` was passed.",
            protected_files=["driver.ts"],
            run_config=cfg,
        )
    )

    return rows


def build_ts_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_change_case("train"))
    train.extend(_build_cac("train"))
    train.extend(_build_tinyspy("train"))
    train.extend(_build_radashi("train"))
    train.extend(_build_pqueue("train"))
    eval_rows = _build_ts_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_ts_tasks()
    print(f"TS built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
