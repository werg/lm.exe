#!/usr/bin/env python3
"""Wave 33 Go Real-OSS Bridge Side-Effect Task Builder (24 train / 6 eval across 6 disjoint MIT/Apache-2.0 repos).

Train repos (4 x 6 = 24 rows, 12 counterfactual pairs):
  1. tidwall/pretty     (MIT)        - JSON pretty/ugly/spec formatter
  2. joho/godotenv      (MIT)        - .env parser & serializer
  3. google/shlex       (Apache-2.0) - POSIX shell lexer/splitter
  4. jxskiss/base62     (MIT)        - Base62 byte & integer codec

Eval repos (4 + 2 = 6 rows, 3 counterfactual pairs):
  5. tidwall/match      (MIT)        - Wildcard glob/pattern matcher
  6. iancoleman/strcase (MIT)        - Case conversion library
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
# 1. tidwall/pretty (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_tidwall_pretty() -> list[dict[str, Any]]:
    repo = "tidwall/pretty"
    vendor_files, meta, oss_files = read_repo_files("go", repo, {"pretty/pretty.go": "pretty.go"})
    rows: list[dict[str, Any]] = []

    # Pair 1: CLI + HTTP GET (with 503 retry) + FS read/write/overwrite + HTTP POST + unlink
    main_cli1 = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"w33pretty/pretty"
)

func httpGetRetry(url string, maxTries int) (int, string, int) {
	var code int
	var body string
	for i := 1; i <= maxTries; i++ {
		resp, err := http.Get(url)
		if err != nil {
			panic(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		code, body = resp.StatusCode, string(b)
		if code != 503 && code != 429 {
			return code, body, i
		}
	}
	return code, body, maxTries
}

func main() {
	mode := "pretty"
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}
	base := os.Getenv("API_BASE_URL")
	sortKeys := os.Getenv("SORT_KEYS") == "1"
	maxTries, _ := strconv.Atoi(os.Getenv("MAX_RETRIES"))
	if maxTries < 1 {
		maxTries = 1
	}

	raw, err := os.ReadFile("data/payload.json")
	if err != nil {
		panic(err)
	}
	code, metaBody, tries := httpGetRetry(base+"/v1/format-policy?mode="+mode, maxTries)
	if code != 200 {
		os.Remove("locks/fmt.lock")
		fmt.Printf("GO_PRETTY_ERR status=%d tries=%d\n", code, tries)
		os.Exit(1)
	}

	os.MkdirAll("out", 0755)
	var formatted []byte
	if mode == "ugly" {
		formatted = pretty.Ugly(raw)
	} else {
		opts := &pretty.Options{Width: 40, Prefix: "", Indent: "  ", SortKeys: sortKeys}
		formatted = pretty.PrettyOptions(raw, opts)
	}
	os.WriteFile("out/formatted.json", formatted, 0644)
	staged, _ := os.ReadFile("out/formatted.json")
	summary := fmt.Sprintf("mode=%s sort=%v bytes=%d policy=%s\n", mode, sortKeys, len(staged), strings.TrimSpace(metaBody))
	os.WriteFile("out/summary.txt", []byte(summary), 0644)

	resp2, err := http.Post(base+"/v1/audit", "text/plain", strings.NewReader(summary))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/fmt.lock")
	fmt.Printf("GO_PRETTY mode=%s bytes=%d tries=%d ack=%s\n", mode, len(staged), tries, strings.TrimSpace(string(ack)))
}
'''
    files1 = {**vendor_files, "main.go": main_cli1}
    base_iw1 = {
        "env": {
            "API_BASE_URL": "http://api.local",
            "SORT_KEYS": "1",
            "MAX_RETRIES": "3",
            "UNUSED_TOKEN": "ignore-me",
        },
        "fs": {
            "data/payload.json": '{"z":3,"a":[1,2],"m":{"k":"v"}}\n',
            "locks/fmt.lock": "held\n",
            "notes/keep.txt": "untouched\n",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-pretty-cli-a",
            "family": "w33-go-pretty-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["pretty"],
            "stdin": "",
            "initialWorld": base_iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/format-policy", "query": {"mode": "pretty"},
                 "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "canon-v2"}]},
                {"method": "POST", "path": "/v1/audit", "status": 200, "body": "logged-pretty"},
            ],
        },
        {
            "id": "w33-go-pretty-cli-b",
            "family": "w33-go-pretty-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["ugly"],
            "stdin": "",
            "initialWorld": {**base_iw1, "env": {**base_iw1["env"], "SORT_KEYS": "0"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/format-policy", "query": {"mode": "ugly"}, "status": 200, "body": "compact-v1"},
                {"method": "POST", "path": "/v1/audit", "status": 200, "body": "logged-ugly"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-pretty-cli",
        features=["cli", "http-retry", "fs-unlink"],
    ))

    # Pair 2: CLI JSON Spec sanitizer + overwrite stage + stdin + env
    main_cli2 = r'''package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"w33pretty/pretty"
)

func main() {
	tag := os.Getenv("JOB_TAG")
	inBytes, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	cfg, err := os.ReadFile("config/mode.txt")
	if err != nil {
		panic(err)
	}
	mode := strings.TrimSpace(string(cfg))
	specBytes := pretty.Spec(inBytes)
	os.MkdirAll("work", 0755)
	os.WriteFile("work/result.json", specBytes, 0644)
	if mode == "pretty" {
		cur, _ := os.ReadFile("work/result.json")
		final := pretty.PrettyOptions(cur, &pretty.Options{Width: 60, Indent: "  ", SortKeys: true})
		os.WriteFile("work/result.json", final, 0644)
	}
	finalBytes, _ := os.ReadFile("work/result.json")
	os.Remove("work/pending.flag")
	fmt.Printf("SPEC_OK tag=%s mode=%s len=%d\n", tag, mode, len(finalBytes))
}
'''
    files2 = {**vendor_files, "main.go": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-go-pretty-spec-a",
            "family": "w33-go-pretty-spec",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": '{"b": 2, /* comment */ "a": [1, 2,],}\n',
            "initialWorld": {
                "env": {"JOB_TAG": "alpha", "UNUSED_X": "no"},
                "fs": {"config/mode.txt": "pretty\n", "work/pending.flag": "1", "keep.txt": "ok"},
            },
        },
        {
            "id": "w33-go-pretty-spec-b",
            "family": "w33-go-pretty-spec",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": '{"b": 2, /* comment */ "a": [1, 2,],}\n',
            "initialWorld": {
                "env": {"JOB_TAG": "beta", "UNUSED_X": "no"},
                "fs": {"config/mode.txt": "raw\n", "work/pending.flag": "1", "keep.txt": "ok"},
            },
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-pretty-spec",
        features=["cli", "stdin", "fs-overwrite", "fs-unlink"],
    ))

    # Pair 3: Function mode with stateful FS + env + structured return vs GoError
    main_fn = r'''package main

import (
	"errors"
	"os"
	"w33pretty/pretty"
)

type FormatOut struct {
	Mode      string `json:"mode"`
	InBytes   int    `json:"in_bytes"`
	OutBytes  int    `json:"out_bytes"`
	Sorted    bool   `json:"sorted"`
}

func FormatFile(inPath string, outPath string, mode string) (FormatOut, error) {
	if mode != "pretty" && mode != "ugly" {
		os.Remove("locks/fn.lock")
		return FormatOut{}, errors.New("unsupported mode: " + mode)
	}
	raw, err := os.ReadFile(inPath)
	if err != nil {
		return FormatOut{}, err
	}
	sortKeys := os.Getenv("SORT_KEYS") == "1"
	var res []byte
	if mode == "ugly" {
		res = pretty.Ugly(raw)
	} else {
		res = pretty.PrettyOptions(raw, &pretty.Options{Width: 50, Indent: "  ", SortKeys: sortKeys})
	}
	os.MkdirAll("out", 0755)
	if err := os.WriteFile(outPath, res, 0644); err != nil {
		return FormatOut{}, err
	}
	os.Remove("locks/fn.lock")
	return FormatOut{Mode: mode, InBytes: len(raw), OutBytes: len(res), Sorted: sortKeys}, nil
}
'''
    files3 = {**vendor_files, "main.go": main_fn}
    fn_iw = {
        "env": {"SORT_KEYS": "1"},
        "fs": {"in/doc.json": '{"k2":2,"k1":1}', "locks/fn.lock": "active"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-pretty-fn-a",
            "family": "w33-go-pretty-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "FormatFile",
            "files": files3,
            "args": ["in/doc.json", "out/doc.json", "pretty"],
            "initialWorld": fn_iw,
        },
        {
            "id": "w33-go-pretty-fn-b",
            "family": "w33-go-pretty-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "FormatFile",
            "files": files3,
            "args": ["in/doc.json", "out/doc.json", "ugly"],
            "initialWorld": {**fn_iw, "env": {"SORT_KEYS": "0"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-pretty-fn",
        features=["function", "fs-unlink"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. joho/godotenv (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_joho_godotenv() -> list[dict[str, Any]]:
    repo = "joho/godotenv"
    vendor_files, meta, oss_files = read_repo_files(
        "go",
        repo,
        {"godotenv/godotenv.go": "godotenv.go", "godotenv/parser.go": "parser.go"},
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"w33dotenv/godotenv"
)

func main() {
	envName := "dev"
	if len(os.Args) > 1 {
		envName = os.Args[1]
	}
	base := os.Getenv("API_BASE_URL")
	localRaw, err := os.ReadFile("config/base.env")
	if err != nil {
		panic(err)
	}
	merged, err := godotenv.UnmarshalBytes(localRaw)
	if err != nil {
		panic(err)
	}
	resp, err := http.Get(base + "/v1/env-override?env=" + envName)
	if err != nil {
		panic(err)
	}
	remoteRaw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode == 200 {
		over, err := godotenv.UnmarshalBytes(remoteRaw)
		if err != nil {
			panic(err)
		}
		for k, v := range over {
			merged[k] = v
		}
	}
	outStr, err := godotenv.Marshal(merged)
	if err != nil {
		panic(err)
	}
	os.MkdirAll("out", 0755)
	os.WriteFile("out/merged.env", []byte(outStr+"\n"), 0644)
	keys := make([]string, 0, len(merged))
	for k := range merged {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	resp2, err := http.Post(base+"/v1/env-ack", "text/plain", strings.NewReader(strings.Join(keys, ",")))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/sync.lock")
	fmt.Printf("DOTENV_SYNC env=%s keys=%d app=%s ack=%s\n", envName, len(keys), merged["APP_MODE"], strings.TrimSpace(string(ack)))
}
'''
    files1 = {**vendor_files, "main.go": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "EXTRA_IGNORED": "x"},
        "fs": {
            "config/base.env": "APP_MODE=local\nPORT=8080\nLOG_LEVEL=debug\n",
            "locks/sync.lock": "1\n",
            "static/keep.txt": "ok\n",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-godotenv-sync-a",
            "family": "w33-go-godotenv-sync",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["prod"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/env-override", "query": {"env": "prod"}, "status": 200,
                 "body": "APP_MODE=production\nLOG_LEVEL=warn\nREGION=us-east\n"},
                {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "synced-prod"},
            ],
        },
        {
            "id": "w33-go-godotenv-sync-b",
            "family": "w33-go-godotenv-sync",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["staging"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/env-override", "query": {"env": "staging"}, "status": 200,
                 "body": "APP_MODE=staging\nPORT=9090\n"},
                {"method": "POST", "path": "/v1/env-ack", "status": 200, "body": "synced-staging"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-godotenv-sync",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Multi-file dotenv precedence via godotenv.Read + Write
    main_cli2 = r'''package main

import (
	"fmt"
	"os"
	"w33dotenv/godotenv"
)

func main() {
	strict := os.Getenv("STRICT_OVERRIDE") == "1"
	var m map[string]string
	var err error
	if strict {
		m, err = godotenv.Read("env/override.env", "env/defaults.env")
	} else {
		m, err = godotenv.Read("env/defaults.env", "env/override.env")
	}
	if err != nil {
		panic(err)
	}
	os.MkdirAll("out", 0755)
	if err := godotenv.Write(m, "out/effective.env"); err != nil {
		panic(err)
	}
	os.Remove("env/stale.tmp")
	fmt.Printf("ENV_LAYER strict=%v host=%s retries=%s\n", strict, m["DB_HOST"], m["RETRIES"])
}
'''
    files2 = {**vendor_files, "main.go": main_cli2}
    iw2 = {
        "env": {"STRICT_OVERRIDE": "1"},
        "fs": {
            "env/defaults.env": "DB_HOST=localhost\nRETRIES=2\n",
            "env/override.env": "DB_HOST=db.internal\nTIMEOUT=30\n",
            "env/stale.tmp": "old\n",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-godotenv-layer-a",
            "family": "w33-go-godotenv-layer",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": iw2,
        },
        {
            "id": "w33-go-godotenv-layer-b",
            "family": "w33-go-godotenv-layer",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw2, "env": {"STRICT_OVERRIDE": "0"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-godotenv-layer",
        features=["cli", "env-precedence", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''package main

import (
	"os"
	"w33dotenv/godotenv"
)

func PatchEnv(inPath string, outPath string, key string, val string) (map[string]string, error) {
	raw, err := os.ReadFile(inPath)
	if err != nil {
		return nil, err
	}
	m, err := godotenv.UnmarshalBytes(raw)
	if err != nil {
		return nil, err
	}
	prefix := os.Getenv("KEY_PREFIX")
	m[prefix+key] = val
	outStr, err := godotenv.Marshal(m)
	if err != nil {
		return nil, err
	}
	os.MkdirAll("out", 0755)
	if err := os.WriteFile(outPath, []byte(outStr+"\n"), 0644); err != nil {
		return nil, err
	}
	return m, nil
}
'''
    files3 = {**vendor_files, "main.go": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-go-godotenv-fn-a",
            "family": "w33-go-godotenv-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "PatchEnv",
            "files": files3,
            "args": ["in/app.env", "out/app.env", "MODE", "fast"],
            "initialWorld": {"env": {"KEY_PREFIX": "APP_"}, "fs": {"in/app.env": "PORT=8000\n"}},
        },
        {
            "id": "w33-go-godotenv-fn-b",
            "family": "w33-go-godotenv-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "PatchEnv",
            "files": files3,
            "args": ["in/app.env", "out/app.env", "MODE", "safe"],
            "initialWorld": {"env": {"KEY_PREFIX": "SVC_"}, "fs": {"in/app.env": "PORT=8000\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-godotenv-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. google/shlex (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_google_shlex() -> list[dict[str, Any]]:
    repo = "google/shlex"
    vendor_files, meta, oss_files = read_repo_files("go", repo, {"shlex/shlex.go": "shlex.go"})
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"w33shlex/shlex"
)

func main() {
	base := os.Getenv("API_BASE_URL")
	policyRaw, err := os.ReadFile("policy/allowed.txt")
	if err != nil {
		panic(err)
	}
	allowed := map[string]bool{}
	for _, line := range strings.Split(strings.TrimSpace(string(policyRaw)), "\n") {
		if t := strings.TrimSpace(line); t != "" {
			allowed[t] = true
		}
	}
	job := "job1"
	if len(os.Args) > 1 {
		job = os.Args[1]
	}
	resp, err := http.Get(base + "/v1/cmd?job=" + job)
	if err != nil {
		panic(err)
	}
	cmdLineBytes, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	tokens, err := shlex.Split(strings.TrimSpace(string(cmdLineBytes)))
	if err != nil {
		os.Remove("locks/cmd.lock")
		fmt.Printf("SHLEX_ERR job=%s err=%s\n", job, err.Error())
		os.Exit(2)
	}
	ok := len(tokens) > 0 && allowed[tokens[0]]
	os.MkdirAll("out", 0755)
	report := fmt.Sprintf("job=%s allowed=%v argc=%d argv=%s\n", job, ok, len(tokens), strings.Join(tokens, "|"))
	os.WriteFile("out/audit.txt", []byte(report), 0644)
	resp2, err := http.Post(base+"/v1/cmd-result", "text/plain", strings.NewReader(report))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/cmd.lock")
	fmt.Printf("SHLEX_OK job=%s allowed=%v argc=%d ack=%s\n", job, ok, len(tokens), strings.TrimSpace(string(ack)))
}
'''
    files1 = {**vendor_files, "main.go": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "UNUSED_Z": "0"},
        "fs": {"policy/allowed.txt": "git\ncurl\ntar\n", "locks/cmd.lock": "held"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-shlex-audit-a",
            "family": "w33-go-shlex-audit",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["deploy"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/cmd", "query": {"job": "deploy"}, "status": 200,
                 "body": "git commit -m 'release v2.1' --amend # comment"},
                {"method": "POST", "path": "/v1/cmd-result", "status": 200, "body": "approved"},
            ],
        },
        {
            "id": "w33-go-shlex-audit-b",
            "family": "w33-go-shlex-audit",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["cleanup"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/cmd", "query": {"job": "cleanup"}, "status": 200,
                 "body": "rm -rf \"/tmp/old cache\""},
                {"method": "POST", "path": "/v1/cmd-result", "status": 200, "body": "denied"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-shlex-audit",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI stdin batch parser with comment filtering
    main_cli2 = r'''package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"w33shlex/shlex"
)

func main() {
	sep := os.Getenv("TOKEN_SEP")
	if sep == "" {
		sep = ","
	}
	raw, _ := io.ReadAll(os.Stdin)
	var outLines []string
	total := 0
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		toks, err := shlex.Split(line)
		if err != nil {
			panic(err)
		}
		if len(toks) == 0 {
			continue
		}
		total += len(toks)
		outLines = append(outLines, strings.Join(toks, sep))
	}
	os.MkdirAll("out", 0755)
	os.WriteFile("out/tokens.txt", []byte(strings.Join(outLines, "\n")+"\n"), 0644)
	os.Remove("tmp/raw.queue")
	fmt.Printf("BATCH_TOKENS lines=%d total=%d\n", len(outLines), total)
}
'''
    files2 = {**vendor_files, "main.go": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-go-shlex-batch-a",
            "family": "w33-go-shlex-batch",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "echo \"hello world\" # greet\n# full comment\nbuild --tag 'v1 0'\n",
            "initialWorld": {"env": {"TOKEN_SEP": "|"}, "fs": {"tmp/raw.queue": "q1"}},
        },
        {
            "id": "w33-go-shlex-batch-b",
            "family": "w33-go-shlex-batch",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "run \"step one\" --fast\n",
            "initialWorld": {"env": {"TOKEN_SEP": "::"}, "fs": {"tmp/raw.queue": "q2"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-shlex-batch",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode returning parsed args vs GoError on unclosed quote
    main_fn = r'''package main

import (
	"os"
	"strings"
	"w33shlex/shlex"
)

func ParseCommandFile(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	toks, err := shlex.Split(strings.TrimSpace(string(raw)))
	if err != nil {
		os.MkdirAll("out", 0755)
		os.WriteFile("out/error.log", []byte(err.Error()+"\n"), 0644)
		return nil, err
	}
	os.MkdirAll("out", 0755)
	os.WriteFile("out/parsed.txt", []byte(strings.Join(toks, "\n")+"\n"), 0644)
	return toks, nil
}
'''
    files3 = {**vendor_files, "main.go": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-go-shlex-fn-a",
            "family": "w33-go-shlex-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "ParseCommandFile",
            "files": files3,
            "args": ["in/cmd.txt"],
            "initialWorld": {"fs": {"in/cmd.txt": "deploy --env \"us west\" --dry-run\n"}},
        },
        {
            "id": "w33-go-shlex-fn-b",
            "family": "w33-go-shlex-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "ParseCommandFile",
            "files": files3,
            "args": ["in/cmd.txt"],
            "initialWorld": {"fs": {"in/cmd.txt": "deploy --env \"unterminated\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-shlex-fn",
        features=["function", "error-throw"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. jxskiss/base62 (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_jxskiss_base62() -> list[dict[str, Any]]:
    repo = "jxskiss/base62"
    vendor_files, meta, oss_files = read_repo_files(
        "go",
        repo,
        {
            "base62/base62.go": "base62.go",
            "base62/default.go": "default.go",
            "base62/integer.go": "integer.go",
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"w33b62/base62"
)

func main() {
	op := "encode"
	if len(os.Args) > 1 {
		op = os.Args[1]
	}
	base := os.Getenv("API_BASE_URL")
	saltRaw, err := os.ReadFile("data/salt.txt")
	if err != nil {
		panic(err)
	}
	salt := strings.TrimSpace(string(saltRaw))
	resp, err := http.Get(base + "/v1/payload?op=" + op)
	if err != nil {
		panic(err)
	}
	bodyBytes, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	body := strings.TrimSpace(string(bodyBytes))

	os.MkdirAll("out", 0755)
	var result string
	if op == "encode" {
		result = base62.EncodeToString([]byte(salt + ":" + body))
	} else {
		dec, err := base62.DecodeString(body)
		if err != nil {
			os.Remove("locks/b62.lock")
			fmt.Printf("B62_ERR op=%s\n", op)
			os.Exit(1)
		}
		result = string(dec)
	}
	os.WriteFile("out/token.txt", []byte(result+"\n"), 0644)
	resp2, err := http.Post(base+"/v1/token-ack", "text/plain", strings.NewReader(result))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/b62.lock")
	fmt.Printf("B62_DONE op=%s result=%s ack=%s\n", op, result, strings.TrimSpace(string(ack)))
}
'''
    files1 = {**vendor_files, "main.go": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/salt.txt": "k7\n", "locks/b62.lock": "held"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-base62-codec-a",
            "family": "w33-go-base62-codec",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["encode"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/payload", "query": {"op": "encode"}, "status": 200, "body": "hello-42"},
                {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "stored-enc"},
            ],
        },
        {
            "id": "w33-go-base62-codec-b",
            "family": "w33-go-base62-codec",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": ["decode"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/payload", "query": {"op": "decode"}, "status": 200, "body": "vdWLvxGblhG"},
                {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "stored-dec"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-base62-codec",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Integer base62 batch converter with custom prefix env
    main_cli2 = r'''package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"w33b62/base62"
)

func main() {
	prefix := os.Getenv("ID_PREFIX")
	raw, err := os.ReadFile("in/ids.txt")
	if err != nil {
		panic(err)
	}
	var out []string
	var sum uint64
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		n, err := strconv.ParseUint(strings.TrimSpace(line), 10, 64)
		if err != nil {
			panic(err)
		}
		enc := string(base62.FormatUint(n))
		back, err := base62.ParseUint([]byte(enc))
		if err != nil {
			panic(err)
		}
		sum += back
		out = append(out, prefix+enc)
	}
	os.MkdirAll("out", 0755)
	os.WriteFile("out/short_ids.txt", []byte(strings.Join(out, "\n")+"\n"), 0644)
	os.Remove("in/ids.lock")
	fmt.Printf("B62_IDS count=%d sum=%d first=%s\n", len(out), sum, out[0])
}
'''
    files2 = {**vendor_files, "main.go": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-go-base62-ids-a",
            "family": "w33-go-base62-ids",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"ID_PREFIX": "u_"},
                "fs": {"in/ids.txt": "62\n3844\n100000\n", "in/ids.lock": "1"},
            },
        },
        {
            "id": "w33-go-base62-ids-b",
            "family": "w33-go-base62-ids",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"ID_PREFIX": "doc_"},
                "fs": {"in/ids.txt": "999\n238328\n", "in/ids.lock": "1"},
            },
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-base62-ids",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''package main

import (
	"os"
	"strings"
	"w33b62/base62"
)

type CodecSummary struct {
	Encoded string `json:"encoded"`
	Len     int    `json:"len"`
}

func EncodeFile(inPath string, outPath string) (CodecSummary, error) {
	raw, err := os.ReadFile(inPath)
	if err != nil {
		return CodecSummary{}, err
	}
	clean := strings.TrimSpace(string(raw))
	enc := base62.EncodeToString([]byte(clean))
	os.MkdirAll("out", 0755)
	if err := os.WriteFile(outPath, []byte(enc+"\n"), 0644); err != nil {
		return CodecSummary{}, err
	}
	return CodecSummary{Encoded: enc, Len: len(enc)}, nil
}
'''
    files3 = {**vendor_files, "main.go": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-go-base62-fn-a",
            "family": "w33-go-base62-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "EncodeFile",
            "files": files3,
            "args": ["in/msg.txt", "out/msg.b62"],
            "initialWorld": {"fs": {"in/msg.txt": "GoBridge33\n"}},
        },
        {
            "id": "w33-go-base62-fn-b",
            "family": "w33-go-base62-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "EncodeFile",
            "files": files3,
            "args": ["in/msg.txt", "out/msg.b62"],
            "initialWorld": {"fs": {"in/msg.txt": "AlphaBeta9\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-go-base62-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. tidwall/match (Eval, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_tidwall_match() -> list[dict[str, Any]]:
    repo = "tidwall/match"
    vendor_files, meta, oss_files = read_repo_files("go", repo, {"match/match.go": "match.go"})
    rows: list[dict[str, Any]] = []

    main_cli = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"w33match/match"
)

func main() {
	base := os.Getenv("API_BASE_URL")
	nocase := os.Getenv("IGNORE_CASE") == "1"
	routesRaw, err := os.ReadFile("data/routes.txt")
	if err != nil {
		panic(err)
	}
	resp, err := http.Get(base + "/v1/pattern")
	if err != nil {
		panic(err)
	}
	patBytes, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	pat := strings.TrimSpace(string(patBytes))

	var matched []string
	for _, r := range strings.Split(strings.TrimSpace(string(routesRaw)), "\n") {
		r = strings.TrimSpace(r)
		if r == "" {
			continue
		}
		ok := false
		if nocase {
			ok = match.MatchNoCase(r, pat)
		} else {
			ok = match.Match(r, pat)
		}
		if ok {
			matched = append(matched, r)
		}
	}
	os.MkdirAll("out", 0755)
	body := strings.Join(matched, "\n") + "\n"
	os.WriteFile("out/matched.txt", []byte(body), 0644)
	resp2, err := http.Post(base+"/v1/matched", "text/plain", strings.NewReader(body))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/match.lock")
	fmt.Printf("MATCH_DONE nocase=%v count=%d ack=%s\n", nocase, len(matched), strings.TrimSpace(string(ack)))
}
'''
    files1 = {**vendor_files, "main.go": main_cli}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "IGNORE_CASE": "0"},
        "fs": {
            "data/routes.txt": "/api/v1/users\n/API/v1/orders\n/api/v2/items\n/health\n",
            "locks/match.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-go-match-cli-a",
            "family": "w33-go-match-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/pattern", "status": 200, "body": "/api/v?/*"},
                {"method": "POST", "path": "/v1/matched", "status": 200, "body": "ok-case"},
            ],
        },
        {
            "id": "w33-go-match-cli-b",
            "family": "w33-go-match-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "IGNORE_CASE": "1"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/pattern", "status": 200, "body": "/api/v?/*"},
                {"method": "POST", "path": "/v1/matched", "status": 200, "body": "ok-nocase"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-go-match-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Function mode
    main_fn = r'''package main

import (
	"os"
	"strings"
	"w33match/match"
)

type MatchStats struct {
	Pattern   string   `json:"pattern"`
	IsPattern bool     `json:"is_pattern"`
	Matched   []string `json:"matched"`
}

func FilterLines(inPath string, pattern string) (MatchStats, error) {
	raw, err := os.ReadFile(inPath)
	if err != nil {
		return MatchStats{}, err
	}
	var hits []string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if match.Match(line, pattern) {
			hits = append(hits, line)
		}
	}
	os.MkdirAll("out", 0755)
	os.WriteFile("out/hits.txt", []byte(strings.Join(hits, "\n")+"\n"), 0644)
	return MatchStats{Pattern: pattern, IsPattern: match.IsPattern(pattern), Matched: hits}, nil
}
'''
    files2 = {**vendor_files, "main.go": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-go-match-fn-a",
            "family": "w33-go-match-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "FilterLines",
            "files": files2,
            "args": ["in/keys.txt", "svc.*.ok"],
            "initialWorld": {"fs": {"in/keys.txt": "svc.auth.ok\nsvc.pay.err\nsvc.db.ok\n"}},
        },
        {
            "id": "w33-go-match-fn-b",
            "family": "w33-go-match-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "main.go",
            "entry": "FilterLines",
            "files": files2,
            "args": ["in/keys.txt", "svc.*.err"],
            "initialWorld": {"fs": {"in/keys.txt": "svc.auth.ok\nsvc.pay.err\nsvc.db.ok\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-go-match-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 6. iancoleman/strcase (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_iancoleman_strcase() -> list[dict[str, Any]]:
    repo = "iancoleman/strcase"
    vendor_files, meta, oss_files = read_repo_files(
        "go",
        repo,
        {
            "strcase/acronyms.go": "acronyms.go",
            "strcase/camel.go": "camel.go",
            "strcase/snake.go": "snake.go",
        },
    )
    main_cli = r'''package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"w33sc/strcase"
)

func main() {
	style := "snake"
	if len(os.Args) > 1 {
		style = os.Args[1]
	}
	base := os.Getenv("API_BASE_URL")
	raw, err := os.ReadFile("data/fields.txt")
	if err != nil {
		panic(err)
	}
	resp, err := http.Get(base + "/v1/extra-field?style=" + style)
	if err != nil {
		panic(err)
	}
	extra, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	lines := append(strings.Split(strings.TrimSpace(string(raw)), "\n"), strings.TrimSpace(string(extra)))
	var out []string
	for _, s := range lines {
		switch style {
		case "camel":
			out = append(out, strcase.ToCamel(s))
		case "kebab":
			out = append(out, strcase.ToKebab(s))
		default:
			out = append(out, strcase.ToSnake(s))
		}
	}
	os.MkdirAll("out", 0755)
	payload := strings.Join(out, "\n") + "\n"
	os.WriteFile("out/normalized.txt", []byte(payload), 0644)
	resp2, err := http.Post(base+"/v1/schema-ack", "text/plain", strings.NewReader(payload))
	if err != nil {
		panic(err)
	}
	ack, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	os.Remove("locks/norm.lock")
	fmt.Printf("STRCASE style=%s count=%d first=%s ack=%s\n", style, len(out), out[0], strings.TrimSpace(string(ack)))
}
'''
    files = {**vendor_files, "main.go": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/fields.txt": "UserID\nhttpResponseCode\n", "locks/norm.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-go-strcase-cli-a",
            "family": "w33-go-strcase-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files,
            "argv": ["snake"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/extra-field", "query": {"style": "snake"}, "status": 200, "body": "MaxRetryCount"},
                {"method": "POST", "path": "/v1/schema-ack", "status": 200, "body": "ok-snake"},
            ],
        },
        {
            "id": "w33-go-strcase-cli-b",
            "family": "w33-go-strcase-cli",
            "language": "go",
            "executionKind": "cli",
            "entryFile": "main.go",
            "files": files,
            "argv": ["kebab"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/extra-field", "query": {"style": "kebab"}, "status": 200, "body": "MaxRetryCount"},
                {"method": "POST", "path": "/v1/schema-ack", "status": 200, "body": "ok-kebab"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-go-strcase-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_go_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_tidwall_pretty())
    train.extend(_build_joho_godotenv())
    train.extend(_build_google_shlex())
    train.extend(_build_jxskiss_base62())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_tidwall_match())
    ev.extend(_build_iancoleman_strcase())
    return train, ev
