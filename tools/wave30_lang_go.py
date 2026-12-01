#!/usr/bin/env python3
"""Wave 30 Go Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new MIT/BSD/Apache stdlib-only Go repositories:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. dustin/go-humanize   (bytes/SI/comma/ordinal/ftoa multi-file formatting)
    2. huandu/xstrings      (word count, tab expansion, justify, case conversion, partition)
    3. deckarep/golang-set  (threadsafe + threadunsafe generic set algebra & concurrency)
    4. robfig/cron          (cron parser, bitmask schedule, constant delay, next-tick engine)
    5. peterbourgon/diskv   (real disk-backed KV store with gzip/zlib compression & cache)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. julienschmidt/httprouter (radix-tree HTTP router + httptest request dispatch)
    7. bmatcuk/doublestar       (globstar path matching & pattern validation)
    8. google/btree             (generic/interface B-tree insert/delete/ascend/clone)
    9. Masterminds/semver       (semantic version & constraint matching engine)
   10. patrickmn/go-cache       (sharded in-memory cache with counters & eviction)
"""

from __future__ import annotations

import json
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


def _load_pkg_files(repo: str, pkg_dir: str, rel_files: list[str]) -> tuple[dict[str, str], list[str]]:
    ws: dict[str, str] = {}
    for rf in rel_files:
        ws[f"{pkg_dir}/{Path(rf).name}"] = read_repo_file("go", repo, rf)
    return ws, list(rel_files)


# ---------------------------------------------------------------------------
# 1. dustin/go-humanize (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_humanize(split: str) -> list[dict[str, Any]]:
    repo = "dustin/go-humanize"
    oss_files = ["big.go", "bytes.go", "comma.go", "commaf.go", "ftoa.go", "ordinals.go", "si.go"]
    base_ws, _ = _load_pkg_files(repo, "pkg/humanize", oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "bytes_and_ibytes",
            "Read disk usage entries from data/sizes.txt and format both SI Bytes and IEC IBytes plus ParseBytes round-trips.",
            "9\n1024\n1536000\n82854982\n1073741824\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"wave30work/pkg/humanize"
)

type Out struct {
	ExitCode   int      `json:"exit_code"`
	SiBytes    []string `json:"si_bytes"`
	IecBytes   []string `json:"iec_bytes"`
	ParsedBack []uint64 `json:"parsed_back"`
}

func main() {
	raw, err := os.ReadFile("data/sizes.txt")
	if err != nil {
		panic(err)
	}
	var out Out
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		n, err := strconv.ParseUint(strings.TrimSpace(line), 10, 64)
		if err != nil {
			panic(err)
		}
		sb := humanize.Bytes(n)
		ib := humanize.IBytes(n)
		pb, err := humanize.ParseBytes(ib)
		if err != nil {
			panic(err)
		}
		out.SiBytes = append(out.SiBytes, sb)
		out.IecBytes = append(out.IecBytes, ib)
		out.ParsedBack = append(out.ParsedBack, pb)
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `si_bytes` (list of strings), `iec_bytes` (list of strings), `parsed_back` (list of integers).',
        ),
        (
            "comma_and_parse",
            "Format signed integers and floats with thousands separators and parse formatted strings back.",
            "-9223372036854775808,-1234567,0,7,42000,1000000000",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"wave30work/pkg/humanize"
)

type Out struct {
	ExitCode   int      `json:"exit_code"`
	Formatted  []string `json:"formatted"`
	FloatFmt   []string `json:"float_fmt"`
	ParsedSum  int64    `json:"parsed_sum"`
}

func main() {
	raw, _ := os.ReadFile("data/nums.txt")
	var out Out
	for _, tok := range strings.Split(strings.TrimSpace(string(raw)), ",") {
		v, err := strconv.ParseInt(tok, 10, 64)
		if err != nil {
			panic(err)
		}
		out.Formatted = append(out.Formatted, humanize.Comma(v))
		if v > -1000000000 && v < 2000000000 {
			pv, err := humanize.ParseComma(humanize.Comma(v))
			if err != nil {
				panic(err)
			}
			out.ParsedSum += pv
		}
	}
	for _, f := range []float64{1234.5, -987654.321, 0.0045} {
		out.FloatFmt = append(out.FloatFmt, humanize.CommafWithDigits(f, 2))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `formatted` (list of strings), `float_fmt` (list of strings), `parsed_sum` (int).',
        ),
        (
            "ordinals_batch",
            "Compute English ordinal strings for edge-case teens, negatives, and hundreds loaded from data/ranks.txt.",
            "0,1,2,3,4,11,12,13,21,22,23,111,112,113,121",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"wave30work/pkg/humanize"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Ordinals []string `json:"ordinals"`
	ThCount  int      `json:"th_count"`
}

func main() {
	raw, _ := os.ReadFile("data/ranks.txt")
	var out Out
	for _, tok := range strings.Split(strings.TrimSpace(string(raw)), ",") {
		v, _ := strconv.Atoi(tok)
		o := humanize.Ordinal(v)
		out.Ordinals = append(out.Ordinals, o)
		if strings.HasSuffix(o, "th") {
			out.ThCount++
		}
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `ordinals` (list of strings), `th_count` (int).',
        ),
        (
            "si_and_ftoa",
            "Compute SI unit formatting, ComputeSI prefixes, and FtoaWithDigits trimming on physical constants.",
            "0.00000223\n0.045\n1000\n2500000\n-0.0000000015\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"wave30work/pkg/humanize"
)

type Out struct {
	ExitCode   int      `json:"exit_code"`
	SiLabels   []string `json:"si_labels"`
	Prefixes   []string `json:"prefixes"`
	FtoaValues []string `json:"ftoa_values"`
}

func main() {
	raw, _ := os.ReadFile("data/measurements.txt")
	var out Out
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		v, _ := strconv.ParseFloat(strings.TrimSpace(line), 64)
		out.SiLabels = append(out.SiLabels, humanize.SIWithDigits(v, 2, "F"))
		_, pfx := humanize.ComputeSI(v)
		out.Prefixes = append(out.Prefixes, pfx)
	}
	for _, x := range []float64{2.24000, 3.141592, 100.0, -0.5000} {
		out.FtoaValues = append(out.FtoaValues, humanize.FtoaWithDigits(x, 3))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `si_labels` (list of strings), `prefixes` (list of strings), `ftoa_values` (list of strings).',
        ),
        (
            "report_file_roundtrip",
            "Parse human-readable byte and SI budgets from data/budget.txt, aggregate them, write summary report, and output JSON.",
            "cache 512 MiB\nwal 1.5 GB\nindex 256 KiB\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/humanize"
)

type Out struct {
	ExitCode    int               `json:"exit_code"`
	TotalBytes  uint64            `json:"total_bytes"`
	TotalHuman  string            `json:"total_human"`
	TotalIec    string            `json:"total_iec"`
	ItemBytes   map[string]uint64 `json:"item_bytes"`
	ReportLines int               `json:"report_lines"`
}

func main() {
	raw, _ := os.ReadFile("data/budget.txt")
	out := Out{ItemBytes: map[string]uint64{}}
	var lines []string
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		parts := strings.SplitN(ln, " ", 2)
		b, err := humanize.ParseBytes(parts[1])
		if err != nil {
			panic(err)
		}
		out.ItemBytes[parts[0]] = b
		out.TotalBytes += b
		lines = append(lines, fmt.Sprintf("%s=%s", parts[0], humanize.IBytes(b)))
	}
	out.TotalHuman = humanize.Bytes(out.TotalBytes)
	out.TotalIec = humanize.IBytes(out.TotalBytes)
	_ = os.WriteFile("data/report.txt", []byte(strings.Join(lines, "\\n")+"\\n"), 0644)
	rep, _ := os.ReadFile("data/report.txt")
	out.ReportLines = len(strings.Split(strings.TrimSpace(string(rep)), "\\n"))
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `total_bytes` (int), `total_human` (string), `total_iec` (string), `item_bytes` (object mapping name to int), `report_lines` (int).',
        ),
    ]

    data_names = ["data/sizes.txt", "data/nums.txt", "data/ranks.txt", "data/measurements.txt", "data/budget.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_names[idx - 1]] = data_txt
        ws["main.go"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-go-exec-humanize-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"go_pkg": "."},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    # 5 Track B bugfix tasks on dustin/go-humanize
    bug_cases = [
        (
            "ordinal_teens",
            "pkg/humanize/ordinals.go",
            "if x%100 != 11 {",
            "if x%100 == 11 {",
            "Ordinal inverted the 11th teen check (`x%100 == 11` instead of `!= 11`), breaking 1st/11th/21st/111th.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/humanize"
)

func main() {
	cases := [][2]string{
		{humanize.Ordinal(1), "1st"},
		{humanize.Ordinal(11), "11th"},
		{humanize.Ordinal(21), "21st"},
		{humanize.Ordinal(111), "111th"},
		{humanize.Ordinal(12), "12th"},
		{humanize.Ordinal(13), "13th"},
	}
	for _, c := range cases {
		if c[0] != c[1] {
			fmt.Printf("FAIL: got %q want %q\\n", c[0], c[1])
			os.Exit(1)
		}
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "bytes_carry_unit",
            "pkg/humanize/bytes.go",
            "if val >= base && int(e)+1 < len(sizes) {",
            "if val > base && int(e)+1 < len(sizes) {",
            "humanateBytes used strict `>` instead of `>=` when checking carry into the next unit, leaving `1000 kB` instead of `1.0 MB`.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/humanize"
)

func main() {
	got := humanize.Bytes(999999)
	want := "1.0 MB"
	if got != want {
		fmt.Printf("FAIL: Bytes(999999) got %q want %q\\n", got, want)
		os.Exit(1)
	}
	if humanize.Bytes(1000) != "1.0 kB" {
		fmt.Printf("FAIL: Bytes(1000) got %q\\n", humanize.Bytes(1000))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "si_exact_thousand",
            "pkg/humanize/si.go",
            "if value == 1000.0 && exponent+3 <= maxSIExponent {",
            "if value > 1000.0 && exponent+3 <= maxSIExponent {",
            "ComputeSI used `value > 1000.0` instead of `value == 1000.0`, failing to promote exact 1000.0 to the next SI prefix.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/humanize"
)

func main() {
	got := humanize.SI(1e-6*1000.0, "F")
	// Test boundary where floating point division hits 1000.0 or exact 1e3
	val, pfx := humanize.ComputeSI(1e-24 * 1000.0)
	_ = got
	if pfx != "z" || val != 1.0 {
		fmt.Printf("FAIL: ComputeSI(1e-21) got (%v, %q) want (1, %q)\\n", val, pfx, "z")
		os.Exit(1)
	}
	// Specifically trigger floating-point log10 rounding where mag/10^exp == 1000.0: 0.001
	v2, p2 := humanize.ComputeSI(0.001)
	if p2 != "m" || v2 != 1.0 {
		fmt.Printf("FAIL: ComputeSI(0.001) got (%v, %q) want (1, %q)\\n", v2, p2, "m")
		os.Exit(1)
	}
	// Exact 1000.0 after logn floor rounding: 1e-3, 1e3, 1e6, 1e9, 1e12, 1e15
	for _, tc := range []struct{ in float64; p string }{
		{1e-12, "p"}, {1e-9, "n"}, {1e-6, "µ"}, {1e3, "k"}, {1e6, "M"}, {1e9, "G"}, {1e12, "T"},
	} {
		vv, pp := humanize.ComputeSI(tc.in)
		if pp != tc.p || vv != 1.0 {
			fmt.Printf("FAIL: ComputeSI(%g) got (%v, %q) want (1, %q)\\n", tc.in, vv, pp, tc.p)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "comma_min_int64",
            "pkg/humanize/comma.go",
            "if v&^0b111 == 0 {",
            "if v&^0b1111 == 0 {",
            "Comma shortcut masked 4 bits (`0b1111`, up to 15) instead of 3 bits (`0b111`, up to 7), corrupting ASCII bytes for 10..15.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/humanize"
)

func main() {
	for i := int64(0); i <= 15; i++ {
		got := humanize.Comma(i)
		want := fmt.Sprintf("%d", i)
		if got != want {
			fmt.Printf("FAIL: Comma(%d) got %q want %q\\n", i, got, want)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "ftoa_trailing_digits",
            "pkg/humanize/ftoa.go",
            "return stripTrailingZeros(stripTrailingDigits(strconv.FormatFloat(num, 'f', 6, 64), digits))",
            "return stripTrailingZeros(stripTrailingDigits(strconv.FormatFloat(num, 'f', 6, 64), digits+1))",
            "FtoaWithDigits passed `digits+1` to stripTrailingDigits, keeping one extra decimal place.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/humanize"
)

func main() {
	got := humanize.FtoaWithDigits(3.14159, 2)
	if got != "3.14" {
		fmt.Printf("FAIL: FtoaWithDigits(3.14159, 2) got %q want %q\\n", got, "3.14")
		os.Exit(1)
	}
	got2 := humanize.FtoaWithDigits(2.5000, 2)
	if got2 != "2.5" {
		fmt.Printf("FAIL: FtoaWithDigits(2.5, 2) got %q want %q\\n", got2, "2.5")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.go"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-go-bugfix-humanize-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.go"],
                run_config={"go_pkg": "."},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. huandu/xstrings (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_xstrings(split: str) -> list[dict[str, Any]]:
    repo = "huandu/xstrings"
    oss_files = ["common.go", "count.go", "format.go", "manipulate.go", "stringbuilder.go", "stringbuilder_go110.go", "convert.go"]
    base_ws, _ = _load_pkg_files(repo, "pkg/xstrings", oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "case_conversions",
            "Convert API identifiers from data/idents.txt across snake_case, kebab-case, PascalCase, and camelCase.",
            "HTTPServer\nNoHTTPS\nuser_id_v2\nBld4Floor3rd\nfirst-name-key\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/xstrings"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Snake    []string `json:"snake"`
	Kebab    []string `json:"kebab"`
	Pascal   []string `json:"pascal"`
	Camel    []string `json:"camel"`
}

func main() {
	raw, _ := os.ReadFile("data/idents.txt")
	var out Out
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		out.Snake = append(out.Snake, xstrings.ToSnakeCase(ln))
		out.Kebab = append(out.Kebab, xstrings.ToKebabCase(ln))
		out.Pascal = append(out.Pascal, xstrings.ToPascalCase(ln))
		out.Camel = append(out.Camel, xstrings.ToCamelCase(ln))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `snake` (list of strings), `kebab` (list of strings), `pascal` (list of strings), `camel` (list of strings).',
        ),
        (
            "tabs_and_align",
            "Expand tabs and apply left/right/center justification with repeating pad patterns.",
            "a\\tb\\tc\nabcdefg\\thij\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/xstrings"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Expanded []string `json:"expanded"`
	Left     string   `json:"left"`
	Right    string   `json:"right"`
	Center   string   `json:"center"`
}

func main() {
	raw, _ := os.ReadFile("data/tabs.txt")
	var out Out
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		ln = strings.ReplaceAll(ln, "\\\\t", "\\t")
		out.Expanded = append(out.Expanded, xstrings.ExpandTabs(ln, 4))
	}
	out.Left = xstrings.LeftJustify("go", 7, "123")
	out.Right = xstrings.RightJustify("go", 7, "123")
	out.Center = xstrings.Center("hi", 8, "+-")
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `expanded` (list of strings), `left` (string), `right` (string), `center` (string).',
        ),
        (
            "wordcount_and_width",
            "Compute WordCount, rune Len, and monotype Width on mixed ASCII, hyphenated, apostrophe, and CJK strings.",
            "don't stop-now!\nhello 世界\n--test-- 'a' b-c\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/xstrings"
)

type Out struct {
	ExitCode   int   `json:"exit_code"`
	WordCounts []int `json:"word_counts"`
	RuneLens   []int `json:"rune_lens"`
	Widths     []int `json:"widths"`
}

func main() {
	raw, _ := os.ReadFile("data/lines.txt")
	var out Out
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		out.WordCounts = append(out.WordCounts, xstrings.WordCount(ln))
		out.RuneLens = append(out.RuneLens, xstrings.Len(ln))
		out.Widths = append(out.Widths, xstrings.Width(ln))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `word_counts` (list of ints), `rune_lens` (list of ints), `widths` (list of ints).',
        ),
        (
            "partition_slice_reverse",
            "Run Partition, LastPartition, Slice, Insert, and Reverse on structured path/tag records.",
            "pkg/alpha/beta/gamma.go",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/xstrings"
)

type Out struct {
	ExitCode  int      `json:"exit_code"`
	FirstPart []string `json:"first_part"`
	LastPart  []string `json:"last_part"`
	Sliced    string   `json:"sliced"`
	Inserted  string   `json:"inserted"`
	Reversed  string   `json:"reversed"`
}

func main() {
	raw, _ := os.ReadFile("data/path.txt")
	s := strings.TrimSpace(string(raw))
	h1, m1, t1 := xstrings.Partition(s, "/")
	h2, m2, t2 := xstrings.LastPartition(s, "/")
	out := Out{
		FirstPart: []string{h1, m1, t1},
		LastPart:  []string{h2, m2, t2},
		Sliced:    xstrings.Slice(s, 4, 14),
		Inserted:  xstrings.Insert("hello world", " go", 5),
		Reversed:  xstrings.Reverse("abc-123"),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `first_part` (3-element list of strings), `last_part` (3-element list of strings), `sliced` (string), `inserted` (string), `reversed` (string).',
        ),
        (
            "scrub_and_swapcase",
            "Run Scrub, SwapCase, FirstRuneToUpper, and WordSplit on a multi-line config snippet.",
            "well-known API_Key = 'AlphaBeta'\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave30work/pkg/xstrings"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Swapped  string   `json:"swapped"`
	Scrubbed string   `json:"scrubbed"`
	Words    []string `json:"words"`
	Titled   string   `json:"titled"`
}

func main() {
	raw, _ := os.ReadFile("data/cfg.txt")
	s := strings.TrimSpace(string(raw))
	out := Out{
		Swapped:  xstrings.SwapCase("GoLang-2026"),
		Scrubbed: xstrings.Scrub("a\xffb\xfec", "?"),
		Words:    xstrings.WordSplit(s),
		Titled:   xstrings.FirstRuneToUpper("streamParser"),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `swapped` (string), `scrubbed` (string), `words` (list of strings), `titled` (string).',
        ),
    ]

    data_files = ["data/idents.txt", "data/tabs.txt", "data/lines.txt", "data/path.txt", "data/cfg.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.go"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-go-exec-xstrings-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"go_pkg": "."},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "wordcount_hyphen",
            "pkg/xstrings/count.go",
            "case inWord && (r == '\\'' || r == '-'):",
            "case inWord && (r == '\\''):",
            "WordCount dropped hyphen continuation inside words, splitting hyphenated compounds into two words.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/xstrings"
)

func main() {
	if got := xstrings.WordCount("well-known state-of-the-art tool"); got != 3 {
		fmt.Printf("FAIL: WordCount got %d want 3\\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "center_split_pad",
            "pkg/xstrings/format.go",
            "output.WriteString(str)\n\twritePadString(output, pad, padLen, remains)",
            "output.WriteString(str)\n\twritePadString(output, pad, padLen, remains-1)",
            "LeftJustify subtracted 1 from remains when writing right padding, producing strings one rune too short.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/xstrings"
)

func main() {
	got := xstrings.LeftJustify("hello", 10, "123")
	if got != "hello12312" {
		fmt.Printf("FAIL: LeftJustify got %q want %q\\n", got, "hello12312")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "partition_tail_offset",
            "pkg/xstrings/manipulate.go",
            "func Partition(str, sep string) (head, match, tail string) {\n\tindex := strings.Index(str, sep)\n\n\tif index == -1 {\n\t\thead = str\n\t\treturn\n\t}\n\n\thead = str[:index]\n\tmatch = str[index : index+len(sep)]\n\ttail = str[index+len(sep):]",
            "func Partition(str, sep string) (head, match, tail string) {\n\tindex := strings.Index(str, sep)\n\n\tif index == -1 {\n\t\thead = str\n\t\treturn\n\t}\n\n\thead = str[:index]\n\tmatch = str[index : index+len(sep)]\n\ttail = str[index:]",
            "Partition forgot to advance past `len(sep)` when slicing `tail`, duplicating the separator in `tail`.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/xstrings"
)

func main() {
	h, m, t := xstrings.Partition("alpha::beta::gamma", "::")
	if h != "alpha" || m != "::" || t != "beta::gamma" {
		fmt.Printf("FAIL: Partition got (%q, %q, %q)\\n", h, m, t)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "kebab_connector",
            "pkg/xstrings/convert.go",
            "func ToKebabCase(str string) string {\n\treturn camelCaseToLowerCase(str, '-')\n}",
            "func ToKebabCase(str string) string {\n\treturn camelCaseToLowerCase(str, '_')\n}",
            "ToKebabCase passed `'_'` instead of `'-'` to camelCaseToLowerCase.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/xstrings"
)

func main() {
	got := xstrings.ToKebabCase("HTTPServerConfig")
	if got != "http-server-config" {
		fmt.Printf("FAIL: ToKebabCase got %q want %q\\n", got, "http-server-config")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "expandtabs_newline_reset",
            "pkg/xstrings/format.go",
            "if r == '\\n' {\n\t\t\t\tcolumn = 0",
            "if r == '\\r' {\n\t\t\t\tcolumn = 0",
            "ExpandTabs checked `r == '\\r'` instead of `r == '\\n'` to reset column counter on new lines.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/xstrings"
)

func main() {
	got := xstrings.ExpandTabs("abc\\t1\\nx\\ty", 4)
	want := "abc 1\\nx   y"
	if got != want {
		fmt.Printf("FAIL: ExpandTabs got %q want %q\\n", got, want)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.go"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-go-bugfix-xstrings-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.go"],
                run_config={"go_pkg": "."},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. deckarep/golang-set (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_golang_set(split: str) -> list[dict[str, Any]]:
    repo = "deckarep/golang-set"
    oss_files = ["set.go", "threadsafe.go", "threadunsafe.go", "iterator.go", "sorted.go", "helper.go", "helper_1_21.go"]
    base_ws, _ = _load_pkg_files(repo, "pkg/mapset", oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "set_algebra",
            "Compute Union, Intersect, Difference, and SymmetricDifference over sorted tag sets loaded from data/tags.json.",
            '{"a":["go","rust","cpp","py"],"b":["rust","ts","java","py"]}',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"wave30work/pkg/mapset"
)

type Input struct {
	A []string `json:"a"`
	B []string `json:"b"`
}

type Out struct {
	ExitCode  int      `json:"exit_code"`
	Union     []string `json:"union"`
	Intersect []string `json:"intersect"`
	DiffAB    []string `json:"diff_ab"`
	SymDiff   []string `json:"sym_diff"`
}

func sortedSlice(s mapset.Set[string]) []string {
	xs := s.ToSlice()
	sort.Strings(xs)
	return xs
}

func main() {
	raw, _ := os.ReadFile("data/tags.json")
	var in Input
	_ = json.Unmarshal(raw, &in)
	sa := mapset.NewThreadUnsafeSet(in.A...)
	sb := mapset.NewThreadUnsafeSet(in.B...)
	out := Out{
		Union:     sortedSlice(sa.Union(sb)),
		Intersect: sortedSlice(sa.Intersect(sb)),
		DiffAB:    sortedSlice(sa.Difference(sb)),
		SymDiff:   sortedSlice(sa.SymmetricDifference(sb)),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `union`, `intersect`, `diff_ab`, `sym_diff` (each a lexicographically sorted list of strings).',
        ),
        (
            "subset_superset_chain",
            "Evaluate subset, proper subset, superset, and equality predicates across a 3-tier RBAC permission hierarchy.",
            '{"viewer":["read"],"editor":["read","write"],"admin":["read","write","delete"]}',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

type Out struct {
	ExitCode            int  `json:"exit_code"`
	ViewerSubEditor     bool `json:"viewer_sub_editor"`
	EditorProperSubAdm  bool `json:"editor_proper_sub_admin"`
	AdminProperSupEdit  bool `json:"admin_proper_sup_editor"`
	EditorProperSubSelf bool `json:"editor_proper_sub_self"`
	EqualAfterAdd       bool `json:"equal_after_add"`
}

func main() {
	raw, _ := os.ReadFile("data/roles.json")
	var m map[string][]string
	_ = json.Unmarshal(raw, &m)
	v := mapset.NewSet(m["viewer"]...)
	e := mapset.NewSet(m["editor"]...)
	a := mapset.NewSet(m["admin"]...)
	e2 := e.Clone()
	e2.Add("delete")
	out := Out{
		ViewerSubEditor:     v.IsSubset(e),
		EditorProperSubAdm:  e.IsProperSubset(a),
		AdminProperSupEdit:  a.IsProperSuperset(e),
		EditorProperSubSelf: e.IsProperSubset(e),
		EqualAfterAdd:       e2.Equal(a),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with boolean flags `viewer_sub_editor`, `editor_proper_sub_admin`, `admin_proper_sup_editor`, `editor_proper_sub_self`, `equal_after_add`, and int `exit_code`.',
        ),
        (
            "concurrent_workers",
            "Concurrently insert deterministic shard ranges into a thread-safe mapset.Set[int] across 4 goroutines and verify final sorted stats.",
            '{"shards":4,"stride":5}',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"wave30work/pkg/mapset"
)

type Out struct {
	ExitCode    int   `json:"exit_code"`
	Cardinality int   `json:"cardinality"`
	Sorted      []int `json:"sorted"`
	Contains12  bool  `json:"contains_12"`
}

func main() {
	raw, _ := os.ReadFile("data/cfg.json")
	var cfg struct{ Shards, Stride int }
	_ = json.Unmarshal(raw, &cfg)
	s := mapset.NewSet[int]()
	var wg sync.WaitGroup
	for g := 0; g < cfg.Shards; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < cfg.Stride; i++ {
				s.Add(id*3 + i)
			}
		}(g)
	}
	wg.Wait()
	s.Remove(0)
	s.Remove(2)
	out := Out{
		Cardinality: s.Cardinality(),
		Sorted:      mapset.Sorted(s),
		Contains12:  s.ContainsOne(12),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `cardinality` (int), `sorted` (ascending list of ints), `contains_12` (bool).',
        ),
        (
            "json_roundtrip_mutation",
            "Unmarshal a mapset.Set[string] from JSON, append/remove entries, marshal back, and summarize sorted keys.",
            '["alpha","beta","gamma","alpha"]',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

type Out struct {
	ExitCode     int      `json:"exit_code"`
	InitialCount int      `json:"initial_count"`
	AddedCount   int      `json:"added_count"`
	FinalSorted  []string `json:"final_sorted"`
	IsEmpty      bool     `json:"is_empty"`
}

func main() {
	raw, _ := os.ReadFile("data/items.json")
	s := mapset.NewThreadUnsafeSet[string]()
	if err := json.Unmarshal(raw, &s); err != nil {
		panic(err)
	}
	initN := s.Cardinality()
	added := s.Append("delta", "beta", "epsilon")
	s.Remove("alpha")
	out := Out{
		InitialCount: initN,
		AddedCount:   added,
		FinalSorted:  mapset.Sorted(s),
		IsEmpty:      s.IsEmpty(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `initial_count` (int), `added_count` (int), `final_sorted` (sorted list of strings), `is_empty` (bool).',
        ),
        (
            "contains_predicates",
            "Evaluate Contains, ContainsAny, and RemoveAll across integer sets.",
            '{"base":[2,4,6,8,10,12],"remove":[4,10,99]}',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

type Out struct {
	ExitCode       int   `json:"exit_code"`
	ContainsAll26  bool  `json:"contains_all_2_6"`
	ContainsAny58  bool  `json:"contains_any_5_8"`
	Remaining      []int `json:"remaining"`
	AfterClearSize int   `json:"after_clear_size"`
}

func main() {
	raw, _ := os.ReadFile("data/ints.json")
	var d struct{ Base, Remove []int }
	_ = json.Unmarshal(raw, &d)
	s := mapset.NewThreadUnsafeSet(d.Base...)
	s.RemoveAll(d.Remove...)
	rem := mapset.Sorted(s)
	c1 := s.Contains(2, 6)
	c2 := s.ContainsAny(5, 8)
	s.Clear()
	out := Out{
		ContainsAll26:  c1,
		ContainsAny58:  c2,
		Remaining:      rem,
		AfterClearSize: s.Cardinality(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `contains_all_2_6` (bool), `contains_any_5_8` (bool), `remaining` (sorted list of ints), `after_clear_size` (int).',
        ),
    ]

    data_files = ["data/tags.json", "data/roles.json", "data/cfg.json", "data/items.json", "data/ints.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.go"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-go-exec-mapset-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"go_pkg": "."},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "difference_inverted",
            "pkg/mapset/threadunsafe.go",
            "if !o.contains(elem) {\n\t\t\tdiff.add(elem)\n\t\t}",
            "if o.contains(elem) {\n\t\t\tdiff.add(elem)\n\t\t}",
            "Difference inverted `!o.contains(elem)` to `o.contains(elem)`, returning intersection instead of set difference.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

func main() {
	a := mapset.NewThreadUnsafeSet(1, 2, 3, 4)
	b := mapset.NewThreadUnsafeSet(3, 4, 5)
	d := mapset.Sorted(a.Difference(b))
	if len(d) != 2 || d[0] != 1 || d[1] != 2 {
		fmt.Printf("FAIL: Difference got %v want [1 2]\\n", d)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "issubset_cardinality",
            "pkg/mapset/threadunsafe.go",
            "if s.Cardinality() > other.Cardinality() {\n\t\treturn false\n\t}",
            "if s.Cardinality() >= other.Cardinality() {\n\t\treturn false\n\t}",
            "IsSubset rejected equal-sized sets (`>=` instead of `>`), making a set fail to be a subset of itself.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

func main() {
	a := mapset.NewThreadUnsafeSet("x", "y")
	b := mapset.NewThreadUnsafeSet("x", "y")
	if !a.IsSubset(b) {
		fmt.Println("FAIL: equal set must be IsSubset")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "intersect_wrong_branch",
            "pkg/mapset/threadunsafe.go",
            "if s.Cardinality() < other.Cardinality() {\n\t\tintersection = make(threadUnsafeSet[T], s.Cardinality())\n\t\tfor elem := range *s {\n\t\t\tif o.contains(elem) {\n\t\t\t\tintersection.add(elem)\n\t\t\t}\n\t\t}",
            "if s.Cardinality() < other.Cardinality() {\n\t\tintersection = make(threadUnsafeSet[T], s.Cardinality())\n\t\tfor elem := range *s {\n\t\t\tif !o.contains(elem) {\n\t\t\t\tintersection.add(elem)\n\t\t\t}\n\t\t}",
            "Intersect negated `o.contains(elem)` in the smaller-receiver branch.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

func main() {
	a := mapset.NewThreadUnsafeSet(2, 4)
	b := mapset.NewThreadUnsafeSet(1, 2, 3, 4, 5)
	got := mapset.Sorted(a.Intersect(b))
	if len(got) != 2 || got[0] != 2 || got[1] != 4 {
		fmt.Printf("FAIL: Intersect got %v want [2 4]\\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "sorted_descending",
            "pkg/mapset/sorted.go",
            "slices.Sort(s)\n\treturn s",
            "slices.Sort(s)\n\tslices.Reverse(s)\n\treturn s",
            "mapset.Sorted sorted elements in descending order (`a > b`) instead of ascending (`a < b`).",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

func main() {
	s := mapset.NewSet(9, 1, 5, 3)
	got := mapset.Sorted(s)
	if len(got) != 4 || got[0] != 1 || got[1] != 3 || got[2] != 5 || got[3] != 9 {
		fmt.Printf("FAIL: Sorted got %v want [1 3 5 9]\\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "symdiff_missing_second",
            "pkg/mapset/threadunsafe.go",
            "for elem := range *o {\n\t\tif !s.contains(elem) {\n\t\t\tsd.add(elem)\n\t\t}\n\t}",
            "for elem := range *o {\n\t\tif s.contains(elem) {\n\t\t\tsd.add(elem)\n\t\t}\n\t}",
            "SymmetricDifference added common elements from `other` instead of elements absent from `s`.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/mapset"
)

func main() {
	a := mapset.NewThreadUnsafeSet(1, 2, 3)
	b := mapset.NewThreadUnsafeSet(3, 4, 5)
	got := mapset.Sorted(a.SymmetricDifference(b))
	if len(got) != 4 || got[0] != 1 || got[1] != 2 || got[2] != 4 || got[3] != 5 {
		fmt.Printf("FAIL: SymDiff got %v want [1 2 4 5]\\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.go"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-go-bugfix-mapset-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.go"],
                run_config={"go_pkg": "."},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. robfig/cron (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_cron(split: str) -> list[dict[str, Any]]:
    repo = "robfig/cron"
    oss_files = ["parser.go", "spec.go", "constantdelay.go", "chain.go", "logger.go", "option.go", "cron.go"]
    base_ws, _ = _load_pkg_files(repo, "pkg/cron", oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "standard_schedule_ticks",
            "Parse a 5-field cron schedule and compute the next 4 UTC trigger timestamps starting from 2026-01-31T23:45:00Z.",
            "15 */6 * * *",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
	"wave30work/pkg/cron"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Spec     string   `json:"spec"`
	Ticks    []string `json:"ticks"`
}

func main() {
	raw, _ := os.ReadFile("data/spec.txt")
	spec := strings.TrimSpace(string(raw))
	sched, err := cron.ParseStandard(spec)
	if err != nil {
		panic(err)
	}
	t := time.Date(2026, 1, 31, 23, 45, 0, 0, time.UTC)
	out := Out{Spec: spec}
	for i := 0; i < 4; i++ {
		t = sched.Next(t)
		out.Ticks = append(out.Ticks, t.Format(time.RFC3339))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `spec` (string), `ticks` (4 RFC3339 UTC timestamp strings).',
        ),
        (
            "descriptors_and_every",
            "Parse predefined descriptors (@daily, @weekly, @monthly, @every 2h30m) and compute each next UTC firing.",
            "@daily\n@weekly\n@monthly\n@every 2h30m\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
	"wave30work/pkg/cron"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Nexts    []string `json:"nexts"`
}

func main() {
	raw, _ := os.ReadFile("data/descs.txt")
	base := time.Date(2026, 3, 18, 10, 20, 30, 0, time.UTC)
	var out Out
	for _, spec := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		sched, err := cron.ParseStandard(spec)
		if err != nil {
			panic(err)
		}
		out.Nexts = append(out.Nexts, sched.Next(base).Format(time.RFC3339))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `nexts` (4 RFC3339 UTC timestamp strings).',
        ),
        (
            "named_dow_and_month",
            "Parse named weekday and month ranges (MON-FRI in FEB,NOV) and compute the next 3 trigger timestamps.",
            "30 9 * FEB,NOV MON-FRI",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
	"wave30work/pkg/cron"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Ticks    []string `json:"ticks"`
	Weekdays []string `json:"weekdays"`
}

func main() {
	raw, _ := os.ReadFile("data/spec.txt")
	sched, err := cron.ParseStandard(strings.TrimSpace(string(raw)))
	if err != nil {
		panic(err)
	}
	t := time.Date(2026, 2, 27, 10, 0, 0, 0, time.UTC)
	var out Out
	for i := 0; i < 3; i++ {
		t = sched.Next(t)
		out.Ticks = append(out.Ticks, t.Format(time.RFC3339))
		out.Weekdays = append(out.Weekdays, t.Weekday().String())
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `ticks` (3 RFC3339 UTC timestamps), `weekdays` (3 weekday name strings).',
        ),
        (
            "seconds_parser_and_validation",
            "Use a custom seconds-enabled cron.NewParser to validate a mix of valid and invalid cron specs from data/batch.txt.",
            "0/20 5 12 * * *\n99 0 0 * * *\n15 30 8 1-3 * *\nbad spec\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
	"wave30work/pkg/cron"
)

type Out struct {
	ExitCode   int      `json:"exit_code"`
	ValidCount int      `json:"valid_count"`
	ErrorCount int      `json:"error_count"`
	FirstTicks []string `json:"first_ticks"`
}

func main() {
	p := cron.NewParser(cron.Second | cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	raw, _ := os.ReadFile("data/batch.txt")
	base := time.Date(2026, 6, 1, 12, 5, 10, 0, time.UTC)
	var out Out
	for _, spec := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		sched, err := p.Parse(spec)
		if err != nil {
			out.ErrorCount++
			continue
		}
		out.ValidCount++
		out.FirstTicks = append(out.FirstTicks, sched.Next(base).Format(time.RFC3339))
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `valid_count` (int), `error_count` (int), `first_ticks` (list of RFC3339 strings).',
        ),
        (
            "leap_year_dom_rollover",
            "Compute next triggers for Feb 29 schedules across non-leap years into leap year 2028.",
            "0 0 29 2 *",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
	"wave30work/pkg/cron"
)

type Out struct {
	ExitCode int    `json:"exit_code"`
	NextLeap string `json:"next_leap"`
	Year     int    `json:"year"`
	Weekday  string `json:"weekday"`
}

func main() {
	raw, _ := os.ReadFile("data/leap.txt")
	sched, err := cron.ParseStandard(strings.TrimSpace(string(raw)))
	if err != nil {
		panic(err)
	}
	base := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	nxt := sched.Next(base)
	out := Out{
		NextLeap: nxt.Format(time.RFC3339),
		Year:     nxt.Year(),
		Weekday:  nxt.Weekday().String(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `next_leap` (RFC3339 string), `year` (int), `weekday` (string).',
        ),
    ]

    data_files = ["data/spec.txt", "data/descs.txt", "data/spec.txt", "data/batch.txt", "data/leap.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.go"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-go-exec-cron-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"go_pkg": "."},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "constantdelay_subsecond",
            "pkg/cron/constantdelay.go",
            "if duration < time.Second {\n\t\tduration = time.Second\n\t}",
            "if duration < 2*time.Second {\n\t\tduration = 2 * time.Second\n\t}",
            "Every clamped durations below 2 seconds instead of 1 second, breaking 1s schedules.",
            '''package main

import (
	"fmt"
	"os"
	"time"
	"wave30work/pkg/cron"
)

func main() {
	s := cron.Every(1 * time.Second)
	t0 := time.Date(2026, 5, 1, 0, 0, 0, 0, time.UTC)
	t1 := s.Next(t0)
	if t1.Sub(t0) != time.Second {
		fmt.Printf("FAIL: Every(1s).Next delta=%v want 1s\\n", t1.Sub(t0))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "getbits_step_loop",
            "pkg/cron/parser.go",
            "for i := min; i <= max; i += step {",
            "for i := min; i < max; i += step {",
            "getBits used strict `< max` instead of `<= max`, dropping the upper endpoint when step > 1.",
            '''package main

import (
	"fmt"
	"os"
	"time"
	"wave30work/pkg/cron"
)

func main() {
	sched, err := cron.ParseStandard("0-30/15 * * * *")
	if err != nil {
		panic(err)
	}
	t := time.Date(2026, 5, 1, 10, 16, 0, 0, time.UTC)
	nxt := sched.Next(t)
	if nxt.Minute() != 30 {
		fmt.Printf("FAIL: expected minute 30, got %s\\n", nxt.Format(time.RFC3339))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "descriptor_monthly_dom",
            "pkg/cron/parser.go",
            'case "@monthly":\n\t\treturn &SpecSchedule{\n\t\t\tSecond:   1 << seconds.min,\n\t\t\tMinute:   1 << minutes.min,\n\t\t\tHour:     1 << hours.min,\n\t\t\tDom:      1 << dom.min,',
            'case "@monthly":\n\t\treturn &SpecSchedule{\n\t\t\tSecond:   1 << seconds.min,\n\t\t\tMinute:   1 << minutes.min,\n\t\t\tHour:     1 << hours.min,\n\t\t\tDom:      1 << (dom.min + 1),',
            "parseDescriptor shifted `@monthly` Dom bit by +1, firing on the 2nd of the month instead of the 1st.",
            '''package main

import (
	"fmt"
	"os"
	"time"
	"wave30work/pkg/cron"
)

func main() {
	sched, err := cron.ParseStandard("@monthly")
	if err != nil {
		panic(err)
	}
	t := time.Date(2026, 4, 15, 12, 0, 0, 0, time.UTC)
	nxt := sched.Next(t)
	if nxt.Day() != 1 || nxt.Month() != 5 {
		fmt.Printf("FAIL: @monthly next got %s want 2026-05-01T00:00:00Z\\n", nxt.Format(time.RFC3339))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "spec_next_earliest_second",
            "pkg/cron/spec.go",
            "t = t.Add(1*time.Second - time.Duration(t.Nanosecond())*time.Nanosecond)",
            "t = t.Add(2*time.Second - time.Duration(t.Nanosecond())*time.Nanosecond)",
            "SpecSchedule.Next added 2 seconds instead of 1 second as the earliest candidate, skipping exact next-second matches.",
            '''package main

import (
	"fmt"
	"os"
	"time"
	"wave30work/pkg/cron"
)

func main() {
	p := cron.NewParser(cron.Second | cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	sched, err := p.Parse("* * * * * *")
	if err != nil {
		panic(err)
	}
	t0 := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)
	nxt := sched.Next(t0)
	if nxt.Second() != 1 {
		fmt.Printf("FAIL: expected second 1, got %s\\n", nxt.Format(time.RFC3339))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "constantdelay_next_nanos",
            "pkg/cron/constantdelay.go",
            "return t.Add(schedule.Delay - time.Duration(t.Nanosecond())*time.Nanosecond)",
            "return t.Add(schedule.Delay + time.Duration(t.Nanosecond())*time.Nanosecond)",
            "ConstantDelaySchedule.Next added `t.Nanosecond()` instead of subtracting it, failing to truncate to whole seconds.",
            '''package main

import (
	"fmt"
	"os"
	"time"
	"wave30work/pkg/cron"
)

func main() {
	s := cron.Every(5 * time.Second)
	t0 := time.Date(2026, 5, 1, 12, 0, 0, 250_000_000, time.UTC)
	nxt := s.Next(t0)
	if nxt.Nanosecond() != 0 || nxt.Second() != 5 {
		fmt.Printf("FAIL: Next got %s want 12:00:05.000\\n", nxt.Format(time.RFC3339Nano))
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.go"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-go-bugfix-cron-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.go"],
                run_config={"go_pkg": "."},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. peterbourgon/diskv (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_diskv(split: str) -> list[dict[str, Any]]:
    repo = "peterbourgon/diskv"
    oss_files = ["diskv.go", "compression.go", "index.go"]
    base_ws, _ = _load_pkg_files(repo, "pkg/diskv", ["diskv.go", "compression.go"])
    idx_lines = read_repo_file("go", repo, "index.go").splitlines()
    # Verbatim top-level Index & LessFunction declarations from index.go (no external btree dep)
    base_ws["pkg/diskv/index.go"] = "\n".join(idx_lines[:2] + idx_lines[8:20]) + "\n"
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "write_read_erase_kv",
            "Write records from data/ops.json into a real Diskv store on disk, read back, erase one key, and verify cache/disk state.",
            '{"writes":{"alpha":"one","beta":"two","gamma":"three"},"erase":"beta"}',
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"wave30work/pkg/diskv"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Keys     []string `json:"keys"`
	AlphaVal string   `json:"alpha_val"`
	HasBeta  bool     `json:"has_beta"`
}

func main() {
	raw, _ := os.ReadFile("data/ops.json")
	var ops struct {
		Writes map[string]string `json:"writes"`
		Erase  string            `json:"erase"`
	}
	_ = json.Unmarshal(raw, &ops)
	d := diskv.New(diskv.Options{BasePath: "store1", CacheSizeMax: 1024})
	wkeys := make([]string, 0, len(ops.Writes))
	for k := range ops.Writes {
		wkeys = append(wkeys, k)
	}
	sort.Strings(wkeys)
	for _, k := range wkeys {
		if err := d.WriteString(k, ops.Writes[k]); err != nil {
			panic(err)
		}
	}
	_ = d.Erase(ops.Erase)
	var keys []string
	for k := range d.Keys(nil) {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := Out{
		Keys:     keys,
		AlphaVal: d.ReadString("alpha"),
		HasBeta:  d.Has("beta"),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `keys` (sorted remaining keys), `alpha_val` (string), `has_beta` (bool).',
        ),
        (
            "gzip_compression_roundtrip",
            "Store payloads on disk with diskv.NewGzipCompression(), verify disk files are compressed, and read back decompressed content.",
            "payload-repeat-0123456789-payload-repeat-0123456789-payload-repeat",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

type Out struct {
	ExitCode        int    `json:"exit_code"`
	RoundtripMatch  bool   `json:"roundtrip_match"`
	PlainLen        int    `json:"plain_len"`
	CompressedSmall bool   `json:"compressed_smaller"`
	Prefix          string `json:"prefix"`
}

func main() {
	raw, _ := os.ReadFile("data/blob.txt")
	d := diskv.New(diskv.Options{
		BasePath:     "store_gz",
		CacheSizeMax: 0,
		Compression:  diskv.NewGzipCompression(),
	})
	if err := d.Write("doc1", raw); err != nil {
		panic(err)
	}
	got, err := d.Read("doc1")
	if err != nil {
		panic(err)
	}
	st, err := os.Stat("store_gz/doc1")
	if err != nil {
		panic(err)
	}
	out := Out{
		RoundtripMatch:  string(got) == string(raw),
		PlainLen:        len(got),
		CompressedSmall: st.Size() < int64(len(raw)),
		Prefix:          string(got[:14]),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `roundtrip_match` (bool), `plain_len` (int), `compressed_smaller` (bool), `prefix` (string).',
        ),
        (
            "block_transform_sharding",
            "Use a 2-char directory transform function to shard keys across nested directories on disk and enumerate KeysPrefix.",
            "ab01=first\nab02=second\ncd01=third\n",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"wave30work/pkg/diskv"
)

type Out struct {
	ExitCode   int      `json:"exit_code"`
	AbKeys     []string `json:"ab_keys"`
	AllCount   int      `json:"all_count"`
	NestedFile bool     `json:"nested_file_exists"`
}

func main() {
	d := diskv.New(diskv.Options{
		BasePath: "store_tx",
		Transform: func(s string) []string {
			return []string{s[:2]}
		},
		CacheSizeMax: 512,
	})
	raw, _ := os.ReadFile("data/kv.txt")
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\\n") {
		kv := strings.SplitN(ln, "=", 2)
		if err := d.WriteString(kv[0], kv[1]); err != nil {
			panic(err)
		}
	}
	var ab []string
	for k := range d.KeysPrefix("ab", nil) {
		ab = append(ab, k)
	}
	sort.Strings(ab)
	allN := 0
	for range d.Keys(nil) {
		allN++
	}
	_, err := os.Stat("store_tx/ab/ab01")
	out := Out{
		AbKeys:     ab,
		AllCount:   allN,
		NestedFile: err == nil,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `ab_keys` (sorted list of strings), `all_count` (int), `nested_file_exists` (bool).',
        ),
        (
            "cache_eviction_and_import",
            "Import an existing file into Diskv, exercise CacheSizeMax eviction, and check Read + EraseAll behavior.",
            "imported-config-v1",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

type Out struct {
	ExitCode      int    `json:"exit_code"`
	ImportedVal   string `json:"imported_val"`
	HasBeforeWipe bool   `json:"has_before_wipe"`
	HasAfterWipe  bool   `json:"has_after_wipe"`
	SrcStillThere bool   `json:"src_still_there"`
}

func main() {
	d := diskv.New(diskv.Options{BasePath: "store_imp", CacheSizeMax: 20})
	if err := d.Import("data/seed.txt", "cfg", false); err != nil {
		panic(err)
	}
	val := d.ReadString("cfg")
	hasBefore := d.Has("cfg")
	if err := d.EraseAll(); err != nil {
		panic(err)
	}
	_, srcErr := os.Stat("data/seed.txt")
	out := Out{
		ImportedVal:   val,
		HasBeforeWipe: hasBefore,
		HasAfterWipe:  d.Has("cfg"),
		SrcStillThere: srcErr == nil,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `imported_val` (string), `has_before_wipe` (bool), `has_after_wipe` (bool), `src_still_there` (bool).',
        ),
        (
            "zlib_and_bad_key_validation",
            "Write/read with Zlib compression and verify error handling for empty keys and separator-containing keys.",
            "zlib-entry-content-99",
            '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

type Out struct {
	ExitCode     int    `json:"exit_code"`
	EmptyKeyErr  bool   `json:"empty_key_err"`
	SlashKeyErr  bool   `json:"slash_key_err"`
	ReadBack     string `json:"read_back"`
	HasValidKey  bool   `json:"has_valid_key"`
}

func main() {
	raw, _ := os.ReadFile("data/z.txt")
	d := diskv.New(diskv.Options{
		BasePath:     "store_zlib",
		CacheSizeMax: 1024,
		Compression:  diskv.NewZlibCompression(),
	})
	e1 := d.WriteString("", "x")
	e2 := d.WriteString("bad/key", "x")
	if err := d.Write("okkey", raw); err != nil {
		panic(err)
	}
	out := Out{
		EmptyKeyErr: e1 != nil,
		SlashKeyErr: e2 != nil,
		ReadBack:    d.ReadString("okkey"),
		HasValidKey: d.Has("okkey"),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
''',
            'JSON object with keys: `exit_code` (int), `empty_key_err` (bool), `slash_key_err` (bool), `read_back` (string), `has_valid_key` (bool).',
        ),
    ]

    data_files = ["data/ops.json", "data/blob.txt", "data/kv.txt", "data/seed.txt", "data/z.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["main.go"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-go-exec-diskv-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"go_pkg": "."},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "erase_bust_cache",
            "pkg/diskv/diskv.go",
            "d.bustCacheWithLock(key)\n\n\t// erase from index",
            "// cache not invalidated on erase\n\n\t// erase from index",
            "Erase omitted `d.bustCacheWithLock(key)`, leaving stale deleted keys visible in memory cache and Has().",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

func main() {
	d := diskv.New(diskv.Options{BasePath: "st_bug1", CacheSizeMax: 1024})
	_ = d.WriteString("k1", "val1")
	_ = d.ReadString("k1")
	if err := d.Erase("k1"); err != nil {
		panic(err)
	}
	if d.Has("k1") {
		fmt.Println("FAIL: Has(k1) still true after Erase")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "empty_key_guard",
            "pkg/diskv/diskv.go",
            "if len(key) <= 0 {\n\t\treturn errEmptyKey\n\t}",
            "if len(key) < 0 {\n\t\treturn errEmptyKey\n\t}",
            "WriteStream checked `len(key) < 0` instead of `len(key) <= 0`, allowing empty keys past validation.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

func main() {
	d := diskv.New(diskv.Options{BasePath: "st_bug2", CacheSizeMax: 1024})
	if err := d.WriteString("", "oops"); err == nil || err.Error() != "empty key" {
		fmt.Printf("FAIL: empty key should return 'empty key' error, got %v\\n", err)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "eraseall_cache_reset",
            "pkg/diskv/diskv.go",
            "d.cache = make(map[string][]byte)\n\td.cacheSize = 0",
            "d.cacheSize = 0",
            "EraseAll reset `d.cacheSize = 0` without clearing `d.cache`, leaving stale entries cached after EraseAll.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

func main() {
	d := diskv.New(diskv.Options{BasePath: "st_bug3", CacheSizeMax: 1024})
	_ = d.WriteString("alpha", "v1")
	_ = d.ReadString("alpha")
	if err := d.EraseAll(); err != nil {
		panic(err)
	}
	if d.Has("alpha") {
		fmt.Println("FAIL: Has(alpha) still true after EraseAll")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "has_dir_check",
            "pkg/diskv/diskv.go",
            "if _, ok := d.cache[key]; ok {\n\t\treturn true\n\t}",
            "if _, ok := d.cache[key]; ok {\n\t\treturn false\n\t}",
            "Has() returned `false` instead of `true` when the key was present in the in-memory cache.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

func main() {
	d := diskv.New(diskv.Options{BasePath: "st_bug4", CacheSizeMax: 1024})
	_ = d.WriteString("cached_key", "hello")
	_ = d.ReadString("cached_key")
	if !d.Has("cached_key") {
		fmt.Println("FAIL: Has(cached_key) returned false for cached key")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
        (
            "slash_key_guard",
            "pkg/diskv/diskv.go",
            "if strings.ContainsRune(pathKey.FileName, os.PathSeparator) {\n\t\treturn errBadKey\n\t}",
            "if !strings.ContainsRune(pathKey.FileName, os.PathSeparator) {\n\t\treturn errBadKey\n\t}",
            "WriteStream inverted the path-separator check on `pathKey.FileName`, rejecting valid keys.",
            '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/diskv"
)

func main() {
	d := diskv.New(diskv.Options{BasePath: "st_bug5", CacheSizeMax: 1024})
	if err := d.WriteString("validkey", "ok"); err != nil {
		fmt.Printf("FAIL: WriteString(validkey) errored: %v\\n", err)
		os.Exit(1)
	}
	if d.ReadString("validkey") != "ok" {
		fmt.Println("FAIL: ReadString mismatch")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["main.go"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-go-bugfix-diskv-{idx:02d}-{slug}",
                split=split,
                language="go",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["main.go"],
                run_config={"go_pkg": "."},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New Go Repos (1 Track A + 1 Track B each = 10 eval rows)
# ---------------------------------------------------------------------------

def _build_go_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Eval 1: julienschmidt/httprouter
    repo1 = "julienschmidt/httprouter"
    files1 = ["path.go", "router.go", "tree.go"]
    ws1, _ = _load_pkg_files(repo1, "pkg/httprouter", files1)
    ws1_a = dict(ws1)
    ws1_a["data/reqs.json"] = '[{"method":"GET","path":"/users/42/posts"},{"method":"GET","path":"/files/a/b/c.txt"},{"method":"POST","path":"/users/42/posts"},{"method":"GET","path":"/missing"}]'
    ws1_a["main.go"] = '''package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"wave30work/pkg/httprouter"
)

type Req struct {
	Method string `json:"method"`
	Path   string `json:"path"`
}
type Out struct {
	ExitCode int      `json:"exit_code"`
	Statuses []int    `json:"statuses"`
	Bodies   []string `json:"bodies"`
	Cleaned  string   `json:"cleaned"`
}

func main() {
	r := httprouter.New()
	r.GET("/users/:id/posts", func(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
		fmt.Fprintf(w, "user=%s", ps.ByName("id"))
	})
	r.GET("/files/*filepath", func(w http.ResponseWriter, req *http.Request, ps httprouter.Params) {
		fmt.Fprintf(w, "file=%s", ps.ByName("filepath"))
	})
	raw, _ := os.ReadFile("data/reqs.json")
	var reqs []Req
	_ = json.Unmarshal(raw, &reqs)
	out := Out{Cleaned: httprouter.CleanPath("//api/v1/../v2/./items/")}
	for _, rq := range reqs {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(rq.Method, rq.Path, nil)
		r.ServeHTTP(rec, req)
		out.Statuses = append(out.Statuses, rec.Code)
		out.Bodies = append(out.Bodies, rec.Body.String())
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-go-exec-httprouter-01-dispatch",
            split="eval",
            language="go",
            oss_repo=repo1,
            oss_files=files1,
            workspace_files=ws1_a,
            run_config={"go_pkg": "."},
            schema_description='JSON object with keys: `exit_code` (int), `statuses` (list of HTTP status ints), `bodies` (list of response body strings), `cleaned` (string).',
            scenario_summary="Dispatch HTTP requests through httprouter's radix tree using httptest.NewRecorder and clean a relative URL path.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["main.go"] = '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/httprouter"
)

func main() {
	got := httprouter.CleanPath("/a/b/../c/./d/")
	if got != "/a/c/d/" {
		fmt.Printf("FAIL: CleanPath got %q want %q\\n", got, "/a/c/d/")
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-go-bugfix-httprouter-01-cleanpath",
            split="eval",
            language="go",
            oss_repo=repo1,
            oss_files=files1,
            clean_workspace_files=ws1_b,
            bug_file="pkg/httprouter/path.go",
            bug_old="if trailing && w > 1 {\n\t\tbufApp(&buf, p, w, '/')\n\t\tw++\n\t}",
            bug_new="if !trailing && w > 1 {\n\t\tbufApp(&buf, p, w, '/')\n\t\tw++\n\t}",
            bug_description="CleanPath inverted `trailing` when re-appending the trailing slash.",
            protected_files=["main.go"],
            run_config={"go_pkg": "."},
        )
    )

    # Eval 2: bmatcuk/doublestar
    repo2 = "bmatcuk/doublestar"
    files2 = ["doublestar.go", "match.go", "validate.go", "utils.go"]
    ws2, _ = _load_pkg_files(repo2, "pkg/doublestar", ["doublestar.go", "match.go", "validate.go"])
    ulines = read_repo_file("go", repo2, "utils.go").splitlines()
    ws2["pkg/doublestar/utils_alt.go"] = "package doublestar\n\nimport \"strings\"\n\n" + "\n".join(ulines[132:]) + "\n"
    ws2_a = dict(ws2)
    ws2_a["data/cases.json"] = '[["src/**/*.go","src/a/b/main.go"],["src/*.go","src/a/main.go"],["pkg/{go,rs}/?.txt","pkg/rs/x.txt"],["pkg/[a-c]*.md","pkg/d.md"]]'
    ws2_a["main.go"] = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/doublestar"
)

type Out struct {
	ExitCode int    `json:"exit_code"`
	Matches  []bool `json:"matches"`
	ValidOk  bool   `json:"valid_ok"`
	ValidBad bool   `json:"valid_bad"`
}

func main() {
	raw, _ := os.ReadFile("data/cases.json")
	var cases [][2]string
	_ = json.Unmarshal(raw, &cases)
	out := Out{
		ValidOk:  doublestar.ValidatePattern("repo/src/**/*.go"),
		ValidBad: doublestar.ValidatePattern("repo/[unclosed"),
	}
	for _, c := range cases {
		m, err := doublestar.Match(c[0], c[1])
		if err != nil {
			panic(err)
		}
		out.Matches = append(out.Matches, m)
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-go-exec-doublestar-01-globmatch",
            split="eval",
            language="go",
            oss_repo=repo2,
            oss_files=files2,
            workspace_files=ws2_a,
            run_config={"go_pkg": "."},
            schema_description='JSON object with keys: `exit_code` (int), `matches` (list of 4 bools), `valid_ok` (bool), `valid_bad` (bool).',
            scenario_summary="Evaluate doublestar glob matching (**, *, ?, braces, char classes) and ValidatePattern.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["main.go"] = '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/doublestar"
)

func main() {
	ok, err := doublestar.Match("a?b", "a/b")
	if err != nil || ok {
		fmt.Printf("FAIL: Match(a?b, a/b) got (%v, %v) want (false, nil)\\n", ok, err)
		os.Exit(1)
	}
	ok2, err2 := doublestar.Match("a?b", "axb")
	if err2 != nil || !ok2 {
		fmt.Printf("FAIL: Match(a?b, axb) got (%v, %v) want (true, nil)\\n", ok2, err2)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-go-bugfix-doublestar-01-qmark-sep",
            split="eval",
            language="go",
            oss_repo=repo2,
            oss_files=files2,
            clean_workspace_files=ws2_b,
            bug_file="pkg/doublestar/match.go",
            bug_old="if nameRune == separator {\n\t\t\t\t\t// `?` cannot match the separator",
            bug_new="if nameRune != separator && false {\n\t\t\t\t\t// `?` cannot match the separator",
            bug_description="doMatchWithSeparator disabled the separator guard for `?`, allowing `?` to match `/`.",
            protected_files=["main.go"],
            run_config={"go_pkg": "."},
        )
    )

    # Eval 3: google/btree
    repo3 = "google/btree"
    files3 = ["btree_generic.go", "btree_mem.go"]
    ws3, _ = _load_pkg_files(repo3, "pkg/btree", files3)
    ws3_a = dict(ws3)
    ws3_a["data/ops.json"] = '{"insert":[20,5,15,30,10,25,1,12],"delete":[15,1],"range":[8,26]}'
    ws3_a["main.go"] = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/btree"
)

type Out struct {
	ExitCode   int   `json:"exit_code"`
	Len        int   `json:"len"`
	Min        int   `json:"min"`
	Max        int   `json:"max"`
	RangeItems []int `json:"range_items"`
}

func main() {
	raw, _ := os.ReadFile("data/ops.json")
	var ops struct {
		Insert []int `json:"insert"`
		Delete []int `json:"delete"`
		Range  []int `json:"range"`
	}
	_ = json.Unmarshal(raw, &ops)
	tr := btree.New(2)
	for _, x := range ops.Insert {
		tr.ReplaceOrInsert(btree.Int(x))
	}
	for _, x := range ops.Delete {
		tr.Delete(btree.Int(x))
	}
	var rng []int
	tr.AscendRange(btree.Int(ops.Range[0]), btree.Int(ops.Range[1]), func(i btree.Item) bool {
		rng = append(rng, int(i.(btree.Int)))
		return true
	})
	out := Out{
		Len:        tr.Len(),
		Min:        int(tr.Min().(btree.Int)),
		Max:        int(tr.Max().(btree.Int)),
		RangeItems: rng,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-go-exec-gbtree-01-range",
            split="eval",
            language="go",
            oss_repo=repo3,
            oss_files=files3,
            workspace_files=ws3_a,
            run_config={"go_pkg": "."},
            schema_description='JSON object with keys: `exit_code` (int), `len` (int), `min` (int), `max` (int), `range_items` (ascending list of ints in `[8, 26)`).',
            scenario_summary="Insert and delete integers in a degree-2 google/btree and query Min, Max, and AscendRange.",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["main.go"] = '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/btree"
)

func main() {
	tr := btree.New(2)
	for _, x := range []int{10, 20, 30, 40, 50} {
		tr.ReplaceOrInsert(btree.Int(x))
	}
	del := tr.Delete(btree.Int(30))
	if del == nil || int(del.(btree.Int)) != 30 {
		fmt.Printf("FAIL: Delete(30) got %v\\n", del)
		os.Exit(1)
	}
	if tr.Has(btree.Int(30)) || tr.Len() != 4 {
		fmt.Printf("FAIL: after Delete(30), Has=%v Len=%d\\n", tr.Has(btree.Int(30)), tr.Len())
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-go-bugfix-gbtree-01-removeat",
            split="eval",
            language="go",
            oss_repo=repo3,
            oss_files=files3,
            clean_workspace_files=ws3_b,
            bug_file="pkg/btree/btree_generic.go",
            bug_old="func (s *items[T]) removeAt(index int) T {\n\titem := (*s)[index]\n\tcopy((*s)[index:], (*s)[index+1:])",
            bug_new="func (s *items[T]) removeAt(index int) T {\n\titem := (*s)[index]\n\tcopy((*s)[index+1:], (*s)[index:])",
            bug_description="items.removeAt copied elements forward instead of shifting subsequent elements backward.",
            protected_files=["main.go"],
            run_config={"go_pkg": "."},
        )
    )

    # Eval 4: Masterminds/semver
    repo4 = "Masterminds/semver"
    files4 = ["collection.go", "version.go"]
    ws4, _ = _load_pkg_files(repo4, "pkg/semver", files4)
    ws4_a = dict(ws4)
    ws4_a["data/versions.json"] = '{"versions":["1.2.2","1.2.3","1.9.0","2.0.0","1.3.0-alpha.1"]}'
    ws4_a["main.go"] = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"wave30work/pkg/semver"
)

type Out struct {
	ExitCode int      `json:"exit_code"`
	Sorted   []string `json:"sorted"`
	NextMin  string   `json:"next_minor"`
	NextMaj  string   `json:"next_major"`
	PreTag   string   `json:"prerelease"`
}

func main() {
	raw, _ := os.ReadFile("data/versions.json")
	var d struct {
		Versions []string `json:"versions"`
	}
	_ = json.Unmarshal(raw, &d)
	var vs []*semver.Version
	for _, s := range d.Versions {
		vs = append(vs, semver.MustParse(s))
	}
	sort.Sort(semver.Collection(vs))
	var sorted []string
	for _, v := range vs {
		sorted = append(sorted, v.String())
	}
	out := Out{
		Sorted:  sorted,
		NextMin: semver.MustParse("1.2.3").IncMinor().String(),
		NextMaj: semver.MustParse("1.2.3").IncMajor().String(),
		PreTag:  semver.MustParse("1.3.0-alpha.1").Prerelease(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-go-exec-semver-01-collection",
            split="eval",
            language="go",
            oss_repo=repo4,
            oss_files=files4,
            workspace_files=ws4_a,
            run_config={"go_pkg": "."},
            schema_description='JSON object with keys: `exit_code` (int), `sorted` (semver-sorted list of strings), `next_minor` (string), `next_major` (string), `prerelease` (string).',
            scenario_summary="Parse SemVer versions, sort with semver.Collection, extract Prerelease, and compute IncMinor/IncMajor.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["main.go"] = '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/semver"
)

func main() {
	v := semver.MustParse("1.4.9")
	nxt := v.IncMinor()
	if nxt.String() != "1.5.0" {
		fmt.Printf("FAIL: IncMinor(1.4.9) got %s want 1.5.0\\n", nxt.String())
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-go-bugfix-semver-01-incminor",
            split="eval",
            language="go",
            oss_repo=repo4,
            oss_files=files4,
            clean_workspace_files=ws4_b,
            bug_file="pkg/semver/version.go",
            bug_old="vNext.patch = 0\n\tif v.minor == math.MaxUint64 {",
            bug_new="vNext.patch = v.patch\n\tif v.minor == math.MaxUint64 {",
            bug_description="IncMinorE preserved `v.patch` instead of resetting `vNext.patch = 0`.",
            protected_files=["main.go"],
            run_config={"go_pkg": "."},
        )
    )

    # Eval 5: patrickmn/go-cache
    repo5 = "patrickmn/go-cache"
    files5 = ["cache.go", "sharded.go"]
    ws5, _ = _load_pkg_files(repo5, "pkg/cache", files5)
    ws5_a = dict(ws5)
    ws5_a["data/ops.json"] = '{"init":{"hits":10,"misses":2},"inc_hits":5,"dec_misses":1}'
    ws5_a["main.go"] = '''package main

import (
	"encoding/json"
	"fmt"
	"os"
	"wave30work/pkg/cache"
)

type Out struct {
	ExitCode   int  `json:"exit_code"`
	Hits       int  `json:"hits"`
	Misses     int  `json:"misses"`
	AddDupErr  bool `json:"add_dup_err"`
	ItemCount  int  `json:"item_count"`
}

func main() {
	raw, _ := os.ReadFile("data/ops.json")
	var ops struct {
		Init      map[string]int `json:"init"`
		IncHits   int64          `json:"inc_hits"`
		DecMisses int64          `json:"dec_misses"`
	}
	_ = json.Unmarshal(raw, &ops)
	c := cache.New(cache.NoExpiration, 0)
	for k, v := range ops.Init {
		c.Set(k, v, cache.NoExpiration)
	}
	_ = c.Increment("hits", ops.IncHits)
	_ = c.Decrement("misses", ops.DecMisses)
	dupErr := c.Add("hits", 99, cache.NoExpiration)
	hv, _ := c.Get("hits")
	mv, _ := c.Get("misses")
	out := Out{
		Hits:      hv.(int),
		Misses:    mv.(int),
		AddDupErr: dupErr != nil,
		ItemCount: c.ItemCount(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-go-exec-gocache-01-counters",
            split="eval",
            language="go",
            oss_repo=repo5,
            oss_files=files5,
            workspace_files=ws5_a,
            run_config={"go_pkg": "."},
            schema_description='JSON object with keys: `exit_code` (int), `hits` (int), `misses` (int), `add_dup_err` (bool), `item_count` (int).',
            scenario_summary="Exercise patrickmn/go-cache Set, Increment, Decrement, duplicate Add rejection, and ItemCount.",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["main.go"] = '''package main

import (
	"fmt"
	"os"
	"wave30work/pkg/cache"
)

func main() {
	c := cache.New(cache.NoExpiration, 0)
	c.Set("counter", 10, cache.NoExpiration)
	if err := c.Increment("counter", 7); err != nil {
		panic(err)
	}
	v, ok := c.Get("counter")
	if !ok || v.(int) != 17 {
		fmt.Printf("FAIL: counter got %v want 17\\n", v)
		os.Exit(1)
	}
	fmt.Println("WAVE30_ALL_TESTS_PASSED")
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-go-bugfix-gocache-01-increment",
            split="eval",
            language="go",
            oss_repo=repo5,
            oss_files=files5,
            clean_workspace_files=ws5_b,
            bug_file="pkg/cache/cache.go",
            bug_old="case int:\n\t\tv.Object = v.Object.(int) + int(n)",
            bug_new="case int:\n\t\tv.Object = v.Object.(int) + int(n) + 1",
            bug_description="cache.Increment added `int(n) + 1` instead of `int(n)` (off-by-one) in the `case int:` branch.",
            protected_files=["main.go"],
            run_config={"go_pkg": "."},
        )
    )

    return rows


def build_go_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_humanize("train"))
    train.extend(_build_xstrings("train"))
    train.extend(_build_golang_set("train"))
    train.extend(_build_cron("train"))
    train.extend(_build_diskv("train"))
    eval_rows = _build_go_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_go_tasks()
    print(f"GO built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
