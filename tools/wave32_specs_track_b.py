#!/usr/bin/env python3
"""Wave 32 Track B (`wave32-spec-guided-dsl`) real-OSS task specifications.

Covers 21 strictly disjoint permissive OSS repositories (14 train + 7 eval,
zero overlap with Track A's 18 repos and zero overlap with all existing runs/)
across 7 real natively installed DSLs:
  - jq:     Infinoid/game-of-life.jq (train), BRonen/brainfuck-jq (train),
            Syuparn/jq-searchkey (eval)
  - awk:    loteoo/icsp (train), filiphanes/awk-pta (train),
            siraben/awk-vm (eval)
  - sed:    moltenib/md-to-html (train), seshoumara/Advent-of-Code-GNU-sed (train),
            Ygrex/sedframework (eval)
  - sqlite: netfri25/aoc16 (train), miguelestradam3/sqlite_basics (train),
            beauremus/aoc-2024 (eval)
  - tcl:    cyrilthomas/tcl-simple-templater (train), ch32n/DictTransform (train),
            lego12239/getopt.tcl (eval)
  - lua:    rxi/flux (train), rxi/coil (train),
            rxi/classic (eval)
  - make:   remonbonbon/makefile-example (train), mitjafelicijan/makext (train),
            mortie/easy-makefile (eval)

EVERY row includes the concise, task-agnostic DSL operational-semantics &
operator-precedence manual excerpt (`include_dsl_manual=True`).
Target yield: 84 train + 21 eval = 105 rows.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave32_long_horizon_dsl import (  # noqa: E402
    TRACK_B_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    target: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        target.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# 1. JQ (Train: game-of-life.jq, brainfuck-jq | Eval: jq-searchkey)
# ===========================================================================

def _build_jq_gol(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "Infinoid/game-of-life.jq"
    gol_jq = read_repo_file("jq", repo, "gol.jq")

    boards = [
        ("blinker_5x5", [[0,0,0,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,0,0,0]]),
        ("toad_6x6", [[0,0,0,0,0,0],[0,0,0,0,0,0],[0,0,1,1,1,0],[0,1,1,1,0,0],[0,0,0,0,0,0],[0,0,0,0,0,0]]),
        ("glider_5x5", [[0,1,0,0,0],[0,0,1,0,0],[1,1,1,0,0],[0,0,0,0,0],[0,0,0,0,0]]),
        ("beacon_6x6", [[0,0,0,0,0,0],[0,1,1,0,0,0],[0,1,0,0,0,0],[0,0,0,0,1,0],[0,0,0,1,1,0],[0,0,0,0,0,0]]),
    ]
    for bname, grid in boards:
        tid = f"w32b_jq_gol_exec_{bname}"
        inp_json = json.dumps(grid, separators=(",", ":")) + "\n"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, inp_json=inp_json: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="jq",
                oss_repo=repo,
                oss_files=["gol.jq"],
                workspace_files={"gol.jq": gol_jq, "board.json": inp_json},
                initial_input_files=["board.json"],
                run_config={"runner": "jq", "entry": "gol.jq", "flags": ["-c"], "args": ["board.json"]},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "next_board": json.loads(r["stdout"].strip()),
                    "live_cells": sum(sum(row) for row in json.loads(r["stdout"].strip())),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"next_board"` (2D array of 0/1 ints produced by `gol.jq`), '
                    '`"live_cells"` (int, total count of 1s in `next_board`).'
                ),
                include_dsl_manual=True,
                transition_steps=len(grid) * len(grid),
            ),
        )

    bugs = [
        (
            "birth_rule_wrong",
            "if $count == 3 then",
            "if $count == 2 then",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(jq -c -f gol.jq <<< '[[0,0,0,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,0,0,0]]')
expected='[[0,0,0,0,0],[0,0,0,0,0],[0,1,1,1,0],[0,0,0,0,0],[0,0,0,0,0]]'
[[ "$out" == "$expected" ]] || { echo "got $out expected $expected" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "survival_rule_wrong",
            "if $count == 2 or $count == 3 then",
            "if $count == 2 or $count == 4 then",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(jq -c -f gol.jq <<< '[[0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,0,0]]')
expected='[[0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,0,0]]'
[[ "$out" == "$expected" ]] || { echo "block still-life broken: got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_jq_gol_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="jq",
                oss_repo=repo,
                oss_files=["gol.jq"],
                clean_workspace_files={"gol.jq": gol_jq, "test_gol.sh": test_sh},
                bug_file="gol.jq",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_gol.sh"},
                include_dsl_manual=True,
                transition_steps=25,
            ),
        )


def _build_jq_brainfuck(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "BRonen/brainfuck-jq"
    bf_jq = read_repo_file("jq", repo, "brainfuck.jq")

    programs = [
        ("emit_hi", "++++++++[>+++++++++<-]>.>++++++++++[>++++++++++<-]>+++++."),
        ("emit_ok", "+++++++++[>+++++++++<-]>--.>++++++++++[>++++++++++<-]>+++++++."),
        ("emit_123", "+++++++[>+++++++<-]>.[-]>++++++[>++++++++<-]>++.+."),
        ("loop_sum", "++++++++[>++++++++<-]>+.+.+."),
    ]
    for pname, bf_code in programs:
        tid = f"w32b_jq_bf_exec_{pname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, bf_code=bf_code: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="jq",
                oss_repo=repo,
                oss_files=["brainfuck.jq"],
                workspace_files={"brainfuck.jq": bf_jq, "prog.bf": bf_code},
                initial_input_files=["prog.bf"],
                run_config={"runner": "jq", "entry": "brainfuck.jq", "flags": ["-c", "-R", "-s"], "args": ["prog.bf"]},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "output": json.loads(r["stdout"].strip()),
                    "length": len(json.loads(r["stdout"].strip())),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"output"` (str decoded by `brainfuck.jq`), '
                    '`"length"` (int, character length of `output`).'
                ),
                include_dsl_manual=True,
                transition_steps=len(bf_code),
            ),
        )

    bugs = [
        (
            "inc_adds_two",
            'elif $op == "+" then .memory[.data_pointer] += 1',
            'elif $op == "+" then .memory[.data_pointer] += 2',
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf '%s' '++++++++[>++++++++<-]>+.' | jq -c -R -s -f brainfuck.jq)
[[ "$out" == '"A"' ]] || { echo "expected '\"A\"', got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "dec_subtracts_two",
            'elif $op == "-" then .memory[.data_pointer] -= 1',
            'elif $op == "-" then .memory[.data_pointer] -= 2',
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf '%s' '+++++++++[>++++++++<-]>--.' | jq -c -R -s -f brainfuck.jq)
[[ "$out" == '"F"' ]] || { echo "expected '\"F\"', got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_jq_bf_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="jq",
                oss_repo=repo,
                oss_files=["brainfuck.jq"],
                clean_workspace_files={"brainfuck.jq": bf_jq, "test_bf.sh": test_sh},
                bug_file="brainfuck.jq",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_bf.sh"},
                include_dsl_manual=True,
                transition_steps=30,
            ),
        )


def _build_jq_searchkey_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "Syuparn/jq-searchkey"
    sk_jq = read_repo_file("jq", repo, "search_keys.jq")

    cases = [
        (
            "nested_config",
            "id",
            {"service": {"id": 10, "nodes": [{"id": "n1", "meta": {"id": 99}}, {"name": "x"}]}, "id": "root"},
        ),
        (
            "deep_arrays",
            "status",
            {"jobs": [{"status": "ok", "steps": [{"status": "done"}, {"status": "skip"}]}, {"meta": {"status": "fail"}}]},
        ),
    ]
    for cname, key, doc in cases:
        tid = f"w32b_jq_searchkey_eval_{cname}"
        query_jq = f'include "search_keys";\n{{key: "{key}", paths: (search_keys_by("{key}") | map(humanize_key)), count: (search_keys_by("{key}") | length)}}\n'
        doc_json = json.dumps(doc, separators=(",", ":")) + "\n"
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, query_jq=query_jq, doc_json=doc_json: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="jq",
                oss_repo=repo,
                oss_files=["search_keys.jq"],
                workspace_files={"search_keys.jq": sk_jq, "query.jq": query_jq, "input.json": doc_json},
                initial_input_files=["input.json"],
                run_config={"runner": "jq", "entry": "query.jq", "flags": ["-c", "-L", "."], "args": ["input.json"]},
                schema_description=(
                    'JSON object with keys: `"key"` (str), `"paths"` (list of humanized dot/bracket JSON path strings), '
                    '`"count"` (int).'
                ),
                include_dsl_manual=True,
                transition_steps=15,
            ),
        )

    tid = "w32b_jq_searchkey_eval_bug_humanize"
    test_sh = '''#!/usr/bin/env bash
set -euo pipefail
out=$(jq -c -L . 'include "search_keys"; search_keys_by("k") | map(humanize_key)' <<< '{"a":[{"k":1}],"b":{"k":2}}')
[[ "$out" == '[".a[0].k",".b.k"]' ]] || { echo "got $out" >&2; exit 1; }
echo "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="jq",
            oss_repo=repo,
            oss_files=["search_keys.jq"],
            clean_workspace_files={"search_keys.jq": sk_jq, "test_sk.sh": test_sh},
            bug_file="search_keys.jq",
            bug_old='map(if type == "string" then ".\\(.)" else "[\\(.)]" end) |',
            bug_new='map(if type == "string" then "/\\(.)" else "[\\(.)]" end) |',
            run_config={"runner": "bash", "entry": "test_sk.sh"},
            include_dsl_manual=True,
            transition_steps=10,
        ),
    )


# ===========================================================================
# 2. AWK (Train: loteoo/icsp, filiphanes/awk-pta | Eval: siraben/awk-vm)
# ===========================================================================

def _build_awk_icsp(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "loteoo/icsp"
    csv2ics = read_repo_file("awk", repo, "csv-to-ics.awk")

    datasets = [
        (
            "sprint_dates",
            "summary,dtstart,dtend,location\nSprint Planning,2026-04-01,2026-04-02,Room A\nRetro,2026-04-14,2026-04-15,Room B\n",
        ),
        (
            "utc_timestamps",
            "summary,dtstart,dtend\nDeploy,2026-05-10T14:30:00Z,2026-05-10T15:00:00Z\nReview,2026-05-11T09:00:00Z,2026-05-11T10:15:00Z\n",
        ),
        (
            "mixed_events",
            "summary,dtstart,dtend,description\nHoliday,2026-07-04,2026-07-05,Office closed\nStandup,2026-07-06T08:00:00Z,2026-07-06T08:15:00Z,Daily sync\n",
        ),
        (
            "multi_row_4",
            "summary,dtstart,dtend\nE1,2026-08-01,2026-08-02\nE2,2026-08-03,2026-08-04\nE3,2026-08-05T12:00:00Z,2026-08-05T13:00:00Z\nE4,2026-08-06,2026-08-07\n",
        ),
    ]
    for dname, csv_txt in datasets:
        tid = f"w32b_awk_icsp_exec_{dname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, csv_txt=csv_txt: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="awk",
                oss_repo=repo,
                oss_files=["csv-to-ics.awk"],
                workspace_files={"csv-to-ics.awk": csv2ics, "events.csv": csv_txt},
                initial_input_files=["events.csv"],
                run_config={"runner": "awk", "entry": "csv-to-ics.awk", "flags": ["-F,"], "args": ["events.csv"]},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "lines": [ln for ln in r["stdout"].splitlines() if ln.strip()],
                    "event_count": r["stdout"].count("BEGIN:VEVENT"),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"lines"` (list of non-empty output lines from '
                    '`csv-to-ics.awk`), `"event_count"` (int, count of `BEGIN:VEVENT` markers).'
                ),
                include_dsl_manual=True,
                transition_steps=csv_txt.count("\n"),
            ),
        )

    bugs = [
        (
            "missing_end_vcal",
            'END {\n  print "END:VCALENDAR"\n}',
            'END {\n  print "END:VEVENT"\n}',
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(awk -F, -f csv-to-ics.awk <<'EOF'
summary,dtstart,dtend
Sync,2026-04-01,2026-04-02
EOF
)
echo "$out" | grep -q "^END:VCALENDAR$" || { echo "missing END:VCALENDAR" >&2; exit 1; }
echo "$out" | grep -q "^DTSTART:20260401$" || { echo "bad DTSTART" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "bad_date_month_slice",
            "    Y = substr(iso_dt, 1, 4)\n    M = substr(iso_dt, 6, 2)\n    D = substr(iso_dt, 9, 2)\n    h = substr(iso_dt, 12, 2)",
            "    Y = substr(iso_dt, 1, 4)\n    M = substr(iso_dt, 5, 2)\n    D = substr(iso_dt, 9, 2)\n    h = substr(iso_dt, 12, 2)",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(awk -F, -f csv-to-ics.awk <<'EOF'
summary,dtstart,dtend
Demo,2026-09-15T10:30:00Z,2026-09-15T11:00:00Z
EOF
)
echo "$out" | grep -q "^DTSTART:20260915T103000Z$" || { echo "bad timestamp: $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_awk_icsp_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="awk",
                oss_repo=repo,
                oss_files=["csv-to-ics.awk"],
                clean_workspace_files={"csv-to-ics.awk": csv2ics, "test_ics.sh": test_sh},
                bug_file="csv-to-ics.awk",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_ics.sh"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_awk_pta(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "filiphanes/awk-pta"
    check_awk = read_repo_file("awk", repo, "check")

    journals = [
        (
            "balanced_3tx",
            "2026-01-05 Coffee Shop\n  12.50  expenses:food:coffee\n  -12.50 assets:checking\n\n"
            "2026-01-06 Payroll *\n  -2500.00 income:salary\n  2000.00 assets:checking\n  500.00 assets:savings\n\n"
            "2026-01-07 Groceries\n  84.25  expenses:food:groceries\n  -84.25 assets:checking\n",
        ),
        (
            "unbalanced_1tx",
            "2026-02-01 Rent\n  1200.00 expenses:housing\n  -1150.00 assets:checking\n\n"
            "2026-02-02 Transit\n  30.00 expenses:transit\n  -30.00 assets:checking\n",
        ),
        (
            "multi_split_4tx",
            "2026-03-01 Invoice 101\n  -600.00 income:consulting\n  450.00 assets:bank\n  150.00 assets:tax_reserve\n\n"
            "2026-03-02 Cloud Hosting\n  49.99 expenses:infra\n  -49.99 assets:bank\n\n"
            "2026-03-03 Hardware\n  299.00 expenses:equip\n  -299.00 assets:bank\n\n"
            "2026-03-04 Refund\n  -19.99 expenses:infra\n  19.99 assets:bank\n",
        ),
        (
            "two_errors_mixed",
            "2026-04-01 Bookstore\n  25.00 expenses:books\n  -20.00 assets:cash\n\n"
            "2026-04-02 Lunch\n  15.00 expenses:food\n  -15.00 assets:cash\n\n"
            "2026-04-03 Utilities\n  90.00 expenses:utils\n  -95.00 assets:bank\n",
        ),
    ]
    for jname, jtxt in journals:
        tid = f"w32b_awk_pta_exec_{jname}"
        # Note: unbalanced journals exit 1 from `check`, so wrap in bash to capture exact exit_code + lines!
        runner_sh = '''#!/usr/bin/env bash
set -o pipefail
out=$(awk -f check.awk journal.pta 2>&1)
rc=$?
python3 -c 'import json,sys; print(json.dumps({"exit_code":int(sys.argv[1]),"lines":[l for l in sys.argv[2].splitlines() if l.strip()]}))' "$rc" "$out"
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, jtxt=jtxt, runner_sh=runner_sh: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="awk",
                oss_repo=repo,
                oss_files=["check"],
                workspace_files={"check.awk": check_awk, "journal.pta": jtxt, "run_check.sh": runner_sh},
                initial_input_files=["journal.pta"],
                run_config={"runner": "bash", "entry": "run_check.sh", "display_cmd": "awk -f check.awk journal.pta"},
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int, 0 if all transactions balance else 1), '
                    '`"lines"` (list of non-empty stdout/stderr lines emitted by `check.awk`).'
                ),
                include_dsl_manual=True,
                transition_steps=jtxt.count("\n"),
            ),
        )

    bugs = [
        (
            "balance_subtracts_instead_of_adds",
            "    balance += +f[1]\n    postings++",
            "    balance -= +f[1]\n    postings++",
            '''#!/usr/bin/env bash
set -euo pipefail
cat > j.pta <<'EOF'
2026-05-01 Split
  100.00 expenses:a
  -60.00 assets:b
  -40.00 assets:c

2026-05-02 Bad
  50.00 expenses:a
  -40.00 assets:b
EOF
set +e
out=$(awk -f check.awk j.pta 2>&1)
rc=$?
set -e
[[ "$rc" -eq 1 ]] || { echo "expected rc=1, got $rc" >&2; exit 1; }
echo "$out" | grep -q "off by 10.00" || { echo "expected off by 10.00, got: $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "tolerance_too_large",
            "    if (postings > 0 && (balance < -0.005 || balance > 0.005)) {",
            "    if (postings > 0 && (balance < -50.0 || balance > 50.0)) {",
            '''#!/usr/bin/env bash
set -euo pipefail
cat > j.pta <<'EOF'
2026-05-01 Broken
  25.00 expenses:food
  -20.00 assets:cash
EOF
set +e
out=$(awk -f check.awk j.pta 2>&1)
rc=$?
set -e
[[ "$rc" -eq 1 ]] || { echo "unbalanced tx must fail (rc=1), got rc=$rc out=$out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_awk_pta_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="awk",
                oss_repo=repo,
                oss_files=["check"],
                clean_workspace_files={"check.awk": check_awk, "test_pta.sh": test_sh},
                bug_file="check.awk",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_pta.sh"},
                include_dsl_manual=True,
                transition_steps=12,
            ),
        )


def _build_awk_vm_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "siraben/awk-vm"
    vm_awk = read_repo_file("awk", repo, "vm.awk")
    fact_asm = read_repo_file("awk", repo, "fact.asm")
    sum_asm = read_repo_file("awk", repo, "int_sum.asm")

    for cname, asm_name, asm_src, stdin_txt in [
        ("fact_6", "fact.asm", fact_asm, "6\n"),
        ("int_sum_seq", "int_sum.asm", sum_asm, "10\n25\n17\n8\n0\n"),
    ]:
        tid = f"w32b_awk_vm_eval_{cname}"
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, asm_name=asm_name, asm_src=asm_src, stdin_txt=stdin_txt: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="awk",
                oss_repo=repo,
                oss_files=["vm.awk", asm_name],
                workspace_files={"vm.awk": vm_awk, asm_name: asm_src},
                initial_input_files=[asm_name],
                run_config={"runner": "awk", "entry": "vm.awk", "args": [asm_name], "stdin": stdin_txt},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "stdout_lines": [ln.strip() for ln in r["stdout"].splitlines() if ln.strip()],
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"stdout_lines"` (list of trimmed non-empty output '
                    'lines produced by running `vm.awk` on the assembly file with stdin).'
                ),
                include_dsl_manual=True,
                transition_steps=30,
            ),
        )

    tid = "w32b_awk_vm_eval_bug_mul"
    test_sh = '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf '5\\n' | awk -f vm.awk fact.asm)
echo "$out" | grep -qx "120" || { echo "expected 120 in output, got: $out" >&2; exit 1; }
echo "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="awk",
            oss_repo=repo,
            oss_files=["vm.awk", "fact.asm"],
            clean_workspace_files={"vm.awk": vm_awk, "fact.asm": fact_asm, "test_vm.sh": test_sh},
            bug_file="vm.awk",
            bug_old='        else if (code == op["mul"])  { acc = (acc * mem[addr])          % 100000 }',
            bug_new='        else if (code == op["mul"])  { acc = (acc + mem[addr])          % 100000 }',
            run_config={"runner": "bash", "entry": "test_vm.sh"},
            include_dsl_manual=True,
            transition_steps=30,
        ),
    )


# ===========================================================================
# 3. SED (Train: md-to-html, Advent-of-Code-GNU-sed | Eval: sedframework)
# ===========================================================================

def _build_sed_md_to_html(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "moltenib/md-to-html"
    md_sed = read_repo_file("sed", repo, "md-to-html.sed")

    docs = [
        ("headings_bold", "# Overview\n\nThis has **bold** and *italic* text.\n\n## Details\n\nPlain line.\n"),
        ("lists_links", "## Links\n\n- Visit [Docs](https://example.org)\n- Use `make test` daily\n"),
        ("blockquote_hr", "# Notes\n\n> Quoted insight\n\n---\n\nFinal **summary**.\n"),
        ("mixed_sections", "# Spec\n\n### Step One\n\nRun `sed -E` on *input*.\n\n### Step Two\n\nCheck **output**.\n"),
    ]
    for dname, md_txt in docs:
        tid = f"w32b_sed_md_exec_{dname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, md_txt=md_txt: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sed",
                oss_repo=repo,
                oss_files=["md-to-html.sed"],
                workspace_files={"md-to-html.sed": md_sed, "doc.md": md_txt},
                initial_input_files=["doc.md"],
                run_config={"runner": "sed", "entry": "md-to-html.sed", "flags": ["-E"], "args": ["doc.md"]},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "html_lines": [ln for ln in r["stdout"].splitlines() if ln.strip()],
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"html_lines"` (list of non-empty HTML output lines '
                    'produced by `sed -E -f md-to-html.sed doc.md`).'
                ),
                include_dsl_manual=True,
                transition_steps=md_txt.count("\n"),
            ),
        )

    bugs = [
        (
            "strong_tag_broken",
            r"s/(^|[^\\\*])\*{2}([^\*]+)\*{2}([^\*]|$)/\1<strong>\2<\/strong>\3/g",
            r"s/(^|[^\\\*])\*{2}([^\*]+)\*{2}([^\*]|$)/\1<em>\2<\/em>\3/g",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf 'Hello **bold** world\\n' | sed -E -f md-to-html.sed)
echo "$out" | grep -q "<strong>bold</strong>" || { echo "got: $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "inline_code_broken",
            r"s/(^|[^\\`])`([^`]+)`([^`]|$)/\1<code>\2<\/code>\3/g",
            r"s/(^|[^\\`])`([^`]+)`([^`]|$)/\1<pre>\2<\/pre>\3/g",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf 'Run `pytest` now\\n' | sed -E -f md-to-html.sed)
echo "$out" | grep -q "<code>pytest</code>" || { echo "got: $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_sed_md_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sed",
                oss_repo=repo,
                oss_files=["md-to-html.sed"],
                clean_workspace_files={"md-to-html.sed": md_sed, "test_md.sh": test_sh},
                bug_file="md-to-html.sed",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_md.sh"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_sed_aoc(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "seshoumara/Advent-of-Code-GNU-sed"
    day01_sed = read_repo_file("sed", repo, "2023/day_01.sed")

    inputs = [
        ("sample_4", "1abc2\npqr3stu8vwx\na1b2c3d4e5f\ntreb7uchet\n"),
        ("single_digits", "a5b\nx9y\nzz3\n2q\n"),
        ("multi_digits", "9abc1def8\n4xyz7\n6mno2pqr5\n33\n"),
        ("mixed_6lines", "ab2cd4ef\n7gh\nij8kl1mn9\nop5qr0st\n11\nuv6wx3yz\n"),
    ]
    for iname, txt in inputs:
        tid = f"w32b_sed_aoc_exec_{iname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, txt=txt: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sed",
                oss_repo=repo,
                oss_files=["2023/day_01.sed"],
                workspace_files={"day_01.sed": day01_sed, "input.txt": txt},
                initial_input_files=["input.txt"],
                run_config={"runner": "sed", "entry": "day_01.sed", "flags": ["-E"], "args": ["input.txt"]},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "calibration_sum": int(r["stdout"].strip().splitlines()[-1]),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"calibration_sum"` (int, the final total printed '
                    'on the last line by `day_01.sed`).'
                ),
                include_dsl_manual=True,
                transition_steps=txt.count("\n"),
            ),
        )

    bugs = [
        (
            "single_digit_not_doubled",
            ":calibration_sum_numeric\n    #remove letters\n    s:[^0-9]::g\n    #single digit edge-case: duplicate it to get the value\n    s:^.$:&&:",
            ":calibration_sum_numeric\n    #remove letters\n    s:[^0-9]::g\n    #single digit edge-case: duplicate it to get the value\n    s:^.$:&0:",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf 'treb7uchet\\nabc5def\\n' | sed -E -f day_01.sed | tail -n 1)
[[ "$out" == "132" ]] || { echo "expected 132 (77+55), got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "strip_non_digits_broken",
            "    s:[^0-9]::g",
            "    s:[^0-8]::g",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf 'a9b9c\\nx1y9z\\n' | sed -E -f day_01.sed | tail -n 1)
[[ "$out" == "118" ]] || { echo "expected 118 (99+19), got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32b_sed_aoc_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sed",
                oss_repo=repo,
                oss_files=["2023/day_01.sed"],
                clean_workspace_files={"day_01.sed": day01_sed, "test_aoc.sh": test_sh},
                bug_file="day_01.sed",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_aoc.sh"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_sed_framework_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "Ygrex/sedframework"
    ser_sed = read_repo_file("sed", repo, "serializer.sed")

    cases = [
        (
            "push_get_roundtrip",
            r'''b serializer_push
:after_push
s/^.*$/RESTORED:/
b serializer_get
:after_get
p
Q
:trampoline
  x
  /STEP1/ { s/STEP1/STEP2/; x; b after_get; }
  s/^/STEP1\n/
  x
  b after_push
:err
  p
  Q1
''',
            "ALPHA_SNAP\n",
        ),
        (
            "push_forget_second",
            r'''b serializer_push
:after_push1
s/^/v2_/
b serializer_push
:after_push2
b serializer_forget
:after_forget
s/^.*$/ORIG=/
b serializer_get
:after_get
p
Q
:trampoline
  x
  /STEP3/ { s/STEP3/STEP4/; x; b after_get; }
  /STEP2/ { s/STEP2/STEP3/; x; b after_forget; }
  /STEP1/ { s/STEP1/STEP2/; x; b after_push2; }
  s/^/STEP1\n/
  x
  b after_push1
:err
  p
  Q1
''',
            "ITEM42\n",
        ),
    ]
    for cname, main_sed, inp_txt in cases:
        tid = f"w32b_sed_fw_eval_{cname}"
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, main_sed=main_sed, inp_txt=inp_txt: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="sed",
                oss_repo=repo,
                oss_files=["serializer.sed"],
                workspace_files={
                    "main.sed": main_sed,
                    "serializer.sed": ser_sed,
                    "input.txt": inp_txt,
                },
                initial_input_files=["input.txt"],
                run_config={
                    "runner": "sed",
                    "entry": "main.sed",
                    "flags": ["-En", "-f", "serializer.sed"],
                    "args": ["input.txt"],
                    "display_cmd": "sed -En -f main.sed -f serializer.sed input.txt",
                },
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "result": r["stdout"].strip(),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"result"` (str, final pattern space printed after '
                    'running `serializer_push`/`serializer_get`/`serializer_forget` in `serializer.sed`).'
                ),
                include_dsl_manual=True,
                transition_steps=12,
            ),
        )

    tid = "w32b_sed_fw_eval_bug_push_tag"
    main_bug = r'''b serializer_push
:after_push
s/^.*$/RES:/
b serializer_get
:after_get
p
Q
:trampoline
  x
  /STEP1/ { s/STEP1/STEP2/; x; b after_get; }
  s/^/STEP1\n/
  x
  b after_push
:err
  p
  Q1
'''
    test_sh = '''#!/usr/bin/env bash
set -euo pipefail
out=$(printf 'HELLO\\n' | sed -En -f main.sed -f serializer.sed)
[[ "$out" == "RES:HELLO" ]] || { echo "expected RES:HELLO, got: $out" >&2; exit 1; }
echo "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="sed",
            oss_repo=repo,
            oss_files=["serializer.sed"],
            clean_workspace_files={
                "main.sed": main_bug,
                "serializer.sed": ser_sed,
                "test_ser.sh": test_sh,
            },
            bug_file="serializer.sed",
            bug_old=":serializer_push\n\ts/\\n/\\x01/g\n\ts/^/serializer:/\n\tH\n\ts/^serializer://",
            bug_new=":serializer_push\n\ts/\\n/\\x01/g\n\ts/^/wrongtag:/\n\tH\n\ts/^wrongtag://",
            run_config={"runner": "bash", "entry": "test_ser.sh"},
            include_dsl_manual=True,
            transition_steps=10,
        ),
    )


# ===========================================================================
# 4. SQLITE (Train: netfri25/aoc16, sqlite_basics | Eval: beauremus/aoc-2024)
# ===========================================================================

def _build_sqlite_aoc16(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "netfri25/aoc16"
    d1_sql = read_repo_file("sqlite", repo, "day01/solve.sql")
    d3_sql = read_repo_file("sqlite", repo, "day03/solve.sql")

    cases = [
        ("day01_walk_a", "day01/solve.sql", d1_sql, "R2, L3\n"),
        ("day01_walk_b", "day01/solve.sql", d1_sql, "R5, L5, R5, R3, L2, L4, R1\n"),
        ("day03_tri_a", "day03/solve.sql", d3_sql, "    5   10   25\n    3    4    5\n   10   12   15\n    7    7   14\n    8   15   17\n   20   21   29\n"),
        ("day03_tri_b", "day03/solve.sql", d3_sql, "   10   10   10\n    2    3    6\n    6    8   10\n    1    2    3\n    9   12   15\n    5   12   13\n"),
    ]
    for cname, src_path, sql_txt, inp_txt in cases:
        tid = f"w32b_sql_aoc16_exec_{cname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, src_path=src_path, sql_txt=sql_txt, inp_txt=inp_txt: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=[src_path],
                workspace_files={"solve.sql": sql_txt, "input": inp_txt},
                initial_input_files=["input"],
                run_config={"runner": "sqlite", "entry": "solve.sql", "db_file": ":memory:"},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "answers": [int(x) for x in r["stdout"].split() if x.lstrip("-").isdigit()],
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"answers"` (list of integer query results printed by `solve.sql`).'
                ),
                include_dsl_manual=True,
                transition_steps=15,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "day01_rot_left",
            "day01/solve.sql",
            d1_sql,
            "        WHEN 'L' THEN 3",
            "        WHEN 'L' THEN 1",
            "R2, L3, R2\n",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(sqlite3 -bail :memory: < solve.sql | head -n 1 | tr -d '[:space:]')
[[ "$out" == "7" ]] || { echo "expected part1=7 for R2,L3,R2, got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "day03_triangle_ineq",
            "day03/solve.sql",
            d3_sql,
            "    GROUP BY\n        row\n    HAVING\n        SUM(value) - MAX(value) > MAX(value)",
            "    GROUP BY\n        row\n    HAVING\n        SUM(value) - MAX(value) >= MAX(value)",
            "    3    4    5\n    5   10   15\n    6    8   10\n",
            '''#!/usr/bin/env bash
set -euo pipefail
out=$(sqlite3 -bail :memory: < solve.sql | head -n 1 | tr -d '[:space:]')
[[ "$out" == "2" ]] || { echo "expected 2 valid triangles (5,10,15 is degenerate), got $out" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, src_path, sql_txt, old_s, new_s, inp_txt, test_sh in bugs:
        tid = f"w32b_sql_aoc16_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, src_path=src_path, sql_txt=sql_txt, old_s=old_s, new_s=new_s, inp_txt=inp_txt, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=[src_path],
                clean_workspace_files={"solve.sql": sql_txt, "input": inp_txt, "test_sql.sh": test_sh},
                initial_input_files=["input"],
                bug_file="solve.sql",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_sql.sh"},
                include_dsl_manual=True,
                transition_steps=10,
                has_sqlite_db=True,
            ),
        )


def _build_sqlite_basics(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "miguelestradam3/sqlite_basics"
    queries_sql = read_repo_file("sqlite", repo, "analytical_sql_queries.sql")

    ddl = '''CREATE TABLE Stock (StockID INTEGER PRIMARY KEY, Make TEXT, Model TEXT, CostPrice INTEGER, SpareParts INTEGER, LaborCost INTEGER);
CREATE TABLE Clients (ClientID INTEGER PRIMARY KEY, ClientName TEXT, Region TEXT, CountryID INTEGER);
CREATE TABLE Countries (CountryID INTEGER PRIMARY KEY, CountryName TEXT);
CREATE TABLE Invoices (InvoiceID INTEGER PRIMARY KEY, ClientID INTEGER, InvoiceDate TEXT);
CREATE TABLE InvoiceLines (InvoiceLineID INTEGER PRIMARY KEY, InvoiceID INTEGER, StockID INTEGER, SalePrice INTEGER);
'''
    # Extract Query 1 from verbatim analytical_sql_queries.sql cleanly at runtime via sqlite3!
    for cname, rows_sql in [
        (
            "fleet_a",
            "INSERT INTO Stock VALUES (1,'Aston','DB9',40000,2000,1500),(2,'Aston','DB9',42000,1500,1500),(3,'Jaguar','XF',25000,1000,1000);\n"
            "INSERT INTO InvoiceLines VALUES (1,1,1,52000),(2,2,2,54000),(3,3,3,35000);\n",
        ),
        (
            "fleet_b",
            "INSERT INTO Stock VALUES (1,'Bentley','GT',80000,3000,2000),(2,'Rolls','Ghost',95000,4000,3000),(3,'Rolls','Ghost',90000,2000,3000);\n"
            "INSERT INTO InvoiceLines VALUES (1,1,1,98000),(2,2,2,120000),(3,3,3,115000);\n",
        ),
        (
            "fleet_c",
            "INSERT INTO Stock VALUES (1,'TVR','Tuscan',30000,1500,1000),(2,'TVR','Tuscan',31000,1000,1000),(3,'Lotus','Elise',22000,800,700),(4,'Lotus','Elise',23000,900,800);\n"
            "INSERT INTO InvoiceLines VALUES (1,1,1,41000),(2,2,2,42000),(3,3,3,30000),(4,4,4,31500);\n",
        ),
        (
            "fleet_d",
            "INSERT INTO Stock VALUES (1,'MG','TF',12000,500,500),(2,'Triumph','TR6',18000,1200,800),(3,'MG','TF',12500,600,400);\n"
            "INSERT INTO InvoiceLines VALUES (1,1,1,16500),(2,2,2,24000),(3,3,3,17000);\n",
        ),
    ]:
        tid = f"w32b_sql_basics_exec_{cname}"
        driver = f'''import json, sqlite3
from pathlib import Path
conn = sqlite3.connect("cars.db")
conn.executescript(Path("seed.sql").read_text(encoding="utf-8"))
q_all = Path("analytical_sql_queries.sql").read_text(encoding="utf-8")
q1 = q_all.split(";")[0].strip() + ";"
rows = conn.execute(q1).fetchall()
out = {{
    "models": len(rows),
    "top_make": rows[0][0],
    "top_model": rows[0][1],
    "top_units": int(rows[0][2]),
    "top_revenue": int(rows[0][3]),
    "top_profit": int(rows[0][5]),
    "top_margin_pct": float(rows[0][6]),
}}
print(json.dumps(out, separators=(",", ":")))
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, rows_sql=rows_sql, driver=driver: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["analytical_sql_queries.sql"],
                workspace_files={
                    "analytical_sql_queries.sql": queries_sql,
                    "seed.sql": ddl + rows_sql,
                    "run_q1.py": driver,
                },
                initial_input_files=["seed.sql"],
                run_config={"runner": "python", "entry": "run_q1.py"},
                schema_description=(
                    'JSON object with keys: `"models"` (int), `"top_make"` (str), `"top_model"` (str), '
                    '`"top_units"` (int), `"top_revenue"` (int), `"top_profit"` (int), `"top_margin_pct"` (number).'
                ),
                include_dsl_manual=True,
                transition_steps=12,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "profit_missing_labor",
            "SUM(il.SalePrice - (s.CostPrice + s.SpareParts + s.LaborCost)) AS TotalProfit,",
            "SUM(il.SalePrice - (s.CostPrice + s.SpareParts)) AS TotalProfit,",
            '''import sqlite3
from pathlib import Path
conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE Stock (StockID INTEGER PRIMARY KEY, Make TEXT, Model TEXT, CostPrice INTEGER, SpareParts INTEGER, LaborCost INTEGER);
CREATE TABLE InvoiceLines (InvoiceLineID INTEGER PRIMARY KEY, InvoiceID INTEGER, StockID INTEGER, SalePrice INTEGER);
INSERT INTO Stock VALUES (1,'Aston','DB9',40000,2000,3000);
INSERT INTO InvoiceLines VALUES (1,1,1,55000);
""")
q1 = Path("analytical_sql_queries.sql").read_text().split(";")[0].strip() + ";"
row = conn.execute(q1).fetchone()
assert row[5] == 10000, f"expected profit 10000, got {row[5]}"
print("WAVE32_PASS")
''',
        ),
        (
            "order_profit_asc",
            "GROUP BY s.Make, s.Model\nORDER BY TotalProfit DESC;",
            "GROUP BY s.Make, s.Model\nORDER BY TotalProfit ASC;",
            '''import sqlite3
from pathlib import Path
conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE Stock (StockID INTEGER PRIMARY KEY, Make TEXT, Model TEXT, CostPrice INTEGER, SpareParts INTEGER, LaborCost INTEGER);
CREATE TABLE InvoiceLines (InvoiceLineID INTEGER PRIMARY KEY, InvoiceID INTEGER, StockID INTEGER, SalePrice INTEGER);
INSERT INTO Stock VALUES (1,'Aston','DB9',40000,2000,3000),(2,'MG','TF',10000,500,500);
INSERT INTO InvoiceLines VALUES (1,1,1,60000),(2,2,2,13000);
""")
q1 = Path("analytical_sql_queries.sql").read_text().split(";")[0].strip() + ";"
rows = conn.execute(q1).fetchall()
assert rows[0][0] == "Aston", f"expected Aston first, got {rows[0][0]}"
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_py in bugs:
        tid = f"w32b_sql_basics_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_py=test_py: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["analytical_sql_queries.sql"],
                clean_workspace_files={"analytical_sql_queries.sql": queries_sql, "test_q1.py": test_py},
                bug_file="analytical_sql_queries.sql",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "python", "entry": "test_q1.py"},
                include_dsl_manual=True,
                transition_steps=10,
                has_sqlite_db=True,
            ),
        )


def _build_sqlite_aoc24_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "beauremus/aoc-2024"
    solve_sql = read_repo_file("sqlite", repo, "day01/solve.sql")

    for cname, pairs in [
        ("sample_pairs", ["3   4", "4   3", "2   5", "1   3", "3   9", "3   3"]),
        ("larger_pairs", ["15   20", "8   12", "42   30", "19   25", "7   10", "33   40", "12   18", "29   22"]),
    ]:
        tid = f"w32b_sql_aoc24_eval_{cname}"
        seed = "CREATE TABLE input (value TEXT);\n" + "\n".join(
            f"INSERT INTO input VALUES ('{p}');" for p in pairs
        ) + "\n.mode json\n"
        full_sql = seed + solve_sql
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, full_sql=full_sql, seed=seed: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["day01/solve.sql"],
                workspace_files={"seed.sql": seed, "solve.sql": solve_sql, "run.sql": ".read seed.sql\n.read solve.sql\n"},
                initial_input_files=["seed.sql"],
                run_config={"runner": "sqlite", "entry": "run.sql", "db_file": ":memory:"},
                expected_builder=lambda r: {
                    "exit_code": r["returncode"],
                    "solution": int(json.loads(r["stdout"].strip())[0]["solution"]),
                },
                schema_description=(
                    'JSON object with keys: `"exit_code"` (int), `"solution"` (int, sum of absolute differences of sorted paired columns).'
                ),
                include_dsl_manual=True,
                transition_steps=len(pairs),
                has_sqlite_db=True,
            ),
        )

    tid = "w32b_sql_aoc24_eval_bug_abs"
    test_sh = '''#!/usr/bin/env bash
set -euo pipefail
out=$(sqlite3 -bail :memory: <<'EOF'
CREATE TABLE input (value TEXT);
INSERT INTO input VALUES ('10   3'),('2   9'),('7   1');
.mode list
.separator |
.read solve.sql
EOF
)
sol=$(echo "$out" | cut -d'|' -f1)
[[ "$sol" == "6" ]] || { echo "expected 6 (|2-1|+|7-3|+|10-9|), got $sol" >&2; exit 1; }
echo "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="sqlite",
            oss_repo=repo,
            oss_files=["day01/solve.sql"],
            clean_workspace_files={"solve.sql": solve_sql, "test_aoc24.sh": test_sh},
            bug_file="solve.sql",
            bug_old="ABS(sorted_col2.col2 - sorted_col1.col1) AS difference",
            bug_new="(sorted_col2.col2 - sorted_col1.col1) AS difference",
            run_config={"runner": "bash", "entry": "test_aoc24.sh"},
            include_dsl_manual=True,
            transition_steps=10,
            has_sqlite_db=True,
        ),
    )


# ===========================================================================
# 5. TCL (Train: tcl-simple-templater, DictTransform | Eval: getopt.tcl)
# ===========================================================================

def _build_tcl_simple_templater(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "cyrilthomas/tcl-simple-templater"
    filters_tcl = read_repo_file("tcl", repo, "helper_filters.tcl")

    cases = [
        ("render_nav", '{"alpha","beta","gamma"}', "Home", "Active"),
        ("render_tags", '{"tcl","sqlite","jq","awk"}', "DSL", "Spec"),
        ("render_steps", '{"init","parse","eval","verify"}', "Pipeline", "OK"),
        ("render_roles", '{"reader","writer","admin"}', "ACL", "Strict"),
    ]
    for cname, items_lit, title, badge in cases:
        tid = f"w32b_tcl_tpl_exec_{cname}"
        items_tcl = items_lit.replace('"', "").replace(",", " ").strip("{}")
        driver = f'''source helper_filters.tcl
set items [list {items_tcl}]
set b [::SimpleTemplater::helper::html::bold "{title}"]
set i [::SimpleTemplater::helper::html::italic "{badge}"]
set s [::SimpleTemplater::helper::html::strong "{title}:{badge}"]
set u [::SimpleTemplater::helper::html::ulist $items]
set fmt "{{\\"bold\\":\\"%s\\",\\"italic\\":\\"%s\\",\\"strong\\":\\"%s\\",\\"ulist\\":\\"%s\\",\\"item_count\\":%d}}"
puts [format $fmt $b $i $s $u [llength $items]]
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["helper_filters.tcl"],
                workspace_files={"helper_filters.tcl": filters_tcl, "run_filters.tcl": driver},
                run_config={"runner": "tcl", "entry": "run_filters.tcl"},
                schema_description=(
                    'JSON object with keys: `"bold"` (str), `"italic"` (str), `"strong"` (str), '
                    '`"ulist"` (str), `"item_count"` (int).'
                ),
                include_dsl_manual=True,
                transition_steps=8,
            ),
        )

    bugs = [
        (
            "ulist_wrong_tag",
            'lappend result "<li>$element</li>"',
            'lappend result "<p>$element</p>"',
            '''source helper_filters.tcl
set got [::SimpleTemplater::helper::html::ulist {a b c}]
if {$got ne "<ul><li>a</li><li>b</li><li>c</li></ul>"} { puts stderr "got $got"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
        (
            "strong_wrong_tag",
            'return "<strong>$context</strong>"',
            'return "<em>$context</em>"',
            '''source helper_filters.tcl
set got [::SimpleTemplater::helper::html::strong "Alert"]
if {$got ne "<strong>Alert</strong>"} { puts stderr "got $got"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_tcl in bugs:
        tid = f"w32b_tcl_tpl_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_tcl=test_tcl: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["helper_filters.tcl"],
                clean_workspace_files={"helper_filters.tcl": filters_tcl, "test_filters.tcl": test_tcl},
                bug_file="helper_filters.tcl",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "tcl", "entry": "test_filters.tcl"},
                include_dsl_manual=True,
                transition_steps=6,
            ),
        )


def _build_tcl_dicttransform(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "ch32n/DictTransform"
    dt_tcl = read_repo_file("tcl", repo, "dicttransform.tcl")

    cases = [
        ("user_map_1", "alice", "admin", "42"),
        ("user_map_2", "bob", "editor", "105"),
        ("user_map_3", "carol", "viewer", "7"),
        ("user_map_4", "dave", "admin", "999"),
    ]
    for cname, uname, role, score in cases:
        tid = f"w32b_tcl_dt_exec_{cname}"
        driver = f'''source dicttransform.tcl
array set api {{
    normalize {{
        get {{
            {{user name -> alias username}}
            {{user role -> alias level map {{admin 3 editor 2 viewer 1}} include 1 default 0}}
            {{metrics score -> alias pts}}
            {{metrics missing_field -> alias fallback include 1 default "none"}}
        }}
    }}
}}
::dicttr::create_interface api
set src [dict create user [dict create name "{uname}" role "{role}"] metrics [dict create score {score}]]
set res [::api::normalize $src]
set fmt "{{\\"username\\":\\"%s\\",\\"level\\":%d,\\"pts\\":%d,\\"fallback\\":\\"%s\\"}}"
puts [format $fmt [dict get $res username] [dict get $res level] [dict get $res pts] [dict get $res fallback]]
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["dicttransform.tcl"],
                workspace_files={"dicttransform.tcl": dt_tcl, "run_dt.tcl": driver},
                run_config={"runner": "tcl", "entry": "run_dt.tcl"},
                schema_description=(
                    'JSON object with keys: `"username"` (str), `"level"` (int), `"pts"` (int), `"fallback"` (str).'
                ),
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )

    bugs = [
        (
            "default_ignored",
            "\t\t} elseif {$include && $has_default} {\n\t\t\tset Value $default",
            "\t\t} elseif {$include && !$has_default} {\n\t\t\tset Value $default",
            '''source dicttransform.tcl
array set mytr {
    p {
        get {
            {a missing -> alias val include 1 default "fallback_ok"}
        }
    }
}
::dicttr::create_interface mytr
set r [::mytr::p [dict create a [dict create b "x"]]]
if {[dict get $r val] ne "fallback_ok"} { puts stderr "got [dict get $r val]"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
        (
            "map_skipped",
            "\t\tif {[llength $map]} {\n\t\t\tset Value [string map -nocase $map $Value]",
            "\t\tif {![llength $map]} {\n\t\t\tset Value [string map -nocase $map $Value]",
            '''source dicttransform.tcl
array set mytr {
    p {
        get {
            {k -> alias out map {yes 1 no 0}}
        }
    }
}
::dicttr::create_interface mytr
set r [::mytr::p [dict create k yes]]
if {[dict get $r out] ne "1"} { puts stderr "got [dict get $r out]"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
    ]
    # Note: we'll verify exact snippets in dicttransform.tcl cleanly via a quick test!
    for bname, old_s, new_s, test_tcl in bugs:
        tid = f"w32b_tcl_dt_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_tcl=test_tcl: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["dicttransform.tcl"],
                clean_workspace_files={"dicttransform.tcl": dt_tcl, "test_dt.tcl": test_tcl},
                bug_file="dicttransform.tcl",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "tcl", "entry": "test_dt.tcl"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_tcl_getopt_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "lego12239/getopt.tcl"
    getopt_tcl = read_repo_file("tcl", repo, "getopt.tcl")

    for cname, argv_lit in [
        ("bundled_flags", "-abc arg1 -d val2 -v rest1 rest2"),
        ("double_dash_stop", "-a -b target -- -c not_flag final"),
    ]:
        tid = f"w32b_tcl_getopt_eval_{cname}"
        driver = f'''source getopt.tcl
set argv [list {argv_lit}]
set flags {{}}
set kv {{}}
getopt::for {{oname oval with_val}} argv {{
    set with_val 0
    switch $oname {{
        -b -
        -d {{
            lappend kv "$oname=$oval"
            set with_val 1
        }}
        default {{
            lappend flags $oname
        }}
    }}
}}
set fstr [join $flags ","]
set kstr [join $kv ","]
set rstr [join $argv ","]
set fmt "{{\\"flags\\":\\"%s\\",\\"kv\\":\\"%s\\",\\"rest\\":\\"%s\\",\\"rest_count\\":%d}}"
puts [format $fmt $fstr $kstr $rstr [llength $argv]]
'''
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["getopt.tcl"],
                workspace_files={"getopt.tcl": getopt_tcl, "run_getopt.tcl": driver},
                run_config={"runner": "tcl", "entry": "run_getopt.tcl"},
                schema_description=(
                    'JSON object with keys: `"flags"` (comma-joined string), `"kv"` (comma-joined string), '
                    '`"rest"` (comma-joined remaining positional args), `"rest_count"` (int).'
                ),
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )

    tid = "w32b_tcl_getopt_eval_bug_ddash"
    test_tcl = '''source getopt.tcl
set argv [list -a -- -b pos1]
set seen {}
getopt::for {oname oval with_val} argv {
    set with_val 0
    lappend seen $oname
}
if {$seen ne "-a" || $argv ne "-b pos1"} {
    puts stderr "seen=$seen argv=$argv"
    exit 1
}
puts "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="tcl",
            oss_repo=repo,
            oss_files=["getopt.tcl"],
            clean_workspace_files={"getopt.tcl": getopt_tcl, "test_getopt.tcl": test_tcl},
            bug_file="getopt.tcl",
            bug_old="\t\t\tswitch -glob $arg {\n\t\t\t-- {",
            bug_new="\t\t\tswitch -glob $arg {\n\t\t\t--- {",
            run_config={"runner": "tcl", "entry": "test_getopt.tcl"},
            include_dsl_manual=True,
            transition_steps=8,
        ),
    )


# ===========================================================================
# 6. LUA (Train: rxi/flux, rxi/coil | Eval: rxi/classic)
# ===========================================================================

def _build_lua_flux(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "rxi/flux"
    flux_lua = read_repo_file("lua", repo, "flux.lua")

    cases = [
        ("linear_ease", "linear", 4, 0.25),
        ("quadout_ease", "quadout", 5, 0.2),
        ("cubicin_ease", "cubicin", 4, 0.25),
        ("quadinout_ease", "quadinout", 8, 0.125),
    ]
    for cname, ease, steps, dt in cases:
        tid = f"w32b_lua_flux_exec_{cname}"
        driver = f'''local flux = require("flux")
local grp = flux.group()
local obj = {{ x = 0, y = 100 }}
local done = false
grp:to(obj, 1.0, {{ x = 200, y = 0 }}):ease("{ease}"):oncomplete(function() done = true end)
local mid_x, mid_y = 0, 0
for s = 1, {steps} do
  grp:update({dt})
  if s == math.floor({steps} / 2) then
    mid_x = math.floor(obj.x * 100 + 0.5) / 100
    mid_y = math.floor(obj.y * 100 + 0.5) / 100
  end
end
local fx = math.floor(obj.x * 100 + 0.5) / 100
local fy = math.floor(obj.y * 100 + 0.5) / 100
print(string.format(
  '{{"ease":"%s","mid_x":%.2f,"mid_y":%.2f,"final_x":%.2f,"final_y":%.2f,"completed":%s,"active_tweens":%d}}',
  "{ease}", mid_x, mid_y, fx, fy, done and "true" or "false", #grp
))
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, steps=steps: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["flux.lua"],
                workspace_files={"flux.lua": flux_lua, "run_flux.lua": driver},
                run_config={"runner": "lua", "entry": "run_flux.lua"},
                schema_description=(
                    'JSON object with keys: `"ease"` (str), `"mid_x"` (number), `"mid_y"` (number), '
                    '`"final_x"` (number), `"final_y"` (number), `"completed"` (bool), `"active_tweens"` (int).'
                ),
                include_dsl_manual=True,
                transition_steps=steps,
                float_tol=1e-2,
            ),
        )

    bugs = [
        (
            "quad_ease_wrong",
            '  quad    = "p * p",',
            '  quad    = "p * p * p",',
            '''local flux = require("flux")
local grp = flux.group()
local obj = { x = 0 }
grp:to(obj, 1.0, { x = 100 }):ease("quadin")
grp:update(0.5)
assert(math.abs(obj.x - 25.0) < 1e-6, "expected 25.0, got " .. obj.x)
print("WAVE32_PASS")
''',
        ),
        (
            "linear_ease_wrong",
            "flux.easing = { linear = function(p) return p end }",
            "flux.easing = { linear = function(p) return p * p end }",
            '''local flux = require("flux")
local grp = flux.group()
local obj = { x = 0 }
grp:to(obj, 1.0, { x = 100 }):ease("linear")
grp:update(0.5)
assert(math.abs(obj.x - 50.0) < 1e-6, "expected 50.0, got " .. obj.x)
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_lua in bugs:
        tid = f"w32b_lua_flux_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_lua=test_lua: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["flux.lua"],
                clean_workspace_files={"flux.lua": flux_lua, "test_flux.lua": test_lua},
                bug_file="flux.lua",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "lua", "entry": "test_flux.lua"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_lua_coil(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "rxi/coil"
    coil_lua = read_repo_file("lua", repo, "coil.lua")

    cases = [
        ("coro_wait_10", 10, 2, 3),
        ("coro_wait_15", 15, 3, 4),
        ("coro_wait_20", 20, 4, 5),
        ("coro_wait_25", 25, 2, 6),
    ]
    for cname, n_ticks, w1, w2 in cases:
        tid = f"w32b_lua_coil_exec_{cname}"
        driver = f'''local coil = require("coil")
local grp = coil.group()
local log = {{}}
local cb = coil.callback()
grp:add(function()
  log[#log + 1] = "A1"
  coil.wait({w1})
  log[#log + 1] = "A2"
  coil.wait({w2})
  log[#log + 1] = "A3"
  cb("done")
end)
grp:add(function()
  log[#log + 1] = "B1"
  local msg = coil.wait(cb)
  log[#log + 1] = "B2:" .. tostring(msg)
end)
for t = 1, {n_ticks} do
  grp:update(1)
end
print(string.format(
  '{{"ticks":%d,"events":"%s","event_count":%d,"remaining_tasks":%d}}',
  {n_ticks}, table.concat(log, ","), #log, #grp
))
'''
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, n_ticks=n_ticks: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["coil.lua"],
                workspace_files={"coil.lua": coil_lua, "run_coil.lua": driver},
                run_config={"runner": "lua", "entry": "run_coil.lua"},
                schema_description=(
                    'JSON object with keys: `"ticks"` (int), `"events"` (comma-joined execution trace), '
                    '`"event_count"` (int), `"remaining_tasks"` (int).'
                ),
                include_dsl_manual=True,
                transition_steps=n_ticks,
            ),
        )

    bugs = [
        (
            "pause_not_incrementing",
            "function task:pause()\n  self.pausecount = self.pausecount + 1\nend",
            "function task:pause()\n  self.pausecount = self.pausecount\nend",
            '''local coil = require("coil")
local grp = coil.group()
local n = 0
local t = grp:add(function()
  for i = 1, 5 do n = n + 1; coil.wait(1) end
end)
t:pause()
grp:update(1); grp:update(1)
assert(n == 0, "paused task should not run, n=" .. n)
t:resume()
grp:update(1)
assert(n == 1, "resumed task should advance, n=" .. n)
print("WAVE32_PASS")
''',
        ),
        (
            "wait_countdown_wrong_sign",
            "        task.wait = task.wait - dt",
            "        task.wait = task.wait + dt",
            '''local coil = require("coil")
local grp = coil.group()
local reached = false
grp:add(function()
  coil.wait(3)
  reached = true
end)
for i = 1, 5 do grp:update(1) end
assert(reached, "coroutine never resumed after wait(3)")
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_lua in bugs:
        tid = f"w32b_lua_coil_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_lua=test_lua: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["coil.lua"],
                clean_workspace_files={"coil.lua": coil_lua, "test_coil.lua": test_lua},
                bug_file="coil.lua",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "lua", "entry": "test_coil.lua"},
                include_dsl_manual=True,
                transition_steps=10,
            ),
        )


def _build_lua_classic_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "rxi/classic"
    classic_lua = read_repo_file("lua", repo, "classic.lua")

    for cname, w, h in [("rect_chain_a", 6, 4), ("rect_chain_b", 9, 5)]:
        tid = f"w32b_lua_classic_eval_{cname}"
        driver = f'''local Object = require("classic")
local Shape = Object:extend()
function Shape:new(x, y) self.x = x; self.y = y end
function Shape:__tostring() return "Shape" end

local Printable = Object:extend()
function Printable:label() return string.format("%s@%d,%d", tostring(self), self.x, self.y) end

local Rect = Shape:extend()
Rect:implement(Printable)
function Rect:new(x, y, w, h)
  Rect.super.new(self, x, y)
  self.w = w; self.h = h
end
function Rect:area() return self.w * self.h end

local r = Rect(2, 3, {w}, {h})
print(string.format(
  '{{"is_rect":%s,"is_shape":%s,"is_object":%s,"is_printable":%s,"area":%d,"label":"%s"}}',
  r:is(Rect) and "true" or "false",
  r:is(Shape) and "true" or "false",
  r:is(Object) and "true" or "false",
  r:is(Printable) and "true" or "false",
  r:area(),
  r:label()
))
'''
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["classic.lua"],
                workspace_files={"classic.lua": classic_lua, "run_classic.lua": driver},
                run_config={"runner": "lua", "entry": "run_classic.lua"},
                schema_description=(
                    'JSON object with keys: `"is_rect"` (bool), `"is_shape"` (bool), `"is_object"` (bool), '
                    '`"is_printable"` (bool), `"area"` (int), `"label"` (str).'
                ),
                include_dsl_manual=True,
                transition_steps=8,
            ),
        )

    tid = "w32b_lua_classic_eval_bug_is_chain"
    test_lua = '''local Object = require("classic")
local A = Object:extend()
local B = A:extend()
local b = B()
assert(b:is(B) == true, "b:is(B)")
assert(b:is(A) == true, "b:is(A)")
assert(b:is(Object) == true, "b:is(Object)")
print("WAVE32_PASS")
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="lua",
            oss_repo=repo,
            oss_files=["classic.lua"],
            clean_workspace_files={"classic.lua": classic_lua, "test_classic.lua": test_lua},
            bug_file="classic.lua",
            bug_old="  while mt do\n    if mt == T then\n      return true\n    end\n    mt = getmetatable(mt)\n  end",
            bug_new="  if mt == T then\n    return true\n  end",
            run_config={"runner": "lua", "entry": "test_classic.lua"},
            include_dsl_manual=True,
            transition_steps=6,
        ),
    )


# ===========================================================================
# 7. MAKE (Train: makefile-example, makext | Eval: easy-makefile)
# ===========================================================================

def _build_make_example(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "remonbonbon/makefile-example"
    mk_src = read_repo_file("make", repo, "Makefile")

    cases = [
        ("two_mods", ["src/main.cpp", "src/mod/mod.cpp"], ["include/main.h", "include/mod/mod.h"], []),
        ("three_mods", ["src/main.cpp", "src/a.cpp", "src/b.cpp"], ["include/a.h"], ["TARGET=engine"]),
        ("custom_flags", ["src/main.cpp", "src/net/sock.cpp"], ["include/net.h"], ["TARGET=netd", "LDFLAGS=-lm -lpthread"]),
        ("four_mods", ["src/a.cpp", "src/b.cpp", "src/c.cpp", "src/d.cpp"], ["include/x.h", "include/y.h"], ["TARGET=cli"]),
    ]
    for cname, srcs, heads, extra_args in cases:
        tid = f"w32b_make_ex_exec_{cname}"
        inspect_mk = (
            "include Makefile\n"
            ".PHONY: inspect\n"
            "inspect:\n"
            "\t@printf '{\"target\":\"%s\",\"objs\":\"%s\",\"obj_count\":%d,\"head_count\":%d,\"cxxflags\":\"%s\"}\\n' "
            "'$(TARGET)' '$(sort $(OBJS))' '$(words $(OBJS))' '$(words $(HEADS))' '$(strip $(CXXFLAGS))'\n"
        )
        ws = {"Makefile": mk_src, "inspect.mk": inspect_mk}
        init_files = []
        for f in srcs + heads:
            ws[f] = "// stub\n"
            init_files.append(f)
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, ws=ws, init_files=init_files, extra_args=extra_args: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="make",
                oss_repo=repo,
                oss_files=["Makefile"],
                workspace_files=ws,
                initial_input_files=init_files,
                run_config={"runner": "make", "entry": "inspect.mk", "args": ["inspect"] + extra_args},
                schema_description=(
                    'JSON object with keys: `"target"` (str), `"objs"` (sorted space-separated object paths), '
                    '`"obj_count"` (int), `"head_count"` (int), `"cxxflags"` (str).'
                ),
                include_dsl_manual=True,
                transition_steps=len(srcs) + len(heads),
            ),
        )

    bugs = [
        (
            "objs_bad_suffix",
            "OBJS = $(SRCS:.cpp=.o)",
            "OBJS = $(SRCS:.c=.o)",
            '''include Makefile
.PHONY: test
test:
\t@test "$(sort $(OBJS))" = "./src/a.o ./src/b.o" || { echo "bad OBJS: $(OBJS)" >&2; exit 1; }
\t@echo WAVE32_PASS
''',
        ),
        (
            "cxxflags_missing_includes",
            "CXXFLAGS = -O2 -Wall $(INCLUDES)",
            "CXXFLAGS = -O2 -Wall",
            '''include Makefile
.PHONY: test
test:
\t@echo "$(CXXFLAGS)" | grep -q -- "-I./include" || { echo "missing -I./include in $(CXXFLAGS)" >&2; exit 1; }
\t@echo WAVE32_PASS
''',
        ),
    ]
    for bname, old_s, new_s, test_mk in bugs:
        tid = f"w32b_make_ex_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_mk=test_mk: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="make",
                oss_repo=repo,
                oss_files=["Makefile"],
                clean_workspace_files={
                    "Makefile": mk_src,
                    "test.mk": test_mk,
                    "src/a.cpp": "// a\n",
                    "src/b.cpp": "// b\n",
                    "include/a.h": "// h\n",
                },
                initial_input_files=["src/a.cpp", "src/b.cpp", "include/a.h"],
                bug_file="Makefile",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "make", "entry": "test.mk", "args": ["test"]},
                include_dsl_manual=True,
                transition_steps=6,
            ),
        )


def _build_make_makext(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "mitjafelicijan/makext"
    makext_mk = read_repo_file("make", repo, "makext.mk")

    cases = [
        ("env_single", {"a.env": "APP_NAME=alpha\nAPP_PORT=8080\n"}, ["MEX_ENVIRONMENT=a.env"]),
        ("env_override", {"a.env": "APP_NAME=alpha\nAPP_PORT=8080\n", "b.env": "APP_PORT=9090\nAPP_MODE=prod\n"}, ["MEX_ENVIRONMENT=a.env,b.env"]),
        ("env_three", {"e1.env": "APP_NAME=svc\nAPP_PORT=7000\n", "e2.env": "APP_MODE=stage\n", "e3.env": "APP_PORT=7070\n"}, ["MEX_ENVIRONMENT=e1.env,e2.env,e3.env"]),
        ("env_defaults", {"base.env": "APP_NAME=worker\nAPP_PORT=5000\nAPP_MODE=dev\n"}, ["MEX_ENVIRONMENT=base.env", "APP_MODE=override"]),
    ]
    for cname, env_files, args in cases:
        tid = f"w32b_make_makext_exec_{cname}"
        driver_mk = (
            "APP_MODE ?= dev\n"
            "include makext.mk\n"
            ".PHONY: inspect\n"
            "inspect:\n"
            "\t@printf '{\"app\":\"%s\",\"port\":%s,\"mode\":\"%s\",\"os\":\"%s\",\"env_files\":\"%s\"}\\n' "
            "'$(APP_NAME)' '$(APP_PORT)' '$(APP_MODE)' '$(MEX_OS)' '$(strip $(TEMP_ENV_FILES))'\n"
        )
        ws = {"makext.mk": makext_mk, "driver.mk": driver_mk}
        ws.update(env_files)
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, ws=ws, env_files=env_files, args=args: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="make",
                oss_repo=repo,
                oss_files=["makext.mk"],
                workspace_files=ws,
                initial_input_files=sorted(env_files.keys()),
                run_config={"runner": "make", "entry": "driver.mk", "args": ["inspect"] + args},
                schema_description=(
                    'JSON object with keys: `"app"` (str), `"port"` (int), `"mode"` (str), `"os"` (str), '
                    '`"env_files"` (space-separated string of included env files).'
                ),
                include_dsl_manual=True,
                transition_steps=len(env_files) + 2,
            ),
        )

    bugs = [
        (
            "comma_split_broken",
            "TEMP_ENV_FILES=$(shell echo $(MEX_ENVIRONMENT) | tr ',' ' ')",
            "TEMP_ENV_FILES=$(shell echo $(MEX_ENVIRONMENT) | tr ';' ' ')",
            '''include makext.mk
.PHONY: test
test:
\t@test "$(A)" = "1" && test "$(B)" = "2" || { echo "A=$(A) B=$(B)" >&2; exit 1; }
\t@echo WAVE32_PASS
''',
        ),
        (
            "os_detect_broken",
            "MEX_OS := $(if $(filter Windows_NT,$(OS)),windows,$(if $(filter Linux,$(shell uname -s)),linux,$(if $(filter Darwin,$(shell uname -s)),macos,unknown)))",
            "MEX_OS := $(if $(filter Windows_NT,$(OS)),windows,$(if $(filter Linux,$(shell uname -s)),unknown,$(if $(filter Darwin,$(shell uname -s)),macos,unknown)))",
            '''include makext.mk
.PHONY: test
test:
\t@test "$(MEX_OS)" = "linux" || { echo "expected linux, got $(MEX_OS)" >&2; exit 1; }
\t@echo WAVE32_PASS
''',
        ),
    ]
    for bname, old_s, new_s, test_mk in bugs:
        tid = f"w32b_make_makext_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_mk=test_mk: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_B_NAME,
                language="make",
                oss_repo=repo,
                oss_files=["makext.mk"],
                clean_workspace_files={
                    "makext.mk": makext_mk,
                    "test.mk": test_mk,
                    "x.env": "A=1\n",
                    "y.env": "B=2\n",
                },
                initial_input_files=["x.env", "y.env"],
                bug_file="makext.mk",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "make", "entry": "test.mk", "args": ["test", "MEX_ENVIRONMENT=x.env,y.env"]},
                include_dsl_manual=True,
                transition_steps=6,
            ),
        )


def _build_make_easy_makefile_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "mortie/easy-makefile"
    mk_src = read_repo_file("make", repo, "Makefile")
    cfg_src = read_repo_file("make", repo, "example/config.mk")

    for cname, args in [
        ("release_x86", ["CC=gcc"]),
        ("debug_arm64", ["CC=gcc", "ARCH=arm64", "DEBUG=1"]),
    ]:
        tid = f"w32b_make_easy_eval_{cname}"
        inspect_mk = (
            "include Makefile\n"
            ".PHONY: inspect\n"
            "inspect:\n"
            "\t@printf '{\"target\":\"%s\",\"compiler\":\"%s\",\"ofiles\":\"%s\",\"flags\":\"%s\",\"link\":\"%s\"}\\n' "
            "'$(TARGET)' '$(COMPILER)' '$(sort $(OFILES))' '$(FLAGS)' '$(strip $(LINK))'\n"
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, inspect_mk=inspect_mk, args=args: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_B_NAME,
                language="make",
                oss_repo=repo,
                oss_files=["Makefile", "example/config.mk"],
                workspace_files={
                    "Makefile": mk_src,
                    "config.mk": cfg_src,
                    "inspect.mk": inspect_mk,
                    "src/main.c": "int main(){return 0;}\n",
                    "src/hello.c": "void hi(){}\n",
                },
                initial_input_files=["config.mk", "src/main.c", "src/hello.c"],
                run_config={"runner": "make", "entry": "inspect.mk", "args": ["inspect"] + args},
                schema_description=(
                    'JSON object with keys: `"target"` (str), `"compiler"` (str), `"ofiles"` (sorted space-separated '
                    'object file paths), `"flags"` (str), `"link"` (str).'
                ),
                include_dsl_manual=True,
                transition_steps=8,
            ),
        )

    tid = "w32b_make_easy_eval_bug_link_flag"
    test_mk = '''include Makefile
.PHONY: test
test:
\t@test "$(strip $(LINK))" = "-lm" || { echo "expected -lm, got $(LINK)" >&2; exit 1; }
\t@echo WAVE32_PASS
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_B_NAME,
            language="make",
            oss_repo=repo,
            oss_files=["Makefile", "example/config.mk"],
            clean_workspace_files={
                "Makefile": mk_src,
                "config.mk": cfg_src,
                "test.mk": test_mk,
                "src/main.c": "int main(){return 0;}\n",
            },
            initial_input_files=["config.mk", "src/main.c"],
            bug_file="Makefile",
            bug_old="LINK:=$(patsubst %,-l%,$(LINK))",
            bug_new="LINK:=$(patsubst %,-L%,$(LINK))",
            run_config={"runner": "make", "entry": "test.mk", "args": ["test", "CC=gcc"]},
            include_dsl_manual=True,
            transition_steps=6,
        ),
    )


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # 1. jq
    _build_jq_gol(train, errors)
    _build_jq_brainfuck(train, errors)
    _build_jq_searchkey_eval(ev, errors)

    # 2. awk
    _build_awk_icsp(train, errors)
    _build_awk_pta(train, errors)
    _build_awk_vm_eval(ev, errors)

    # 3. sed
    _build_sed_md_to_html(train, errors)
    _build_sed_aoc(train, errors)
    _build_sed_framework_eval(ev, errors)

    # 4. sqlite
    _build_sqlite_aoc16(train, errors)
    _build_sqlite_basics(train, errors)
    _build_sqlite_aoc24_eval(ev, errors)

    # 5. tcl
    _build_tcl_simple_templater(train, errors)
    _build_tcl_dicttransform(train, errors)
    _build_tcl_getopt_eval(ev, errors)

    # 6. lua
    _build_lua_flux(train, errors)
    _build_lua_coil(train, errors)
    _build_lua_classic_eval(ev, errors)

    # 7. make
    _build_make_example(train, errors)
    _build_make_makext(train, errors)
    _build_make_easy_makefile_eval(ev, errors)

    return train, ev, errors
