#!/usr/bin/env python3
"""Concise, task-agnostic operational-semantics & operator-precedence manuals
for real-world OSS DSLs in Wave 32 Track B (`wave32-spec-guided-dsl`).

Each manual targets the exact installed runtime semantics:
  - jq (jq 1.8)
  - awk (POSIX AWK / mawk 1.3.4)
  - sed (GNU sed 4.9)
  - sqlite (SQLite 3.44 with Recursive CTEs, Window Functions, Triggers, JSON1)
  - tcl (Tcl 8.6)
  - lua (Lua 5.4)
  - make (GNU Make 4.4)
"""

from __future__ import annotations

DSL_MANUALS: dict[str, str] = {
    "jq": """### jq 1.8 Operational Semantics & Operator Precedence Manual
- **Execution Model**: Every filter transforms a stream of JSON inputs into a stream of zero or more JSON outputs. `.` is the identity filter; `empty` emits zero outputs.
- **Operator Precedence (low -> high)**:
  1. Pipe `|` (feeds every output of LHS into RHS)
  2. Comma `,` (concatenates outputs of LHS then RHS on the same input)
  3. Alternative `//` (returns LHS outputs that are neither `false` nor `null`; falls back to RHS if none)
  4. Assignments `=`, `|=`, `+=`, `-=`, `*=`, `/=`, `//= ` (path-preserving functional updates; return modified root copy)
  5. Logical `or` -> `and` (only `false` and `null` are falsy; `0`, `""`, `[]`, `{}` are truthy)
  6. Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` (type order: `null < false < true < number < string < array < object`)
  7. Arithmetic `+`, `-` -> `*`, `/`, `%` (`+` adds numbers, concatenates strings/arrays, shallow-merges objects; `null + x == x`; `obj1 * obj2` recursively merges objects)
  8. Postfix indexing `.k`, `.[i]`, `.[a:b]`, `.[]`, `?` (suppresses type errors, yielding `empty`).
- **Indexing & Slicing**: Arrays are 0-based; negative indices count from the end (`-1` is last). Missing object key or out-of-range array index yields `null`. `.[a:b]` is half-open `[a, b)`.
- **State & Reduction**: `reduce EXP as $x (INIT; UPDATE)` threads an accumulator across every output of `EXP` without building an intermediate array; `foreach EXP as $x (INIT; UPDATE; EXTRACT)` emits `EXTRACT` after each step.
- **Scoping & Functions**: `def f(a; b): ...;` passes filter arguments by name (lazy closure over caller's `.`); `as $v` binds a value variable lexically until the end of the enclosing scope.""",

    "awk": """### POSIX AWK (mawk) Operational Semantics & Operator Precedence Manual
- **Execution Model**: `BEGIN { ... }` runs once before reading input; each `pattern { action }` runs in order for every input record (`RS`, default `\\n`); `END { ... }` runs once after EOF. A pattern with no action defaults to `{ print $0 }`.
- **Fields & Built-in Variables**: Each record `$0` is split into fields `$1..$NF` using `FS` (default single space `" "` skips leading/trailing whitespace and splits on runs of spaces/tabs; any other single char or regex splits literally without trimming). `NR` is total records read; `FNR` is record number in the current file; `OFS` (default `" "`) separates comma-printed args; `ORS` (default `"\\n"`) terminates `print`. Assigning to `$i` rebuilds `$0` using `OFS`.
- **Types & Coercion**: Scalars are strings or IEEE-754 floats; uninitialized variables act as `""` in string context and `0` in numeric context. Numeric strings compare numerically; otherwise lexicographically. Falsy values are `0` and `""` (note `"0"` is truthy unless coerced numerically).
- **Operator Precedence (high -> low)**:
  1. Grouping `(...)`, field `$expr`, `++`/`--`
  2. Exponentiation `^` (right-associative)
  3. Unary `+`, `-`, `!`
  4. `*`, `/`, `%` -> `+`, `-`
  5. Implicit string concatenation (juxtaposition `a b`)
  6. Relational `<`, `<=`, `==`, `!=`, `>=`, `>`, regex match `~`, `!~`, array membership `k in arr`
  7. Logical `&&` -> `||` -> ternary `?:` -> assignment `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `^=`.
- **Arrays & Functions**: All arrays are 1-D associative maps with string keys (`arr[i,j]` joins keys with `SUBSEP`). Reading `arr[k]` creates key `k` with `""`; test existence with `(k in arr)`. `split(s, a, sep)` returns count and fills 1-based `a[1..n]`. `substr(s, start, len)` and `index(s, t)` are **1-based**. Extra function parameters act as local variables; all other variables are global.""",

    "sed": """### GNU sed 4.9 Operational Semantics & Command Manual
- **Execution Model**: Two string buffers exist across cycles: **pattern space** (current line, without trailing newline) and **hold space** (persistent across cycles, initially empty). Each cycle reads one input line into pattern space, runs commands sequentially, and unless `-n` is given, auto-prints pattern space + newline at cycle end.
- **Addresses**: Commands take 0, 1, or 2 addresses: line number `N`, last line `$`, regex `/re/`, or range `addr1,addr2` (active from first line matching `addr1` through first subsequent line matching `addr2`). `!` negates the address match. `{ cmd1; cmd2; }` groups commands under one address.
- **Core Editing Commands**:
  - `s/pat/repl/flags`: substitutes first match (`g` all non-overlapping, `N` Nth match, `p` print if substituted, `I` case-insensitive). `&` expands to whole match; `\\1..` expand to capture groups (BRE `\\(...\\)` by default; ERE `(...)` with `-E`/`-r`).
  - `y/src/dst/`: 1-to-1 character transliteration.
  - `d` deletes pattern space and immediately restarts next cycle; `D` deletes up to first `\\n` and restarts script from top without reading if text remains.
  - `p` prints pattern space; `P` prints up to first `\\n`; `=` prints current line number.
- **Multi-Line & Hold-Space State**:
  - `n` prints (unless `-n`) and overwrites pattern space with next line; `N` appends `\\n` + next line to pattern space (at EOF, `N` ends cycle cleanly in GNU sed unless prevented).
  - `h`/`H` copies/appends (`\\n` + pattern) into hold space; `g`/`G` copies/appends (`\\n` + hold) into pattern space; `x` swaps pattern and hold space.
- **Branching**: `:label` defines a label; `b label` branches unconditionally (to end of script if omitted); `t label` branches only if a `s///` succeeded since last input read or `t`; `T label` branches if no `s///` succeeded.""",

    "sqlite": """### SQLite 3.44 Operational Semantics & SQL/JSON1/CTE/Trigger Manual
- **Type Affinity & Three-Valued Logic**: Dynamic storage classes (`NULL`, `INTEGER`, `REAL`, `TEXT`, `BLOB`). Comparisons with `NULL` yield `NULL` (falsy in `WHERE`/`CHECK`); use `IS` / `IS NOT` or `COALESCE` for null-safe checks. Sort order: `NULL < NUMERIC < TEXT < BLOB`. Integer division `/` truncates toward zero (`7 / 2 == 3`); `%` keeps dividend sign.
- **Operator Precedence (high -> low)**:
  1. `||` (string concat), `->`, `->>` (JSON extract: `->` returns JSON text; `->>` unquotes to SQL scalar)
  2. `*`, `/`, `%` -> `+`, `-` -> bitwise `&`, `|`, `<<`, `>>`
  3. `<`, `<=`, `>`, `>=` -> `=`, `==`, `!=`, `<>`, `IS`, `IS NOT`, `IN`, `LIKE`, `GLOB`, `BETWEEN`
  4. `NOT` -> `AND` -> `OR`.
- **Query Clause Evaluation Order**: `FROM`/`JOIN` -> `WHERE` -> `GROUP BY` -> `HAVING` -> Window functions (`OVER (...)`) -> `SELECT` -> `DISTINCT` -> `UNION`/`EXCEPT`/`INTERSECT` -> `ORDER BY` -> `LIMIT`/`OFFSET`.
- **Recursive CTEs**: `WITH RECURSIVE cte(cols) AS (base UNION [ALL] recursive_step) ...` executes `base` once into the working table, then repeatedly runs `recursive_step` referencing `cte` until empty. `UNION` deduplicates across all iterations; `UNION ALL` retains duplicates.
- **Window Functions**: `ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`, `LAG(x, n, def)`, `LEAD(...)`, `SUM/AVG/COUNT OVER (PARTITION BY ... ORDER BY ... ROWS/RANGE BETWEEN ...)`. With `ORDER BY` and no explicit frame, default frame is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` (peers tied on `ORDER BY` are included together!).
- **Triggers & Transactions**: `BEFORE`/`AFTER INSERT|UPDATE|DELETE ... FOR EACH ROW` fire per modified row using `OLD.col` / `NEW.col`. `RAISE(ABORT, 'msg')` rolls back the current statement; `ROLLBACK` / `SAVEPOINT` / `RELEASE` / `ROLLBACK TO` enforce atomic multi-statement state transitions.
- **JSON1**: `json_extract(doc, '$.a[0]')`, `json_set`, `json_object`, `json_group_array`, `json_group_object`, `json_each(doc)` (table-valued: `key`, `value`, `type`, `fullkey`).""",

    "tcl": """### Tcl 8.6 Operational Semantics & Substitution Rules Manual
- **Everything Is a String (EIAS) & Command Structure**: A script is a sequence of commands separated by newlines or `;`. Each command is a list of whitespace-separated words: word 0 is the command name, words 1..N are arguments.
- **Single-Pass Substitution Order (Dodekalogue)**:
  1. **Braces `{...}`**: Defer ALL substitution (`$`, `[...]`, `\\` except `\\<newline>`) — used for `if`/`while`/`for`/`proc` bodies and literal lists.
  2. **Double quotes `"..."`**: Preserve whitespace as one word while performing `$var`, `[cmd]`, and `\\x` substitutions.
  3. **Command substitution `[...]`**: Evaluates nested script and substitutes its return value.
  4. **Variable substitution `$name`, `${name}`, `$arr(key)`**: Substitutes scalar or associative array element.
  5. **Expansion `{*}word`**: Splits a list word into separate command arguments (must be unquoted).
- **Expressions (`expr`)**: Always brace `expr {...}` to prevent double-substitution. Precedence (high -> low): unary `- + ~ !`, `**`, `* / %`, `+ -`, `<< >>`, `< > <= >=`, `== != eq ne in ni`, `&`, `^`, `|`, `&&`, `||`, `?:`. Note `/` on two integers is **floor division** (`-7 / 2 == -4`, `-7 % 2 == 1`); `==` compares numerically if possible, `eq` compares strings strictly.
- **Lists & Dicts**: 0-based indexing (`end`, `end-1`). `lindex`, `lrange`, `lappend` (mutates variable by name), `lsort` (`-ascii` default, `-integer`, `-real`, `-decreasing`, `-unique`), `lmap`. Dictionaries (`dict create/get/set/incr/exists/keys/for`) are immutable values mutated via variable name (`dict set d k v`).
- **Scoping**: `proc name {args} {body}` creates a local frame; access caller/global variables explicitly via `upvar`, `uplevel`, `global`, or `variable`.""",

    "lua": """### Lua 5.4 Operational Semantics & Operator Precedence Manual
- **Types & Truthiness**: `nil`, `boolean`, `number` (64-bit integer + IEEE-754 float subtypes), `string`, `table`, `function`, `userdata`, `thread`. **ONLY `false` and `nil` are falsy** — `0`, `""`, and `{}` are ALL truthy!
- **Operator Precedence (high -> low)**:
  1. `^` (right-associative; always produces float)
  2. Unary `not`, `#` (length), `-`, `~` (bitwise NOT)
  3. `*`, `/`, `//` (floor division), `%` (modulo: `a % b == a - (a // b) * b`)
  4. `+`, `-`
  5. `..` (string concatenation, right-associative)
  6. `<<`, `>>` -> `&` -> `~` (bitwise XOR) -> `|`
  7. `<`, `>`, `<=`, `>=`, `~=`, `==` (tables compare by reference unless `__eq` metamethod is defined)
  8. `and` (returns first falsy operand or last operand) -> `or` (returns first truthy operand or last operand).
- **Tables & Sequences**: Tables unify **1-based** arrays and hash maps. `#t` is the border length of a sequence (undefined with `nil` holes). `ipairs(t)` iterates `1, 2, ...` stopping at first `nil`; `pairs(t)` iterates all keys in arbitrary order (sort keys explicitly for deterministic output). Assigning `nil` deletes a key.
- **Functions, Multi-Returns & Closures**: Missing args become `nil`; extra args are discarded; `...` is varargs. Multiple return values adjust to 1 unless in the last position of an expression list, table constructor, or `return`. `obj:m(x)` is syntactic sugar for `obj.m(obj, x)`.
- **Metatables**: `setmetatable(t, mt)` hooks `__index`, `__newindex`, `__add`, `__tostring`, `__call`, `__len`, etc.
- **String Patterns (NOT PCRE)**: `%d %a %w %s %p .` classes, uppercase negates (`%S`); quantifiers `* + - ?` (`-` is shortest match); `string.sub(s, i, j)` is **1-based inclusive**.""",

    "make": """### GNU Make 4.4 Operational Semantics & Evaluation Manual
- **Two-Phase Evaluation**:
  - **Phase 1 (Read-in)**: Parses Makefiles top-to-bottom, expanding immediate constructs (`:=`, `::=`, `!=`, conditionals `ifeq`/`ifneq`/`ifdef`, target & prerequisite lists, `include`, `$(eval ...)`).
  - **Phase 2 (Target Execution)**: Builds the dependency DAG from the goal target (default: first non-pattern target), executing recipes whose target is missing or older than a prerequisite (or `.PHONY`).
- **Variable Assignment Flavors**:
  - `=` (recursive): value stored unexpanded, expanded each time referenced.
  - `:=` / `::=` (simple): value expanded once immediately at definition time.
  - `?=` (conditional): assigns only if variable is undefined.
  - `+=` (append): adds a space + value, preserving recursive vs simple flavor.
  - `!=` (shell): executes shell command immediately and converts newlines to spaces.
- **Automatic Variables (valid inside recipes)**: `$@` target name, `$<` first prerequisite, `$^` all unique prerequisites (space-separated), `$+` all prerequisites keeping duplicates, `$?` prerequisites newer than target, `$*` pattern stem.
- **Built-in Functions**: `$(subst from,to,text)`, `$(patsubst pat,repl,text)`, `$(strip s)`, `$(filter pat...,text)`, `$(filter-out pat...,text)`, `$(sort list)` (lexicographic sort **AND deduplicates**!), `$(word n,text)` (**1-based**), `$(words text)`, `$(wordlist s,e,text)`, `$(firstword ...)`, `$(lastword ...)`, `$(foreach v,list,body)`, `$(if cond,then,else)` (non-empty string after strip is true), `$(call fn,p1,p2,...)`, `$(shell cmd)`.
- **Recipe Execution**: Each recipe line (TAB-indented) runs in a **separate subshell** (unless `.ONESHELL:` is declared). `@` suppresses echo; `-` ignores non-zero exit; `$$` escapes a literal `$` to the shell.""",
}


def get_dsl_manual(language: str) -> str:
    if language not in DSL_MANUALS:
        raise KeyError(f"No DSL manual defined for language {language!r}")
    return DSL_MANUALS[language]
