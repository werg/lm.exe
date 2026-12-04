"""Read literal conformance records without evaluating upstream Tcl or SQL macros."""

from dataclasses import dataclass
import re
import tkinter


@dataclass(frozen=True)
class Record:
    line: int
    name: str
    sql: str
    assertion: dict


class Unsupported(ValueError):
    """The source needs a feature outside the literal conformance reader."""


def tcl_commands(source):
    tcl = tkinter.Tcl()
    buf = []
    line = 1
    for number, text in enumerate(source.splitlines(keepends=True), 1):
        if not buf and (not text.strip() or text.lstrip().startswith("#")):
            continue
        if not buf:
            line = number
        buf.append(text)
        command = "".join(buf).strip()
        if tcl.call("info", "complete", command):
            yield line, command
            buf.clear()


def sqlite_tcl(source):
    tcl = tkinter.Tcl()
    records = []
    for line, command in tcl_commands(source):
        if command in {"set testdir [file dirname $argv0]", "source $testdir/tester.tcl"} or re.fullmatch(
                r"set (?:\:\:)?testprefix [\w-]+", command):
            continue
        if re.fullmatch(r"ifcapable\s+\{?!?[\w|&]+\}?\s+\{\s*finish_test\s+return\s*\}", command):
            continue
        if command == "finish_test":
            break
        if command == "reset_db":
            records.append(Record(line, f"reset@{line}", "", {"kind": "reset"}))
            continue
        try:
            parts = tcl.splitlist(command)
        except tkinter.TclError:
            return records, "nonliteral Tcl SQL assertion"
        head = command.split(maxsplit=1)[0]
        if head == "execsql":
            if len(parts) != 2 or not re.match(r"execsql\s+\{", command):
                return records, "nonliteral setup"
            records.append(Record(line, f"setup@{line}", parts[1].strip(), {"kind": "ok"}))
            continue
        if head == "proc" and len(parts) == 4:
            continue
        if head == "do_execsql_test" and len(parts) == 3:
            parts = (*parts, "")
        if head not in {"do_execsql_test", "do_catchsql_test", "do_test"} or len(parts) != 4:
            return records, f"unhandled Tcl command {head}"
        _, name, body, expected = parts
        if head == "do_test":
            expanded = body.strip()
            if expanded.startswith("[") and expanded.endswith("]"):
                expanded = expanded[1:-1].strip()
            m = re.fullmatch(r"(?:#.*?\n\s*)*(execsql|catchsql|db eval)\s+\{(.*)\}", expanded, re.S)
            if m:
                mode, sql = m.groups()
                is_catch = mode == "catchsql"
            else:
                caught = re.fullmatch(
                    r"(?:(?:execsql\s+\{(.*?)\})\s+)?set\s+v\s+\[catch\s*(?:\\\n\s*)?"
                    r"\{execsql\s+\{(.*?)\}\}\s+msg\]\s+lappend\s+v\s+\$msg", expanded, re.S)
                if not caught:
                    return records, "nonliteral do_test body"
                prior, sql = caught.groups()
                if prior:
                    records.append(Record(line, name + ".setup", prior.strip(), {"kind": "ok"}))
                is_catch = True
        else:
            sql = body
            is_catch = head == "do_catchsql_test"
        if name.startswith("$") or re.search(r"\$[A-Za-z_]", sql):
            return records, "Tcl interpolation"
        try:
            values = list(tcl.splitlist(expected))
            if is_catch:
                if len(values) != 2 or values[0] not in {"0", "1"}:
                    return records, "unsupported Tcl catch expectation"
                assertion = ({"kind": "error", "message": values[1]} if values[0] == "1"
                             else {"kind": "tcl", "values": list(tcl.splitlist(values[1]))})
            else:
                assertion = {"kind": "tcl", "values": values}
        except tkinter.TclError:
            return records, "nonliteral expected Tcl list"
        records.append(Record(line, name, sql.strip(), assertion))
    return records, None


def duck_slt(source):
    if re.search(r"^#.*(?:slt|sqllogictest|from SQLite|from PostgreSQL|copied from|adapted from)", source, re.I | re.M):
        return [], "external suite lineage"
    records = []
    lines = source.splitlines()
    position = 0
    while position < len(lines):
        line = position + 1
        head = lines[position].strip()
        position += 1
        if not head or head.startswith("#"):
            continue
        group = []
        while position < len(lines) and lines[position].strip():
            group.append(lines[position])
            position += 1
        if head == "statement ok":
            sql = "\n".join(group).strip()
            if sql.lower().rstrip(";") == "pragma enable_verification":
                continue
            records.append(Record(line, f"statement@{line}", sql, {"kind": "ok"}))
        elif head.startswith("query "):
            parts = head.split()
            if len(parts) not in {2, 3} or not re.fullmatch("[ITR]+", parts[1]):
                return records, "unsupported query metadata"
            order = parts[2] if len(parts) == 3 else "nosort"
            if order not in {"nosort", "rowsort", "valuesort"} or "----" not in group:
                return records, "unsupported query result form"
            boundary = group.index("----")
            result = group[boundary+1:]
            if any(re.match(r"^\d+ values hashing to ", text) for text in result):
                return records, "hashed result"
            widths = len(parts[1])
            rows = [item.split("\t") for item in result]
            if any(len(row) != widths for row in rows):
                return records, "non-tabular result form"
            records.append(Record(line, f"query@{line}", "\n".join(group[:boundary]).strip(),
                                  {"kind": "slt", "types": parts[1], "order": order, "rows": rows}))
        else:
            return records, f"unhandled SLT directive {head.split()[0]}"
    return records, None
