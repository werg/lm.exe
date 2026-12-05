"""Extract complete authored expression operands, calculator cases, and sed invocations."""

import ast
import json
from pathlib import Path
import re
import shlex

SCALAR = re.compile(r"(?:[\s0-9+*/().!<>=&|%-]|\b(?:true|false|True|False|not|and|or)\b)+")
DC = re.compile(r"(?:[0-9_+*/% ^pRndczfr\t-]|[sl][A-Za-z])+")
SUBSTITUTE = re.compile(
    r"s(?P<delim>[/@|: ])(?P<pattern>[A-Za-z0-9 :.*^$,_-]+)(?P=delim)"
    r"(?P<replacement>[A-Za-z0-9 @,._-]*)(?P=delim)[gpI]*"
)


def candidate(language, project, path, place, program, options=None, **extra):
    return dict(
        language=language,
        project=project,
        source_path=str(path),
        location=place,
        program=program,
        input=options or {},
        **extra
    )


def scalar(text):
    return len(text) <= 150 and SCALAR.fullmatch(text) and not re.search(r"\d{10}|\*\*|<<|>>", text)


def expressions(repos, star_source):
    for path in sorted((repos / "cel-spec/tests/simple/testdata").glob("*.textproto")):
        for index, line in enumerate(path.read_text().splitlines(), 1):
            item = re.fullmatch(r'\s*expr:\s*("(?:[^"\\]|\\.)*")\s*', line)
            if item:
                try:
                    value = json.loads(item[1])
                except ValueError:
                    continue
                if scalar(value) and "." not in value:
                    yield candidate("cel", "cel-spec", path.relative_to(repos / "cel-spec"), index, value)
    for path in sorted((star_source / "starlark/testdata").glob("*.star")):
        for index, line in enumerate(path.read_text().splitlines(), 1):
            # The assertion's operand is unchanged. The Go harness only binds its result.
            if not line.lstrip().startswith(("assert.eq(", "assert.true(", "assert.false(")):
                continue
            try:
                # 'assert' is a Starlark identifier and a Python keyword.
                call = ast.parse(line.strip().replace("assert.", "checks.", 1)).body[0].value
                operand = ast.get_source_segment(
                    line.strip().replace("assert.", "checks.", 1), call.args[0]
                )
            except (ValueError, SyntaxError, AttributeError, IndexError):
                continue
            if (
                operand
                and scalar(operand)
                and not re.search(r"[<>=!]=?.*[<>=!]=?", operand.replace("==", "="))
            ):
                yield candidate("starlark", "starlark-go", path.relative_to(star_source), index, operand)


def calculators(repos):
    for path in sorted((repos / "bc/tests/dc").glob("*.txt")):
        if path.stem.endswith("_results") or path.stem in ("all", "errors"):
            continue
        for index, line in enumerate(path.read_text().splitlines(), 1):
            if (
                len(line) < 70
                and DC.fullmatch(line)
                and "p" in line
                and not re.search(r"\d{9}|\^.*\^", line)
            ):
                yield candidate("dc", "bc", path.relative_to(repos / "bc"), index, line)
    for name in ("loop", "factorial"):
        path = Path("tests/dc/scripts") / (name + ".dc")
        yield candidate("dc", "bc", path, "file", (repos / "bc" / path).read_text())


def stream_scripts(repos):
    path = Path("testsuite/sed.tests")
    content = (repos / "busybox" / path).read_text().replace("\\\n", "")
    for record in re.split(r"^testing ", content, flags=re.M)[1:]:
        # Only parse literal shell data: no command substitution or fixture filesystem.
        try:
            tokens = shlex.split(record.split("\n")[0])
            if len(tokens) != 5 or tokens[3] or "$(" in record.split("\n")[0]:
                continue
            title, command, expected, _, stdin = tokens
            command = command.replace("\\$", "$")
            args = shlex.split(command)
            if not args or args.pop(0) != "sed":
                continue
            quiet = False
            scripts = []
            while args:
                arg = args.pop(0)
                if arg in ("-ne", "-en", "-n"):
                    quiet = True
                if arg in ("-ne", "-en", "-e"):
                    scripts.append(args.pop(0))
                elif arg not in ("-n", "-"):
                    scripts.append(arg)
            if not scripts:
                continue
            commands = [s for group in scripts for s in group.split(";")]
            if not all(
                SUBSTITUTE.fullmatch(c) or re.fullmatch(r"(?:\d+|\$)?\s*[dpgGhHx]?", c) for c in commands
            ):
                continue
            # The upstream harness passes these fields through echo -ne.
            decode = lambda value: bytes(value, "utf8").decode("unicode_escape")
            yield candidate(
                "sed",
                "busybox",
                path,
                title,
                "\n".join(commands),
                {"stdin": decode(stdin), "quiet": quiet},
                authored=decode(expected),
            )
        except (ValueError, SyntaxError, IndexError, UnicodeError):
            continue
    path = Path("testsuite/misc.pl")
    content = (repos / "sed" / path).read_text()
    for match in re.finditer(
        r"\['([^']+)',\s*(qw\(-n\),\s*)?q\('([^'\n]*)'\),\s*"
        r'\{IN\s*=>\s*("(?:[^"\\]|\\.)*")\s*\},\s*'
        r'\{OUT\s*=>\s*("(?:[^"\\]|\\.)*")\s*\}',
        content,
    ):
        title, quiet, script, stdin, expected = match.groups()
        commands = script.split(";")
        if all(SUBSTITUTE.fullmatch(c) or c in ("g", "h", "p", "x", "G", "H") for c in commands):
            yield candidate(
                "sed",
                "sed",
                path,
                title,
                "\n".join(commands),
                {"stdin": json.loads(stdin), "quiet": bool(quiet)},
                authored=json.loads(expected),
            )
