#!/usr/bin/env python3
"""Build a blinded gettext interpreter-encoding corpus from pinned OSS catalogs."""
import argparse
import ctypes
import gettext
import hashlib
import json
import locale
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "django": {
        "repo": "https://github.com/django/django",
        "revision": "bc833e8883db4a333a6485d91637b78c85e2b13b",
        "license": "BSD-3-Clause",
        "pattern": "django/conf/locale/*/LC_MESSAGES/django.po",
    },
    "git": {
        "repo": "https://github.com/git/git",
        "revision": "683c54c999c301c2cd6f715c411407c413b1d84e",
        "license": "GPL-2.0-only",
        "pattern": "po/*.po",
    },
}
SPEC = """Implement the integer gettext Plural-Forms expression language described by the GNU gettext manual (Plural forms). The catalog supplies an expression, an array of nonnegative integer counts and the number of plural forms. Return one integer index per count in input order. The only variable is n. Literals are decimal integers. From lowest to highest precedence: ?:, ||, &&, == !=, < <= > >=, + -, * / %, unary !. Ternaries associate right and binary operators associate left. Parentheses override precedence. Logical and comparison operators return 0 or 1. Evaluate &&, || and ?: lazily. Integer division truncates toward zero. Input expressions are valid and intermediate values for observed cases fit in exact JavaScript integers. Every result is in [0, nplurals). No filesystem, process, network or external package operations."""
FORMATS = {
    "host-js": "Return one JavaScript module as source. Assign a synchronous function (expression, counts, nplurals) to module.exports.",
    "lm.pseudo/1": (
        "Return source for the executable lm.pseudo portable notation, a JavaScript-shaped subset. "
        "It is lowered to a JSON tree and interpreted. Assign a synchronous function (expression, counts, nplurals) to module.exports. "
        "Use const declarations with initializers, function expressions (named for recursion), if, return, throw, "
        "literals other than regexes and BigInts, member access and assignment, calls, new, numeric operators, "
        "=== !== < <= > >=, && || !, and ternaries. No arrows, declarations of functions, loops, "
        "array or object literals, assignment to local names, optional chaining or spread. "
        "Built-ins include Math, Number, isFinite, Error, TypeError and methods of values. "
        "A string .split(...) call can create an array. A string .match with a string pattern can match a regex."
    ),
}
PROBE = [*range(201), 1000, 1001, 100_000, 1_000_000, 1_000_001, 2_000_000]
PUBLIC_COUNTS = [2, 4, 10, 11, 21, 100, 101, 1000, 1_000_000]
BLIND_COUNTS = [0, 1, 3, 5, 6, 12, 14, 19, 20, 22, 24, 25, 99, 102, 111, 121, 142, 1_000_001, 2_000_000]
FINGERPRINT = re.compile(r"nplurals\s*=\s*(\d+)\s*;\s*plural\s*=\s*(.*?)\s*;?\s*$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def open_catalog(path, source_root, source, scratch, msgfmt, libc):
    # Compile an unmodified upstream file and obtain a real message whose
    # translated forms uniquely identify its form index.
    path_in_repo = path.relative_to(source_root).as_posix()
    domain = f"catalog-{digest(f'{source}/{path_in_repo}'.encode())[:16]}"
    compiled = scratch / "en_US/LC_MESSAGES" / f"{domain}.mo"
    subprocess.run([msgfmt, "-o", str(compiled), str(path)], check=True,
                   timeout=15, capture_output=True)
    mo = compiled.read_bytes()
    with compiled.open("rb") as stream:
        catalog = gettext.GNUTranslations(stream)
    match = FINGERPRINT.fullmatch(catalog.info().get("plural-forms", ""))
    if not match:
        raise ValueError("missing Plural-Forms metadata")
    nplurals, expression = int(match[1]), match[2]
    selected = None
    for message in sorted(key for key, index in
                          (item for item in catalog._catalog if isinstance(item, tuple))
                          if index == 0 and "\x04" not in key):
        forms = [catalog._catalog.get((message, index)) for index in range(nplurals)]
        if all(forms) and len(set(forms)) == nplurals and message not in forms:
            selected = (message, forms)
            break
    if not selected:
        # Some repos repeat natural-language translations across forms. A
        # black-box native call cannot distinguish those form indices.
        raise ValueError("no distinguishable translated plural message")
    message, forms = selected
    domain_bytes = domain.encode()
    if not libc.bindtextdomain(domain_bytes, os.fsencode(scratch)):
        raise RuntimeError("native bindtextdomain failed")
    if not libc.bind_textdomain_codeset(domain_bytes, b"UTF-8"):
        raise RuntimeError("native bind_textdomain_codeset failed")
    counts = sorted(set(PROBE + PUBLIC_COUNTS + BLIND_COUNTS))
    observed = {}
    for count in counts:
        translated = libc.dngettext(domain_bytes, message.encode(), b"<fallback>", count).decode()
        if translated not in forms:
            raise ValueError("native lookup fell back or returned an unknown form")
        index = forms.index(translated)
        if catalog.plural(count) != index:
            raise ValueError("native catalog result disagreed with CPython gettext")
        observed[count] = index
    return {
        "id": f"{source}/{path_in_repo}", "expression": expression, "nplurals": nplurals,
        "message": message, "forms": forms, "observed": observed,
        "provenance": {
            **{k: v for k, v in SOURCES[source].items() if k != "pattern"},
            "path": path_in_repo, "source_sha256": digest(path.read_bytes()),
            "catalog_sha256": digest(mo), "catalog_read": compiled.relative_to(scratch).as_posix(),
        },
    }


def example(program, counts):
    return {
        "id": program["id"], "expression": program["expression"], "nplurals": program["nplurals"],
        "counts": counts, "expected": [program["observed"][n] for n in counts],
        "expected_translations": [program["forms"][program["observed"][n]] for n in counts],
        "provenance": program["provenance"], "message": program["message"], "forms": program["forms"],
    }


def encode_prompt(format, examples):
    keys = ("expression", "nplurals", "counts", "expected")
    snippets = [{key: row[key] for key in keys} for row in examples]
    return (f"{SPEC}\n\n{FORMATS[format]}\n"
            f"These are observed examples from upstream catalogs. The evaluator will run your interpreter on other catalogs. "
            f"Return only source.\n\n{json.dumps(snippets, ensure_ascii=False)}")


def apply_prompt(program, artifact=None):
    data = {key: program[key] for key in ("expression", "nplurals", "counts")}
    if artifact is None:
        context = SPEC
    else:
        format, source = artifact
        context = (f"Apply the following previously encoded {format} interpreter and its exported function. "
                   "The interpreter is supplied as source. Follow its implementation.\n\n" + source)
    return f"{context}\n\nEvaluate this expression on the input. Return only the JSON array of integer indices.\n{json.dumps(data)}"


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    temporary.replace(path)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="directory containing REPO-REVISION archives extracted from GitHub")
    parser.add_argument("--msgfmt", default="msgfmt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.pop("LANGUAGE", None)
    locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
    libc = ctypes.CDLL(None)
    libc.bindtextdomain.argtypes = libc.bind_textdomain_codeset.argtypes = [ctypes.c_char_p] * 2
    libc.bindtextdomain.restype = libc.bind_textdomain_codeset.restype = ctypes.c_char_p
    libc.dngettext.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_ulong]
    libc.dngettext.restype = ctypes.c_char_p
    failures = []
    accepted = {"django": [], "git": []}
    signatures = set()
    with tempfile.TemporaryDirectory(prefix="lm-encoder-oracle-") as directory:
        scratch = Path(directory)
        (scratch / "en_US/LC_MESSAGES").mkdir(parents=True)
        for source in ("git", "django"):
            pin = SOURCES[source]
            source_root = args.sources / f"{source}-{pin['revision']}"
            paths = sorted(source_root.glob(pin["pattern"]))
            if not paths:
                raise RuntimeError(f"source unavailable: {source_root}")
            for path in paths:
                try:
                    p = open_catalog(path, source_root, source, scratch, args.msgfmt, libc)
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    failures.append({
                        "source": source, "path": str(path.relative_to(source_root)),
                        "reason": str(error).replace(str(scratch), "<scratch>").replace(str(source_root), "<source>"),
                    })
                    continue
                observations = tuple(p["observed"][n] for n in PROBE)
                if observations in signatures:
                    failures.append({"source": source, "path": p["provenance"]["path"],
                                     "reason": "duplicate observed form-index behavior"})
                    continue
                signatures.add(observations)
                accepted[source].append(p)

    public = [example(p, PUBLIC_COUNTS) for p in accepted["django"]]
    blind = [example(p, BLIND_COUNTS) for p in accepted["git"]]
    write_jsonl(args.output / "skipped.jsonl", failures)
    if not public or not blind or set(PUBLIC_COUNTS) & set(BLIND_COUNTS):
        raise RuntimeError("missing disjoint public and blind data")
    write_jsonl(args.output / "public.jsonl", public)
    write_jsonl(args.output / "blind.jsonl", blind)
    print(json.dumps({"public_programs": len(public), "blind_programs": len(blind), "skipped": len(failures)}, indent=2))


if __name__ == "__main__":
    main()
