"""Replay a literal, dependency-free W3C QT3 XQuery profile with BaseX."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from native import CPU, ROOT, digest, dump, invoke, mounts_for

REVISION = "201a6e466940cdfc727f4babfedcde5332b9f578"
NS = {"t": "http://www.w3.org/2010/09/qt-fots-catalog"}
SAFE_PRODUCTIONS = ("FLWORExpr", "LetClause", "GroupByClause", "OrderByClause", "QuantifiedExpr", "SimpleMapExpr")
NUMBER = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")


def cases(root):
    for production in SAFE_PRODUCTIONS:
        path = root / "prod" / f"{production}.xml"
        if not path.is_file():
            continue
        tree = ET.parse(path)
        for test in tree.findall("t:test-case", NS):
            query = test.find("t:test", NS)
            result = test.find("t:result", NS)
            if query is None or query.attrib or result is None or len(result) != 1 or test.find("t:environment", NS) is not None:
                continue
            if any(d.get("type") not in {"spec"} for d in test.findall("t:dependency", NS)):
                continue
            expression = "".join(query.itertext()).strip()
            if not expression or len(expression) > 4000 or re.search(
                r"declare\b|import\b|[\w-]+:[\w-]+\s*\(|(?:doc|collection|unparsed-text|transform)\s*\(",
                expression, re.I,
            ):
                continue
            tag = result[0].tag.split("}")[-1]
            gold = result[0].text or ""
            if tag in {"assert-true", "assert-false"}:
                gold = tag.removeprefix("assert-")
            elif tag == "assert-eq" and NUMBER.fullmatch(gold.strip()):
                gold = gold.strip()
            elif tag != "assert-string-value" or result[0].attrib:
                continue
            yield path, test.attrib["name"], expression, tag, gold


def native(root, executable, expression):
    config = "-Xmx192m -XX:ActiveProcessorCount=2 -XX:CompressedClassSpaceSize=64m -Dorg.basex.PATH=/work"
    rc, stdout, stderr, _ = invoke(mounts_for(root, {}), [executable, "-q", expression], cwd="/work",
        env={"HOME": "/tmp", "BASEX_JVM": config}, seconds=12, memory_mb=4096, cpu=CPU)
    if rc or (stderr and stderr != b"/work/.basex: writing new configuration file.\n"):
        raise ValueError(f"{rc}: {(stderr or stdout)[-200:]!r}")
    return stdout.decode().removesuffix("\n")


def main():
    directory = ROOT / "runs/polyglot-breadth"
    root = directory / "sources/qt3"
    out = directory / "xquery"
    out.mkdir(exist_ok=True)
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise ValueError("QT3 revision differs")
    executable = next(Path("/nix/store").glob("*-basex-13.1/bin/basex"))
    candidates, input_digests = [], set()
    for path, ident, query, tag, gold in cases(root):
        fingerprint = digest(query.encode())
        if fingerprint not in input_digests:
            input_digests.add(fingerprint)
            candidates.append((path, ident, query, tag, gold, fingerprint))
        if len(candidates) >= 48:
            break

    def observe(case):
        path, ident, query, tag, gold, fingerprint = case
        record = {"fixture": str(path.relative_to(root)), "id": ident, "query_sha256": fingerprint, "assertion": tag}
        try:
            values = []
            for _ in range(2):
                with tempfile.TemporaryDirectory() as work:
                    values.append(native(Path(work), executable, query))
            correct = (
                NUMBER.fullmatch(values[0]) and Decimal(values[0]) == Decimal(gold)
                if tag == "assert-eq" else values[0] == gold
            )
            if not correct or values[0] != values[1]:
                raise ValueError("published assertion or repeat observation differs")
            record["observed_sha256"] = digest(values[0].encode())
        except (OSError, ValueError, UnicodeError) as error:
            record["error"] = str(error)
        return record

    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(observe, candidates))
    dump(out / "native.jsonl", records)
    count = sum("observed_sha256" in row for row in records)
    (out / "report.json").write_text(json.dumps({
        "guest": "XQuery", "source": "w3c/qt3tests", "revision": REVISION, "runtime": "BaseX 13.1",
        "attempted": len(records), "verified": count, "assertions": Counter(r["assertion"] for r in records),
        "failures": Counter(r["error"] for r in records if "error" in r),
        "runtime_sha256": digest(executable.read_bytes()),
        "engine_jar_sha256": digest((executable.parents[1] / "BaseX.jar").read_bytes()), "scope": "Native census only; no fixture text exported for training.",
    }, indent=2, sort_keys=True) + "\n")
    print("XQuery", count, "/", len(records))


if __name__ == "__main__":
    main()
