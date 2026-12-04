"""Recompile pinned catalogs and replay their observed GNU gettext queries."""
import ctypes
import hashlib
import json
import locale
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from corpus import PUBLIC_COUNTS, open_catalog


def replay(row, project, label, cache, scratch, msgfmt, libc, notices):
    pin = row["provenance"]
    checkout = cache / "sources" / f"{project}-{pin['revision']}"
    source = checkout / pin["path"]
    catalog = open_catalog(source, checkout, project, scratch, msgfmt, libc)
    indices = [catalog["observed"][count] for count in row["counts"]]
    translations = [catalog["forms"][index] for index in indices]
    if (pin != catalog["provenance"] or row["expression"] != catalog["expression"]
            or row["nplurals"] != catalog["nplurals"] or row["forms"] != catalog["forms"]
            or row["message"] != catalog["message"] or indices != row["expected"]
            or translations != row["expected_translations"]):
        raise ValueError(f"{row['id']}: native catalog replay differed")
    domain = Path(catalog["provenance"]["catalog_read"]).stem.encode()
    counts = PUBLIC_COUNTS[:3] + sorted(catalog["observed"].keys() - set(PUBLIC_COUNTS[:3]))
    observed = [
        libc.dngettext(domain, row["message"].encode(), b"<fallback>", count).decode()
        for count in counts
    ]
    license_file = "LICENSE" if project == "django" else "COPYING"
    header = source.read_bytes().split(b'msgid ""', 1)[0]
    attribution = []
    for upstream, contents in ((pin["path"], header), (license_file, (checkout / license_file).read_bytes())):
        digest = hashlib.sha256(contents).hexdigest()
        (notices / digest).write_bytes(contents)
        attribution.append({"path": upstream, "file": "notices/" + digest, "sha256": digest})
    return {**row, "split": "train" if label == "public" else "dev", "notices": attribution,
            "counts": counts, "expected": [catalog["observed"][count] for count in counts],
            "expected_translations": observed}


def main():
    notices = Path(sys.argv[1]) / "notices"
    notices.mkdir(parents=True, exist_ok=True)
    directory = ROOT / "runs/interpreter-encoder"
    cache = directory / "upstream-cache"
    msgfmt = cache / "gettext/usr/bin/msgfmt"
    os.environ["LD_LIBRARY_PATH"] = str(cache / "gettext/usr/lib/x86_64-linux-gnu")
    os.environ.pop("LANGUAGE", None)
    locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
    libc = ctypes.CDLL(None)
    for name in ("bindtextdomain", "bind_textdomain_codeset"):
        function = getattr(libc, name)
        function.argtypes = [ctypes.c_char_p] * 2
        function.restype = ctypes.c_char_p
    libc.dngettext.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_ulong]
    libc.dngettext.restype = ctypes.c_char_p
    rows, failures = [], {}
    with tempfile.TemporaryDirectory() as work:
        scratch = Path(work)
        (scratch / "en_US/LC_MESSAGES").mkdir(parents=True)
        for label, project in (("public", "django"), ("blind", "git")):
            for line in (directory / (label + ".jsonl")).read_text().splitlines():
                row = json.loads(line)
                try:
                    rows.append(replay(row, project, label, cache, scratch, msgfmt, libc, notices))
                except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    failures[row["id"]] = str(error).replace(str(scratch), "<scratch>")[:400]
    print(json.dumps({"rows": rows, "failures": failures}, ensure_ascii=False))


if __name__ == "__main__":
    main()
