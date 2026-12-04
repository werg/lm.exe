"""Verify Description-only Augeas edits against an independent systemd unit reader."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from tinker_multimodal.transform_cli import compiler_mounts, invoke


HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
AUTOCONF = {
    "@sbindir@": "/usr/sbin",
    "@bindir@": "/usr/bin",
    "@libexecdir@": "/usr/libexec",
    "@CUPS_SERVERBIN@": "/usr/lib/cups",
    "@@PODMAN@@": "/usr/bin/podman",
    "@TIMEOUTSTARTSEC@": "",
    "@SYSTEMD_WANTED_BY@": "printer.target",
}
FIXTURES = {
    "cups": ["scheduler/cups-lpd.socket", "scheduler/cups-lpdAT.service.in", "scheduler/cups.service.in", "scheduler/cups.socket.in"],
    "avahi": ["avahi-daemon/avahi-daemon.service.in", "avahi-daemon/avahi-daemon.socket.in", "avahi-dnsconfd/avahi-dnsconfd.service.in"],
    "networkmanager": ["data/NetworkManager.service.in", "data/NetworkManager-wait-online.service.in", "data/NetworkManager-dispatcher.service.in", "src/nm-cloud-setup/nm-cloud-setup.timer"],
    "podman": ["contrib/systemd/system/" + name for name in (
        "podman.service.in", "podman.socket", "podman-auto-update.service.in", "podman-auto-update.timer", "podman-restart.service.in",
    )],
}
DESCRIPTION = re.compile(r"(?m)^Description=([^\r\n]+)$")
AUG = ["/augeas/usr/bin/augtool", "-r", "/work", "-I", "/augeas/usr/share/augeas/lenses/dist", "-A", "-L"]
VERIFY = ["/usr/bin/systemd-analyze", "verify", "--man=no", "--generators=no"]


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(content)
    temp.replace(path)


def read_archive(path, keys, revision):
    collected = {}
    with tarfile.open(path) as archive:
        for record in archive:
            root, _, name = record.name.partition("/")
            if name in keys and record.isfile():
                if not root.endswith("-" + revision) or record.size > 100_000 or name in collected:
                    raise ValueError(f"unbound archive member: {record.name}")
                collected[name] = archive.extractfile(record).read()
    if collected.keys() != set(keys):
        raise ValueError(f"archive members unavailable: {set(keys) - collected.keys()}")
    return collected


def fresh_world(runtime, unit, source, requested, wrong):
    with tempfile.TemporaryDirectory(prefix="augeas-world-") as directory:
        path = Path(directory) / unit
        path.write_text(source)
        base = compiler_mounts() + ["--tmpfs", "/run"]
        augmented = base + ["--bind", directory, "/work", "--ro-bind", str(runtime), "/augeas"]
        observer = base + ["--ro-bind", directory, "/work"]
        tree = f"/files/{unit}/Unit/Description/value"

        def lens(*lines):
            script = "\n".join([f"transform Systemd.lns incl /{unit}", "load", "print /augeas//error", *lines, ""])
            code, out, err, _ = invoke(augmented, AUG, cwd="/work", stdin=script.encode(),
                                      env={"LD_LIBRARY_PATH": "/augeas/usr/lib/x86_64-linux-gnu"}, seconds=8)
            text = out.decode()
            if code or err or "/error" in text:
                raise ValueError(f"lens return {code}: {err.decode()[-240:]} {text[-400:]}")
            return text

        def read():
            rendered = lens(f"get {tree}").strip()
            prefix = tree + " = "
            if not rendered.startswith(prefix):
                raise ValueError("Augeas Description absent")
            return rendered.removeprefix(prefix)

        def systemd():
            code, out, err, _ = invoke(observer, [*VERIFY, f"/work/{unit}"], cwd="/work",
                                       env={"SYSTEMD_LOG_LEVEL": "debug", "SYSTEMD_COLORS": "0"}, seconds=8)
            # Verify may flag unsubstituted neighbors or missing installed executables.
            # Only the loaded requested unit's declaration is used as the independent oracle.
            block = re.search(rf"(?m)^\t(?:->|→) Unit {re.escape(unit)}:\n((?:\t\t[^\n]*\n)+)", (out + err).decode())
            if not block or "\t\tUnit Load State: loaded\n" not in block[1]:
                raise ValueError(f"unit did not reach loaded state (verify {code})")
            value = re.findall(r"(?m)^\t\tDescription: (.+)$", block[1])
            fragment = re.findall(r"(?m)^\t\tFragment Path: (.+)$", block[1])
            if len(value) != 1 or fragment != [f"/work/{unit}"]:
                raise ValueError(f"ambiguous systemd view: {fragment}")
            return {"description": value[0], "verify_status": code}

        def put(value, *, changes):
            answer = lens(f"set {tree} {json.dumps(value)}", "save").strip()
            if answer != ("Saved 1 file(s)" if changes else ""):
                raise ValueError(f"unexpected save observation: {answer!r}")

        before = read()
        consumed_before = systemd()
        put(before, changes=False)
        if path.read_bytes() != source.encode():
            raise ValueError("GetPut changed the initial bytes")
        put(requested, changes=True)
        edited = path.read_bytes()
        expected = DESCRIPTION.sub(lambda _: f"Description={requested}", source)
        if edited != expected.encode() or set(path.parent.iterdir()) != {path}:
            raise ValueError("save changed an unrequested file or byte")
        reopened = read()
        consumed_after = systemd()
        put(requested, changes=False)
        if path.read_bytes() != edited:
            raise ValueError("repeated Put changed the final bytes")
        if (before, reopened) != (consumed_before["description"], consumed_after["description"]) or reopened != requested:
            raise ValueError("Augeas and systemd disagree")
        put(wrong, changes=True)
        consumed_wrong = systemd()
        if path.read_bytes() == edited or read() != wrong or consumed_wrong["description"] != wrong:
            raise ValueError("wrong-state control was not detected")
        put(requested, changes=True)
        if path.read_bytes() != edited or systemd() != consumed_after:
            raise ValueError("PutPut failed to recover the target world")
    return {"read_before": before, "read_after": reopened, "unit_text": edited.decode(),
            "systemd_before": consumed_before, "systemd_after": consumed_after, "saved_files": [unit]}, consumed_wrong


def build_row(group, split, unit, path, source, donor_path, requested, observed, raw_sha):
    pin = PINS[group]
    lens = PINS["augeas"]
    row_id = f"augeas-description/{group}/{path}"
    request = {
        "unit": unit,
        "unit_text": source,
        "description_from_same_repository": requested,
    }
    prompt = (
        "Apply Augeas Systemd.lns to the given file in a fresh directory. Read /Unit/Description/value, "
        "set that value to description_from_same_repository, save, and reopen. Predict the complete result as JSON. "
        "Use fields read_before, read_after, unit_text, saved_files (relative filenames), systemd_before, and systemd_after. "
        "The systemd fields contain description and verify_status. "
        "Both verify_status values are given as observations of the fixture's dependency environment below. "
        "systemd-analyze verify observes the unit declaration without starting it. Preserve all unrelated file bytes.\n"
    )
    request["verifier_status_before"] = observed["systemd_before"]["verify_status"]
    request["verifier_status_after"] = observed["systemd_after"]["verify_status"]
    answer = wire(observed)
    return {
        "id": row_id, "split": split, "passed": True, "language": "systemd-unit", "track": "source_execution",
        "oss_repo": pin["repo"], "oss_commit": pin["revision"], "oss_license": pin["license"],
        "provenance": {
            "fixture": {"repo": pin["repo"], "revision": pin["revision"], "license": pin["license"], "path": path,
                        "original_sha256": raw_sha, "donor_path": donor_path, "configured_sha256": digest(source.encode())},
            "lens": {"repo": lens["repo"], "revision": lens["revision"], "license": lens["license"], "path": "lenses/systemd.aug"},
        },
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer},
        "messages": [{"role": "user", "content": prompt + wire(request)},
                     {"role": "assistant", "content": answer, "train": True}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/augeas-workloads"))
    parser.add_argument("--notices", type=Path, default=HERE / "notices")
    args = parser.parse_args()
    directory = args.root.resolve()
    runtime = directory / "runtime"
    rows = {"train": [], "dev": []}
    audit, rejected, notices = {}, {}, {}
    archive_pins = {}
    lens_sha = None
    for group, pin in PINS.items():
        archive = directory / "src" / f"{group}.tgz"
        archive_pins[group] = digest(archive.read_bytes())
        if archive_pins[group] != pin["archive_sha256"]:
            raise ValueError(f"{group}: source archive digest changed")
        paths = FIXTURES.get(group, [])
        extra = {"cups": ["NOTICE"], "augeas": ["lenses/systemd.aug"]}.get(group, [])
        files = read_archive(archive, paths + [pin["notice"]] + extra, pin["revision"])
        if group == "augeas":
            upstream = files.pop("lenses/systemd.aug")
            runtime_lens = (runtime / "usr/share/augeas/lenses/dist/systemd.aug").read_bytes()
            if runtime_lens != upstream:
                raise ValueError("installed Systemd.lns differs from the pinned upstream source")
            lens_sha = digest(upstream)
        notice = files.pop(pin["notice"])
        notices[group] = digest(notice)
        args.notices.mkdir(parents=True, exist_ok=True)
        (args.notices / f"{group}.txt").write_bytes(notice)
        if group == "cups":
            extra_notice = files.pop("NOTICE")
            notices["cups-additional"] = digest(extra_notice)
            (args.notices / "cups-additional.txt").write_bytes(extra_notice)
        configured = {}
        for path, data in files.items():
            text = data.decode()
            for macro, value in AUTOCONF.items():
                text = text.replace(macro, value)
            found = DESCRIPTION.findall(text)
            if len(found) != 1 or not re.fullmatch(r"[a-zA-Z0-9 ,()+/.-]+", found[0]):
                rejected[path] = "single ordinary Description required"
                continue
            configured[path] = (text, found[0])
        split = "dev" if group == "podman" else "train"
        for path, (text, before) in configured.items():
            unit = Path(path).name.removesuffix(".in").replace("@.", "@audit.")
            donors = list({label: other for other, (_, label) in configured.items() if label != before}.items())
            if len(donors) < 2:
                rejected[path] = "two distinct genuine donor values required"
                continue
            (requested, donor), (wrong, wrong_path) = donors[:2]
            try:
                result, control = fresh_world(runtime, unit, text, requested, wrong)
                if fresh_world(runtime, unit, text, requested, wrong) != (result, control):
                    raise ValueError("fresh-world replay mismatch")
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                rejected[path] = str(exc)
                continue
            row = build_row(group, split, unit, path, text, donor, requested, result, digest(files[path]))
            rows[split].append(row)
            audit[row["id"]] = {
                "path": path, "donor": donor, "wrong_donor": wrong_path, "split": split,
                "original_sha256": digest(files[path]), "configured_sha256": digest(text.encode()),
                "final_sha256": digest(result["unit_text"].encode()), "native_result_sha256": digest(wire(result).encode()),
                "verify_status": [result["systemd_before"]["verify_status"], result["systemd_after"]["verify_status"]],
                "fresh_worlds": 2, "wrong_state_detected": True,
            }
    exports = {}
    for split, data in rows.items():
        raw = "".join(wire(row) + "\n" for row in data)
        exports[split] = digest(raw.encode())
        write(directory / f"{split}.jsonl", raw)
    report = {
        "exports": exports, "counts": {split: len(items) for split, items in rows.items()}, "observations": audit,
        "rejected": rejected, "pins": PINS, "archive_sha256": archive_pins, "notices_sha256": notices,
        "deb_sha256": {path.name: digest(path.read_bytes()) for path in sorted((directory / "debs").glob("*.deb"))},
        "systemd": subprocess.check_output(["/usr/bin/systemd-analyze", "--version"], text=True).splitlines()[0],
        "runtime_lens_sha256": lens_sha,
        "systemd_binary_sha256": digest(Path("/usr/bin/systemd-analyze").read_bytes()),
        "augmentation": AUTOCONF,
        "commands": {"lens": AUG, "consumer": VERIFY},
    }
    write(directory / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(wire({"counts": report["counts"], "rejected": rejected}))


if __name__ == "__main__":
    main()
