"""Reproduce the native public qualification of the reserved guest fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import wave

from tinker_multimodal.transform_cli import compiler_mounts, invoke


HERE = Path(__file__).resolve().parent

FAUST_HARNESS = """#include <stdio.h>
#include <faust/gui/CInterface.h>
#include "delay.h"

int main(void) {
    FAUSTFLOAT input[12] = {1};
    FAUSTFLOAT output[12] = {0};
    FAUSTFLOAT *sources[] = {input};
    FAUSTFLOAT *destinations[] = {output};
    mydsp *dsp = newmydsp();
    initmydsp(dsp, 48000);
    computemydsp(dsp, 12, sources, destinations);
    deletemydsp(dsp);
    for (int i = 0; i < 12; i++)
        printf("%.9g\\n", (double)output[i]);
    return 0;
}
"""



def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def native(runtime, work, binary, args, stdin=b""):
    mounts = compiler_mounts() + ["--bind", str(work), "/work", "--ro-bind", str(runtime), "/runtime"]
    env = {"LD_LIBRARY_PATH": "/runtime/usr/lib/x86_64-linux-gnu", "HOME": "/tmp", "TERM": "dumb"}
    command = ["/runtime/usr/bin/" + binary, *args]
    return invoke(mounts, command, cwd="/work", env=env, stdin=stdin, seconds=15, memory_mb=4096)[:3]


def observe(name, runtime, work, binary, basename):
    if name == "promela":
        status, out, err = native(runtime, work, binary, ["-n1", basename])
        if "assertion violated" in (out + err).decode().lower():
            raise ValueError("upstream assertion failed")
        if basename == "eratosthenes.pml":
            primes = [int(x) for x in re.findall(rb"MSC: (\d+) is prime", out)]
            expected = [n for n in range(2, 26) if all(n % d for d in range(2, n))]
            if primes != expected:
                raise ValueError("native sieve differs from independent trial division")
        else:
            values = [tuple(map(int, row)) for row in re.findall(rb"(\d+): (\d+) (\d+) (\d+) \(len\(x\)=(\d+)\)", out)]
            if values != [(1, 1, 12, 1, 3), (2, 0, 10, 0, 3), (3, 0, 10, 0, 3)]:
                raise ValueError("native buffered iteration disagrees with authored channel contents")
        result = {"stdout": out.decode(), "stderr": err.decode()}
    elif name == "gnuplot":
        status, out, err = native(runtime, work, binary, [basename])
        text = (out + err).decode()
        if (re.findall(r"(?m)^start\s+(\d+)$", text) != ["1", "2", "3", "4", "5"] or
                re.findall(r"(?m)^end\s+(\d+)$", text) != ["1", "2", "4"] or
                not text.endswith("done with for loop\n") or ">>>" in text):
            raise ValueError("native branch transcript disagrees with upstream loop obligations")
        result = {"stdout": out.decode(), "stderr": err.decode()}
    elif name == "pure-data":
        status, out, err = native(runtime, work, binary,
                                  ["-batch", "-nogui", "-noaudio", "-nomidi", "-nrt", "-stderr",
                                   "-open", basename, "-send", "pd quit"])
        if out + err != b"bng-init: bang\n":
            raise ValueError("native load initialization did not emit the authored bang")
        result = {"stdout": out.decode(), "stderr": err.decode()}
    elif name == "csound":
        status, out, err = native(runtime, work, binary,
                                  ["-+ignore_csopts=1", "-W", "-o", "result.wav", basename])
        if b"0 errors in performance" not in err:
            raise ValueError("native score did not complete successfully")
        destination = work / "result.wav"
        with wave.open(str(destination), "rb") as wav:
            samples = wav.readframes(wav.getnframes())
            result = {"channels": wav.getnchannels(), "frame_count": wav.getnframes(),
                      "sample_rate": wav.getframerate(), "sample_bytes": wav.getsampwidth(),
                      "pcm_sha256": sha(samples), "file_sha256": sha(destination.read_bytes())}
        if not any(samples) or result["frame_count"] <= 0 or result["sample_bytes"] != 2:
            raise ValueError("missing nonzero PCM signal")
        if basename == "expseg.csd" and result["channels"] != 1:
            raise ValueError("native output does not match the authored channel count")
    elif name == "faust":
        status, out, err = native(runtime, work, binary, ["-lang", "c", basename, "-o", "delay.h"])
        if status:
            raise ValueError("Faust C backend failed")
        (work / "harness.c").write_text(FAUST_HARNESS)
        mounts = compiler_mounts() + ["--bind", str(work), "/work", "--ro-bind", str(runtime), "/runtime"]
        code, _, _, _ = invoke(mounts, ["/usr/bin/gcc", "-I/runtime/usr/include", "harness.c", "-o", "impulse", "-lm"],
                               cwd="/work", seconds=10, memory_mb=4096)
        if code:
            raise ValueError("generated Faust C failed to build")
        status, out, err, _ = invoke(mounts, ["/work/impulse"], cwd="/work", seconds=3)
        samples = [float(line) for line in out.splitlines()]
        expected = [0] * 7 + [1] + [0] * 4
        if samples != expected or err:
            raise ValueError("native Faust impulse did not match the upstream seven-sample delay")
        result = {"samples": samples, "sample_rate": 48000}
    else:
        raise ValueError("no qualified runtime adapter")
    if status:
        raise ValueError(f"native status {status}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/hyperpolyglot"))
    args = parser.parse_args()
    base = args.root.resolve()
    runtime = base / "runtime"
    registry_raw = (HERE / "registry.json").read_bytes()
    declarations = json.loads(registry_raw)["reservations"]
    observations = {}
    for name, item in declarations.items():
        repo = base / "sources" / item["checkout"]
        git = ["git", "-C", str(repo)]
        revision = item["revision"]
        notice = subprocess.check_output([*git, "show", f"{revision}:{item['notice']}"])
        if sha(notice) != item["notice_sha256"] or notice != (HERE / "notices" / f"{name}.txt").read_bytes():
            raise ValueError(f"{name} notice drifted")
        qualified, excluded = {}, {}
        binary = runtime / "usr/bin" / item["binary"]
        companions = {}
        for file, digest in item.get("companions", {}).items():
            raw = subprocess.check_output([*git, "show", f"{revision}:{file}"])
            if sha(raw) != digest:
                raise ValueError(f"{name} companion digest changed")
            companions[Path(file).name] = raw
        for file, digest in item["fixtures"].items():
            raw = subprocess.check_output([*git, "show", f"{revision}:{file}"])
            if sha(raw) != digest:
                raise ValueError(f"{name} source digest changed")
            try:
                pair = []
                for _ in range(2):
                    with tempfile.TemporaryDirectory(prefix="hyperpolyglot-") as directory:
                        work = Path(directory)
                        staged = work / Path(file).name
                        staged.write_bytes(raw)
                        for filename, companion in companions.items():
                            (work / filename).write_bytes(companion)
                        pair.append(observe(name, runtime, work, item["binary"], staged.name))
                if pair[0] != pair[1]:
                    raise ValueError("fresh native worlds disagree")
                qualified[file] = {"guest_sha256": digest, "fresh_worlds": 2, "observation": pair[0]}
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                excluded[file] = str(exc)
        observations[name] = {"qualified": qualified, "excluded": excluded,
                              "runtime_binary_sha256": sha(binary.read_bytes()) if binary.is_file() else None}
    report = {
        "registry_sha256": sha(registry_raw),
        "native_verified_languages": sum(bool(r["qualified"]) for r in observations.values()),
        "native_verified_programs": sum(len(r["qualified"]) for r in observations.values()),
        "acquired_licensed_languages": len(declarations),
        "runtime_packages": {p.name: sha(p.read_bytes()) for p in sorted((base / "debs").glob("*.deb"))},
        "public_qualification": observations,
    }
    (base / "native-observed.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "public_qualification"}))


if __name__ == "__main__":
    main()
