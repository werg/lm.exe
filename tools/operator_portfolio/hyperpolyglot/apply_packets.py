"""Freeze native support/query packets in a private local directory."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
import tempfile
import wave

from native import HERE, native, sha
from tinker_multimodal.semantic_json import verify_neural_apply
from tinker_multimodal.transform_cli import compiler_mounts, invoke


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def reserve_write(path, rows):
    raw = "".join(wire(row) + "\n" for row in rows).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"{path}: existing freeze differs")
    else:
        with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as file:
            file.write(raw)
    return sha(raw)


def source_bytes(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])


def checked_run(runtime, work, binary, args, stdin=b""):
    status, stdout, stderr = native(runtime, work, binary, args, stdin)
    if status:
        raise ValueError(f"{binary} failed with status {status}")
    return stdout.decode(), stderr.decode()


def gnuplot(runtime, work, entry, params):
    # Replot the authored program's last graph into gnuplot's own tabular consumer.
    script = f'load "{entry}"\nunset output\nset table "points.tsv"\nreplot\nunset table\n'
    checked_run(runtime, work, "gnuplot-nox", [], script.encode())
    series = []
    current = None
    for line in (work / "points.tsv").read_text().splitlines():
        if re.match(r"^# Curve \d+ ", line):
            current = []
            series.append(current)
        if current is not None and re.fullmatch(r"\s*[-+0-9.ecE]+\s+[-+0-9.ecE]+\s+[iou]\s*", line):
            x, y, status = line.split()
            current.append([float(x), float(y), status])
    if len(series) != 2 or not all(series) or not list((work / "img").glob("*.png")):
        raise ValueError("gnuplot did not publish the authored plot and both table series")
    points = {"series": series}
    images = {p.name: sha(p.read_bytes()) for p in (work / "img").glob("*.png")}
    return points, {"image_sha256": images, "table_sha256": sha((work / "points.tsv").read_bytes())}


def promela(runtime, work, entry, params):
    reached = set()
    traces = {}
    for seed in params["seeds"]:
        stdout, stderr = checked_run(runtime, work, "spin", [f"-n{seed}", "-p", "-g", entry])
        if stderr or "invalid end state" in stdout or "assertion violated" in stdout:
            raise ValueError("SPIN did not complete a normal simulation")
        final = dict(re.findall(r"(?m)^\s+([xy])\[0\] = (\d+)$", stdout))
        reached.add(tuple(int(final.get(name, 0)) for name in ("x", "y")))
        traces[str(seed)] = sha(stdout.encode())
    return {"final_xy": sorted(map(list, reached))}, {"trace_sha256": traces}


def csound(runtime, work, entry, params):
    _, err = checked_run(runtime, work, "csound",
                         ["-+ignore_csopts=1", "-W", "-t", str(params["tempo_bpm"]), "-o", "result.wav", entry])
    if "0 errors in performance" not in err:
        raise ValueError("Csound rejected the authored score")
    path = work / "result.wav"
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("expected PCM16")
        channels, frames, rate = wav.getnchannels(), wav.getnframes(), wav.getframerate()
        raw = wav.readframes(frames)
    samples = list(value for (value,) in struct.iter_unpack("<h", raw))
    streams = [samples[channel::channels] for channel in range(channels)]
    windows = [sum(any(values[i:i + rate]) for i in range(0, frames, rate)) for values in streams]
    observed = {"sample_rate": rate, "channels": channels, "frames": frames,
                "same_samples_on_all_channels": all(values == streams[0] for values in streams),
                "active_one_second_windows_per_channel": windows}
    return observed, {"pcm_sha256": sha(raw), "wav_sha256": sha(path.read_bytes())}


def faust(runtime, work, entry, params):
    checked_run(runtime, work, "faust", ["-lang", "c", entry, "-o", "delay.h"])
    samples = int(params["slider_samples"])
    # The driver supplies data through the generated public UI and DSP interfaces.
    harness = f"""#include <stdio.h>
#include <faust/gui/CInterface.h>
#include "delay.h"
static void open_box(void *ui, const char *name) {{}}
static void close_box(void *ui) {{}}
static void slider(void *ui, const char *name, FAUSTFLOAT *zone, FAUSTFLOAT init,
                   FAUSTFLOAT min, FAUSTFLOAT max, FAUSTFLOAT step) {{ *zone = {samples}; }}
int main(void) {{
    FAUSTFLOAT input[24] = {{1}}, output[24] = {{0}};
    FAUSTFLOAT *inputs[] = {{input}}, *outputs[] = {{output}};
    UIGlue ui = {{0}};
    ui.openVerticalBox = open_box;
    ui.closeBox = close_box;
    ui.addHorizontalSlider = slider;
    mydsp *dsp = newmydsp();
    initmydsp(dsp, 48000);
    buildUserInterfacemydsp(dsp, &ui);
    computemydsp(dsp, 24, inputs, outputs);
    deletemydsp(dsp);
    for (int i = 0; i < 24; i++) printf("%.9g\\n", (double)output[i]);
    return 0;
}}
"""
    (work / "probe.c").write_text(harness)
    mounts = compiler_mounts() + ["--bind", str(work), "/work", "--ro-bind", str(runtime), "/runtime"]
    rc, _, err, _ = invoke(mounts, ["/usr/bin/gcc", "-I/runtime/usr/include", "probe.c", "-o", "probe", "-lm"],
                            cwd="/work", seconds=8, memory_mb=4096)
    if rc:
        raise ValueError(f"generated Faust C failed to build: {err.decode()[:250]}")
    rc, out, err, _ = invoke(mounts, ["/work/probe"], cwd="/work", seconds=3)
    if rc or err:
        raise ValueError("generated Faust DSP failed")
    values = [float(line) for line in out.splitlines()]
    if values != [float(i == samples) for i in range(24)]:
        raise ValueError("native Faust impulse differs from the declared delay")
    return {"samples": values}, {"generated_implementation_sha256": sha((work / "delay.h").read_bytes())}


def pure_data(runtime, work, entry, params):
    size = int(params["table_size"])
    name = Path(entry).stem
    patch = f"""#N canvas 0 0 400 320 12;
#X obj 10 10 {name} {size};
#X obj 10 45 loadbang;
#X obj 10 80 delay 0;
#X obj 10 115 trigger bang bang;
#X msg 115 147 0 8;
#X obj 115 182 array get {name}_{size};
#X obj 115 217 print observed;
#X msg 10 147 \\; pd quit;
#X connect 1 0 2 0;
#X connect 2 0 3 0;
#X connect 3 1 4 0;
#X connect 4 0 5 0;
#X connect 5 0 6 0;
#X connect 3 0 7 0;
"""
    (work / "probe.pd").write_text(patch)
    stdout, stderr = checked_run(runtime, work, "puredata",
                                 ["-batch", "-nogui", "-noaudio", "-nomidi", "-nrt", "-stderr", "-open", "probe.pd"])
    matches = re.findall(r"(?m)^observed: (.+)$", stdout + stderr)
    if len(matches) != 1 or "error" in stderr:
        raise ValueError("Pd did not initialize and read the authored abstraction table")
    values = [float(number) for number in matches[0].split()]
    if len(values) != 8 or not any(values):
        raise ValueError("empty or silent Pd table")
    return {"samples": [round(x, 4) for x in values]}, {"console_sha256": sha((stdout + stderr).encode())}


ADAPTERS = {"gnuplot": gnuplot, "promela": promela, "csound": csound, "faust": faust, "pure-data": pure_data}
DESCRIPTIONS = {
    "gnuplot": "Return JSON with series, an array of the two curves in plot order. Each curve is its ordered table of [x,y,status] rows. Status is gnuplot's i (in range), o (out of range), or u (undefined).",
    "promela": "Run the listed SPIN scheduling seeds. Return JSON with final_xy, the lexicographically sorted distinct final [x[0],y[0]] pairs.",
    "csound": "Render the score to PCM16 with the given tempo override. Return JSON with sample_rate, channels, frames, same_samples_on_all_channels, and active_one_second_windows_per_channel. A window, including a final partial window, is active if it contains a nonzero sample.",
    "faust": "At 48000 Hz, apply the given delay slider before processing a 24-sample unit impulse at sample index zero. Return JSON with samples in order.",
    "pure-data": "Instantiate the abstraction with the supplied table size, let its loadbang finish, and read the first eight values of its named table. Return JSON with samples rounded to four decimal places, in order.",
}


def stage(work, files):
    for name, blob in files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
            raise ValueError("unsafe fixture filename")
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
    (work / "img").mkdir(exist_ok=True)


def variant(runtime, group, files, entry, params):
    observations = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix="hyperpolyglot-apply-") as directory:
            world = Path(directory)
            stage(world, files)
            observations.append(ADAPTERS[group](runtime, world, entry, params))
    if observations[0] != observations[1]:
        raise ValueError("fresh query worlds disagree")
    return observations[0]


def build(root, group, spec, declaration, qualification):
    repo = root / spec["checkout"]
    rev = spec["revision"]
    notice = source_bytes(repo, rev, spec["notice"])
    if sha(notice) != spec["notice_sha256"]:
        raise ValueError("query notice digest changed")
    files = {}
    for destination, source in spec["files"].items():
        raw = source_bytes(repo, rev, source["path"])
        if sha(raw) != source["sha256"]:
            raise ValueError("query source digest changed")
        if "csound_block" in source:
            code = re.findall(rb"<CsoundSynthesizer>.*?</CsoundSynthesizer>", raw, re.S)
            raw = code[source["csound_block"]]
        files[destination] = raw
    entry = spec["entry"]
    if sha(files[entry]) in declaration["fixtures"].values():
        raise ValueError("query is identical to a native support program")
    runtime = root / "runtime"
    public, artifacts = variant(runtime, group, files, entry, spec["input"])
    control = spec["control"]
    changed = dict(files)
    for name, source in control.get("files", {}).items():
        raw = source_bytes(repo, rev, source["path"])
        if sha(raw) != source["sha256"]:
            raise ValueError("control source digest changed")
        changed[name] = raw
    alternate, control_artifacts = variant(runtime, group, changed, entry, control.get("input", spec["input"]))
    grader = {"verifier": {"expected_json": wire(public)}}
    if not verify_neural_apply(grader, wire(public))["passed"] or verify_neural_apply(grader, wire(alternate))["passed"]:
        raise ValueError("native alternate failed to discriminate query outcome")
    support = []
    from_repo = root / "sources" / declaration["checkout"]
    for path, observed in qualification[group]["qualified"].items():
        source = source_bytes(from_repo, declaration["revision"], path)
        if sha(source) != observed["guest_sha256"]:
            raise ValueError("support source digest changed")
        support.append({"source": source.decode(), "native_observation": observed["observation"]})
    learner_files = {p: text.decode() for p, text in files.items()}
    if group == "promela":
        # The author comments give the result; they are outside the executable syntax.
        learner_files[entry] = re.sub(r"(?m)^[ \t]*//[^\n]*\n?", "", learner_files[entry])
    prompt = (DESCRIPTIONS[group] + "\nSupport programs and their native observations:\n" + wire(support)
              + "\nNew query (predict this world only):\n" + wire({
                  "entry": entry, "files": learner_files, "input": spec["input"],
              }))
    ident = f"{group}/{sha(wire([entry, spec['files'], spec['input']]).encode())[:20]}"
    request = {"id": ident, "family": declaration["family"], "partition": declaration["partition"], "prompt": prompt}
    gold = {"id": ident, "expected": public, "control": alternate, "native_artifacts": artifacts,
            "control_artifacts": control_artifacts, "notice_sha256": sha(notice)}
    return request, gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/hyperpolyglot"))
    parser.add_argument("--spec", type=Path, required=True, help="private pinned query and control declarations")
    parser.add_argument("--out", type=Path, required=True, help="private output directory under runs")
    args = parser.parse_args()
    base = args.root.resolve()
    out = args.out.resolve()
    if not out.is_relative_to(base):
        parser.error("--out must be below --root")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    spec = json.loads(args.spec.read_bytes())
    declarations = json.loads((HERE / "registry.json").read_bytes())["reservations"]
    qualification = json.loads((HERE / "native-observed.json").read_bytes())["public_qualification"]
    requests, gold, rejected = [], [], {}
    for group, query in spec.items():
        try:
            request, outcome = build(base, group, query, declarations[group], qualification)
        except (ValueError, KeyError, OSError, IndexError, subprocess.SubprocessError) as exc:
            rejected[group] = str(exc)[:300]
            continue
        requests.append(request)
        gold.append(outcome)
    manifest = {
        "requests_sha256": reserve_write(out / "requests.private.jsonl", requests),
        "gold_sha256": reserve_write(out / "gold.private.jsonl", gold),
        "partitions": dict(Counter(r["partition"] for r in requests)),
        "verified_families": sorted(r["family"] for r in requests),
        "case_count": len(gold),
        "discriminating_controls": len(gold),
        "fresh_worlds_per_case_or_control": 2,
        "public_runtime_witness_sha256": sha((HERE / "native-observed.json").read_bytes()),
        "query_declarations_sha256": sha(args.spec.read_bytes()),
    }
    reserve_write(out / "receipt.json", [manifest | {"rejected": rejected}])
    print(wire(manifest | {"rejected_families": sorted(rejected)}))


if __name__ == "__main__":
    main()
