"""Load and independently grade verified Pseudo-CoEvo pilot data."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

CORPUS = Path(__file__).with_name("corpus.mjs")
JOBS = (
    "find-up:lower:find-up/index.js",
    "find-up:apply",
    "mkdirp:lower:mkdirp/lib/use-native.js",
    "mkdirp:apply:current",
    "mkdirp:apply:specialized",
    "mkdirp:specialize:legacy",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_data(data):
    trainer_rows = rows(data / "train.jsonl")
    dev = rows(data / "dev.jsonl")
    with TemporaryDirectory(prefix="lm-pseudo-verify-") as reference:
        subprocess.run(["node", CORPUS, "export", reference], check=True, timeout=360)
        for name in ("train.jsonl", "dev.jsonl", "verification.json"):
            if (data / name).read_bytes() != (Path(reference) / name).read_bytes():
                raise ValueError(f"{name} differs from independently verified output")

    if {row["workload"] for row in trainer_rows} & {row["workload"] for row in dev}:
        raise ValueError("Pseudo-CoEvo requires disjoint source families")
    if any([entry["role"] for entry in row["messages"]] != ["user"] for row in dev):
        raise ValueError("Dev prompts must be sealed")
    prompts = {row["id"]: row["messages"] for row in dev}
    jobs = {id_: prompts[id_] for id_ in JOBS}

    def grade(outputs, _out):
        candidates = {id_: outputs[id_]["text"] for id_ in jobs}
        completed = subprocess.run(
            ["node", CORPUS, "grade-batch"], check=True, timeout=180, text=True,
            input=json.dumps(candidates), stdout=subprocess.PIPE,
        )
        return json.loads(completed.stdout)

    return trainer_rows, jobs, grade
