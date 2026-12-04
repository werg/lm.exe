import json
from pathlib import Path
import runpy


def test_new_wave_keeps_prior_split_lineage_reserved(tmp_path):
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "tools/assemble-wave52e.py")
    )

    def row(uid, repo, split):
        return {"id": uid, "split": split, "metadata": {"oss_repo": repo}}

    def write(name, rows):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    write(
        "curriculum-v17/wave52_balanced_bridge_train.jsonl",
        [row("old-train", "team/alpha", "train")],
    )
    write("curriculum-v17/wave52_balanced_vloop_train.jsonl", [])
    write("wave52d-assembled/eval.jsonl", [row("old-eval", "team/beta", "eval")])
    write(
        "wave52e-native-reactive/eval.jsonl",
        [
            row("wrong-eval", "team/alpha", "eval"),
            row("good-eval", "team/gamma", "eval"),
        ],
    )
    write(
        "wave52e-browser-rich/train.jsonl",
        [
            row("wrong-train", "team/beta", "train"),
            row("wrong-new-train", "team/gamma", "train"),
            row("good-train", "team/delta", "train"),
        ],
    )
    output = tmp_path / "out"
    result = module["prepare"](tmp_path, output)

    assert json.loads((output / "eval.jsonl").read_text())["id"] == "good-eval"
    assert json.loads((output / "train.jsonl").read_text())["id"] == "good-train"
    assert {item["id"] for item in result["rejected"]} == {
        "wrong-eval",
        "wrong-train",
        "wrong-new-train",
    }
