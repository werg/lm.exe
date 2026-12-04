"""Submit real residuals and wrong native bindings through the production repository environment."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import tempfile

from fetch import OUT, sha
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import module_document


def submit(row, candidate, directory):
    code = json.dumps(module_document(json.loads(candidate)), separators=(",", ":"))
    with create_interactive_env(row, max_turns=8, artifact_dir=directory) as env:
        edit = env.step(format_tool_call("repo.edit", {"edits": [
            {"file": "dst://advance.ir.json", "content": code}
        ]})).tool_result
        if not edit["ok"]:
            raise ValueError(edit["error"])
        public = env.step(format_tool_call("repo.run_test", {})).tool_result
        end = env.step("Submit the specialized advance module.")
        return {"public_passed": public.get("passed"), "submission_passed": end.passed,
                "reason": end.metrics.get("reason")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    fonts = defaultdict(list)
    for split in ("train", "dev"):
        with (args.out / (split + ".jsonl")).open() as source:
            for line in source:
                row = json.loads(line)
                fonts[row["font_sha256"]].append(row)
    groups = sorted((group for group in fonts.values() if len(group) >= 2),
                    key=lambda group: group[0]["verifier"]["private_cases"][0]["glyph_count"])
    selected = [groups[0], groups[len(groups)//2], groups[-1]]
    report = []
    for group in selected:
        row = group[0]
        record = {"id": row["id"], "glyphs": row["verifier"]["private_cases"][0]["glyph_count"]}
        for name, candidate in (("matching", row), ("wrong_binding", group[1])):
            h = candidate["expected_artifact_sha256"]
            code = gzip.decompress((args.out / "residuals" / (h+".json.gz")).read_bytes())
            if sha(code) != h:
                raise ValueError("residual content hash mismatch")
            with tempfile.TemporaryDirectory() as work:
                receipt = submit(row, code, Path(work))
            if receipt["submission_passed"] != (name == "matching") or (name == "matching" and not receipt["public_passed"]):
                raise ValueError((row["id"], name, receipt))
            record[name] = {**receipt, "candidate": h}
        report.append(record)
        print(record["id"], record["glyphs"], flush=True)
    (args.out / "submissions.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
