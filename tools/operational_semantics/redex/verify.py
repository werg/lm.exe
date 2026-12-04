"""Audit grading on every published native witness, including genuinely non-unique reductions."""
from collections import Counter
import json

from collect import HERE, ROOT, canonical, sha
from tinker_multimodal.semantic_json import verify_neural_apply


def main():
    directory = ROOT / "runs/r6rs-operational"
    raw = (directory / "train.jsonl").read_bytes()
    receipt = json.loads((directory / "report.json").read_bytes())
    if receipt["exports"]["train"] != sha(raw):
        raise ValueError("row digest differs from the native receipt")
    control = Counter()
    witnesses = {r["index"]: r for line in (directory / "observations.jsonl").read_text().splitlines()
                 if "guest" in (r := json.loads(line))}
    branches = 0
    for line in raw.splitlines():
        row = json.loads(line)
        gold = json.loads(row["verifier"]["expected_json"])
        witness = witnesses[row["upstream_case"]]
        branches += any(step["choices"] > 1 for step in witness["trace"])
        def check(name, value, wanted):
            if verify_neural_apply(row, canonical(value))["passed"] != wanted:
                raise ValueError(f"{row['id']}: failed {name}")
            control[name] += 1
        check("native", gold, True)
        check("permuted_sets", {k: list(reversed(v)) for k, v in gold.items()}, True)
        if gold["first_rules"]:
            check("missing_rule", {**gold, "first_rules": gold["first_rules"][1:]}, False)
        check("missing_outcome", {**gold, "allowed_values": gold["allowed_values"][1:]}, False)
        if len(gold["allowed_values"]) > 1:
            check("single_concrete_run", {**gold, "allowed_values": [witness["native"]]}, False)
        if gold["allowed_values"] and gold["allowed_values"][0]:
            wrong = json.loads(canonical(gold))
            first = wrong["allowed_values"][0][0]
            wrong["allowed_values"][0][0] = str(first)
            check("string_in_place_of_scalar", wrong, False)
    result = {k: v for k, v in receipt.items() if k != "excluded"}
    result.update(grader=dict(control), branch_witnesses=branches, excluded_cases=len(receipt["excluded"]))
    (HERE / "observed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(canonical(dict(control)))


if __name__ == "__main__":
    main()
