"""One free-pseudocode teacher sample, two frozen executors and a real swapped dependency."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from free_course import freeze
from paired import ROOT, sample_turn, save, sha, visible_prefix
from shared_vocabulary import package_rows
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.encoder_downstream import ExecutorReply
from tinker_multimodal.free_pseudo import FreeEvaluator, package_text
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.repo_artifact import publish


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--public-schema-check", action="store_true")
    options = args.parse_args()
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    out = ROOT / "runs/free-pseudo-pilot"
    out.mkdir(exist_ok=True, parents=True)
    item = next(i for i in package_rows() if i[0]["id"] == "package-to-ir-is-plain-object")
    row = freeze(item)
    v = row["verifier"]
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    if not gate["passed"]:
        raise ValueError("unqualified frozen checkpoint")
    key = _read_tinker_api_key()
    if not key:
        raise ValueError("no sampling credential")
    os.environ["TINKER_API_KEY"] = key
    model = gate["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    prefix = visible_prefix(renderer, 0)
    service = tinker.ServiceClient()
    current = service.create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)
    base = service.create_sampling_client(base_model=model).result(timeout=90)

    def sample(identity, client, text, cap):
        prompt = renderer.build_generation_prompt([{"role": "user", "content": text}], effort=0)
        if prefix:
            prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
        digest = sha([identity, prompt.to_ints(), cap])
        cached = out / (digest + ".private.json")
        if cached.exists():
            reply = json.loads(cached.read_text())
        else:
            reply = sample_turn(client, renderer, prompt, cap, prefix, 19)
            reply.pop("thinking", None)
            save(cached, reply)
        status = "truncated" if reply["stop_reason"] in {"length", "max_tokens", "max_length"} else "ok"
        return ExecutorReply(reply["visible"], reply["prompt_tokens"], reply["tokens"], status)

    specs = {"executor": (gate["checkpoint"], lambda s: sample(gate["checkpoint"], current, s, 450)),
             "anchor": ("base:" + model, lambda s: sample("base:" + model, base, s, 450))}
    src = item[1]
    writer = ("Write concise, executable-in-the-reader's-head pseudocode for this complete real package. "
              "Represent every module, export, branch, dependency and operation affecting the return value. "
              "The reader will use it with unseen inputs. Return the pseudocode text alone.\n"
              + package_text(src, row["source_entry"]))
    proposed = sample("base:" + model, base, writer, 500)
    if not proposed.text.strip() or proposed.status != "ok":
        raise ValueError("no complete producer artifact")
    contract = v["target_contract"]
    def freeze_text(text):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / contract["entry"]
            path.parent.mkdir(parents=True)
            path.write_text(text)
            return publish(Path(temp), out / "artifacts", **contract)
    candidate = freeze_text(proposed.text)
    dependency = "isobject/index.js"
    reference = freeze_text(src[dependency])
    panel = [*v["public_cases"], *v["private_cases"]]
    alternate = [{"fixture": c["fixture"], "observable": execute("native", src, dependency, c["fixture"])[0]} for c in panel]
    if not any(a["observable"] != b["observable"] for a, b in
               zip(alternate[len(v["public_cases"]):], v["private_cases"], strict=True)):
        raise ValueError("swapped real artifact does not discriminate on concealed inputs")
    evaluator = FreeEvaluator(row, specs["executor"], specs["anchor"], lambda text: len(tokenizer.encode(text)))
    def score(artifact, cases):
        return evaluator.grade(out / "artifacts", artifact, cases)
    if options.public_schema_check:
        prior = json.loads((Path(__file__).parent / "free-pilot-observed.json").read_bytes())
        if candidate != prior["candidate"]:
            raise ValueError("the prompt-only check requires the previously frozen teacher artifact")
        result = score(candidate, v["public_cases"])
        save(out / "public-schema-observed.json", {"artifact": candidate, "task": row["id"], "public": result})
        print(result["passed"])
        return
    report = {"scope": "one training-package diagnostic, frozen sampling only", "task": row["id"],
              "source_commit": row["oss_commit"], "encoder": "base:" + model, "candidate": candidate,
              "candidate_text": proposed.text, "producer_tokens": proposed.output_tokens,
              "reference": reference, "control_source": dependency, "public_cases": len(v["public_cases"]),
              "private_cases": len(v["private_cases"]), "composed": score(candidate, panel),
              "wrong_against_native": score(reference, panel), "wrong_against_own_native": score(reference, alternate)}
    save(out / "observed.json", report)
    print({k: report[k]["passed"] for k in ("composed","wrong_against_native","wrong_against_own_native")})


if __name__ == "__main__":
    main()
