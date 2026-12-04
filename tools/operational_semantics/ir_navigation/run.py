"""Ablate bounded active static IR reads during neural Apply."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "training"), str(HERE.parent)]
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_text import parse, reference, render
from tinker_multimodal.pseudo_workspace import digest, location, read, symbols
from tinker_multimodal.semantic_json import observation

RUNS = ROOT / "runs"
DEFAULT = RUNS / "active-ir-navigation"
MAX_TOTAL = 8192
MAX_PLAN = 256
EFFORT = 0.1
MODES = ("none", "whole", "active")
FILTERS = (
    ".d[.a][.b][.c]", ".foo??, .", ".[] | true, false", "[.foo|.bar[][]]",
    "[empty], [0, empty, 1]", "[.a // .b, .b // null // .a, .c[] // .d[], .d[] // .c, .c // .a, .e.a // .c[]]",
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(encode(data) + "\n")
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text())


def context(out):
    manifest = load(out / "manifest.json")
    rows = (out / "inputs.json").read_text()
    if sha(rows) != manifest["inputs_sha256"]:
        raise ValueError("unsound frozen panel")
    trees = {}
    for family, expected in manifest["artifacts"].items():
        source = (out / (family + ".json")).read_text()
        if sha(source) != expected:
            raise ValueError("unsound frozen module")
        tree = restore_module(json.loads(source))
        if digest(parse(render(tree))) != digest(tree):
            raise ValueError("full compact module did not round trip")
        trees[family] = (tree, source)
    return manifest, json.loads(rows), trees


def freeze(args):
    from neural_interpreter import cases

    args.out.mkdir(parents=True, exist_ok=True)
    prior = args.runs / "neural-interpreter-apply"
    frozen = load(prior / "frozen-encoders.json")
    mappings = {lang: frozen[lang + "/qualified"]["sha256"] for lang in ("jq", "pointer")}
    rows = cases(args.runs, "blind")
    jq = [next(r for r in rows if r["language"] == "jq" and r["args"][0] == src) for src in FILTERS]
    pointers = sorted((r for r in rows if r["language"] == "pointer"), key=lambda row: len(encode(row["args"][1])))
    panel = jq + [pointers[0], pointers[3]]
    clean = [{k: row[k] for k in ("id", "language", "args", "repo", "revision")} for row in panel]
    frozen_inputs = encode(clean)
    gold = encode({row["id"]: row["gold"] for row in panel})
    manifest = {
        "inputs_sha256": sha(frozen_inputs), "gold_sha256": sha(gold), "artifacts": mappings,
        "max_total_prompt_and_generated_tokens": MAX_TOTAL, "max_query_tokens": MAX_PLAN,
        "effort": EFFORT, "temperature": 0, "panel_reuse": "Input subset from the previous blind jq and pointer panels. Selection used source syntax and pointer input size only. Earlier artifacts and panel membership are reused.",
    }
    if (args.out / "manifest.json").exists() and load(args.out / "manifest.json") != manifest:
        raise ValueError("frozen test panel changed")
    for lang, value in mappings.items():
        raw = (prior / "ir" / (value + ".json")).read_text()
        if sha(raw) != value:
            raise ValueError("original frozen artifact checksum mismatch")
        (args.out / (lang + ".json")).write_text(raw)
    (args.out / "inputs.json").write_text(frozen_inputs)
    (args.out / "gold.private.json").write_text(gold)
    write(args.out / "manifest.json", manifest)


def catalog(tree):
    return {f"{entry['name']}": entry["node"] for entry in symbols(tree)
            if entry["name"] and entry["name"] != "apply"}


def retrieve(tree, source, paths):
    receipts = []
    for name in paths:
        path = catalog(tree)[name]
        response = read(source, "frozen.lm.pseudo", {"view": "text", "node": path}, 60_000)
        node = location(tree, path)
        expected = render(node)
        text = response["content"]
        if (response.get("truncated") or response["node"] != path or response["view"] != "text"
                or response["nodeSha256"] != digest(node) or text != expected
                or digest(parse(text)) != digest(node)
                or ("bytes" in response and response["bytes"] != len(text.encode()))):
            raise ValueError("retrieved subtree failed content or digest validation")
        receipts.append({"name": name, "node": path, "node_sha256": digest(node),
                         "text_sha256": sha(text), "bytes": len(text.encode()), "text": text})
    return receipts


def task(row):
    contract = ("Execute the jq filter on the input stream. Return a JSON array with its emissions in order."
                if row["language"] == "jq" else
                "Execute the local JSON Pointer on the input document. Return the resolved value as JSON.")
    return contract + "\nProgram:\n" + row["args"][0] + "\nInput:\n" + encode(row["args"][1])


def sample(args):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
    from tinker_js.visible_channel import visible_prefix

    manifest, panel, trees = context(args.out)
    gate = load(args.gate)
    if gate["passed"] is not True:
        raise ValueError("expected gated sampler")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, EFFORT)
    client = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=60)
    protocol = {"manifest": digest(manifest), "checkpoint": gate["checkpoint"], "model": model,
                "code": sha(Path(__file__).read_text()), "modes": list(MODES)}
    marker = args.out / "protocol.json"
    if marker.exists() and load(marker) != protocol:
        raise ValueError("sampling protocol changed")
    write(marker, protocol)
    folder = args.out / "episodes"
    folder.mkdir(exist_ok=True)

    def episode(item):
        mode, row = item
        name = f"{mode}-{sha(row['id'])[:20]}"
        dest = folder / (name + ".json")
        if dest.exists():
            return load(dest)
        tree, source = trees[row["language"]]
        base = task(row)
        final = "\nReturn only the resulting JSON, with no prose."
        journal, reads = [], []
        error = None

        def ask(messages, cap=None):
            model_input = renderer.build_generation_prompt(messages, effort=EFFORT)
            if prefix:
                model_input = tinker.ModelInput.from_ints(model_input.to_ints() + prefix)
            prompt_tokens = int(model_input.length)
            remaining = MAX_TOTAL - sum(r["prompt_tokens"] + r["generated_tokens"] for r in journal) - prompt_tokens
            max_tokens = min(remaining, cap) if cap else remaining
            if max_tokens <= 0:
                raise ValueError("total token budget exhausted")
            response = client.sample(prompt=model_input, num_samples=1, sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences())).result(timeout=160)
            seq = response.sequences[0]
            tokens = list(seq.tokens)
            msg, _ = renderer.parse_response(prefix + tokens)
            _, text = extract_tml_thinking_and_text(msg)
            journal.append({"prompt_sha256": digest(messages), "prompt_tokens": prompt_tokens, "generated_tokens": len(tokens),
                            "max_tokens": max_tokens, "stop": str(seq.stop_reason)})
            if len(tokens) > max_tokens:
                raise ValueError("sampler exceeded contracted token budget")
            return text or ""

        output = None
        try:
            if mode == "active":
                names = catalog(tree)
                question = (base + "\nSelect two or three distinct function names to inspect in the frozen interpreter. "
                            "Choose from: " + encode(list(names)) +
                            ". Return only the JSON array of names. A second call will show their exact static trees; "
                            "there is no program execution or other lookup.")
                messages = [{"role": "user", "content": question}]
                planned = ask(messages, MAX_PLAN)
                chosen = json.loads(planned)
                if (not isinstance(chosen, list) or not 2 <= len(chosen) <= 3
                        or not all(isinstance(n, str) and n in names for n in chosen) or len(set(chosen)) != len(chosen)):
                    raise ValueError("invalid requested symbol selection")
                reads = retrieve(tree, source, chosen)
                supplied = "\n".join(r["name"] + " " + r["text"] for r in reads)
                messages.extend([{"role": "assistant", "content": planned}, {"role": "user", "content":
                    base + "\nUse these exact compact shared lm.pseudo/1 subtrees as static instructions. "
                    "Infer details outside these subtrees from the task.\n" + reference() + "\n" + supplied + final}])
                output = ask(messages)
            else:
                extra = ("\nUse the complete frozen shared lm.pseudo/1 interpreter as static instructions.\n"
                         + reference() + "\n" + render(tree)) if mode == "whole" else ""
                output = ask([{"role": "user", "content": base + extra + final}])
        except Exception as failure:
            error = f"{type(failure).__name__}: {str(failure)[:180]}"
        record = {"id": row["id"], "language": row["language"], "mode": mode, "protocol": digest(protocol),
                  "output": output, "error": error, "journal": journal, "reads": reads}
        write(dest, record)
        print(mode, row["language"], sum(x["prompt_tokens"] + x["generated_tokens"] for x in journal),
              [r["name"] for r in reads], error, flush=True)
        return record

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(episode, [(mode, row) for row in panel for mode in MODES]))


def grade(args):
    manifest, panel, trees = context(args.out)
    protocol = load(args.out / "protocol.json")
    if protocol["manifest"] != digest(manifest):
        raise ValueError("grading protocol and panel disagree")
    raw_gold = (args.out / "gold.private.json").read_text()
    if sha(raw_gold) != manifest["gold_sha256"]:
        raise ValueError("frozen expected outcomes changed")
    gold = json.loads(raw_gold)
    score = {}
    vm_scores = {}
    for family, (tree, _) in trees.items():
        rows = [row for row in panel if row["language"] == family]
        payload = {"artifact": {"format": "lm.pseudo/1", "ir": tree},
                   "programs": [{"mode": "semantic-json", "args": row["args"]} for row in rows]}
        reply = subprocess.run(["node", str(ROOT / "tools/interpreter_encoder/apply.mjs")],
                               capture_output=True, input=encode(payload), text=True, timeout=60, check=True)
        vm_scores[family] = [sum("value" in result and observation(encode(result["value"]).encode())
                                 == observation(gold[row["id"]].encode())
                                 for result, row in zip(json.loads(reply.stdout)["results"], rows, strict=True)), len(rows)]
    outcomes = []
    for mode in MODES:
        for row in panel:
            ep = load(args.out / "episodes" / f"{mode}-{sha(row['id'])[:20]}.json")
            if ep["id"] != row["id"] or ep["mode"] != mode or ep["protocol"] != digest(protocol):
                raise ValueError("episode does not match frozen sampling protocol")
            tree, source = trees[row["language"]]
            reads = ep["reads"]
            if reads != retrieve(tree, source, [r["name"] for r in reads]):
                raise ValueError("received subtree differs from the frozen IR")
            expected = observation(gold[row["id"]].encode())
            actual = None
            if not ep["error"] and ep["journal"][-1]["stop"] == "stop":
                try:
                    actual = observation(ep["output"].strip().encode())
                except ValueError:
                    pass
            prompts = sum(r["prompt_tokens"] for r in ep["journal"])
            generated = sum(r["generated_tokens"] for r in ep["journal"])
            if prompts + generated > MAX_TOTAL:
                raise ValueError("episode exceeded frozen cumulative cap")
            cell = score.setdefault(mode, {}).setdefault(row["language"], {
                "correct": 0, "count": 0, "valid_json": 0, "prompt_tokens": 0, "generated_tokens": 0, "tool_bytes": 0})
            cell["correct"] += int(actual == expected)
            cell["count"] += 1
            cell["valid_json"] += int(actual is not None)
            cell["prompt_tokens"] += prompts
            cell["generated_tokens"] += generated
            cell["tool_bytes"] += sum(r["bytes"] for r in reads)
            outcomes.append({"id": row["id"], "language": row["language"], "mode": mode, "passed": actual == expected,
                             "error": ep["error"], "reads": [{k: v for k, v in r.items() if k != "text"} for r in reads]})
    report = {"manifest": manifest, "protocol": protocol, "machine": vm_scores, "score": score, "outcomes": outcomes}
    write(args.out / "report.json", report)
    print(json.dumps(score, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "sample", "grade"))
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--gate", type=Path, default=RUNS / "eval-v17-tier3c-final-canary-gate/canary_gate.json")
    args = parser.parse_args()
    {"freeze": freeze, "sample": sample, "grade": grade}[args.phase](args)


if __name__ == "__main__":
    main()
