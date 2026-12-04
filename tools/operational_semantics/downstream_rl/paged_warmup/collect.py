"""Teach the actual paged executor search, module reads, cursor use, and native final observations."""
from collections import Counter
import argparse
import json
import re
from pathlib import Path
import sys

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import ExecutorReply
from tinker_multimodal.free_pseudo import PagedPackageExecutor, package_text
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.pseudo_notation import restore_module
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import ROOT
from tinker_multimodal.pseudo_text import reference, render
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.round1_mastery import digest, wire

sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from ledger import lineages, require_training_lineages


def public_inputs(row):
    """The large-package collector uses stateless authored assertions, grouped by source file."""
    seen = set()
    for case in row["verifier"]["public_cases"]:
        if case["observable"]["world"] or set(case["fixture"]) != {"calls"}:
            raise ValueError("this collector requires the upstream stateless single-assertion convention")
        for call, authored, outcome in zip(case["fixture"]["calls"], case["upstream_fixtures"],
                                           case["observable"]["calls"], strict=True):
            identity = wire(call)
            if identity in seen:
                continue
            seen.add(identity)
            yield {"calls": [call]}, authored, {"calls": [outcome], "world": [], "root_mode": 448}


def episode(row, modules, fixture, provenance, expected, artifact):
    entry = row["source_entry"]
    source = {p: row["verifier"]["workspace_files"][p] for p in row["source_files"]}
    native, _ = execute("native", source, entry, fixture)
    trace = []
    machine, _ = execute("pseudo", modules, entry, fixture, trace=trace)
    target = {"verifier": {"expected_json": wire(expected)}}
    if not all(verify_downstream(target, wire(actual))["passed"] for actual in (machine, native)):
        raise ValueError("fresh isolated single invocation failed an authored assertion")
    called = trace[0]["calledModules"]
    if not called or len(trace[0]["modules"]) < 50:
        raise ValueError("missing invoked module trace or large initialized package")
    method = fixture["calls"][0]["method"]
    hint = (f"Runtime initialized {len(trace[0]['modules'])} modules. Functions invoked during the external call "
            f"came from {', '.join(called)}. The running totals after the call were {trace[0]['calls']} invocations "
            f"and {trace[0]['caught']} caught exceptions.")
    files = {path: render(ir) for path, ir in modules.items()}
    messages = []
    # A transpiler can define hundreds of re-export getters in its package entry.
    # Follow the getter and its actual import binding without reading unrelated exports.
    getter = "$exports,@" + method + ",object("
    linked_entry = entry in called and len(files[entry]) > 20000 and getter in files[entry]
    pending = [p for p in called if p != entry or not linked_entry]
    inspected = {}
    action = None
    binding = None

    def teacher(prompt):
        nonlocal action, binding
        if not messages and "available through repo.read" not in prompt:
            # This course explicitly rehearses the paged interface. Raw package text is withheld.
            return ExecutorReply("", status="context_limit")
        response = json.loads(prompt.splitlines()[-1])
        cursor = None
        if action == "read":
            result, = response
            path = pending[0]
            if result.get("path") != path or "error" in result:
                raise ValueError("recorded read did not load the requested module")
            inspected[path] = inspected.get(path, "") + result["content"]
            cursor = result.get("nextCursor")
            if not cursor:
                if inspected[path] != files[path]:
                    raise ValueError("paginated module reconstruction differs from its artifact bytes")
                pending.pop(0)
        if not messages:
            action = "search"
            text = format_tool_call("repo.search", {"query": getter if linked_entry else method, "glob": entry, "pathPrefix": entry, "caseSensitive": True, "maxResults": 2})
        elif action == "search" and not response.get("matches"):
            raise ValueError("export search missed the published entry")
        elif action in {"search", "search_import"} and linked_entry:
            hit = response["matches"][0]
            if hit["path"] != entry or "loadRequest" not in hit:
                raise ValueError("missing entry span for re-export")
            action = "read_import" if action == "search_import" else "read_getter"
            text = format_tool_call("repo.read", hit["loadRequest"])
        elif action == "read_getter":
            page = response[0]["content"].split(getter, 1)
            match = re.search(r"return\(member\(\$([\w$]+),@default\)\)", page[1]) if len(page) == 2 else None
            if not match:
                raise ValueError("entry getter binding unavailable in retrieved bytes")
            binding = "binding:&" + match[1] + ",value:"
            action = "search_import"
            text = format_tool_call("repo.search", {"query": binding, "glob": entry, "pathPrefix": entry, "caseSensitive": True, "maxResults": 1})
        elif action == "read_import" and (binding not in response[0]["content"] or
                                         "call($require" not in response[0]["content"].split(binding, 1)[1][:150]):
            raise ValueError("retrieved binding omits its module import")
        elif pending:
            action = "read"
            request = {"path": pending[0], "mode": "file", "maxBytes": 2300}
            if cursor:
                request["cursor"] = cursor
            text = format_tool_call("repo.read", request)
        else:
            action = "submit"
            text = wire(native)
        messages.append((prompt, text, action))
        return ExecutorReply(text)
    executor = PagedPackageExecutor({"teacher": ("deterministic-privileged-reference", teacher)})
    reply, meter = executor.apply("teacher", package_text(files, entry), fixture, "lm.pseudo/1",
                                  guide=reference(compact_data=True))
    if (reply.status != "ok" or pending or not verify_downstream(target, reply.text)["passed"]
            or meter["turns"] != len(messages)):
        raise ValueError("paged execution did not finish in its charged turn budget")
    case = digest(wire([artifact, fixture]).encode())
    examples = []
    for i, (prompt, text, step) in enumerate(messages):
        rec = {k: row[k] for k in ("oss_repo", "oss_commit", "oss_license", "provenance", "split", "language")}
        rec.update(id=f"paged-apply/{case}/{i}", track="executor_sft_opsd", operation=step, passed=True,
                   parent_task_id=row["id"], artifact_id=artifact, mechanistic_trace=hint, upstream_fixture=provenance,
                   messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": text, "train": True}])
        if step == "submit":
            rec["verifier"] = {"kind": "neural_package_apply", "expected_json": text}
        if hint in prompt or "<mechanistic_trace>" not in build_privileged_hint_text(row=rec, messages=rec["messages"], turn_msg_index=1):
            raise ValueError("privileged OPSD trace is missing or exposed to the student")
        examples.append(rec)
    return examples, {"artifact": artifact, "method": method, "initialized": len(trace[0]["modules"]),
                      "invoked_files": called, "entry_getter_and_import_spans": linked_entry, "read_pages": meter["read_pages"], "turns": len(messages)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "runs/large-ir-train/release-typed")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/paged-apply-warmup")
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    release = json.loads((opts.release / "report.json").read_bytes())
    raw = (opts.release / "train.jsonl").read_bytes()
    if digest(raw) != release["exports"]["train"]:
        raise ValueError("source release digest differs")
    rows, records, omitted = [], {}, {}
    for task in map(json.loads, raw.splitlines()):
        if task["split"] != "train":
            raise ValueError("held source")
        require_training_lineages(lineages(task), task)
        name = task["oss_repo"].rsplit("/", 1)[-1]
        artifact = release["packages"][name]["artifact"]["artifact_id"]
        with checkout(opts.release / "artifacts", artifact) as (_, tree):
            modules = {p.relative_to(tree).as_posix().removesuffix(".ir.json"): restore_module(json.loads(p.read_bytes()))
                       for p in tree.rglob("*.ir.json")}
        for fx, source, expected in public_inputs(task):
            key = name + "/" + fx["calls"][0]["method"] + "/" + digest(wire(fx).encode())[:16]
            try:
                views, record = episode(task, modules, fx, source, expected, artifact)
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                omitted[key] = str(exc)[:300]
                continue
            records[key] = record
            rows.extend(views)
    if not rows:
        raise ValueError(f"no paged reference trajectories qualified: {omitted}")
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    model = json.loads((ROOT / "tools/operational_semantics/downstream_rl/free-phase-defaults.json").read_bytes())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    sizes = [renderer.build_generation_prompt(r["messages"][:1], effort=0).length for r in rows]
    if max(sizes) + 1500 > 65536:
        raise ValueError("reference does not fit the real executor context budget")
    raw = "".join(wire(r) + "\n" for r in rows).encode()
    report = {"exports": {"train": digest(raw)}, "rows": len(rows), "episodes": len(records),
              "upstream_source_sha256": release["exports"]["train"], "max_rendered_input_tokens": max(sizes),
              "actions": Counter(r["operation"] for r in rows), "records": records, "excluded": omitted}
    (opts.out / "train.jsonl").write_bytes(raw)
    (opts.out / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))


if __name__ == "__main__":
    main()
