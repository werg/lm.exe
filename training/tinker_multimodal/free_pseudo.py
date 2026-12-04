"""Grade a free-form pseudocode tree by independent neural execution in fresh worlds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from .downstream_package import verify_downstream
from .encoder_downstream import date_guide, package_inputs
from .repo_artifact import checkout

LANGUAGE = "lm.pseudo/free"
INTERFACE = {"kind": "pseudo_apply", "exports": ["commonjs"]}


def package_text(files, entry):
    # JSON string quoting gives unambiguous module boundaries, including for embedded delimiters.
    return json.dumps({"entry": entry, "files": files}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def prompt(package, fixture, form):
    inputs = json.dumps(package_inputs(fixture), ensure_ascii=True, separators=(",", ":"))
    return (f"Predict the result of this complete {form} package on the ordered calls in the described filesystem "
            "with root mode 448 and umask 022. Derive the observation in text. The package files are mounted "
            "separately from the observed world. A callback or promise is awaited. Use saveAs for a slot "
            'and receiver to call the stored value. Return only {"calls":[...],"world":[...],"root_mode":448}. '
            'world is an array of final entries and is [] when the initial world is empty and no files change. '
            'Each call yields {"return":value} or {"error":{"name":...,"message":...,"code":... if present}}. '
            'Use {"$undefined":true} for undefined. Include every final file, directory and symlink, '
            "with exact paths, modes, and contents." + date_guide(fixture, inputs) + "\nPackage: " + package + "\nInitial world and calls: " + inputs)


def validate(row):
    v = row["verifier"]
    contract = v["target_contract"]
    if (v["kind"] != "repo_transform_cli" or contract["language"] != LANGUAGE or contract["build_cmd"]
            or contract["run_interface"] != INTERFACE or not contract["entry"].endswith(".pseudo")):
        raise ValueError("invalid free pseudocode encoder contract")
    keys = []
    for side in ("public_cases", "private_cases"):
        if not v[side]:
            raise ValueError("both public and concealed native worlds are required")
        cases = set()
        for case in v[side]:
            fx = case["fixture"]
            cases.add(json.dumps(package_inputs(fx), sort_keys=True, allow_nan=False))
            text = json.dumps(case["observable"], allow_nan=False)
            verify_downstream({"verifier": {"expected_json": text}}, text)
        keys.append(cases)
    if keys[0] & keys[1]:
        raise ValueError("public and concealed inputs overlap")
    if row["source_entry"] not in row["source_files"] or not set(row["source_files"]) <= v["workspace_files"].keys():
        raise ValueError("incomplete source closure")


def read_artifact(root, entry):
    files = {}
    total = 0
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError("free pseudocode expects plain text modules and assets")
        if p.is_file():
            total += p.stat().st_size
            if total > 4 * 1024 * 1024:
                raise ValueError("free pseudocode exceeds the artifact text limit")
            files[p.relative_to(root).as_posix()] = p.read_bytes().decode("utf8")
    if not files.get(entry, "").strip():
        raise ValueError("missing free pseudocode entry")
    return package_text(files, entry)


class PagedPackageExecutor:
    """Apply a frozen sampler to a read-only package, paging through large trees as needed."""
    def __init__(self, arms):
        self.arms = arms
        self.cache = {}

    def sample(self, role, text):
        identity, sampler = self.arms[role]
        key = identity, hashlib.sha256(text.encode()).hexdigest()
        if key not in self.cache:
            start = time.monotonic()
            reply = sampler(text)
            item = reply, {"checkpoint": identity, "prompt_sha256": key[1],
                           "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                           "status": reply.status, "seconds": time.monotonic() - start}
            if reply.status == "unavailable":
                return item
            self.cache[key] = item
        return self.cache[key]

    def apply(self, role, package, fixture, form, *, guide="", max_turns=24, direct_text=None):
        from .encoder_downstream import ExecutorReply
        from .large_repo_env import parse_tool_call
        from tinker_py.codebase import serve_code_load, serve_code_search

        if not 1 <= max_turns <= 24:
            raise ValueError("paged Apply allows 1 through 24 turns")
        preface = guide + "\n" if guide else ""
        reply, metrics = self.sample(role, direct_text if direct_text is not None else preface + prompt(package, fixture, form))
        if reply.status != "context_limit":
            return reply, metrics
        tree = json.loads(package)
        files, entry = tree["files"], tree["entry"]
        names = sorted(files)
        def listing(start):
            return {"files": names[start:start + 32], "total": len(names), "next": start + 32
                    if start + 32 < len(names) else None}
        def fetch(requests):
            return serve_code_load(files, requests, max_response_bytes=4200)

        header = (preface + prompt("available through repo.read", fixture, form) +
                  "\nUse <tool_call> on its own line, then a JSON object with name and arguments, then "
                  "</tool_call>. repo.read accepts requests with path, mode=file, maxBytes and nextCursor "
                  "continuation in cursor. repo.list accepts offset. repo.search takes query, optional glob and maxResults. "
                  "Each long-line search hit has a loadRequest for its matching byte range. context.handover accepts a state note. "
                  "The read-only files persist across handovers. Submit the final observation as JSON.\n" +
                  json.dumps({"entry": entry, "directory": listing(0)}))
        history = [json.dumps(fetch([{"path": entry, "mode": "file", "maxBytes": 2400}]))]
        total_in = total_out = pages = resets = 0
        elapsed = 0.0
        for turn in range(max_turns):
            answer, meter = self.sample(role, header + "\n" + "\n".join(history))
            if answer.status != "context_limit":
                total_in += answer.input_tokens
                total_out += answer.output_tokens
                elapsed += meter["seconds"]
            if answer.status != "ok":
                if answer.status == "context_limit" and len(history) > 2:
                    history = history[-2:]
                    resets += 1
                    continue
                break
            try:
                tool = parse_tool_call(answer.text)
            except ValueError:
                tool = None
            if not tool:
                break
            name, args = tool
            if name == "repo.read":
                response = fetch(args.get("requests", [args]))
                pages += len(response)
            elif name == "repo.search":
                response = serve_code_search(files, args, max_response_bytes=4200)
            elif name == "repo.list" and type(args.get("offset", 0)) is int:
                response = listing(max(0, args.get("offset", 0)))
            elif name == "context.handover" and isinstance(args.get("state"), str):
                history = [json.dumps({"state": args["state"][:4000]})]
                resets += 1
                continue
            else:
                response = {"error": "expected repo.read, repo.search, repo.list, context.handover, or final JSON"}
            history.extend([answer.text, json.dumps(response, ensure_ascii=True)])
        else:
            answer = ExecutorReply("", status="turn_limit")
        result = ExecutorReply(answer.text, total_in, total_out, answer.status)
        return result, {**meter, "status": result.status, "input_tokens": total_in,
                        "output_tokens": total_out, "seconds": elapsed, "paged": True,
                        "turns": turn + 1, "read_pages": pages + 1, "context_resets": resets}


class FreeEvaluator(PagedPackageExecutor):
    """One encoder episode; keep only frozen, identity-bound downstream observations."""
    def __init__(self, row, executor, anchor, count_tokens):
        validate(row)
        if executor[0] == anchor[0]:
            raise ValueError("independent frozen executor identities required")
        self.row = row
        super().__init__({"executor": executor, "anchor": anchor})
        self.count_tokens = count_tokens
        files = row["verifier"]["workspace_files"]
        self.source = package_text({k: files[k] for k in row["source_files"]}, row["source_entry"])

    def grade(self, store, handle, cases):
        with checkout(store, handle["artifact_id"]) as (descriptor, root):
            if descriptor != handle or any(descriptor[k] != v for k, v in self.row["verifier"]["target_contract"].items()):
                raise ValueError("free pseudocode artifact contract mismatch")
            package = read_artifact(root, descriptor["entry"])
        records = []
        correct = True
        speed_pairs = []
        for case in cases:
            expected = {"verifier": {"expected_json": json.dumps(case["observable"], allow_nan=False)}}
            fx = case["fixture"]
            record = {}
            for role in self.arms:
                reply, metrics = self.apply(role, package, fx, LANGUAGE)
                grade = verify_downstream(expected, reply.text) if reply.status == "ok" else {"passed": False}
                record[role] = {**metrics, **grade}
                if reply.status == "unavailable":
                    return {"passed": False, "reason": "sampler_unavailable", "cases": [*records, record]}
                correct &= grade["passed"]
            records.append(record)
        source_size = self.count_tokens(self.source)
        size = self.count_tokens(package)
        result = {"passed": correct, "reason": "ok" if correct else "neural_execution_mismatch",
                  "verified_cases": sum(all(r[a]["passed"] for a in self.arms) for r in records),
                  "cases": records, "source_tokens": source_size, "artifact_tokens": size}
        if correct:
            for case, record in zip(cases, records, strict=True):
                expected = {"verifier": {"expected_json": json.dumps(case["observable"], allow_nan=False)}}
                reply, metrics = self.apply("executor", self.source, case["fixture"], "source-language")
                good = reply.status == "ok" and verify_downstream(expected, reply.text)["passed"]
                record["raw_source"] = {**metrics, "passed": good}
                if good and reply.output_tokens > 0:
                    speed_pairs.append((record["executor"]["output_tokens"], reply.output_tokens))
            size_bonus = 0.25 * min(0.90, max(0.0, 1 - size / max(source_size, 1)))
            speed_bonus = 0.0
            if len(speed_pairs) == len(cases):
                ratio = sum(a for a, _ in speed_pairs) / sum(b for _, b in speed_pairs)
                speed_bonus = 0.25 * min(0.85, max(-0.2, 1 - ratio))
            result["performance"] = {"bonus": size_bonus + speed_bonus, "compression_bonus": size_bonus,
                                     "execution_token_bonus": speed_bonus, "matched_raw_baselines": len(speed_pairs)}
        return result
