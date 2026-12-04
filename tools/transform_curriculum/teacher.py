"""Generate one-shot translations, offer public native feedback, and export verified train-only actions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

from build import ROOT, atomic
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_source_pages import read_source, source_read_budget
from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text
from tinker_js.likelihood_opsd_rl import detect_repetition_loop, detect_token_repetition_loop


def visible_prefix(renderer, effort):
    # Derive the role/channel header from this installed renderer. The two
    # completions must diverge exactly at the start of visible text.
    from os.path import commonprefix
    messages = [{"role":"user","content":"Translate."}]
    before = renderer.build_generation_prompt(messages, effort=effort).to_ints()
    candidates = []
    for sentinel in ("hello", "zero"):
        rendered, _ = renderer.build_supervised_example(messages + [{"role":"assistant","content":sentinel}], effort=effort)
        tokens = rendered.to_ints()
        if tokens[:len(before)] != before:
            raise ValueError("renderer generation and supervised prefixes differ")
        candidates.append(tokens[len(before):])
    prefix = commonprefix(candidates)
    if not prefix or renderer.tokenizer.decode(prefix) != "<|message_model|><|content_text|>":
        raise ValueError("unsupported visible channel framing")
    return prefix


def generate(row, args, sampler, renderer, protocol):
    task_dir = args.output / row["id"]
    task_dir.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps([protocol, row], sort_keys=True).encode()).hexdigest()
    marker = task_dir/"protocol"
    if marker.is_file() and marker.read_text() != identity:
        raise ValueError(f"{row['id']}: existing results have a different protocol")
    atomic(marker, identity)
    final_path = task_dir/"result.json"
    if final_path.exists():
        return json.loads(final_path.read_text())
    files = row["verifier"]["workspace_files"]
    sources = row.get("source_files", [row["source_entry"]])
    with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
        row, artifact_dir=Path(tmp), repo_store=args.output/"artifacts", max_turns=source_read_budget(files[path] for path in sources)+3*args.rounds+2
    ) as env:
        contract = row["verifier"]["target_contract"]
        entry = contract["entry"]
        source_view = "\n".join(f"File {path}\n{files[path]}" for path in sources)
        messages = [{"role": "user", "content": row["prompt"] + "\n" + source_view +
                     "\nTrusted build command: " + json.dumps(contract["build_cmd"]) +
                     f"\nRespond with complete source for {entry}. Use only the offline standard library."}]
        # A replay can only teach a source view that the student actually received.
        for path in sources:
            read_source(env, path, files[path])
        attempts = []
        import tinker
        for n in range(args.rounds):
            path = task_dir/f"generation-{n}.json"
            if path.exists():
                generation=json.loads(path.read_text())
            else:
                prompt=renderer.build_generation_prompt(messages,effort=args.effort)
                prefix = protocol["visible_prefix"]
                if prefix:
                    prompt = tinker.ModelInput.from_ints(prompt.to_ints() + prefix)
                if int(prompt.length)+args.tokens+16 > 65536:
                    raise ValueError(f"source and generation do not fit: {int(prompt.length)}")
                sample=sampler.sample(prompt=prompt,num_samples=1,sampling_params=tinker.SamplingParams(
                    max_tokens=args.tokens,temperature=0,stop=renderer.get_stop_sequences())).result()
                seq=sample.sequences[0]
                tokens=list(seq.tokens)
                msg,parsed=renderer.parse_response(prefix + tokens)
                thinking,visible=extract_tml_thinking_and_text(msg)
                generation={"visible":visible,"stop":str(seq.stop_reason),"parsed":bool(parsed),"tokens":len(tokens),
                            "prompt_tokens":int(prompt.length), "loop":bool(detect_repetition_loop(thinking or "")["is_loop"] or
                            detect_repetition_loop(visible or "")["is_loop"] or detect_token_repetition_loop(tokens)[0])}
                atomic(path,json.dumps(generation))
            response=generation["visible"].strip()
            fence=re.fullmatch(r"```(?:c|C|cpp|go)?\s*\n(.*?)\n```",response,re.S)
            code=fence.group(1) if fence else response
            if generation["tokens"] >= args.tokens or not code or generation["loop"]:
                public={"passed":False,"reason":"truncation, repetition, or empty source"}
            else:
                res=env.step(format_tool_call("repo.edit",{"edits":[{"file":"dst://"+entry,"content":code+"\n"}]}))
                if not res.tool_result["ok"]:
                    raise ValueError(res.tool_result["error"])
                public=env.step(format_tool_call("repo.run_test",{})).tool_result
            attempts.append({"round":n+1,"public_passed":public["passed"],"public_reason":public.get("reason"),
                             "tokens":generation["tokens"],"loop":generation["loop"]})
            if public["passed"] or n+1 == args.rounds:
                break
            # Only public build errors and source-native public differences are fed back.
            messages.extend([{"role":"assistant","content":response},
                             {"role":"user","content":"Public verification: "+json.dumps({k:public[k] for k in
                              ("reason","mismatch","public_diff") if k in public})+f"\nReturn complete corrected source for {entry}."}])
        result={"id":row["id"],"split":row["split"],"passed":False,"attempts":attempts,"protocol":protocol}
        if public["passed"]:
            final=env.step("Submit the verified target repository.")
            result.update(passed=final.passed,reason=final.metrics["reason"],artifact=final.metrics.get("artifact"))
            if final.passed and row["split"]=="train":
                replay={"id":row["id"]+"-verified-port","task_id":row["id"],"split":"train","passed":True,
                        "source":"native_verified_teacher_port","language":row["language"],"oss_repo":row["oss_repo"],
                        "oss_commit":row["oss_commit"],"oss_license":row["oss_license"],"artifact":result["artifact"],
                        "messages":env.messages}
                atomic(task_dir/"train.json",json.dumps(replay))
        atomic(final_path,json.dumps(result,indent=2))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--base",action="store_true")
    parser.add_argument("--checkpoint",help="explicit sampler for a separately labeled specialist comparison")
    parser.add_argument("--tokens",type=int,default=8192)
    parser.add_argument("--effort",type=float,default=0.0)
    parser.add_argument("--visible-channel",action="store_true",help="start the separately labeled teacher in the rendered visible assistant channel")
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    gate=json.loads((ROOT/"runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("missing gated baseline")
    model=gate["model"]
    renderer=renderers.get_renderer(model_info.get_recommended_renderer_name(model),tokenizer_utils.get_tokenizer(model))
    client=tinker.ServiceClient()
    ck=args.checkpoint or gate["checkpoint"]
    sampler=(client.create_sampling_client(base_model=model) if args.base else
             client.create_sampling_client(model_path=ck)).result()
    protocol={"checkpoint":model if args.base else ck,"rounds":args.rounds,"tokens":args.tokens,"effort":args.effort,
              "visible_prefix":visible_prefix(renderer,args.effort) if args.visible_channel else [],
              "teacher_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    rows=[json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    def run(row):
        try:
            result=generate(row,args,sampler,renderer,protocol)
        except Exception as exc:
            result={"id":row["id"],"passed":False,"worker_error":str(exc)}
        print(result["id"],result["passed"],result.get("worker_error",result.get("reason","public failure")),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run,rows))
    args.output.mkdir(parents=True,exist_ok=True)
    atomic(args.output/"results.jsonl","".join(json.dumps(r)+"\n" for r in results))
    if rows and all(r["split"]=="train" for r in rows):
        atomic(args.output/"train.jsonl","".join((args.output/r["id"]/"train.json").read_text()+"\n"
               for r in results if r["passed"] and (args.output/r["id"]/"train.json").exists()))
    print(sum(r["passed"] for r in results),"/",len(results),flush=True)
    return int(any("worker_error" in r for r in results))


if __name__=="__main__":
    raise SystemExit(main())
