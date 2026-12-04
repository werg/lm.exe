"""Public native jq probes followed by sealed execution of the induced interpreter."""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .grammar_env import GrammarEnv
from .repo_artifact import publish
from .semantic_json import observation
from .transform_cli import invoke
from .pseudo_runner import ROOT, run

KIND = "native_language_probe_encode"


class LanguageProbeEnv(GrammarEnv):
    def __init__(self,row,*,repo_store=None,**kwargs):
        self.repo_store = repo_store
        super().__init__(row,**kwargs)

    def reset(self):
        super().reset()
        if not self.verifier.get("query") or not self.verifier.get("public"):
            raise ValueError("language induction requires public probes and sealed native observations")
        self.messages = [{"role":"user","content":self.row["prompt"]+
            '\nThe public packet has rules.txt, programs.json and inputs.json. Read or search them with repo.read or repo.search. '
            'Run any public filter on any public input with repo.run_test {"program":i,"input":j}. '
            'Use <tool_call> followed by a JSON object with name and arguments and </tool_call>. '
            'You may run at most '+str(self.verifier["probe_budget"])+' native probes. Submit the interpreter source in your final answer.'}]
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    def _tool_run_test(self,args):
        probes = sum(s.tool_name=="repo.run_test" for s in self.history)
        if probes >= self.verifier["probe_budget"]:
            return {"ok":False,"error":"public probe budget exhausted"}
        choices=self.verifier["public"]
        if set(args)!={"program","input"} or any(type(i) is not int or not 0<=i<len(choices) for i in args.values()):
            return {"ok":False,"error":"select indices from the public program and input lists"}
        src=choices[args["program"]]["program"]
        stdin=choices[args["input"]]["input"]
        binary=shutil.which("jq")
        if not binary:return {"ok":False,"error":"jq unavailable"}
        try:
            with open(binary,"rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=self.verifier["jq_sha256"]:
                    raise ValueError("native jq binary differs from evidence")
            code,stdout,stderr,_=invoke(["--ro-bind",binary,"/jq","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
                    "--tmpfs","/tmp","--dev","/dev"],["/jq","-c","--",src],cwd="/tmp",stdin=stdin.encode(),seconds=3)
            if len(stdout)+len(stderr)>self.max_output_chars-500:
                return {"ok":False,"error":"native response exceeds probe budget; select a smaller public input"}
            # Preserve exact decimal text and partial emissions preceding an exception.
            outputs=stdout.decode().splitlines()
            for item in outputs:observation(item.encode())
            return {"ok":True,"program":args["program"],"input":args["input"],"exit":code,
                    "emissions_json":outputs,"stderr":stderr.decode(),"remaining_probes":self.verifier["probe_budget"]-probes-1}
        except (ValueError,OSError) as exc:
            return {"ok":False,"error":str(exc)}

    def _run_final_verification(self,assistant_text):
        src=assistant_text.strip()
        fence=re.fullmatch(r"```(?:javascript|js)?\s*\n(.*?)\n```",src,re.S)
        if fence:src=fence[1]
        cases=self.verifier["query"]
        fmt=self.verifier["interpreter_format"]
        metrics={"submitted_final":True,"score":0.0,"passed":False,"query_programs":len(cases)}
        try:
            if not src or len(src.encode())>16000:raise ValueError("missing or oversized interpreter")
            payload={"format":fmt,"source":src,"programs":[c["arguments"] for c in cases]}
            process=subprocess.run(["node",str(ROOT/"tools/interpreter_encoder/languages/apply.mjs")],
                        input=json.dumps(payload),text=True,capture_output=True,timeout=3*len(cases)+10)
            if process.returncode:
                raise ValueError("interpreter construction failed")
            result=json.loads(process.stdout)
            passed=[]
            for case,out in zip(cases,result["results"],strict=True):
                value=out.get("value")
                passed.append(isinstance(value,list) and observation(json.dumps(value).encode())==observation(case["expected_array"].encode()))
            metrics.update(passed=all(passed),score=sum(passed)/len(cases),matched=sum(passed),reason="ok" if all(passed) else "sealed_semantic_mismatch")
            if all(passed):
                pseudo=fmt=="lm.pseudo/1"
                name="index.ir.json" if pseudo else "index.js"
                with tempfile.TemporaryDirectory() as tmp:
                    tree=Path(tmp)
                    (tree/name).write_text(json.dumps(run("compile",source=src)) if pseudo else src)
                    store=self.repo_store or (self.artifact_dir or self.workspace_dir.parent)/"repo-artifacts"
                    metrics["artifact"]=publish(tree,store,language=fmt,entry=name,build_cmd=[],
                        run_interface={"kind":"pseudo_apply" if pseudo else "library","exports":["apply(filter,inputs)"]})
        except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError) as exc:
            metrics.update(passed=False,score=0.0,reason=str(exc)[:240])
        return metrics
