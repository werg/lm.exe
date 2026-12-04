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
        if "reconstruction" in self.verifier:
            parts=self.verifier["reconstruction"]
            if parts["slots"]:
                self.messages[0]["content"] += ("\nRead the public scaffold.js with repo.read, mode file. "
                    "Return a JSON object mapping these names to JavaScript body strings, without surrounding braces: "+
                    ", ".join(parts["slots"])+". The grader installs your bodies into this exact scaffold.")
            self.messages[0]["content"] += (' Test a submission using repo.run_test {"candidate": ANSWER} for public traces. '
                'Private results become available only after final submission.')
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    def _tool_run_test(self,args):
        if set(args)=={"candidate"} and "reconstruction" in self.verifier:
            try:
                source=self._submission(args["candidate"])
                metrics,results=self._evaluate(source,self.verifier["public_checks"])
                cases=self.verifier["public_checks"]
                if not metrics["passed"]:
                    index=next(i for i,ok in enumerate(metrics["matches"]) if not ok)
                    metrics["public_difference"]={"arguments":cases[index]["arguments"],"expected":cases[index]["expected_array"],
                                                   "observed":results[index]}
                metrics.pop("matches")
                return {"ok":True,"candidate_test":True,**metrics}
            except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError) as error:
                return {"ok":False,"error":str(error)[:350]}
        probes = sum(s.tool_name=="repo.run_test" and not (s.tool_result or {}).get("candidate_test") for s in self.history)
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

    def _submission(self,answer):
        from .interpreter_parts import assemble
        src=answer.strip() if isinstance(answer,str) else answer
        if isinstance(src,str):
            fence=re.fullmatch(r"```(?:javascript|js|json)?\s*\n(.*?)\n```",src,re.S)
            if fence:src=fence[1]
        parts=self.verifier.get("reconstruction")
        if parts and parts["slots"]:
            return assemble(self.verifier["workspace_files"]["scaffold.js"],parts["slots"],src)
        if not isinstance(src,str):raise ValueError("expected complete interpreter source")
        return src

    def _evaluate(self,src,cases):
        if not src or len(src.encode())>16000:raise ValueError("missing or oversized interpreter")
        payload={"format":self.verifier["interpreter_format"],"source":src,"programs":[c["arguments"] for c in cases]}
        process=subprocess.run(["node",str(ROOT/"tools/interpreter_encoder/languages/apply.mjs")],
                    input=json.dumps(payload),text=True,capture_output=True,timeout=3*len(cases)+10)
        if process.returncode:raise ValueError("interpreter construction failed")
        result=json.loads(process.stdout)
        passed=[]
        for case,out in zip(cases,result["results"],strict=True):
            value=out.get("value")
            passed.append(isinstance(value,list) and observation(json.dumps(value).encode())==observation(case["expected_array"].encode()))
        reached=[ok for case,ok in zip(cases,passed) if case.get("affected",True)]
        regressions=sum(not ok for case,ok in zip(cases,passed) if not case.get("affected",True))
        if not reached:raise ValueError("no query exercises this interpreter component")
        return {"passed":all(passed),"score":0.0 if regressions else sum(reached)/len(reached),"matched":sum(passed),
                "affected_matched":sum(reached),"affected_cases":len(reached),"regressions":regressions,"matches":passed,
                "reason":"ok" if all(passed) else "semantic_mismatch"},result["results"]

    def _run_final_verification(self,assistant_text):
        cases=self.verifier["query"]
        fmt=self.verifier["interpreter_format"]
        metrics={"submitted_final":True,"score":0.0,"passed":False,"query_programs":len(cases)}
        try:
            src=self._submission(assistant_text)
            public=self.verifier.get("public_checks",[])
            assessment,_=self._evaluate(src,public+cases)
            matches=assessment.pop("matches")
            public_ok=all(matches[:len(public)])
            public_regressions=sum(not ok for c,ok in zip(public,matches[:len(public)],strict=True)
                                   if not c.get("affected",True))
            sealed=matches[len(public):]
            affected=[passed for c,passed in zip(cases,sealed,strict=True) if c.get("affected",True)]
            regressions=sum(not passed for c,passed in zip(cases,sealed,strict=True) if not c.get("affected",True))
            if not affected:raise ValueError("no sealed query exercises this component")
            # A final artifact must retain the public behavior after its last edit.
            assessment.update(passed=all(matches),public_passed=public_ok,matched=sum(sealed),
                          affected_matched=sum(affected),affected_cases=len(affected),regressions=regressions,
                          public_regressions=public_regressions,
                          score=sum(affected)/len(affected) if not (public_regressions or regressions) else 0.0)
            metrics.update(assessment)
            if metrics["passed"]:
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
