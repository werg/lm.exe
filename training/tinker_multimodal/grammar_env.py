"""Read-only, paged grammar navigation with native-verified structural targets."""
import copy
import json
from pathlib import Path
import re

from tinker_py.repo_pages import page_view
from .large_repo_env import LargeRepoExecLoopEnv

KIND = "grammar_rule_navigation"


def symbols(rule):
    found, pending = set(), [rule]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if node.get("type") == "SYMBOL" and isinstance(node.get("name"), str):
                found.add(node["name"])
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return sorted(found)


def grammar_page(source, rel, request, budget):
    grammar = json.loads(source)
    mode = request["mode"]
    rules = grammar["rules"]
    if mode == "symbol":
        name = request.get("name") or request.get("symbol")
        if not isinstance(name,str) or name not in rules:
            return {"error":"unknown grammar rule"}
        content = json.dumps(rules[name], ensure_ascii=False, separators=(",",":"))
    elif mode == "outline":
        content = "\n".join(sorted(rules))
    else:
        return {"error":"use outline to list grammar rules or symbol with a rule name"}
    return page_view({"path":rel, "mode":mode, "content":content}, request,source,budget) or {"error":"response budget too small"}


class GrammarEnv(LargeRepoExecLoopEnv):
    def reset(self):
        super().reset()
        self.messages = [{"role":"user","content":self.row["prompt"]+
            '\nThe upstream grammar is in src/grammar.json. Use repo.read with mode "outline" for the rule index, '
            'or mode "symbol" and name for one rule. Page with maxBytes and nextCursor. '
            'Batch views with requests. Submit the JSON array as the final answer. '
            'For tools use <tool_call> followed by {"name":"repo.read","arguments":{...}} and </tool_call>.'}]
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    def _tool_edit(self, args):
        return {"ok":False,"error":"grammar specifications are read-only"}

    def _tool_run_test(self, args):
        return {"ok":False,"error":"submit the requested symbol names to grade the inspection"}

    def _run_final_verification(self, assistant_text):
        text = assistant_text.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```",text,re.S)
        try:
            answer = json.loads(fenced[1] if fenced else text)
        except ValueError:
            answer = None
        passed = answer == self.verifier["expected"]
        return {"passed":passed,"score":float(passed),"submitted_final":True,
                "reason":"ok" if passed else "incorrect_rule_references",**self.navigation_metrics()}
