import json
import unittest

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call
from tinker_multimodal.pseudo_notation import module_document, restore_module


class PseudoWorkspaceTest(unittest.TestCase):
    def test_scoped_navigation_and_atomic_stale_edit(self):
        tree = {"format":"lm.pseudo/1","body":[{"op":"define","name":"call","arrow":False,"params":[],
                "body":{"op":"block","body":[{"op":"return","value":{"op":"literal","value":2}}]}}]}
        file = "src/index.ir.json"
        row = {"verifier":{"workspace_files":{file: json.dumps(module_document(tree))}}}
        with LargeRepoExecLoopEnv(row,max_turns=15) as env:
            def tool(name, args):
                return env.step(format_tool_call(name,args)).tool_result
            def read(node,view):
                return tool("repo.read",{"path":file,"mode":"ir","view":view,"node":node})
            symbols = read([],"symbols")
            fn = json.loads(symbols["content"])
            self.assertEqual(fn["name"],"call")
            ret = fn["node"]+["body","body",0,"value"]
            page = read(ret,"text")
            self.assertEqual(page["content"],"@2")
            edit = {"file":file,"ir_replace":{"node":ret,"nodeSha256":page["nodeSha256"],"text":"@3"}}
            self.assertFalse(tool("repo.edit",{"edits":[edit,edit]})["ok"])
            self.assertEqual(read(ret,"text")["content"],"@2")
            self.assertTrue(tool("repo.edit",{"edits":[edit]})["ok"])
            self.assertEqual(read(ret,"text")["content"],"@3")
            self.assertFalse(tool("repo.edit",{"edits":[edit]})["ok"])
            self.assertFalse(read(["body",True],"text")["ok"])
            document = json.loads((env.workspace_dir/file).read_text())
            self.assertEqual(document["notation"],"positional")
            self.assertEqual(restore_module(document)["body"][0]["body"]["body"][0]["value"]["value"],3)
