import hashlib
import shutil
import unittest

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


@unittest.skipUnless(shutil.which("jq") and shutil.which("bwrap"),"native jq tools required")
class LanguageProbe(unittest.TestCase):
    def test_denies_nonpublic_indices_and_charges_the_probe_budget(self):
        with open(shutil.which("jq"),"rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        row={"id":"probe-regression","prompt":"Submit interpreter source.","verifier":{
            "kind":"native_language_probe_encode","workspace_files":{"programs.json":'[".[]"]'},
            "public":[{"program":".[]","input":"[1,2]"}],"probe_budget":2,"jq_sha256":digest,
            "interpreter_format":"host-js","query":[{"arguments":[".private",[{}]],"expected_array":"[null]"}]}}
        with create_interactive_env(row,max_turns=5) as env:
            def probe(i):
                return env.step(format_tool_call("repo.run_test",{"program":i,"input":0})).tool_result
            self.assertNotIn(".private",str(env.messages))
            self.assertFalse(probe(-1)["ok"])
            self.assertEqual(probe(0)["emissions_json"],["1","2"])
            self.assertFalse(probe(0)["ok"])
            self.assertFalse(env.step("module.exports = () => [false]").passed)

    def test_scaffold_body_and_private_program_are_not_obtainable_by_probing(self):
        from tinker_multimodal.interpreter_parts import assemble
        scaffold="const café = function(x){/* hole project */};"
        marker="/* hole project */"
        start=scaffold.index(marker)
        slots={"project":[start,start+len(marker)]}
        self.assertEqual(assemble(scaffold,slots,{"project":"return x;"}),scaffold.replace(marker,"return x;"))
        with self.assertRaises(ValueError):
            assemble(scaffold,slots,{"other":"return x;"})
        with self.assertRaises(ValueError):
            assemble(scaffold,{"project":[0,3]},{"project":"return x;"})
