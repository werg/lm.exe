"""Live Bubblewrap unit tests for `tools/frontier_s1/verifiers.py`."""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s1.verifiers import (  # noqa: E402
    build_performance_spec,
    check_residual_optimality,
    grade_compositional_specialization,
    grade_differential_counterexample,
    grade_differential_repair,
    grade_effectful_specialization,
    grade_self_hosting_fixpoint,
    materialize_files,
)
from tinker_multimodal import repo_snapshot  # noqa: E402
from tinker_multimodal.repo_artifact import publish  # noqa: E402


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def _world_sha(files: dict[str, bytes]) -> str:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for k, v in files.items():
            p = root / k
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(v)
        return repo_snapshot.snapshot(root)


class FrontierS1VerifiersTest(unittest.TestCase):
    def test_compositional_specialization_speedup_and_optimality(self) -> None:
        # Source: slow interpreted Python engine evaluating a fixed polynomial over N=25000 points
        src_files = {
            "interp.py": (
                "import json, sys\n"
                "spec = json.loads(open('/target/spec.json').read())\n"
                "req = json.loads(sys.stdin.read())\n"
                "out = []\n"
                "for x in req['xs']:\n"
                "    acc = 0\n"
                "    for term in spec['terms']:\n"
                "        p = 1\n"
                "        for _ in range(term['deg']):\n"
                "            p *= x\n"
                "        acc += term['coef'] * p\n"
                "    out.append(acc)\n"
                "sys.stdout.write(json.dumps({'sum': sum(out), 'last': out[-1]}) + '\\n')\n"
            ),
            "spec.json": json.dumps({"terms": [{"coef": 3, "deg": 3}, {"coef": -2, "deg": 2}, {"coef": 5, "deg": 1}, {"coef": 7, "deg": 0}]}),
        }
        source_cmd = {"language": "python", "entry": "interp.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}

        xs1 = [i % 19 - 9 for i in range(18000)]
        xs2 = [(i * 3) % 23 - 11 for i in range(18000)]
        def expected_for(xs: list[int]) -> dict[str, int]:
            vals = [3 * x * x * x - 2 * x * x + 5 * x + 7 for x in xs]
            return {"sum": sum(vals), "last": vals[-1]}

        empty_sha = _world_sha({})
        cases = [
            {
                "argv": [],
                "stdin": _b64(json.dumps({"xs": xs}) + "\n"),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": _b64(json.dumps(expected_for(xs)) + "\n"),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            }
            for xs in (xs1, xs2)
        ]
        perf_spec = build_performance_spec(src_files, source_cmd, [0, 1], pairs=6, seed=77, reward_artifact_size=True)

        # Good native C specialized binary (constant-folded Horner polynomial)
        good_c = r"""
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    int c;
    long long total = 0, last = 0;
    while ((c = getchar()) != EOF && c != '[');
    while ((c = getchar()) != EOF) {
        if (c == ']') break;
        if (c == '-' || (c >= '0' && c <= '9')) {
            long long sign = 1, x = 0;
            if (c == '-') { sign = -1; c = getchar(); }
            while (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); c = getchar(); }
            x *= sign;
            long long val = ((3 * x - 2) * x + 5) * x + 7;
            total += val;
            last = val;
            if (c == ']') break;
        }
    }
    printf("{\"sum\":%lld,\"last\":%lld}\n", total, last);
    return 0;
}
"""
        c_contract = {
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "/target/main.c", "-o", "/out/program"],
            "run_interface": {"kind": "cli", "exports": []},
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_root = materialize_files(root / "src", src_files)
            dst_root = materialize_files(root / "dst_good", {"main.c": good_c})
            store = root / "store"
            handle = publish(dst_root, store, **c_contract)
            res = grade_compositional_specialization(
                store, handle, cases,
                source_root=src_root,
                source_cmd=source_cmd,
                perf_spec=perf_spec,
                min_speedup=2.0,
                optimality_spec={"required_patterns": [r"3 \* x", r"\+ 7"], "forbid_dynamic_eval": True},
            )
            self.assertTrue(res["passed"], f"Expected compositional PASS, got: {res}")
            self.assertTrue(res["performance_passed"])
            self.assertTrue(res["optimality_passed"])
            self.assertGreaterEqual(res["conservative_speedup"], 2.0)

            # Negative control 1: unspecialized slow Python copy fails speedup gate
            slow_dst = materialize_files(root / "dst_slow", src_files)
            slow_handle = publish(slow_dst, store, **source_cmd)
            slow_res = grade_compositional_specialization(
                store, slow_handle, cases,
                source_root=src_root,
                source_cmd=source_cmd,
                perf_spec=perf_spec,
                min_speedup=2.0,
            )
            self.assertFalse(slow_res["passed"])
            self.assertFalse(slow_res["performance_passed"])

            # Negative control 2: optimality check catches dynamic eval fallback
            eval_dst = materialize_files(root / "dst_eval", {"main.py": "x = eval('1+1')\n"})
            opt = check_residual_optimality(eval_dst, forbid_dynamic_eval=True)
            self.assertFalse(opt["passed"])
            self.assertTrue(any("dynamic_eval_forbidden" in r for r in opt["reasons"]))

    def test_effectful_specialization_world_and_stderr_gate(self) -> None:
        py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
        good_py = (
            "import pathlib, sys\n"
            "data = pathlib.Path('in.txt').read_text().strip()\n"
            "if data == 'BAD':\n"
            "    sys.stderr.write('invalid record\\n')\n"
            "    sys.exit(2)\n"
            "pathlib.Path('out.txt').write_text(data.upper() + '\\n')\n"
            "sys.stdout.write('OK\\n')\n"
        )
        bad_py = (
            "import pathlib, sys\n"
            "sys.stdout.write('OK\\n')\n"  # misses file write side effect!
        )
        cases = [
            {
                "argv": [],
                "stdin": "",
                "files": {"in.txt": _b64("hello\n")},
                "expected": {
                    "exit": 0,
                    "stdout": _b64("OK\n"),
                    "stderr": "",
                    "world_sha256": _world_sha({"in.txt": b"hello\n", "out.txt": b"HELLO\n"}),
                },
            },
            {
                "argv": [],
                "stdin": "",
                "files": {"in.txt": _b64("BAD\n")},
                "expected": {
                    "exit": 2,
                    "stdout": "",
                    "stderr": _b64("invalid record\n"),
                    "world_sha256": _world_sha({"in.txt": b"BAD\n"}),
                },
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = root / "store"
            h_good = publish(materialize_files(root / "good", {"main.py": good_py}), store, **py_contract)
            res = grade_effectful_specialization(
                store, h_good, cases,
                require_world_mutation=True,
                require_stderr_or_nonzero=True,
            )
            self.assertTrue(res["passed"], f"Expected effectful PASS, got: {res}")
            self.assertEqual(res["effect_summary"]["world_mutating_cases"], 1)
            self.assertEqual(res["effect_summary"]["nonzero_exit_cases"], 1)

            h_bad = publish(materialize_files(root / "bad", {"main.py": bad_py}), store, **py_contract)
            res_bad = grade_effectful_specialization(store, h_bad, cases)
            self.assertFalse(res_bad["passed"])
            self.assertEqual(res_bad["reason"], "semantic_mismatch")

    def test_differential_counterexample_and_repair(self) -> None:
        py_contract = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
        # Impl A: strict semver-like parser rejecting leading zeros; Impl B: lenient int() parser
        impl_a_code = (
            "import json, re, sys\n"
            "s = sys.stdin.read().strip()\n"
            "m = re.fullmatch(r'(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)', s)\n"
            "sys.stdout.write(json.dumps({'ok': bool(m), 'parts': [int(x) for x in m.groups()] if m else None}) + '\\n')\n"
        )
        impl_b_code = (
            "import json, re, sys\n"
            "s = sys.stdin.read().strip()\n"
            "m = re.fullmatch(r'(\\d+)\\.(\\d+)\\.(\\d+)', s)\n"
            "sys.stdout.write(json.dumps({'ok': bool(m), 'parts': [int(x) for x in m.groups()] if m else None}) + '\\n')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dir_a = materialize_files(root / "a", {"main.py": impl_a_code})
            dir_b = materialize_files(root / "b", {"main.py": impl_b_code})

            # Positive: genuine minimal counterexample exposing divergence
            good = grade_differential_counterexample(
                (dir_a, py_contract),
                (dir_b, py_contract),
                [{"category": "leading_zero", "input": "01.2.3"}],
                max_input_bytes=32,
                min_distinct=1,
                required_categories=["leading_zero"],
            )
            self.assertTrue(good["passed"], f"Expected diff PASS, got: {good}")
            self.assertEqual(good["verified_divergences"], 1)

            # Negative: input where both agree must be REJECTED
            bad = grade_differential_counterexample(
                (dir_a, py_contract),
                (dir_b, py_contract),
                [{"category": "leading_zero", "input": "1.2.3"}],
                max_input_bytes=32,
                min_distinct=1,
            )
            self.assertFalse(bad["passed"])
            self.assertIn("no_semantic_divergence", bad["reason"])

            # Repair mode: verify repaired target matches impl_a while impl_b diverges
            store = root / "store"
            h_rep = publish(materialize_files(root / "rep", {"main.py": impl_a_code}), store, **py_contract)
            empty_sha = _world_sha({})
            repair_cases = [
                {
                    "argv": [],
                    "stdin": _b64("01.2.3\n"),
                    "stdout_codec": "json",
                    "expected": {
                        "exit": 0,
                        "stdout": _b64(json.dumps({"ok": False, "parts": None}) + "\n"),
                        "stderr": "",
                        "world_sha256": empty_sha,
                    },
                },
            ]
            rep_res = grade_differential_repair(
                store, h_rep, repair_cases,
                reference_impl=(dir_a, py_contract),
                divergent_baseline_impl=(dir_b, py_contract),
            )
            self.assertTrue(rep_res["passed"], f"Expected repair PASS, got: {rep_res}")
            self.assertEqual(rep_res["baseline_failures"], 1)

    def test_self_hosting_fixpoint_t_diagram(self) -> None:
        py_contract = {"language": "python", "entry": "compiler.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}
        # A genuine self-hosting mini-compiler: translates its own canonical subset source deterministically
        compiler_src = (
            "import json, pathlib, sys\n"
            "if sys.argv[1:] == ['--compile', 'self.src']:\n"
            "    body = pathlib.Path('self.src').read_text(encoding='utf-8')\n"
            "    # Deterministic self-emission\n"
            "    sys.stdout.write(body)\n"
            "else:\n"
            "    req = json.loads(sys.stdin.read())\n"
            "    sys.stdout.write(json.dumps({'ans': req['a'] + req['b']}) + '\\n')\n"
        )
        bad_non_fixpoint_src = (
            "import pathlib, sys\n"
            "GEN = 0\n"
            "body = pathlib.Path('self.src').read_text(encoding='utf-8')\n"
            "# Emits GEN + 1 into generated compiler -> Stage 1 has GEN=1, Stage 2 has GEN=2 (non-fixpoint!)\n"
            "sys.stdout.write(body.replace('GEN = 0', f'GEN = {GEN + 1}', 1))\n"
        )
        empty_sha = _world_sha({})
        beh_cases = [
            {
                "argv": [],
                "stdin": _b64(json.dumps({"a": 17, "b": 25}) + "\n"),
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": _b64(json.dumps({"ans": 42}) + "\n"),
                    "stderr": "",
                    "world_sha256": empty_sha,
                },
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = root / "store"
            h_good = publish(materialize_files(root / "good", {"compiler.py": compiler_src}), store, **py_contract)
            res = grade_self_hosting_fixpoint(
                store, h_good,
                self_source_files={"self.src": compiler_src},
                compile_argv=["--compile", "self.src"],
                stage_contract=py_contract,
                output_mode="stdout",
                output_file="compiler.py",
                behavioral_cases=beh_cases,
            )
            self.assertTrue(res["passed"], f"Expected fixpoint PASS, got: {res}")
            self.assertTrue(res["fixpoint_exact"])
            self.assertEqual(res["stage1_sha256"], res["stage2_sha256"])

            # Negative control: stage drift breaks fixpoint
            h_bad = publish(materialize_files(root / "bad", {"compiler.py": bad_non_fixpoint_src}), store, **py_contract)
            res_bad = grade_self_hosting_fixpoint(
                store, h_bad,
                self_source_files={"self.src": bad_non_fixpoint_src},
                compile_argv=["--compile", "self.src"],
                stage_contract=py_contract,
                output_mode="stdout",
                output_file="compiler.py",
                behavioral_cases=beh_cases,
            )
            self.assertFalse(res_bad["passed"])
            self.assertEqual(res_bad["reason"], "fixpoint_mismatch")


if __name__ == "__main__":
    unittest.main()
