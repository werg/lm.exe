"""Wave 41 Part 1: 19 Real 50–428-File OSS Repos (Python, JavaScript, Go, Rust) & 42 Tasks.

Split breakdown (Part 1):
  - Python (5 repos: 4 train, 1 eval): 9 train + 2 eval = 11 tasks
  - JavaScript (5 repos: 4 train, 1 eval): 9 train + 2 eval = 11 tasks
  - Go (5 repos: 4 train, 1 eval): 9 train + 2 eval = 11 tasks
  - Rust (4 repos: 3 train, 1 eval): 7 train + 2 eval = 9 tasks
  Total Part 1: 19 repos (15 train, 4 eval), 42 tasks (34 train, 8 eval), 19 coordinated 2-file bugs.
"""

from __future__ import annotations

from typing import Any

REPOS: list[dict[str, Any]] = [
    # --- Python (4 train, 1 eval) ---
    {
        "repo_id": "py_asterisklint",
        "split": "train",
        "language": "python",
        "oss_repo": "ossobv/asterisklint",
        "oss_commit": "3c95e650a4764e82b17ab34b0835436efa473f9a",
        "oss_license": "GPL-3.0",
    },
    {
        "repo_id": "py_ibd2sql",
        "split": "train",
        "language": "python",
        "oss_repo": "ddcw/ibd2sql",
        "oss_commit": "5cdc66a1fa1015f97d83f0d7b6c5f7c9dec35fb7",
        "oss_license": "GPL-3.0",
    },
    {
        "repo_id": "py_vermin",
        "split": "train",
        "language": "python",
        "oss_repo": "netromdk/vermin",
        "oss_commit": "d650a487f5bfb392179d2e4a738cf550a3773fcb",
        "oss_license": "MIT",
    },
    {
        "repo_id": "py_pdfrw",
        "split": "train",
        "language": "python",
        "oss_repo": "pmaupin/pdfrw",
        "oss_commit": "6c892160e7e976b243db0c12c3e56ed8c78afc5a",
        "oss_license": "MIT",
    },
    {
        "repo_id": "py_pdfsyntax",
        "split": "eval",
        "language": "python",
        "oss_repo": "desgeeko/pdfsyntax",
        "oss_commit": "475d42babeecdc42ffe978dca45f107fbc4f9a7f",
        "oss_license": "MIT",
    },
    # --- JavaScript (4 train, 1 eval) ---
    {
        "repo_id": "js_canopy",
        "split": "train",
        "language": "javascript",
        "oss_repo": "jcoglan/canopy",
        "oss_commit": "039e82b590d43ca99f0dfb899df2393061b210d2",
        "oss_license": "MPL-2.0",
    },
    {
        "repo_id": "js_mindmaps",
        "split": "train",
        "language": "javascript",
        "oss_repo": "drichard/mindmaps",
        "oss_commit": "c56f3ed3f22fc355103632393043db978f24b8d5",
        "oss_license": "AGPL-3.0",
    },
    {
        "repo_id": "js_collections",
        "split": "train",
        "language": "javascript",
        "oss_repo": "montagejs/collections",
        "oss_commit": "4e19cc48904dbc6313dbe9199f347969843d2308",
        "oss_license": "BSD-3-Clause",
    },
    {
        "repo_id": "js_electron_log",
        "split": "train",
        "language": "javascript",
        "oss_repo": "megahertz/electron-log",
        "oss_commit": "32be627dcb9279dc1d5b17cd5c67cf3b4e7409f9",
        "oss_license": "MIT",
    },
    {
        "repo_id": "js_algocasts",
        "split": "eval",
        "language": "javascript",
        "oss_repo": "StephenGrider/AlgoCasts",
        "oss_commit": "feeab87936c294d647721184753b164bbf9f46d6",
        "oss_license": "GPL-3.0",
    },
    # --- Go (4 train, 1 eval) ---
    {
        "repo_id": "go_stats",
        "split": "train",
        "language": "go",
        "oss_repo": "montanaflynn/stats",
        "oss_commit": "49cd37441f030cf1421f7ad048b85d794f670fab",
        "oss_license": "MIT",
    },
    {
        "repo_id": "go_quartz",
        "split": "train",
        "language": "go",
        "oss_repo": "reugn/go-quartz",
        "oss_commit": "139dd893183179ae3820dd78c26fdec9613ee31f",
        "oss_license": "MIT",
    },
    {
        "repo_id": "go_timtadh_ds",
        "split": "train",
        "language": "go",
        "oss_repo": "timtadh/data-structures",
        "oss_commit": "0753935dc4b44dc246873e1e1de326dcb9145da4",
        "oss_license": "BSD-3-Clause",
    },
    {
        "repo_id": "go_ojg",
        "split": "train",
        "language": "go",
        "oss_repo": "ohler55/ojg",
        "oss_commit": "4980ff939246728db8810b057190490b149097d4",
        "oss_license": "MIT",
    },
    {
        "repo_id": "go_generic",
        "split": "eval",
        "language": "go",
        "oss_repo": "zyedidia/generic",
        "oss_commit": "fa8e3265198be8ef21f42badd2a087cb042f82f9",
        "oss_license": "MIT",
    },
    # --- Rust (3 train, 1 eval) ---
    {
        "repo_id": "rs_shellharden",
        "split": "train",
        "language": "rust",
        "oss_repo": "anordal/shellharden",
        "oss_commit": "ee7e7a5b6abd2f63c9525b45a67c3ac8ac7aa666",
        "oss_license": "MPL-2.0",
    },
    {
        "repo_id": "rs_rustcc",
        "split": "train",
        "language": "rust",
        "oss_repo": "ClementTsang/rustcc",
        "oss_commit": "2aa72f6348c6cae70e75c0c2aa1f2af9a15b3e0a",
        "oss_license": "MIT",
    },
    {
        "repo_id": "rs_rilua",
        "split": "train",
        "language": "rust",
        "oss_repo": "wowemulation-dev/rilua",
        "oss_commit": "ee39a0fcdbc82c0cdf8079c492ac483cf1fb5941",
        "oss_license": "Apache-2.0",
    },
    {
        "repo_id": "rs_wain",
        "split": "eval",
        "language": "rust",
        "oss_repo": "rhysd/wain",
        "oss_commit": "18e3122392564809e88dfb8c5542641ff79296c3",
        "oss_license": "MIT",
    },
]


def _rust_runner_py(compile_cmds: list[list[str]], test_src: str) -> str:
    """Build a self-contained Python runner that compiles Rust inside a temp dir outside the workspace."""
    return (
        "import json, subprocess, sys, tempfile\n"
        "from pathlib import Path\n\n"
        f"COMPILE_CMDS = {compile_cmds!r}\n"
        f"TEST_SRC = {test_src!r}\n\n"
        "def main():\n"
        "    ws = str(Path.cwd())\n"
        "    with tempfile.TemporaryDirectory(prefix='w41_rs_') as td:\n"
        "        tpath = Path(td) / 'harness.rs'\n"
        "        tpath.write_text(TEST_SRC.replace('{WS}', ws), encoding='utf-8')\n"
        "        for raw_cmd in COMPILE_CMDS:\n"
        "            cmd = [c.replace('{TD}', td).replace('{TEST}', str(tpath)).replace('{WS}', ws) for c in raw_cmd]\n"
        "            r = subprocess.run(cmd, capture_output=True, text=True)\n"
        "            if r.returncode != 0:\n"
        "                print(r.stdout)\n"
        "                print(r.stderr, file=sys.stderr)\n"
        "                print(json.dumps({'passed_tests': 0, 'total_tests': 3, 'compile_error': True}))\n"
        "                sys.exit(1)\n"
        "        run = subprocess.run([f'{td}/harness_bin'], capture_output=True, text=True)\n"
        "        print(run.stdout, end='')\n"
        "        if run.stderr:\n"
        "            print(run.stderr, file=sys.stderr, end='')\n"
        "        sys.exit(run.returncode)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


TASKS: list[dict[str, Any]] = [
    # =========================================================================
    # PYTHON (5 repos: 4 train, 1 eval -> 9 train + 2 eval = 11 tasks)
    # =========================================================================
    # 1. ossobv/asterisklint (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-py-asterisklint-t01",
        "repo_id": "py_asterisklint",
        "problem_statement": (
            "In AsteriskLint, `Var.join()` is dropping or corrupting consecutive string segments "
            "instead of coalescing adjacent strings properly. Locate the bug in the variable "
            "representation and restore correct `Var.join()` behavior."
        ),
        "mutations": [
            {
                "file": "asterisklint/variable.py",
                "clean": (
                    "            elif copy and isinstance(var, str) and isinstance(copy[-1], str):\n"
                    "                # Join consecutive strings together.\n"
                    "                copy[-1] = copy[-1] + var"
                ),
                "buggy": (
                    "            elif copy and isinstance(var, str) and isinstance(copy[-1], str):\n"
                    "                # Join consecutive strings together.\n"
                    "                copy[-1] = var"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from asterisklint.variable import Var\n\n"
                "def test_join_single_var():\n"
                "    v = Var('exten')\n"
                "    assert Var.join([v]) == v\n\n"
                "def test_join_consecutive_strings():\n"
                "    res = Var.join(['sip/', '100', '@pbx'])\n"
                "    assert res == 'sip/100@pbx'\n\n"
                "def test_join_mixed_var_and_strings():\n"
                "    v = Var.join(['pre', '_', Var('num'), '-', 'end'])\n"
                "    assert str(v) == 'pre_${num}-end'\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from asterisklint.variable import Var\n\n"
                "def test_join_empty():\n"
                "    assert Var.join(['', '']) == ''\n\n"
                "def test_join_many_strings_with_format():\n"
                "    v = Var.join(['a', 'b', 'c', Var('x'), 'd', 'e'])\n"
                "    assert v.format(x='99') == 'abc99de'\n\n"
                "def test_join_nested_var_format():\n"
                "    inner = Var.join(['k', 'e', 'y'])\n"
                "    assert inner == 'key'\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-asterisklint-t02",
        "repo_id": "py_asterisklint",
        "problem_statement": (
            "`Var.could_match()` is matching partial substrings instead of anchoring the full "
            "candidate value against the variable pattern. Find and fix the regex anchoring bug."
        ),
        "mutations": [
            {
                "file": "asterisklint/variable.py",
                "clean": (
                    "        re_joined = ''.join(\n"
                    "            ['^'] +\n"
                    "            [(re.escape(i) if isinstance(i, str) else '.*') for i in self] +\n"
                    "            ['$'])\n"
                    "        return re.match(re_joined, str(value))"
                ),
                "buggy": (
                    "        re_joined = ''.join(\n"
                    "            ['^'] +\n"
                    "            [(re.escape(i) if isinstance(i, str) else '.*') for i in self])\n"
                    "        return re.match(re_joined, str(value))"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from asterisklint.variable import Var\n\n"
                "def test_plain_var_matches_anything():\n"
                "    assert Var('x').could_match('anything')\n\n"
                "def test_suffix_must_match_end():\n"
                "    v = Var.join([Var('num'), '23'])\n"
                "    assert bool(v.could_match('123')) is True\n"
                "    assert bool(v.could_match('12345')) is False\n\n"
                "def test_prefix_and_suffix():\n"
                "    v = Var.join(['sip:', Var('u'), '@host'])\n"
                "    assert bool(v.could_match('sip:alice@host')) is True\n"
                "    assert bool(v.could_match('sip:alice@host.extra')) is False\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from asterisklint.variable import Var\n\n"
                "def test_exact_trailing_literal():\n"
                "    v = Var.join(['ext_', Var('id'), '_ok'])\n"
                "    assert bool(v.could_match('ext_7_ok')) is True\n"
                "    assert bool(v.could_match('ext_7_ok_bad')) is False\n\n"
                "def test_dot_escaped_and_anchored():\n"
                "    v = Var.join([Var('h'), '.local'])\n"
                "    assert bool(v.could_match('box.local')) is True\n"
                "    assert bool(v.could_match('box.local2')) is False\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-asterisklint-t03",
        "repo_id": "py_asterisklint",
        "problem_statement": (
            "Stringification of Asterisk variables and expressions is broken across two modules: "
            "plain `Var` objects and `Expr` objects are rendering with wrong delimiters. Locate "
            "both formatting bugs and fix them together."
        ),
        "mutations": [
            {
                "file": "asterisklint/variable.py",
                "clean": (
                    "    def __str__(self):\n"
                    "        if self.name:\n"
                    "            return '${{{}}}'.format(self.name)\n"
                    "        return ''.join(str(i) for i in self._list)"
                ),
                "buggy": (
                    "    def __str__(self):\n"
                    "        if self.name:\n"
                    "            return '$({})'.format(self.name)\n"
                    "        return ''.join(str(i) for i in self._list)"
                ),
            },
            {
                "file": "asterisklint/expression.py",
                "clean": (
                    "    def __str__(self):\n"
                    "        if self.name:\n"
                    "            return '$[{}]'.format(self.name)\n"
                    "        return super().__str__()"
                ),
                "buggy": (
                    "    def __str__(self):\n"
                    "        if self.name:\n"
                    "            return '${{{}}}'.format(self.name)\n"
                    "        return super().__str__()"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from asterisklint.variable import Var\n"
                "from asterisklint.expression import Expr\n\n"
                "def test_var_equality():\n"
                "    assert Var('EXTEN') == Var('EXTEN')\n\n"
                "def test_var_str():\n"
                "    assert str(Var('EXTEN')) == '${EXTEN}'\n\n"
                "def test_expr_str():\n"
                "    assert str(Expr('1 + 2')) == '$[1 + 2]'\n\n"
                "def test_joined_var_and_expr():\n"
                "    joined = Var.join([Var('A'), '=', Expr('1 + 1')])\n"
                "    assert str(joined) == '${A}=$[1 + 1]'\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from asterisklint.variable import Var\n"
                "from asterisklint.expression import Expr\n\n"
                "def test_nested_var_str():\n"
                "    assert str(Var(Var('INNER'))) == '${${INNER}}'\n\n"
                "def test_expr_with_var():\n"
                "    e = Expr(Var.join([Var('X'), ' > 0']))\n"
                "    assert str(e) == '$[${X} > 0]'\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },

    # 2. ddcw/ibd2sql (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-py-ibd2sql-t01",
        "repo_id": "py_ibd2sql",
        "problem_statement": (
            "InnoDB page CRC32C checksum calculation produces incorrect digests and fails "
            "standard Castagnoli vectors as well as `REPACK_PAGE`/`CHECK_PAGE` validation. "
            "Locate and fix the CRC32C implementation."
        ),
        "mutations": [
            {
                "file": "ibd2sql/utils/crc32c.py",
                "clean": (
                    "def calculate_crc32c(data):\n"
                    "\tcrc = 0xFFFFFFFF\n"
                    "\tfor byte in data:\n"
                    "\t\tcrc = crc32_slice_table[(crc ^ byte) & 0xFF] ^ (crc >> 8)\n"
                    "\treturn crc ^ 0xFFFFFFFF"
                ),
                "buggy": (
                    "def calculate_crc32c(data):\n"
                    "\tcrc = 0xFFFFFFFF\n"
                    "\tfor byte in data:\n"
                    "\t\tcrc = crc32_slice_table[(crc ^ byte) & 0xFF] ^ (crc >> 8)\n"
                    "\treturn crc"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from ibd2sql.utils.crc32c import calculate_crc32c, CHECK_PAGE, REPACK_PAGE\n\n"
                "def test_all_zero_page_passes():\n"
                "    assert CHECK_PAGE(b'\\x00' * 128) is True\n\n"
                "def test_rfc3720_vector():\n"
                "    assert calculate_crc32c(b'123456789') == 0xE3069283\n\n"
                "def test_empty_crc32c():\n"
                "    assert calculate_crc32c(b'') == 0\n\n"
                "def test_repack_and_check_roundtrip():\n"
                "    raw = bytearray(b'A' * 128)\n"
                "    raw[0:4] = b'\\x00\\x00\\x00\\x01'\n"
                "    repacked = REPACK_PAGE(bytes(raw))\n"
                "    assert CHECK_PAGE(repacked) is True\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from ibd2sql.utils.crc32c import calculate_crc32c\n\n"
                "def test_known_vectors():\n"
                "    assert calculate_crc32c(b'\\x00' * 32) == 0x8A9136AA\n"
                "    assert calculate_crc32c(b'\\xff' * 32) == 0x62A8AB43\n"
                "    assert calculate_crc32c(bytes(range(32))) == 0x46DD794E\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-ibd2sql-t02",
        "repo_id": "py_ibd2sql",
        "problem_statement": (
            "Coordinated two-module defect in `ibd2sql`: GF(2^8) multiplication (`GMul`) in the AES "
            "utility is failing, AND `REPACK_PAGE` in the CRC32C utility writes the wrong checksum "
            "bytes into the page trailer. Locate and repair both modules."
        ),
        "mutations": [
            {
                "file": "ibd2sql/utils/aes.py",
                "clean": (
                    "\t\tif hi_bit_set:\n"
                    "\t\t\ta ^= 0x1b\n"
                    "\t\tb >>= 1"
                ),
                "buggy": (
                    "\t\tif hi_bit_set:\n"
                    "\t\t\ta ^= 0x1d\n"
                    "\t\tb >>= 1"
                ),
            },
            {
                "file": "ibd2sql/utils/crc32c.py",
                "clean": (
                    "def REPACK_PAGE(data):\n"
                    "\tc1 = calculate_crc32c(data[4:26])\n"
                    "\tc2 = calculate_crc32c(data[38:-8])\n"
                    "\tc3 = struct.pack('>L',(c1^c2)&(2**32-1))\n"
                    "\treturn c3 + data[4:-8] + c3 + data[-4:]"
                ),
                "buggy": (
                    "def REPACK_PAGE(data):\n"
                    "\tc1 = calculate_crc32c(data[4:26])\n"
                    "\tc2 = calculate_crc32c(data[38:-8])\n"
                    "\tc3 = struct.pack('>L',(c1+c2)&(2**32-1))\n"
                    "\treturn c3 + data[4:-8] + c3 + data[-4:]"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from ibd2sql.utils.aes import GMul, RotWord\n"
                "from ibd2sql.utils.crc32c import CHECK_PAGE, REPACK_PAGE\n\n"
                "def test_rotword_sanity():\n"
                "    assert RotWord([1, 2, 3, 4]) == [2, 3, 4, 1]\n\n"
                "def test_gmul_gf28():\n"
                "    assert GMul(0x57, 0x83) == 0xC1\n"
                "    assert GMul(0x57, 0x13) == 0xFE\n\n"
                "def test_repack_page_validates():\n"
                "    page = bytearray(b'X' * 128)\n"
                "    page[26:28] = b'\\x01\\x02'\n"
                "    fixed = REPACK_PAGE(bytes(page))\n"
                "    assert CHECK_PAGE(fixed) is True\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from ibd2sql.utils.aes import GMul\n"
                "from ibd2sql.utils.crc32c import CHECK_PAGE, REPACK_PAGE\n\n"
                "def test_gmul_extra():\n"
                "    assert GMul(0xAE, 0x02) == 0x47\n"
                "    assert GMul(0x80, 0x02) == 0x1B\n\n"
                "def test_repack_varied_page():\n"
                "    page = bytes((i * 7) % 256 for i in range(256))\n"
                "    repacked = REPACK_PAGE(page)\n"
                "    assert CHECK_PAGE(repacked) is True\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },

    # 3. netromdk/vermin (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-py-vermin-t01",
        "repo_id": "py_vermin",
        "problem_statement": (
            "In `vermin`, `ParsableFormat.format_output_line()` is not escaping embedded newlines "
            "in diagnostic messages and uses the wrong field separator when emitting parsable output. "
            "Find and fix the parsable output formatter."
        ),
        "mutations": [
            {
                "file": "vermin/formats/parsable_format.py",
                "clean": (
                    "    msg = msg.replace(\"\\n\", \"\\\\n\")\n"
                    "    path = \"\" if path is None else path\n"
                    "    return \"{}:{}:{}:{}:{}\".format(path, line if line is not None else \"\","
                ),
                "buggy": (
                    "    msg = msg.replace(\"\\n\", \" \")\n"
                    "    path = \"\" if path is None else path\n"
                    "    return \"{}|{}|{}|{}|{}\".format(path, line if line is not None else \"\","
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from vermin.formats.parsable_format import ParsableFormat\n\n"
                "def test_skip_output_line():\n"
                "    fmt = ParsableFormat()\n"
                "    assert fmt.skip_output_line() is False\n\n"
                "def test_format_output_line_colons():\n"
                "    fmt = ParsableFormat()\n"
                "    out = fmt.format_output_line('msg', path='a.py', line=10, col=4, versions=[(2, 7), (3, 6)])\n"
                "    assert out == 'a.py:10:4:2.7:3.6:msg'\n\n"
                "def test_format_output_line_escapes_newline():\n"
                "    fmt = ParsableFormat()\n"
                "    out = fmt.format_output_line('line1\\nline2', path='b.py', line=2, col=1)\n"
                "    assert out == 'b.py:2:1:::line1\\\\nline2'\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from vermin.formats.parsable_format import ParsableFormat\n\n"
                "def test_format_none_fields():\n"
                "    fmt = ParsableFormat()\n"
                "    assert fmt.format_output_line(None, path='c.py', versions=[None, (3, 8)]) == 'c.py:::!2:3.8:'\n\n"
                "def test_format_multiple_newlines():\n"
                "    fmt = ParsableFormat()\n"
                "    out = fmt.format_output_line('x\\ny\\nz', path='d.py', line=5, col=0)\n"
                "    assert out.endswith(':x\\\\ny\\\\nz')\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-vermin-t02",
        "repo_id": "py_vermin",
        "problem_statement": (
            "Coordinated two-module bug in `vermin`: `Backports.expand_versions()` returns backport "
            "variants in the wrong order (unversioned entry should come first), AND "
            "`ParsableFormat.format_output_line()` omits the default `:` version placeholder when "
            "`versions` is `None`. Locate and fix both modules."
        ),
        "mutations": [
            {
                "file": "vermin/backports.py",
                "clean": (
                    "  @staticmethod\n"
                    "  def expand_versions(module):\n"
                    "    lst = [(mod, link, mins) for (mod, link, mins) in BACKPORTS\n"
                    "           if Backports.version_filter(mod) == module]\n"
                    "    lst.reverse()  # Unversioned should come first.\n"
                    "    return lst"
                ),
                "buggy": (
                    "  @staticmethod\n"
                    "  def expand_versions(module):\n"
                    "    lst = [(mod, link, mins) for (mod, link, mins) in BACKPORTS\n"
                    "           if Backports.version_filter(mod) == module]\n"
                    "    return lst"
                ),
            },
            {
                "file": "vermin/formats/parsable_format.py",
                "clean": (
                    "    vers = version_strings(versions, \":\") if versions is not None else \":\""
                ),
                "buggy": (
                    "    vers = version_strings(versions, \":\") if versions is not None else \"\""
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from vermin.backports import Backports\n"
                "from vermin.formats.parsable_format import ParsableFormat\n\n"
                "def test_version_filter():\n"
                "    assert Backports.version_filter('typing_extensions==4.0') == 'typing_extensions'\n\n"
                "def test_expand_versions_order():\n"
                "    expanded = Backports.expand_versions('typing_extensions')\n"
                "    assert [x[0] for x in expanded] == [\n"
                "        'typing_extensions',\n"
                "        'typing_extensions==4.3',\n"
                "        'typing_extensions==4.0',\n"
                "    ]\n\n"
                "def test_parsable_none_versions():\n"
                "    fmt = ParsableFormat()\n"
                "    assert fmt.format_output_line('ok', path='f.py', line=1, col=2, versions=None) == 'f.py:1:2:::ok'\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from vermin.backports import Backports\n"
                "from vermin.formats.parsable_format import ParsableFormat\n\n"
                "def test_expand_first_is_unversioned():\n"
                "    expanded = Backports.expand_versions('typing_extensions')\n"
                "    assert expanded[0][0] == 'typing_extensions'\n"
                "    assert expanded[-1][0] == 'typing_extensions==4.0'\n\n"
                "def test_parsable_empty_msg_none_versions():\n"
                "    fmt = ParsableFormat()\n"
                "    assert fmt.format_output_line(None, path='g.py', versions=None) == 'g.py:::::'\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },

    # 4. pmaupin/pdfrw (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-py-pdfrw-t01",
        "repo_id": "py_pdfrw",
        "problem_statement": (
            "In `pdfrw`, `BasePdfName` fails to decode `#XX` hex-escaped PDF names properly "
            "(interpreting hex escapes in base 10 instead of base 16). Find and fix the decoding bug."
        ),
        "mutations": [
            {
                "file": "pdfrw/objects/pdfname.py",
                "clean": (
                    "            if '#' in name:\n"
                    "                substrs = split_to_decode(name)\n"
                    "                substrs[1::2] = (chr(int(x, 16)) for x in substrs[1::2])\n"
                    "                name = join(substrs)"
                ),
                "buggy": (
                    "            if '#' in name:\n"
                    "                substrs = split_to_decode(name)\n"
                    "                substrs[1::2] = (chr(int(x, 10)) for x in substrs[1::2])\n"
                    "                name = join(substrs)"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from pdfrw.objects.pdfname import BasePdfName\n\n"
                "def test_simple_pdfname():\n"
                "    n = BasePdfName('/Type')\n"
                "    assert str(n) == '/Type'\n\n"
                "def test_decode_hex_space_and_slash():\n"
                "    n = BasePdfName('/Lime#20Green')\n"
                "    assert str(n) == '/Lime Green'\n"
                "    assert n.encoded == '/Lime#20Green'\n\n"
                "def test_decode_alpha_hex():\n"
                "    n = BasePdfName('/A#2FB#3C')\n"
                "    assert str(n) == '/A/B<'\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from pdfrw.objects.pdfname import BasePdfName\n\n"
                "def test_decode_lowercase_hex():\n"
                "    assert str(BasePdfName('/Foo#28bar#29')) == '/Foo(bar)'\n\n"
                "def test_decode_percent_and_brackets():\n"
                "    assert str(BasePdfName('/X#5b1#5d#25')) == '/X[1]%'\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-pdfrw-t02",
        "repo_id": "py_pdfrw",
        "problem_statement": (
            "Coordinated two-file defect in `pdfrw`: `PdfArray._resolver` leaves `None` indirect "
            "targets unresolved instead of converting them to `PdfNull`, AND `PdfDict.get()` "
            "fails to remove keys whose indirect reference resolves to `None`. Fix both object classes."
        ),
        "mutations": [
            {
                "file": "pdfrw/objects/pdfarray.py",
                "clean": (
                    "                if isinstance(value, PdfIndirect):\n"
                    "                    value = value.real_value()\n"
                    "                    if value is None:\n"
                    "                        value = PdfNull\n"
                    "                    self[index] = value"
                ),
                "buggy": (
                    "                if isinstance(value, PdfIndirect):\n"
                    "                    value = value.real_value()\n"
                    "                    self[index] = value"
                ),
            },
            {
                "file": "pdfrw/objects/pdfdict.py",
                "clean": (
                    "            value = value.real_value()\n"
                    "            if value is not None:\n"
                    "                dict.__setitem__(self, key, value)\n"
                    "            else:\n"
                    "                del self[key]"
                ),
                "buggy": (
                    "            value = value.real_value()\n"
                    "            if value is not None:\n"
                    "                dict.__setitem__(self, key, value)"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from pdfrw.objects.pdfarray import PdfArray\n"
                "from pdfrw.objects.pdfdict import PdfDict\n"
                "from pdfrw.objects.pdfindirect import PdfIndirect\n"
                "from pdfrw.objects.pdfname import PdfName\n"
                "from pdfrw.objects.pdfobject import PdfObject\n\n"
                "class _NullIndirect(PdfIndirect):\n"
                "    def __new__(cls):\n"
                "        return tuple.__new__(cls, (1, 0))\n"
                "    def real_value(self):\n"
                "        return None\n\n"
                "def test_pdfdict_normal_key():\n"
                "    d = PdfDict(Type=PdfName.Page)\n"
                "    assert d.Type == PdfName.Page\n\n"
                "def test_pdfarray_resolves_none_to_pdfnull():\n"
                "    arr = PdfArray([PdfObject('1'), _NullIndirect()])\n"
                "    assert arr[0] == PdfObject('1')\n"
                "    assert arr[1] == PdfObject('null')\n\n"
                "def test_pdfdict_deletes_none_indirect():\n"
                "    d = PdfDict()\n"
                "    d[PdfName.Missing] = _NullIndirect()\n"
                "    assert d.get(PdfName.Missing) is None\n"
                "    assert PdfName.Missing not in d\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from pdfrw.objects.pdfarray import PdfArray\n"
                "from pdfrw.objects.pdfdict import PdfDict\n"
                "from pdfrw.objects.pdfindirect import PdfIndirect\n"
                "from pdfrw.objects.pdfname import PdfName\n"
                "from pdfrw.objects.pdfobject import PdfObject\n\n"
                "class _NullRef(PdfIndirect):\n"
                "    def __new__(cls):\n"
                "        return tuple.__new__(cls, (2, 0))\n"
                "    def real_value(self):\n"
                "        return None\n\n"
                "def test_array_iteration_pdfnull():\n"
                "    arr = PdfArray([_NullRef(), _NullRef()])\n"
                "    assert list(arr) == [PdfObject('null'), PdfObject('null')]\n\n"
                "def test_dict_getitem_removes_null_ref():\n"
                "    d = PdfDict()\n"
                "    d[PdfName.Gone] = _NullRef()\n"
                "    assert d[PdfName.Gone] is None\n"
                "    assert len(d) == 0\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },

    # 5. desgeeko/pdfsyntax (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-py-pdfsyntax-t01",
        "repo_id": "py_pdfsyntax",
        "problem_statement": (
            "In `pdfsyntax`, 2D affine matrix multiplication (`multiply_matrices`) computes "
            "incorrect translation components `(e, f)`. Locate and fix the matrix multiplication math."
        ),
        "mutations": [
            {
                "file": "pdfsyntax/graphics.py",
                "clean": (
                    "    e = e1 * a2 + f1 * c2 + e2\n"
                    "    f = e1 * b2 + f1 * d2 + f2\n"
                    "    return [a, b, c, d, e, f]"
                ),
                "buggy": (
                    "    e = e1 * a2 + f1 * c2 - e2\n"
                    "    f = e1 * b2 + f1 * d2 - f2\n"
                    "    return [a, b, c, d, e, f]"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from pdfsyntax.graphics import IDENTITY_MATRIX, multiply_matrices, apply_command\n\n"
                "def test_identity_scale():\n"
                "    assert multiply_matrices([2, 0, 0, 3, 0, 0], IDENTITY_MATRIX) == [2, 0, 0, 3, 0, 0]\n\n"
                "def test_translation_compose():\n"
                "    m1 = [1, 0, 0, 1, 10, 20]\n"
                "    m2 = [1, 0, 0, 1, 5, 7]\n"
                "    assert multiply_matrices(m1, m2) == [1, 0, 0, 1, 15, 27]\n\n"
                "def test_td_command_accumulates_translation():\n"
                "    gs, ts = [], {}\n"
                "    apply_command(['BT'], gs, ts)\n"
                "    apply_command([10, 20, 'Td'], gs, ts)\n"
                "    apply_command([4, -5, 'Td'], gs, ts)\n"
                "    assert ts['tm'] == [1, 0, 0, 1, 14, 15]\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from pdfsyntax.graphics import multiply_matrices, trm\n\n"
                "def test_scale_and_translate():\n"
                "    m1 = [2, 0, 0, 2, 3, 4]\n"
                "    m2 = [3, 0, 0, 5, 10, 20]\n"
                "    assert multiply_matrices(m1, m2) == [6, 0, 0, 10, 19, 40]\n\n"
                "def test_trm_with_ctm_translation():\n"
                "    ts = {'Tfs': 12, 'Th': 100, 'Trise': 2, 'tm': [1, 0, 0, 1, 5, 10]}\n"
                "    gs = [{'ctm': [1, 0, 0, 1, 100, 200]}]\n"
                "    assert trm(ts, gs) == [12.0, 0, 0, 12, 105, 212]\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },
    {
        "id": "wave41-py-pdfsyntax-t02",
        "repo_id": "py_pdfsyntax",
        "problem_statement": (
            "Coordinated two-module bug in `pdfsyntax`: `ascii_hexdump_printable` in `filters.py` "
            "misclassifies boundary printable ASCII characters (0x20 and 0x7e), AND the `TD` text "
            "positioning operator in `graphics.py` sets text leading (`Tl`) with the wrong sign. "
            "Locate and fix both files."
        ),
        "mutations": [
            {
                "file": "pdfsyntax/filters.py",
                "clean": (
                    "def ascii_hexdump_printable(c: int):\n"
                    "    \"\"\"Replace a non printable character with a dot (.).\"\"\"\n"
                    "    if c >= 0x20 and c <= 0x7e:\n"
                    "        return c\n"
                    "    else:\n"
                    "        return 0x2e #."
                ),
                "buggy": (
                    "def ascii_hexdump_printable(c: int):\n"
                    "    \"\"\"Replace a non printable character with a dot (.).\"\"\"\n"
                    "    if c > 0x20 and c < 0x7e:\n"
                    "        return c\n"
                    "    else:\n"
                    "        return 0x2e #."
                ),
            },
            {
                "file": "pdfsyntax/graphics.py",
                "clean": (
                    "    elif command[-1] == 'TD':\n"
                    "        apply_command([-command[1], 'TL'], graphics_state_stack, text_state)\n"
                    "        apply_command([command[0], command[1], 'Td'], graphics_state_stack, text_state)"
                ),
                "buggy": (
                    "    elif command[-1] == 'TD':\n"
                    "        apply_command([command[1], 'TL'], graphics_state_stack, text_state)\n"
                    "        apply_command([command[0], command[1], 'Td'], graphics_state_stack, text_state)"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.py": (
                "from pdfsyntax.filters import ascii_hexdump_printable, asciihex\n"
                "from pdfsyntax.graphics import apply_command\n\n"
                "def test_asciihex_basic():\n"
                "    assert asciihex(b'AB') == b'4142'\n\n"
                "def test_printable_boundaries():\n"
                "    assert ascii_hexdump_printable(0x20) == 0x20\n"
                "    assert ascii_hexdump_printable(0x7e) == 0x7e\n"
                "    assert ascii_hexdump_printable(0x1f) == 0x2e\n\n"
                "def test_td_sets_negative_leading():\n"
                "    gs, ts = [], {}\n"
                "    apply_command(['BT'], gs, ts)\n"
                "    apply_command([0, -14, 'TD'], gs, ts)\n"
                "    assert ts['Tl'] == 14\n"
                "    assert ts['tm'][5] == -14\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.py": (
                "from pdfsyntax.filters import ascii_hexdump_printable\n"
                "from pdfsyntax.graphics import apply_command\n\n"
                "def test_printable_all_ascii():\n"
                "    assert ascii_hexdump_printable(ord(' ')) == ord(' ')\n"
                "    assert ascii_hexdump_printable(ord('~')) == ord('~')\n"
                "    assert ascii_hexdump_printable(0x7f) == 0x2e\n\n"
                "def test_td_positive_ty_sets_negative_tl():\n"
                "    gs, ts = [], {}\n"
                "    apply_command(['BT'], gs, ts)\n"
                "    apply_command([5, 18, 'TD'], gs, ts)\n"
                "    assert ts['Tl'] == -18\n"
            )
        },
        "public_test_cmd": "pytest -q -W ignore tests/test_wave41_pub.py",
        "hidden_test_cmd": "pytest -q -W ignore tests/test_wave41_hid.py",
    },

    # =========================================================================
    # JAVASCRIPT (5 repos: 4 train, 1 eval -> 9 train + 2 eval = 11 tasks)
    # =========================================================================
    # 6. jcoglan/canopy (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-js-canopy-t01",
        "repo_id": "js_canopy",
        "problem_statement": (
            "In Canopy's PEG compiler, `Sequence.countUnmuted()` counts muted parts instead of "
            "unmuted parts, breaking sequence compilation and generated parsers. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/ast/sequence.js",
                "clean": (
                    "  countUnmuted () {\n"
                    "    return this._parts.filter((p) => !p.muted()).length\n"
                    "  }"
                ),
                "buggy": (
                    "  countUnmuted () {\n"
                    "    return this._parts.filter((p) => p.muted()).length\n"
                    "  }"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Sequence = require('../src/ast/sequence');\n\n"
                "test('Sequence collects labels from unmuted parts', () => {\n"
                "  const seq = new Sequence([\n"
                "    { muted: () => false, labels: () => ['head'] },\n"
                "    { muted: () => true, labels: () => ['ignored'] },\n"
                "    { muted: () => false, labels: () => ['tail'] },\n"
                "  ]);\n"
                "  const labels = seq.collectLabels();\n"
                "  assert.equal(labels.get('head'), 0);\n"
                "  assert.equal(labels.get('tail'), 1);\n"
                "});\n\n"
                "test('Sequence.countUnmuted counts non-muted parts', () => {\n"
                "  const seq = new Sequence([\n"
                "    { muted: () => false, labels: () => [] },\n"
                "    { muted: () => true, labels: () => [] },\n"
                "    { muted: () => false, labels: () => [] },\n"
                "  ]);\n"
                "  assert.equal(seq.countUnmuted(), 2);\n"
                "});\n\n"
                "test('Sequence.compile allocates emptyList of unmuted size', () => {\n"
                "  let allocSize = -1;\n"
                "  const builder = {\n"
                "    offset_: () => 'off',\n"
                "    emptyList_: (n) => { allocSize = n; return 'el'; },\n"
                "    localVars_: (m) => m,\n"
                "    localVar_: (k) => k,\n"
                "    ifNode_: (_a, t) => t(),\n"
                "    append_: () => {},\n"
                "    pass_: () => {},\n"
                "    ifNull_: () => {},\n"
                "  };\n"
                "  const seq = new Sequence([\n"
                "    { muted: () => true, compile: () => {} },\n"
                "    { muted: () => false, compile: () => {} },\n"
                "    { muted: () => false, compile: () => {} },\n"
                "    { muted: () => true, compile: () => {} },\n"
                "  ]);\n"
                "  seq.compile(builder, 'addr');\n"
                "  assert.equal(allocSize, 2);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Sequence = require('../src/ast/sequence');\n\n"
                "test('all unmuted parts', () => {\n"
                "  const seq = new Sequence([{ muted: () => false }, { muted: () => false }]);\n"
                "  assert.equal(seq.countUnmuted(), 2);\n"
                "});\n\n"
                "test('all muted parts', () => {\n"
                "  const seq = new Sequence([{ muted: () => true }, { muted: () => true }]);\n"
                "  assert.equal(seq.countUnmuted(), 0);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-canopy-t02",
        "repo_id": "js_canopy",
        "problem_statement": (
            "Canopy's string literal matcher (`src/ast/string.js`) has case-sensitive and "
            "case-insensitive matching swapped, causing case-sensitive literals to accept wrong-case "
            "inputs and vice versa. Locate and fix the condition."
        ),
        "mutations": [
            {
                "file": "src/ast/string.js",
                "clean": (
                    "    let condition = this._ci\n"
                    "                  ? builder.stringMatchCI_(chunk, value)\n"
                    "                  : builder.stringMatch_(chunk, value)"
                ),
                "buggy": (
                    "    let condition = this._ci\n"
                    "                  ? builder.stringMatch_(chunk, value)\n"
                    "                  : builder.stringMatchCI_(chunk, value)"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const CanopyString = require('../src/ast/string');\n\n"
                "function compileCond(node) {\n"
                "  let cond = null;\n"
                "  let len = null;\n"
                "  const builder = {\n"
                "    chunk_: (n) => { len = n; return 'chunk'; },\n"
                "    stringMatch_: (c, v) => `EQ(${c},${v})`,\n"
                "    stringMatchCI_: (c, v) => `CI(${c},${v})`,\n"
                "    if_: (c, t, f) => { cond = c; t(); f(); },\n"
                "    offset_: () => 'off',\n"
                "    syntaxNode_: () => {},\n"
                "    failure_: () => {},\n"
                "  };\n"
                "  node.compile(builder, 'a0', null);\n"
                "  return { cond, len };\n"
                "}\n\n"
                "test('chunk length matches literal length', () => {\n"
                "  assert.equal(compileCond(new CanopyString('\"hello\"', 'hello', false)).len, 5);\n"
                "});\n\n"
                "test('case-sensitive string uses stringMatch_', () => {\n"
                "  assert.equal(compileCond(new CanopyString('\"hello\"', 'hello', false)).cond, 'EQ(chunk,hello)');\n"
                "});\n\n"
                "test('case-insensitive string uses stringMatchCI_', () => {\n"
                "  assert.equal(compileCond(new CanopyString('`hello`', 'hello', true)).cond, 'CI(chunk,hello)');\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const CanopyString = require('../src/ast/string');\n\n"
                "function compileCond(node) {\n"
                "  let cond = null;\n"
                "  const builder = {\n"
                "    chunk_: () => 'ch',\n"
                "    stringMatch_: (c, v) => `CS:${v}`,\n"
                "    stringMatchCI_: (c, v) => `CI:${v}`,\n"
                "    if_: (c) => { cond = c; },\n"
                "  };\n"
                "  node.compile(builder, 'a0', null);\n"
                "  return cond;\n"
                "}\n\n"
                "test('case-sensitive Token uses CS', () => {\n"
                "  assert.equal(compileCond(new CanopyString('\"Token\"', 'Token', false)), 'CS:Token');\n"
                "});\n\n"
                "test('case-insensitive select uses CI', () => {\n"
                "  assert.equal(compileCond(new CanopyString('`select`', 'select', true)), 'CI:select');\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-canopy-t03",
        "repo_id": "js_canopy",
        "problem_statement": (
            "Coordinated two-file compiler bug in Canopy: `Choice` fails to restore the input "
            "offset when backtracking to the next alternative, AND `CharClass` advances the syntax "
            "node end offset incorrectly instead of by 1. Fix both AST nodes."
        ),
        "mutations": [
            {
                "file": "src/ast/choice.js",
                "clean": (
                    "    builder.unlessNode_(address, () => {\n"
                    "      builder.assign_(builder.offset_(), startOffset)\n"
                    "      this._compileChoices(builder, address, index + 1, startOffset)\n"
                    "    })"
                ),
                "buggy": (
                    "    builder.unlessNode_(address, () => {\n"
                    "      this._compileChoices(builder, address, index + 1, startOffset)\n"
                    "    })"
                ),
            },
            {
                "file": "src/ast/char_class.js",
                "clean": (
                    "    builder.if_(builder.regexMatch_(regex, chunk), () => {\n"
                    "      let of = builder.offset_()\n"
                    "      builder.syntaxNode_(address, of, of + ' + 1', null, action)\n"
                    "    },"
                ),
                "buggy": (
                    "    builder.if_(builder.regexMatch_(regex, chunk), () => {\n"
                    "      let of = builder.offset_()\n"
                    "      builder.syntaxNode_(address, of, of + ' + 2', null, action)\n"
                    "    },"
                ),
            },
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Choice = require('../src/ast/choice');\n"
                "const CharClass = require('../src/ast/char_class');\n\n"
                "test('Choice iterates options', () => {\n"
                "  const ch = new Choice(['a', 'b']);\n"
                "  assert.deepEqual([...ch], ['a', 'b']);\n"
                "});\n\n"
                "test('CharClass advances offset by exactly 1', () => {\n"
                "  let endExpr = null;\n"
                "  const builder = {\n"
                "    chunk_: () => 'ch',\n"
                "    regexMatch_: () => 'cond',\n"
                "    offset_: () => 'this._offset',\n"
                "    if_: (_c, t) => t(),\n"
                "    syntaxNode_: (_a, _s, e) => { endExpr = e; },\n"
                "    failure_: () => {},\n"
                "  };\n"
                "  new CharClass('[a-z]', /^[a-z]/).compile(builder, 'addr', null);\n"
                "  assert.equal(endExpr, 'this._offset + 1');\n"
                "});\n\n"
                "test('Choice resets offset to startOffset before next alternative', () => {\n"
                "  const ops = [];\n"
                "  const builder = {\n"
                "    offset_: () => 'this._offset',\n"
                "    localVar_: (n, init) => { ops.push(`var:${n}=${init}`); return 'index0'; },\n"
                "    unlessNode_: (_a, fn) => { ops.push('unless'); fn(); },\n"
                "    assign_: (lhs, rhs) => { ops.push(`assign:${lhs}=${rhs}`); },\n"
                "  };\n"
                "  const opt = (tag) => ({ compile: () => ops.push(`opt:${tag}`) });\n"
                "  new Choice([opt(1), opt(2)]).compile(builder, 'addr');\n"
                "  assert.ok(ops.includes('assign:this._offset=index0'));\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Choice = require('../src/ast/choice');\n"
                "const CharClass = require('../src/ast/char_class');\n\n"
                "test('CharClass end offset is offset + 1', () => {\n"
                "  let endExpr = null;\n"
                "  const builder = {\n"
                "    chunk_: () => 'c',\n"
                "    regexMatch_: () => 'r',\n"
                "    offset_: () => 'off',\n"
                "    if_: (_c, t) => t(),\n"
                "    syntaxNode_: (_a, _s, e) => { endExpr = e; },\n"
                "  };\n"
                "  new CharClass('[0-9]', /^[0-9]/).compile(builder, 'x', null);\n"
                "  assert.equal(endExpr, 'off + 1');\n"
                "});\n\n"
                "test('Choice resets offset before each fallback across 3 options', () => {\n"
                "  let resets = 0;\n"
                "  const builder = {\n"
                "    offset_: () => 'off',\n"
                "    localVar_: () => 'start0',\n"
                "    unlessNode_: (_a, fn) => fn(),\n"
                "    assign_: (lhs, rhs) => { if (lhs === 'off' && rhs === 'start0') resets++; },\n"
                "  };\n"
                "  const opt = () => ({ compile: () => {} });\n"
                "  new Choice([opt(), opt(), opt()]).compile(builder, 'a');\n"
                "  assert.equal(resets, 3);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },

    # 7. drichard/mindmaps (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-js-mindmaps-t01",
        "repo_id": "js_mindmaps",
        "problem_statement": (
            "In `drichard/mindmaps`, `mindmaps.NodeMap.prototype.remove` fails to decrement "
            "`this.count`, leaving `size()` permanently inflated after deletions. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/js/NodeMap.js",
                "clean": (
                    "mindmaps.NodeMap.prototype.remove = function(node) {\n"
                    "  if (this.nodes.hasOwnProperty(node.id)) {\n"
                    "    delete this.nodes[node.id];\n"
                    "    this.count--;\n"
                    "    return true;\n"
                    "  }\n"
                    "  return false;\n"
                    "};"
                ),
                "buggy": (
                    "mindmaps.NodeMap.prototype.remove = function(node) {\n"
                    "  if (this.nodes.hasOwnProperty(node.id)) {\n"
                    "    delete this.nodes[node.id];\n"
                    "    return true;\n"
                    "  }\n"
                    "  return false;\n"
                    "};"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const fs = require('node:fs');\n"
                "const vm = require('node:vm');\n\n"
                "function loadMindmaps() {\n"
                "  const ctx = { mindmaps: {}, console };\n"
                "  vm.createContext(ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/NodeMap.js', 'utf8'), ctx);\n"
                "  return ctx.mindmaps;\n"
                "}\n\n"
                "test('add increments size', () => {\n"
                "  const mm = loadMindmaps();\n"
                "  const m = new mm.NodeMap();\n"
                "  assert.equal(m.add({ id: 'n1' }), true);\n"
                "  assert.equal(m.size(), 1);\n"
                "});\n\n"
                "test('remove decrements size and deletes node', () => {\n"
                "  const mm = loadMindmaps();\n"
                "  const m = new mm.NodeMap();\n"
                "  m.add({ id: 'a' });\n"
                "  m.add({ id: 'b' });\n"
                "  assert.equal(m.remove({ id: 'a' }), true);\n"
                "  assert.equal(m.size(), 1);\n"
                "  assert.equal(m.get('a'), undefined);\n"
                "});\n\n"
                "test('removing missing node returns false and preserves size', () => {\n"
                "  const mm = loadMindmaps();\n"
                "  const m = new mm.NodeMap();\n"
                "  m.add({ id: 'a' });\n"
                "  assert.equal(m.remove({ id: 'missing' }), false);\n"
                "  assert.equal(m.size(), 1);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const fs = require('node:fs');\n"
                "const vm = require('node:vm');\n\n"
                "function loadMindmaps() {\n"
                "  const ctx = { mindmaps: {}, console };\n"
                "  vm.createContext(ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/NodeMap.js', 'utf8'), ctx);\n"
                "  return ctx.mindmaps;\n"
                "}\n\n"
                "test('add and remove all leaves size 0', () => {\n"
                "  const mm = loadMindmaps();\n"
                "  const m = new mm.NodeMap();\n"
                "  for (let i = 0; i < 5; i++) m.add({ id: 'k' + i });\n"
                "  for (let i = 0; i < 5; i++) m.remove({ id: 'k' + i });\n"
                "  assert.equal(m.size(), 0);\n"
                "});\n\n"
                "test('re-adding after remove yields exact count', () => {\n"
                "  const mm = loadMindmaps();\n"
                "  const m = new mm.NodeMap();\n"
                "  m.add({ id: 'x' });\n"
                "  m.remove({ id: 'x' });\n"
                "  m.add({ id: 'x' });\n"
                "  assert.equal(m.size(), 1);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-mindmaps-t02",
        "repo_id": "js_mindmaps",
        "problem_statement": (
            "Coordinated two-file defect in `drichard/mindmaps`: `Point.prototype.add` subtracts "
            "coordinates instead of adding them, AND `NodeMap.prototype.add` overwrites existing "
            "entries and double-counts duplicate node IDs. Fix both `Point` and `NodeMap`."
        ),
        "mutations": [
            {
                "file": "src/js/Point.js",
                "clean": (
                    "mindmaps.Point.prototype.add = function(point) {\n"
                    "  this.x += point.x;\n"
                    "  this.y += point.y;\n"
                    "};"
                ),
                "buggy": (
                    "mindmaps.Point.prototype.add = function(point) {\n"
                    "  this.x -= point.x;\n"
                    "  this.y -= point.y;\n"
                    "};"
                ),
            },
            {
                "file": "src/js/NodeMap.js",
                "clean": (
                    "mindmaps.NodeMap.prototype.add = function(node) {\n"
                    "  if (!this.nodes.hasOwnProperty(node.id)) {\n"
                    "    this.nodes[node.id] = node;\n"
                    "    this.count++;\n"
                    "    return true;\n"
                    "  }\n"
                    "  return false;\n"
                    "};"
                ),
                "buggy": (
                    "mindmaps.NodeMap.prototype.add = function(node) {\n"
                    "  this.nodes[node.id] = node;\n"
                    "  this.count++;\n"
                    "  return true;\n"
                    "};"
                ),
            },
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const fs = require('node:fs');\n"
                "const vm = require('node:vm');\n\n"
                "function loadMM() {\n"
                "  const ctx = { mindmaps: {}, console };\n"
                "  vm.createContext(ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/Point.js', 'utf8'), ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/NodeMap.js', 'utf8'), ctx);\n"
                "  return ctx.mindmaps;\n"
                "}\n\n"
                "test('Point.clone preserves coords', () => {\n"
                "  const mm = loadMM();\n"
                "  const p = new mm.Point(4, 9).clone();\n"
                "  assert.deepEqual([p.x, p.y], [4, 9]);\n"
                "});\n\n"
                "test('Point.add sums x and y', () => {\n"
                "  const mm = loadMM();\n"
                "  const p = new mm.Point(3, 5);\n"
                "  p.add(new mm.Point(7, -2));\n"
                "  assert.deepEqual([p.x, p.y], [10, 3]);\n"
                "});\n\n"
                "test('NodeMap.add rejects duplicate id', () => {\n"
                "  const mm = loadMM();\n"
                "  const m = new mm.NodeMap();\n"
                "  const first = { id: 'n1', label: 'orig' };\n"
                "  assert.equal(m.add(first), true);\n"
                "  assert.equal(m.add({ id: 'n1', label: 'dup' }), false);\n"
                "  assert.equal(m.size(), 1);\n"
                "  assert.equal(m.get('n1').label, 'orig');\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const fs = require('node:fs');\n"
                "const vm = require('node:vm');\n\n"
                "function loadMM() {\n"
                "  const ctx = { mindmaps: {}, console };\n"
                "  vm.createContext(ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/Point.js', 'utf8'), ctx);\n"
                "  vm.runInContext(fs.readFileSync('src/js/NodeMap.js', 'utf8'), ctx);\n"
                "  return ctx.mindmaps;\n"
                "}\n\n"
                "test('Point.add chained offsets', () => {\n"
                "  const mm = loadMM();\n"
                "  const p = new mm.Point(10, 20);\n"
                "  p.add(new mm.Point(1, 2));\n"
                "  p.add(new mm.Point(3, 4));\n"
                "  assert.deepEqual([p.x, p.y], [14, 26]);\n"
                "});\n\n"
                "test('NodeMap duplicate add never inflates count', () => {\n"
                "  const mm = loadMM();\n"
                "  const m = new mm.NodeMap();\n"
                "  m.add({ id: 'a' });\n"
                "  m.add({ id: 'a' });\n"
                "  m.add({ id: 'b' });\n"
                "  assert.equal(m.size(), 2);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },

    # 8. montagejs/collections (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-js-collections-t01",
        "repo_id": "js_collections",
        "problem_statement": (
            "In `montagejs/collections`, `Heap.prototype.float` compares parent and child in the "
            "wrong direction, breaking the max-heap invariant on push. Locate and fix the heap "
            "ordering comparison."
        ),
        "mutations": [
            {
                "file": "heap.js",
                "clean": (
                    "        // If the parent is less than it\n"
                    "        if (this.contentCompare(parent, value) < 0) {\n"
                    "            this.content.set(parentIndex, value);\n"
                    "            this.content.set(index, parent);"
                ),
                "buggy": (
                    "        // If the parent is less than it\n"
                    "        if (this.contentCompare(parent, value) > 0) {\n"
                    "            this.content.set(parentIndex, value);\n"
                    "            this.content.set(index, parent);"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Heap = require('../heap');\n\n"
                "test('heap length tracks pushes', () => {\n"
                "  const h = new Heap([5, 1, 9]);\n"
                "  assert.equal(h.length, 3);\n"
                "});\n\n"
                "test('heap peek returns maximum element', () => {\n"
                "  const h = new Heap([3, 10, 4, 25, 7]);\n"
                "  assert.equal(h.peek(), 25);\n"
                "});\n\n"
                "test('heap pops in descending order', () => {\n"
                "  const h = new Heap([4, 1, 9, 2, 7]);\n"
                "  const out = [];\n"
                "  while (h.length) out.push(h.pop());\n"
                "  assert.deepEqual(out, [9, 7, 4, 2, 1]);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Heap = require('../heap');\n\n"
                "test('pushing increasing sequence maintains max at top', () => {\n"
                "  const h = new Heap();\n"
                "  for (const x of [1, 2, 3, 4, 5, 6]) h.push(x);\n"
                "  assert.equal(h.pop(), 6);\n"
                "  assert.equal(h.pop(), 5);\n"
                "});\n\n"
                "test('negative numbers pop descending', () => {\n"
                "  const h = new Heap([-10, -3, -20, -1]);\n"
                "  assert.deepEqual([h.pop(), h.pop(), h.pop(), h.pop()], [-1, -3, -10, -20]);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-collections-t02",
        "repo_id": "js_collections",
        "problem_statement": (
            "Coordinated two-file bug in `montagejs/collections`: `Deque.prototype.push` computes "
            "the wrong ring-buffer slot index for single-argument pushes, AND `Heap.prototype.pop` "
            "fails to decrement `this.length`. Fix both data structures."
        ),
        "mutations": [
            {
                "file": "deque.js",
                "clean": (
                    "    } else if (argsLength === 1) {\n"
                    "        this.ensureCapacity(length + 1);\n"
                    "        var index = (this.front + length) & (this.capacity - 1);\n"
                    "        this[index] = value;\n"
                    "        this.length = length + 1;\n"
                    "    }"
                ),
                "buggy": (
                    "    } else if (argsLength === 1) {\n"
                    "        this.ensureCapacity(length + 1);\n"
                    "        var index = (this.front + length + 1) & (this.capacity - 1);\n"
                    "        this[index] = value;\n"
                    "        this.length = length + 1;\n"
                    "    }"
                ),
            },
            {
                "file": "heap.js",
                "clean": (
                    "    if (this.content.length > 0) {\n"
                    "        this.content.set(0, top);\n"
                    "        this.sink(0);\n"
                    "    }\n"
                    "    this.length--;\n"
                    "    return result;"
                ),
                "buggy": (
                    "    if (this.content.length > 0) {\n"
                    "        this.content.set(0, top);\n"
                    "        this.sink(0);\n"
                    "    }\n"
                    "    return result;"
                ),
            },
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Deque = require('../deque');\n"
                "const Heap = require('../heap');\n\n"
                "test('deque initial array construction', () => {\n"
                "  const d = new Deque([10, 20]);\n"
                "  assert.equal(d.length, 2);\n"
                "});\n\n"
                "test('deque single push and shift order', () => {\n"
                "  const d = new Deque();\n"
                "  d.push('a');\n"
                "  d.push('b');\n"
                "  d.push('c');\n"
                "  assert.deepEqual([d.shift(), d.shift(), d.shift()], ['a', 'b', 'c']);\n"
                "});\n\n"
                "test('heap pop decrements length', () => {\n"
                "  const h = new Heap([8, 3, 12]);\n"
                "  assert.equal(h.pop(), 12);\n"
                "  assert.equal(h.length, 2);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Deque = require('../deque');\n"
                "const Heap = require('../heap');\n\n"
                "test('deque interleaved push and shift', () => {\n"
                "  const d = new Deque();\n"
                "  d.push(1); d.push(2);\n"
                "  assert.equal(d.shift(), 1);\n"
                "  d.push(3);\n"
                "  assert.deepEqual([d.shift(), d.shift()], [2, 3]);\n"
                "});\n\n"
                "test('heap drains to length 0', () => {\n"
                "  const h = new Heap([5, 1]);\n"
                "  h.pop(); h.pop();\n"
                "  assert.equal(h.length, 0);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },

    # 9. megahertz/electron-log (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-js-electron-log-t01",
        "repo_id": "js_electron_log",
        "problem_statement": (
            "In `electron-log`, `Logger.prototype.compareLevels` has its level priority check "
            "inverted, accepting lower-priority messages while rejecting higher-priority ones. "
            "Locate and fix the level comparison logic."
        ),
        "mutations": [
            {
                "file": "src/core/Logger.js",
                "clean": (
                    "    if (check === -1 || pass === -1) {\n"
                    "      return true;\n"
                    "    }\n\n"
                    "    return check <= pass;"
                ),
                "buggy": (
                    "    if (check === -1 || pass === -1) {\n"
                    "      return true;\n"
                    "    }\n\n"
                    "    return check > pass;"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Logger = require('../src/core/Logger');\n\n"
                "test('unknown level defaults to pass', () => {\n"
                "  const l = new Logger({ logId: 't1' });\n"
                "  assert.equal(l.compareLevels('warn', 'custom'), true);\n"
                "});\n\n"
                "test('error passes when threshold is warn', () => {\n"
                "  const l = new Logger({ logId: 't2' });\n"
                "  assert.equal(l.compareLevels('warn', 'error'), true);\n"
                "  assert.equal(l.compareLevels('warn', 'warn'), true);\n"
                "});\n\n"
                "test('debug is blocked when threshold is warn', () => {\n"
                "  const l = new Logger({ logId: 't3' });\n"
                "  assert.equal(l.compareLevels('warn', 'debug'), false);\n"
                "  assert.equal(l.compareLevels('info', 'silly'), false);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Logger = require('../src/core/Logger');\n\n"
                "test('compareLevels across full ladder', () => {\n"
                "  const l = new Logger({ logId: 'h1' });\n"
                "  assert.equal(l.compareLevels('error', 'error'), true);\n"
                "  assert.equal(l.compareLevels('error', 'warn'), false);\n"
                "  assert.equal(l.compareLevels('silly', 'error'), true);\n"
                "  assert.equal(l.compareLevels('verbose', 'debug'), false);\n"
                "});\n\n"
                "test('compareLevels with custom levels array', () => {\n"
                "  const l = new Logger({ logId: 'h2' });\n"
                "  assert.equal(l.compareLevels('mid', 'high', ['high', 'mid', 'low']), true);\n"
                "  assert.equal(l.compareLevels('mid', 'low', ['high', 'mid', 'low']), false);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-electron-log-t02",
        "repo_id": "js_electron_log",
        "problem_statement": (
            "Coordinated two-file defect in `electron-log`: `Buffering.commit()` fails to clear "
            "its internal buffer after flushing messages (causing duplicate replays on subsequent "
            "commits), AND `scopeFactory` computes `maxLabelLength` using `Math.min` instead of "
            "`Math.max`. Fix both core modules."
        ),
        "mutations": [
            {
                "file": "src/core/Buffering.js",
                "clean": (
                    "  commit() {\n"
                    "    this.enabled = false;\n"
                    "    this.buffer.forEach((item) => this.processMessage(item));\n"
                    "    this.buffer = [];\n"
                    "  }"
                ),
                "buggy": (
                    "  commit() {\n"
                    "    this.enabled = false;\n"
                    "    this.buffer.forEach((item) => this.processMessage(item));\n"
                    "  }"
                ),
            },
            {
                "file": "src/core/scope.js",
                "clean": (
                    "  function scope(label) {\n"
                    "    scope.maxLabelLength = Math.max(scope.maxLabelLength, label.length);"
                ),
                "buggy": (
                    "  function scope(label) {\n"
                    "    scope.maxLabelLength = Math.min(scope.maxLabelLength, label.length);"
                ),
            },
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Buffering = require('../src/core/Buffering');\n"
                "const scopeFactory = require('../src/core/scope');\n\n"
                "test('buffering reject drops buffered messages', () => {\n"
                "  const seen = [];\n"
                "  const b = new Buffering({ processMessage: (m) => seen.push(m) });\n"
                "  b.begin(); b.addMessage('x'); b.reject(); b.commit();\n"
                "  assert.deepEqual(seen, []);\n"
                "});\n\n"
                "test('buffering commit flushes once and clears buffer', () => {\n"
                "  const seen = [];\n"
                "  const b = new Buffering({ processMessage: (m) => seen.push(m) });\n"
                "  b.begin(); b.addMessage('m1'); b.addMessage('m2');\n"
                "  b.commit();\n"
                "  b.commit();\n"
                "  assert.deepEqual(seen, ['m1', 'm2']);\n"
                "  assert.equal(b.buffer.length, 0);\n"
                "});\n\n"
                "test('scope tracks maximum label length', () => {\n"
                "  const sc = scopeFactory({ levels: ['info'], logData: () => {} });\n"
                "  sc('auth');\n"
                "  sc('database-pool');\n"
                "  sc('ui');\n"
                "  assert.equal(sc.maxLabelLength, 13);\n"
                "  assert.equal(sc.labelLength, 13);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const Buffering = require('../src/core/Buffering');\n"
                "const scopeFactory = require('../src/core/scope');\n\n"
                "test('second buffering session only commits new messages', () => {\n"
                "  const seen = [];\n"
                "  const b = new Buffering({ processMessage: (m) => seen.push(m) });\n"
                "  b.begin(); b.addMessage(1); b.commit();\n"
                "  b.begin(); b.addMessage(2); b.commit();\n"
                "  assert.deepEqual(seen, [1, 2]);\n"
                "});\n\n"
                "test('scope labelLength reflects longest label', () => {\n"
                "  const sc = scopeFactory({ levels: ['info'], logData: () => {} });\n"
                "  sc('a');\n"
                "  sc('scheduler-worker');\n"
                "  assert.equal(sc.labelLength, 16);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },

    # 10. StephenGrider/AlgoCasts (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-js-algocasts-t01",
        "repo_id": "js_algocasts",
        "problem_statement": (
            "In `AlgoCasts`, the `merge` helper inside `completed_exercises/sorting/index.js` "
            "selects elements in descending order instead of ascending order, breaking `mergeSort`. "
            "Locate and fix the merge comparison."
        ),
        "mutations": [
            {
                "file": "completed_exercises/sorting/index.js",
                "clean": (
                    "  while (left.length && right.length) {\n"
                    "    if (left[0] < right[0]) {\n"
                    "      results.push(left.shift());\n"
                    "    } else {\n"
                    "      results.push(right.shift());\n"
                    "    }\n"
                    "  }"
                ),
                "buggy": (
                    "  while (left.length && right.length) {\n"
                    "    if (left[0] > right[0]) {\n"
                    "      results.push(left.shift());\n"
                    "    } else {\n"
                    "      results.push(right.shift());\n"
                    "    }\n"
                    "  }"
                ),
            }
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const { bubbleSort, mergeSort, merge } = require('../completed_exercises/sorting');\n\n"
                "test('bubbleSort sorts ascending', () => {\n"
                "  assert.deepEqual(bubbleSort([4, 1, 3, 2]), [1, 2, 3, 4]);\n"
                "});\n\n"
                "test('merge combines two sorted arrays ascending', () => {\n"
                "  assert.deepEqual(merge([1, 5, 9], [2, 6, 10]), [1, 2, 5, 6, 9, 10]);\n"
                "});\n\n"
                "test('mergeSort sorts negative and positive integers', () => {\n"
                "  assert.deepEqual(mergeSort([100, -40, 500, -124, 0, 21, 7]), [-124, -40, 0, 7, 21, 100, 500]);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const { mergeSort, merge } = require('../completed_exercises/sorting');\n\n"
                "test('merge with duplicates', () => {\n"
                "  assert.deepEqual(merge([1, 3, 3], [2, 3, 4]), [1, 2, 3, 3, 3, 4]);\n"
                "});\n\n"
                "test('mergeSort reversed input', () => {\n"
                "  assert.deepEqual(mergeSort([9, 8, 7, 6, 5, 4]), [4, 5, 6, 7, 8, 9]);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },
    {
        "id": "wave41-js-algocasts-t02",
        "repo_id": "js_algocasts",
        "problem_statement": (
            "Coordinated two-file bug in `AlgoCasts`: `BST` `contains()` traverses the wrong child "
            "branch in `completed_exercises/bst/index.js`, AND `LinkedList.removeAt()` skips the "
            "wrong predecessor index in `completed_exercises/linkedlist/index.js`. Fix both modules."
        ),
        "mutations": [
            {
                "file": "completed_exercises/bst/index.js",
                "clean": (
                    "    if (this.data < data && this.right) {\n"
                    "      return this.right.contains(data);\n"
                    "    } else if (this.data > data && this.left) {\n"
                    "      return this.left.contains(data);\n"
                    "    }"
                ),
                "buggy": (
                    "    if (this.data < data && this.left) {\n"
                    "      return this.left.contains(data);\n"
                    "    } else if (this.data > data && this.right) {\n"
                    "      return this.right.contains(data);\n"
                    "    }"
                ),
            },
            {
                "file": "completed_exercises/linkedlist/index.js",
                "clean": (
                    "    const previous = this.getAt(index - 1);\n"
                    "    if (!previous || !previous.next) {\n"
                    "      return;\n"
                    "    }\n"
                    "    previous.next = previous.next.next;"
                ),
                "buggy": (
                    "    const previous = this.getAt(index);\n"
                    "    if (!previous || !previous.next) {\n"
                    "      return;\n"
                    "    }\n"
                    "    previous.next = previous.next.next;"
                ),
            },
        ],
        "public_files": {
            "tests/wave41_pub.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const BSTNode = require('../completed_exercises/bst');\n"
                "const { LinkedList } = require('../completed_exercises/linkedlist');\n\n"
                "test('bst root lookup works', () => {\n"
                "  const n = new BSTNode(10);\n"
                "  assert.equal(n.contains(10), n);\n"
                "});\n\n"
                "test('bst contains finds left and right descendants', () => {\n"
                "  const n = new BSTNode(10);\n"
                "  for (const v of [5, 15, 2, 7, 12, 20]) n.insert(v);\n"
                "  assert.equal(n.contains(20).data, 20);\n"
                "  assert.equal(n.contains(2).data, 2);\n"
                "  assert.equal(n.contains(99), null);\n"
                "});\n\n"
                "test('linkedlist removeAt removes exact index', () => {\n"
                "  const l = new LinkedList();\n"
                "  for (const v of ['a', 'b', 'c', 'd']) l.insertLast(v);\n"
                "  l.removeAt(1);\n"
                "  assert.deepEqual([...l].map((x) => x.data), ['a', 'c', 'd']);\n"
                "});\n"
            )
        },
        "hidden_files": {
            "tests/wave41_hid.test.cjs": (
                "const test = require('node:test');\n"
                "const assert = require('node:assert/strict');\n"
                "const BSTNode = require('../completed_exercises/bst');\n"
                "const { LinkedList } = require('../completed_exercises/linkedlist');\n\n"
                "test('bst deep chain lookup', () => {\n"
                "  const n = new BSTNode(50);\n"
                "  for (const v of [25, 75, 60, 90, 10]) n.insert(v);\n"
                "  assert.equal(n.contains(60).data, 60);\n"
                "  assert.equal(n.contains(10).data, 10);\n"
                "});\n\n"
                "test('linkedlist removeAt tail element', () => {\n"
                "  const l = new LinkedList();\n"
                "  for (const v of [1, 2, 3]) l.insertLast(v);\n"
                "  l.removeAt(2);\n"
                "  assert.deepEqual([...l].map((x) => x.data), [1, 2]);\n"
                "});\n"
            )
        },
        "public_test_cmd": "node --test tests/wave41_pub.test.cjs",
        "hidden_test_cmd": "node --test tests/wave41_hid.test.cjs",
    },

    # =========================================================================
    # GO (5 repos: 4 train, 1 eval -> 9 train + 2 eval = 11 tasks)
    # =========================================================================
    # 11. montanaflynn/stats (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-go-stats-t01",
        "repo_id": "go_stats",
        "problem_statement": (
            "In `montanaflynn/stats`, `Median` returns the wrong value for even-length slices "
            "because the slice bounds around the two middle elements are off by one. Locate and "
            "fix `Median`."
        ),
        "mutations": [
            {
                "file": "median.go",
                "clean": (
                    "\t} else if l%2 == 0 {\n"
                    "\t\tmedian, _ = Mean(c[l/2-1 : l/2+1])\n"
                    "\t} else {"
                ),
                "buggy": (
                    "\t} else if l%2 == 0 {\n"
                    "\t\tmedian, _ = Mean(c[l/2 : l/2+1])\n"
                    "\t} else {"
                ),
            }
        ],
        "public_files": {
            "wave41_pub_test.go": (
                "package stats\n\n"
                "import (\n"
                "\t\"math\"\n"
                "\t\"testing\"\n"
                ")\n\n"
                "func TestWave41PubOddMedian(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{5, 1, 9})\n"
                "\tif err != nil || m != 5 {\n"
                "\t\tt.Fatalf(\"got %v, %v\", m, err)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubEvenMedian(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{10, 2, 8, 4})\n"
                "\tif err != nil || math.Abs(m-6.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 6.0, got %v (err=%v)\", m, err)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubEvenTwoElem(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{1, 9})\n"
                "\tif err != nil || math.Abs(m-5.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 5.0, got %v (err=%v)\", m, err)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "wave41_hid_test.go": (
                "package stats\n\n"
                "import (\n"
                "\t\"math\"\n"
                "\t\"testing\"\n"
                ")\n\n"
                "func TestWave41HidEvenSix(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{100, 10, 20, 30, 40, 200})\n"
                "\tif err != nil || math.Abs(m-35.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 35.0, got %v\", m)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidNegativeEven(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{-10, -2, -6, -4})\n"
                "\tif err != nil || math.Abs(m-(-5.0)) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected -5.0, got %v\", m)\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub .",
        "hidden_test_cmd": "go test -v -run TestWave41Hid .",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-stats-t02",
        "repo_id": "go_stats",
        "problem_statement": (
            "In `montanaflynn/stats`, `SampleVariance` computes population variance instead of "
            "applying Bessel's correction (`n - 1`). Locate and fix the variance computation."
        ),
        "mutations": [
            {
                "file": "variance.go",
                "clean": (
                    "\t// When getting the mean of the squared differences\n"
                    "\t// \"sample\" will allow us to know if it's a sample\n"
                    "\t// or population and wether to subtract by one or not\n"
                    "\treturn variance / float64((input.Len() - (1 * sample))), e"
                ),
                "buggy": (
                    "\t// When getting the mean of the squared differences\n"
                    "\t// \"sample\" will allow us to know if it's a sample\n"
                    "\t// or population and wether to subtract by one or not\n"
                    "\treturn variance / float64(input.Len()), e"
                ),
            }
        ],
        "public_files": {
            "wave41_pub_test.go": (
                "package stats\n\n"
                "import (\n"
                "\t\"math\"\n"
                "\t\"testing\"\n"
                ")\n\n"
                "func TestWave41PubPopulationVariance(t *testing.T) {\n"
                "\tv, err := PopulationVariance(Float64Data{2, 4, 4, 4, 5, 5, 7, 9})\n"
                "\tif err != nil || math.Abs(v-4.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 4.0, got %v\", v)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubSampleVariance(t *testing.T) {\n"
                "\tv, err := SampleVariance(Float64Data{2, 4, 6})\n"
                "\tif err != nil || math.Abs(v-4.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 4.0, got %v\", v)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubSampleVarianceFour(t *testing.T) {\n"
                "\tv, err := SampleVariance(Float64Data{1, 2, 3, 4})\n"
                "\tif err != nil || math.Abs(v-5.0/3.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 1.666667, got %v\", v)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "wave41_hid_test.go": (
                "package stats\n\n"
                "import (\n"
                "\t\"math\"\n"
                "\t\"testing\"\n"
                ")\n\n"
                "func TestWave41HidSampleVarianceLarge(t *testing.T) {\n"
                "\tv, err := SampleVariance(Float64Data{10, 20, 30, 40, 50})\n"
                "\tif err != nil || math.Abs(v-250.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 250.0, got %v\", v)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidSampleStdDev(t *testing.T) {\n"
                "\ts, err := StandardDeviationSample(Float64Data{2, 4, 6})\n"
                "\tif err != nil || math.Abs(s-2.0) > 1e-9 {\n"
                "\t\tt.Fatalf(\"expected 2.0, got %v\", s)\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub .",
        "hidden_test_cmd": "go test -v -run TestWave41Hid .",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-stats-t03",
        "repo_id": "go_stats",
        "problem_statement": (
            "Coordinated two-file defect in `montanaflynn/stats`: `Median` returns the wrong "
            "element for odd-length slices, AND `SampleVariance` fails to reject single-element "
            "slices with `ErrTooFew`. Locate and fix both files."
        ),
        "mutations": [
            {
                "file": "median.go",
                "clean": (
                    "\t} else {\n"
                    "\t\tmedian = c[l/2]\n"
                    "\t}"
                ),
                "buggy": (
                    "\t} else {\n"
                    "\t\tmedian = c[l/2-1]\n"
                    "\t}"
                ),
            },
            {
                "file": "variance.go",
                "clean": (
                    "func SampleVariance(input Float64Data) (svar float64, err error) {\n\n"
                    "\tif input.Len() == 1 {\n"
                    "\t\treturn math.NaN(), ErrTooFew\n"
                    "\t}"
                ),
                "buggy": (
                    "func SampleVariance(input Float64Data) (svar float64, err error) {\n\n"
                    "\tif input.Len() == 0 {\n"
                    "\t\treturn math.NaN(), ErrTooFew\n"
                    "\t}"
                ),
            },
        ],
        "public_files": {
            "wave41_pub_test.go": (
                "package stats\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubEvenMedianOk(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{2, 4, 6, 8})\n"
                "\tif err != nil || m != 5 {\n"
                "\t\tt.Fatalf(\"got %v, %v\", m, err)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubOddMedian(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{10, 30, 20, 50, 40})\n"
                "\tif err != nil || m != 30 {\n"
                "\t\tt.Fatalf(\"expected 30, got %v\", m)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubSingleElemSampleVariance(t *testing.T) {\n"
                "\t_, err := SampleVariance(Float64Data{42})\n"
                "\tif err != ErrTooFew {\n"
                "\t\tt.Fatalf(\"expected ErrTooFew, got %v\", err)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "wave41_hid_test.go": (
                "package stats\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidSingleElemMedian(t *testing.T) {\n"
                "\tm, err := Median(Float64Data{7})\n"
                "\tif err != nil || m != 7 {\n"
                "\t\tt.Fatalf(\"expected 7, got %v, %v\", m, err)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidEmptySampleVariance(t *testing.T) {\n"
                "\t_, err := SampleVariance(Float64Data{})\n"
                "\tif err != EmptyInputErr {\n"
                "\t\tt.Fatalf(\"expected EmptyInputErr, got %v\", err)\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub .",
        "hidden_test_cmd": "go test -v -run TestWave41Hid .",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },

    # 12. reugn/go-quartz (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-go-quartz-t01",
        "repo_id": "go_quartz",
        "problem_statement": (
            "In `reugn/go-quartz`, `lastDayOfMonth` in the cron state machine utilities returns "
            "an off-by-one day count for every month. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "internal/csm/util.go",
                "clean": (
                    "func lastDayOfMonth(year, month int) int {\n"
                    "\tfirstDayOfMonth := makeDateTime(year, month, 1)\n"
                    "\treturn firstDayOfMonth.AddDate(0, 1, -1).Day()\n"
                    "}"
                ),
                "buggy": (
                    "func lastDayOfMonth(year, month int) int {\n"
                    "\tfirstDayOfMonth := makeDateTime(year, month, 1)\n"
                    "\treturn firstDayOfMonth.AddDate(0, 1, -2).Day()\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "internal/csm/wave41_pub_test.go": (
                "package csm\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubWeekday(t *testing.T) {\n"
                "\tif !isWeekday(makeDateTime(2024, 1, 3)) {\n"
                "\t\tt.Fatalf(\"2024-01-03 should be weekday\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubLeapFeb(t *testing.T) {\n"
                "\tif got := lastDayOfMonth(2024, 2); got != 29 {\n"
                "\t\tt.Fatalf(\"expected 29, got %d\", got)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubNonLeapFebAndApr(t *testing.T) {\n"
                "\tif got := lastDayOfMonth(2023, 2); got != 28 {\n"
                "\t\tt.Fatalf(\"expected 28, got %d\", got)\n"
                "\t}\n"
                "\tif got := lastDayOfMonth(2024, 4); got != 30 {\n"
                "\t\tt.Fatalf(\"expected 30, got %d\", got)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "internal/csm/wave41_hid_test.go": (
                "package csm\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidLongMonths(t *testing.T) {\n"
                "\tfor _, m := range []int{1, 3, 5, 7, 8, 10, 12} {\n"
                "\t\tif got := lastDayOfMonth(2025, m); got != 31 {\n"
                "\t\t\tt.Fatalf(\"month %d: expected 31, got %d\", m, got)\n"
                "\t\t}\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidCenturyNonLeap(t *testing.T) {\n"
                "\tif got := lastDayOfMonth(1900, 2); got != 28 {\n"
                "\t\tt.Fatalf(\"expected 28, got %d\", got)\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./internal/csm",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./internal/csm",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-quartz-t02",
        "repo_id": "go_quartz",
        "problem_statement": (
            "Coordinated two-file defect in `reugn/go-quartz/internal/csm`: `isWeekday` in "
            "`util.go` misclassifies weekends, AND `isValidDate` in `fn_next.go` rejects the "
            "last day of the month (using strict `<` instead of `<=`). Locate and fix both files."
        ),
        "mutations": [
            {
                "file": "internal/csm/util.go",
                "clean": (
                    "func isWeekday(t time.Time) bool {\n"
                    "\treturn t.Weekday() != time.Saturday && t.Weekday() != time.Sunday\n"
                    "}"
                ),
                "buggy": (
                    "func isWeekday(t time.Time) bool {\n"
                    "\treturn t.Weekday() != time.Saturday || t.Weekday() != time.Sunday\n"
                    "}"
                ),
            },
            {
                "file": "internal/csm/fn_next.go",
                "clean": (
                    "func (csm *CronStateMachine) isValidDate() bool {\n"
                    "\treturn csm.day.Value() <= csm.day.max()\n"
                    "}"
                ),
                "buggy": (
                    "func (csm *CronStateMachine) isValidDate() bool {\n"
                    "\treturn csm.day.Value() < csm.day.max()\n"
                    "}"
                ),
            },
        ],
        "public_files": {
            "internal/csm/wave41_pub_test.go": (
                "package csm\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubContains(t *testing.T) {\n"
                "\tif !contains([]int{1, 2, 3}, 2) || contains([]int{1, 2, 3}, 9) {\n"
                "\t\tt.Fatalf(\"contains broken\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubWeekendRejected(t *testing.T) {\n"
                "\tsat := makeDateTime(2024, 1, 6)\n"
                "\tsun := makeDateTime(2024, 1, 7)\n"
                "\tif isWeekday(sat) || isWeekday(sun) {\n"
                "\t\tt.Fatalf(\"weekend reported as weekday\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubClosestWeekdayAndMonthEnd(t *testing.T) {\n"
                "\tif d := closestWeekday(makeDateTime(2024, 1, 6)); d != 5 {\n"
                "\t\tt.Fatalf(\"expected 5, got %d\", d)\n"
                "\t}\n"
                "\tmonth := NewCommonNode(1, 1, 12, []int{1})\n"
                "\tyear := NewCommonNode(2024, 2024, 2099, []int{2024})\n"
                "\tm := NewCronStateMachine(\n"
                "\t\tNewCommonNode(0, 0, 59, []int{0}),\n"
                "\t\tNewCommonNode(0, 0, 59, []int{0}),\n"
                "\t\tNewCommonNode(0, 0, 23, []int{12}),\n"
                "\t\tNewMonthDayNode(31, 1, 31, 0, []int{31}, month, year),\n"
                "\t\tmonth,\n"
                "\t\tyear,\n"
                "\t)\n"
                "\tif !m.isValidDate() {\n"
                "\t\tt.Fatalf(\"Jan 31 must be a valid date\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "internal/csm/wave41_hid_test.go": (
                "package csm\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidClosestWeekdayMonthStart(t *testing.T) {\n"
                "\t// 2024-06-01 is Saturday -> closest weekday within June is Monday June 3\n"
                "\tif d := closestWeekday(makeDateTime(2024, 6, 1)); d != 3 {\n"
                "\t\tt.Fatalf(\"expected 3, got %d\", d)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidFeb29Valid(t *testing.T) {\n"
                "\tmonth := NewCommonNode(2, 1, 12, []int{2})\n"
                "\tyear := NewCommonNode(2024, 2024, 2099, []int{2024})\n"
                "\tm := NewCronStateMachine(\n"
                "\t\tNewCommonNode(0, 0, 59, []int{0}),\n"
                "\t\tNewCommonNode(0, 0, 59, []int{0}),\n"
                "\t\tNewCommonNode(0, 0, 23, []int{0}),\n"
                "\t\tNewMonthDayNode(29, 1, 29, 0, []int{29}, month, year),\n"
                "\t\tmonth,\n"
                "\t\tyear,\n"
                "\t)\n"
                "\tif !m.isValidDate() {\n"
                "\t\tt.Fatalf(\"Feb 29 2024 must be valid\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./internal/csm",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./internal/csm",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },

    # 13. timtadh/data-structures (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-go-timtadh-t01",
        "repo_id": "go_timtadh_ds",
        "problem_statement": (
            "In `timtadh/data-structures`, `heap.Heap.gte` has its min-heap and max-heap "
            "comparison signs inverted, causing min-heaps to behave like max-heaps and vice versa. "
            "Locate and fix the comparator."
        ),
        "mutations": [
            {
                "file": "heap/pq.go",
                "clean": (
                    "func (h *Heap) gte(i, j int) bool {\n"
                    "\tif h.min {\n"
                    "\t\treturn h.list[i].priority <= h.list[j].priority\n"
                    "\t} else {\n"
                    "\t\treturn h.list[i].priority >= h.list[j].priority\n"
                    "\t}\n"
                    "}"
                ),
                "buggy": (
                    "func (h *Heap) gte(i, j int) bool {\n"
                    "\tif h.min {\n"
                    "\t\treturn h.list[i].priority >= h.list[j].priority\n"
                    "\t} else {\n"
                    "\t\treturn h.list[i].priority <= h.list[j].priority\n"
                    "\t}\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "heap/wave41_pub_test.go": (
                "package heap\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubEmptyPop(t *testing.T) {\n"
                "\th := NewMinHeap(4)\n"
                "\tif h.Pop() != nil || h.Size() != 0 {\n"
                "\t\tt.Fatalf(\"expected nil empty pop\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubMinHeapOrder(t *testing.T) {\n"
                "\th := NewMinHeap(8)\n"
                "\tfor _, p := range []int{30, 10, 50, 20, 40} {\n"
                "\t\th.Push(p, p)\n"
                "\t}\n"
                "\tfor _, want := range []int{10, 20, 30, 40, 50} {\n"
                "\t\tif got := h.Pop(); got != want {\n"
                "\t\t\tt.Fatalf(\"want %d, got %v\", want, got)\n"
                "\t\t}\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubMaxHeapOrder(t *testing.T) {\n"
                "\th := NewMaxHeap(8)\n"
                "\tfor _, p := range []int{5, 1, 9, 3} {\n"
                "\t\th.Push(p, p)\n"
                "\t}\n"
                "\tif got := h.Pop(); got != 9 {\n"
                "\t\tt.Fatalf(\"want 9, got %v\", got)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "heap/wave41_hid_test.go": (
                "package heap\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidVerifyInvariant(t *testing.T) {\n"
                "\th := NewMinHeap(16)\n"
                "\tfor _, p := range []int{9, 4, 7, 1, 8, 2, 6, 3, 5} {\n"
                "\t\th.Push(p, p)\n"
                "\t}\n"
                "\tif err := h.Verify(); err != nil {\n"
                "\t\tt.Fatalf(\"heap invariant violated: %v\", err)\n"
                "\t}\n"
                "\tif h.Peek() != 1 {\n"
                "\t\tt.Fatalf(\"expected peek 1, got %v\", h.Peek())\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidMaxVerify(t *testing.T) {\n"
                "\th := NewMaxHeap(16)\n"
                "\tfor _, p := range []int{2, 8, 4, 10, 6} {\n"
                "\t\th.Push(p, p)\n"
                "\t}\n"
                "\tif err := h.Verify(); err != nil {\n"
                "\t\tt.Fatalf(\"max heap invariant violated: %v\", err)\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./heap",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./heap",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-timtadh-t02",
        "repo_id": "go_timtadh_ds",
        "problem_statement": (
            "Coordinated two-package defect in `timtadh/data-structures`: `heap.Heap.fixUp` stops "
            "sifting prematurely (never bubbling to root index 0), AND `avl.AvlTree.Remove` does "
            "not update `self.root` with the rebalanced `new_root`. Fix both packages."
        ),
        "mutations": [
            {
                "file": "heap/pq.go",
                "clean": (
                    "func (h *Heap) fixUp(k int) {\n"
                    "\tparent := (k+1)/2 - 1\n"
                    "\tfor k > 0 {"
                ),
                "buggy": (
                    "func (h *Heap) fixUp(k int) {\n"
                    "\tparent := (k+1)/2 - 1\n"
                    "\tfor k > 1 {"
                ),
            },
            {
                "file": "tree/avl/avltree.go",
                "clean": (
                    "func (self *AvlTree) Remove(key types.Hashable) (value interface{}, err error) {\n"
                    "\tnew_root, value, err := self.root.Remove(key)\n"
                    "\tif err != nil {\n"
                    "\t\treturn nil, err\n"
                    "\t}\n"
                    "\tself.root = new_root\n"
                    "\treturn value, nil\n"
                    "}"
                ),
                "buggy": (
                    "func (self *AvlTree) Remove(key types.Hashable) (value interface{}, err error) {\n"
                    "\t_, value, err = self.root.Remove(key)\n"
                    "\tif err != nil {\n"
                    "\t\treturn nil, err\n"
                    "\t}\n"
                    "\treturn value, nil\n"
                    "}"
                ),
            },
        ],
        "public_files": {
            "heap/wave41_pub_test.go": (
                "package heap_test\n\n"
                "import (\n"
                "\t\"testing\"\n"
                "\t\"github.com/timtadh/data-structures/heap\"\n"
                "\t\"github.com/timtadh/data-structures/tree/avl\"\n"
                "\t\"github.com/timtadh/data-structures/types\"\n"
                ")\n\n"
                "func TestWave41PubAvlPutGet(t *testing.T) {\n"
                "\ttr := avl.NewAvlTree()\n"
                "\ttr.Put(types.Int(10), \"ten\")\n"
                "\tv, err := tr.Get(types.Int(10))\n"
                "\tif err != nil || v != \"ten\" {\n"
                "\t\tt.Fatalf(\"got %v, %v\", v, err)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubHeapBubbleToRoot(t *testing.T) {\n"
                "\th := heap.NewMinHeap(4)\n"
                "\th.Push(10, \"a\")\n"
                "\th.Push(1, \"b\")\n"
                "\tif got := h.Peek(); got != \"b\" {\n"
                "\t\tt.Fatalf(\"expected 'b' at root, got %v\", got)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubAvlRemoveRoot(t *testing.T) {\n"
                "\ttr := avl.NewAvlTree()\n"
                "\ttr.Put(types.Int(5), \"five\")\n"
                "\t_, err := tr.Remove(types.Int(5))\n"
                "\tif err != nil {\n"
                "\t\tt.Fatalf(\"remove err: %v\", err)\n"
                "\t}\n"
                "\tif tr.Has(types.Int(5)) || tr.Size() != 0 {\n"
                "\t\tt.Fatalf(\"root not removed: size=%d\", tr.Size())\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "heap/wave41_hid_test.go": (
                "package heap_test\n\n"
                "import (\n"
                "\t\"testing\"\n"
                "\t\"github.com/timtadh/data-structures/heap\"\n"
                "\t\"github.com/timtadh/data-structures/tree/avl\"\n"
                "\t\"github.com/timtadh/data-structures/types\"\n"
                ")\n\n"
                "func TestWave41HidMaxHeapTwoItems(t *testing.T) {\n"
                "\th := heap.NewMaxHeap(4)\n"
                "\th.Push(2, \"low\")\n"
                "\th.Push(99, \"high\")\n"
                "\tif h.Pop() != \"high\" {\n"
                "\t\tt.Fatalf(\"expected high\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidAvlRemoveAll(t *testing.T) {\n"
                "\ttr := avl.NewAvlTree()\n"
                "\tfor _, k := range []int{2, 1, 3} {\n"
                "\t\ttr.Put(types.Int(k), k)\n"
                "\t}\n"
                "\tfor _, k := range []int{2, 1, 3} {\n"
                "\t\t_, err := tr.Remove(types.Int(k))\n"
                "\t\tif err != nil { t.Fatalf(\"err=%v\", err) }\n"
                "\t}\n"
                "\tif tr.Size() != 0 { t.Fatalf(\"expected empty tree, size=%d\", tr.Size()) }\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./heap",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./heap",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },

    # 14. ohler55/ojg (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-go-ojg-t01",
        "repo_id": "go_ojg",
        "problem_statement": (
            "In `ohler55/ojg`, `alt.Bool` parses case-insensitive `'true'` and `'false'` strings "
            "incorrectly (returning inverted booleans). Locate and fix `alt.Bool`."
        ),
        "mutations": [
            {
                "file": "alt/bool.go",
                "clean": (
                    "\t\tcase strings.EqualFold(tv, \"true\"):\n"
                    "\t\t\tb = true\n"
                    "\t\tcase strings.EqualFold(tv, \"false\"):\n"
                    "\t\t\tb = false"
                ),
                "buggy": (
                    "\t\tcase strings.EqualFold(tv, \"true\"):\n"
                    "\t\t\tb = false\n"
                    "\t\tcase strings.EqualFold(tv, \"false\"):\n"
                    "\t\t\tb = true"
                ),
            }
        ],
        "public_files": {
            "alt/wave41_pub_test.go": (
                "package alt\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubNativeBool(t *testing.T) {\n"
                "\tif !Bool(true) || Bool(false) {\n"
                "\t\tt.Fatalf(\"native bool broken\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubStringTrue(t *testing.T) {\n"
                "\tif !Bool(\"true\") || !Bool(\"TRUE\") {\n"
                "\t\tt.Fatalf(\"expected true for 'true'/'TRUE'\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubStringFalse(t *testing.T) {\n"
                "\tif Bool(\"false\") || Bool(\"False\") {\n"
                "\t\tt.Fatalf(\"expected false for 'false'/'False'\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "alt/wave41_hid_test.go": (
                "package alt\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidMixedCaseAndDefault(t *testing.T) {\n"
                "\tif !Bool(\"TrUe\", false) {\n"
                "\t\tt.Fatalf(\"expected true\")\n"
                "\t}\n"
                "\tif Bool(\"FaLsE\", true) {\n"
                "\t\tt.Fatalf(\"expected false\")\n"
                "\t}\n"
                "\tif !Bool(\"unknown\", true) {\n"
                "\t\tt.Fatalf(\"expected default true\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidNilDefault(t *testing.T) {\n"
                "\tif !Bool(nil, false, true) {\n"
                "\t\tt.Fatalf(\"expected second default true\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./alt",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./alt",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-ojg-t02",
        "repo_id": "go_ojg",
        "problem_statement": (
            "Coordinated two-file defect in `ohler55/ojg/alt`: `alt.Checksum` ignores slice "
            "elements when computing CRC64 digests (so distinct arrays collide), AND `alt.Bool` "
            "ignores the fallback default for unrecognized non-string types. Fix both files."
        ),
        "mutations": [
            {
                "file": "alt/checksum.go",
                "clean": (
                    "\tcase []any:\n"
                    "\t\tb = append(b, '[')\n"
                    "\t\tfor _, v2 := range tv {\n"
                    "\t\t\tb = checksumAppend(b, v2)\n"
                    "\t\t\tb = append(b, ',')\n"
                    "\t\t}\n"
                    "\t\tb = append(b, ']')"
                ),
                "buggy": (
                    "\tcase []any:\n"
                    "\t\tb = append(b, '[')\n"
                    "\t\tb = append(b, ']')"
                ),
            },
            {
                "file": "alt/bool.go",
                "clean": (
                    "\tdefault:\n"
                    "\t\tif 0 < len(defaults) {\n"
                    "\t\t\tb = defaults[0]\n"
                    "\t\t}"
                ),
                "buggy": (
                    "\tdefault:\n"
                    "\t\tif 1 < len(defaults) {\n"
                    "\t\t\tb = defaults[0]\n"
                    "\t\t}"
                ),
            },
        ],
        "public_files": {
            "alt/wave41_pub_test.go": (
                "package alt\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubChecksumStringDiff(t *testing.T) {\n"
                "\tif Checksum(\"abc\") == Checksum(\"xyz\") {\n"
                "\t\tt.Fatalf(\"string checksums collided\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubChecksumSliceDistinct(t *testing.T) {\n"
                "\tc1 := Checksum([]any{1, 2, 3})\n"
                "\tc2 := Checksum([]any{1, 2, 4})\n"
                "\tif c1 == c2 {\n"
                "\t\tt.Fatalf(\"distinct slices produced identical checksum %x\", c1)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubBoolDefaultFallback(t *testing.T) {\n"
                "\tif !Bool(12345, true) {\n"
                "\t\tt.Fatalf(\"expected default true for int fallback\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "alt/wave41_hid_test.go": (
                "package alt\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidChecksumNestedSlices(t *testing.T) {\n"
                "\ta := Checksum([]any{\"x\", []any{10, 20}})\n"
                "\tb := Checksum([]any{\"x\", []any{10, 21}})\n"
                "\tif a == b {\n"
                "\t\tt.Fatalf(\"nested slices collided\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidBoolStructDefault(t *testing.T) {\n"
                "\tif !Bool(struct{}{}, true) {\n"
                "\t\tt.Fatalf(\"expected default true for struct\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./alt",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./alt",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },

    # 15. zyedidia/generic (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-go-generic-t01",
        "repo_id": "go_generic",
        "problem_statement": (
            "In `zyedidia/generic`, `Stack.Pop` returns the bottom element instead of the top "
            "(LIFO) element. Locate and fix `Stack.Pop`."
        ),
        "mutations": [
            {
                "file": "stack/stack.go",
                "clean": (
                    "func (s *Stack[T]) Pop() (t T) {\n"
                    "\tif len(s.entries) == 0 {\n"
                    "\t\treturn t\n"
                    "\t}\n"
                    "\tv := s.entries[len(s.entries)-1]\n"
                    "\ts.entries = s.entries[:len(s.entries)-1]\n"
                    "\treturn v\n"
                    "}"
                ),
                "buggy": (
                    "func (s *Stack[T]) Pop() (t T) {\n"
                    "\tif len(s.entries) == 0 {\n"
                    "\t\treturn t\n"
                    "\t}\n"
                    "\tv := s.entries[0]\n"
                    "\ts.entries = s.entries[1:]\n"
                    "\treturn v\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "stack/wave41_pub_test.go": (
                "package stack\n\n"
                "import \"testing\"\n\n"
                "func TestWave41PubEmptyPop(t *testing.T) {\n"
                "\ts := New[int]()\n"
                "\tif s.Pop() != 0 || s.Size() != 0 {\n"
                "\t\tt.Fatalf(\"empty pop failed\")\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubLifoPop(t *testing.T) {\n"
                "\ts := New[string]()\n"
                "\ts.Push(\"first\")\n"
                "\ts.Push(\"second\")\n"
                "\ts.Push(\"third\")\n"
                "\tif got := s.Pop(); got != \"third\" {\n"
                "\t\tt.Fatalf(\"want third, got %q\", got)\n"
                "\t}\n"
                "\tif got := s.Pop(); got != \"second\" {\n"
                "\t\tt.Fatalf(\"want second, got %q\", got)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubPeekMatchesPop(t *testing.T) {\n"
                "\ts := New[int]()\n"
                "\ts.Push(10); s.Push(20)\n"
                "\tif s.Peek() != s.Pop() {\n"
                "\t\tt.Fatalf(\"Peek and Pop disagreed\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "stack/wave41_hid_test.go": (
                "package stack\n\n"
                "import \"testing\"\n\n"
                "func TestWave41HidLifoNumbers(t *testing.T) {\n"
                "\ts := New[int]()\n"
                "\tfor i := 1; i <= 5; i++ { s.Push(i) }\n"
                "\tfor want := 5; want >= 1; want-- {\n"
                "\t\tif got := s.Pop(); got != want {\n"
                "\t\t\tt.Fatalf(\"want %d, got %d\", want, got)\n"
                "\t\t}\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41HidCopyIndependent(t *testing.T) {\n"
                "\ts := New[int]()\n"
                "\ts.Push(7); s.Push(8)\n"
                "\tc := s.Copy()\n"
                "\tif c.Pop() != 8 || s.Peek() != 8 {\n"
                "\t\tt.Fatalf(\"copy/pop mismatch\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./stack",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./stack",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },
    {
        "id": "wave41-go-generic-t02",
        "repo_id": "go_generic",
        "problem_statement": (
            "Coordinated two-package defect in `zyedidia/generic`: `list.List.PushBackNode` "
            "forgets to link the old `Back.Next` pointer when appending to a non-empty list, "
            "AND `queue.Queue.Enqueue` pushes to the front instead of the back (breaking FIFO). "
            "Locate and fix both `list` and `queue`."
        ),
        "mutations": [
            {
                "file": "list/list.go",
                "clean": (
                    "func (l *List[V]) PushBackNode(n *Node[V]) {\n"
                    "\tn.Next = nil\n"
                    "\tn.Prev = l.Back\n"
                    "\tif l.Back != nil {\n"
                    "\t\tl.Back.Next = n\n"
                    "\t} else {\n"
                    "\t\tl.Front = n\n"
                    "\t}\n"
                    "\tl.Back = n\n"
                    "}"
                ),
                "buggy": (
                    "func (l *List[V]) PushBackNode(n *Node[V]) {\n"
                    "\tn.Next = nil\n"
                    "\tn.Prev = l.Back\n"
                    "\tif l.Back == nil {\n"
                    "\t\tl.Front = n\n"
                    "\t}\n"
                    "\tl.Back = n\n"
                    "}"
                ),
            },
            {
                "file": "queue/queue.go",
                "clean": (
                    "// Enqueue inserts 'value' to the end of the queue.\n"
                    "func (q *Queue[T]) Enqueue(value T) {\n"
                    "\tq.list.PushBack(value)\n"
                    "\tq.length++\n"
                    "}"
                ),
                "buggy": (
                    "// Enqueue inserts 'value' to the end of the queue.\n"
                    "func (q *Queue[T]) Enqueue(value T) {\n"
                    "\tq.list.PushFront(value)\n"
                    "\tq.length++\n"
                    "}"
                ),
            },
        ],
        "public_files": {
            "queue/wave41_pub_test.go": (
                "package queue_test\n\n"
                "import (\n"
                "\t\"testing\"\n"
                "\t\"github.com/zyedidia/generic/list\"\n"
                "\t\"github.com/zyedidia/generic/queue\"\n"
                ")\n\n"
                "func TestWave41PubSingleEnqueueDequeue(t *testing.T) {\n"
                "\tq := queue.New[int]()\n"
                "\tq.Enqueue(42)\n"
                "\tif got := q.Dequeue(); got != 42 {\n"
                "\t\tt.Fatalf(\"want 42, got %d\", got)\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubQueueFifoOrder(t *testing.T) {\n"
                "\tq := queue.Of([]string{\"a\", \"b\", \"c\"})\n"
                "\tfor _, want := range []string{\"a\", \"b\", \"c\"} {\n"
                "\t\tif got := q.Dequeue(); got != want {\n"
                "\t\t\tt.Fatalf(\"want %q, got %q\", want, got)\n"
                "\t\t}\n"
                "\t}\n"
                "}\n\n"
                "func TestWave41PubListForwardLinks(t *testing.T) {\n"
                "\tl := list.New[int]()\n"
                "\tl.PushBack(1); l.PushBack(2); l.PushBack(3)\n"
                "\tvar vals []int\n"
                "\tfor cur := l.Front; cur != nil; cur = cur.Next {\n"
                "\t\tvals = append(vals, cur.Value)\n"
                "\t}\n"
                "\tif len(vals) != 3 || vals[0] != 1 || vals[1] != 2 || vals[2] != 3 {\n"
                "\t\tt.Fatalf(\"broken forward links: %v\", vals)\n"
                "\t}\n"
                "}\n"
            )
        },
        "hidden_files": {
            "queue/wave41_hid_test.go": (
                "package queue_test\n\n"
                "import (\n"
                "\t\"testing\"\n"
                "\t\"github.com/zyedidia/generic/list\"\n"
                "\t\"github.com/zyedidia/generic/queue\"\n"
                ")\n\n"
                "func TestWave41HidQueueInterleaved(t *testing.T) {\n"
                "\tq := queue.New[int]()\n"
                "\tq.Enqueue(10); q.Enqueue(20)\n"
                "\tif q.Dequeue() != 10 { t.Fatalf(\"expected 10\") }\n"
                "\tq.Enqueue(30)\n"
                "\tif q.Dequeue() != 20 || q.Dequeue() != 30 { t.Fatalf(\"FIFO broken\") }\n"
                "}\n\n"
                "func TestWave41HidListBackAndForward(t *testing.T) {\n"
                "\tl := list.New[string]()\n"
                "\tl.PushBack(\"x\"); l.PushBack(\"y\")\n"
                "\tif l.Front.Next == nil || l.Front.Next.Value != \"y\" {\n"
                "\t\tt.Fatalf(\"Front.Next not linked\")\n"
                "\t}\n"
                "}\n"
            )
        },
        "public_test_cmd": "go test -v -run TestWave41Pub ./queue",
        "hidden_test_cmd": "go test -v -run TestWave41Hid ./queue",
        "env": {"GOPROXY": "off", "GOSUMDB": "off"},
    },

    # =========================================================================
    # RUST (4 repos: 3 train, 1 eval -> 7 train + 2 eval = 9 tasks)
    # =========================================================================
    # 16. anordal/shellharden (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-rs-shellharden-t01",
        "repo_id": "rs_shellharden",
        "problem_statement": (
            "In `anordal/shellharden`, `microparsers::identifierlen` drops the first character "
            "from the returned identifier length, breaking variable name tokenization. Locate "
            "and fix `identifierlen`."
        ),
        "mutations": [
            {
                "file": "src/microparsers.rs",
                "clean": (
                    "pub fn identifierlen(horizon: &[u8]) -> usize {\n"
                    "\tif !horizon.is_empty() && is_identifierhead(horizon[0]) {\n"
                    "\t\t1 + predlen(is_identifiertail, &horizon[1 ..])\n"
                    "\t} else {\n"
                    "\t\t0\n"
                    "\t}\n"
                    "}"
                ),
                "buggy": (
                    "pub fn identifierlen(horizon: &[u8]) -> usize {\n"
                    "\tif !horizon.is_empty() && is_identifierhead(horizon[0]) {\n"
                    "\t\tpredlen(is_identifiertail, &horizon[1 ..])\n"
                    "\t} else {\n"
                    "\t\t0\n"
                    "\t}\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2015", "--crate-name=mp", "--crate-type=lib", "src/microparsers.rs", "-o", "{TD}/libmp.rlib"],
                    ["rustc", "--edition=2015", "{TEST}", "--extern", "mp={TD}/libmp.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
extern crate mp;
fn main() {
    let mut pass = 0;
    let total = 3;
    if mp::prefixlen(b"abcdef", b"abcxyz") == 3 { pass += 1; println!("PASS prefixlen"); } else { println!("FAIL prefixlen"); }
    if mp::identifierlen(b"foo_123=bar") == 7 { pass += 1; println!("PASS identifierlen_multi"); } else { println!("FAIL identifierlen_multi got {}", mp::identifierlen(b"foo_123=bar")); }
    if mp::identifierlen(b"x ") == 1 && mp::identifierlen(b"9abc") == 0 { pass += 1; println!("PASS identifierlen_single"); } else { println!("FAIL identifierlen_single got {}", mp::identifierlen(b"x ")); }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2015", "--crate-name=mp", "--crate-type=lib", "src/microparsers.rs", "-o", "{TD}/libmp.rlib"],
                    ["rustc", "--edition=2015", "{TEST}", "--extern", "mp={TD}/libmp.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
extern crate mp;
fn main() {
    let mut pass = 0;
    let total = 3;
    if mp::identifierlen(b"_PATH_1/bin") == 7 { pass += 1; }
    if mp::identifierlen(b"A") == 1 { pass += 1; }
    if mp::identifierlen(b"") == 0 && mp::identifierlen(b"-flag") == 0 { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-rs-shellharden-t02",
        "repo_id": "rs_shellharden",
        "problem_statement": (
            "In `anordal/shellharden`, `SitComment::whatnow` stops on the wrong character instead "
            "of terminating bash comments on newline (`b'\\n'`), breaking comment highlighting and "
            "shell syntax parsing. Locate and fix `SitComment`."
        ),
        "mutations": [
            {
                "file": "src/sitcomment.rs",
                "clean": (
                    "\t\tfor (i, &a) in horizon.input.iter().enumerate() {\n"
                    "\t\t\tif a == b'\\n' {\n"
                    "\t\t\t\treturn pop(i, 0, None);\n"
                    "\t\t\t}\n"
                    "\t\t}"
                ),
                "buggy": (
                    "\t\tfor (i, &a) in horizon.input.iter().enumerate() {\n"
                    "\t\t\tif a == b'\\r' {\n"
                    "\t\t\t\treturn pop(i, 0, None);\n"
                    "\t\t\t}\n"
                    "\t\t}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": (
                "import json, os, subprocess, sys, tempfile\n"
                "def main():\n"
                "    with tempfile.TemporaryDirectory(prefix='w41_sh_') as td:\n"
                "        env = dict(os.environ, CARGO_TARGET_DIR=td)\n"
                "        b = subprocess.run(['cargo', 'build', '--offline'], env=env, capture_output=True, text=True)\n"
                "        if b.returncode != 0:\n"
                "            print(b.stderr, file=sys.stderr)\n"
                "            print(json.dumps({'passed_tests': 0, 'total_tests': 3}))\n"
                "            sys.exit(1)\n"
                "        exe = f'{td}/debug/shellharden'\n"
                "        cases = [\n"
                "            ('var_only', 'echo $x\\n', 'echo \"$x\"\\n'),\n"
                "            ('comment_then_var', '# a comment\\necho $x\\n', '# a comment\\necho \"$x\"\\n'),\n"
                "            ('multi_comment', '# line1 $a\\n# line2 $b\\necho $c\\n', '# line1 $a\\n# line2 $b\\necho \"$c\"\\n'),\n"
                "        ]\n"
                "        passed = 0\n"
                "        for name, inp, want in cases:\n"
                "            r = subprocess.run([exe, '--transform', ''], input=inp, capture_output=True, text=True)\n"
                "            if r.returncode == 0 and r.stdout == want:\n"
                "                passed += 1\n"
                "                print(f'PASS {name}')\n"
                "            else:\n"
                "                print(f'FAIL {name}: got {r.stdout!r}, want {want!r}')\n"
                "        print(json.dumps({'passed_tests': passed, 'total_tests': len(cases)}))\n"
                "        sys.exit(0 if passed == len(cases) else 1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": (
                "import json, os, subprocess, sys, tempfile\n"
                "def main():\n"
                "    with tempfile.TemporaryDirectory(prefix='w41_sh_') as td:\n"
                "        env = dict(os.environ, CARGO_TARGET_DIR=td)\n"
                "        b = subprocess.run(['cargo', 'build', '--offline'], env=env, capture_output=True, text=True)\n"
                "        if b.returncode != 0:\n"
                "            print(json.dumps({'passed_tests': 0, 'total_tests': 2}))\n"
                "            sys.exit(1)\n"
                "        exe = f'{td}/debug/shellharden'\n"
                "        cases = [\n"
                "            ('# head\\nprintf %s $foo\\n', '# head\\nprintf %s \"$foo\"\\n'),\n"
                "            ('echo ok # inline $x\\necho $y\\n', 'echo ok # inline $x\\necho \"$y\"\\n'),\n"
                "        ]\n"
                "        passed = 0\n"
                "        for inp, want in cases:\n"
                "            r = subprocess.run([exe, '--transform', ''], input=inp, capture_output=True, text=True)\n"
                "            if r.returncode == 0 and r.stdout == want:\n"
                "                passed += 1\n"
                "        print(json.dumps({'passed_tests': passed, 'total_tests': len(cases)}))\n"
                "        sys.exit(0 if passed == len(cases) else 1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-rs-shellharden-t03",
        "repo_id": "rs_shellharden",
        "problem_statement": (
            "Coordinated two-file defect in `anordal/shellharden`: `microparsers::is_identifiertail` "
            "omits digits (`0..=9`), AND `SitStrSqEsc::whatnow` in `src/sitstrsqesc.rs` fails to "
            "skip backslash escapes inside `$'...'` ANSI-C strings. Locate and fix both modules."
        ),
        "mutations": [
            {
                "file": "src/microparsers.rs",
                "clean": (
                    "pub fn is_identifiertail(c: u8) -> bool {\n"
                    "\tmatches!(c, b'a' ..= b'z' | b'A' ..= b'Z' | b'0' ..= b'9' | b'_')\n"
                    "}"
                ),
                "buggy": (
                    "pub fn is_identifiertail(c: u8) -> bool {\n"
                    "\tmatches!(c, b'a' ..= b'z' | b'A' ..= b'Z' | b'_')\n"
                    "}"
                ),
            },
            {
                "file": "src/sitstrsqesc.rs",
                "clean": (
                    "\t\tfor (i, &a) in horizon.input.iter().enumerate() {\n"
                    "\t\t\tif a == b'\\\\' {\n"
                    "\t\t\t\treturn push_extent(COLOR_ESC, i, 2);\n"
                    "\t\t\t}\n"
                    "\t\t\tif a == b'\\'' {\n"
                    "\t\t\t\treturn pop(i, 1, None);\n"
                    "\t\t\t}\n"
                    "\t\t}"
                ),
                "buggy": (
                    "\t\tfor (i, &a) in horizon.input.iter().enumerate() {\n"
                    "\t\t\tif a == b'\\'' {\n"
                    "\t\t\t\treturn pop(i, 1, None);\n"
                    "\t\t\t}\n"
                    "\t\t}"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": (
                "import json, os, subprocess, sys, tempfile\n"
                "def main():\n"
                "    with tempfile.TemporaryDirectory(prefix='w41_sh_') as td:\n"
                "        env = dict(os.environ, CARGO_TARGET_DIR=td)\n"
                "        b = subprocess.run(['cargo', 'build', '--offline'], env=env, capture_output=True, text=True)\n"
                "        if b.returncode != 0:\n"
                "            print(b.stderr, file=sys.stderr)\n"
                "            print(json.dumps({'passed_tests': 0, 'total_tests': 3}))\n"
                "            sys.exit(1)\n"
                "        exe = f'{td}/debug/shellharden'\n"
                "        cases = [\n"
                "            ('plain_var', 'echo $foo\\n', 'echo \"$foo\"\\n'),\n"
                "            ('digit_var', 'echo $var123\\n', 'echo \"$var123\"\\n'),\n"
                "            ('ansi_c_escaped_quote', \"echo $'it\\\\'s' $x\\n\", \"echo $'it\\\\'s' \\\"$x\\\"\\n\"),\n"
                "        ]\n"
                "        passed = 0\n"
                "        for name, inp, want in cases:\n"
                "            r = subprocess.run([exe, '--transform', ''], input=inp, capture_output=True, text=True)\n"
                "            if r.returncode == 0 and r.stdout == want:\n"
                "                passed += 1\n"
                "                print(f'PASS {name}')\n"
                "            else:\n"
                "                print(f'FAIL {name}: got {r.stdout!r}, want {want!r}')\n"
                "        print(json.dumps({'passed_tests': passed, 'total_tests': len(cases)}))\n"
                "        sys.exit(0 if passed == len(cases) else 1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": (
                "import json, os, subprocess, sys, tempfile\n"
                "def main():\n"
                "    with tempfile.TemporaryDirectory(prefix='w41_sh_') as td:\n"
                "        env = dict(os.environ, CARGO_TARGET_DIR=td)\n"
                "        b = subprocess.run(['cargo', 'build', '--offline'], env=env, capture_output=True, text=True)\n"
                "        if b.returncode != 0:\n"
                "            print(json.dumps({'passed_tests': 0, 'total_tests': 2}))\n"
                "            sys.exit(1)\n"
                "        exe = f'{td}/debug/shellharden'\n"
                "        cases = [\n"
                "            ('echo $a0_9\\n', 'echo \"$a0_9\"\\n'),\n"
                "            (\"printf $'a\\\\'b' $k9\\n\", \"printf $'a\\\\'b' \\\"$k9\\\"\\n\"),\n"
                "        ]\n"
                "        passed = 0\n"
                "        for inp, want in cases:\n"
                "            r = subprocess.run([exe, '--transform', ''], input=inp, capture_output=True, text=True)\n"
                "            if r.returncode == 0 and r.stdout == want:\n"
                "                passed += 1\n"
                "        print(json.dumps({'passed_tests': passed, 'total_tests': len(cases)}))\n"
                "        sys.exit(0 if passed == len(cases) else 1)\n"
                "if __name__ == '__main__':\n"
                "    main()\n"
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 17. ClementTsang/rustcc (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rs-rustcc-t01",
        "repo_id": "rs_rustcc",
        "problem_statement": (
            "In `ClementTsang/rustcc`, `lexer::is_a_two_char_op` is missing the equality and "
            "logical operators (`==`, `!=`, `&&`, `||`), breaking C expression tokenization. "
            "Locate and restore the operator table."
        ),
        "mutations": [
            {
                "file": "src/parser/lexer.rs",
                "clean": (
                    "pub fn is_a_two_char_op(val: &str) -> bool {\n"
                    "    let op = vec![\n"
                    "        \"+=\", \"-=\", \"/=\", \"*=\", \"%=\", \"&=\", \"^=\", \"|=\", \"++\", \"--\", \"<\", \">\", \"<=\", \">=\", \"==\",\n"
                    "        \"!=\", \"||\", \"&&\", \"<<\", \">>\",\n"
                    "    ];\n"
                    "    op.contains(&val)\n"
                    "}"
                ),
                "buggy": (
                    "pub fn is_a_two_char_op(val: &str) -> bool {\n"
                    "    let op = vec![\n"
                    "        \"+=\", \"-=\", \"/=\", \"*=\", \"%=\", \"&=\", \"^=\", \"|=\", \"++\", \"--\", \"<\", \">\", \"<=\", \">=\",\n"
                    "        \"<<\", \">>\",\n"
                    "    ];\n"
                    "    op.contains(&val)\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["bash", "-c", "cp -r src {TD}/src && cp {TEST} {TD}/src/harness.rs && rustc --edition=2024 {TD}/src/harness.rs -o {TD}/harness_bin"],
                ],
                """
mod parser;
use parser::lexer;
fn main() {
    let mut pass = 0;
    let total = 3;
    if lexer::is_a_two_char_op("+=") && !lexer::is_a_two_char_op("??") { pass += 1; println!("PASS basic_ops"); } else { println!("FAIL basic_ops"); }
    if lexer::is_a_two_char_op("==") && lexer::is_a_two_char_op("!=") { pass += 1; println!("PASS eq_ops"); } else { println!("FAIL eq_ops"); }
    if lexer::is_a_two_char_op("&&") && lexer::is_a_two_char_op("||") { pass += 1; println!("PASS logic_ops"); } else { println!("FAIL logic_ops"); }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["bash", "-c", "cp -r src {TD}/src && cp {TEST} {TD}/src/harness.rs && rustc --edition=2024 {TD}/src/harness.rs -o {TD}/harness_bin"],
                ],
                """
mod parser;
use parser::lexer;
fn main() {
    let mut pass = 0;
    let total = 2;
    if ["==", "!=", "&&", "||", "<<", ">>", "<=", ">="].iter().all(|o| lexer::is_a_two_char_op(o)) { pass += 1; }
    if !lexer::is_a_two_char_op("===") && !lexer::is_a_two_char_op("") { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-rs-rustcc-t02",
        "repo_id": "rs_rustcc",
        "problem_statement": (
            "Coordinated two-file defect in `ClementTsang/rustcc`: `lexer::is_a_three_char_op` "
            "omits `>>=`, AND `parser::is_assignment_op` omits compound shift/modulo assignments "
            "(`>>=`, `<<=`, `%=`). Locate and fix both lexer and parser."
        ),
        "mutations": [
            {
                "file": "src/parser/lexer.rs",
                "clean": (
                    "pub fn is_a_three_char_op(val: &str) -> bool {\n"
                    "    let op = vec![\"<<=\", \">>=\"];\n"
                    "    op.contains(&val)\n"
                    "}"
                ),
                "buggy": (
                    "pub fn is_a_three_char_op(val: &str) -> bool {\n"
                    "    let op = vec![\"<<=\"];\n"
                    "    op.contains(&val)\n"
                    "}"
                ),
            },
            {
                "file": "src/parser.rs",
                "clean": (
                    "pub fn is_assignment_op(s: String) -> bool {\n"
                    "    let op = vec![\n"
                    "        \"=\", \"+=\", \"-=\", \"*=\", \"/=\", \"&=\", \"|=\", \"^=\", \">>=\", \"<<=\", \"%=\",\n"
                    "    ];\n"
                    "    op.contains(&s.as_str())\n"
                    "}"
                ),
                "buggy": (
                    "pub fn is_assignment_op(s: String) -> bool {\n"
                    "    let op = vec![\n"
                    "        \"=\", \"+=\", \"-=\", \"*=\", \"/=\", \"&=\", \"|=\", \"^=\",\n"
                    "    ];\n"
                    "    op.contains(&s.as_str())\n"
                    "}"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["bash", "-c", "cp -r src {TD}/src && cp {TEST} {TD}/src/harness.rs && rustc --edition=2024 {TD}/src/harness.rs -o {TD}/harness_bin"],
                ],
                """
mod parser;
use parser::lexer;
fn main() {
    let mut pass = 0;
    let total = 3;
    if parser::is_assignment_op("+=".to_string()) && lexer::is_a_three_char_op("<<=") { pass += 1; println!("PASS base"); } else { println!("FAIL base"); }
    if lexer::is_a_three_char_op(">>=") { pass += 1; println!("PASS three_char_shr"); } else { println!("FAIL three_char_shr"); }
    if parser::is_assignment_op(">>=".to_string()) && parser::is_assignment_op("<<=".to_string()) && parser::is_assignment_op("%=".to_string()) { pass += 1; println!("PASS shift_mod_assign"); } else { println!("FAIL shift_mod_assign"); }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["bash", "-c", "cp -r src {TD}/src && cp {TEST} {TD}/src/harness.rs && rustc --edition=2024 {TD}/src/harness.rs -o {TD}/harness_bin"],
                ],
                """
mod parser;
use parser::lexer;
fn main() {
    let mut pass = 0;
    let total = 2;
    if lexer::is_a_three_char_op(">>=") && !lexer::is_a_three_char_op(">>") { pass += 1; }
    if ["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="].iter().all(|o| parser::is_assignment_op(o.to_string())) { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 18. wowemulation-dev/rilua (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rs-rilua-t01",
        "repo_id": "rs_rilua",
        "problem_statement": (
            "In `rilua` (Lua 5.1.1 VM in Rust), negative string indices in `string.byte` / "
            "`string.sub` are off by one because `posrelat` computes the wrong offset from the "
            "end of the string. Locate and fix `posrelat`."
        ),
        "mutations": [
            {
                "file": "src/stdlib/string.rs",
                "clean": (
                    "fn posrelat(pos: i64, len: usize) -> i64 {\n"
                    "    if pos >= 0 { pos } else { pos + len as i64 + 1 }\n"
                    "}"
                ),
                "buggy": (
                    "fn posrelat(pos: i64, len: usize) -> i64 {\n"
                    "    if pos >= 0 { pos } else { pos + len as i64 }\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2024", "--crate-name=rilua", "--crate-type=lib", "src/lib.rs", "-o", "{TD}/librilua.rlib"],
                    ["rustc", "--edition=2024", "{TEST}", "--extern", "rilua={TD}/librilua.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use rilua::{Lua, LuaApiMut, StdLib};
fn main() {
    let mut lua = Lua::new_with(StdLib::ALL).unwrap();
    let mut pass = 0;
    let total = 3;
    lua.exec("a = string.sub('abcdef', 2, 4)").unwrap();
    let a: String = lua.global("a").unwrap();
    if a == "bcd" { pass += 1; println!("PASS positive_sub"); } else { println!("FAIL positive_sub got {}", a); }

    lua.exec("b = string.sub('abcdef', -2)").unwrap();
    let b: String = lua.global("b").unwrap();
    if b == "ef" { pass += 1; println!("PASS neg_sub"); } else { println!("FAIL neg_sub got {}", b); }

    lua.exec("c = string.byte('XYZ', -1)").unwrap();
    let c: f64 = lua.global("c").unwrap();
    if c == 90.0 { pass += 1; println!("PASS neg_byte"); } else { println!("FAIL neg_byte got {}", c); }

    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2024", "--crate-name=rilua", "--crate-type=lib", "src/lib.rs", "-o", "{TD}/librilua.rlib"],
                    ["rustc", "--edition=2024", "{TEST}", "--extern", "rilua={TD}/librilua.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use rilua::{Lua, LuaApiMut, StdLib};
fn main() {
    let mut lua = Lua::new_with(StdLib::ALL).unwrap();
    let mut pass = 0;
    let total = 2;
    lua.exec("s = string.sub('hello world', -5, -1)").unwrap();
    let s: String = lua.global("s").unwrap();
    if s == "world" { pass += 1; }
    lua.exec("k = string.byte('01234', -2)").unwrap();
    let k: f64 = lua.global("k").unwrap();
    if k == 51.0 { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-rs-rilua-t02",
        "repo_id": "rs_rilua",
        "problem_statement": (
            "Coordinated two-file defect in `rilua`'s Lua standard library: `math.ceil` / "
            "`math.floor` in `src/stdlib/math.rs` have their rounding operations swapped, AND "
            "`string.byte` in `src/stdlib/string.rs` computes the wrong result count `n` for "
            "multi-byte slices. Locate and fix both stdlib modules."
        ),
        "mutations": [
            {
                "file": "src/stdlib/math.rs",
                "clean": (
                    "pub fn math_ceil(state: &mut LuaState) -> LuaResult<u32> {\n"
                    "    let x = state.check_number(1)?;\n"
                    "    push_num(state, x.ceil())\n"
                    "}\n\n"
                    "pub fn math_floor(state: &mut LuaState) -> LuaResult<u32> {\n"
                    "    let x = state.check_number(1)?;\n"
                    "    push_num(state, x.floor())\n"
                    "}"
                ),
                "buggy": (
                    "pub fn math_ceil(state: &mut LuaState) -> LuaResult<u32> {\n"
                    "    let x = state.check_number(1)?;\n"
                    "    push_num(state, x.floor())\n"
                    "}\n\n"
                    "pub fn math_floor(state: &mut LuaState) -> LuaResult<u32> {\n"
                    "    let x = state.check_number(1)?;\n"
                    "    push_num(state, x.ceil())\n"
                    "}"
                ),
            },
            {
                "file": "src/stdlib/string.rs",
                "clean": (
                    "    if posi > pose {\n"
                    "        return Ok(0);\n"
                    "    }\n\n"
                    "    let n = pose - posi + 1;"
                ),
                "buggy": (
                    "    if posi > pose {\n"
                    "        return Ok(0);\n"
                    "    }\n\n"
                    "    let n = pose - posi;"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2024", "--crate-name=rilua", "--crate-type=lib", "src/lib.rs", "-o", "{TD}/librilua.rlib"],
                    ["rustc", "--edition=2024", "{TEST}", "--extern", "rilua={TD}/librilua.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use rilua::{Lua, LuaApiMut, StdLib};
fn main() {
    let mut lua = Lua::new_with(StdLib::ALL).unwrap();
    let mut pass = 0;
    let total = 3;
    lua.exec("a = math.abs(-9)").unwrap();
    if lua.global::<f64>("a").unwrap() == 9.0 { pass += 1; println!("PASS math_abs"); } else { println!("FAIL math_abs"); }

    lua.exec("c = math.ceil(2.1); f = math.floor(2.9)").unwrap();
    if lua.global::<f64>("c").unwrap() == 3.0 && lua.global::<f64>("f").unwrap() == 2.0 { pass += 1; println!("PASS ceil_floor"); } else { println!("FAIL ceil_floor"); }

    lua.exec("b1, b2, b3 = string.byte('ABC', 1, 3)").unwrap();
    let b1: f64 = lua.global("b1").unwrap_or(-1.0);
    let b2: f64 = lua.global("b2").unwrap_or(-1.0);
    let b3: f64 = lua.global("b3").unwrap_or(-1.0);
    if b1 == 65.0 && b2 == 66.0 && b3 == 67.0 { pass += 1; println!("PASS string_byte_range"); } else { println!("FAIL string_byte_range {} {} {}", b1, b2, b3); }

    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2024", "--crate-name=rilua", "--crate-type=lib", "src/lib.rs", "-o", "{TD}/librilua.rlib"],
                    ["rustc", "--edition=2024", "{TEST}", "--extern", "rilua={TD}/librilua.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use rilua::{Lua, LuaApiMut, StdLib};
fn main() {
    let mut lua = Lua::new_with(StdLib::ALL).unwrap();
    let mut pass = 0;
    let total = 2;
    lua.exec("c = math.ceil(-1.7); f = math.floor(-1.2)").unwrap();
    if lua.global::<f64>("c").unwrap() == -1.0 && lua.global::<f64>("f").unwrap() == -2.0 { pass += 1; }
    lua.exec("x, y = string.byte('xy', 1, 2)").unwrap();
    if lua.global::<f64>("x").unwrap_or(0.0) == 120.0 && lua.global::<f64>("y").unwrap_or(0.0) == 121.0 { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 19. rhysd/wain (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rs-wain-t01",
        "repo_id": "rs_wain",
        "problem_statement": (
            "In `rhysd/wain` (WebAssembly interpreter in Rust), `memory.grow` returns the NEW "
            "page count instead of the PREVIOUS page count as mandated by the WebAssembly spec. "
            "Locate and fix `Memory::grow`."
        ),
        "mutations": [
            {
                "file": "wain-exec/src/memory.rs",
                "clean": (
                    "        self.data.resize(next_len, 0);\n"
                    "        prev as i32\n"
                    "    }"
                ),
                "buggy": (
                    "        self.data.resize(next_len, 0);\n"
                    "        next as i32\n"
                    "    }"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2021", "--crate-name=wain_ast", "--crate-type=lib", "wain-ast/src/lib.rs", "-o", "{TD}/libwain_ast.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_syntax_text", "--crate-type=lib", "wain-syntax-text/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_syntax_text.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_exec", "--crate-type=lib", "wain-exec/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_exec.rlib"],
                    ["rustc", "--edition=2021", "{TEST}", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "--extern", "wain_syntax_text={TD}/libwain_syntax_text.rlib", "--extern", "wain_exec={TD}/libwain_exec.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use wain_syntax_text::parse;
use wain_exec::{Runtime, DefaultImporter, Value};
fn run_wat(wat: &str, fn_name: &str, args: &[Value]) -> Option<Value> {
    let ast = parse(wat).unwrap_or_else(|e| panic!("{}", e));
    let mut rt = Runtime::instantiate(&ast.module, DefaultImporter::with_stdio(std::io::empty(), std::io::sink())).unwrap_or_else(|e| panic!("{}", e));
    rt.invoke(fn_name, args).unwrap_or_else(|e| panic!("{}", e))
}
fn main() {
    let mut pass = 0;
    let total = 3;
    let r1 = run_wat("(module (func (export \\"add\\") (param i32 i32) (result i32) (i32.add (local.get 0) (local.get 1))))", "add", &[Value::I32(10), Value::I32(5)]);
    if r1 == Some(Value::I32(15)) { pass += 1; println!("PASS add"); } else { println!("FAIL add"); }

    let wat = "(module (memory 1 4) (func (export \\"g\\") (param i32) (result i32) (memory.grow (local.get 0))))";
    let r2 = run_wat(wat, "g", &[Value::I32(2)]);
    if r2 == Some(Value::I32(1)) { pass += 1; println!("PASS grow_returns_prev"); } else { println!("FAIL grow_returns_prev"); }

    let r3 = run_wat(wat, "g", &[Value::I32(10)]);
    if r3 == Some(Value::I32(-1)) { pass += 1; println!("PASS grow_exceeds_max"); } else { println!("FAIL grow_exceeds_max"); }

    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2021", "--crate-name=wain_ast", "--crate-type=lib", "wain-ast/src/lib.rs", "-o", "{TD}/libwain_ast.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_syntax_text", "--crate-type=lib", "wain-syntax-text/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_syntax_text.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_exec", "--crate-type=lib", "wain-exec/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_exec.rlib"],
                    ["rustc", "--edition=2021", "{TEST}", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "--extern", "wain_syntax_text={TD}/libwain_syntax_text.rlib", "--extern", "wain_exec={TD}/libwain_exec.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use wain_syntax_text::parse;
use wain_exec::{Runtime, DefaultImporter, Value};
fn main() {
    let wat = "(module (memory 2 5) (func (export \\"g\\") (param i32) (result i32) (memory.grow (local.get 0))) (func (export \\"sz\\") (result i32) (memory.size)))";
    let ast = parse(wat).unwrap_or_else(|e| panic!("{}", e));
    let mut rt = Runtime::instantiate(&ast.module, DefaultImporter::with_stdio(std::io::empty(), std::io::sink())).unwrap_or_else(|e| panic!("{}", e));
    let mut pass = 0;
    let total = 2;
    if rt.invoke("g", &[Value::I32(1)]).unwrap_or_else(|e| panic!("{}", e)) == Some(Value::I32(2)) { pass += 1; }
    if rt.invoke("sz", &[]).unwrap_or_else(|e| panic!("{}", e)) == Some(Value::I32(3)) { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-rs-wain-t02",
        "repo_id": "rs_wain",
        "problem_statement": (
            "Coordinated two-file defect in `rhysd/wain`: `wain-exec/src/cast.rs` rejects valid "
            "negative floats during `i32.trunc_f64_s` conversion due to an inverted lower-bound "
            "comparison, AND `wain-exec/src/globals.rs` advances the byte offset by 4 instead of "
            "8 for `i64` globals (corrupting adjacent globals). Fix both execution modules."
        ),
        "mutations": [
            {
                "file": "wain-exec/src/cast.rs",
                "clean": (
                    "            let gt_min = if MIN != MIN - 1.0 { MIN - 1.0 < f } else { MIN <= f };"
                ),
                "buggy": (
                    "            let gt_min = if MIN != MIN - 1.0 { 0.0 <= f } else { MIN <= f };"
                ),
            },
            {
                "file": "wain-exec/src/globals.rs",
                "clean": (
                    "                Value::I64(i) => {\n"
                    "                    bytes.extend_from_slice(&i.to_le_bytes());\n"
                    "                    idx += 8;\n"
                    "                }"
                ),
                "buggy": (
                    "                Value::I64(i) => {\n"
                    "                    bytes.extend_from_slice(&i.to_le_bytes());\n"
                    "                    idx += 4;\n"
                    "                }"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2021", "--crate-name=wain_ast", "--crate-type=lib", "wain-ast/src/lib.rs", "-o", "{TD}/libwain_ast.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_syntax_text", "--crate-type=lib", "wain-syntax-text/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_syntax_text.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_exec", "--crate-type=lib", "wain-exec/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_exec.rlib"],
                    ["rustc", "--edition=2021", "{TEST}", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "--extern", "wain_syntax_text={TD}/libwain_syntax_text.rlib", "--extern", "wain_exec={TD}/libwain_exec.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use wain_syntax_text::parse;
use wain_exec::{Runtime, DefaultImporter, Value};
fn main() {
    let wat = "(module (global $g0 i64 (i64.const 0x0102030405060708)) (global $g1 i32 (i32.const 99)) (func (export \\"pos\\") (result i32) (i32.trunc_f64_s (f64.const 12.75))) (func (export \\"neg\\") (result i32) (i32.trunc_f64_s (f64.const -42.5))) (func (export \\"get_g1\\") (result i32) (global.get $g1)))";
    let ast = parse(wat).unwrap_or_else(|e| panic!("{}", e));
    let mut rt = Runtime::instantiate(&ast.module, DefaultImporter::with_stdio(std::io::empty(), std::io::sink())).unwrap_or_else(|e| panic!("{}", e));
    let mut pass = 0;
    let total = 3;
    if rt.invoke("pos", &[]).ok().flatten() == Some(Value::I32(12)) { pass += 1; println!("PASS pos_trunc"); } else { println!("FAIL pos_trunc"); }
    if rt.invoke("neg", &[]).ok().flatten() == Some(Value::I32(-42)) { pass += 1; println!("PASS neg_trunc"); } else { println!("FAIL neg_trunc"); }
    if rt.invoke("get_g1", &[]).ok().flatten() == Some(Value::I32(99)) { pass += 1; println!("PASS i64_then_i32_global"); } else { println!("FAIL i64_then_i32_global"); }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _rust_runner_py(
                [
                    ["rustc", "--edition=2021", "--crate-name=wain_ast", "--crate-type=lib", "wain-ast/src/lib.rs", "-o", "{TD}/libwain_ast.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_syntax_text", "--crate-type=lib", "wain-syntax-text/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_syntax_text.rlib"],
                    ["rustc", "--edition=2021", "--crate-name=wain_exec", "--crate-type=lib", "wain-exec/src/lib.rs", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "-o", "{TD}/libwain_exec.rlib"],
                    ["rustc", "--edition=2021", "{TEST}", "-L", "dependency={TD}", "--extern", "wain_ast={TD}/libwain_ast.rlib", "--extern", "wain_syntax_text={TD}/libwain_syntax_text.rlib", "--extern", "wain_exec={TD}/libwain_exec.rlib", "-o", "{TD}/harness_bin"],
                ],
                """
use wain_syntax_text::parse;
use wain_exec::{Runtime, DefaultImporter, Value};
fn main() {
    let wat = "(module (global $a i64 (i64.const 100000000000)) (global $b i64 (i64.const 777)) (func (export \\"n\\") (result i32) (i32.trunc_f64_s (f64.const -1000.9))) (func (export \\"gb\\") (result i64) (global.get $b)))";
    let ast = parse(wat).unwrap_or_else(|e| panic!("{}", e));
    let mut rt = Runtime::instantiate(&ast.module, DefaultImporter::with_stdio(std::io::empty(), std::io::sink())).unwrap_or_else(|e| panic!("{}", e));
    let mut pass = 0;
    let total = 2;
    if rt.invoke("n", &[]).ok().flatten() == Some(Value::I32(-1000)) { pass += 1; }
    if rt.invoke("gb", &[]).ok().flatten() == Some(Value::I64(777)) { pass += 1; }
    println!("{{\\"passed_tests\\": {}, \\"total_tests\\": {}}}", pass, total);
    std::process::exit(if pass == total { 0 } else { 1 });
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
]
