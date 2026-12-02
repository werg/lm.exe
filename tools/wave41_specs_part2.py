"""Wave 41 Part 2: 13 Real 50–300-File OSS Repos (Ruby, PHP, C, C++) & 30 Tasks.

Split breakdown (Part 2):
  - Ruby (4 repos: 3 train, 1 eval): 7 train + 2 eval = 9 tasks
  - PHP (4 repos: 3 train, 1 eval): 7 train + 2 eval = 9 tasks
  - C (3 repos: 2 train, 1 eval): 5 train + 2 eval = 7 tasks
  - C++ (2 repos: 1 train, 1 eval): 3 train + 2 eval = 5 tasks
  Total Part 2: 13 repos (9 train, 4 eval), 30 tasks (22 train, 8 eval), 13 coordinated 2-file bugs.
"""

from __future__ import annotations

from typing import Any

REPOS: list[dict[str, Any]] = [
    # --- Ruby (3 train, 1 eval) ---
    {
        "repo_id": "rb_chunky_png",
        "split": "train",
        "language": "ruby",
        "oss_repo": "wvanbergen/chunky_png",
        "oss_commit": "7a1faf62f10b12ad3170d563b998db7893eda845",
        "oss_license": "MIT",
    },
    {
        "repo_id": "rb_m3u8",
        "split": "train",
        "language": "ruby",
        "oss_repo": "sethdeckard/m3u8",
        "oss_commit": "66937f6f5b2f50b4a00dd1a606acb8b0857b9298",
        "oss_license": "MIT",
    },
    {
        "repo_id": "rb_reline",
        "split": "train",
        "language": "ruby",
        "oss_repo": "ruby/reline",
        "oss_commit": "f35da313e1746675e884c8f5aa6b2ef5026ce145",
        "oss_license": "BSD-2-Clause",
    },
    {
        "repo_id": "rb_browser",
        "split": "eval",
        "language": "ruby",
        "oss_repo": "fnando/browser",
        "oss_commit": "dd8893395248594ca0e4b6a3fbd221f36989b15b",
        "oss_license": "MIT",
    },
    # --- PHP (3 train, 1 eval) ---
    {
        "repo_id": "php_barcode",
        "split": "train",
        "language": "php",
        "oss_repo": "picqer/php-barcode-generator",
        "oss_commit": "3e257d79a49308a88e394cf8ea88d867d6d17a72",
        "oss_license": "LGPL-3.0",
    },
    {
        "repo_id": "php_iban",
        "split": "train",
        "language": "php",
        "oss_repo": "globalcitizen/php-iban",
        "oss_commit": "3924c16f566e594956c620660eb553db7230b120",
        "oss_license": "LGPL-3.0",
    },
    {
        "repo_id": "php_svg",
        "split": "train",
        "language": "php",
        "oss_repo": "meyfa/php-svg",
        "oss_commit": "1ab60ab7e8672d014e91a2af9ed71f32ca65b810",
        "oss_license": "MIT",
    },
    {
        "repo_id": "php_shortcode",
        "split": "eval",
        "language": "php",
        "oss_repo": "thunderer/Shortcode",
        "oss_commit": "ff0720bfc425602a20638ec1002089ea505a39e5",
        "oss_license": "MIT",
    },
    # --- C (2 train, 1 eval) ---
    {
        "repo_id": "c_libqrencode",
        "split": "train",
        "language": "c",
        "oss_repo": "fukuchi/libqrencode",
        "oss_commit": "715e29fd4cd71b6e452ae0f4e36d917b43122ce8",
        "oss_license": "LGPL-2.1",
    },
    {
        "repo_id": "c_tezc_sc",
        "split": "train",
        "language": "c",
        "oss_repo": "tezc/sc",
        "oss_commit": "0dc5fdf84983efa14d79e759249f74b89363ccb5",
        "oss_license": "BSD-3-Clause",
    },
    {
        "repo_id": "c_algorithms",
        "split": "eval",
        "language": "c",
        "oss_repo": "fragglet/c-algorithms",
        "oss_commit": "90c1c80a2907cc098308a8cc519c1adef657f82c",
        "oss_license": "ISC",
    },
    # --- C++ (1 train, 1 eval) ---
    {
        "repo_id": "cpp_pycdc",
        "split": "train",
        "language": "cpp",
        "oss_repo": "zrax/pycdc",
        "oss_commit": "b4289760970dbc399684f1e155ec6d1ea1cc787e",
        "oss_license": "GPL-3.0",
    },
    {
        "repo_id": "cpp_cista",
        "split": "eval",
        "language": "cpp",
        "oss_repo": "felixguendling/cista",
        "oss_commit": "1d45f71aa50633b283443eacdf449d47c367787c",
        "oss_license": "MIT",
    },
]


def _c_runner_py(compiler_cmd: list[str], test_src: str, ext: str = ".c") -> str:
    """Build a self-contained Python runner that compiles C/C++ into a temp dir outside the workspace."""
    return (
        "import json, subprocess, sys, tempfile\n"
        "from pathlib import Path\n\n"
        f"COMPILER_CMD = {compiler_cmd!r}\n"
        f"TEST_SRC = {test_src!r}\n"
        f"EXT = {ext!r}\n\n"
        "def main():\n"
        "    with tempfile.TemporaryDirectory(prefix='w41_cc_') as td:\n"
        "        tpath = Path(td) / f'harness{EXT}'\n"
        "        tpath.write_text(TEST_SRC, encoding='utf-8')\n"
        "        cmd = [c.replace('{TD}', td).replace('{TEST}', str(tpath)) for c in COMPILER_CMD]\n"
        "        b = subprocess.run(cmd, capture_output=True, text=True)\n"
        "        if b.returncode != 0:\n"
        "            print(b.stdout)\n"
        "            print(b.stderr, file=sys.stderr)\n"
        "            print(json.dumps({'passed_tests': 0, 'total_tests': 3, 'compile_error': True}))\n"
        "            sys.exit(1)\n"
        "        r = subprocess.run([f'{td}/harness_bin'], capture_output=True, text=True)\n"
        "        print(r.stdout, end='')\n"
        "        if r.stderr:\n"
        "            print(r.stderr, file=sys.stderr, end='')\n"
        "        sys.exit(r.returncode)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


TASKS: list[dict[str, Any]] = [
    # =========================================================================
    # RUBY (4 repos: 3 train, 1 eval -> 7 train + 2 eval = 9 tasks)
    # =========================================================================
    # 20. wvanbergen/chunky_png (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-rb-chunky-png-t01",
        "repo_id": "rb_chunky_png",
        "problem_statement": (
            "In `chunky_png`, `ChunkyPNG::Dimension#include?` accepts out-of-bounds right/bottom "
            "edge coordinates (`x == width` or `y == height`) because it uses `<=` instead of `<`. "
            "Locate and fix the bounds check."
        ),
        "mutations": [
            {
                "file": "lib/chunky_png/dimension.rb",
                "clean": (
                    "    def include?(*point_like)\n"
                    "      point = ChunkyPNG::Point(*point_like)\n"
                    "      point.x >= 0 && point.x < width && point.y >= 0 && point.y < height\n"
                    "    end"
                ),
                "buggy": (
                    "    def include?(*point_like)\n"
                    "      point = ChunkyPNG::Point(*point_like)\n"
                    "      point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height\n"
                    "    end"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 3\n"
                "d = ChunkyPNG::Dimension.new(10, 20)\n"
                "if d.area == 200 && d.include?(0, 0) && d.include?(9, 19)\n"
                "  passed += 1; puts 'PASS interior'\n"
                "else\n"
                "  puts 'FAIL interior'\n"
                "end\n"
                "if !d.include?(10, 5)\n"
                "  passed += 1; puts 'PASS right_edge_excluded'\n"
                "else\n"
                "  puts 'FAIL right_edge_excluded: include?(10, 5) was true'\n"
                "end\n"
                "if !d.include?(5, 20) && !d.include?(-1, 0)\n"
                "  passed += 1; puts 'PASS bottom_edge_excluded'\n"
                "else\n"
                "  puts 'FAIL bottom_edge_excluded: include?(5, 20) was true'\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 2\n"
                "d = ChunkyPNG::Dimension.new(1, 1)\n"
                "passed += 1 if d.include?(0, 0) && !d.include?(1, 0) && !d.include?(0, 1)\n"
                "p = ChunkyPNG::Point.new(10, 10)\n"
                "passed += 1 if !p.within_bounds?(10, 10) && p.within_bounds?(11, 11)\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },
    {
        "id": "wave41-rb-chunky-png-t02",
        "repo_id": "rb_chunky_png",
        "problem_statement": (
            "In `chunky_png`, `ChunkyPNG::Point#<=>` sorts points primarily by `x` instead of by "
            "`y` (scanline/pixel order). Locate and restore row-major point ordering."
        ),
        "mutations": [
            {
                "file": "lib/chunky_png/point.rb",
                "clean": (
                    "    def <=>(other)\n"
                    "      (y <=> other.y) == 0 ? x <=> other.x : y <=> other.y\n"
                    "    end"
                ),
                "buggy": (
                    "    def <=>(other)\n"
                    "      (x <=> other.x) == 0 ? y <=> other.y : x <=> other.x\n"
                    "    end"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 3\n"
                "p1 = ChunkyPNG::Point.new(5, 1)\n"
                "p2 = ChunkyPNG::Point.new(2, 1)\n"
                "p3 = ChunkyPNG::Point.new(1, 2)\n"
                "if (p2 <=> p1) == -1\n"
                "  passed += 1; puts 'PASS same_row'\n"
                "else\n"
                "  puts 'FAIL same_row'\n"
                "end\n"
                "if (p1 <=> p3) == -1\n"
                "  passed += 1; puts 'PASS row_major_priority'\n"
                "else\n"
                "  puts \"FAIL row_major_priority: (5,1) <=> (1,2) got #{p1 <=> p3}\"\n"
                "end\n"
                "sorted = [p3, p1, p2].sort.map(&:to_a)\n"
                "if sorted == [[2, 1], [5, 1], [1, 2]]\n"
                "  passed += 1; puts 'PASS sort_scanline'\n"
                "else\n"
                "  puts \"FAIL sort_scanline: got #{sorted.inspect}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 2\n"
                "pts = [[9, 0], [0, 3], [2, 0], [1, 1]].map { |x, y| ChunkyPNG::Point.new(x, y) }\n"
                "passed += 1 if pts.sort.map(&:to_a) == [[2, 0], [9, 0], [1, 1], [0, 3]]\n"
                "passed += 1 if (ChunkyPNG::Point.new(4, 4) <=> ChunkyPNG::Point.new(4, 4)) == 0\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },
    {
        "id": "wave41-rb-chunky-png-t03",
        "repo_id": "rb_chunky_png",
        "problem_statement": (
            "Coordinated two-file defect in `chunky_png`: `Dimension#area` adds width and height "
            "instead of multiplying them, AND `Point#eql?` only checks the `x` coordinate. Locate "
            "and fix both `dimension.rb` and `point.rb`."
        ),
        "mutations": [
            {
                "file": "lib/chunky_png/dimension.rb",
                "clean": (
                    "    def area\n"
                    "      width * height\n"
                    "    end"
                ),
                "buggy": (
                    "    def area\n"
                    "      width + height\n"
                    "    end"
                ),
            },
            {
                "file": "lib/chunky_png/point.rb",
                "clean": (
                    "    def eql?(other)\n"
                    "      other.x == x && other.y == y\n"
                    "    end"
                ),
                "buggy": (
                    "    def eql?(other)\n"
                    "      other.x == x\n"
                    "    end"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 3\n"
                "if ChunkyPNG::Dimension.new(3, 4).to_a == [3, 4]\n"
                "  passed += 1; puts 'PASS to_a'\n"
                "else\n"
                "  puts 'FAIL to_a'\n"
                "end\n"
                "if ChunkyPNG::Dimension.new(6, 7).area == 42\n"
                "  passed += 1; puts 'PASS area'\n"
                "else\n"
                "  puts \"FAIL area: got #{ChunkyPNG::Dimension.new(6, 7).area}\"\n"
                "end\n"
                "if ChunkyPNG::Point.new(3, 4) != ChunkyPNG::Point.new(3, 9) && ChunkyPNG::Point.new(3, 4) == ChunkyPNG::Point.new(3, 4)\n"
                "  passed += 1; puts 'PASS point_eql'\n"
                "else\n"
                "  puts 'FAIL point_eql'\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'chunky_png'\n\n"
                "passed = 0; total = 2\n"
                "passed += 1 if ChunkyPNG::Dimension.new(100, 50).area == 5000 && ChunkyPNG::Dimension.new(0, 5).area == 0\n"
                "passed += 1 if !ChunkyPNG::Point.new(0, 0).eql?(ChunkyPNG::Point.new(0, 1))\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },

    # 21. sethdeckard/m3u8 (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rb-m3u8-t01",
        "repo_id": "rb_m3u8",
        "problem_statement": (
            "In `sethdeckard/m3u8`, `M3u8::ByteRange.parse` splits on the wrong delimiter instead "
            "of `'@'`, breaking parsing of HLS `length@start` byte ranges. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "lib/m3u8/byte_range.rb",
                "clean": (
                    "    def self.parse(text)\n"
                    "      values = text.split('@')\n"
                    "      length_value = values[0].to_i"
                ),
                "buggy": (
                    "    def self.parse(text)\n"
                    "      values = text.split(':')\n"
                    "      length_value = values[0].to_i"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'm3u8'\n\n"
                "passed = 0; total = 3\n"
                "br0 = M3u8::ByteRange.new(length: 1000, start: 200)\n"
                "if br0.to_s == '1000@200'\n"
                "  passed += 1; puts 'PASS to_s'\n"
                "else\n"
                "  puts 'FAIL to_s'\n"
                "end\n"
                "br1 = M3u8::ByteRange.parse('4500@600')\n"
                "if br1.length == 4500 && br1.start == 600\n"
                "  passed += 1; puts 'PASS parse_with_start'\n"
                "else\n"
                "  puts \"FAIL parse_with_start: len=#{br1.length} start=#{br1.start.inspect}\"\n"
                "end\n"
                "br2 = M3u8::ByteRange.parse('8192@0')\n"
                "if br2.length == 8192 && br2.start == 0 && br2.to_s == '8192@0'\n"
                "  passed += 1; puts 'PASS parse_zero_start'\n"
                "else\n"
                "  puts \"FAIL parse_zero_start: #{br2.to_s}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'm3u8'\n\n"
                "passed = 0; total = 2\n"
                "br = M3u8::ByteRange.parse('12345@9876')\n"
                "passed += 1 if br.length == 12345 && br.start == 9876\n"
                "br_no_start = M3u8::ByteRange.parse('512')\n"
                "passed += 1 if br_no_start.length == 512 && br_no_start.start.nil?\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },
    {
        "id": "wave41-rb-m3u8-t02",
        "repo_id": "rb_m3u8",
        "problem_statement": (
            "Coordinated two-file defect in `sethdeckard/m3u8`: `ByteRange#start_format` uses the "
            "wrong separator prefix when rendering `start`, AND `Codecs.audio_codec` fails on "
            "uppercase/mixed-case codec names because it omits `.downcase`. Fix both files."
        ),
        "mutations": [
            {
                "file": "lib/m3u8/byte_range.rb",
                "clean": (
                    "    def start_format\n"
                    "      return if start.nil?\n\n"
                    "      \"@#{start}\"\n"
                    "    end"
                ),
                "buggy": (
                    "    def start_format\n"
                    "      return if start.nil?\n\n"
                    "      \":#{start}\"\n"
                    "    end"
                ),
            },
            {
                "file": "lib/m3u8/codecs.rb",
                "clean": (
                    "    def self.audio_codec(codec)\n"
                    "      return if codec.nil?\n\n"
                    "      AUDIO_CODECS[codec.downcase]\n"
                    "    end"
                ),
                "buggy": (
                    "    def self.audio_codec(codec)\n"
                    "      return if codec.nil?\n\n"
                    "      AUDIO_CODECS[codec]\n"
                    "    end"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'm3u8'\n\n"
                "passed = 0; total = 3\n"
                "if M3u8::Codecs.audio_codec('aac-lc') == 'mp4a.40.2'\n"
                "  passed += 1; puts 'PASS lowercase_codec'\n"
                "else\n"
                "  puts 'FAIL lowercase_codec'\n"
                "end\n"
                "if M3u8::ByteRange.new(length: 4500, start: 600).to_s == '4500@600'\n"
                "  passed += 1; puts 'PASS byte_range_format'\n"
                "else\n"
                "  puts \"FAIL byte_range_format: #{M3u8::ByteRange.new(length: 4500, start: 600).to_s}\"\n"
                "end\n"
                "if M3u8::Codecs.audio_codec('AAC-LC') == 'mp4a.40.2' && M3u8::Codecs.audio_codec('FLAC') == 'fLaC'\n"
                "  passed += 1; puts 'PASS uppercase_codec'\n"
                "else\n"
                "  puts 'FAIL uppercase_codec'\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'm3u8'\n\n"
                "passed = 0; total = 2\n"
                "passed += 1 if M3u8::ByteRange.new(length: 99, start: 11).to_s == '99@11'\n"
                "passed += 1 if M3u8::Codecs.audio_codec('He-AAC') == 'mp4a.40.5' && M3u8::Codecs.audio_codec('Opus') == 'Opus'\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },

    # 22. ruby/reline (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rb-reline-t01",
        "repo_id": "rb_reline",
        "problem_statement": (
            "In `ruby/reline`, `Reline::KillRing#append` appends instead of prepending when "
            "`before_p` is true (backward kill accumulation), scrambling killed text order. "
            "Locate and fix `KillRing#append`."
        ),
        "mutations": [
            {
                "file": "lib/reline/kill_ring.rb",
                "clean": (
                    "      if before_p\n"
                    "        @ring.head.str.prepend(string)\n"
                    "      else\n"
                    "        @ring.head.str.concat(string)\n"
                    "      end"
                ),
                "buggy": (
                    "      if before_p\n"
                    "        @ring.head.str.concat(string)\n"
                    "      else\n"
                    "        @ring.head.str.concat(string)\n"
                    "      end"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'reline'\n\n"
                "passed = 0; total = 3\n"
                "kr1 = Reline::KillRing.new(10)\n"
                "kr1.append('foo'); kr1.append('bar', false)\n"
                "if kr1.yank == 'foobar'\n"
                "  passed += 1; puts 'PASS forward_append'\n"
                "else\n"
                "  puts \"FAIL forward_append: #{kr1.yank.inspect}\"\n"
                "end\n"
                "kr2 = Reline::KillRing.new(10)\n"
                "kr2.append('world'); kr2.append('hello ', true)\n"
                "if kr2.yank == 'hello world'\n"
                "  passed += 1; puts 'PASS backward_prepend'\n"
                "else\n"
                "  puts \"FAIL backward_prepend: #{kr2.yank.inspect}\"\n"
                "end\n"
                "kr3 = Reline::KillRing.new(10)\n"
                "kr3.append('C'); kr3.append('B', true); kr3.append('A', true)\n"
                "if kr3.yank == 'ABC'\n"
                "  passed += 1; puts 'PASS multi_prepend'\n"
                "else\n"
                "  puts \"FAIL multi_prepend: #{kr3.yank.inspect}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'reline'\n\n"
                "passed = 0; total = 2\n"
                "kr = Reline::KillRing.new(10)\n"
                "kr.append('end'); kr.append('mid-', true); kr.append('start-', true)\n"
                "passed += 1 if kr.yank == 'start-mid-end'\n"
                "kr2 = Reline::KillRing.new(10)\n"
                "kr2.append('b'); kr2.append('a', true); kr2.append('c', false)\n"
                "passed += 1 if kr2.yank == 'abc'\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },
    {
        "id": "wave41-rb-reline-t02",
        "repo_id": "rb_reline",
        "problem_statement": (
            "Coordinated two-file defect in `ruby/reline`: `Reline::History#<<` fails to evict "
            "the oldest entry when `@config.history_size` is exceeded, AND `Reline::KillRing#process` "
            "never transitions from `State::PROCESSED` back to `State::FRESH` (so subsequent kills "
            "merge into the prior ring entry instead of creating a new entry). Fix both files."
        ),
        "mutations": [
            {
                "file": "lib/reline/history.rb",
                "clean": (
                    "    if @config.history_size.positive?\n"
                    "      shift if size + 1 > @config.history_size\n"
                    "    end"
                ),
                "buggy": (
                    "    if @config.history_size.positive?\n"
                    "      # eviction omitted\n"
                    "    end"
                ),
            },
            {
                "file": "lib/reline/kill_ring.rb",
                "clean": (
                    "    when State::PROCESSED\n"
                    "      @state = State::FRESH"
                ),
                "buggy": (
                    "    when State::PROCESSED\n"
                    "      @state = State::CONTINUED"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'reline'\n\n"
                "passed = 0; total = 3\n"
                "cfg = Reline::Config.new\n"
                "cfg.history_size = 3\n"
                "h = Reline::History.new(cfg)\n"
                "h << 'a'; h << 'b'\n"
                "if h.to_a == ['a', 'b']\n"
                "  passed += 1; puts 'PASS history_under_cap'\n"
                "else\n"
                "  puts 'FAIL history_under_cap'\n"
                "end\n"
                "h << 'c'; h << 'd'\n"
                "if h.size == 3 && h.to_a == ['b', 'c', 'd']\n"
                "  passed += 1; puts 'PASS history_evicts_oldest'\n"
                "else\n"
                "  puts \"FAIL history_evicts_oldest: #{h.to_a.inspect}\"\n"
                "end\n"
                "kr = Reline::KillRing.new(10)\n"
                "kr.append('first'); kr.process; kr.process\n"
                "kr.append('second')\n"
                "if kr.yank == 'second'\n"
                "  passed += 1; puts 'PASS kill_ring_fresh_entry'\n"
                "else\n"
                "  puts \"FAIL kill_ring_fresh_entry: #{kr.yank.inspect}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'reline'\n\n"
                "passed = 0; total = 2\n"
                "cfg = Reline::Config.new\n"
                "cfg.history_size = 2\n"
                "h = Reline::History.new(cfg)\n"
                "['1', '2', '3', '4'].each { |x| h << x }\n"
                "passed += 1 if h.to_a == ['3', '4']\n"
                "kr = Reline::KillRing.new(10)\n"
                "kr.append('one'); kr.process; kr.process; kr.append('two')\n"
                "passed += 1 if kr.yank == 'two' && kr.yank_pop == ['one', 'two']\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },

    # 23. fnando/browser (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-rb-browser-t01",
        "repo_id": "rb_browser",
        "problem_statement": (
            "In `fnando/browser`, `Browser::AcceptLanguage.parse` sorts parsed languages in "
            "ascending quality order instead of descending quality order (lowest `q` first!). "
            "Locate and fix the sort key."
        ),
        "mutations": [
            {
                "file": "lib/browser/accept_language.rb",
                "clean": (
                    "        .reject {|al| al.quality.zero? }\n"
                    "        .sort_by.with_index {|al, idx| [-al.quality, idx] }"
                ),
                "buggy": (
                    "        .reject {|al| al.quality.zero? }\n"
                    "        .sort_by.with_index {|al, idx| [al.quality, idx] }"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'browser'\n\n"
                "passed = 0; total = 3\n"
                "zero_filtered = Browser::AcceptLanguage.parse('en-US,fr;q=0')\n"
                "if zero_filtered.map(&:code) == ['en']\n"
                "  passed += 1; puts 'PASS zero_filtered'\n"
                "else\n"
                "  puts 'FAIL zero_filtered'\n"
                "end\n"
                "langs = Browser::AcceptLanguage.parse('fr;q=0.5,en-US;q=0.9,de;q=0.7')\n"
                "if langs.map(&:code) == ['en', 'de', 'fr']\n"
                "  passed += 1; puts 'PASS descending_quality'\n"
                "else\n"
                "  puts \"FAIL descending_quality: #{langs.map(&:code).inspect}\"\n"
                "end\n"
                "tied = Browser::AcceptLanguage.parse('es;q=0.8,pt-BR,en;q=0.8')\n"
                "if tied.map(&:full) == ['pt-BR', 'es', 'en']\n"
                "  passed += 1; puts 'PASS stable_tie_order'\n"
                "else\n"
                "  puts \"FAIL stable_tie_order: #{tied.map(&:full).inspect}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'browser'\n\n"
                "passed = 0; total = 2\n"
                "langs = Browser::AcceptLanguage.parse('ja;q=0.2,ko;q=0.4,en-GB;q=1.0,zh;q=0.8')\n"
                "passed += 1 if langs.map(&:code) == ['en', 'zh', 'ko', 'ja']\n"
                "passed += 1 if langs.first.region == 'GB'\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },
    {
        "id": "wave41-rb-browser-t02",
        "repo_id": "rb_browser",
        "problem_statement": (
            "Coordinated two-file defect in `fnando/browser`: `AcceptLanguage#region` downcases "
            "the region code instead of uppercasing it (producing `'en-us'` instead of `'en-US'`), "
            "AND `Chrome#full_version` extracts the `Safari/` version before `Chrome/`. Fix both files."
        ),
        "mutations": [
            {
                "file": "lib/browser/accept_language.rb",
                "clean": (
                    "    def region\n"
                    "      @region ||= begin\n"
                    "        region = part[/\\A(?:.*?)-([^;-]+)/, 1]\n"
                    "        region&.upcase\n"
                    "      end\n"
                    "    end"
                ),
                "buggy": (
                    "    def region\n"
                    "      @region ||= begin\n"
                    "        region = part[/\\A(?:.*?)-([^;-]+)/, 1]\n"
                    "        region&.downcase\n"
                    "      end\n"
                    "    end"
                ),
            },
            {
                "file": "lib/browser/chrome.rb",
                "clean": (
                    "    def full_version\n"
                    "      # Each regex on its own line to enforce precedence.\n"
                    "      ua[%r{Chrome/([\\d.]+)}, 1] ||\n"
                    "        ua[%r{CriOS/([\\d.]+)}, 1] ||\n"
                    "        ua[%r{Safari/([\\d.]+)}, 1] ||"
                ),
                "buggy": (
                    "    def full_version\n"
                    "      # Each regex on its own line to enforce precedence.\n"
                    "      ua[%r{Safari/([\\d.]+)}, 1] ||\n"
                    "        ua[%r{Chrome/([\\d.]+)}, 1] ||\n"
                    "        ua[%r{CriOS/([\\d.]+)}, 1] ||"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.rb": (
                "require 'json'\n"
                "require 'browser'\n\n"
                "passed = 0; total = 3\n"
                "ua = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.6167.85 Safari/537.36'\n"
                "b = Browser.new(ua, accept_language: 'en-us,pt-br;q=0.8')\n"
                "if b.chrome?\n"
                "  passed += 1; puts 'PASS is_chrome'\n"
                "else\n"
                "  puts 'FAIL is_chrome'\n"
                "end\n"
                "if b.full_version == '121.0.6167.85'\n"
                "  passed += 1; puts 'PASS chrome_version'\n"
                "else\n"
                "  puts \"FAIL chrome_version: got #{b.full_version}\"\n"
                "end\n"
                "if b.accept_language.map(&:full) == ['en-US', 'pt-BR']\n"
                "  passed += 1; puts 'PASS region_upper'\n"
                "else\n"
                "  puts \"FAIL region_upper: #{b.accept_language.map(&:full).inspect}\"\n"
                "end\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.rb": (
                "require 'json'\n"
                "require 'browser'\n\n"
                "passed = 0; total = 2\n"
                "ua = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/119.0.0.0 Safari/537.36'\n"
                "b = Browser.new(ua, accept_language: 'fr-ca')\n"
                "passed += 1 if b.full_version == '119.0.0.0'\n"
                "passed += 1 if b.accept_language.first.region == 'CA'\n"
                "puts JSON.generate(passed_tests: passed, total_tests: total)\n"
                "exit(passed == total ? 0 : 1)\n"
            )
        },
        "public_test_cmd": "ruby -Ilib tests/test_wave41_pub.rb",
        "hidden_test_cmd": "ruby -Ilib tests/test_wave41_hid.rb",
    },

    # =========================================================================
    # PHP (4 repos: 3 train, 1 eval -> 7 train + 2 eval = 9 tasks)
    # =========================================================================
    # 24. picqer/php-barcode-generator (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-php-barcode-t01",
        "repo_id": "php_barcode",
        "problem_statement": (
            "In `picqer/php-barcode-generator`, `ColorHelper::getArrayFromColorString` parses "
            "3-digit shorthand hex colors like `#39c` incorrectly because it does not duplicate "
            "each hex nibble before converting with `hexdec`. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/Helpers/ColorHelper.php",
                "clean": (
                    "        if (preg_match('/\\A#[0-9a-fA-F]{3}\\z/', $color) === 1) {\n"
                    "            return [\n"
                    "                (int)hexdec(substr($color, 1, 1) . substr($color, 1, 1)),\n"
                    "                (int)hexdec(substr($color, 2, 1) . substr($color, 2, 1)),\n"
                    "                (int)hexdec(substr($color, 3, 1) . substr($color, 3, 1)),\n"
                    "            ];\n"
                    "        }"
                ),
                "buggy": (
                    "        if (preg_match('/\\A#[0-9a-fA-F]{3}\\z/', $color) === 1) {\n"
                    "            return [\n"
                    "                (int)hexdec(substr($color, 1, 1)),\n"
                    "                (int)hexdec(substr($color, 2, 1)),\n"
                    "                (int)hexdec(substr($color, 3, 1)),\n"
                    "            ];\n"
                    "        }"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\ColorHelper;\n"
                "$pass = 0; $total = 3;\n"
                "if (ColorHelper::getArrayFromColorString('#009945') === [0, 153, 69]) { $pass++; echo \"PASS hex6\\n\"; } else { echo \"FAIL hex6\\n\"; }\n"
                "if (ColorHelper::getArrayFromColorString('#fff') === [255, 255, 255]) { $pass++; echo \"PASS hex3_fff\\n\"; } else { echo \"FAIL hex3_fff\\n\"; }\n"
                "if (ColorHelper::getArrayFromColorString('#39c') === [51, 153, 204]) { $pass++; echo \"PASS hex3_39c\\n\"; } else { echo \"FAIL hex3_39c\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\ColorHelper;\n"
                "$pass = 0; $total = 2;\n"
                "if (ColorHelper::getArrayFromColorString('#a0f') === [170, 0, 255]) $pass++;\n"
                "if (ColorHelper::getArrayFromColorString('#123') === [17, 34, 51]) $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },
    {
        "id": "wave41-php-barcode-t02",
        "repo_id": "php_barcode",
        "problem_statement": (
            "In `picqer/php-barcode-generator`, `BinarySequenceConverter::convert` never resets "
            "`$barWidth` after emitting each run of bars/spaces, causing bar widths to grow "
            "cumulatively across the barcode. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/Helpers/BinarySequenceConverter.php",
                "clean": (
                    "                $barcode->addBar(new BarcodeBar($barWidth, 1, $drawBar));\n"
                    "                $barWidth = 0;"
                ),
                "buggy": (
                    "                $barcode->addBar(new BarcodeBar($barWidth, 1, $drawBar));"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\BinarySequenceConverter;\n"
                "$pass = 0; $total = 3;\n"
                "$b0 = BinarySequenceConverter::convert('x', '111');\n"
                "if ($b0->getWidth() === 3 && count($b0->getBars()) === 1) { $pass++; echo \"PASS single_run\\n\"; } else { echo \"FAIL single_run\\n\"; }\n"
                "$b1 = BinarySequenceConverter::convert('y', '110001');\n"
                "$widths = array_map(fn($bar) => $bar->getWidth(), $b1->getBars());\n"
                "if ($widths === [2, 3, 1]) { $pass++; echo \"PASS run_widths\\n\"; } else { echo \"FAIL run_widths: \" . json_encode($widths) . \"\\n\"; }\n"
                "if ($b1->getWidth() === 6) { $pass++; echo \"PASS total_width\\n\"; } else { echo \"FAIL total_width: \" . $b1->getWidth() . \"\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\BinarySequenceConverter;\n"
                "$pass = 0; $total = 2;\n"
                "$b = BinarySequenceConverter::convert('z', '1010101');\n"
                "if ($b->getWidth() === 7 && count($b->getBars()) === 7) $pass++;\n"
                "$b2 = BinarySequenceConverter::convert('w', '0011110');\n"
                "if (array_map(fn($x) => $x->getWidth(), $b2->getBars()) === [2, 4, 1]) $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },
    {
        "id": "wave41-php-barcode-t03",
        "repo_id": "php_barcode",
        "problem_statement": (
            "Coordinated two-file defect in `picqer/php-barcode-generator`: `Barcode::addBar` "
            "overwrites `$this->width` instead of accumulating it, AND "
            "`BinarySequenceConverter::convert` inverts `$drawBar` (`'1'` drawn as space, `'0'` "
            "drawn as bar). Fix both files."
        ),
        "mutations": [
            {
                "file": "src/Barcode.php",
                "clean": (
                    "    public function addBar(BarcodeBar $bar): void\n"
                    "    {\n"
                    "        $this->bars[] = $bar;\n"
                    "        $this->width += $bar->getWidth();\n"
                    "        $this->height = max($this->height, $bar->getHeight());\n"
                    "    }"
                ),
                "buggy": (
                    "    public function addBar(BarcodeBar $bar): void\n"
                    "    {\n"
                    "        $this->bars[] = $bar;\n"
                    "        $this->width = $bar->getWidth();\n"
                    "        $this->height = max($this->height, $bar->getHeight());\n"
                    "    }"
                ),
            },
            {
                "file": "src/Helpers/BinarySequenceConverter.php",
                "clean": (
                    "                if ($sequence[$i] == '1') {\n"
                    "                    $drawBar = true;\n"
                    "                } else {\n"
                    "                    $drawBar = false;\n"
                    "                }"
                ),
                "buggy": (
                    "                if ($sequence[$i] == '1') {\n"
                    "                    $drawBar = false;\n"
                    "                } else {\n"
                    "                    $drawBar = true;\n"
                    "                }"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\BinarySequenceConverter;\n"
                "$pass = 0; $total = 3;\n"
                "$b = BinarySequenceConverter::convert('abc', '110111');\n"
                "if (count($b->getBars()) === 3) { $pass++; echo \"PASS bar_count\\n\"; } else { echo \"FAIL bar_count\\n\"; }\n"
                "if ($b->getWidth() === 6) { $pass++; echo \"PASS total_width\\n\"; } else { echo \"FAIL total_width: \" . $b->getWidth() . \"\\n\"; }\n"
                "$flags = array_map(fn($x) => $x->isBar(), $b->getBars());\n"
                "if ($flags === [true, false, true]) { $pass++; echo \"PASS bar_flags\\n\"; } else { echo \"FAIL bar_flags\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Picqer\\\\Barcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Picqer\\Barcode\\Helpers\\BinarySequenceConverter;\n"
                "$pass = 0; $total = 2;\n"
                "$b = BinarySequenceConverter::convert('k', '00110001');\n"
                "if ($b->getWidth() === 8) $pass++;\n"
                "if (array_map(fn($x) => $x->isBar(), $b->getBars()) === [false, true, false, true]) $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },

    # 25. globalcitizen/php-iban (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-php-iban-t01",
        "repo_id": "php_iban",
        "problem_statement": (
            "In `globalcitizen/php-iban`, `iban_to_obfuscated_format` leaves the wrong number of "
            "trailing digits exposed (or masks the wrong slice), breaking IBAN masking. Locate "
            "and fix `iban_to_obfuscated_format`."
        ),
        "mutations": [
            {
                "file": "php-iban.php",
                "clean": (
                    "function iban_to_obfuscated_format($iban) {\n"
                    " $iban = iban_to_machine_format($iban);\n"
                    " $tr = substr($iban,0,2);\n"
                    " for($i=2;$i<strlen($iban)-4;$i++) {\n"
                    "  $tr .= '*';\n"
                    " }\n"
                    " $tr .= substr($iban,strlen($iban)-4);\n"
                    " return iban_to_human_format($tr);\n"
                    "}"
                ),
                "buggy": (
                    "function iban_to_obfuscated_format($iban) {\n"
                    " $iban = iban_to_machine_format($iban);\n"
                    " $tr = substr($iban,0,2);\n"
                    " for($i=2;$i<strlen($iban)-2;$i++) {\n"
                    "  $tr .= '*';\n"
                    " }\n"
                    " $tr .= substr($iban,strlen($iban)-2);\n"
                    " return iban_to_human_format($tr);\n"
                    "}"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "require 'php-iban.php';\n"
                "$pass = 0; $total = 3;\n"
                "if (verify_iban('GB82WEST12345698765432')) { $pass++; echo \"PASS verify\\n\"; } else { echo \"FAIL verify\\n\"; }\n"
                "$o1 = iban_to_obfuscated_format('GB82WEST12345698765432');\n"
                "if ($o1 === 'GB** **** **** **** **54 32') { $pass++; echo \"PASS obf_gb\\n\"; } else { echo \"FAIL obf_gb: $o1\\n\"; }\n"
                "$o2 = iban_to_obfuscated_format('HU69107000246667654851100005');\n"
                "if ($o2 === 'HU** **** **** **** **** **** 0005') { $pass++; echo \"PASS obf_hu\\n\"; } else { echo \"FAIL obf_hu: $o2\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "require 'php-iban.php';\n"
                "$pass = 0; $total = 2;\n"
                "if (iban_to_obfuscated_format('DE89370400440532013000') === 'DE** **** **** **** **30 00') $pass++;\n"
                "if (iban_to_obfuscated_format('FR1420041010050500013M02606') === 'FR** **** **** **** **** ***2 606') $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },
    {
        "id": "wave41-php-iban-t02",
        "repo_id": "php_iban",
        "problem_statement": (
            "Coordinated two-file defect in `globalcitizen/php-iban`: `iban_verify_checksum` in "
            "`php-iban.php` rotates the wrong prefix length (2 chars instead of 4), AND "
            "`IBAN::FindChecksum()` in `oophp-iban.php` delegates to `iban_get_checksum_part` "
            "instead of `iban_find_checksum`. Fix both files."
        ),
        "mutations": [
            {
                "file": "php-iban.php",
                "clean": (
                    " # move first 4 chars (countrycode and checksum) to the end of the string\n"
                    " $tempiban = substr($iban, 4).substr($iban, 0, 4);"
                ),
                "buggy": (
                    " # move first 4 chars (countrycode and checksum) to the end of the string\n"
                    " $tempiban = substr($iban, 2).substr($iban, 0, 2);"
                ),
            },
            {
                "file": "oophp-iban.php",
                "clean": (
                    " public function FindChecksum() {\n"
                    "  return iban_find_checksum($this->iban);\n"
                    " }"
                ),
                "buggy": (
                    " public function FindChecksum() {\n"
                    "  return iban_get_checksum_part($this->iban);\n"
                    " }"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "require 'oophp-iban.php';\n"
                "$pass = 0; $total = 3;\n"
                "$ib = new PHP_IBAN\\IBAN('GB82WEST12345698765432');\n"
                "if ($ib->Country() === 'GB') { $pass++; echo \"PASS country\\n\"; } else { echo \"FAIL country\\n\"; }\n"
                "if (iban_verify_checksum('GB82WEST12345698765432') && !iban_verify_checksum('GB00WEST12345698765432')) { $pass++; echo \"PASS checksum_verify\\n\"; } else { echo \"FAIL checksum_verify\\n\"; }\n"
                "$ib0 = new PHP_IBAN\\IBAN('GB00WEST12345698765432');\n"
                "if ($ib0->FindChecksum() === '82') { $pass++; echo \"PASS find_checksum\\n\"; } else { echo \"FAIL find_checksum: \" . $ib0->FindChecksum() . \"\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "require 'php-iban.php';\n"
                "require 'oophp-iban.php';\n"
                "$pass = 0; $total = 2;\n"
                "if (iban_verify_checksum('DE89370400440532013000') && !iban_verify_checksum('DE88370400440532013000')) $pass++;\n"
                "$ib = new PHP_IBAN\\IBAN('DE00370400440532013000');\n"
                "if ($ib->FindChecksum() === '89') $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },

    # 26. meyfa/php-svg (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-php-svg-t01",
        "repo_id": "php_svg",
        "problem_statement": (
            "In `meyfa/php-svg`, `SVGRect::__construct` swaps `width` and `height` when setting "
            "its XML attributes, corrupting rendered `<rect>` dimensions. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/Nodes/Shapes/SVGRect.php",
                "clean": (
                    "        $this->setAttribute('x', $x);\n"
                    "        $this->setAttribute('y', $y);\n"
                    "        $this->setAttribute('width', $width);\n"
                    "        $this->setAttribute('height', $height);"
                ),
                "buggy": (
                    "        $this->setAttribute('x', $x);\n"
                    "        $this->setAttribute('y', $y);\n"
                    "        $this->setAttribute('width', $height);\n"
                    "        $this->setAttribute('height', $width);"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "require 'autoloader.php';\n"
                "use SVG\\SVG;\n"
                "use SVG\\Nodes\\Shapes\\SVGRect;\n"
                "$pass = 0; $total = 3;\n"
                "$r = new SVGRect(10, 20, 120, 45);\n"
                "if ($r->getX() === '10' && $r->getY() === '20') { $pass++; echo \"PASS xy\\n\"; } else { echo \"FAIL xy\\n\"; }\n"
                "if ($r->getWidth() === '120' && $r->getHeight() === '45') { $pass++; echo \"PASS wh\\n\"; } else { echo \"FAIL wh: \" . $r->getWidth() . 'x' . $r->getHeight() . \"\\n\"; }\n"
                "$svg = new SVG(200, 100); $svg->getDocument()->addChild($r);\n"
                "$xml = $svg->toXMLString();\n"
                "if (strpos($xml, 'width=\"120\"') !== false && strpos($xml, 'height=\"45\"') !== false) { $pass++; echo \"PASS xml\\n\"; } else { echo \"FAIL xml: $xml\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "require 'autoloader.php';\n"
                "use SVG\\Nodes\\Shapes\\SVGRect;\n"
                "$pass = 0; $total = 2;\n"
                "$r = new SVGRect(0, 0, 300, 12);\n"
                "if ($r->getWidth() === '300' && $r->getHeight() === '12') $pass++;\n"
                "$r2 = new SVGRect(5, 6, '50%', '10px');\n"
                "if ($r2->getWidth() === '50%' && $r2->getHeight() === '10px') $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },
    {
        "id": "wave41-php-svg-t02",
        "repo_id": "php_svg",
        "problem_statement": (
            "Coordinated two-file defect in `meyfa/php-svg`: `SVGCircle::setCenterY` writes to "
            "attribute `'cx'` instead of `'cy'`, AND `SVGDocumentFragment::isRoot` returns the "
            "inverted boolean (`!== null` instead of `=== null`). Fix both node classes."
        ),
        "mutations": [
            {
                "file": "src/Nodes/Shapes/SVGCircle.php",
                "clean": (
                    "    public function setCenterY($cy): SVGCircle\n"
                    "    {\n"
                    "        return $this->setAttribute('cy', $cy);\n"
                    "    }"
                ),
                "buggy": (
                    "    public function setCenterY($cy): SVGCircle\n"
                    "    {\n"
                    "        return $this->setAttribute('cx', $cy);\n"
                    "    }"
                ),
            },
            {
                "file": "src/Nodes/Structures/SVGDocumentFragment.php",
                "clean": (
                    "    public function isRoot(): bool\n"
                    "    {\n"
                    "        return $this->getParent() === null;\n"
                    "    }"
                ),
                "buggy": (
                    "    public function isRoot(): bool\n"
                    "    {\n"
                    "        return $this->getParent() !== null;\n"
                    "    }"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "require 'autoloader.php';\n"
                "use SVG\\SVG;\n"
                "use SVG\\Nodes\\Shapes\\SVGCircle;\n"
                "use SVG\\Nodes\\Structures\\SVGDocumentFragment;\n"
                "$pass = 0; $total = 3;\n"
                "$c = new SVGCircle(10, 20, 5);\n"
                "if ($c->getRadius() === '5') { $pass++; echo \"PASS radius\\n\"; } else { echo \"FAIL radius\\n\"; }\n"
                "$c->setCenterY(75);\n"
                "if ($c->getCenterX() === '10' && $c->getCenterY() === '75') { $pass++; echo \"PASS circle_cy\\n\"; } else { echo \"FAIL circle_cy: cx=\" . $c->getCenterX() . \" cy=\" . $c->getCenterY() . \"\\n\"; }\n"
                "$svg = new SVG(100, 100);\n"
                "$childFrag = new SVGDocumentFragment(50, 50);\n"
                "$svg->getDocument()->addChild($childFrag);\n"
                "if ($svg->getDocument()->isRoot() === true && $childFrag->isRoot() === false) { $pass++; echo \"PASS is_root\\n\"; } else { echo \"FAIL is_root\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "require 'autoloader.php';\n"
                "use SVG\\Nodes\\Shapes\\SVGCircle;\n"
                "use SVG\\Nodes\\Structures\\SVGDocumentFragment;\n"
                "$pass = 0; $total = 2;\n"
                "$c = new SVGCircle(1, 2, 3); $c->setCenterX(11); $c->setCenterY(22);\n"
                "if ($c->getCenterX() === '11' && $c->getCenterY() === '22') $pass++;\n"
                "$root = new SVGDocumentFragment(10, 10); $sub = new SVGDocumentFragment(5, 5); $root->addChild($sub);\n"
                "if ($root->isRoot() && !$sub->isRoot()) $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },

    # 27. thunderer/Shortcode (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-php-shortcode-t01",
        "repo_id": "php_shortcode",
        "problem_statement": (
            "In `thunderer/Shortcode`, `PlaceholderHandler` fails to wrap parameter keys with the "
            "trailing delimiter when substituting placeholders like `%name%`. Locate and fix it."
        ),
        "mutations": [
            {
                "file": "src/Handler/PlaceholderHandler.php",
                "clean": (
                    "        $keys = array_map(function($key) use($delimiter) { return $delimiter.$key.$delimiter; }, array_keys($args));"
                ),
                "buggy": (
                    "        $keys = array_map(function($key) use($delimiter) { return $delimiter.$key; }, array_keys($args));"
                ),
            }
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Thunder\\\\Shortcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Thunder\\Shortcode\\Handler\\PlaceholderHandler;\n"
                "use Thunder\\Shortcode\\HandlerContainer\\HandlerContainer;\n"
                "use Thunder\\Shortcode\\Parser\\RegularParser;\n"
                "use Thunder\\Shortcode\\Processor\\Processor;\n"
                "$pass = 0; $total = 3;\n"
                "$h = new HandlerContainer();\n"
                "$h->add('p', new PlaceholderHandler('%'));\n"
                "$h->add('q', new PlaceholderHandler('@'));\n"
                "$proc = new Processor(new RegularParser(), $h);\n"
                "if ($proc->process('[p]static[/p]') === 'static') { $pass++; echo \"PASS static\\n\"; } else { echo \"FAIL static\\n\"; }\n"
                "$out1 = $proc->process('[p user=Alice role=Admin]Hi %user% (%role%)[/p]');\n"
                "if ($out1 === 'Hi Alice (Admin)') { $pass++; echo \"PASS default_delim\\n\"; } else { echo \"FAIL default_delim: $out1\\n\"; }\n"
                "$out2 = $proc->process('[q x=42]val=@x@[/q]');\n"
                "if ($out2 === 'val=42') { $pass++; echo \"PASS custom_delim\\n\"; } else { echo \"FAIL custom_delim: $out2\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Thunder\\\\Shortcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Thunder\\Shortcode\\Handler\\PlaceholderHandler;\n"
                "use Thunder\\Shortcode\\HandlerContainer\\HandlerContainer;\n"
                "use Thunder\\Shortcode\\Parser\\RegularParser;\n"
                "use Thunder\\Shortcode\\Processor\\Processor;\n"
                "$pass = 0; $total = 2;\n"
                "$h = new HandlerContainer(); $h->add('tpl', new PlaceholderHandler('%'));\n"
                "$proc = new Processor(new RegularParser(), $h);\n"
                "if ($proc->process('[tpl a=1 b=2]%a%+%b%=3[/tpl]') === '1+2=3') $pass++;\n"
                "if ($proc->process('[tpl k=ok]prefix_%k%_suffix[/tpl]') === 'prefix_ok_suffix') $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },
    {
        "id": "wave41-php-shortcode-t02",
        "repo_id": "php_shortcode",
        "problem_statement": (
            "Coordinated two-file defect in `thunderer/Shortcode`: `DeclareHandler` registers the "
            "declared shortcode under the LAST parameter key instead of the FIRST parameter key, "
            "AND `ReplaceJoinEventHandler` joins replacement fragments with spaces instead of the "
            "empty string `''`. Fix both handlers."
        ),
        "mutations": [
            {
                "file": "src/Handler/DeclareHandler.php",
                "clean": (
                    "        $keys = array_keys($args);\n"
                    "        $name = array_shift($keys);"
                ),
                "buggy": (
                    "        $keys = array_keys($args);\n"
                    "        $name = array_pop($keys);"
                ),
            },
            {
                "file": "src/EventHandler/ReplaceJoinEventHandler.php",
                "clean": (
                    "            $event->setResult(implode('', $replaces));"
                ),
                "buggy": (
                    "            $event->setResult(implode(' ', $replaces));"
                ),
            },
        ],
        "public_files": {
            "tests/test_wave41_pub.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Thunder\\\\Shortcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Thunder\\Shortcode\\EventContainer\\EventContainer;\n"
                "use Thunder\\Shortcode\\EventHandler\\ReplaceJoinEventHandler;\n"
                "use Thunder\\Shortcode\\Events;\n"
                "use Thunder\\Shortcode\\Handler\\DeclareHandler;\n"
                "use Thunder\\Shortcode\\HandlerContainer\\HandlerContainer;\n"
                "use Thunder\\Shortcode\\Parser\\RegularParser;\n"
                "use Thunder\\Shortcode\\Processor\\Processor;\n"
                "$pass = 0; $total = 3;\n"
                "$h = new HandlerContainer();\n"
                "$h->add('declare', new DeclareHandler($h));\n"
                "$h->add('wrap', fn($s) => '[' . $s->getContent() . ']');\n"
                "$h->add('item', fn($s) => $s->getContent());\n"
                "$ev = new EventContainer();\n"
                "$ev->addListener(Events::REPLACE_SHORTCODES, new ReplaceJoinEventHandler(['wrap']));\n"
                "$proc = (new Processor(new RegularParser(), $h))->withEventContainer($ev);\n"
                "if ($proc->process('[item]ok[/item]') === 'ok') { $pass++; echo \"PASS basic\\n\"; } else { echo \"FAIL basic\\n\"; }\n"
                "$out1 = $proc->process('[declare greet extra=1]Hello %who%[/declare][greet who=World /]');\n"
                "if ($out1 === 'Hello World') { $pass++; echo \"PASS declare_first_key\\n\"; } else { echo \"FAIL declare_first_key: $out1\\n\"; }\n"
                "$out2 = $proc->process('[wrap]ignore[item]A[/item]mid[item]B[/item][/wrap]');\n"
                "if ($out2 === '[AB]') { $pass++; echo \"PASS replace_join\\n\"; } else { echo \"FAIL replace_join: $out2\\n\"; }\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "hidden_files": {
            "tests/test_wave41_hid.php": (
                "<?php\n"
                "spl_autoload_register(function($c){ $p = 'src/' . str_replace(['Thunder\\\\Shortcode\\\\', '\\\\'], ['', '/'], $c) . '.php'; if (file_exists($p)) require $p; });\n"
                "use Thunder\\Shortcode\\EventContainer\\EventContainer;\n"
                "use Thunder\\Shortcode\\EventHandler\\ReplaceJoinEventHandler;\n"
                "use Thunder\\Shortcode\\Events;\n"
                "use Thunder\\Shortcode\\Handler\\DeclareHandler;\n"
                "use Thunder\\Shortcode\\HandlerContainer\\HandlerContainer;\n"
                "use Thunder\\Shortcode\\Parser\\RegularParser;\n"
                "use Thunder\\Shortcode\\Processor\\Processor;\n"
                "$pass = 0; $total = 2;\n"
                "$h = new HandlerContainer();\n"
                "$h->add('declare', new DeclareHandler($h));\n"
                "$h->add('box', fn($s) => '(' . $s->getContent() . ')');\n"
                "$h->add('c', fn($s) => $s->getContent());\n"
                "$ev = new EventContainer();\n"
                "$ev->addListener(Events::REPLACE_SHORTCODES, new ReplaceJoinEventHandler(['box']));\n"
                "$proc = (new Processor(new RegularParser(), $h))->withEventContainer($ev);\n"
                "if ($proc->process('[declare badge meta=x]<%v%>[/declare][badge v=9 /]') === '<9>') $pass++;\n"
                "if ($proc->process('[box]x[c]1[/c]y[c]2[/c]z[c]3[/c][/box]') === '(123)') $pass++;\n"
                "echo json_encode(['passed_tests' => $pass, 'total_tests' => $total]) . \"\\n\";\n"
                "exit($pass === $total ? 0 : 1);\n"
            )
        },
        "public_test_cmd": "php tests/test_wave41_pub.php",
        "hidden_test_cmd": "php tests/test_wave41_hid.php",
    },

    # =========================================================================
    # C (3 repos: 2 train, 1 eval -> 5 train + 2 eval = 7 tasks)
    # =========================================================================
    # 28. fukuchi/libqrencode (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-c-libqrencode-t01",
        "repo_id": "c_libqrencode",
        "problem_statement": (
            "In `libqrencode`, `BitStream_writeNum` initializes its bitmask with an off-by-one "
            "shift (`1U << bits` instead of `1U << (bits - 1)`), corrupting every integer appended "
            "to a QR bitstream. Locate and fix `BitStream_writeNum`."
        ),
        "mutations": [
            {
                "file": "bitstream.c",
                "clean": (
                    "\tp = dest;\n"
                    "\tmask = 1U << (bits - 1);\n"
                    "\tfor(i = 0; i < bits; i++) {"
                ),
                "buggy": (
                    "\tp = dest;\n"
                    "\tmask = 1U << bits;\n"
                    "\tfor(i = 0; i < bits; i++) {"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "bitstream.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <string.h>
#include "bitstream.h"
int main(void) {
    int pass = 0, total = 3;
    BitStream *bs0 = BitStream_new();
    unsigned char raw[1] = {0xA5};
    BitStream_appendBytes(bs0, 1, raw);
    if (bs0->length == 8 && bs0->data[0] == 1 && bs0->data[1] == 0 && bs0->data[7] == 1) { pass++; printf("PASS appendBytes\\n"); }
    else { printf("FAIL appendBytes\\n"); }
    BitStream_free(bs0);

    BitStream *bs1 = BitStream_new();
    BitStream_appendNum(bs1, 4, 0xA); /* 1010 */
    if (bs1->length == 4 && bs1->data[0] == 1 && bs1->data[1] == 0 && bs1->data[2] == 1 && bs1->data[3] == 0) { pass++; printf("PASS appendNum_4\\n"); }
    else { printf("FAIL appendNum_4: %d%d%d%d\\n", bs1->data[0], bs1->data[1], bs1->data[2], bs1->data[3]); }
    BitStream_free(bs1);

    BitStream *bs2 = BitStream_new();
    BitStream_appendNum(bs2, 8, 0xC3); /* 11000011 */
    if (bs2->length == 8 && bs2->data[0] == 1 && bs2->data[1] == 1 && bs2->data[6] == 1 && bs2->data[7] == 1 && bs2->data[2] == 0) { pass++; printf("PASS appendNum_8\\n"); }
    else { printf("FAIL appendNum_8\\n"); }
    BitStream_free(bs2);

    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "bitstream.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "bitstream.h"
int main(void) {
    int pass = 0, total = 2;
    BitStream *bs = BitStream_new();
    BitStream_appendNum(bs, 5, 0x15); /* 10101 */
    if (bs->data[0]==1 && bs->data[1]==0 && bs->data[2]==1 && bs->data[3]==0 && bs->data[4]==1) pass++;
    BitStream_free(bs);
    BitStream *bs2 = BitStream_new();
    BitStream_appendNum(bs2, 1, 1);
    if (bs2->length == 1 && bs2->data[0] == 1) pass++;
    BitStream_free(bs2);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-c-libqrencode-t02",
        "repo_id": "c_libqrencode",
        "problem_statement": (
            "In `libqrencode`, `RSECC_encode` shifts the ECC register by `ecc_length` bytes "
            "instead of `ecc_length - 1`, or writes the wrong feedback byte into `ecc[ecc_length - 1]`, "
            "producing invalid Reed-Solomon parity bytes. Locate and fix `RSECC_encode`."
        ),
        "mutations": [
            {
                "file": "rsecc.c",
                "clean": (
                    "\t\tif(feedback != symbols) {\n"
                    "\t\t\tecc[ecc_length - 1] = alpha[(unsigned int)(feedback + gen[0]) % symbols];\n"
                    "\t\t} else {\n"
                    "\t\t\tecc[ecc_length - 1] = 0;\n"
                    "\t\t}"
                ),
                "buggy": (
                    "\t\tif(feedback != symbols) {\n"
                    "\t\t\tecc[ecc_length - 1] = alpha[(unsigned int)(feedback + gen[1]) % symbols];\n"
                    "\t\t} else {\n"
                    "\t\t\tecc[ecc_length - 1] = 0;\n"
                    "\t\t}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "rsecc.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <string.h>
#include "rsecc.h"
int main(void) {
    int pass = 0, total = 3;
    unsigned char zeros[16] = {0}, ecc0[10];
    if (RSECC_encode(16, 10, zeros, ecc0) == 0 && ecc0[0] == 0 && ecc0[9] == 0) { pass++; printf("PASS zero_data\\n"); }
    else { printf("FAIL zero_data\\n"); }

    /* Standard QR v1-M HELLO WORLD codeword vector */
    unsigned char data1[16] = {32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17};
    unsigned char want1[10] = {196, 35, 39, 119, 235, 215, 231, 226, 93, 23};
    unsigned char ecc1[10];
    RSECC_encode(16, 10, data1, ecc1);
    if (memcmp(ecc1, want1, 10) == 0) { pass++; printf("PASS qr_v1_m_ecc\\n"); }
    else { printf("FAIL qr_v1_m_ecc: got %u %u ... %u\\n", ecc1[0], ecc1[1], ecc1[9]); }

    unsigned char data2[19] = {0x10,0x20,0x0c,0x56,0x61,0x80,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec};
    unsigned char ecc2[7];
    RSECC_encode(19, 7, data2, ecc2);
    /* Verify first and last byte match exact RS(26,19) vector */
    if (ecc2[6] == 0x84 && ecc2[0] == 0x53) { pass++; printf("PASS qr_v1_l_ecc\\n"); }
    else { printf("FAIL qr_v1_l_ecc: got 0x%02x .. 0x%02x\\n", ecc2[0], ecc2[6]); }

    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "rsecc.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <string.h>
#include "rsecc.h"
int main(void) {
    int pass = 0, total = 2;
    unsigned char data[16] = {32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17};
    unsigned char want[10] = {196, 35, 39, 119, 235, 215, 231, 226, 93, 23};
    unsigned char ecc[10];
    RSECC_encode(16, 10, data, ecc);
    if (memcmp(ecc, want, 10) == 0) pass++;
    /* Invalid ecc_length returns -1 */
    if (RSECC_encode(1, 200, data, ecc) == -1 && ecc[9] == 23) pass++;
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-c-libqrencode-t03",
        "repo_id": "c_libqrencode",
        "problem_statement": (
            "Coordinated two-file defect in `libqrencode`: `BitStream_append` in `bitstream.c` "
            "forgets to update `bstream->length` after copying bits, AND `RSECC_encode` in "
            "`rsecc.c` ignores the current `ecc[0]` byte when computing the LFSR feedback symbol. "
            "Locate and fix both C modules."
        ),
        "mutations": [
            {
                "file": "bitstream.c",
                "clean": (
                    "\tmemcpy(bstream->data + bstream->length, arg->data, arg->length);\n"
                    "\tbstream->length += arg->length;\n\n"
                    "\treturn 0;"
                ),
                "buggy": (
                    "\tmemcpy(bstream->data + bstream->length, arg->data, arg->length);\n\n"
                    "\treturn 0;"
                ),
            },
            {
                "file": "rsecc.c",
                "clean": (
                    "\tfor(i = 0; i < data_length; i++) {\n"
                    "\t\tfeedback = aindex[data[i] ^ ecc[0]];"
                ),
                "buggy": (
                    "\tfor(i = 0; i < data_length; i++) {\n"
                    "\t\tfeedback = aindex[data[i]];"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "bitstream.c", "rsecc.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <string.h>
#include "bitstream.h"
#include "rsecc.h"
int main(void) {
    int pass = 0, total = 3;
    BitStream *a = BitStream_new();
    BitStream_appendNum(a, 4, 0xF);
    if (a->length == 4) { pass++; printf("PASS single_num\\n"); } else { printf("FAIL single_num\\n"); }

    BitStream *b = BitStream_new();
    BitStream_appendNum(b, 4, 0x5);
    BitStream_append(a, b);
    if (a->length == 8 && a->data[4] == 0 && a->data[5] == 1 && a->data[7] == 1) { pass++; printf("PASS bitstream_append\\n"); }
    else { printf("FAIL bitstream_append: len=%zu\\n", a->length); }
    BitStream_free(a); BitStream_free(b);

    unsigned char data1[16] = {32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17};
    unsigned char want1[10] = {196, 35, 39, 119, 235, 215, 231, 226, 93, 23};
    unsigned char ecc1[10];
    RSECC_encode(16, 10, data1, ecc1);
    if (memcmp(ecc1, want1, 10) == 0) { pass++; printf("PASS rsecc_feedback\\n"); }
    else { printf("FAIL rsecc_feedback: got %u %u\\n", ecc1[0], ecc1[1]); }

    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-DMAJOR_VERSION=4", "-DMINOR_VERSION=1", "-DMICRO_VERSION=1", "-DVERSION=\"4.1.1\"", "-DSTATIC_IN_RELEASE=static", "-I.", "bitstream.c", "rsecc.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <string.h>
#include "bitstream.h"
#include "rsecc.h"
int main(void) {
    int pass = 0, total = 2;
    BitStream *x = BitStream_new(), *y = BitStream_new();
    BitStream_appendNum(x, 3, 7);
    BitStream_appendNum(y, 5, 0);
    BitStream_append(x, y);
    if (x->length == 8) pass++;
    BitStream_free(x); BitStream_free(y);
    unsigned char data2[19] = {0x10,0x20,0x0c,0x56,0x61,0x80,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec,0x11,0xec};
    unsigned char ecc2[7];
    RSECC_encode(19, 7, data2, ecc2);
    if (ecc2[0] == 0x53 && ecc2[6] == 0x84) pass++;
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 29. tezc/sc (2 train tasks: 1 single + 1 two-file)
    {
        "id": "wave41-c-tezc-sc-t01",
        "repo_id": "c_tezc_sc",
        "problem_statement": (
            "In `tezc/sc`, `sc_heap_add` in `heap/sc_heap.c` sifts elements upward using `>` "
            "instead of `<`, breaking the min-heap ordering invariant. Locate and fix `sc_heap_add`."
        ),
        "mutations": [
            {
                "file": "heap/sc_heap.c",
                "clean": (
                    "\ti = h->size;\n"
                    "\twhile (i != 1 && key < h->elems[i / 2].key) {\n"
                    "\t\th->elems[i] = h->elems[i / 2];\n"
                    "\t\ti /= 2;\n"
                    "\t}"
                ),
                "buggy": (
                    "\ti = h->size;\n"
                    "\twhile (i != 1 && key > h->elems[i / 2].key) {\n"
                    "\t\th->elems[i] = h->elems[i / 2];\n"
                    "\t\ti /= 2;\n"
                    "\t}"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-Iheap", "heap/sc_heap.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "sc_heap.h"
int main(void) {
    int pass = 0, total = 3;
    struct sc_heap h;
    sc_heap_init(&h, 8);
    if (sc_heap_size(&h) == 0 && sc_heap_peek(&h) == NULL) { pass++; printf("PASS empty\\n"); }
    else { printf("FAIL empty\\n"); }

    int64_t vals[] = {40, 10, 30, 5, 20};
    for (int i = 0; i < 5; i++) sc_heap_add(&h, vals[i], NULL);
    if (sc_heap_peek(&h)->key == 5) { pass++; printf("PASS peek_min\\n"); }
    else { printf("FAIL peek_min: got %lld\\n", (long long)sc_heap_peek(&h)->key); }

    int64_t want[] = {5, 10, 20, 30, 40};
    int ok = 1;
    for (int i = 0; i < 5; i++) {
        struct sc_heap_data *d = sc_heap_pop(&h);
        if (!d || d->key != want[i]) ok = 0;
    }
    if (ok) { pass++; printf("PASS pop_sorted\\n"); } else { printf("FAIL pop_sorted\\n"); }
    sc_heap_term(&h);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-Iheap", "heap/sc_heap.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "sc_heap.h"
int main(void) {
    int pass = 0, total = 2;
    struct sc_heap h;
    sc_heap_init(&h, 4);
    for (int64_t x = 10; x >= 1; x--) sc_heap_add(&h, x, NULL);
    int ok = 1;
    for (int64_t x = 1; x <= 10; x++) {
        if (sc_heap_pop(&h)->key != x) ok = 0;
    }
    if (ok) pass++;
    sc_heap_add(&h, -5, NULL);
    sc_heap_add(&h, -20, NULL);
    sc_heap_add(&h, 3, NULL);
    if (sc_heap_pop(&h)->key == -20 && sc_heap_pop(&h)->key == -5) pass++;
    sc_heap_term(&h);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-c-tezc-sc-t02",
        "repo_id": "c_tezc_sc",
        "problem_statement": (
            "Coordinated two-file defect in `tezc/sc`: `sc_heap_pop` in `heap/sc_heap.c` picks "
            "the LARGER child instead of the smaller child when sifting down, AND `sc_crc32` "
            "software fallback in `crc32/sc_crc32.c` omits the final bitwise inversion `~crc`. "
            "Locate and fix both C modules."
        ),
        "mutations": [
            {
                "file": "heap/sc_heap.c",
                "clean": (
                    "\t\tif (child < h->size &&\n"
                    "\t\t    h->elems[child].key > h->elems[child + 1].key) {\n"
                    "\t\t\tchild++;\n"
                    "\t\t}"
                ),
                "buggy": (
                    "\t\tif (child < h->size &&\n"
                    "\t\t    h->elems[child].key < h->elems[child + 1].key) {\n"
                    "\t\t\tchild++;\n"
                    "\t\t}"
                ),
            },
            {
                "file": "crc32/sc_crc32.c",
                "clean": (
                    "\t\tlen--;\n"
                    "\t}\n"
                    "\treturn ~crc;\n"
                    "}\n\n"
                    "#endif // HAVE_BIG_ENDIAN"
                ),
                "buggy": (
                    "\t\tlen--;\n"
                    "\t}\n"
                    "\treturn crc;\n"
                    "}\n\n"
                    "#endif // HAVE_BIG_ENDIAN"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-Iheap", "-Icrc32", "heap/sc_heap.c", "crc32/sc_crc32.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <stdint.h>
#include "sc_heap.h"
#include "sc_crc32.h"
int main(void) {
    int pass = 0, total = 3;
    sc_crc32_init();
    struct sc_heap h;
    sc_heap_init(&h, 8);
    sc_heap_add(&h, 1, NULL);
    if (sc_heap_peek(&h)->key == 1) { pass++; printf("PASS peek\\n"); } else { printf("FAIL peek\\n"); }

    int64_t vals[] = {9, 2, 7, 4, 8, 3, 6, 5};
    for (int i = 0; i < 8; i++) sc_heap_add(&h, vals[i], NULL);
    int ok = 1;
    for (int64_t want = 1; want <= 9; want++) {
        struct sc_heap_data *d = sc_heap_pop(&h);
        if (!d || d->key != want) ok = 0;
    }
    if (ok) { pass++; printf("PASS heap_pop_sift\\n"); } else { printf("FAIL heap_pop_sift\\n"); }
    sc_heap_term(&h);

    uint32_t c = sc_crc32(0, "123456789", 9);
    if (c == 0xE3069283U) { pass++; printf("PASS crc32c_vector\\n"); }
    else { printf("FAIL crc32c_vector: got 0x%08x\\n", c); }

    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-Iheap", "-Icrc32", "heap/sc_heap.c", "crc32/sc_crc32.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include <stdint.h>
#include "sc_heap.h"
#include "sc_crc32.h"
int main(void) {
    int pass = 0, total = 2;
    sc_crc32_init();
    struct sc_heap h;
    sc_heap_init(&h, 8);
    int64_t xs[] = {100, 50, 20, 80, 10, 60, 30};
    for (int i = 0; i < 7; i++) sc_heap_add(&h, xs[i], NULL);
    int64_t want[] = {10, 20, 30, 50, 60, 80, 100};
    int ok = 1;
    for (int i = 0; i < 7; i++) if (sc_heap_pop(&h)->key != want[i]) ok = 0;
    if (ok) pass++;
    sc_heap_term(&h);
    uint8_t zeros[32] = {0};
    if (sc_crc32(0, zeros, 32) == 0x8A9136AAU) pass++;
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 30. fragglet/c-algorithms (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-c-algorithms-t01",
        "repo_id": "c_algorithms",
        "problem_statement": (
            "In `fragglet/c-algorithms`, `bloom_filter_insert` computes the wrong bit mask inside "
            "`src/bloom-filter.c`, causing inserted elements not to match on `bloom_filter_query`. "
            "Locate and fix the bit indexing bug."
        ),
        "mutations": [
            {
                "file": "src/bloom-filter.c",
                "clean": (
                    "\t\t/* Insert into the table.\n"
                    "\t\t * index / 8 finds the byte index of the table,\n"
                    "\t\t * index % 8 gives the bit index within that byte to set. */\n"
                    "\t\tb = (unsigned char) (1 << (index % 8));\n"
                    "\t\tbloomfilter->table[index / 8] |= b;"
                ),
                "buggy": (
                    "\t\t/* Insert into the table.\n"
                    "\t\t * index / 8 finds the byte index of the table,\n"
                    "\t\t * index % 8 gives the bit index within that byte to set. */\n"
                    "\t\tb = (unsigned char) (1 << ((index + 1) % 8));\n"
                    "\t\tbloomfilter->table[index / 8] |= b;"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-Isrc", "src/bloom-filter.c", "src/hash-string.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "bloom-filter.h"
#include "hash-string.h"
int main(void) {
    int pass = 0, total = 3;
    BloomFilter *bf = bloom_filter_new(1024, string_hash, 4);
    if (bloom_filter_query(bf, "never_inserted") == 0) { pass++; printf("PASS absent\\n"); }
    else { printf("FAIL absent\\n"); }

    bloom_filter_insert(bf, "alpha");
    bloom_filter_insert(bf, "beta");
    if (bloom_filter_query(bf, "alpha") != 0 && bloom_filter_query(bf, "beta") != 0) { pass++; printf("PASS inserted_found\\n"); }
    else { printf("FAIL inserted_found\\n"); }

    bloom_filter_insert(bf, "gamma");
    if (bloom_filter_query(bf, "gamma") != 0 && bloom_filter_query(bf, "delta") == 0) { pass++; printf("PASS third_item\\n"); }
    else { printf("FAIL third_item\\n"); }

    bloom_filter_free(bf);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-Isrc", "src/bloom-filter.c", "src/hash-string.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "bloom-filter.h"
#include "hash-string.h"
int main(void) {
    int pass = 0, total = 2;
    BloomFilter *bf = bloom_filter_new(2048, string_hash, 5);
    const char *words[] = {"rust", "python", "golang", "ruby", "php"};
    for (int i = 0; i < 5; i++) bloom_filter_insert(bf, (void*)words[i]);
    int ok = 1;
    for (int i = 0; i < 5; i++) if (!bloom_filter_query(bf, (void*)words[i])) ok = 0;
    if (ok) pass++;
    if (bloom_filter_query(bf, "not_present_xyz_999") == 0) pass++;
    bloom_filter_free(bf);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-c-algorithms-t02",
        "repo_id": "c_algorithms",
        "problem_statement": (
            "Coordinated two-file defect in `fragglet/c-algorithms`: `binary_heap_insert` in "
            "`src/binary-heap.c` computes the wrong parent index (`index / 2` instead of "
            "`(index - 1) / 2`), AND `bloom_filter_query` in `src/bloom-filter.c` tests the "
            "wrong bit offset inside each byte. Fix both C modules."
        ),
        "mutations": [
            {
                "file": "src/binary-heap.c",
                "clean": (
                    "\t\t/* The parent index is found by halving the node index */\n"
                    "\t\tparent = (index - 1) / 2;"
                ),
                "buggy": (
                    "\t\t/* The parent index is found by halving the node index */\n"
                    "\t\tparent = index / 2;"
                ),
            },
            {
                "file": "src/bloom-filter.c",
                "clean": (
                    "\t\t/* The byte at index / 8 holds the value to test */\n"
                    "\t\tb = bloomfilter->table[index / 8];\n"
                    "\t\tbit = 1 << (index % 8);"
                ),
                "buggy": (
                    "\t\t/* The byte at index / 8 holds the value to test */\n"
                    "\t\tb = bloomfilter->table[index / 8];\n"
                    "\t\tbit = 1 << (7 - (index % 8));"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["gcc", "-Isrc", "src/binary-heap.c", "src/compare-int.c", "src/bloom-filter.c", "src/hash-string.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "binary-heap.h"
#include "compare-int.h"
#include "bloom-filter.h"
#include "hash-string.h"
int main(void) {
    int pass = 0, total = 3;
    BinaryHeap *h = binary_heap_new(BINARY_HEAP_TYPE_MIN, int_compare);
    int v0 = 42;
    binary_heap_insert(h, &v0);
    if (*(int*)binary_heap_pop(h) == 42) { pass++; printf("PASS single_heap\\n"); } else { printf("FAIL single_heap\\n"); }

    int vals[] = {50, 30, 10, 40, 20, 5, 60};
    for (int i = 0; i < 7; i++) binary_heap_insert(h, &vals[i]);
    int want[] = {5, 10, 20, 30, 40, 50, 60};
    int ok = 1;
    for (int i = 0; i < 7; i++) {
        int *p = (int*)binary_heap_pop(h);
        if (!p || *p != want[i]) ok = 0;
    }
    if (ok) { pass++; printf("PASS binary_heap_order\\n"); } else { printf("FAIL binary_heap_order\\n"); }
    binary_heap_free(h);

    BloomFilter *bf = bloom_filter_new(512, string_hash, 4);
    bloom_filter_insert(bf, "hello");
    bloom_filter_insert(bf, "world");
    if (bloom_filter_query(bf, "hello") && bloom_filter_query(bf, "world")) { pass++; printf("PASS bloom_query\\n"); }
    else { printf("FAIL bloom_query\\n"); }
    bloom_filter_free(bf);

    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["gcc", "-Isrc", "src/binary-heap.c", "src/compare-int.c", "src/bloom-filter.c", "src/hash-string.c", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <stdio.h>
#include "binary-heap.h"
#include "compare-int.h"
#include "bloom-filter.h"
#include "hash-string.h"
int main(void) {
    int pass = 0, total = 2;
    BinaryHeap *h = binary_heap_new(BINARY_HEAP_TYPE_MAX, int_compare);
    int vals[] = {3, 9, 1, 7, 5, 11};
    for (int i = 0; i < 6; i++) binary_heap_insert(h, &vals[i]);
    if (*(int*)binary_heap_pop(h) == 11 && *(int*)binary_heap_pop(h) == 9 && *(int*)binary_heap_pop(h) == 7) pass++;
    binary_heap_free(h);

    BloomFilter *bf = bloom_filter_new(1024, string_hash, 3);
    bloom_filter_insert(bf, "token_a");
    bloom_filter_insert(bf, "token_b");
    if (bloom_filter_query(bf, "token_a") && bloom_filter_query(bf, "token_b")) pass++;
    bloom_filter_free(bf);
    printf("{\\"passed_tests\\": %d, \\"total_tests\\": %d}\\n", pass, total);
    return pass == total ? 0 : 1;
}
""",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # =========================================================================
    # C++ (2 repos: 1 train, 1 eval -> 3 train + 2 eval = 5 tasks)
    # =========================================================================
    # 31. zrax/pycdc (3 train tasks: 2 single + 1 two-file)
    {
        "id": "wave41-cpp-pycdc-t01",
        "repo_id": "cpp_pycdc",
        "problem_statement": (
            "In `zrax/pycdc` (Python bytecode decompiler in C++), `FastStack::top(int i)` "
            "computes the wrong stack offset (`m_ptr - i` instead of `m_ptr + 1 - i`), causing "
            "`top(1)` to return the second-from-top element instead of the top element. Locate "
            "and fix `FastStack::top`."
        ),
        "mutations": [
            {
                "file": "FastStack.h",
                "clean": (
                    "    PycRef<ASTNode> top(int i = 1) const\n"
                    "    {\n"
                    "        if (i > 0) {\n"
                    "            int idx = m_ptr + 1 - i;"
                ),
                "buggy": (
                    "    PycRef<ASTNode> top(int i = 1) const\n"
                    "    {\n"
                    "        if (i > 0) {\n"
                    "            int idx = m_ptr - i;"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include "FastStack.h"
int main() {
    int pass = 0, total = 3;
    FastStack st(4);
    if (st.empty()) { pass++; std::cout << "PASS empty\\n"; } else { std::cout << "FAIL empty\\n"; }

    PycRef<ASTNode> n1 = new ASTNode(ASTNode::NODE_LOCALS);
    PycRef<ASTNode> n2 = new ASTNode(ASTNode::NODE_OBJECT);
    st.push(n1);
    st.push(n2);
    if (st.top(1) == n2) { pass++; std::cout << "PASS top1\\n"; } else { std::cout << "FAIL top1\\n"; }
    if (st.top(2) == n1) { pass++; std::cout << "PASS top2\\n"; } else { std::cout << "FAIL top2\\n"; }

    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include "FastStack.h"
int main() {
    int pass = 0, total = 2;
    FastStack st(2);
    PycRef<ASTNode> a = new ASTNode(ASTNode::NODE_LOCALS);
    PycRef<ASTNode> b = new ASTNode(ASTNode::NODE_LOCALS);
    PycRef<ASTNode> c = new ASTNode(ASTNode::NODE_LOCALS);
    st.push(a); st.push(b); st.push(c);
    if (st.top(1) == c && st.top(2) == b && st.top(3) == a) pass++;
    st.pop();
    if (st.top(1) == b && !st.empty()) pass++;
    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-cpp-pycdc-t02",
        "repo_id": "cpp_pycdc",
        "problem_statement": (
            "In `zrax/pycdc`, `ASTBinary::from_opcode` maps `BINARY_DIVIDE` and "
            "`BINARY_FLOOR_DIVIDE` to the wrong binary operator enum values, causing `/` and `//` "
            "to decompile backwards. Locate and fix `ASTBinary::from_opcode`."
        ),
        "mutations": [
            {
                "file": "ASTNode.cpp",
                "clean": (
                    "    case Pyc::BINARY_DIVIDE:\n"
                    "        return BIN_DIVIDE;\n"
                    "    case Pyc::BINARY_FLOOR_DIVIDE:\n"
                    "        return BIN_FLOOR_DIVIDE;"
                ),
                "buggy": (
                    "    case Pyc::BINARY_DIVIDE:\n"
                    "        return BIN_FLOOR_DIVIDE;\n"
                    "    case Pyc::BINARY_FLOOR_DIVIDE:\n"
                    "        return BIN_DIVIDE;"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstring>
#include "ASTNode.h"
#include "bytecode.h"
int main() {
    int pass = 0, total = 3;
    if (ASTBinary::from_opcode(Pyc::BINARY_ADD) == ASTBinary::BIN_ADD) { pass++; std::cout << "PASS add\\n"; }
    else { std::cout << "FAIL add\\n"; }

    auto d1 = ASTBinary::from_opcode(Pyc::BINARY_DIVIDE);
    if (d1 == ASTBinary::BIN_DIVIDE) { pass++; std::cout << "PASS divide\\n"; }
    else { std::cout << "FAIL divide: got " << d1 << "\\n"; }

    auto d2 = ASTBinary::from_opcode(Pyc::BINARY_FLOOR_DIVIDE);
    if (d2 == ASTBinary::BIN_FLOOR_DIVIDE) { pass++; std::cout << "PASS floor_divide\\n"; }
    else { std::cout << "FAIL floor_divide: got " << d2 << "\\n"; }

    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstring>
#include "ASTNode.h"
#include "bytecode.h"
int main() {
    int pass = 0, total = 2;
    ASTBinary b1(new ASTNode(ASTNode::NODE_LOCALS), new ASTNode(ASTNode::NODE_LOCALS), ASTBinary::from_opcode(Pyc::BINARY_DIVIDE));
    ASTBinary b2(new ASTNode(ASTNode::NODE_LOCALS), new ASTNode(ASTNode::NODE_LOCALS), ASTBinary::from_opcode(Pyc::BINARY_FLOOR_DIVIDE));
    if (std::strcmp(b1.op_str(), " / ") == 0) pass++;
    if (std::strcmp(b2.op_str(), " // ") == 0) pass++;
    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-cpp-pycdc-t03",
        "repo_id": "cpp_pycdc",
        "problem_statement": (
            "Coordinated two-file defect in `zrax/pycdc`: `FastStack::empty()` checks `m_ptr == 0` "
            "instead of `m_ptr == -1` (treating a 1-element stack as empty!), AND "
            "`ASTUnary::op_str()` in `ASTNode.cpp` swaps `'~'` and `'not '`. Fix both files."
        ),
        "mutations": [
            {
                "file": "FastStack.h",
                "clean": (
                    "    bool empty() const\n"
                    "    {\n"
                    "        return m_ptr == -1;\n"
                    "    }"
                ),
                "buggy": (
                    "    bool empty() const\n"
                    "    {\n"
                    "        return m_ptr == 0;\n"
                    "    }"
                ),
            },
            {
                "file": "ASTNode.cpp",
                "clean": (
                    "const char* ASTUnary::op_str() const\n"
                    "{\n"
                    "    static const char* s_op_strings[] = {\n"
                    "        \"+\", \"-\", \"~\", \"not \"\n"
                    "    };"
                ),
                "buggy": (
                    "const char* ASTUnary::op_str() const\n"
                    "{\n"
                    "    static const char* s_op_strings[] = {\n"
                    "        \"+\", \"-\", \"not \", \"~\"\n"
                    "    };"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstring>
#include "FastStack.h"
int main() {
    int pass = 0, total = 3;
    ASTUnary uNeg(new ASTNode(ASTNode::NODE_LOCALS), ASTUnary::UN_NEGATIVE);
    if (std::strcmp(uNeg.op_str(), "-") == 0) { pass++; std::cout << "PASS unary_neg\\n"; } else { std::cout << "FAIL unary_neg\\n"; }

    FastStack st(4);
    bool init_empty = st.empty();
    st.push(new ASTNode(ASTNode::NODE_LOCALS));
    bool one_not_empty = !st.empty();
    st.pop();
    bool back_empty = st.empty();
    if (init_empty && one_not_empty && back_empty) { pass++; std::cout << "PASS faststack_empty\\n"; }
    else { std::cout << "FAIL faststack_empty: " << init_empty << " " << one_not_empty << " " << back_empty << "\\n"; }

    ASTUnary uInv(new ASTNode(ASTNode::NODE_LOCALS), ASTUnary::UN_INVERT);
    ASTUnary uNot(new ASTNode(ASTNode::NODE_LOCALS), ASTUnary::UN_NOT);
    if (std::strcmp(uInv.op_str(), "~") == 0 && std::strcmp(uNot.op_str(), "not ") == 0) { pass++; std::cout << "PASS unary_ops\\n"; }
    else { std::cout << "FAIL unary_ops: inv='" << uInv.op_str() << "' not='" << uNot.op_str() << "'\\n"; }

    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["g++", "-std=c++17", "-I.", "ASTNode.cpp", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstring>
#include "FastStack.h"
int main() {
    int pass = 0, total = 2;
    FastStack st(1);
    if (st.empty()) {
        st.push(new ASTNode(ASTNode::NODE_LOCALS));
        if (!st.empty()) pass++;
    }
    ASTUnary uNot(new ASTNode(ASTNode::NODE_LOCALS), ASTUnary::UN_NOT);
    if (std::strcmp(uNot.op_str(), "not ") == 0) pass++;
    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },

    # 32. felixguendling/cista (EVAL: 2 tasks: 1 single + 1 two-file)
    {
        "id": "wave41-cpp-cista-t01",
        "repo_id": "cpp_cista",
        "problem_statement": (
            "In `felixguendling/cista`, `next_power_of_two` in `include/cista/next_power_of_2.h` "
            "returns the wrong value for exact powers of two because it omits the initial `--n` "
            "step. Locate and fix `next_power_of_two`."
        ),
        "mutations": [
            {
                "file": "include/cista/next_power_of_2.h",
                "clean": (
                    "constexpr TemplateSizeType next_power_of_two(TemplateSizeType n) noexcept {\n"
                    "  --n;\n"
                    "  n |= n >> 1U;"
                ),
                "buggy": (
                    "constexpr TemplateSizeType next_power_of_two(TemplateSizeType n) noexcept {\n"
                    "  n |= n >> 1U;"
                ),
            }
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["g++", "-std=c++17", "-Iinclude", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstdint>
#include "cista/next_power_of_2.h"
int main() {
    int pass = 0, total = 3;
    if (cista::next_power_of_two<uint32_t>(5) == 8 && cista::next_power_of_two<uint32_t>(17) == 32) { pass++; std::cout << "PASS non_pow2\\n"; }
    else { std::cout << "FAIL non_pow2\\n"; }

    if (cista::next_power_of_two<uint32_t>(8) == 8 && cista::next_power_of_two<uint32_t>(16) == 16) { pass++; std::cout << "PASS exact_pow2\\n"; }
    else { std::cout << "FAIL exact_pow2: got " << cista::next_power_of_two<uint32_t>(8) << "\\n"; }

    if (cista::next_power_of_two<uint64_t>(1024) == 1024 && cista::next_power_of_two<uint32_t>(1) == 1) { pass++; std::cout << "PASS pow2_bounds\\n"; }
    else { std::cout << "FAIL pow2_bounds: got " << cista::next_power_of_two<uint64_t>(1024) << "\\n"; }

    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["g++", "-std=c++17", "-Iinclude", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstdint>
#include "cista/next_power_of_2.h"
int main() {
    int pass = 0, total = 2;
    if (cista::next_power_of_two<uint32_t>(2) == 2 && cista::next_power_of_two<uint32_t>(64) == 64 && cista::next_power_of_two<uint32_t>(65) == 128) pass++;
    if (cista::next_power_of_two<uint64_t>(4096) == 4096 && cista::next_power_of_two<uint64_t>(4097) == 8192) pass++;
    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
    {
        "id": "wave41-cpp-cista-t02",
        "repo_id": "cpp_cista",
        "problem_statement": (
            "Coordinated two-file defect in `felixguendling/cista`: `trailing_zeros(0)` in "
            "`include/cista/bit_counting.h` returns `0` instead of the bit-width (32/64), AND "
            "FNV-1a `hash_combine` in `include/cista/hash.h` multiplies before XORing instead of "
            "XORing before multiplying (breaking standard FNV-1a hashes). Fix both headers."
        ),
        "mutations": [
            {
                "file": "include/cista/bit_counting.h",
                "clean": (
                    "template <typename T>\n"
                    "constexpr unsigned trailing_zeros(T t) noexcept {\n"
                    "  static_assert(sizeof(T) == 8U || sizeof(T) == 4U, \"not supported\");\n\n"
                    "  if (t == 0U) {\n"
                    "    return sizeof(T) == 8U ? 64U : 32U;\n"
                    "  }"
                ),
                "buggy": (
                    "template <typename T>\n"
                    "constexpr unsigned trailing_zeros(T t) noexcept {\n"
                    "  static_assert(sizeof(T) == 8U || sizeof(T) == 4U, \"not supported\");\n\n"
                    "  if (t == 0U) {\n"
                    "    return 0U;\n"
                    "  }"
                ),
            },
            {
                "file": "include/cista/hash.h",
                "clean": (
                    "  auto fnv = [&](auto arg) noexcept {\n"
                    "    h = (h ^ static_cast<hash_t>(arg)) * fnv_prime;\n"
                    "  };"
                ),
                "buggy": (
                    "  auto fnv = [&](auto arg) noexcept {\n"
                    "    h = (h * fnv_prime) ^ static_cast<hash_t>(arg);\n"
                    "  };"
                ),
            },
        ],
        "public_files": {
            "tests/run_wave41_pub.py": _c_runner_py(
                ["g++", "-std=c++17", "-Iinclude", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstdint>
#include "cista/bit_counting.h"
#include "cista/hash.h"
int main() {
    int pass = 0, total = 3;
    if (cista::trailing_zeros<uint32_t>(8U) == 3U && cista::trailing_zeros<uint64_t>(16ULL) == 4U) { pass++; std::cout << "PASS nonzero_tz\\n"; }
    else { std::cout << "FAIL nonzero_tz\\n"; }

    if (cista::trailing_zeros<uint32_t>(0U) == 32U && cista::trailing_zeros<uint64_t>(0ULL) == 64U) { pass++; std::cout << "PASS zero_tz\\n"; }
    else { std::cout << "FAIL zero_tz: " << cista::trailing_zeros<uint32_t>(0U) << "\\n"; }

    /* Standard 64-bit FNV-1a("foobar") == 0x85944171f73967e8ULL */
    auto h = cista::hash("foobar");
    if (h == 0x85944171f73967e8ULL) { pass++; std::cout << "PASS fnv1a_foobar\\n"; }
    else { std::cout << "FAIL fnv1a_foobar: got 0x" << std::hex << h << std::dec << "\\n"; }

    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "hidden_files": {
            "tests/run_wave41_hid.py": _c_runner_py(
                ["g++", "-std=c++17", "-Iinclude", "{TEST}", "-o", "{TD}/harness_bin"],
                """
#include <iostream>
#include <cstdint>
#include "cista/bit_counting.h"
#include "cista/hash.h"
int main() {
    int pass = 0, total = 2;
    if (cista::trailing_zeros<uint64_t>(0ULL) == 64U && cista::trailing_zeros<uint32_t>(0U) == 32U) pass++;
    /* Standard 64-bit FNV-1a("a") == 0xaf63dc4c8601ec8cULL */
    if (cista::hash("a") == 0xaf63dc4c8601ec8cULL && cista::hash("") == 0xcbf29ce484222325ULL) pass++;
    std::cout << "{\\"passed_tests\\": " << pass << ", \\"total_tests\\": " << total << "}\\n";
    return pass == total ? 0 : 1;
}
""",
                ext=".cpp",
            )
        },
        "public_test_cmd": "python3 tests/run_wave41_pub.py",
        "hidden_test_cmd": "python3 tests/run_wave41_hid.py",
    },
]
