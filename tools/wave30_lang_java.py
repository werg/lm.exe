#!/usr/bin/env python3
"""Wave 30 Java Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new Apache-2.0/MIT pure-JDK multi-file Java repositories:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. davidmoten/geo               (GeoHash, Base32, LatLong, Direction, Coverage)
    2. apache/commons-text          (diff package: Myers StringsComparator, EditScript, ReplacementsFinder)
    3. apache/commons-collections   (properties package: OrderedProperties, SortedProperties)
    4. jgrapht/jgrapht              (2D geometry: Box2D, Point2D, Boxes, Pair)
    5. michaelliao/jsonstream       (CharReader, Token, format validators: IPv4/Email/Hex/Alpha/Numeric/etc.)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. apache/commons-io            (real filesystem FileComparators: Directory/Default/Reverse/Composite)
    7. HdrHistogram/HdrHistogram    (ZigZagEncoding LEB128 varint + Base64Helper)
    8. RoaringBitmap/RoaringBitmap  (bsi WritableUtils VLong/VInt binary codec + Pair)
    9. univocity/univocity-parsers  (BeanHelper + PropertyWrapper reflection introspection)
   10. apache/commons-lang          (Fraction exact rational arithmetic + MutableInt)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave30_common import (  # noqa: E402
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
)


def _load_java_files(repo: str, rel_files: list[str]) -> dict[str, str]:
    ws: dict[str, str] = {}
    for rf in rel_files:
        idx = rf.find("src/main/java/")
        target = "src/" + rf[idx + len("src/main/java/"):] if idx >= 0 else "src/" + Path(rf).name
        ws[target] = read_repo_file("java", repo, rf)
    return ws


# ---------------------------------------------------------------------------
# 1. davidmoten/geo (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_geo(split: str) -> list[dict[str, Any]]:
    repo = "davidmoten/geo"
    oss_files = [
        "geo/src/main/java/com/github/davidmoten/geo/Base32.java",
        "geo/src/main/java/com/github/davidmoten/geo/Coverage.java",
        "geo/src/main/java/com/github/davidmoten/geo/CoverageLongs.java",
        "geo/src/main/java/com/github/davidmoten/geo/Direction.java",
        "geo/src/main/java/com/github/davidmoten/geo/GeoHash.java",
        "geo/src/main/java/com/github/davidmoten/geo/LatLong.java",
        "geo/src/main/java/com/github/davidmoten/geo/Parity.java",
        "geo/src/main/java/com/github/davidmoten/geo/util/Preconditions.java",
    ]
    base_ws = _load_java_files(repo, oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "encode_and_neighbors",
            "Read lat/lon coordinates from data/coords.txt, compute 6-char GeoHashes and their NORTH/EAST/SOUTH/WEST adjacent hashes.",
            "37.7749,-122.4194\n51.5074,-0.1278\n35.6762,139.6503\n",
            '''import com.github.davidmoten.geo.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/coords.txt"));
        List<String> hashes = new ArrayList<>();
        List<String> norths = new ArrayList<>();
        List<String> easts = new ArrayList<>();
        for (String ln : lines) {
            if (ln.isBlank()) continue;
            String[] p = ln.trim().split(",");
            String h = GeoHash.encodeHash(Double.parseDouble(p[0]), Double.parseDouble(p[1]), 6);
            hashes.add(h);
            norths.add(GeoHash.top(h));
            easts.add(GeoHash.right(h));
        }
        StringBuilder sb = new StringBuilder();
        sb.append("{\\"exit_code\\":0,\\"hashes\\":");
        sb.append(jsonStrList(hashes));
        sb.append(",\\"norths\\":");
        sb.append(jsonStrList(norths));
        sb.append(",\\"easts\\":");
        sb.append(jsonStrList(easts));
        sb.append("}");
        System.out.println(sb);
    }
    static String jsonStrList(List<String> xs) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < xs.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(xs.get(i)).append("\\"");
        }
        return sb.append("]").toString();
    }
}
''',
            'JSON object with keys: `exit_code` (int), `hashes` (list of 3 strings), `norths` (list of 3 strings), `easts` (list of 3 strings).',
        ),
        (
            "base32_roundtrip",
            "Encode signed/unsigned integers with Base32.encodeBase32 and decode back with Base32.decodeBase32.",
            "0,1,31,32,1024,-42,999999",
            '''import com.github.davidmoten.geo.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String raw = Files.readString(Path.of("data/nums.txt")).trim();
        List<String> enc = new ArrayList<>();
        long sum = 0;
        for (String tok : raw.split(",")) {
            long v = Long.parseLong(tok.trim());
            String s = Base32.encodeBase32(v, 5);
            enc.add(s);
            sum += Base32.decodeBase32(s);
        }
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"encoded\\":[");
        for (int i = 0; i < enc.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(enc.get(i)).append("\\"");
        }
        sb.append("],\\"decoded_sum\\":").append(sum).append("}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `encoded` (list of 7 Base32 strings), `decoded_sum` (int).',
        ),
        (
            "neighbors_8dir",
            "Compute all 8 sorted neighboring GeoHashes around `u4pruyd` and verify `GeoHash.adjacentHash` multi-step walking.",
            "u4pruyd",
            '''import com.github.davidmoten.geo.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String center = Files.readString(Path.of("data/center.txt")).trim();
        List<String> nbrs = new ArrayList<>(GeoHash.neighbours(center));
        Collections.sort(nbrs);
        String walk = GeoHash.adjacentHash(center, Direction.TOP, 2);
        String back = GeoHash.adjacentHash(walk, Direction.BOTTOM, 2);
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"count\\":");
        sb.append(nbrs.size()).append(",\\"sorted_neighbours\\":[");
        for (int i = 0; i < nbrs.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(nbrs.get(i)).append("\\"");
        }
        sb.append("],\\"two_north\\":\\"").append(walk).append("\\",\\"roundtrip_eq\\":").append(back.equals(center)).append("}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `count` (int), `sorted_neighbours` (8 sorted strings), `two_north` (string), `roundtrip_eq` (bool).',
        ),
        (
            "coverage_bbox",
            "Compute GeoHash.coverBoundingBox for a small bounding box at precision 4 and output sorted covering hashes and ratio.",
            "37.8,-122.5,37.7,-122.3",
            '''import com.github.davidmoten.geo.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] p = Files.readString(Path.of("data/bbox.txt")).trim().split(",");
        Coverage cov = GeoHash.coverBoundingBox(
            Double.parseDouble(p[0]), Double.parseDouble(p[1]),
            Double.parseDouble(p[2]), Double.parseDouble(p[3]), 4);
        List<String> hs = new ArrayList<>(cov.getHashes());
        Collections.sort(hs);
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"hash_count\\":");
        sb.append(hs.size()).append(",\\"hashes\\":[");
        for (int i = 0; i < hs.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(hs.get(i)).append("\\"");
        }
        long ratioRounded = Math.round(cov.getRatio() * 1000.0);
        sb.append("],\\"ratio_milli\\":").append(ratioRounded).append("}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `hash_count` (int), `hashes` (sorted list of strings), `ratio_milli` (int, rounded `ratio * 1000`).',
        ),
        (
            "decode_and_dimensions",
            "Decode GeoHashes from data/hashes.txt into rounded LatLong coordinates and query hashWidth/Height degrees.",
            "ezs42\n9q8yy\nu33dc\n",
            '''import com.github.davidmoten.geo.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/hashes.txt"));
        List<Long> lats = new ArrayList<>();
        List<Long> lons = new ArrayList<>();
        for (String h : lines) {
            if (h.isBlank()) continue;
            LatLong ll = GeoHash.decodeHash(h.trim());
            lats.add(Math.round(ll.getLat() * 1000.0));
            lons.add(Math.round(ll.getLon() * 1000.0));
        }
        long hDeg = Math.round(GeoHash.heightDegrees(5) * 100000.0);
        long wDeg = Math.round(GeoHash.widthDegrees(5) * 100000.0);
        System.out.println("{\\"exit_code\\":0,\\"lat_milli\\":" + lats + ",\\"lon_milli\\":" + lons + ",\\"h5_e5\\":" + hDeg + ",\\"w5_e5\\":" + wDeg + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `lat_milli` (list of 3 ints), `lon_milli` (list of 3 ints), `h5_e5` (int), `w5_e5` (int).',
        ),
    ]

    data_names = ["data/coords.txt", "data/nums.txt", "data/center.txt", "data/bbox.txt", "data/hashes.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_names[idx - 1]] = data_txt
        ws["src/Main.java"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-java-exec-geo-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"java_main": "Main"},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "base32_pad_length",
            "src/com/github/davidmoten/geo/Base32.java",
            "int count = length - s.length();",
            "int count = length - s.length() - 1;",
            "Base32.padLeftWithZerosToLength computed `length - s.length() - 1`, emitting strings one zero too short.",
            '''import com.github.davidmoten.geo.Base32;
public class Main {
    public static void main(String[] args) {
        String got = Base32.encodeBase32(31, 5);
        if (!"0000z".equals(got)) {
            System.out.println("FAIL: got " + got + " want 0000z");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "base32_negative_sign",
            "src/com/github/davidmoten/geo/Base32.java",
            'if (negative)\n            return "-" + result;',
            'if (!negative)\n            return "-" + result;',
            "Base32.encodeBase32 inverted `negative`, prefixing `-` to positive numbers instead of negative ones.",
            '''import com.github.davidmoten.geo.Base32;
public class Main {
    public static void main(String[] args) {
        String pos = Base32.encodeBase32(32, 3);
        String neg = Base32.encodeBase32(-32, 3);
        if (!"010".equals(pos) || !"-010".equals(neg)) {
            System.out.println("FAIL: pos=" + pos + " neg=" + neg);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "adjacent_parity_swap",
            "src/com/github/davidmoten/geo/GeoHash.java",
            "Parity parity = (source.length() % 2 == 0) ? Parity.EVEN : Parity.ODD;",
            "Parity parity = (source.length() % 2 == 0) ? Parity.ODD : Parity.EVEN;",
            "GeoHash.adjacentHash swapped Parity.EVEN and Parity.ODD, returning wrong neighbors.",
            '''import com.github.davidmoten.geo.GeoHash;
public class Main {
    public static void main(String[] args) {
        String got = GeoHash.top("9q8yyk");
        if (!"9q8yym".equals(got)) {
            System.out.println("FAIL: top(9q8yyk) got " + got + " want 9q8yym");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "latlong_add_sign",
            "src/com/github/davidmoten/geo/LatLong.java",
            "return new LatLong(lat + deltaLat, lon + deltaLon);",
            "return new LatLong(lat + deltaLat, lon - deltaLon);",
            "LatLong.add subtracted `deltaLon` instead of adding it.",
            '''import com.github.davidmoten.geo.LatLong;
public class Main {
    public static void main(String[] args) {
        LatLong p = new LatLong(10.0, 20.0).add(1.5, 2.5);
        if (Math.abs(p.getLat() - 11.5) > 1e-9 || Math.abs(p.getLon() - 22.5) > 1e-9) {
            System.out.println("FAIL: got " + p);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "preconditions_check",
            "src/com/github/davidmoten/geo/util/Preconditions.java",
            "if (!expression) {\n            throw new IllegalArgumentException(String.valueOf(errorMessage));\n        }",
            "if (expression) {\n            throw new IllegalArgumentException(String.valueOf(errorMessage));\n        }",
            "Preconditions.checkArgument inverted `!expression` to `expression`, throwing on valid inputs.",
            '''import com.github.davidmoten.geo.GeoHash;
public class Main {
    public static void main(String[] args) {
        String h = GeoHash.encodeHash(37.7749, -122.4194, 5);
        if (!"9q8yy".equals(h)) {
            System.out.println("FAIL: got " + h);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/Main.java"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-java-bugfix-geo-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/Main.java"],
                run_config={"java_main": "Main"},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. apache/commons-text diff (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_text_diff(split: str) -> list[dict[str, Any]]:
    repo = "apache/commons-text"
    oss_files = [
        f"src/main/java/org/apache/commons/text/diff/{n}"
        for n in [
            "CommandVisitor.java", "DeleteCommand.java", "EditCommand.java",
            "EditScript.java", "InsertCommand.java", "KeepCommand.java",
            "ReplacementsFinder.java", "ReplacementsHandler.java", "StringsComparator.java",
        ]
    ]
    base_ws = _load_java_files(repo, oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "lcs_and_mods",
            "Compute Myers EditScript LCS length, modifications, and visitor operation trace between strings in data/pair.txt.",
            "kitten\nsitting\n",
            '''import org.apache.commons.text.diff.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/pair.txt"));
        EditScript<Character> script = new StringsComparator(lines.get(0), lines.get(1)).getScript();
        StringBuilder ops = new StringBuilder();
        script.visit(new CommandVisitor<Character>() {
            public void visitInsertCommand(Character c) { ops.append('+').append(c); }
            public void visitKeepCommand(Character c) { ops.append('=').append(c); }
            public void visitDeleteCommand(Character c) { ops.append('-').append(c); }
        });
        System.out.println("{\\"exit_code\\":0,\\"lcs\\":" + script.getLCSLength()
            + ",\\"modifications\\":" + script.getModifications()
            + ",\\"ops\\":\\"" + ops + "\\"}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `lcs` (int), `modifications` (int), `ops` (string of `=c`, `+c`, `-c` commands).',
        ),
        (
            "reconstruct_target",
            "Apply EditScript via CommandVisitor to reconstruct the target string and verify parity with expected output.",
            "algorithm\naltruistic\n",
            '''import org.apache.commons.text.diff.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/pair.txt"));
        String left = lines.get(0), right = lines.get(1);
        EditScript<Character> script = new StringsComparator(left, right).getScript();
        StringBuilder rebuilt = new StringBuilder();
        int[] counts = new int[3]; // keep, ins, del
        script.visit(new CommandVisitor<Character>() {
            public void visitKeepCommand(Character c) { rebuilt.append(c); counts[0]++; }
            public void visitInsertCommand(Character c) { rebuilt.append(c); counts[1]++; }
            public void visitDeleteCommand(Character c) { counts[2]++; }
        });
        System.out.println("{\\"exit_code\\":0,\\"rebuilt\\":\\"" + rebuilt
            + "\\",\\"matches_right\\":" + rebuilt.toString().equals(right)
            + ",\\"keeps\\":" + counts[0] + ",\\"inserts\\":" + counts[1] + ",\\"deletes\\":" + counts[2] + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `rebuilt` (string), `matches_right` (bool), `keeps` (int), `inserts` (int), `deletes` (int).',
        ),
        (
            "replacements_finder",
            "Use ReplacementsFinder with pending window 1 to group contiguous edit hunks between two code identifiers.",
            "parse_json_v1_fast\nparse_yaml_v2_fast\n",
            '''import org.apache.commons.text.diff.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/pair.txt"));
        EditScript<Character> script = new StringsComparator(lines.get(0), lines.get(1)).getScript();
        List<String> hunks = new ArrayList<>();
        ReplacementsFinder<Character> finder = new ReplacementsFinder<>((skipped, from, to) -> {
            StringBuilder fs = new StringBuilder(), ts = new StringBuilder();
            for (char c : from) fs.append(c);
            for (char c : to) ts.append(c);
            hunks.add(skipped + ":" + fs + "->" + ts);
        });
        script.visit(finder);
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"hunk_count\\":" + hunks.size() + ",\\"hunks\\":[");
        for (int i = 0; i < hunks.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(hunks.get(i)).append("\\"");
        }
        sb.append("],\\"lcs\\":" + script.getLCSLength() + "}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `hunk_count` (int), `hunks` (list of `"skipped:from->to"` strings), `lcs` (int).',
        ),
        (
            "batch_diff_metrics",
            "Run StringsComparator across 4 string pairs in data/batch.txt (including empty and identical pairs) and collect LCS and modification counts.",
            "abc,abc\nabc,\n,xyz\nabcdef,azced\n",
            '''import org.apache.commons.text.diff.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/batch.txt"));
        List<Integer> lcs = new ArrayList<>();
        List<Integer> mods = new ArrayList<>();
        for (String ln : lines) {
            if (ln.isEmpty()) continue;
            String[] p = ln.split(",", -1);
            EditScript<Character> sc = new StringsComparator(p[0], p[1]).getScript();
            lcs.add(sc.getLCSLength());
            mods.add(sc.getModifications());
        }
        System.out.println("{\\"exit_code\\":0,\\"lcs\\":" + lcs + ",\\"modifications\\":" + mods + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `lcs` (list of 4 ints), `modifications` (list of 4 ints).',
        ),
        (
            "symmetry_check",
            "Compare forward (A->B) and reverse (B->A) Myers edit scripts and verify LCS symmetry and insert/delete inversion.",
            "monotonic_stack\nmonotone_queue\n",
            '''import org.apache.commons.text.diff.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/pair.txt"));
        EditScript<Character> fwd = new StringsComparator(lines.get(0), lines.get(1)).getScript();
        EditScript<Character> rev = new StringsComparator(lines.get(1), lines.get(0)).getScript();
        int[] f = new int[2], r = new int[2];
        fwd.visit(new CommandVisitor<Character>() {
            public void visitKeepCommand(Character c) {}
            public void visitInsertCommand(Character c) { f[0]++; }
            public void visitDeleteCommand(Character c) { f[1]++; }
        });
        rev.visit(new CommandVisitor<Character>() {
            public void visitKeepCommand(Character c) {}
            public void visitInsertCommand(Character c) { r[0]++; }
            public void visitDeleteCommand(Character c) { r[1]++; }
        });
        System.out.println("{\\"exit_code\\":0,\\"fwd_lcs\\":" + fwd.getLCSLength()
            + ",\\"rev_lcs\\":" + rev.getLCSLength()
            + ",\\"fwd_ins\\":" + f[0] + ",\\"fwd_del\\":" + f[1]
            + ",\\"swapped_exact\\":" + (f[0] == r[1] && f[1] == r[0]) + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `fwd_lcs` (int), `rev_lcs` (int), `fwd_ins` (int), `fwd_del` (int), `swapped_exact` (bool).',
        ),
    ]

    data_files = ["data/pair.txt", "data/pair.txt", "data/pair.txt", "data/batch.txt", "data/pair.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/Main.java"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-java-exec-textdiff-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"java_main": "Main"},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "editscript_delete_counter",
            "src/org/apache/commons/text/diff/EditScript.java",
            "public void append(final DeleteCommand<T> command) {\n        commands.add(command);\n        ++modifications;\n    }",
            "public void append(final DeleteCommand<T> command) {\n        commands.add(command);\n        ++lcsLength;\n    }",
            "EditScript.append(DeleteCommand) incremented `lcsLength` instead of `modifications`.",
            '''import org.apache.commons.text.diff.*;
public class Main {
    public static void main(String[] args) {
        EditScript<Character> sc = new StringsComparator("abcd", "ab").getScript();
        if (sc.getLCSLength() != 2 || sc.getModifications() != 2) {
            System.out.println("FAIL: lcs=" + sc.getLCSLength() + " mods=" + sc.getModifications());
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "editscript_insert_counter",
            "src/org/apache/commons/text/diff/EditScript.java",
            "public void append(final InsertCommand<T> command) {\n        commands.add(command);\n        ++modifications;\n    }",
            "public void append(final InsertCommand<T> command) {\n        commands.add(command);\n    }",
            "EditScript.append(InsertCommand) forgot to increment `modifications`.",
            '''import org.apache.commons.text.diff.*;
public class Main {
    public static void main(String[] args) {
        EditScript<Character> sc = new StringsComparator("ab", "abxyz").getScript();
        if (sc.getModifications() != 3) {
            System.out.println("FAIL: mods=" + sc.getModifications() + " want 3");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "editscript_keep_counter",
            "src/org/apache/commons/text/diff/EditScript.java",
            "public void append(final KeepCommand<T> command) {\n        commands.add(command);\n        ++lcsLength;\n    }",
            "public void append(final KeepCommand<T> command) {\n        commands.add(command);\n        ++modifications;\n    }",
            "EditScript.append(KeepCommand) incremented `modifications` instead of `lcsLength`.",
            '''import org.apache.commons.text.diff.*;
public class Main {
    public static void main(String[] args) {
        EditScript<Character> sc = new StringsComparator("hello", "hello").getScript();
        if (sc.getLCSLength() != 5 || sc.getModifications() != 0) {
            System.out.println("FAIL: lcs=" + sc.getLCSLength() + " mods=" + sc.getModifications());
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "delete_command_visitor",
            "src/org/apache/commons/text/diff/DeleteCommand.java",
            "visitor.visitDeleteCommand(getObject());",
            "visitor.visitInsertCommand(getObject());",
            "DeleteCommand.accept dispatched to `visitInsertCommand` instead of `visitDeleteCommand`.",
            '''import org.apache.commons.text.diff.*;
public class Main {
    public static void main(String[] args) {
        EditScript<Character> sc = new StringsComparator("xyz", "xz").getScript();
        final int[] dels = {0};
        sc.visit(new CommandVisitor<Character>() {
            public void visitKeepCommand(Character c) {}
            public void visitInsertCommand(Character c) {}
            public void visitDeleteCommand(Character c) { dels[0]++; }
        });
        if (dels[0] != 1) {
            System.out.println("FAIL: dels=" + dels[0] + " want 1");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "replacements_pending_reset",
            "src/org/apache/commons/text/diff/ReplacementsFinder.java",
            "if (pendingDeletions.isEmpty() && pendingInsertions.isEmpty()) {",
            "if (pendingDeletions.isEmpty() || pendingInsertions.isEmpty()) {",
            "ReplacementsFinder used `||` instead of `&&`, dropping pure-insertion or pure-deletion hunks.",
            '''import org.apache.commons.text.diff.*;
import java.util.*;
public class Main {
    public static void main(String[] args) {
        EditScript<Character> sc = new StringsComparator("ab_cd", "abXYZ_cd").getScript();
        List<String> hunks = new ArrayList<>();
        sc.visit(new ReplacementsFinder<>((s, from, to) -> hunks.add(from.size() + "->" + to.size())));
        if (hunks.size() != 1 || !"0->3".equals(hunks.get(0))) {
            System.out.println("FAIL: hunks=" + hunks);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/Main.java"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-java-bugfix-textdiff-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/Main.java"],
                run_config={"java_main": "Main"},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. apache/commons-collections properties (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_props(split: str) -> list[dict[str, Any]]:
    repo = "apache/commons-collections"
    oss_files = [
        f"src/main/java/org/apache/commons/collections4/properties/{n}"
        for n in [
            "AbstractPropertiesFactory.java", "OrderedProperties.java",
            "OrderedPropertiesFactory.java", "PropertiesFactory.java",
            "SortedProperties.java", "SortedPropertiesFactory.java",
        ]
    ]
    base_ws = _load_java_files(repo, oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "ordered_load_and_mutate",
            "Load a .properties file with OrderedPropertiesFactory, overwrite an existing key, remove one, add a new key, and verify insertion order.",
            "zeta=1\nalpha=2\nmid=3\nbeta=4\n",
            '''import org.apache.commons.collections4.properties.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        OrderedProperties props = OrderedPropertiesFactory.INSTANCE.load("data/app.properties");
        props.setProperty("alpha", "20");
        props.remove("mid");
        props.setProperty("omega", "99");
        List<String> keys = new ArrayList<>();
        Enumeration<Object> en = props.keys();
        while (en.hasMoreElements()) keys.add(String.valueOf(en.nextElement()));
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"keys\\":[");
        for (int i = 0; i < keys.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(keys.get(i)).append("\\"");
        }
        sb.append("],\\"alpha\\":\\"").append(props.getProperty("alpha")).append("\\",\\"size\\":").append(props.size()).append("}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `keys` (insertion-ordered list of key strings), `alpha` (string), `size` (int).',
        ),
        (
            "sorted_properties_load",
            "Load unsorted properties with SortedPropertiesFactory and inspect sorted keys and stringPropertyNames.",
            "db.port=5432\napp.name=demo\ncache.ttl=60\napp.env=prod\n",
            '''import org.apache.commons.collections4.properties.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        SortedProperties props = SortedPropertiesFactory.INSTANCE.load("data/svc.properties");
        List<String> keys = new ArrayList<>();
        props.forEach((k, v) -> keys.add(k + "=" + v));
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"entries\\":[");
        for (int i = 0; i < keys.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(keys.get(i)).append("\\"");
        }
        sb.append("],\\"count\\":").append(keys.size()).append("}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `entries` (alphabetically sorted list of `"k=v"` strings), `count` (int).',
        ),
        (
            "ordered_compute_and_merge",
            "Exercise OrderedProperties computeIfAbsent, merge, and remove(k, v) conditional deletion.",
            "k1=a\nk2=b\nk3=c\n",
            '''import org.apache.commons.collections4.properties.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        OrderedProperties props = OrderedPropertiesFactory.INSTANCE.load("data/m.properties");
        props.computeIfAbsent("k4", k -> "d");
        props.merge("k2", "2", (oldV, newV) -> oldV + "+" + newV);
        boolean badRm = props.remove("k1", "wrong");
        boolean okRm = props.remove("k1", "a");
        List<String> out = new ArrayList<>();
        for (Map.Entry<Object, Object> e : props.entrySet()) {
            out.add(e.getKey() + ":" + e.getValue());
        }
        StringBuilder sb = new StringBuilder("{\\"exit_code\\":0,\\"bad_rm\\":" + badRm + ",\\"ok_rm\\":" + okRm + ",\\"entries\\":[");
        for (int i = 0; i < out.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append("\\"").append(out.get(i)).append("\\"");
        }
        sb.append("]}");
        System.out.println(sb);
    }
}
''',
            'JSON object with keys: `exit_code` (int), `bad_rm` (bool), `ok_rm` (bool), `entries` (ordered list of `"k:v"` strings).',
        ),
        (
            "putifabsent_and_clear",
            "Test OrderedProperties putIfAbsent, putAll, clear, and repopulation ordering.",
            "first=1\nsecond=2\n",
            '''import org.apache.commons.collections4.properties.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        OrderedProperties p = OrderedPropertiesFactory.INSTANCE.load("data/init.properties");
        Object prev = p.putIfAbsent("first", "999");
        Object added = p.putIfAbsent("third", "3");
        int beforeClear = p.size();
        p.clear();
        p.setProperty("x", "10");
        p.setProperty("a", "20");
        List<String> keys = new ArrayList<>();
        for (Object k : p.keySet()) keys.add(String.valueOf(k));
        System.out.println("{\\"exit_code\\":0,\\"prev_first\\":\\"" + prev
            + "\\",\\"added_was_null\\":" + (added == null)
            + ",\\"before_clear\\":" + beforeClear
            + ",\\"after_keys\\":[\\"" + String.join("\\",\\"", keys) + "\\"]}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `prev_first` (string), `added_was_null` (bool), `before_clear` (int), `after_keys` (list of 2 strings).',
        ),
        (
            "sorted_store_roundtrip",
            "Load properties into SortedProperties, write them out to data/out.properties, reload, and verify deterministic sorted lines.",
            "c=3\na=1\nb=2\n",
            '''import org.apache.commons.collections4.properties.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        SortedProperties p = SortedPropertiesFactory.INSTANCE.load("data/in.properties");
        p.setProperty("aa", "0");
        try (OutputStream os = Files.newOutputStream(Path.of("data/out.properties"))) {
            p.store(os, "sorted");
        }
        List<String> nonComments = new ArrayList<>();
        for (String ln : Files.readAllLines(Path.of("data/out.properties"))) {
            if (!ln.startsWith("#") && !ln.isBlank()) nonComments.add(ln);
        }
        System.out.println("{\\"exit_code\\":0,\\"stored_lines\\":[\\"" + String.join("\\",\\"", nonComments) + "\\"]}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `stored_lines` (sorted list of `"k=v"` strings written to disk).',
        ),
    ]

    data_files = ["data/app.properties", "data/svc.properties", "data/m.properties", "data/init.properties", "data/in.properties"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/Main.java"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-java-exec-props-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"java_main": "Main"},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "ordered_put_guard",
            "src/org/apache/commons/collections4/properties/OrderedProperties.java",
            "final Object put = super.put(key, value);\n        if (put == null) {\n            orderedKeys.add(key);\n        }",
            "final Object put = super.put(key, value);\n        if (put != null) {\n            orderedKeys.add(key);\n        }",
            "OrderedProperties.put inverted `put == null`, failing to record newly inserted keys in `orderedKeys`.",
            '''import org.apache.commons.collections4.properties.OrderedProperties;
public class Main {
    public static void main(String[] args) {
        OrderedProperties p = new OrderedProperties();
        p.setProperty("z", "1");
        p.setProperty("a", "2");
        if (p.entrySet().size() != 2) {
            System.out.println("FAIL: entrySet size=" + p.entrySet().size() + " want 2");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "ordered_remove_stale_key",
            "src/org/apache/commons/collections4/properties/OrderedProperties.java",
            "final Object remove = super.remove(key);\n        if (remove != null) {\n            orderedKeys.remove(key);\n        }",
            "final Object remove = super.remove(key);\n        if (remove == null) {\n            orderedKeys.remove(key);\n        }",
            "OrderedProperties.remove only removed from `orderedKeys` when `remove == null`, leaving deleted keys behind.",
            '''import org.apache.commons.collections4.properties.OrderedProperties;
public class Main {
    public static void main(String[] args) {
        OrderedProperties p = new OrderedProperties();
        p.setProperty("a", "1");
        p.setProperty("b", "2");
        p.remove("a");
        if (p.entrySet().size() != 1) {
            System.out.println("FAIL: entrySet still has removed key: " + p.entrySet());
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "ordered_clear_keys",
            "src/org/apache/commons/collections4/properties/OrderedProperties.java",
            "public synchronized void clear() {\n        orderedKeys.clear();\n        super.clear();\n    }",
            "public synchronized void clear() {\n        super.clear();\n    }",
            "OrderedProperties.clear cleared the backing map but forgot `orderedKeys.clear()`.",
            '''import org.apache.commons.collections4.properties.OrderedProperties;
public class Main {
    public static void main(String[] args) {
        OrderedProperties p = new OrderedProperties();
        p.setProperty("k1", "v1");
        p.clear();
        if (!p.entrySet().isEmpty()) {
            System.out.println("FAIL: entrySet not empty after clear: " + p.entrySet());
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "sorted_keyset_order",
            "src/org/apache/commons/collections4/properties/SortedProperties.java",
            "return new TreeSet<>(super.keySet());",
            "return new TreeSet<>(Collections.reverseOrder());",
            "SortedProperties.keySet returned an empty reverse-ordered TreeSet instead of copying `super.keySet()`.",
            '''import org.apache.commons.collections4.properties.SortedProperties;
import java.util.*;
public class Main {
    public static void main(String[] args) {
        SortedProperties p = new SortedProperties();
        p.setProperty("c", "3");
        p.setProperty("a", "1");
        p.setProperty("b", "2");
        List<Object> ks = new ArrayList<>(p.keySet());
        if (!Arrays.asList("a", "b", "c").equals(ks)) {
            System.out.println("FAIL: keySet=" + ks);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "ordered_putifabsent",
            "src/org/apache/commons/collections4/properties/OrderedProperties.java",
            "final Object putIfAbsent = super.putIfAbsent(key, value);\n        if (putIfAbsent == null) {\n            orderedKeys.add(key);\n        }",
            "final Object putIfAbsent = super.putIfAbsent(key, value);\n        if (putIfAbsent != null) {\n            orderedKeys.add(key);\n        }",
            "OrderedProperties.putIfAbsent inverted `putIfAbsent == null`, failing to add new keys to `orderedKeys`.",
            '''import org.apache.commons.collections4.properties.OrderedProperties;
public class Main {
    public static void main(String[] args) {
        OrderedProperties p = new OrderedProperties();
        p.putIfAbsent("alpha", "1");
        p.putIfAbsent("beta", "2");
        if (p.entrySet().size() != 2) {
            System.out.println("FAIL: entrySet=" + p.entrySet());
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/Main.java"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-java-bugfix-props-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/Main.java"],
                run_config={"java_main": "Main"},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. jgrapht/jgrapht 2D geometry (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_jgrapht(split: str) -> list[dict[str, Any]]:
    repo = "jgrapht/jgrapht"
    oss_files = [
        "jgrapht-core/src/main/java/org/jgrapht/alg/util/Pair.java",
        "jgrapht-core/src/main/java/org/jgrapht/alg/drawing/model/Box2D.java",
        "jgrapht-core/src/main/java/org/jgrapht/alg/drawing/model/Point2D.java",
        "jgrapht-core/src/main/java/org/jgrapht/alg/drawing/model/Boxes.java",
    ]
    base_ws = _load_java_files(repo, oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "split_xy_and_contains",
            "Split a Box2D along X and Y axes and classify test Point2D points from data/pts.txt against sub-boxes.",
            "0,0,10,20\n2,5\n7,15\n10,20\n11,5\n",
            '''import org.jgrapht.alg.drawing.model.*;
import org.jgrapht.alg.util.Pair;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/pts.txt"));
        String[] b = lines.get(0).split(",");
        Box2D box = Box2D.of(Double.parseDouble(b[0]), Double.parseDouble(b[1]), Double.parseDouble(b[2]), Double.parseDouble(b[3]));
        Pair<Box2D, Box2D> sx = Boxes.splitAlongXAxis(box);
        List<Boolean> inLeft = new ArrayList<>(), inRight = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) continue;
            String[] p = lines.get(i).split(",");
            Point2D pt = Point2D.of(Double.parseDouble(p[0]), Double.parseDouble(p[1]));
            inLeft.add(Boxes.containsPoint(sx.getFirst(), pt));
            inRight.add(Boxes.containsPoint(sx.getSecond(), pt));
        }
        System.out.println("{\\"exit_code\\":0,\\"in_left\\":" + inLeft + ",\\"in_right\\":" + inRight
            + ",\\"left_max_x\\":" + (int) sx.getFirst().getMaxX()
            + ",\\"right_min_x\\":" + (int) sx.getSecond().getMinX() + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `in_left` (list of 4 bools), `in_right` (list of 4 bools), `left_max_x` (int), `right_min_x` (int).',
        ),
        (
            "quadtree_split",
            "Recursively split a Box2D into 4 quadrants (NW, NE, SW, SE) and report each quadrant's bounds and area.",
            "10,20,40,80",
            '''import org.jgrapht.alg.drawing.model.*;
import org.jgrapht.alg.util.Pair;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] b = Files.readString(Path.of("data/box.txt")).trim().split(",");
        Box2D root = Box2D.of(Double.parseDouble(b[0]), Double.parseDouble(b[1]), Double.parseDouble(b[2]), Double.parseDouble(b[3]));
        Pair<Box2D, Box2D> lr = Boxes.splitAlongXAxis(root);
        Pair<Box2D, Box2D> leftHL = Boxes.splitAlongYAxis(lr.getFirst());
        Pair<Box2D, Box2D> rightHL = Boxes.splitAlongYAxis(lr.getSecond());
        Box2D[] qs = {leftHL.getFirst(), leftHL.getSecond(), rightHL.getFirst(), rightHL.getSecond()};
        List<Integer> areas = new ArrayList<>();
        List<String> keys = new ArrayList<>();
        for (Box2D q : qs) {
            areas.add((int) (q.getWidth() * q.getHeight()));
            keys.add((int) q.getMinX() + "," + (int) q.getMinY() + "->" + (int) q.getMaxX() + "," + (int) q.getMaxY());
        }
        System.out.println("{\\"exit_code\\":0,\\"areas\\":" + areas + ",\\"quads\\":[\\"" + String.join("\\",\\"", keys) + "\\"]}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `areas` (list of 4 ints), `quads` (list of 4 `"minX,minY->maxX,maxY"` strings).',
        ),
        (
            "pair_and_equality",
            "Test Pair equality, hash consistency, and Box2D/Point2D boundary containment across negative coordinates.",
            "-10,-20,20,30",
            '''import org.jgrapht.alg.drawing.model.*;
import org.jgrapht.alg.util.Pair;
import java.nio.file.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] b = Files.readString(Path.of("data/neg.txt")).trim().split(",");
        Box2D box = Box2D.of(Double.parseDouble(b[0]), Double.parseDouble(b[1]), Double.parseDouble(b[2]), Double.parseDouble(b[3]));
        Point2D origin = Point2D.of(0.0, 0.0);
        Point2D corner = Point2D.of(box.getMaxX(), box.getMaxY());
        Pair<Point2D, Point2D> p1 = Pair.of(origin, corner);
        Pair<Point2D, Point2D> p2 = Pair.of(Point2D.of(0.0, 0.0), Point2D.of(10.0, 10.0));
        System.out.println("{\\"exit_code\\":0,\\"contains_origin\\":" + Boxes.containsPoint(box, origin)
            + ",\\"contains_corner\\":" + Boxes.containsPoint(box, corner)
            + ",\\"pairs_equal\\":" + p1.equals(p2)
            + ",\\"max_x\\":" + (int) box.getMaxX() + ",\\"max_y\\":" + (int) box.getMaxY() + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `contains_origin` (bool), `contains_corner` (bool), `pairs_equal` (bool), `max_x` (int), `max_y` (int).',
        ),
        (
            "contains_box_hierarchy",
            "Check Boxes.containsBox across nested, overlapping, and disjoint Box2D rectangles loaded from data/boxes.txt.",
            "0,0,100,100\n10,10,50,50\n50,50,60,60\n0,0,100,100\n",
            '''import org.jgrapht.alg.drawing.model.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/boxes.txt"));
        List<Box2D> bs = new ArrayList<>();
        for (String ln : lines) {
            if (ln.isBlank()) continue;
            String[] p = ln.split(",");
            bs.add(Box2D.of(Double.parseDouble(p[0]), Double.parseDouble(p[1]), Double.parseDouble(p[2]), Double.parseDouble(p[3])));
        }
        Box2D outer = bs.get(0);
        List<Boolean> res = new ArrayList<>();
        for (int i = 1; i < bs.size(); i++) {
            Box2D inner = bs.get(i);
            boolean ok = Boxes.containsPoint(outer, Point2D.of(inner.getMinX(), inner.getMinY()))
                && Boxes.containsPoint(outer, Point2D.of(inner.getMaxX(), inner.getMaxY()));
            res.add(ok);
        }
        System.out.println("{\\"exit_code\\":0,\\"contained\\":" + res + ",\\"inner_eq_outer\\":" + outer.equals(bs.get(3)) + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `contained` (list of 3 bools), `inner_eq_outer` (bool).',
        ),
        (
            "point_centroid_filter",
            "Filter points inside a Box2D after splitting along Y axis and compute exact integer sums of kept X and Y coordinates.",
            "0,0,10,10\n2,2\n4,7\n8,8\n1,9\n12,3\n",
            '''import org.jgrapht.alg.drawing.model.*;
import org.jgrapht.alg.util.Pair;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/grid.txt"));
        String[] b = lines.get(0).split(",");
        Box2D box = Box2D.of(Double.parseDouble(b[0]), Double.parseDouble(b[1]), Double.parseDouble(b[2]), Double.parseDouble(b[3]));
        Box2D upper = Boxes.splitAlongYAxis(box).getSecond();
        int sumX = 0, sumY = 0, cnt = 0;
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) continue;
            String[] p = lines.get(i).split(",");
            Point2D pt = Point2D.of(Double.parseDouble(p[0]), Double.parseDouble(p[1]));
            if (Boxes.containsPoint(upper, pt)) {
                sumX += (int) pt.getX();
                sumY += (int) pt.getY();
                cnt++;
            }
        }
        System.out.println("{\\"exit_code\\":0,\\"upper_count\\":" + cnt + ",\\"sum_x\\":" + sumX + ",\\"sum_y\\":" + sumY + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `upper_count` (int), `sum_x` (int), `sum_y` (int).',
        ),
    ]

    data_files = ["data/pts.txt", "data/box.txt", "data/neg.txt", "data/boxes.txt", "data/grid.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["src/Main.java"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-java-exec-jgrapht-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"java_main": "Main"},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "box2d_max_x",
            "src/org/jgrapht/alg/drawing/model/Box2D.java",
            "return coordinates[0] + sides[0];",
            "return coordinates[0] + sides[1];",
            "Box2D.getMaxX added `sides[1]` (height) instead of `sides[0]` (width).",
            '''import org.jgrapht.alg.drawing.model.Box2D;
public class Main {
    public static void main(String[] args) {
        Box2D b = Box2D.of(5.0, 10.0, 20.0, 50.0);
        if (Math.abs(b.getMaxX() - 25.0) > 1e-9) {
            System.out.println("FAIL: getMaxX=" + b.getMaxX() + " want 25.0");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "box2d_max_y",
            "src/org/jgrapht/alg/drawing/model/Box2D.java",
            "return coordinates[1] + sides[1];",
            "return coordinates[1] + sides[0];",
            "Box2D.getMaxY added `sides[0]` (width) instead of `sides[1]` (height).",
            '''import org.jgrapht.alg.drawing.model.Box2D;
public class Main {
    public static void main(String[] args) {
        Box2D b = Box2D.of(5.0, 10.0, 20.0, 50.0);
        if (Math.abs(b.getMaxY() - 60.0) > 1e-9) {
            System.out.println("FAIL: getMaxY=" + b.getMaxY() + " want 60.0");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "boxes_contains_x_bound",
            "src/org/jgrapht/alg/drawing/model/Boxes.java",
            "if (p.getX() < box.getMinX()) {\n            return false;\n        }",
            "if (p.getX() <= box.getMinX()) {\n            return false;\n        }",
            "Boxes.containsPoint used `<=` instead of `<` for `minX`, excluding points on the left boundary.",
            '''import org.jgrapht.alg.drawing.model.*;
public class Main {
    public static void main(String[] args) {
        Box2D b = Box2D.of(0.0, 0.0, 10.0, 10.0);
        if (!Boxes.containsPoint(b, Point2D.of(0.0, 5.0))) {
            System.out.println("FAIL: boundary point (0,5) must be contained");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "boxes_split_x_width",
            "src/org/jgrapht/alg/drawing/model/Boxes.java",
            "double newWidth = box.getWidth() / 2d;",
            "double newWidth = box.getWidth();",
            "Boxes.splitAlongXAxis forgot to halve `box.getWidth()` when computing `newWidth`.",
            '''import org.jgrapht.alg.drawing.model.*;
import org.jgrapht.alg.util.Pair;
public class Main {
    public static void main(String[] args) {
        Pair<Box2D, Box2D> p = Boxes.splitAlongXAxis(Box2D.of(0, 0, 10, 4));
        if (Math.abs(p.getFirst().getWidth() - 5.0) > 1e-9 || Math.abs(p.getSecond().getMinX() - 5.0) > 1e-9) {
            System.out.println("FAIL: split=" + p);
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
        (
            "pair_equals_second",
            "src/org/jgrapht/alg/util/Pair.java",
            "return Objects.equals(first, other.first) && Objects.equals(second, other.second);",
            "return Objects.equals(first, other.first) || Objects.equals(second, other.second);",
            "Pair.equals used `||` instead of `&&`, treating pairs with only one matching element as equal.",
            '''import org.jgrapht.alg.util.Pair;
public class Main {
    public static void main(String[] args) {
        Pair<String, Integer> a = Pair.of("k", 1);
        Pair<String, Integer> b = Pair.of("k", 2);
        if (a.equals(b)) {
            System.out.println("FAIL: (k,1) should not equal (k,2)");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["src/Main.java"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-java-bugfix-jgrapht-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["src/Main.java"],
                run_config={"java_main": "Main"},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. michaelliao/jsonstream (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_jsonstream(split: str) -> list[dict[str, Any]]:
    repo = "michaelliao/jsonstream"
    oss_files = [
        "src/main/java/com/itranswarp/jsonstream/CharReader.java",
        "src/main/java/com/itranswarp/jsonstream/JsonException.java",
        "src/main/java/com/itranswarp/jsonstream/JsonParseException.java",
        "src/main/java/com/itranswarp/jsonstream/Token.java",
        "src/main/java/com/itranswarp/jsonstream/format/StringFormat.java",
        "src/main/java/com/itranswarp/jsonstream/format/Alpha.java",
        "src/main/java/com/itranswarp/jsonstream/format/Email.java",
        "src/main/java/com/itranswarp/jsonstream/format/Hex.java",
        "src/main/java/com/itranswarp/jsonstream/format/IPv4.java",
        "src/main/java/com/itranswarp/jsonstream/format/LowerCase.java",
        "src/main/java/com/itranswarp/jsonstream/format/NonBlank.java",
        "src/main/java/com/itranswarp/jsonstream/format/Numeric.java",
        "src/main/java/com/itranswarp/jsonstream/format/UpperCase.java",
    ]
    base_ws = _load_java_files(repo, oss_files)
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "ipv4_and_hex_validation",
            "Validate IPv4 addresses and hexadecimal tokens loaded from data/net.txt using IPv4 and Hex StringFormat validators.",
            "192.168.1.1,256.0.0.1,10.0.0.255,1.2.3\ndeadBEEF,0x12,1234abcd,g123\n",
            '''import com.itranswarp.jsonstream.format.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        List<String> lines = Files.readAllLines(Path.of("data/net.txt"));
        IPv4 ipv4 = new IPv4();
        Hex hex = new Hex();
        List<Boolean> ipRes = new ArrayList<>(), hexRes = new ArrayList<>();
        for (String s : lines.get(0).split(",")) ipRes.add(ipv4.validate(s));
        for (String s : lines.get(1).split(",")) hexRes.add(hex.validate(s));
        System.out.println("{\\"exit_code\\":0,\\"ipv4\\":" + ipRes + ",\\"hex\\":" + hexRes + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `ipv4` (list of 4 bools), `hex` (list of 4 bools).',
        ),
        (
            "charreader_stream_scan",
            "Stream characters through CharReader with peek(), next(), hasMore(), and totalReaded tracking on data/stream.txt.",
            "{\"k\":123}",
            '''package com.itranswarp.jsonstream;
import java.io.*;
import java.nio.file.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String txt = Files.readString(Path.of("data/stream.txt"));
        CharReader cr = new CharReader(new StringReader(txt));
        char firstPeek = cr.peek();
        StringBuilder digits = new StringBuilder();
        int total = 0;
        while (cr.hasMore()) {
            char c = cr.next();
            total++;
            if (Character.isDigit(c)) digits.append(c);
        }
        System.out.println("{\\"exit_code\\":0,\\"first_peek\\":\\"" + firstPeek
            + "\\",\\"digits\\":\\"" + digits + "\\",\\"total_chars\\":" + total + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `first_peek` (string), `digits` (string), `total_chars` (int).',
        ),
        (
            "case_and_blank_formats",
            "Run Alpha, Numeric, LowerCase, UpperCase, and NonBlank validators on a candidate token batch.",
            "abc,ABC,12345,   ,a1b\n",
            '''import com.itranswarp.jsonstream.format.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] toks = Files.readString(Path.of("data/toks.txt")).trim().split(",");
        StringFormat[] fmts = {new Alpha(), new Numeric(), new LowerCase(), new UpperCase(), new NonBlank()};
        int[] passCounts = new int[fmts.length];
        for (int i = 0; i < fmts.length; i++) {
            for (String t : toks) if (fmts[i].validate(t)) passCounts[i]++;
        }
        System.out.println("{\\"exit_code\\":0,\\"alpha\\":" + passCounts[0]
            + ",\\"numeric\\":" + passCounts[1]
            + ",\\"lower\\":" + passCounts[2]
            + ",\\"upper\\":" + passCounts[3]
            + ",\\"nonblank\\":" + passCounts[4] + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `alpha`, `numeric`, `lower`, `upper`, `nonblank` (each int count of passing tokens).',
        ),
        (
            "email_format_batch",
            "Validate email candidates from data/emails.txt using jsonstream's Email validator.",
            "alice@example.com\nbob.smith+tag@sub.domain.org\ninvalid@\n@missing.com\nuser_1@test.io\n",
            '''import com.itranswarp.jsonstream.format.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        Email em = new Email();
        List<Boolean> res = new ArrayList<>();
        int valid = 0;
        for (String ln : Files.readAllLines(Path.of("data/emails.txt"))) {
            if (ln.isEmpty()) continue;
            boolean ok = em.validate(ln.trim());
            res.add(ok);
            if (ok) valid++;
        }
        System.out.println("{\\"exit_code\\":0,\\"results\\":" + res + ",\\"valid_count\\":" + valid + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `results` (list of 5 bools), `valid_count` (int).',
        ),
        (
            "charreader_eof_error",
            "Verify CharReader throws JsonParseException on EOF after consuming all characters and records exact error index.",
            "hi!",
            '''package com.itranswarp.jsonstream;
import java.io.*;
import java.nio.file.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String txt = Files.readString(Path.of("data/short.txt")).trim();
        CharReader cr = new CharReader(new StringReader(txt));
        StringBuilder seen = new StringBuilder();
        while (cr.hasMore()) seen.append(cr.next());
        boolean threw = false;
        int errIdx = -1;
        try {
            cr.next();
        } catch (JsonParseException ex) {
            threw = true;
            errIdx = ex.getErrorIndex();
        }
        System.out.println("{\\"exit_code\\":0,\\"seen\\":\\"" + seen + "\\",\\"threw_eof\\":" + threw + ",\\"error_index\\":" + errIdx + "}");
    }
}
''',
            'JSON object with keys: `exit_code` (int), `seen` (string), `threw_eof` (bool), `error_index` (int).',
        ),
    ]

    data_files = ["data/net.txt", "data/stream.txt", "data/toks.txt", "data/emails.txt", "data/short.txt"]
    mains = ["Main", "com.itranswarp.jsonstream.Main", "Main", "Main", "com.itranswarp.jsonstream.Main"]
    main_paths = ["src/Main.java", "src/com/itranswarp/jsonstream/Main.java", "src/Main.java", "src/Main.java", "src/com/itranswarp/jsonstream/Main.java"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws[main_paths[idx - 1]] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-java-exec-jsonstream-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config={"java_main": mains[idx - 1]},
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "ipv4_octet_limit",
            "src/com/itranswarp/jsonstream/format/IPv4.java",
            "if (Integer.parseInt(m.group(i)) > 255) {",
            "if (Integer.parseInt(m.group(i)) >= 255) {",
            "IPv4.validate used `>= 255` instead of `> 255`, rejecting valid broadcast/netmask octet 255.",
            '''import com.itranswarp.jsonstream.format.IPv4;
public class Main {
    public static void main(String[] args) {
        IPv4 v = new IPv4();
        if (!v.validate("255.255.255.0") || v.validate("256.0.0.1")) {
            System.out.println("FAIL: IPv4 validation failed for 255.255.255.0");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
            "Main",
            "src/Main.java",
        ),
        (
            "ipv4_loop_bound",
            "src/com/itranswarp/jsonstream/format/IPv4.java",
            "for (int i=1; i<=4; i++) {",
            "for (int i=1; i<4; i++) {",
            "IPv4.validate looped `i < 4` instead of `i <= 4`, skipping range validation on the 4th octet.",
            '''import com.itranswarp.jsonstream.format.IPv4;
public class Main {
    public static void main(String[] args) {
        IPv4 v = new IPv4();
        if (v.validate("10.0.0.999")) {
            System.out.println("FAIL: 10.0.0.999 must be rejected");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
            "Main",
            "src/Main.java",
        ),
        (
            "charreader_next_advance",
            "src/com/itranswarp/jsonstream/CharReader.java",
            "char ch = this.buffer[this.pos];\n\t\tthis.pos ++;\n\t\treturn ch;",
            "this.pos ++;\n\t\tchar ch = this.buffer[this.pos];\n\t\treturn ch;",
            "CharReader.next incremented `this.pos` before reading `this.buffer[this.pos]`, skipping the first char and reading out of bounds.",
            '''package com.itranswarp.jsonstream;
import java.io.StringReader;
public class Main {
    public static void main(String[] args) throws Exception {
        CharReader cr = new CharReader(new StringReader("abc"));
        if (cr.next() != 'a' || cr.next() != 'b' || cr.next() != 'c') {
            System.out.println("FAIL: CharReader.next returned wrong sequence");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
            "com.itranswarp.jsonstream.Main",
            "src/com/itranswarp/jsonstream/Main.java",
        ),
        (
            "nonblank_negation",
            "src/com/itranswarp/jsonstream/format/NonBlank.java",
            "return value.trim().length() == value.length();",
            "return value.trim().length() != value.length();",
            "NonBlank.validate inverted `==` to `!=`, rejecting trimmed strings and accepting strings with surrounding whitespace.",
            '''import com.itranswarp.jsonstream.format.NonBlank;
public class Main {
    public static void main(String[] args) {
        NonBlank nb = new NonBlank();
        if (!nb.validate("hello") || nb.validate("   ")) {
            System.out.println("FAIL: NonBlank validation inverted");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
            "Main",
            "src/Main.java",
        ),
        (
            "hex_case_range",
            "src/com/itranswarp/jsonstream/format/Hex.java",
            'Pattern pattern = Pattern.compile("^[a-fA-F0-9]+$");',
            'Pattern pattern = Pattern.compile("^[a-f0-9]+$");',
            "Hex pattern dropped uppercase `A-F`, rejecting valid uppercase hex strings.",
            '''import com.itranswarp.jsonstream.format.Hex;
public class Main {
    public static void main(String[] args) {
        Hex h = new Hex();
        if (!h.validate("DEADbeef09")) {
            System.out.println("FAIL: uppercase hex DEADbeef09 must be valid");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
''',
            "Main",
            "src/Main.java",
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver, mcls, mpath) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws[mpath] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-java-bugfix-jsonstream-{idx:02d}-{slug}",
                split=split,
                language="java",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=[mpath],
                run_config={"java_main": mcls},
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New Java Repos (1 Track A + 1 Track B each = 10 eval rows)
# ---------------------------------------------------------------------------

def _build_java_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Eval 1: apache/commons-io comparator
    r1 = "apache/commons-io"
    f1 = [
        f"src/main/java/org/apache/commons/io/comparator/{n}"
        for n in [
            "AbstractFileComparator.java", "CompositeFileComparator.java",
            "DefaultFileComparator.java", "DirectoryFileComparator.java",
            "ReverseFileComparator.java",
        ]
    ]
    ws1 = _load_java_files(r1, f1)
    ws1_a = dict(ws1)
    ws1_a["work/dir_b/f.txt"] = "1"
    ws1_a["work/dir_a/f.txt"] = "2"
    ws1_a["work/zeta.txt"] = "3"
    ws1_a["work/alpha.txt"] = "4"
    ws1_a["src/Main.java"] = '''import org.apache.commons.io.comparator.*;
import java.io.File;
import java.util.*;

public class Main {
    public static void main(String[] args) {
        File root = new File("work");
        File[] entries = root.listFiles();
        CompositeFileComparator cmp = new CompositeFileComparator(
            DirectoryFileComparator.DIRECTORY_COMPARATOR,
            DefaultFileComparator.DEFAULT_COMPARATOR
        );
        cmp.sort(entries);
        List<String> names = new ArrayList<>();
        for (File f : entries) names.add(f.getName());
        File[] rev = root.listFiles();
        Arrays.sort(rev, DirectoryFileComparator.DIRECTORY_REVERSE);
        boolean firstIsFile = rev[0].isFile();
        System.out.println("{\\"exit_code\\":0,\\"sorted\\":[\\"" + String.join("\\",\\"", names)
            + "\\"],\\"reverse_first_is_file\\":" + firstIsFile + "}");
    }
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-java-exec-commonsio-01-filecmp",
            split="eval",
            language="java",
            oss_repo=r1,
            oss_files=f1,
            workspace_files=ws1_a,
            run_config={"java_main": "Main"},
            schema_description='JSON object with keys: `exit_code` (int), `sorted` (list of 4 directory/file names, directories first then alphabetical), `reverse_first_is_file` (bool).',
            scenario_summary="Sort real workspace directories and files using Apache Commons IO CompositeFileComparator + DirectoryFileComparator.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["work/adir/x.txt"] = "1"
    ws1_b["work/afile.txt"] = "2"
    ws1_b["src/Main.java"] = '''import org.apache.commons.io.comparator.DirectoryFileComparator;
import java.io.File;
public class Main {
    public static void main(String[] args) {
        File d = new File("work/adir");
        File f = new File("work/afile.txt");
        if (DirectoryFileComparator.DIRECTORY_COMPARATOR.compare(d, f) >= 0) {
            System.out.println("FAIL: directory should sort before file");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-java-bugfix-commonsio-01-dircmp",
            split="eval",
            language="java",
            oss_repo=r1,
            oss_files=f1,
            clean_workspace_files=ws1_b,
            bug_file="src/org/apache/commons/io/comparator/DirectoryFileComparator.java",
            bug_old="return getType(file1) - getType(file2);",
            bug_new="return getType(file2) - getType(file1);",
            bug_description="DirectoryFileComparator.compare reversed subtraction order, sorting files before directories.",
            protected_files=["src/Main.java"],
            run_config={"java_main": "Main"},
        )
    )

    # Eval 2: HdrHistogram/HdrHistogram ZigZagEncoding + Base64Helper
    r2 = "HdrHistogram/HdrHistogram"
    f2 = [
        "src/main/java/org/HdrHistogram/ZigZagEncoding.java",
        "src/main/java/org/HdrHistogram/Base64Helper.java",
    ]
    ws2 = _load_java_files(r2, f2)
    ws2_a = dict(ws2)
    ws2_a["data/vals.txt"] = "0,-1,1,-64,64,123456,-987654"
    ws2_a["src/org/HdrHistogram/Main.java"] = '''package org.HdrHistogram;
import java.nio.ByteBuffer;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] toks = Files.readString(Path.of("data/vals.txt")).trim().split(",");
        ByteBuffer buf = ByteBuffer.allocate(128);
        for (String t : toks) ZigZagEncoding.putLong(buf, Long.parseLong(t));
        int encodedBytes = buf.position();
        byte[] raw = Arrays.copyOf(buf.array(), encodedBytes);
        String b64 = Base64Helper.printBase64Binary(raw);
        ByteBuffer rbuf = ByteBuffer.wrap(Base64Helper.parseBase64Binary(b64));
        List<Long> decoded = new ArrayList<>();
        for (int i = 0; i < toks.length; i++) decoded.add(ZigZagEncoding.getLong(rbuf));
        System.out.println("{\\"exit_code\\":0,\\"encoded_bytes\\":" + encodedBytes
            + ",\\"b64\\":\\"" + b64 + "\\",\\"decoded\\":" + decoded + "}");
    }
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-java-exec-hdrhist-01-zigzag",
            split="eval",
            language="java",
            oss_repo=r2,
            oss_files=f2,
            workspace_files=ws2_a,
            run_config={"java_main": "org.HdrHistogram.Main"},
            schema_description='JSON object with keys: `exit_code` (int), `encoded_bytes` (int), `b64` (Base64 string), `decoded` (list of 7 ints).',
            scenario_summary="Encode signed longs with HdrHistogram ZigZagEncoding, Base64-encode via Base64Helper, and decode back.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["src/org/HdrHistogram/Main.java"] = '''package org.HdrHistogram;
import java.nio.ByteBuffer;
public class Main {
    public static void main(String[] args) {
        ByteBuffer buf = ByteBuffer.allocate(32);
        int[] vals = {0, -1, 1, -200, 30000};
        for (int v : vals) ZigZagEncoding.putInt(buf, v);
        buf.flip();
        for (int v : vals) {
            int got = ZigZagEncoding.getInt(buf);
            if (got != v) {
                System.out.println("FAIL: got " + got + " want " + v);
                System.exit(1);
            }
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-java-bugfix-hdrhist-01-zigzag-int",
            split="eval",
            language="java",
            oss_repo=r2,
            oss_files=f2,
            clean_workspace_files=ws2_b,
            bug_file="src/org/HdrHistogram/ZigZagEncoding.java",
            bug_old="value = (value << 1) ^ (value >> 31);",
            bug_new="value = (value << 1) ^ (value >>> 31);",
            bug_description="ZigZagEncoding.putInt used unsigned right shift `>>> 31` instead of arithmetic sign-extending shift `>> 31`, corrupting negative ints.",
            protected_files=["src/org/HdrHistogram/Main.java"],
            run_config={"java_main": "org.HdrHistogram.Main"},
        )
    )

    # Eval 3: RoaringBitmap/RoaringBitmap bsi Pair + WritableUtils
    r3 = "RoaringBitmap/RoaringBitmap"
    f3 = [
        "bsi/src/main/java/org/roaringbitmap/bsi/Pair.java",
        "bsi/src/main/java/org/roaringbitmap/bsi/WritableUtils.java",
    ]
    ws3 = _load_java_files(r3, f3)
    ws3_a = dict(ws3)
    ws3_a["data/vlongs.txt"] = "-112,0,127,128,-113,100000,-500000"
    ws3_a["src/Main.java"] = '''import org.roaringbitmap.bsi.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        String[] toks = Files.readString(Path.of("data/vlongs.txt")).trim().split(",");
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputStream dos = new DataOutputStream(baos);
        for (String t : toks) WritableUtils.writeVLong(dos, Long.parseLong(t));
        byte[] bytes = baos.toByteArray();
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
        List<Long> vals = new ArrayList<>();
        for (int i = 0; i < toks.length; i++) vals.add(WritableUtils.readVLong(dis));
        Pair<Integer, Integer> summary = Pair.newPair(bytes.length, vals.size());
        System.out.println("{\\"exit_code\\":0,\\"byte_len\\":" + summary.getLeft()
            + ",\\"count\\":" + summary.getRight() + ",\\"values\\":" + vals + "}");
    }
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-java-exec-roaring-01-vlong",
            split="eval",
            language="java",
            oss_repo=r3,
            oss_files=f3,
            workspace_files=ws3_a,
            run_config={"java_main": "Main"},
            schema_description='JSON object with keys: `exit_code` (int), `byte_len` (int), `count` (int), `values` (list of 7 decoded ints).',
            scenario_summary="Serialize and deserialize signed zero-compressed VLong integers using RoaringBitmap WritableUtils + Pair.",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["src/Main.java"] = '''import org.roaringbitmap.bsi.WritableUtils;
import java.io.*;
public class Main {
    public static void main(String[] args) throws Exception {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputStream dos = new DataOutputStream(baos);
        WritableUtils.writeVLong(dos, -112L);
        WritableUtils.writeVLong(dos, 127L);
        byte[] b = baos.toByteArray();
        if (b.length != 2) {
            System.out.println("FAIL: single-byte range [-112,127] took " + b.length + " bytes want 2");
            System.exit(1);
        }
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(b));
        if (WritableUtils.readVLong(dis) != -112L || WritableUtils.readVLong(dis) != 127L) {
            System.out.println("FAIL: roundtrip mismatch");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-java-bugfix-roaring-01-vlong-range",
            split="eval",
            language="java",
            oss_repo=r3,
            oss_files=f3,
            clean_workspace_files=ws3_b,
            bug_file="src/org/roaringbitmap/bsi/WritableUtils.java",
            bug_old="if (i >= -112 && i <= 127) {",
            bug_new="if (i > -112 && i < 127) {",
            bug_description="WritableUtils.writeVLong used strict inequalities `> -112 && < 127`, failing to single-byte encode endpoints -112 and 127.",
            protected_files=["src/Main.java"],
            run_config={"java_main": "Main"},
        )
    )

    # Eval 4: univocity/univocity-parsers BeanHelper + PropertyWrapper
    r4 = "univocity/univocity-parsers"
    f4 = [
        "src/main/java/com/univocity/parsers/common/beans/BeanHelper.java",
        "src/main/java/com/univocity/parsers/common/beans/PropertyWrapper.java",
    ]
    ws4 = _load_java_files(r4, f4)
    ws4_a = dict(ws4)
    ws4_a["src/Main.java"] = '''import com.univocity.parsers.common.beans.*;
import java.util.*;

public class Main {
    public static class OrderBean {
        private String sku;
        private int qty;
        public String getSku() { return sku; }
        public void setSku(String sku) { this.sku = sku; }
        public int getQty() { return qty; }
        public void setQty(int qty) { this.qty = qty; }
    }
    public static void main(String[] args) throws Exception {
        PropertyWrapper[] props = BeanHelper.getPropertyDescriptors(OrderBean.class);
        OrderBean b = new OrderBean();
        List<String> names = new ArrayList<>();
        for (PropertyWrapper pw : props) {
            if ("class".equals(pw.getName())) continue;
            names.add(pw.getName());
            if ("sku".equals(pw.getName())) pw.getWriteMethod().invoke(b, "SKU-42");
            if ("qty".equals(pw.getName())) pw.getWriteMethod().invoke(b, 7);
        }
        Collections.sort(names);
        System.out.println("{\\"exit_code\\":0,\\"props\\":[\\"" + String.join("\\",\\"", names)
            + "\\"],\\"sku\\":\\"" + b.getSku() + "\\",\\"qty\\":" + b.getQty() + "}");
    }
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-java-exec-univocity-01-beans",
            split="eval",
            language="java",
            oss_repo=r4,
            oss_files=f4,
            workspace_files=ws4_a,
            run_config={"java_main": "Main"},
            schema_description='JSON object with keys: `exit_code` (int), `props` (sorted list of 2 property names), `sku` (string), `qty` (int).',
            scenario_summary="Introspect JavaBean properties via univocity BeanHelper/PropertyWrapper and invoke reflected setters.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["src/Main.java"] = '''import com.univocity.parsers.common.beans.*;
public class Main {
    public static class Item {
        private String code;
        public String getCode() { return code; }
        public void setCode(String c) { this.code = c; }
    }
    public static void main(String[] args) throws Exception {
        for (PropertyWrapper pw : BeanHelper.getPropertyDescriptors(Item.class)) {
            if ("code".equals(pw.getName())) {
                if (pw.getReadMethod() == null || !"getCode".equals(pw.getReadMethod().getName())) {
                    System.out.println("FAIL: readMethod=" + pw.getReadMethod());
                    System.exit(1);
                }
                System.out.println("WAVE30_ALL_TESTS_PASSED");
                return;
            }
        }
        System.out.println("FAIL: code property not found");
        System.exit(1);
    }
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-java-bugfix-univocity-01-readmethod",
            split="eval",
            language="java",
            oss_repo=r4,
            oss_files=f4,
            clean_workspace_files=ws4_b,
            bug_file="src/com/univocity/parsers/common/beans/PropertyWrapper.java",
            bug_old="readMethod = (Method) invoke(propertyDescriptor, BeanHelper.PROPERTY_READ_METHOD);",
            bug_new="readMethod = (Method) invoke(propertyDescriptor, BeanHelper.PROPERTY_WRITE_METHOD);",
            bug_description="PropertyWrapper.getReadMethod invoked `PROPERTY_WRITE_METHOD` instead of `PROPERTY_READ_METHOD`.",
            protected_files=["src/Main.java"],
            run_config={"java_main": "Main"},
        )
    )

    # Eval 5: apache/commons-lang Fraction + MutableObject
    r5 = "apache/commons-lang"
    f5 = [
        "src/main/java/org/apache/commons/lang3/math/Fraction.java",
        "src/main/java/org/apache/commons/lang3/mutable/Mutable.java",
        "src/main/java/org/apache/commons/lang3/mutable/MutableObject.java",
    ]
    ws5 = _load_java_files(r5, f5)
    ws5_a = dict(ws5)
    ws5_a["data/fracs.txt"] = "2/3\n3/4\n-5/6\n"
    ws5_a["src/Main.java"] = '''import org.apache.commons.lang3.math.Fraction;
import org.apache.commons.lang3.mutable.MutableObject;
import java.nio.file.*;

public class Main {
    public static void main(String[] args) throws Exception {
        MutableObject<Fraction> acc = new MutableObject<>(Fraction.ZERO);
        int steps = 0;
        for (String ln : Files.readAllLines(Path.of("data/fracs.txt"))) {
            if (ln.isBlank()) continue;
            acc.setValue(acc.getValue().add(Fraction.getFraction(ln.trim())));
            steps++;
        }
        Fraction sum = acc.getValue();
        Fraction inv = sum.invert();
        System.out.println("{\\"exit_code\\":0,\\"sum\\":\\"" + sum.toProperString()
            + "\\",\\"inverted\\":\\"" + inv.toString() + "\\",\\"steps\\":" + steps + "}");
    }
}
'''
    rows.append(
        build_track_a_row(
            task_id="w30-java-exec-commonslang-01-fraction",
            split="eval",
            language="java",
            oss_repo=r5,
            oss_files=f5,
            workspace_files=ws5_a,
            run_config={"java_main": "Main"},
            schema_description='JSON object with keys: `exit_code` (int), `sum` (proper fraction string), `inverted` (reduced fraction string), `steps` (int).',
            scenario_summary="Sum exact rational fractions using Apache Commons Lang Fraction + MutableObject and invert the reduced sum.",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["src/Main.java"] = '''import org.apache.commons.lang3.math.Fraction;
public class Main {
    public static void main(String[] args) {
        Fraction f = Fraction.getFraction(-3, 5).invert();
        if (f.getNumerator() != -5 || f.getDenominator() != 3) {
            System.out.println("FAIL: invert(-3/5) got " + f + " want -5/3");
            System.exit(1);
        }
        System.out.println("WAVE30_ALL_TESTS_PASSED");
    }
}
'''
    rows.append(
        build_track_b_row(
            task_id="w30-java-bugfix-commonslang-01-invert-neg",
            split="eval",
            language="java",
            oss_repo=r5,
            oss_files=f5,
            clean_workspace_files=ws5_b,
            bug_file="src/org/apache/commons/lang3/math/Fraction.java",
            bug_old="if (numerator < 0) {\n            return new Fraction(-denominator, -numerator);\n        }",
            bug_new="if (numerator < 0) {\n            return new Fraction(denominator, -numerator);\n        }",
            bug_description="Fraction.invert dropped the minus sign on `-denominator` when inverting negative fractions.",
            protected_files=["src/Main.java"],
            run_config={"java_main": "Main"},
        )
    )

    return rows


def build_java_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_geo("train"))
    train.extend(_build_text_diff("train"))
    train.extend(_build_props("train"))
    train.extend(_build_jgrapht("train"))
    train.extend(_build_jsonstream("train"))
    eval_rows = _build_java_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_java_tasks()
    print(f"JAVA built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
