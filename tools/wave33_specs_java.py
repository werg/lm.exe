#!/usr/bin/env python3
"""Wave 33 Java Real-OSS Bridge Side-Effect Task Builder (22 train / 4 eval across 6 disjoint MIT/Apache-2.0 repos).

Train repos (6 + 6 + 6 + 4 = 22 rows, 11 counterfactual pairs):
  1. f4b6a3/ulid-creator          (MIT)        - Pure-JDK ULID parser & monotonic factory
  2. cdimascio/dotenv-java        (Apache-2.0) - Pure-JDK .env parser & environment loader
  3. fasseg/exp4j                 (Apache-2.0) - Pure-JDK math expression parser & evaluator
  4. pholser/jopt-simple          (MIT)        - Pure-JDK POSIX/GNU CLI option parser

Eval repos (2 + 2 = 4 rows, 2 counterfactual pairs):
  5. f4b6a3/tsid-creator          (MIT)        - Pure-JDK Time-Sorted ID (TSID) codec
  6. tdebatty/java-string-similarity (MIT)     - Pure-JDK Sift4 string distance algorithm
"""

from __future__ import annotations

from typing import Any

from wave33_common import (
    build_and_export_bridge_task,
    collect_repo_tree,
    read_repo_files,
    verify_pair_divergence,
)

JAVA_HTTP_HELPER = r"""import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class AppHttp {
    private static final HttpClient CLIENT = HttpClient.newHttpClient();

    public static String get(String url) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url)).GET().build();
        HttpResponse<String> r = CLIENT.send(req, HttpResponse.BodyHandlers.ofString());
        return r.body();
    }

    public static int getStatusAndBody(String url, String[] outBody) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url)).GET().build();
        HttpResponse<String> r = CLIENT.send(req, HttpResponse.BodyHandlers.ofString());
        outBody[0] = r.body();
        return r.statusCode();
    }

    public static String post(String url, String payload) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
            .header("Content-Type", "text/plain")
            .POST(HttpRequest.BodyPublishers.ofString(payload))
            .build();
        HttpResponse<String> r = CLIENT.send(req, HttpResponse.BodyHandlers.ofString());
        return r.body();
    }
}
"""


def _export_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    split: str,
    pair_id: str,
    features: list[str],
) -> list[dict[str, Any]]:
    row_a = build_and_export_bridge_task(
        task_a,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="a",
        features=features,
    )
    row_b = build_and_export_bridge_task(
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        split=split,
        pair_id=pair_id,
        pair_role="b",
        features=features,
    )
    verify_pair_divergence(row_a, row_b)
    return [row_a, row_b]


# ---------------------------------------------------------------------------
# 1. f4b6a3/ulid-creator (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_ulid_creator() -> list[dict[str, Any]]:
    repo = "f4b6a3/ulid-creator"
    vendor_files, meta, oss_files = collect_repo_tree(
        "java", repo, "src/main/java", suffix=".java"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import com.github.f4b6a3.ulid.Ulid;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        String mode = args.length > 0 ? args[0] : "lower";
        List<String> lines = Files.readAllLines(Path.of("data/ulids.txt"), StandardCharsets.UTF_8);
        String remote = AppHttp.get(base + "/v1/ulid?mode=" + mode).trim();
        List<Ulid> parsed = new ArrayList<>();
        for (String line : lines) {
            String t = line.trim();
            if (!t.isEmpty() && Ulid.isValid(t)) {
                parsed.add(Ulid.from(t));
            }
        }
        if (Ulid.isValid(remote)) {
            parsed.add(Ulid.from(remote));
        }
        Collections.sort(parsed);
        StringBuilder sb = new StringBuilder();
        for (Ulid u : parsed) {
            String s = "lower".equals(mode) ? u.toLowerCase() : u.toString();
            sb.append(s).append("|").append(u.getTime()).append("\n");
        }
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/sorted_ulids.txt"), sb.toString(), StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/ulid-ack", "count=" + parsed.size() + "&first=" + parsed.get(0).getTime()).trim();
        Files.deleteIfExists(Path.of("locks/ulid.lock"));
        System.out.println("JAVA_ULID mode=" + mode + " count=" + parsed.size() + " min_ts=" + parsed.get(0).getTime() + " ack=" + ack);
    }
}
'''
    files1 = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {
            "data/ulids.txt": "01ARZ3NDEKTSV4RRFFQ69G5FAV\nINVALID-ULID\n01BX5ZZKBKACTAV9WEVGEMMVRZ\n",
            "locks/ulid.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-java-ulid-cli-a",
            "family": "w33-java-ulid-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["lower"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ulid", "query": {"mode": "lower"}, "status": 200, "body": "01AN4Z07BY79KA1307SR9X4MV3"},
                {"method": "POST", "path": "/v1/ulid-ack", "status": 200, "body": "ok-lower"},
            ],
        },
        {
            "id": "w33-java-ulid-cli-b",
            "family": "w33-java-ulid-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["upper"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ulid", "query": {"mode": "upper"}, "status": 200, "body": "01D39ZY06FGSCTVN4T2V9PKHFZ"},
                {"method": "POST", "path": "/v1/ulid-ack", "status": 200, "body": "ok-upper"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-ulid-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI monotonic increment + UUID roundtrip
    main_cli2 = r'''import com.github.f4b6a3.ulid.Ulid;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {
    public static void main(String[] args) throws Exception {
        int steps = Integer.parseInt(System.getenv("INC_STEPS"));
        String seed = Files.readString(Path.of("in/seed.ulid"), StandardCharsets.UTF_8).trim();
        Ulid cur = Ulid.from(seed);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < steps; i++) {
            cur = cur.increment();
            sb.append(cur.toString()).append(",").append(cur.toUuid().toString()).append("\n");
        }
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/seq.csv"), sb.toString(), StandardCharsets.UTF_8);
        Files.deleteIfExists(Path.of("in/seed.lock"));
        System.out.println("ULID_INC steps=" + steps + " last=" + cur.toString());
    }
}
'''
    files2 = {**vendor_files, "Main.java": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-java-ulid-inc-a",
            "family": "w33-java-ulid-inc",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"INC_STEPS": "2"}, "fs": {"in/seed.ulid": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n", "in/seed.lock": "1"}},
        },
        {
            "id": "w33-java-ulid-inc-b",
            "family": "w33-java-ulid-inc",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"INC_STEPS": "4"}, "fs": {"in/seed.ulid": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n", "in/seed.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-ulid-inc",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode with stateful FS + return string
    main_fn = r'''import com.github.f4b6a3.ulid.Ulid;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Solution {
    public static String convertUlid(String inPath, String outPath, boolean toRfc4122) throws Exception {
        String raw = Files.readString(Path.of(inPath), StandardCharsets.UTF_8).trim();
        Ulid u = Ulid.from(raw);
        String out = toRfc4122 ? u.toRfc4122().toUuid().toString() : u.toUuid().toString();
        Files.createDirectories(Path.of(outPath).getParent());
        Files.writeString(Path.of(outPath), out + "\n", StandardCharsets.UTF_8);
        return out;
    }
}
'''
    files3 = {**vendor_files, "Solution.java": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-java-ulid-fn-a",
            "family": "w33-java-ulid-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.convertUlid",
            "files": files3,
            "args": ["in/id.txt", "out/uuid.txt", False],
            "initialWorld": {"fs": {"in/id.txt": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n"}},
        },
        {
            "id": "w33-java-ulid-fn-b",
            "family": "w33-java-ulid-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.convertUlid",
            "files": files3,
            "args": ["in/id.txt", "out/uuid.txt", True],
            "initialWorld": {"fs": {"in/id.txt": "01ARZ3NDEKTSV4RRFFQ69G5FAV\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-ulid-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. cdimascio/dotenv-java (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_dotenv_java() -> list[dict[str, Any]]:
    repo = "cdimascio/dotenv-java"
    vendor_files, meta, oss_files = collect_repo_tree(
        "java", repo, "src/main/java", suffix=".java"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import io.github.cdimascio.dotenv.Dotenv;
import io.github.cdimascio.dotenv.DotenvEntry;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.TreeMap;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        String profile = args.length > 0 ? args[0] : "dev";
        String remoteEnv = AppHttp.get(base + "/v1/java-dotenv?profile=" + profile);
        Files.createDirectories(Path.of("work"));
        Files.writeString(Path.of("work/remote.env"), remoteEnv, StandardCharsets.UTF_8);

        Dotenv local = Dotenv.configure().directory("config").filename("app.env").ignoreIfMissing().load();
        Dotenv remote = Dotenv.configure().directory("work").filename("remote.env").ignoreIfMissing().load();

        Map<String, String> merged = new TreeMap<>();
        for (DotenvEntry e : local.entries(Dotenv.Filter.DECLARED_IN_ENV_FILE)) {
            merged.put(e.getKey(), e.getValue());
        }
        for (DotenvEntry e : remote.entries(Dotenv.Filter.DECLARED_IN_ENV_FILE)) {
            merged.put(e.getKey(), e.getValue());
        }
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String> e : merged.entrySet()) {
            sb.append(e.getKey()).append("=").append(e.getValue()).append("\n");
        }
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/effective.env"), sb.toString(), StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/java-dotenv-ack", sb.toString()).trim();
        Files.deleteIfExists(Path.of("work/remote.env"));
        Files.deleteIfExists(Path.of("locks/dotenv.lock"));
        System.out.println("JAVA_DOTENV profile=" + profile + " count=" + merged.size() + " host=" + merged.get("SVC_HOST") + " ack=" + ack);
    }
}
'''
    files1 = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {
            "config/app.env": "SVC_HOST=127.0.0.1\nSVC_PORT=8080\n",
            "locks/dotenv.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-java-dotenv-cli-a",
            "family": "w33-java-dotenv-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["prod"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/java-dotenv", "query": {"profile": "prod"}, "status": 200,
                 "body": "SVC_HOST=prod.svc\nTLS=true\n"},
                {"method": "POST", "path": "/v1/java-dotenv-ack", "status": 200, "body": "ok-prod"},
            ],
        },
        {
            "id": "w33-java-dotenv-cli-b",
            "family": "w33-java-dotenv-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["dev"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/java-dotenv", "query": {"profile": "dev"}, "status": 200,
                 "body": "SVC_HOST=dev.svc\nDEBUG=1\n"},
                {"method": "POST", "path": "/v1/java-dotenv-ack", "status": 200, "body": "ok-dev"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-dotenv-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI strict vs ignoreIfMalformed
    main_cli2 = r'''import io.github.cdimascio.dotenv.Dotenv;
import io.github.cdimascio.dotenv.DotenvBuilder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {
    public static void main(String[] args) throws Exception {
        boolean ignoreBad = "1".equals(System.getenv("IGNORE_MALFORMED"));
        DotenvBuilder b = Dotenv.configure().directory("env").filename("cfg.env");
        if (ignoreBad) {
            b.ignoreIfMalformed();
        }
        Files.createDirectories(Path.of("out"));
        try {
            Dotenv d = b.load();
            String res = d.get("APP_NAME") + ":" + d.get("RETRIES", "1");
            Files.writeString(Path.of("out/result.txt"), res + "\n", StandardCharsets.UTF_8);
            Files.deleteIfExists(Path.of("env/job.lock"));
            System.out.println("DOTENV_PARSE ok=true val=" + res);
        } catch (Exception e) {
            Files.writeString(Path.of("out/result.txt"), "MALFORMED\n", StandardCharsets.UTF_8);
            Files.deleteIfExists(Path.of("env/job.lock"));
            System.out.println("DOTENV_PARSE ok=false err=" + e.getClass().getSimpleName());
            System.exit(2);
        }
    }
}
'''
    files2 = {**vendor_files, "Main.java": main_cli2}
    iw2 = {
        "env": {"IGNORE_MALFORMED": "1"},
        "fs": {"env/cfg.env": "APP_NAME=atlas\nBROKEN_LINE_WITHOUT_EQ\nRETRIES=4\n", "env/job.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-java-dotenv-mal-a",
            "family": "w33-java-dotenv-mal",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": iw2,
        },
        {
            "id": "w33-java-dotenv-mal-b",
            "family": "w33-java-dotenv-mal",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw2, "env": {"IGNORE_MALFORMED": "0"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-dotenv-mal",
        features=["cli", "exit-code-branch", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''import io.github.cdimascio.dotenv.Dotenv;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Solution {
    public static String resolveKey(String dir, String fname, String key, String outPath) throws Exception {
        Dotenv d = Dotenv.configure().directory(dir).filename(fname).load();
        String val = d.get(key, "MISSING");
        Files.createDirectories(Path.of(outPath).getParent());
        Files.writeString(Path.of(outPath), key + "=" + val + "\n", StandardCharsets.UTF_8);
        return val;
    }
}
'''
    files3 = {**vendor_files, "Solution.java": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-java-dotenv-fn-a",
            "family": "w33-java-dotenv-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.resolveKey",
            "files": files3,
            "args": ["cfg", "svc.env", "API_VER", "out/val.txt"],
            "initialWorld": {"fs": {"cfg/svc.env": "API_VER=v3\nREGION=eu\n"}},
        },
        {
            "id": "w33-java-dotenv-fn-b",
            "family": "w33-java-dotenv-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.resolveKey",
            "files": files3,
            "args": ["cfg", "svc.env", "UNKNOWN_KEY", "out/val.txt"],
            "initialWorld": {"fs": {"cfg/svc.env": "API_VER=v3\nREGION=eu\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-dotenv-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. fasseg/exp4j (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_exp4j() -> list[dict[str, Any]]:
    repo = "fasseg/exp4j"
    vendor_files, meta, oss_files = collect_repo_tree(
        "java", repo, "src/main/java", suffix=".java"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import net.objecthunter.exp4j.Expression;
import net.objecthunter.exp4j.ExpressionBuilder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        double scale = Double.parseDouble(System.getenv("SCALE"));
        String formula = Files.readString(Path.of("data/formula.txt"), StandardCharsets.UTF_8).trim();
        String xStr = AppHttp.get(base + "/v1/param?name=x").trim();
        double x = Double.parseDouble(xStr);
        double y = args.length > 0 ? Double.parseDouble(args[0]) : 1.0;

        Expression expr = new ExpressionBuilder(formula).variables("x", "y", "s").build();
        expr.setVariable("x", x).setVariable("y", y).setVariable("s", scale);
        double val = expr.evaluate();
        String formatted = String.format(Locale.US, "%.4f", val);

        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/eval.txt"), formula + " => " + formatted + "\n", StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/eval-ack", formatted).trim();
        Files.deleteIfExists(Path.of("locks/eval.lock"));
        System.out.println("EXP4J_OK val=" + formatted + " ack=" + ack);
    }
}
'''
    files1 = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "SCALE": "2.0"},
        "fs": {"data/formula.txt": "s * (x^2 + 3*y) - sqrt(16)\n", "locks/eval.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-java-exp4j-cli-a",
            "family": "w33-java-exp4j-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["5"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/param", "query": {"name": "x"}, "status": 200, "body": "3"},
                {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "ok-a"},
            ],
        },
        {
            "id": "w33-java-exp4j-cli-b",
            "family": "w33-java-exp4j-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["2"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "SCALE": "3.5"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/param", "query": {"name": "x"}, "status": 200, "body": "4"},
                {"method": "POST", "path": "/v1/eval-ack", "status": 200, "body": "ok-b"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-exp4j-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Custom function + batch evaluation
    main_cli2 = r'''import net.objecthunter.exp4j.ExpressionBuilder;
import net.objecthunter.exp4j.function.Function;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

public class Main {
    public static void main(String[] args) throws Exception {
        double cap = Double.parseDouble(System.getenv("CLAMP_MAX"));
        Function clamp = new Function("clamp", 2) {
            @Override
            public double apply(double... a) {
                return Math.min(a[0], a[1]);
            }
        };
        List<String> lines = Files.readAllLines(Path.of("data/exprs.txt"), StandardCharsets.UTF_8);
        StringBuilder sb = new StringBuilder();
        double sum = 0.0;
        for (String line : lines) {
            String t = line.trim();
            if (t.isEmpty()) continue;
            double v = new ExpressionBuilder(t).function(clamp).variable("cap").build().setVariable("cap", cap).evaluate();
            sum += v;
            sb.append(String.format(Locale.US, "%.2f", v)).append("\n");
        }
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/results.txt"), sb.toString(), StandardCharsets.UTF_8);
        Files.deleteIfExists(Path.of("data/batch.lock"));
        System.out.println(String.format(Locale.US, "EXP4J_BATCH sum=%.2f", sum));
    }
}
'''
    files2 = {**vendor_files, "Main.java": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-java-exp4j-batch-a",
            "family": "w33-java-exp4j-batch",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"CLAMP_MAX": "10"}, "fs": {"data/exprs.txt": "clamp(3*5, cap)\nclamp(4+2, cap)\n", "data/batch.lock": "1"}},
        },
        {
            "id": "w33-java-exp4j-batch-b",
            "family": "w33-java-exp4j-batch",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"CLAMP_MAX": "20"}, "fs": {"data/exprs.txt": "clamp(3*5, cap)\nclamp(4+2, cap)\n", "data/batch.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-exp4j-batch",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''import net.objecthunter.exp4j.ExpressionBuilder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Solution {
    public static int evalInt(String inPath, String outPath, int x) throws Exception {
        String exprStr = Files.readString(Path.of(inPath), StandardCharsets.UTF_8).trim();
        int res = (int) Math.round(new ExpressionBuilder(exprStr).variable("x").build().setVariable("x", x).evaluate());
        Files.createDirectories(Path.of(outPath).getParent());
        Files.writeString(Path.of(outPath), String.valueOf(res) + "\n", StandardCharsets.UTF_8);
        return res;
    }
}
'''
    files3 = {**vendor_files, "Solution.java": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-java-exp4j-fn-a",
            "family": "w33-java-exp4j-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.evalInt",
            "files": files3,
            "args": ["in/f.txt", "out/v.txt", 4],
            "initialWorld": {"fs": {"in/f.txt": "2*x^2 + 5*x - 3\n"}},
        },
        {
            "id": "w33-java-exp4j-fn-b",
            "family": "w33-java-exp4j-fn",
            "language": "java",
            "executionKind": "function",
            "entryFile": "Solution.java",
            "entry": "Solution.evalInt",
            "files": files3,
            "args": ["in/f.txt", "out/v.txt", 7],
            "initialWorld": {"fs": {"in/f.txt": "2*x^2 + 5*x - 3\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-exp4j-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. pholser/jopt-simple (Train, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_jopt_simple() -> list[dict[str, Any]]:
    repo = "pholser/jopt-simple"
    vendor_files, meta, oss_files = collect_repo_tree(
        "java",
        repo,
        "src/main/java",
        suffix=".java",
        exclude_substrs=("Test", "test", "module-info", "package-info"),
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''import net.sf.joptsimple.OptionParser;
import net.sf.joptsimple.OptionSet;
import net.sf.joptsimple.OptionSpec;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        OptionParser parser = new OptionParser();
        OptionSpec<String> envSpec = parser.accepts("env").withRequiredArg().ofType(String.class).defaultsTo("dev");
        OptionSpec<Integer> portSpec = parser.accepts("port").withRequiredArg().ofType(Integer.class).defaultsTo(8080);
        parser.accepts("tls");
        OptionSet opts = parser.parse(args);

        String envName = opts.valueOf(envSpec);
        int port = opts.valueOf(portSpec);
        boolean tls = opts.has("tls");
        String host = Files.readString(Path.of("config/host.txt"), StandardCharsets.UTF_8).trim();
        String zone = AppHttp.get(base + "/v1/zone?env=" + envName).trim();

        String scheme = tls ? "https" : "http";
        String endpoint = scheme + "://" + host + ":" + port + "/" + zone;
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/endpoint.txt"), endpoint + "\n", StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/register", endpoint).trim();
        Files.deleteIfExists(Path.of("locks/jopt.lock"));
        System.out.println("JOPT_OK endpoint=" + endpoint + " ack=" + ack);
    }
}
'''
    files1 = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"config/host.txt": "api.internal\n", "locks/jopt.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-java-jopt-cli-a",
            "family": "w33-java-jopt-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["--env", "prod", "--port", "443", "--tls"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/zone", "query": {"env": "prod"}, "status": 200, "body": "us-east"},
                {"method": "POST", "path": "/v1/register", "status": 200, "body": "reg-prod"},
            ],
        },
        {
            "id": "w33-java-jopt-cli-b",
            "family": "w33-java-jopt-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files1,
            "argv": ["--env", "dev", "--port", "9000"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/zone", "query": {"env": "dev"}, "status": 200, "body": "local-1"},
                {"method": "POST", "path": "/v1/register", "status": 200, "body": "reg-dev"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-jopt-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI multi-value comma-separated options + non-option args
    main_cli2 = r'''import net.sf.joptsimple.OptionParser;
import net.sf.joptsimple.OptionSet;
import net.sf.joptsimple.OptionSpec;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public class Main {
    public static void main(String[] args) throws Exception {
        OptionParser parser = new OptionParser();
        OptionSpec<String> tagSpec = parser.accepts("tags").withRequiredArg().ofType(String.class).withValuesSeparatedBy(',');
        OptionSet opts = parser.parse(args);
        List<String> tags = opts.valuesOf(tagSpec);
        String prefix = System.getenv("OUT_PREFIX");
        String out = prefix + ":" + String.join("|", tags) + ":rest=" + opts.nonOptionArguments().size();
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/tags.txt"), out + "\n", StandardCharsets.UTF_8);
        Files.deleteIfExists(Path.of("tmp/tags.lock"));
        System.out.println("JOPT_TAGS " + out);
    }
}
'''
    files2 = {**vendor_files, "Main.java": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-java-jopt-tags-a",
            "family": "w33-java-jopt-tags",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": ["--tags", "alpha,beta", "file1.txt", "file2.txt"],
            "stdin": "",
            "initialWorld": {"env": {"OUT_PREFIX": "A"}, "fs": {"tmp/tags.lock": "1"}},
        },
        {
            "id": "w33-java-jopt-tags-b",
            "family": "w33-java-jopt-tags",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files2,
            "argv": ["--tags", "gamma", "only.txt"],
            "stdin": "",
            "initialWorld": {"env": {"OUT_PREFIX": "B"}, "fs": {"tmp/tags.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-java-jopt-tags",
        features=["cli", "fs-unlink"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. f4b6a3/tsid-creator (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_tsid_creator() -> list[dict[str, Any]]:
    repo = "f4b6a3/tsid-creator"
    vendor_files, meta, oss_files = collect_repo_tree(
        "java", repo, "src/main/java", suffix=".java"
    )
    main_cli = r'''import com.github.f4b6a3.tsid.Tsid;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        String mode = args.length > 0 ? args[0] : "decode";
        String localTsid = Files.readString(Path.of("data/seed.tsid"), StandardCharsets.UTF_8).trim();
        String remote = AppHttp.get(base + "/v1/tsid?mode=" + mode).trim();
        Tsid tLocal = Tsid.from(localTsid);
        Tsid tRemote = "encode".equals(mode) ? Tsid.from(Long.parseLong(remote)) : Tsid.from(remote);
        String line = "local=" + tLocal.toLong() + "|remote=" + tRemote.toString() + "|cmp=" + Integer.signum(tLocal.compareTo(tRemote));
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/tsid.txt"), line + "\n", StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/tsid-ack", line).trim();
        Files.deleteIfExists(Path.of("locks/tsid.lock"));
        System.out.println("TSID_OK " + line + " ack=" + ack);
    }
}
'''
    files = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/seed.tsid": "01226N0640J7Q\n", "locks/tsid.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-java-tsid-cli-a",
            "family": "w33-java-tsid-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files,
            "argv": ["decode"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tsid", "query": {"mode": "decode"}, "status": 200, "body": "01226N0640J7R"},
                {"method": "POST", "path": "/v1/tsid-ack", "status": 200, "body": "ok-dec"},
            ],
        },
        {
            "id": "w33-java-tsid-cli-b",
            "family": "w33-java-tsid-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files,
            "argv": ["encode"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tsid", "query": {"mode": "encode"}, "status": 200, "body": "38352658567418871"},
                {"method": "POST", "path": "/v1/tsid-ack", "status": 200, "body": "ok-enc"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-java-tsid-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


# ---------------------------------------------------------------------------
# 6. tdebatty/java-string-similarity (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_string_similarity() -> list[dict[str, Any]]:
    repo = "tdebatty/java-string-similarity"
    vendor_files, meta, oss_files = read_repo_files(
        "java",
        repo,
        {
            "info/debatty/java/stringsimilarity/interfaces/StringDistance.java": "src/main/java/info/debatty/java/stringsimilarity/interfaces/StringDistance.java",
            "info/debatty/java/stringsimilarity/experimental/Sift4.java": "src/main/java/info/debatty/java/stringsimilarity/experimental/Sift4.java",
        },
    )
    main_cli = r'''import info.debatty.java.stringsimilarity.experimental.Sift4;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

public class Main {
    public static void main(String[] args) throws Exception {
        String base = System.getenv("API_BASE_URL");
        int maxOff = Integer.parseInt(System.getenv("MAX_OFFSET"));
        String localText = Files.readString(Path.of("data/ref.txt"), StandardCharsets.UTF_8).trim();
        String cand = AppHttp.get(base + "/v1/candidate").trim();

        Sift4 s4 = new Sift4();
        s4.setMaxOffset(maxOff);
        double dist = s4.distance(localText, cand);
        String out = String.format(Locale.US, "offset=%d dist=%.1f", maxOff, dist);
        Files.createDirectories(Path.of("out"));
        Files.writeString(Path.of("out/dist.txt"), out + "\n", StandardCharsets.UTF_8);
        String ack = AppHttp.post(base + "/v1/dist-ack", out).trim();
        Files.deleteIfExists(Path.of("locks/sift4.lock"));
        System.out.println("SIFT4_OK " + out + " ack=" + ack);
    }
}
'''
    files = {**vendor_files, "AppHttp.java": JAVA_HTTP_HELPER, "Main.java": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local", "MAX_OFFSET": "5"},
        "fs": {"data/ref.txt": "kubernetes-deployment-v2\n", "locks/sift4.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-java-sift4-cli-a",
            "family": "w33-java-sift4-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files,
            "argv": [],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/candidate", "status": 200, "body": "kubernetes-deployment-v3"},
                {"method": "POST", "path": "/v1/dist-ack", "status": 200, "body": "ok-close"},
            ],
        },
        {
            "id": "w33-java-sift4-cli-b",
            "family": "w33-java-sift4-cli",
            "language": "java",
            "executionKind": "cli",
            "entryFile": "Main.java",
            "files": files,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw, "env": {"API_BASE_URL": "http://api.local", "MAX_OFFSET": "2"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/candidate", "status": 200, "body": "docker-compose-service"},
                {"method": "POST", "path": "/v1/dist-ack", "status": 200, "body": "ok-far"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-java-sift4-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_java_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_ulid_creator())
    train.extend(_build_dotenv_java())
    train.extend(_build_exp4j())
    train.extend(_build_jopt_simple())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_tsid_creator())
    ev.extend(_build_string_similarity())
    return train, ev
