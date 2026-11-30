"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS Java 21+ Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. fangyidong/json-simple      (Pure-JDK JSON parser/DOM)           [4 tasks, 2 pairs, handover on pair 2]
  2. samskivert/jmustache        (Pure-JDK Mustache template engine)  [4 tasks, 2 pairs, handover on pair 2]
  3. apache/commons-cli          (Pure-JDK POSIX/GNU CLI parser)      [4 tasks, 2 pairs]
  4. kevinsawicki/http-request   (Real OSS HttpURLConnection client)  [4 tasks, 2 pairs]
  5. google/re2j                 (Pure-JDK linear-time regex engine)  [4 tasks, 2 pairs]
  6. square/javapoet             (Pure-JDK Java source codegen)       [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`java-messy-io`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. hjson/hjson-java            (Pure-JDK Hjson/JSON parser)         [4 tasks, 2 pairs, handover on pair 2]
  2. EsotericSoftware/yamlbeans  (Pure-JDK YAML parser/writer)        [4 tasks, 2 pairs]
  3. NanoHttpd/nanohttpd         (Pure-JDK HTTP ContentType/Cookies)  [2 tasks, 1 pair]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    verify_pair_divergence,
)

JAVA_HTTP_CLIENT = r"""import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class AppHttpClient {
    public static class Resp {
        public final int status;
        public final String body;
        public final int attempts;
        public Resp(int status, String body, int attempts) {
            this.status = status;
            this.body = body;
            this.attempts = attempts;
        }
    }

    private static final HttpClient CLIENT = HttpClient.newHttpClient();

    public static Resp request(String baseUrl, String method, String path, String authHeader, String payload) throws Exception {
        HttpRequest.Builder b = HttpRequest.newBuilder(URI.create(baseUrl + path));
        if (authHeader != null && !authHeader.isEmpty()) {
            b.header("Authorization", authHeader);
        }
        if ("POST".equalsIgnoreCase(method) || "PUT".equalsIgnoreCase(method)) {
            String body = payload == null ? "" : payload;
            b.header("Content-Type", "application/json");
            b.method(method.toUpperCase(), HttpRequest.BodyPublishers.ofString(body));
        } else {
            b.GET();
        }
        HttpResponse<String> r = CLIENT.send(b.build(), HttpResponse.BodyHandlers.ofString());
        return new Resp(r.statusCode(), r.body(), 1);
    }

    public static Resp getWithRetry(String baseUrl, String path, String authHeader, int maxAttempts) throws Exception {
        int cap = Math.max(1, maxAttempts);
        Resp last = new Resp(0, "", 0);
        int tries = 0;
        for (int i = 0; i < cap; i++) {
            tries++;
            Resp r = request(baseUrl, "GET", path, authHeader, null);
            last = new Resp(r.status, r.body, tries);
            if (r.status != 503 && r.status != 429) {
                break;
            }
        }
        return last;
    }
}
"""

JAVA_FS_STORE = r"""import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;

public class AppFsStore {
    public static String readText(String relPath) throws Exception {
        return Files.readString(Path.of(relPath), StandardCharsets.UTF_8);
    }

    public static void writeAtomic(String relPath, String content) throws Exception {
        Path p = Path.of(relPath);
        if (p.getParent() != null) {
            Files.createDirectories(p.getParent());
        }
        Path tmp = Path.of(relPath + ".tmp");
        Files.writeString(tmp, content, StandardCharsets.UTF_8);
        Files.move(tmp, p, StandardCopyOption.REPLACE_EXISTING);
    }

    public static void appendLine(String relPath, String line) throws Exception {
        Path p = Path.of(relPath);
        if (p.getParent() != null) {
            Files.createDirectories(p.getParent());
        }
        Files.writeString(p, line + "\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }

    public static void removeIfExists(String relPath) throws Exception {
        Files.deleteIfExists(Path.of(relPath));
    }
}
"""

JAVA_POLICY = r"""public class AppPolicy {
    public final String apiBase;
    public final String appEnv;
    public final String apiToken;
    public final int maxRetries;
    public final boolean strictMode;

    private AppPolicy(String apiBase, String appEnv, String apiToken, int maxRetries, boolean strictMode) {
        this.apiBase = apiBase;
        this.appEnv = appEnv;
        this.apiToken = apiToken;
        this.maxRetries = maxRetries;
        this.strictMode = strictMode;
    }

    public static AppPolicy load() {
        String base = envOr("API_BASE_URL", "http://127.0.0.1:80");
        String env = envOr("APP_ENV", "dev");
        String tok = envOr("API_TOKEN", "");
        int ret = Math.max(1, Integer.parseInt(envOr("MAX_RETRIES", "2")));
        String s = envOr("STRICT_MODE", "0");
        boolean strict = "1".equals(s) || "true".equalsIgnoreCase(s);
        return new AppPolicy(base, env, tok, ret, strict);
    }

    private static String envOr(String key, String fallback) {
        String v = System.getenv(key);
        return (v != null && !v.isEmpty()) ? v : fallback;
    }
}
"""

JAVA_REPORT = r"""public class AppReport {
    public static String kv(String key, Object val) {
        return key + "=" + String.valueOf(val) + "\n";
    }
}
"""


def _collect_java_pkg_files(
    repo_dir: Path,
    src_root: str,
    *,
    include_paths: list[str] | None = None,
    exclude_names: tuple[str, ...] = ("package-info.java", "module-info.java"),
    exclude_dirs: tuple[str, ...] = ("super",),
) -> dict[str, str]:
    root = repo_dir / src_root
    out: dict[str, str] = {}
    if include_paths is not None:
        for rel in include_paths:
            p = root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing Java OSS file: {p}")
            out[rel] = p.read_text(encoding="utf-8", errors="replace")
        return out
    for p in sorted(root.rglob("*.java")):
        if not p.is_file() or p.name in exclude_names or "Test" in p.name:
            continue
        rel = p.relative_to(root).as_posix()
        if any(f"/{d}/" in f"/{rel}" for d in exclude_dirs):
            continue
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _run_java_repo_specs(
    repo: str,
    src_root: str,
    family: str,
    main_java: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    include_paths: list[str] | None = None,
    extra_files: dict[str, str] | None = None,
    exclude_dirs: tuple[str, ...] = ("super",),
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo) as (repo_dir, oss_meta):
        oss_texts = _collect_java_pkg_files(repo_dir, src_root, include_paths=include_paths, exclude_dirs=exclude_dirs)
        files = {
            **oss_texts,
            **(extra_files or {}),
            "AppHttpClient.java": JAVA_HTTP_CLIENT,
            "AppFsStore.java": JAVA_FS_STORE,
            "AppPolicy.java": JAVA_POLICY,
            "AppReport.java": JAVA_REPORT,
            "Main.java": main_java,
        }
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "java",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "Main.java",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 45000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:java:{family}",
                    pair_id=pair["pair_id"],
                    pair_role=role,
                    features=[*(features or []), *(pair.get("features") or [])],
                    tier=5,
                    track=track,
                    benchmark=benchmark,
                    enable_handover=bool(pair.get("enable_handover", False)),
                    handover_summary=pair.get("handover_summary", ""),
                )
                pair_rows.append(row)
            verify_pair_divergence(pair_rows[0], pair_rows[1])
            rows.extend(pair_rows)
    return rows


# ---------------------------------------------------------------------------
# Wave 17A Java Training Builder (6 real OSS repos -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_java_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. fangyidong/json-simple — JSON API sync + auth refresh + atomic report
    jsimple_main = r"""import org.json.simple.JSONArray;
import org.json.simple.JSONObject;
import org.json.simple.parser.JSONParser;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String region = args.length > 0 ? args[0] : "us-east";
        JSONParser parser = new JSONParser();
        JSONObject localCfg = (JSONObject) parser.parse(AppFsStore.readText("config/budget.json"));
        long cap = ((Number) localCfg.get("cap")).longValue();

        String auth = pol.apiToken.isEmpty() ? "" : ("Bearer " + pol.apiToken);
        String path = "/v1/invoices?region=" + region + "&env=" + pol.appEnv;
        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, path, auth, pol.maxRetries);
        int tries = resp.attempts;
        if (resp.status == 401) {
            AppHttpClient.Resp ref = AppHttpClient.request(pol.apiBase, "POST", "/v1/auth/refresh", "", "{\"scope\":\"inv\"}");
            JSONObject refObj = (JSONObject) parser.parse(ref.body);
            auth = "Bearer " + refObj.get("token");
            resp = AppHttpClient.getWithRetry(pol.apiBase, path, auth, pol.maxRetries);
            tries += resp.attempts;
        }
        if (resp.status != 200) {
            AppFsStore.appendLine("wal/inv.log", "FAIL:" + resp.status);
            System.err.println("fetch failed status=" + resp.status);
            System.exit(4);
        }

        JSONObject root = (JSONObject) parser.parse(resp.body);
        JSONArray items = (JSONArray) root.get("items");
        long total = 0;
        int approved = 0;
        for (Object o : items) {
            JSONObject item = (JSONObject) o;
            long amt = ((Number) item.get("amount")).longValue();
            boolean active = Boolean.TRUE.equals(item.get("active"));
            if (active && total + amt <= cap) {
                total += amt;
                approved++;
            }
        }
        JSONObject out = new JSONObject();
        out.put("region", region);
        out.put("approved", approved);
        out.put("total", total);
        out.put("tries", tries);
        String json = out.toJSONString() + "\n";
        AppFsStore.writeAtomic("out/invoices.json", json);
        AppFsStore.removeIfExists("locks/inv.lock");
        AppHttpClient.Resp ack = AppHttpClient.request(pol.apiBase, "POST", "/v1/invoices/commit", auth, json);
        System.out.println("JSON_SIMPLE region=" + region + " approved=" + approved + " total=" + total + " ack=" + ack.status);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "fangyidong/json-simple",
            "src/main/java",
            "w17a-java-jsonsimple-invoices",
            jsimple_main,
            [
                {
                    "pair_id": "w17a-java-jsimple-pair-retry-auth",
                    "features": ["json-simple", "http-retry", "auth-refresh", "lock-unlink"],
                    "a": {
                        "id": "w17a-java-jsimple-retry-a",
                        "argv": ["eu-central"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "API_TOKEN": "tok-ok", "MAX_RETRIES": "3"},
                            "fs": {"config/budget.json": "{\"cap\":500}\n", "locks/inv.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/invoices", "query": {"region": "eu-central", "env": "prod"},
                                "headers": {"Authorization": "Bearer tok-ok"},
                                "responses": [
                                    {"status": 503, "body": "busy"},
                                    {"status": 200, "body": {"items": [{"amount": 200, "active": True}, {"amount": 250, "active": True}, {"amount": 100, "active": True}]}},
                                ],
                            },
                            {"method": "POST", "path": "/v1/invoices/commit", "status": 201, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-jsimple-auth-b",
                        "argv": ["eu-central"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "API_TOKEN": "tok-old", "MAX_RETRIES": "2"},
                            "fs": {"config/budget.json": "{\"cap\":500}\n", "locks/inv.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/invoices", "query": {"region": "eu-central", "env": "prod"}, "headers": {"Authorization": "Bearer tok-old"}, "status": 401, "body": {"error": "expired"}},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": {"token": "tok-new"}},
                            {"method": "GET", "path": "/v1/invoices", "query": {"region": "eu-central", "env": "prod"}, "headers": {"Authorization": "Bearer tok-new"}, "status": 200, "body": {"items": [{"amount": 120, "active": True}, {"amount": 300, "active": False}, {"amount": 80, "active": True}]}},
                            {"method": "POST", "path": "/v1/invoices/commit", "status": 201, "body": {"ok": True}},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-java-jsimple-pair-cap",
                    "enable_handover": True,
                    "handover_summary": "Parsed budget.json and fetched invoices via json-simple; commit approved subset under cap.",
                    "features": ["json-simple", "budget-cap"],
                    "a": {
                        "id": "w17a-java-jsimple-cap-hi-c",
                        "argv": ["us-west"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"},
                            "fs": {"config/budget.json": "{\"cap\":1000}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/invoices", "query": {"region": "us-west", "env": "stage"}, "status": 200, "body": {"items": [{"amount": 400, "active": True}, {"amount": 450, "active": True}]}},
                            {"method": "POST", "path": "/v1/invoices/commit", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-jsimple-cap-lo-d",
                        "argv": ["us-west"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"},
                            "fs": {"config/budget.json": "{\"cap\":500}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/invoices", "query": {"region": "us-west", "env": "stage"}, "status": 200, "body": {"items": [{"amount": 400, "active": True}, {"amount": 450, "active": True}]}},
                            {"method": "POST", "path": "/v1/invoices/commit", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["json-simple"],
        ))
    except Exception as exc:
        errors.append(f"java/json-simple: {exc}")

    # 2. samskivert/jmustache — Mustache template rendering from sandbox + HTTP vars
    jmustache_main = r"""import com.samskivert.mustache.Mustache;
import com.samskivert.mustache.Template;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String tplName = args.length > 0 ? args[0] : "release";
        String tplSrc = AppFsStore.readText("config/" + tplName + ".mustache");

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/tpl-vars?name=" + tplName, "", pol.maxRetries);
        if (resp.status != 200) {
            System.err.println("vars fetch failed " + resp.status);
            System.exit(4);
        }

        Map<String, Object> ctx = new LinkedHashMap<>();
        ctx.put("env", pol.appEnv);
        for (String line : resp.body.split("\n")) {
            int eq = line.indexOf('=');
            if (eq > 0) {
                String k = line.substring(0, eq).trim();
                String v = line.substring(eq + 1).trim();
                if ("true".equals(v) || "false".equals(v)) {
                    ctx.put(k, Boolean.parseBoolean(v));
                } else {
                    ctx.put(k, v);
                }
            }
        }
        Template tmpl = Mustache.compiler().defaultValue("N/A").compile(tplSrc);
        String rendered = tmpl.execute(ctx);
        AppFsStore.writeAtomic("out/rendered.txt", rendered);
        AppFsStore.removeIfExists("locks/render.lock");
        System.out.println("JMUSTACHE tpl=" + tplName + " len=" + rendered.length() + " tries=" + resp.attempts);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "samskivert/jmustache",
            "src/main/java",
            "w17a-java-jmustache-render",
            jmustache_main,
            [
                {
                    "pair_id": "w17a-java-jmustache-pair-sections",
                    "features": ["jmustache", "http-retry"],
                    "a": {
                        "id": "w17a-java-jmustache-canary-on-a",
                        "argv": ["deploy"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3"},
                            "fs": {"config/deploy.mustache": "App={{app}} Env={{env}}{{#canary}} [CANARY:{{pct}}%]{{/canary}}{{^canary}} [FULL]{{/canary}}\n", "locks/render.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/tpl-vars", "query": {"name": "deploy"},
                                "responses": [
                                    {"status": 503, "body": "wait"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "app=checkout\ncanary=true\npct=15\n"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-java-jmustache-canary-off-b",
                        "argv": ["deploy"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "MAX_RETRIES": "3"},
                            "fs": {"config/deploy.mustache": "App={{app}} Env={{env}}{{#canary}} [CANARY:{{pct}}%]{{/canary}}{{^canary}} [FULL]{{/canary}}\n", "locks/render.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tpl-vars", "query": {"name": "deploy"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "app=checkout\ncanary=false\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-java-jmustache-pair-escape",
                    "enable_handover": True,
                    "handover_summary": "Loaded deploy.mustache and remote context via jmustache; render HTML-escaped vs raw output.",
                    "features": ["jmustache", "html-escape"],
                    "a": {
                        "id": "w17a-java-jmustache-esc-c",
                        "argv": ["notice"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"},
                            "fs": {"config/notice.mustache": "Title={{title}} Owner={{owner}}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tpl-vars", "query": {"name": "notice"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "title=A&B<1>\nowner=ops\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-jmustache-default-d",
                        "argv": ["notice"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage"},
                            "fs": {"config/notice.mustache": "Title={{title}} Owner={{owner}}\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tpl-vars", "query": {"name": "notice"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "title=Clean\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["samskivert-jmustache"],
        ))
    except Exception as exc:
        errors.append(f"java/jmustache: {exc}")

    # 3. apache/commons-cli — Real CLI flag parser + HTTP job trigger + WAL
    cli_main = r"""import org.apache.commons.cli.*;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        Options opts = new Options();
        opts.addOption("q", "queue", true, "Queue name");
        opts.addOption("m", "max", true, "Max items");
        opts.addOption("d", "dry-run", false, "Dry run");

        CommandLineParser parser = new DefaultParser();
        CommandLine cmd = parser.parse(opts, args);
        String queue = cmd.getOptionValue("queue", "default");
        int max = Integer.parseInt(cmd.getOptionValue("max", "5"));
        boolean dry = cmd.hasOption("dry-run");

        String raw = AppFsStore.readText("data/tasks.txt").trim();
        String[] lines = raw.isEmpty() ? new String[0] : raw.split("\n");
        int take = Math.min(lines.length, max);

        int ackStatus = 0;
        if (!dry) {
            String payload = "{\"queue\":\"" + queue + "\",\"count\":" + take + "}";
            AppHttpClient.Resp ack = AppHttpClient.request(pol.apiBase, "POST", "/v1/jobs/run", "", payload);
            ackStatus = ack.status;
            AppFsStore.removeIfExists("locks/jobs.lock");
        }
        AppFsStore.writeAtomic("out/run.txt", AppReport.kv("queue", queue) + AppReport.kv("take", take) + AppReport.kv("dry", dry) + AppReport.kv("ack", ackStatus));
        System.out.println("COMMONS_CLI queue=" + queue + " take=" + take + " dry=" + dry + " ack=" + ackStatus);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "apache/commons-cli",
            "src/main/java",
            "w17a-java-commons-cli-runner",
            cli_main,
            [
                {
                    "pair_id": "w17a-java-cli-pair-dry",
                    "features": ["commons-cli", "http-post", "lock-unlink"],
                    "a": {
                        "id": "w17a-java-cli-live-a",
                        "argv": ["-q", "ingest", "-m", "2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tasks.txt": "t1\nt2\nt3\n", "locks/jobs.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/jobs/run", "status": 202, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-cli-dry-b",
                        "argv": ["-q", "ingest", "-m", "2", "--dry-run"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tasks.txt": "t1\nt2\nt3\n", "locks/jobs.lock": "1"},
                        },
                        "httpFixtures": [],
                    },
                },
                {
                    "pair_id": "w17a-java-cli-pair-max",
                    "features": ["commons-cli"],
                    "a": {
                        "id": "w17a-java-cli-max1-c",
                        "argv": ["--queue", "mail", "--max", "1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tasks.txt": "m1\nm2\nm3\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/jobs/run", "status": 200, "body": {"ok": True}},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-cli-max5-d",
                        "argv": ["--queue", "mail", "--max", "5"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tasks.txt": "m1\nm2\nm3\n"},
                        },
                        "httpFixtures": [
                            {"method": "POST", "path": "/v1/jobs/run", "status": 200, "body": {"ok": True}},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["apache-commons-cli"],
        ))
    except Exception as exc:
        errors.append(f"java/commons-cli: {exc}")

    # 4. kevinsawicki/http-request — Real OSS Java HTTP client hitting _RecordingHttpProxy directly!
    kreq_main = r"""import com.github.kevinsawicki.http.HttpRequest;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String service = args.length > 0 ? args[0] : "auth";
        String token = AppFsStore.readText("config/token.txt").trim();

        int code = 0;
        String body = "";
        int tries = 0;
        for (int i = 0; i < pol.maxRetries; i++) {
            tries++;
            HttpRequest req = HttpRequest.get(pol.apiBase + "/v1/health?svc=" + service)
                .header("Authorization", "Bearer " + token);
            code = req.code();
            body = req.body();
            if (code != 503 && code != 429) break;
        }
        String status = (code == 200 && body.contains("UP")) ? "HEALTHY" : "UNHEALTHY";
        AppFsStore.writeAtomic("out/health.txt", AppReport.kv("svc", service) + AppReport.kv("code", code) + AppReport.kv("status", status) + AppReport.kv("tries", tries));
        if ("HEALTHY".equals(status)) {
            AppFsStore.removeIfExists("locks/health.lock");
        } else {
            AppFsStore.appendLine("wal/alerts.log", service + ":" + code);
        }
        System.out.println("HTTP_REQ_OSS svc=" + service + " code=" + code + " status=" + status + " tries=" + tries);
        if (!"HEALTHY".equals(status) && pol.strictMode) {
            System.exit(6);
        }
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "kevinsawicki/http-request",
            "lib/src/main/java",
            "w17a-java-httprequest-probe",
            kreq_main,
            [
                {
                    "pair_id": "w17a-java-kreq-pair-retry",
                    "features": ["kevinsawicki-http-request", "http-retry", "lock-unlink"],
                    "a": {
                        "id": "w17a-java-kreq-up-a",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3", "STRICT_MODE": "1"},
                            "fs": {"config/token.txt": "k123\n", "locks/health.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/health", "query": {"svc": "billing"},
                                "headers": {"Authorization": "Bearer k123"},
                                "responses": [
                                    {"status": 503, "body": "starting"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "UP:ok"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-java-kreq-down-b",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2", "STRICT_MODE": "1"},
                            "fs": {"config/token.txt": "k123\n", "locks/health.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/health", "query": {"svc": "billing"}, "headers": {"Authorization": "Bearer k123"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "DEGRADED:db"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-java-kreq-pair-auth",
                    "features": ["kevinsawicki-http-request", "auth-header"],
                    "a": {
                        "id": "w17a-java-kreq-auth-ok-c",
                        "argv": ["search"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/token.txt": "good-tok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/health", "query": {"svc": "search"}, "headers": {"Authorization": "Bearer good-tok"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "UP"},
                            {"method": "GET", "path": "/v1/health", "query": {"svc": "search"}, "status": 403, "body": "forbidden"},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-kreq-auth-403-d",
                        "argv": ["search"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/token.txt": "bad-tok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/health", "query": {"svc": "search"}, "headers": {"Authorization": "Bearer good-tok"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "UP"},
                            {"method": "GET", "path": "/v1/health", "query": {"svc": "search"}, "status": 403, "body": "forbidden"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["kevinsawicki-http-request"],
        ))
    except Exception as exc:
        errors.append(f"java/http-request: {exc}")

    # 5. google/re2j — Linear-time regex redaction of sandbox logs with HTTP rule policy
    re2j_main = r"""import com.google.re2j.Matcher;
import com.google.re2j.Pattern;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String profile = args.length > 0 ? args[0] : "pii";
        String logText = AppFsStore.readText("data/app.log");

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/redact-rule?profile=" + profile, "", pol.maxRetries);
        if (resp.status != 200) {
            System.exit(4);
        }
        String regex = resp.body.trim();
        Pattern pat = Pattern.compile(regex);
        Matcher m = pat.matcher(logText);
        int matches = 0;
        while (m.find()) matches++;
        String redacted = pat.matcher(logText).replaceAll("[REDACTED]");

        AppFsStore.writeAtomic("out/sanitized.log", redacted);
        AppFsStore.appendLine("wal/redact.log", profile + ":" + matches);
        System.out.println("RE2J_REDACT profile=" + profile + " matches=" + matches + " tries=" + resp.attempts);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "google/re2j",
            "java",
            "w17a-java-re2j-redactor",
            re2j_main,
            [
                {
                    "pair_id": "w17a-java-re2j-pair-rules",
                    "features": ["re2j", "regex-redaction", "wal-append"],
                    "a": {
                        "id": "w17a-java-re2j-email-a",
                        "argv": ["email"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/app.log": "user=alice@example.com card=4111-2222 ip=10.0.0.1\nuser=bob@test.org ok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/redact-rule", "query": {"profile": "email"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "[a-z]+@[a-z]+\\.[a-z]+"},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-re2j-card-b",
                        "argv": ["card"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/app.log": "user=alice@example.com card=4111-2222 ip=10.0.0.1\nuser=bob@test.org ok\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/redact-rule", "query": {"profile": "card"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "[0-9]{4}-[0-9]{4}"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-java-re2j-pair-retry",
                    "features": ["re2j", "http-retry"],
                    "a": {
                        "id": "w17a-java-re2j-tok-c",
                        "argv": ["token"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/app.log": "tok=sk_live_9981 tok=sk_test_1122\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/redact-rule", "query": {"profile": "token"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "sk_live_[0-9]+"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-java-re2j-alltok-d",
                        "argv": ["token"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/app.log": "tok=sk_live_9981 tok=sk_test_1122\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/redact-rule", "query": {"profile": "token"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "sk_[a-z]+_[0-9]+"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            extra_files={
                "org/jspecify/annotations/NullMarked.java": "package org.jspecify.annotations;\nimport java.lang.annotation.*;\n@Target({ElementType.TYPE, ElementType.PACKAGE})\n@Retention(RetentionPolicy.RUNTIME)\npublic @interface NullMarked {}\n",
                "org/jspecify/annotations/Nullable.java": "package org.jspecify.annotations;\nimport java.lang.annotation.*;\n@Target({ElementType.TYPE_USE, ElementType.PARAMETER, ElementType.METHOD, ElementType.FIELD})\n@Retention(RetentionPolicy.RUNTIME)\npublic @interface Nullable {}\n",
            },
            features=["google-re2j"],
        ))
    except Exception as exc:
        errors.append(f"java/re2j: {exc}")

    # 6. square/javapoet — Real Java source generator emitting DTO files from HTTP schema
    poet_main = r"""import com.squareup.javapoet.*;
import javax.lang.model.element.Modifier;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String entity = args.length > 0 ? args[0] : "Order";
        String pkg = AppFsStore.readText("config/package.txt").trim();

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/schema?entity=" + entity, "", pol.maxRetries);
        if (resp.status != 200) System.exit(4);

        TypeSpec.Builder tb = TypeSpec.classBuilder(entity + "Dto")
            .addModifiers(Modifier.PUBLIC, Modifier.FINAL);
        int fields = 0;
        for (String line : resp.body.split("\n")) {
            String[] parts = line.trim().split(":");
            if (parts.length != 2) continue;
            Class<?> ty = "int".equals(parts[1]) ? int.class : ("long".equals(parts[1]) ? long.class : String.class);
            tb.addField(FieldSpec.builder(ty, parts[0], Modifier.PUBLIC, Modifier.FINAL).build());
            fields++;
        }
        JavaFile jf = JavaFile.builder(pkg, tb.build()).build();
        String code = jf.toString();
        AppFsStore.writeAtomic("out/" + entity + "Dto.java", code);
        AppFsStore.removeIfExists("locks/gen.lock");
        System.out.println("JAVAPOET entity=" + entity + " fields=" + fields + " bytes=" + code.length());
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "square/javapoet",
            "src/main/java",
            "w17a-java-javapoet-codegen",
            poet_main,
            [
                {
                    "pair_id": "w17a-java-poet-pair-schema",
                    "features": ["javapoet", "codegen", "lock-unlink"],
                    "a": {
                        "id": "w17a-java-poet-order-a",
                        "argv": ["Order"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/package.txt": "com.acme.dto\n", "locks/gen.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schema", "query": {"entity": "Order"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "id:long\nsku:String\nqty:int\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-poet-user-b",
                        "argv": ["User"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/package.txt": "com.acme.dto\n", "locks/gen.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schema", "query": {"entity": "User"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "uid:long\nemail:String\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-java-poet-pair-pkg",
                    "features": ["javapoet", "codegen"],
                    "a": {
                        "id": "w17a-java-poet-v1-c",
                        "argv": ["Event"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/package.txt": "io.events.v1\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schema", "query": {"entity": "Event"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "seq:long\nkind:String\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-java-poet-v2-d",
                        "argv": ["Event"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/package.txt": "io.events.v2\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/schema", "query": {"entity": "Event"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "seq:long\nkind:String\npriority:int\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["square-javapoet"],
        ))
    except Exception as exc:
        errors.append(f"java/javapoet: {exc}")

    if errors:
        print(f"[wave17a-java] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`java-messy-io`, 3 DISJOINT OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_java_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. hjson/hjson-java — Human-JSON config + HTTP overlay merger (4 tasks, 2 pairs)
    hjson_main = r"""import org.hjson.*;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String svc = args.length > 0 ? args[0] : "api";
        JsonObject base = JsonValue.readHjson(AppFsStore.readText("config/app.hjson")).asObject();

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/hjson-overlay?svc=" + svc, "", pol.maxRetries);
        if (resp.status == 200) {
            JsonObject ov = JsonValue.readHjson(resp.body).asObject();
            for (JsonObject.Member m : ov) {
                base.set(m.getName(), m.getValue());
            }
        }
        int workers = base.getInt("workers", 1);
        boolean tls = base.getBoolean("tls", false);
        String jsonOut = base.toString(Stringify.PLAIN) + "\n";
        AppFsStore.writeAtomic("out/resolved.json", jsonOut);
        AppFsStore.removeIfExists("locks/hjson.lock");
        AppHttpClient.Resp ack = AppHttpClient.request(pol.apiBase, "POST", "/v1/hjson/ack", "", jsonOut);
        System.out.println("HJSON svc=" + svc + " workers=" + workers + " tls=" + tls + " ack=" + ack.status);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "hjson/hjson-java",
            "src/main",
            "rpbv2-java-hjson-overlay",
            hjson_main,
            [
                {
                    "pair_id": "rpbv2-java-hjson-pair-overlay",
                    "features": ["hjson", "http-retry", "http-post"],
                    "a": {
                        "id": "rpbv2-java-hjson-prod-a",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/app.hjson": "{\n  # local defaults\n  workers: 2\n  tls: false\n}\n", "locks/hjson.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/hjson-overlay", "query": {"svc": "gateway"},
                                "responses": [{"status": 503, "body": "busy"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "{ workers: 8, tls: true }"}],
                            },
                            {"method": "POST", "path": "/v1/hjson/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-java-hjson-dev-b",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/app.hjson": "{\n  # local defaults\n  workers: 2\n  tls: false\n}\n", "locks/hjson.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/hjson-overlay", "query": {"svc": "gateway"}, "status": 404, "body": "none"},
                            {"method": "POST", "path": "/v1/hjson/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-java-hjson-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Parsed app.hjson via hjson-java and fetched remote Hjson overlay; emit resolved.json and POST ack.",
                    "features": ["hjson"],
                    "a": {
                        "id": "rpbv2-java-hjson-scale4-c",
                        "argv": ["worker"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/app.hjson": "{ workers: 4, tls: true }\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/hjson-overlay", "query": {"svc": "worker"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "{ workers: 12 }"},
                            {"method": "POST", "path": "/v1/hjson/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-java-hjson-scale1-d",
                        "argv": ["worker"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/app.hjson": "{ workers: 4, tls: true }\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/hjson-overlay", "query": {"svc": "worker"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "{ workers: 1, tls: false }"},
                            {"method": "POST", "path": "/v1/hjson/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="java-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["hjson-java"],
        ))
    except Exception as exc:
        errors.append(f"bench-java/hjson: {exc}")

    # 2. EsotericSoftware/yamlbeans — YAML config reader + HTTP patch + WAL (4 tasks, 2 pairs)
    yaml_main = r"""import com.esotericsoftware.yamlbeans.YamlReader;
import java.util.*;

public class Main {
    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String env = args.length > 0 ? args[0] : pol.appEnv;
        Map<String, Object> localMap = (Map<String, Object>) new YamlReader(AppFsStore.readText("config/routes.yaml")).read();

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/routes-yaml?env=" + env, "", pol.maxRetries);
        if (resp.status == 200) {
            Map<String, Object> remoteMap = (Map<String, Object>) new YamlReader(resp.body).read();
            if (remoteMap != null) localMap.putAll(remoteMap);
        }

        List<String> keys = new ArrayList<>(localMap.keySet());
        Collections.sort(keys);
        StringBuilder sb = new StringBuilder();
        for (String k : keys) {
            sb.append(k).append("=").append(localMap.get(k)).append("\n");
        }
        AppFsStore.writeAtomic("out/routes.txt", sb.toString());
        AppFsStore.appendLine("wal/routes.log", env + ":" + keys.size());
        System.out.println("YAMLBEANS env=" + env + " routes=" + keys.size() + " tries=" + resp.attempts);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "EsotericSoftware/yamlbeans",
            "src",
            "rpbv2-java-yamlbeans-routes",
            yaml_main,
            [
                {
                    "pair_id": "rpbv2-java-yaml-pair-merge",
                    "features": ["yamlbeans", "wal-append"],
                    "a": {
                        "id": "rpbv2-java-yaml-add-a",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/routes.yaml": "api: http://svc-a:80\nauth: http://svc-b:80\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/routes-yaml", "query": {"env": "prod"}, "status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "billing: http://svc-c:80\napi: http://svc-a-v2:80\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-java-yaml-keep-b",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/routes.yaml": "api: http://svc-a:80\nauth: http://svc-b:80\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/routes-yaml", "query": {"env": "prod"}, "status": 404, "body": "none"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-java-yaml-pair-retry",
                    "features": ["yamlbeans", "http-retry"],
                    "a": {
                        "id": "rpbv2-java-yaml-retry-c",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/routes.yaml": "web: http://w1\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/routes-yaml", "query": {"env": "stage"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "edge: http://e1\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-java-yaml-fail-d",
                        "argv": ["stage"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"config/routes.yaml": "web: http://w1\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/routes-yaml", "query": {"env": "stage"}, "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="java-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["yamlbeans"],
        ))
    except Exception as exc:
        errors.append(f"bench-java/yamlbeans: {exc}")

    # 3. NanoHttpd/nanohttpd — Pure-JDK HTTP ContentType/Cookie parsing + HTTP probe (2 tasks, 1 pair)
    nano_main = r"""import org.nanohttpd.protocols.http.content.ContentType;
import org.nanohttpd.protocols.http.content.Cookie;
import org.nanohttpd.protocols.http.content.CookieHandler;
import java.util.*;

public class Main {
    public static void main(String[] args) throws Exception {
        AppPolicy pol = AppPolicy.load();
        String sid = args.length > 0 ? args[0] : "s1";
        String rawHdr = AppFsStore.readText("config/content_type.txt").trim();
        ContentType ct = new ContentType(rawHdr);

        AppHttpClient.Resp resp = AppHttpClient.getWithRetry(pol.apiBase, "/v1/session?id=" + sid, "", pol.maxRetries);
        Map<String, String> hdrs = new HashMap<>();
        hdrs.put("cookie", resp.body.trim());
        CookieHandler ch = new CookieHandler(hdrs);
        String role = ch.read("role");
        if (role == null) role = "guest";

        String out = AppReport.kv("mime", ct.getContentType())
            + AppReport.kv("encoding", ct.getEncoding())
            + AppReport.kv("role", role);
        AppFsStore.writeAtomic("out/session.txt", out);
        AppFsStore.removeIfExists("locks/sess.lock");
        System.out.println("NANOHTTPD mime=" + ct.getContentType() + " enc=" + ct.getEncoding() + " role=" + role);
    }
}
"""
    try:
        all_rows.extend(_run_java_repo_specs(
            "NanoHttpd/nanohttpd",
            "core/src/main/java",
            "rpbv2-java-nanohttpd-session",
            nano_main,
            [
                {
                    "pair_id": "rpbv2-java-nano-pair-cookie",
                    "features": ["nanohttpd", "cookie-parse", "content-type"],
                    "a": {
                        "id": "rpbv2-java-nano-admin-a",
                        "argv": ["s10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/content_type.txt": "application/json; charset=UTF-8\n", "locks/sess.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/session", "query": {"id": "s10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "role=admin; theme=dark"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-java-nano-guest-b",
                        "argv": ["s10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/content_type.txt": "text/plain; charset=ISO-8859-1\n", "locks/sess.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/session", "query": {"id": "s10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "theme=light"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="java-messy-io",
            benchmark="real-polyglot-bench-v2",
            features=["nanohttpd"],
        ))
    except Exception as exc:
        errors.append(f"bench-java/nanohttpd: {exc}")

    if errors:
        print(f"[bench-v2-java] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
