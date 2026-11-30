"""Tracks 3, 4, 5 — `java-native`, `rust-native`, and `c-native` (20 tasks & 6 pairs each).

Every family, source file, and task is brand new and strictly disjoint from Wave 9B / Stage 12 / RealExecBench v1.
"""

from __future__ import annotations

import hashlib
from typing import Any

from tinker_multilang.execution import export_multilang_example


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ml_task(
    tid: str,
    family: str,
    language: str,
    track: str,
    *,
    source: str | None = None,
    files: dict[str, str] | None = None,
    entry_file: str | None = None,
    entry: str | None = None,
    args: list[Any] | None = None,
    execution_kind: str = "function",
    argv: list[str] | None = None,
    stdin: str = "",
    world_mode: str = "scripted",
    initial_world: dict[str, Any] | None = None,
    fixture_calls: list[dict[str, Any]] | None = None,
    batch_reads: bool = False,
    features: list[str] | None = None,
    tier: int = 3,
    pair_id: str | None = None,
    category: str = "pure",
) -> dict[str, Any]:
    feats = sorted(set([language, "polyglot-bench-v1", track, category, *(features or [])]))
    if pair_id:
        feats = sorted(set([*feats, "causal-pair"]))
    t: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": language,
        "executionKind": execution_kind,
        "worldMode": world_mode,
        "features": feats,
        "tier": tier,
        "metadata": {
            "track": track,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "language": language,
            "category": category,
            "features": feats,
            "tier": tier,
        },
    }
    if source is not None:
        t["source"] = source
    if files is not None:
        t["files"] = files
        t["entryFile"] = entry_file
    if entry is not None:
        t["entry"] = entry
    if execution_kind == "cli":
        t["argv"] = list(argv or [])
        t["stdin"] = stdin
    else:
        t["args"] = list(args or [])
    if world_mode == "stateful":
        t["initialWorld"] = initial_world or {}
        if batch_reads:
            t["batchReads"] = True
    if fixture_calls:
        t["fixture"] = {"calls": fixture_calls}
    return t


# =============================================================================
# Track 3: java-native (20 tasks, 6 causal pairs)
# =============================================================================

def build_java_track_specs() -> list[dict[str, Any]]:
    track = "java-native"
    tasks: list[dict[str, Any]] = []

    # 1. OOP / Inheritance & Dynamic Dispatch (3 tasks: 1 pair + 1 singleton)
    for side, use_peak in (("peak", True), ("flat", False)):
        plan_expr = "new PeakTariff(baseCents, surgePct)" if use_peak else "new TariffPlan(baseCents)"
        src = f"""public class Solution {{
    static class TariffPlan {{
        final int baseCents;
        TariffPlan(int baseCents) {{ this.baseCents = baseCents; }}
        int unitPrice(int hour) {{ return baseCents; }}
        int quote(int[] hours) {{
            int total = 0;
            for (int h : hours) total += unitPrice(h);
            return total;
        }}
    }}
    static class PeakTariff extends TariffPlan {{
        final int surgePct;
        PeakTariff(int baseCents, int surgePct) {{
            super(baseCents);
            this.surgePct = surgePct;
        }}
        @Override
        int unitPrice(int hour) {{
            int p = super.unitPrice(hour);
            return (hour >= 17 && hour <= 20) ? (p * (100 + surgePct)) / 100 : p;
        }}
    }}
    public static int run(int[] hours, int baseCents, int surgePct) {{
        TariffPlan plan = {plan_expr};
        return plan.quote(hours);
    }}
}}
"""
        tasks.append(_ml_task(
            f"peb-java-oop-tariff-{side}", "peb-java-tariff-hierarchy", "java", track,
            source=src, entry="Solution.run", args=[[9, 18, 19, 22], 200, 35],
            features=["oop", "inheritance", "dynamic-dispatch"], tier=3,
            pair_id="peb-java-pair-oop-tariff", category="oop",
        ))

    tasks.append(_ml_task(
        "peb-java-oop-super-chain", "peb-java-tariff-hierarchy", "java", track,
        source="""public class Solution {
    static abstract class Meter {
        abstract int factor();
        int measure(int raw) { return raw * factor(); }
    }
    static class BaseMeter extends Meter {
        int factor() { return 2; }
    }
    static class BoostMeter extends BaseMeter {
        @Override int factor() { return super.factor() + 3; }
        @Override int measure(int raw) { return super.measure(raw) + 7; }
    }
    public static int run(int x) {
        Meter m = new BoostMeter();
        return m.measure(x);
    }
}
""",
        entry="Solution.run", args=[14],
        features=["oop", "abstract-class", "super"], tier=3, category="oop",
    ))

    # 2. Collections & Generics (3 tasks: 1 pair + 1 singleton)
    for side, access_order in (("access", "true"), ("insert", "false")):
        src = f"""import java.util.*;

public class Solution {{
    static class BoundedCache<K, V> extends LinkedHashMap<K, V> {{
        private final int cap;
        BoundedCache(int cap) {{
            super(16, 0.75f, {access_order});
            this.cap = cap;
        }}
        @Override
        protected boolean removeEldestEntry(Map.Entry<K, V> eldest) {{
            return size() > cap;
        }}
    }}
    public static String run(String[] ops, int cap) {{
        BoundedCache<String, Integer> cache = new BoundedCache<>(cap);
        int hits = 0;
        for (int i = 0; i < ops.length; i++) {{
            String op = ops[i];
            if (op.startsWith("G:")) {{
                String k = op.substring(2);
                if (cache.get(k) != null) hits++;
            }} else if (op.startsWith("P:")) {{
                String k = op.substring(2);
                cache.put(k, i);
            }}
        }}
        StringBuilder sb = new StringBuilder();
        sb.append(hits).append("|");
        for (String k : cache.keySet()) sb.append(k).append(",");
        return sb.toString();
    }}
}}
"""
        tasks.append(_ml_task(
            f"peb-java-coll-lru-{side}", "peb-java-lru-window", "java", track,
            source=src, entry="Solution.run",
            args=[["P:a", "P:b", "G:a", "P:c", "G:b", "P:d"], 2],
            features=["collections", "generics", "linkedhashmap"], tier=4,
            pair_id="peb-java-pair-lru-order", category="collections",
        ))

    tasks.append(_ml_task(
        "peb-java-coll-pq-generics", "peb-java-priority-merge", "java", track,
        source="""import java.util.*;

public class Solution {
    static class TaskItem<T extends Comparable<T>> implements Comparable<TaskItem<T>> {
        final int prio;
        final T label;
        TaskItem(int prio, T label) { this.prio = prio; this.label = label; }
        @Override
        public int compareTo(TaskItem<T> o) {
            int c = Integer.compare(this.prio, o.prio);
            return c != 0 ? c : this.label.compareTo(o.label);
        }
    }
    public static String run(int[] prios, String[] labels) {
        PriorityQueue<TaskItem<String>> pq = new PriorityQueue<>();
        for (int i = 0; i < prios.length; i++) pq.add(new TaskItem<>(prios[i], labels[i]));
        StringBuilder sb = new StringBuilder();
        while (!pq.isEmpty()) {
            TaskItem<String> it = pq.poll();
            if (sb.length() > 0) sb.append(";");
            sb.append(it.label).append("=").append(it.prio);
        }
        return sb.toString();
    }
}
""",
        entry="Solution.run", args=[[3, 1, 3, 2], ["zeta", "beta", "alpha", "gamma"]],
        features=["collections", "generics", "priority-queue"], tier=3, category="collections",
    ))

    # 3. try/catch/finally (3 tasks: 1 pair + 1 singleton)
    for side, finally_returns in (("override", True), ("preserve", False)):
        fin_stmt = "return acc + 100;" if finally_returns else "acc += 100;"
        src = f"""public class Solution {{
    public static int run(int x) {{
        int acc = 5;
        try {{
            acc += x;
            if (x < 0) throw new IllegalArgumentException("neg");
            return acc * 2;
        }} catch (IllegalArgumentException e) {{
            acc += 11;
            return acc;
        }} finally {{
            {fin_stmt}
        }}
    }}
}}
"""
        tasks.append(_ml_task(
            f"peb-java-finally-{side}", "peb-java-finally-semantics", "java", track,
            source=src, entry="Solution.run", args=[-4],
            features=["exceptions", "finally"], tier=4,
            pair_id="peb-java-pair-finally-return", category="exceptions",
        ))

    tasks.append(_ml_task(
        "peb-java-try-nested-rethrow", "peb-java-finally-semantics", "java", track,
        source="""public class Solution {
    public static String run(int[] vals) {
        StringBuilder log = new StringBuilder();
        for (int v : vals) {
            try {
                try {
                    if (v == 0) throw new ArithmeticException("zero");
                    if (v < 0) throw new IllegalStateException("neg");
                    log.append("OK:").append(120 / v).append("|");
                } catch (ArithmeticException e) {
                    log.append("AE|");
                } finally {
                    log.append("F1|");
                }
            } catch (IllegalStateException e) {
                log.append("ISE|");
            }
        }
        return log.toString();
    }
}
""",
        entry="Solution.run", args=[[6, 0, -2, 4]],
        features=["exceptions", "nested-try", "finally"], tier=4, category="exceptions",
    ))

    # 4. Reference Aliasing vs Deep Copy (2 singletons)
    tasks.extend([
        _ml_task(
            "peb-java-alias-row-shared", "peb-java-matrix-alias", "java", track,
            source="""public class Solution {
    public static int run(int delta) {
        int[] seed = new int[]{2, 4, 6};
        int[][] grid = new int[][]{seed, seed, seed.clone()};
        grid[0][1] += delta;
        grid[2][1] += delta * 2;
        int sum = 0;
        for (int[] row : grid) {
            for (int v : row) sum += v;
        }
        return sum;
    }
}
""",
            entry="Solution.run", args=[5],
            features=["aliasing", "arrays", "clone"], tier=4, category="aliasing",
        ),
        _ml_task(
            "peb-java-alias-box-swap", "peb-java-matrix-alias", "java", track,
            source="""public class Solution {
    static class Counter { int val; Counter(int v) { this.val = v; } }
    static void mutate(Counter a, Counter b) {
        a.val += b.val;
        Counter tmp = a;
        a = b;
        a.val *= 2;
        tmp.val += 1;
    }
    public static int run(int x, int y) {
        Counter c1 = new Counter(x);
        Counter c2 = new Counter(y);
        mutate(c1, c2);
        return c1.val * 100 + c2.val;
    }
}
""",
            entry="Solution.run", args=[7, 3],
            features=["aliasing", "object-reference"], tier=3, category="aliasing",
        ),
    ])

    # 5. Multi-File Packages (code.load) (3 tasks: 1 pair + 1 singleton)
    for side, round_up in (("ceil", True), ("floor", False)):
        surcharge_expr = "(kg + 4) / 5 * 12" if round_up else "(kg / 5) * 12"
        files = {
            "freight/Solution.java": """package freight;

public class Solution {
    public static int run(int[] weightsKg, int zone) {
        int total = 0;
        for (int w : weightsKg) {
            total += RateCard.parcelFee(w, zone);
        }
        return Manifest.applyHandling(total, weightsKg.length);
    }
}
""",
            "freight/RateCard.java": f"""package freight;

public class RateCard {{
    public static int parcelFee(int kg, int zone) {{
        int base = 15 + zone * 7;
        return base + ({surcharge_expr});
    }}
}}
""",
            "freight/Manifest.java": """package freight;

public class Manifest {
    public static int applyHandling(int subtotal, int count) {
        int fee = count >= 3 ? 25 : 10;
        return subtotal + fee;
    }
}
""",
        }
        tasks.append(_ml_task(
            f"peb-java-mf-freight-{side}", "peb-java-freight-package", "java", track,
            files=files, entry_file="freight/Solution.java", entry="Solution.run",
            args=[[6, 12, 3], 2],
            features=["multifile", "code-load", "package"], tier=4,
            pair_id="peb-java-pair-mf-freight", category="multifile",
        ))

    tasks.append(_ml_task(
        "peb-java-mf-vessel-route", "peb-java-vessel-package", "java", track,
        files={
            "nautical/Solution.java": """package nautical;

public class Solution {
    public static int run(int[] legsNm, int headwindKt) {
        int mins = 0;
        for (int leg : legsNm) {
            mins += SpeedModel.legMinutes(leg, headwindKt);
        }
        return mins + PortRules.pilotDelay(legsNm.length);
    }
}
""",
            "nautical/SpeedModel.java": """package nautical;

public class SpeedModel {
    public static int legMinutes(int nm, int headwindKt) {
        int effKnots = Math.max(4, 16 - headwindKt);
        return (nm * 60) / effKnots;
    }
}
""",
            "nautical/PortRules.java": """package nautical;

public class PortRules {
    public static int pilotDelay(int stops) {
        return stops * 15;
    }
}
""",
        },
        entry_file="nautical/Solution.java", entry="Solution.run",
        args=[[24, 36], 4],
        features=["multifile", "code-load", "package"], tier=4, category="multifile",
    ))

    # 6. CLI (executionKind: "cli") (2 tasks: 1 pair)
    cli_src = """import java.io.*;

public class Main {
    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: ini <section>");
            System.exit(2);
        }
        String want = "[" + args[0] + "]";
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        boolean inSec = false;
        int matched = 0;
        String line;
        while ((line = br.readLine()) != null) {
            String t = line.trim();
            if (t.isEmpty() || t.startsWith("#")) continue;
            if (t.startsWith("[") && t.endsWith("]")) {
                inSec = t.equals(want);
                continue;
            }
            if (inSec) {
                System.out.println(t);
                matched++;
            }
        }
        if (matched == 0) {
            System.err.println("section empty: " + args[0]);
            System.exit(1);
        }
        System.out.println("KEYS=" + matched);
    }
}
"""
    ini_stdin = "[cache]\nttl=90\nmax=512\n[tls]\nmin=1.3\n"
    for side, sec in (("cache", "cache"), ("missing", "queue")):
        tasks.append(_ml_task(
            f"peb-java-cli-ini-{side}", "peb-java-cli-ini-query", "java", track,
            source=cli_src, execution_kind="cli", entry="main", argv=[sec], stdin=ini_stdin,
            features=["cli", "stdin", "exit-code"], tier=3,
            pair_id="peb-java-pair-cli-ini", category="cli",
        ))

    # 7. Stateful Host I/O (4 tasks: 1 identical-prompt pair + 2 singletons)
    java_io_src = """public class Solution {
    public static String run(int units) {
        String corridor = Host.envGet("FREIGHT_CORRIDOR");
        String rateRaw = Host.fsReadText("/rates/base.txt");
        String priority = Host.kvGet("dispatch_prio");
        int rate = Integer.parseInt(rateRaw.trim());
        int total = units * rate + ("express".equals(priority) ? 75 : 15);
        String summary = corridor + ":" + priority + ":" + total;
        Host.kvSet("last_dispatch", summary);
        Host.fsWriteText("/out/dispatch.txt", summary);
        return summary;
    }
}
"""
    for side, prio_val, rate_val in (("express", "express", "18"), ("standard", "standard", "18")):
        tasks.append(_ml_task(
            f"peb-java-stateful-freight-{side}", "peb-java-stateful-dispatch", "java", track,
            source=java_io_src, entry="Solution.run", args=[12],
            world_mode="stateful", batch_reads=True,
            initial_world={
                "env": {"FREIGHT_CORRIDOR": "nordic"},
                "fs": {"/rates/base.txt": rate_val},
                "kv": {"dispatch_prio": prio_val},
            },
            features=["stateful-io", "batched-reads", "identical-prompt-pair"],
            tier=4, pair_id="peb-java-pair-stateful-dispatch", category="stateful-io",
        ))

    tasks.append(_ml_task(
        "peb-java-stateful-http-ok", "peb-java-stateful-customs", "java", track,
        source="""import java.util.*;

public class Solution {
    public static String run(String parcelId) {
        String port = Host.envGet("CUSTOMS_PORT");
        String cached = Host.kvGet("clearance:" + parcelId);
        Map<String, Object> resp = Host.httpGet("https://customs.peb/check/" + parcelId);
        int status = ((Number) resp.get("status")).intValue();
        String body = String.valueOf(resp.get("body"));
        String out = (status == 200) ? ("CLEARED:" + port + ":" + body) : ("HOLD:" + port + ":" + cached);
        Host.kvSet("clearance:" + parcelId, out);
        return out;
    }
}
""",
        entry="Solution.run", args=["P-904"],
        world_mode="stateful", batch_reads=True,
        initial_world={"env": {"CUSTOMS_PORT": "rotterdam"}, "kv": {"clearance:P-904": "pending"}},
        fixture_calls=[{
            "operation": "http.request",
            "arguments": [{"method": "GET", "url": "https://customs.peb/check/P-904"}],
            "status": "fulfilled",
            "result": {"status": 200, "url": "https://customs.peb/check/P-904", "headers": {}, "body": "duty-paid"},
        }],
        features=["stateful-io", "http", "batched-reads"], tier=4, category="stateful-io",
    ))

    tasks.append(_ml_task(
        "peb-java-stateful-http-fallback", "peb-java-stateful-customs", "java", track,
        source="""import java.util.*;

public class Solution {
    public static String run(String parcelId) {
        String port = Host.envGet("CUSTOMS_PORT");
        String cached = Host.kvGet("clearance:" + parcelId);
        Map<String, Object> resp = Host.httpGet("https://customs.peb/check/" + parcelId);
        int status = ((Number) resp.get("status")).intValue();
        String body = String.valueOf(resp.get("body"));
        String out = (status == 200) ? ("CLEARED:" + port + ":" + body) : ("HOLD:" + port + ":" + cached);
        Host.kvSet("clearance:" + parcelId, out);
        return out;
    }
}
""",
        entry="Solution.run", args=["P-905"],
        world_mode="stateful", batch_reads=True,
        initial_world={"env": {"CUSTOMS_PORT": "antwerp"}, "kv": {"clearance:P-905": "manual-review"}},
        fixture_calls=[{
            "operation": "http.request",
            "arguments": [{"method": "GET", "url": "https://customs.peb/check/P-905"}],
            "status": "fulfilled",
            "result": {"status": 503, "url": "https://customs.peb/check/P-905", "headers": {}, "body": "timeout"},
        }],
        features=["stateful-io", "http", "batched-reads"], tier=4, category="stateful-io",
    ))

    assert len(tasks) == 20, f"Expected 20 Java tasks, got {len(tasks)}"
    return tasks


# =============================================================================
# Track 4: rust-native (20 tasks, 6 causal pairs)
# =============================================================================

def build_rust_track_specs() -> list[dict[str, Any]]:
    track = "rust-native"
    tasks: list[dict[str, Any]] = []

    # 1. enum / match & guards (3 tasks: 1 pair + 1 singleton)
    for side, mode in (("strict", 1), ("lenient", 0)):
        src = f"""#[derive(Clone, Copy)]
enum Packet {{
    Data(i64, i64),
    Control(i64),
    Reset,
}}

fn classify(code: i64, payload: i64) -> Packet {{
    match code {{
        1 => Packet::Data(payload, payload % 7),
        2 => Packet::Control(payload),
        _ => Packet::Reset,
    }}
}}

pub fn run(codes: Vec<i64>, payloads: Vec<i64>) -> i64 {{
    let strict = {mode} == 1;
    let mut acc: i64 = 10;
    for i in 0..codes.len() {{
        match classify(codes[i], payloads[i]) {{
            Packet::Data(v, rem) if strict && rem == 0 => acc += v * 3,
            Packet::Data(v, _) => acc += v,
            Packet::Control(c) if c > 0 => acc -= c,
            Packet::Control(_) => acc += 5,
            Packet::Reset => acc = 0,
        }}
    }}
    acc
}}
"""
        tasks.append(_ml_task(
            f"peb-rust-enum-packet-{side}", "peb-rust-packet-enum", "rust", track,
            source=src, entry="run", args=[[1, 2, 1, 2], [14, 4, 9, -2]],
            features=["enum", "match-guard"], tier=3,
            pair_id="peb-rust-pair-enum-guard", category="enum-match",
        ))

    tasks.append(_ml_task(
        "peb-rust-enum-state-machine", "peb-rust-packet-enum", "rust", track,
        source="""enum Mode { Idle, Armed(i64), Tripped(i64) }

pub fn run(events: Vec<i64>) -> i64 {
    let mut st = Mode::Idle;
    for ev in events {
        st = match (st, ev) {
            (Mode::Idle, x) if x > 0 => Mode::Armed(x),
            (Mode::Armed(th), x) if x >= th => Mode::Tripped(x - th),
            (Mode::Armed(th), x) if x < 0 => Mode::Idle,
            (Mode::Armed(th), _) => Mode::Armed(th),
            (Mode::Tripped(v), x) if x == 0 => Mode::Idle,
            (Mode::Tripped(v), x) => Mode::Tripped(v + x),
            (s, _) => s,
        };
    }
    match st {
        Mode::Idle => -1,
        Mode::Armed(th) => th * 10,
        Mode::Tripped(v) => 1000 + v,
    }
}
""",
        entry="run", args=[[15, 8, 22, 5]],
        features=["enum", "state-machine"], tier=3, category="enum-match",
    ))

    # 2. Option / Result / ? propagation (3 tasks: 1 pair + 1 singleton)
    for side, raw_in in (("valid", "a=12;b=28;c=10"), ("bad", "a=12;b=oops;c=10")):
        src = """fn parse_entry(tok: &str) -> Result<i64, String> {
    let (k, v) = tok.split_once('=').ok_or_else(|| "missing_eq".to_string())?;
    if k.is_empty() {
        return Err("empty_key".to_string());
    }
    let n = v.parse::<i64>().map_err(|_| format!("nan:{}", k))?;
    if n < 0 {
        return Err(format!("neg:{}", k));
    }
    Ok(n)
}

fn sum_config(raw: &str) -> Result<i64, String> {
    let mut total = 0;
    for part in raw.split(';') {
        total += parse_entry(part)?;
    }
    Ok(total)
}

pub fn run(raw: &str) -> String {
    match sum_config(raw) {
        Ok(v) => format!("OK:{}", v),
        Err(e) => format!("ERR:{}", e),
    }
}
"""
        tasks.append(_ml_task(
            f"peb-rust-result-cfg-{side}", "peb-rust-config-result", "rust", track,
            source=src, entry="run", args=[raw_in],
            features=["result", "option", "question-mark"], tier=3,
            pair_id="peb-rust-pair-result-qmark", category="option-result",
        ))

    tasks.append(_ml_task(
        "peb-rust-option-chain", "peb-rust-config-result", "rust", track,
        source="""pub fn run(nums: Vec<i64>, divisor: i64) -> i64 {
    let best = nums
        .iter()
        .copied()
        .filter(|x| *x > 0)
        .max()
        .and_then(|m| if divisor == 0 { None } else { Some(m / divisor) })
        .unwrap_or(-99);
    best
}
""",
        entry="run", args=[[-5, 42, 18, 7], 5],
        features=["option", "and-then"], tier=3, category="option-result",
    ))

    # 3. Wrapping vs Checked vs Saturating Arithmetic (3 tasks: 1 pair + 1 singleton)
    for side, op_mode in (("wrapping", "wrapping"), ("saturating", "saturating")):
        expr = "a.wrapping_add(b).wrapping_sub(c)" if op_mode == "wrapping" else "a.saturating_add(b).saturating_sub(c)"
        src = f"""pub fn run(a: i32, b: i32, c: i32) -> i32 {{
    {expr}
}}
"""
        tasks.append(_ml_task(
            f"peb-rust-arith-{side}", "peb-rust-arith-modes", "rust", track,
            source=src, entry="run", args=[2147483640, 20, 5],
            features=["wrapping-arith", "saturating-arith", "overflow"], tier=4,
            pair_id="peb-rust-pair-wrap-vs-sat", category="arithmetic",
        ))

    tasks.append(_ml_task(
        "peb-rust-checked-mul", "peb-rust-arith-modes", "rust", track,
        source="""pub fn run(a: i32, b: i32) -> i64 {
    match a.checked_mul(b) {
        Some(v) => v as i64,
        None => -1,
    }
}
""",
        entry="run", args=[100000, 30000],
        features=["checked-arith", "overflow"], tier=3, category="arithmetic",
    ))

    # 4. Iterators & Borrowing / Mutable Slices (2 singletons)
    tasks.extend([
        _ml_task(
            "peb-rust-iter-windows-scan", "peb-rust-slice-borrow", "rust", track,
            source="""pub fn run(vals: Vec<i64>) -> i64 {
    let diffs: i64 = vals.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let running: i64 = vals.iter().scan(1_i64, |st, &x| {
        *st = (*st + x) % 97;
        Some(*st)
    }).sum();
    diffs * 10 + running
}
""",
            entry="run", args=[[4, 11, 7, 19, 12]],
            features=["iterators", "windows", "scan"], tier=4, category="iterators",
        ),
        _ml_task(
            "peb-rust-mut-chunks-borrow", "peb-rust-slice-borrow", "rust", track,
            source="""fn reverse_chunks(buf: &mut [i64], k: usize) {
    for chunk in buf.chunks_mut(k) {
        chunk.reverse();
    }
}

pub fn run(mut vals: Vec<i64>, k: i64) -> i64 {
    reverse_chunks(&mut vals, k as usize);
    vals.iter().enumerate().map(|(i, &v)| (i as i64 + 1) * v).sum()
}
""",
            entry="run", args=[[10, 20, 30, 40, 50], 2],
            features=["borrowing", "mut-slice", "chunks-mut"], tier=3, category="borrowing",
        ),
    ])

    # 5. Panics / Bounds Checks (2 tasks: 1 pair)
    panic_src = """pub fn run(vals: Vec<i64>, idx: i64) -> i64 {
    let i = idx as usize;
    vals[i] * 3 + 1
}
"""
    for side, idx in (("inbounds", 2), ("oob-panic", 5)):
        tasks.append(_ml_task(
            f"peb-rust-panic-bounds-{side}", "peb-rust-bounds-panic", "rust", track,
            source=panic_src, entry="run", args=[[5, 8, 13], idx],
            features=["panic", "bounds-check"], tier=4,
            pair_id="peb-rust-pair-panic-bounds", category="panic",
        ))

    # 6. Multi-File `mod` Crates (code.load) (2 tasks: 1 pair)
    for side, cap in (("cap2", 2), ("cap3", 3)):
        files = {
            "main.rs": f"""mod rules;
mod scorer;

pub fn run(events: Vec<i64>) -> i64 {{
    let mut streak = 0_i64;
    let mut score = 0_i64;
    for ev in events {{
        if rules::qualifies(ev) {{
            streak = rules::next_streak(streak, {cap});
            score += scorer::points(ev, streak);
        }} else {{
            streak = 0;
        }}
    }}
    score
}}
""",
            "rules.rs": """pub fn qualifies(ev: i64) -> bool {
    ev >= 10
}

pub fn next_streak(cur: i64, cap: i64) -> i64 {
    if cur < cap { cur + 1 } else { cap }
}
""",
            "scorer.rs": """pub fn points(ev: i64, streak: i64) -> i64 {
    (ev / 5) * streak
}
""",
        }
        tasks.append(_ml_task(
            f"peb-rust-crate-streak-{side}", "peb-rust-crate-scorer", "rust", track,
            files=files, entry_file="main.rs", entry="run", args=[[10, 15, 25, 4, 20, 30]],
            features=["multifile", "code-load", "mod"], tier=4,
            pair_id="peb-rust-pair-crate-streak", category="multifile",
        ))

    # 7. CLI (executionKind: "cli") (2 singletons)
    rust_cli = """use std::io::{self, Read};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("missing command");
        std::process::exit(2);
    }
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap();
    let mut total = 0_i64;
    let mut rows = 0_i64;
    for line in buf.lines() {
        let cols: Vec<&str> = line.split('\\t').collect();
        if cols.len() >= 2 {
            if let Ok(v) = cols[1].trim().parse::<i64>() {
                total += v;
                rows += 1;
            }
        }
    }
    match args[0].as_str() {
        "sum" => println!("TOTAL={} ROWS={}", total, rows),
        "avg" => {
            if rows == 0 {
                eprintln!("no rows");
                std::process::exit(1);
            }
            println!("AVG={}", total / rows);
        }
        other => {
            eprintln!("bad cmd: {}", other);
            std::process::exit(3);
        }
    }
}
"""
    tasks.extend([
        _ml_task(
            "peb-rust-cli-tsv-avg", "peb-rust-cli-tsv-agg", "rust", track,
            source=rust_cli, execution_kind="cli", entry="main", argv=["avg"],
            stdin="west\t40\neast\t80\nnorth\t60\n",
            features=["cli", "stdin"], tier=3, category="cli",
        ),
        _ml_task(
            "peb-rust-cli-tsv-err", "peb-rust-cli-tsv-agg", "rust", track,
            source=rust_cli, execution_kind="cli", entry="main", argv=["median"],
            stdin="west\t40\n",
            features=["cli", "stderr", "exit-code"], tier=3, category="cli",
        ),
    ])

    # 8. Stateful Host I/O (3 tasks: 1 identical-prompt pair + 1 HTTP singleton)
    rust_io_src = """pub fn run(budget: i64) -> String {
    let grid = host::env_get("GRID_ZONE").unwrap_or_else(|| "default".to_string());
    let load_txt = host::fs_read_text("/grid/load_mw.txt").unwrap_or_else(|_| "0".to_string());
    let mode = host::kv_get("shed_mode").unwrap_or_else(|| "auto".to_string());
    let load: i64 = load_txt.trim().parse().unwrap_or(0);
    let verdict = if mode == "lock" {
        format!("LOCKED:{}:{}", grid, load)
    } else if load > budget {
        format!("SHED:{}:{}", grid, load - budget)
    } else {
        format!("NOMINAL:{}:{}", grid, budget - load)
    };
    host::kv_set("grid_verdict", &verdict).unwrap();
    host::fs_write_text("/grid/verdict.txt", &verdict).unwrap();
    verdict
}
"""
    for side, load_s in (("shed", "460"), ("nominal", "310")):
        tasks.append(_ml_task(
            f"peb-rust-stateful-grid-{side}", "peb-rust-stateful-grid", "rust", track,
            source=rust_io_src, entry="run", args=[400],
            world_mode="stateful", batch_reads=True,
            initial_world={
                "env": {"GRID_ZONE": "nordpool-2"},
                "fs": {"/grid/load_mw.txt": load_s},
                "kv": {"shed_mode": "auto"},
            },
            features=["stateful-io", "batched-reads", "identical-prompt-pair"],
            tier=4, pair_id="peb-rust-pair-stateful-grid", category="stateful-io",
        ))

    tasks.append(_ml_task(
        "peb-rust-stateful-http-tele", "peb-rust-stateful-telemetry", "rust", track,
        source="""pub fn run(sensor: &str) -> String {
    let site = host::env_get("SITE_ID").unwrap_or_default();
    let prev = host::kv_get("last_beacon").unwrap_or_default();
    let url = format!("https://beacon.peb/ping/{}", sensor);
    let (status, body) = host::http_get(&url).unwrap();
    let out = if status == 200 {
        format!("UP:{}:{}:{}", site, prev, body)
    } else {
        format!("WARN:{}:{}:{}", site, status, prev)
    };
    host::kv_set("last_beacon", &out).unwrap();
    out
}
""",
        entry="run", args=["hydro-09"],
        world_mode="stateful", batch_reads=True,
        initial_world={"env": {"SITE_ID": "fjords"}, "kv": {"last_beacon": "seq7"}},
        fixture_calls=[{
            "operation": "http.request",
            "arguments": [{"method": "GET", "url": "https://beacon.peb/ping/hydro-09"}],
            "status": "fulfilled",
            "result": {"status": 200, "url": "https://beacon.peb/ping/hydro-09", "headers": {}, "body": "ok-12ms"},
        }],
        features=["stateful-io", "http", "batched-reads"], tier=4, category="stateful-io",
    ))

    assert len(tasks) == 20, f"Expected 20 Rust tasks, got {len(tasks)}"
    return tasks


# =============================================================================
# Track 5: c-native (20 tasks, 6 causal pairs)
# =============================================================================

def build_c_track_specs() -> list[dict[str, Any]]:
    track = "c-native"
    tasks: list[dict[str, Any]] = []

    # 1. Pointers / Structs / Buffers (3 tasks: 1 pair + 1 singleton)
    for side, stride in (("stride1", 1), ("stride2", 2)):
        src = f"""#include <stdint.h>

typedef struct {{
    int32_t bias;
    int32_t scale;
}} Filter;

static void apply_filter(int32_t *buf, int32_t len, const Filter *f) {{
    for (int32_t *p = buf; p < buf + len; p += {stride}) {{
        *p = (*p) * f->scale + f->bias;
    }}
}}

int32_t run(const int32_t *in_vals, int32_t len) {{
    int32_t work[16];
    for (int32_t i = 0; i < len; i++) work[i] = in_vals[i];
    Filter f = {{3, 2}};
    apply_filter(work, len, &f);
    int32_t sum = 0;
    for (int32_t i = 0; i < len; i++) sum += work[i];
    return sum;
}}
"""
        tasks.append(_ml_task(
            f"peb-c-ptr-filter-{side}", "peb-c-struct-ptr-filter", "c", track,
            source=src, entry="run", args=[[4, 7, 2, 9, 5], 5],
            features=["pointers", "structs", "pointer-arithmetic"], tier=3,
            pair_id="peb-c-pair-ptr-stride", category="pointers-structs",
        ))

    tasks.append(_ml_task(
        "peb-c-struct-swap-chain", "peb-c-struct-ptr-filter", "c", track,
        source="""#include <stdint.h>

typedef struct { int32_t lo; int32_t hi; } Span;

static void merge_span(Span *dst, const Span *src) {
    if (src->lo < dst->lo) dst->lo = src->lo;
    if (src->hi > dst->hi) dst->hi = src->hi;
}

int32_t run(const int32_t *pairs, int32_t count) {
    Span acc = {pairs[0], pairs[1]};
    for (int32_t i = 2; i + 1 < count; i += 2) {
        Span cur = {pairs[i], pairs[i + 1]};
        merge_span(&acc, &cur);
    }
    return (acc.hi - acc.lo) * 10 + acc.lo;
}
""",
        entry="run", args=[[12, 20, 8, 17, 15, 29], 6],
        features=["structs", "pointers"], tier=3, category="pointers-structs",
    ))

    # 2. Bitwise / Endian / Checksums (4 tasks: 2 pairs)
    for side, big_endian in (("be", True), ("le", False)):
        pack = (
            "(((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3])"
            if big_endian else
            "(((uint32_t)b[3] << 24) | ((uint32_t)b[2] << 16) | ((uint32_t)b[1] << 8) | (uint32_t)b[0])"
        )
        src = f"""#include <stdint.h>

uint32_t run(const uint8_t *b, int32_t len) {{
    if (len < 4) return 0U;
    uint32_t w = {pack};
    return (w ^ 0x00FF00FFU) + (uint32_t)len;
}}
"""
        tasks.append(_ml_task(
            f"peb-c-endian-{side}", "peb-c-endian-unpack", "c", track,
            source=src, entry="run", args=[[0x12, 0x34, 0x56, 0x78], 4],
            features=["bitwise", "endianness", "uint32"], tier=3,
            pair_id="peb-c-pair-endian-order", category="bitwise",
        ))

    for side, unsigned_shift in (("unsigned", True), ("signed", False)):
        shift_expr = "((uint32_t)x >> s)" if unsigned_shift else "((uint32_t)(x >> s))"
        src = f"""#include <stdint.h>

uint32_t run(int32_t x, int32_t s) {{
    return {shift_expr} & 0xFFFFU;
}}
"""
        tasks.append(_ml_task(
            f"peb-c-shift-{side}", "peb-c-signed-shift", "c", track,
            source=src, entry="run", args=[-256, 4],
            features=["bitwise", "signed-vs-unsigned"], tier=4,
            pair_id="peb-c-pair-shift-sign", category="bitwise",
        ))

    # 3. C Strings (3 tasks: 1 pair + 1 singleton)
    for side, case_sensitive in (("sensitive", True), ("insensitive", False)):
        norm = "c" if case_sensitive else "((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c)"
        src = f"""#include <stdint.h>
#include <string.h>

static char norm_ch(char c) {{ return {norm}; }}

int32_t run(const char *hay, const char *needle) {{
    int32_t n = (int32_t)strlen(hay);
    int32_t m = (int32_t)strlen(needle);
    if (m == 0 || m > n) return -1;
    for (int32_t i = 0; i <= n - m; i++) {{
        int32_t ok = 1;
        for (int32_t j = 0; j < m; j++) {{
            if (norm_ch(hay[i + j]) != norm_ch(needle[j])) {{
                ok = 0;
                break;
            }}
        }}
        if (ok) return i;
    }}
    return -1;
}}
"""
        tasks.append(_ml_task(
            f"peb-c-cstr-find-{side}", "peb-c-cstr-search", "c", track,
            source=src, entry="run", args=["AlphaBetaGamma", "beta"],
            features=["c-strings", "char-ptr"], tier=3,
            pair_id="peb-c-pair-cstr-case", category="c-strings",
        ))

    tasks.append(_ml_task(
        "peb-c-cstr-token-count", "peb-c-cstr-search", "c", track,
        source="""#include <stdint.h>

int32_t run(const char *s, int32_t min_len) {
    int32_t count = 0;
    int32_t cur = 0;
    for (const char *p = s; ; p++) {
        if (*p == ',' || *p == '\\0') {
            if (cur >= min_len) count++;
            cur = 0;
            if (*p == '\\0') break;
        } else {
            cur++;
        }
    }
    return count;
}
""",
        entry="run", args=["oak,pine,,birch,yew,cedar", 4],
        features=["c-strings", "null-terminator"], tier=3, category="c-strings",
    ))

    # 4. Multi-File .h/.c (code.load) (3 tasks: 1 pair + 1 singleton)
    for side, poly in (("poly07", "0x07U"), ("poly31", "0x31U")):
        files = {
            "main.c": """#include <stdint.h>
#include "crc8.h"

uint32_t run(const uint8_t *buf, int32_t len) {
    return (uint32_t)crc8_compute(buf, len);
}
""",
            "crc8.h": """#ifndef PEB_CRC8_H
#define PEB_CRC8_H
#include <stdint.h>
uint8_t crc8_compute(const uint8_t *buf, int32_t len);
#endif
""",
            "crc8.c": f"""#include "crc8.h"

uint8_t crc8_compute(const uint8_t *buf, int32_t len) {{
    uint8_t crc = 0x00U;
    for (int32_t i = 0; i < len; i++) {{
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {{
            if (crc & 0x80U) crc = (uint8_t)((crc << 1) ^ {poly});
            else crc = (uint8_t)(crc << 1);
        }}
    }}
    return crc;
}}
""",
        }
        tasks.append(_ml_task(
            f"peb-c-mf-crc8-{side}", "peb-c-multifile-crc8", "c", track,
            files=files, entry_file="main.c", entry="run", args=[[0x41, 0x5A, 0x19], 3],
            features=["multifile", "code-load", "crc8"], tier=4,
            pair_id="peb-c-pair-mf-crc8", category="multifile",
        ))

    tasks.append(_ml_task(
        "peb-c-mf-varint", "peb-c-multifile-varint", "c", track,
        files={
            "main.c": """#include <stdint.h>
#include "varint.h"

uint32_t run(uint32_t v) {
    uint8_t out[8];
    int32_t n = encode_uvarint(v, out);
    uint32_t sum = 0U;
    for (int32_t i = 0; i < n; i++) sum = (sum << 8) | out[i];
    return sum + (uint32_t)n;
}
""",
            "varint.h": """#ifndef PEB_VARINT_H
#define PEB_VARINT_H
#include <stdint.h>
int32_t encode_uvarint(uint32_t v, uint8_t *out);
#endif
""",
            "varint.c": """#include "varint.h"

int32_t encode_uvarint(uint32_t v, uint8_t *out) {
    int32_t n = 0;
    while (v >= 0x80U) {
        out[n++] = (uint8_t)((v & 0x7FU) | 0x80U);
        v >>= 7;
    }
    out[n++] = (uint8_t)v;
    return n;
}
""",
        },
        entry_file="main.c", entry="run", args=[300],
        features=["multifile", "code-load", "varint"], tier=4, category="multifile",
    ))

    # 5. CLI (executionKind: "cli") (3 singletons)
    c_cli_rle = """#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: rle <enc|len>\\n");
        return 2;
    }
    char line[256];
    if (!fgets(line, sizeof(line), stdin)) {
        fprintf(stderr, "empty stdin\\n");
        return 1;
    }
    size_t n = strlen(line);
    while (n > 0 && (line[n - 1] == '\\n' || line[n - 1] == '\\r')) line[--n] = '\\0';
    if (strcmp(argv[1], "len") == 0) {
        printf("LEN=%zu\\n", n);
        return 0;
    }
    if (strcmp(argv[1], "enc") == 0) {
        size_t i = 0;
        while (i < n) {
            char c = line[i];
            size_t run = 1;
            while (i + run < n && line[i + run] == c) run++;
            printf("%c%zu", c, run);
            i += run;
        }
        printf("\\n");
        return 0;
    }
    fprintf(stderr, "unknown mode: %s\\n", argv[1]);
    return 3;
}
"""
    tasks.extend([
        _ml_task(
            "peb-c-cli-rle-enc", "peb-c-cli-rle-tool", "c", track,
            source=c_cli_rle, execution_kind="cli", entry="main", argv=["enc"],
            stdin="aaabbcdddd\n", features=["cli", "stdin"], tier=3, category="cli",
        ),
        _ml_task(
            "peb-c-cli-rle-len", "peb-c-cli-rle-tool", "c", track,
            source=c_cli_rle, execution_kind="cli", entry="main", argv=["len"],
            stdin="aaabbcdddd\n", features=["cli", "stdin"], tier=3, category="cli",
        ),
        _ml_task(
            "peb-c-cli-rle-badflag", "peb-c-cli-rle-tool", "c", track,
            source=c_cli_rle, execution_kind="cli", entry="main", argv=["dec"],
            stdin="a3b2\n", features=["cli", "stderr", "exit-code"], tier=3, category="cli",
        ),
    ])

    # 6. Stateful Host I/O (4 tasks: 1 identical-prompt pair + 2 singletons)
    c_io_src = """#include <stdio.h>
#include <stdlib.h>
#include "host.h"

int main(int argc, char **argv) {
    int cap = argc > 1 ? atoi(argv[1]) : 50;
    char site[64], reading[64], profile[64];
    host_env_get("WELL_SITE", site, sizeof(site));
    host_fs_read_text("/sensor/psi.txt", reading, sizeof(reading));
    host_kv_get("valve_profile", profile, sizeof(profile));
    int psi = atoi(reading);
    char out[256];
    if (psi > cap) {
        snprintf(out, sizeof(out), "VENT:%s:%s:%d", site, profile, psi - cap);
    } else {
        snprintf(out, sizeof(out), "HOLD:%s:%s:%d", site, profile, psi);
    }
    host_kv_set("valve_state", out);
    host_fs_write_text("/sensor/valve.log", out);
    printf("%s\\n", out);
    return psi > cap ? 1 : 0;
}
"""
    for side, psi_val in (("vent", "78"), ("hold", "42")):
        tasks.append(_ml_task(
            f"peb-c-stateful-valve-{side}", "peb-c-stateful-wellhead", "c", track,
            source=c_io_src, execution_kind="cli", entry="main", argv=["60"], stdin="",
            world_mode="stateful", batch_reads=True,
            initial_world={
                "env": {"WELL_SITE": "geo-7"},
                "fs": {"/sensor/psi.txt": psi_val},
                "kv": {"valve_profile": "safe"},
            },
            features=["stateful-io", "cli", "batched-reads", "identical-prompt-pair"],
            tier=4, pair_id="peb-c-pair-stateful-valve", category="stateful-io",
        ))

    c_http_src = """#include <stdio.h>
#include "host.h"

int main(int argc, char **argv) {
    const char *node = argc > 1 ? argv[1] : "n0";
    char region[64], prev[64], body[128], url[128];
    host_env_get("MESH_REGION", region, sizeof(region));
    host_kv_get("mesh_prev", prev, sizeof(prev));
    snprintf(url, sizeof(url), "https://mesh.peb/status/%s", node);
    int code = host_http_request("GET", url, NULL, body, sizeof(body));
    char msg[256];
    if (code == 200) {
        snprintf(msg, sizeof(msg), "ONLINE:%s:%s:%s", region, prev, body);
    } else {
        snprintf(msg, sizeof(msg), "OFFLINE:%s:%d:%s", region, code, body);
    }
    host_kv_set("mesh_status", msg);
    printf("%s\\n", msg);
    return code == 200 ? 0 : 1;
}
"""
    for side, node_id, code_v, body_v in (("ok", "relay-a", 200, "ready"), ("down", "relay-b", 502, "bad-gw")):
        tasks.append(_ml_task(
            f"peb-c-stateful-mesh-{side}", "peb-c-stateful-mesh-probe", "c", track,
            source=c_http_src, execution_kind="cli", entry="main", argv=[node_id], stdin="",
            world_mode="stateful", batch_reads=True,
            initial_world={"env": {"MESH_REGION": "eu-north"}, "kv": {"mesh_prev": "warm"}},
            fixture_calls=[{
                "operation": "http.request",
                "arguments": [{"method": "GET", "url": f"https://mesh.peb/status/{node_id}"}],
                "status": "fulfilled",
                "result": {"status": code_v, "url": f"https://mesh.peb/status/{node_id}", "headers": {}, "body": body_v},
            }],
            features=["stateful-io", "cli", "http", "batched-reads"], tier=4, category="stateful-io",
        ))

    assert len(tasks) == 20, f"Expected 20 C tasks, got {len(tasks)}"
    return tasks


def _export_language_track(specs: list[dict[str, Any]], track_name: str, lang: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        exported = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        pair_id = (spec.get("metadata") or {}).get("pair_id")
        exported["track"] = track_name
        exported["split"] = "test"
        exported["pair_id"] = pair_id
        exported["language"] = lang
        exported["split_component"] = _sha256(f"{track_name}:{exported['family']}:{exported['sourceHash']}")
        meta = dict(exported.get("metadata") or {})
        meta.update({
            "track": track_name,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "language": lang,
        })
        exported["metadata"] = meta
        rows.append(exported)
    return rows


def export_java_track() -> list[dict[str, Any]]:
    return _export_language_track(build_java_track_specs(), "java-native", "java")


def export_rust_track() -> list[dict[str, Any]]:
    return _export_language_track(build_rust_track_specs(), "rust-native", "rust")


def export_c_track() -> list[dict[str, Any]]:
    return _export_language_track(build_c_track_specs(), "c-native", "c")
