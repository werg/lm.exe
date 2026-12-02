#!/usr/bin/env python3
"""Wave 40 Track A (`wave40-v2-os-effects-chaos`): Real-OSS Capture v2 Multi-Effect
& Paired Happy + Chaos Counterfactuals across 7 languages (Python, Go, Rust, C,
Node/JS, Ruby, PHP).

Every single pair executes an unmodified real permissive-licensed OSS module/library
under `training/tinker_multilang/capture_v2.py` (`capture_happy_and_chaos_pair`),
verifies strict 2x determinism on both happy and chaos worlds, verifies chaos divergence
(including clean chaos-recovery pairs where effects diverge while final state matches),
avoids asking single-turn text rows to compute arbitrary SHA-256 hashes in-head, and
attaches a genuine, non-leaky native runtime trace captured at harvest time.

Target: 32 train pairs (64 rows) + 7 eval pairs (14 rows) = 78 rows across 23
strictly disjoint permissive OSS repositories (16 train repos + 7 eval repos,
with 100% coverage of all 7 languages in both train and eval).
"""

from __future__ import annotations

import json
import sys
from typing import Any

from wave40_v2_effects_chaos_hard import (
    build_track_a_pair_rows,
    ensure_oss_repo,
    read_repo_file,
)


def _py_specs() -> list[dict[str, Any]]:
    """4 strictly disjoint Python OSS repos: 3 train (6 pairs = 12 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: untitaker/python-atomicwrites (MIT) ---
    repo1 = "untitaker/python-atomicwrites"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    aw_init = read_repo_file("track_a", repo1, "atomicwrites/__init__.py")

    driver_py_01 = """\
import json
import os
import sys
from atomicwrites import atomic_write


def summarize_orders(src_path: str, dst_path: str) -> int:
    try:
        with open(src_path, "r", encoding="utf-8") as fh:
            orders = json.load(fh)
        total_cents = sum(int(o["cents"]) for o in orders)
        payload = {"status": "ok", "count": len(orders), "totalCents": total_cents}
        rc = 0
    except FileNotFoundError:
        payload = {"status": "missing_orders", "count": 0, "totalCents": 0}
        rc = 2
    with atomic_write(dst_path, overwrite=True) as fh:
        json.dump(payload, fh, sort_keys=True)
    os.chmod(dst_path, 0o600)
    st = os.stat(dst_path)
    print(json.dumps({"rc": rc, "bytes": st.st_size, "status": payload["status"]}, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(summarize_orders("orders.json", "ledger_summary.json"))
"""
    specs.append({
        "pair_id": "w40-a-py-01",
        "split": "train",
        "language": "python",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Python atomicwrites atomic ledger summary + chmod/stat with ENOENT fallback",
        "files": {
            "atomicwrites/__init__.py": aw_init,
            "driver.py": driver_py_01,
            "orders.json": json.dumps([{"id": "o1", "cents": 1250}, {"id": "o2", "cents": 3750}]),
        },
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "fs_enoent", "path": "orders.json"}],
        "effect_tags": ["fs.rename", "fs.chmod", "fs.stat", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_710_100_000_000,
        "rng_seed": "w40-a-py-01-seed",
    })

    driver_py_02 = """\
import json
import os
import sys
import time
from atomicwrites import atomic_write


def publish_snapshot(src_path: str, dst_path: str) -> int:
    ts = int(time.time())
    nonce = os.urandom(8).hex()
    try:
        with open(src_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        doc = {"ok": True, "env": cfg["env"], "ts": ts, "nonce": nonce}
        rc = 0
    except PermissionError:
        doc = {"ok": False, "error": "eacces", "ts": ts, "nonce": nonce}
        rc = 3
    with atomic_write(dst_path, overwrite=True) as fh:
        json.dump(doc, fh, sort_keys=True)
    os.chmod(dst_path, 0o640)
    print(json.dumps(doc, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(publish_snapshot("secret_cfg.json", "snapshot.json"))
"""
    specs.append({
        "pair_id": "w40-a-py-02",
        "split": "train",
        "language": "python",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Python atomicwrites deterministic clock/RNG snapshot with EACCES chaos",
        "files": {
            "atomicwrites/__init__.py": aw_init,
            "driver.py": driver_py_02,
            "secret_cfg.json": json.dumps({"env": "prod-eu"}),
        },
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "fs_eacces", "path": "secret_cfg.json"}],
        "effect_tags": ["fs.rename", "fs.chmod", "time.now", "rand.bytes", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_710_200_000_000,
        "rng_seed": "w40-a-py-02-seed",
    })

    # --- Train Repo 2: piskvorky/sqlitedict (Apache-2.0) ---
    repo2 = "piskvorky/sqlitedict"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    sqldict_src = read_repo_file("track_a", repo2, "sqlitedict.py")

    driver_py_03 = """\
import json
import sqlite3
import sys
from sqlitedict import SqliteDict


def migrate_and_record(db_path: str) -> int:
    with SqliteDict(db_path, tablename="kv_cache", encode=json.dumps, decode=json.loads, autocommit=True) as kv:
        kv["version"] = 2
        kv["owner"] = "payments"
        cached_owner = kv["owner"]
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("BEGIN")
        conn.execute(
            "INSERT INTO audit_log(action, actor, status) VALUES (?, ?, ?)",
            ("migrate_v2", cached_owner, "applied"),
        )
        conn.commit()
        rc = 0
        outcome = "committed"
    except sqlite3.IntegrityError:
        conn.rollback()
        rc = 4
        outcome = "rolled_back"
    rows = conn.execute("SELECT action, actor, status FROM audit_log ORDER BY id").fetchall()
    conn.close()
    print(json.dumps({"outcome": outcome, "auditRows": len(rows), "owner": cached_owner}, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(migrate_and_record("app.db"))
"""
    specs.append({
        "pair_id": "w40-a-py-03",
        "split": "train",
        "language": "python",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Python sqlitedict persistence + SQLite transactional rollback on DB constraint error",
        "files": {
            "sqlitedict.py": sqldict_src,
            "driver.py": driver_py_03,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": (
                "CREATE TABLE audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "action TEXT NOT NULL, actor TEXT NOT NULL, status TEXT NOT NULL);"
            ),
            "seed_sql": "INSERT INTO audit_log(action, actor, status) VALUES ('init', 'system', 'ok');",
        },
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "db_constraint_error", "table": "audit_log", "message": "audit_log locked"}],
        "effect_tags": ["db.query", "db.exec", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_710_300_000_000,
        "rng_seed": "w40-a-py-03-seed",
    })

    driver_py_04 = """\
import json
import os
import sys
import urllib.error
import urllib.request
from sqlitedict import SqliteDict


def sync_remote_flags(base_url: str, db_path: str) -> int:
    url = base_url.rstrip("/") + "/v1/flags"
    attempts = 0
    payload = None
    for _ in range(3):
        attempts += 1
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as exc:
            if exc.code != 503:
                raise
    with SqliteDict(db_path, tablename="flags", encode=json.dumps, decode=json.loads, autocommit=True) as kv:
        for k, v in sorted((payload or {}).items()):
            kv[k] = v
    tmp = "sync_result.tmp"
    out = {"attempts": attempts, "keys": sorted((payload or {}).keys())}
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    os.rename(tmp, "sync_result.json")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(sync_remote_flags(os.environ["API_BASE_URL"], "app.db"))
"""
    specs.append({
        "pair_id": "w40-a-py-04",
        "split": "train",
        "language": "python",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Python sqlitedict loopback HTTP sync with 503 retry counterfactual",
        "files": {
            "sqlitedict.py": sqldict_src,
            "driver.py": driver_py_04,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);",
            "seed_sql": "INSERT INTO meta(k, v) VALUES ('service', 'flags');",
        },
        "http_routes": [
            {"method": "GET", "path": "/v1/flags", "status": 200, "body": {"dark_mode": True, "rate_limit": 50}},
        ],
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "http_status_override", "url_pattern": "/v1/flags", "status": 503, "at_call_index": 0}],
        "effect_tags": ["http.request", "db.exec", "fs.rename", "chaos.http_503"],
        "fake_epoch_ms": 1_710_400_000_000,
        "rng_seed": "w40-a-py-04-seed",
    })

    # --- Train Repo 3: sdispater/cleo (MIT) ---
    repo3 = "sdispater/cleo"
    _, meta3 = ensure_oss_repo("track_a", repo3)
    cleo_utils = read_repo_file("track_a", repo3, "src/cleo/_utils.py")

    driver_py_05 = """\
import fcntl
import json
import os
import sys
import time
import _utils as cleo_utils


def frame_binary_blob(in_path: str, out_path: str, lock_path: str) -> int:
    ts = int(time.time())
    salt = os.urandom(4)
    with open(lock_path, "w", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with open(in_path, "rb") as bfh:
                raw = bfh.read()
            xored = bytes(b ^ 0x5A for b in raw)
            framed = salt + bytes([len(raw)]) + xored
            with open(out_path, "wb") as ofh:
                ofh.write(framed)
            label = cleo_utils.format_time(len(raw))
            res = {"ok": True, "ts": ts, "bytes": len(framed), "label": label, "hex": framed.hex()}
            rc = 0
        except FileNotFoundError:
            res = {"ok": False, "ts": ts, "error": "enoent", "saltHex": salt.hex()}
            rc = 2
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    print(json.dumps(res, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(frame_binary_blob("payload.bin", "sealed.bin", "seal.lock"))
"""
    specs.append({
        "pair_id": "w40-a-py-05",
        "split": "train",
        "language": "python",
        "repo": repo3,
        "repo_meta": meta3,
        "title": "Python cleo binary XOR framing under flock + deterministic clock/RNG with ENOENT chaos",
        "files": {
            "_utils.py": cleo_utils,
            "driver.py": driver_py_05,
            "payload.bin": b"\x00\x01\x02\x10\x20\x30\xff\xfe",
        },
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "fs_enoent", "path": "payload.bin"}],
        "effect_tags": ["fs.lock", "fs.readBytes", "fs.writeBytes", "time.now", "rand.bytes", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_710_500_000_000,
        "rng_seed": "w40-a-py-05-seed",
    })

    driver_py_06 = """\
import json
import os
import subprocess
import sys
import _utils as cleo_utils


def orchestrate_child() -> int:
    proc = subprocess.run(
        ["bash", "child_worker.sh", "3", "7", "11"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_doc = {
            "ok": False,
            "childExit": proc.returncode,
            "similar": cleo_utils.find_similar_names("workr", ["worker", "runner"]),
        }
        with open("report.json", "w", encoding="utf-8") as fh:
            json.dump(err_doc, fh, sort_keys=True)
        print(json.dumps(err_doc, sort_keys=True))
        return 5
    child_data = json.loads(proc.stdout)
    out = {"ok": True, "childExit": 0, "sum": child_data["sum"]}
    with open("report.tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    os.rename("report.tmp", "report.json")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(orchestrate_child())
"""
    child_sh_06 = """\
#!/usr/bin/env bash
set -euo pipefail
total=0
for n in "$@"; do
  total=$((total + n * 2))
done
printf '{"sum":%d}\n' "$total"
"""
    specs.append({
        "pair_id": "w40-a-py-06",
        "split": "train",
        "language": "python",
        "repo": repo3,
        "repo_meta": meta3,
        "title": "Python cleo parent-spawning-child-script workflow with proc_nonzero_exit chaos",
        "files": {
            "_utils.py": cleo_utils,
            "child_worker.sh": child_sh_06,
            "driver.py": driver_py_06,
        },
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 17, "stderr": "worker crashed\n"}],
        "effect_tags": ["proc.exec", "fs.rename", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_710_600_000_000,
        "rng_seed": "w40-a-py-06-seed",
    })

    # --- Eval Repo 1: fmoo/python-editor (Apache-2.0) ---
    repo_ev = "fmoo/python-editor"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    editor_py = read_repo_file("track_a", repo_ev, "editor.py")

    driver_py_ev01 = """\
import json
import os
import sys
import editor


def apply_transform() -> int:
    try:
        updated = editor.edit(filename="release.tmp", contents=b"release=2.0\\n", use_tty=False)
        text = updated.decode("utf-8").strip()
        os.rename("release.tmp", "release.txt")
        os.chmod("release.txt", 0o644)
        out = {"ok": True, "content": text}
        rc = 0
    except editor.EditorError as exc:
        out = {"ok": False, "error": "editor_failed"}
        if os.path.exists("release.tmp"):
            os.unlink("release.tmp")
        with open("release_err.json", "w", encoding="utf-8") as fh:
            json.dump(out, fh, sort_keys=True)
        rc = 2
    print(json.dumps(out, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(apply_transform())
"""
    specs.append({
        "pair_id": "w40-a-py-ev01",
        "split": "eval",
        "language": "python",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "Python editor.edit spawning child process + rename/chmod with proc_nonzero_exit chaos",
        "files": {
            "editor.py": editor_py,
            "driver.py": driver_py_ev01,
        },
        "env": {"EDITOR": "true"},
        "cmd": [sys.executable, "driver.py"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "true", "exit_code": 9, "stderr": "editor failed\n"}],
        "effect_tags": ["proc.exec", "fs.rename", "fs.chmod", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_710_700_000_000,
        "rng_seed": "w40-a-py-ev01-seed",
    })

    return specs


def _go_specs() -> list[dict[str, Any]]:
    """4 strictly disjoint Go OSS repos (100% pure stdlib): 3 train (5 pairs = 10 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: hoisie/mustache (MIT, single-file pure Go stdlib) ---
    repo1 = "hoisie/mustache"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    mustache_go = read_repo_file("track_a", repo1, "mustache.go")
    go_mod_1 = "module w40mustache\n\ngo 1.21\n"

    main_go_01 = """\
package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
\t"syscall"
\t"w40mustache/mustache"
)

func renderStatus(cfg map[string]any) string {
\treturn mustache.Render("svc={{svc}} workers={{workers}}", cfg)
}

func main() {
\tlf, err := os.OpenFile("state.lock", os.O_CREATE|os.O_RDWR, 0644)
\tif err != nil {
\t\tos.Exit(1)
\t}
\tdefer lf.Close()
\t_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
\tdefer syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)

\traw, err := os.ReadFile("config.json")
\tif err != nil {
\t\t_ = os.WriteFile("status.txt", []byte("missing\\n"), 0600)
\t\tfmt.Println(`{"ok":false,"reason":"enoent"}`)
\t\tos.Exit(2)
\t}
\tvar cfg map[string]any
\t_ = json.Unmarshal(raw, &cfg)
\trendered := renderStatus(cfg) + "\\n"
\t_ = os.WriteFile("status.tmp", []byte(rendered), 0600)
\t_ = os.Rename("status.tmp", "status.txt")
\tst, _ := os.Stat("status.txt")
\tfmt.Printf(`{"ok":true,"bytes":%d,"rendered":"%s"}`+"\\n", st.Size(), renderStatus(cfg))
}
"""
    specs.append({
        "pair_id": "w40-a-go-01",
        "split": "train",
        "language": "go",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Go hoisie/mustache template rendering under flock + atomic rename/stat with ENOENT chaos",
        "files": {
            "go.mod": go_mod_1,
            "mustache/mustache.go": mustache_go,
            "main.go": main_go_01,
            "config.json": '{"svc":"ingest","workers":6}',
        },
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "config.json"}],
        "effect_tags": ["fs.lock", "fs.rename", "fs.stat", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_711_100_000_000,
        "rng_seed": "w40-a-go-01-seed",
    })

    main_go_02 = """\
package main

import (
\t"fmt"
\t"os"
\t"os/exec"
\t"syscall"
\t"w40mustache/mustache"
)

func buildSql(name string, prio int) string {
\treturn mustache.Render(
\t\t"BEGIN; INSERT INTO jobs(name, prio) VALUES ('{{name}}', {{prio}}); COMMIT;",
\t\tmap[string]any{"name": name, "prio": prio},
\t)
}

func main() {
\tlf, _ := os.OpenFile("db.lock", os.O_CREATE|os.O_RDWR, 0644)
\tdefer lf.Close()
\t_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
\tdefer syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)

\tsql := buildSql("sync", 7)
\tcmd := exec.Command("sqlite3", "-bail", "app.db", sql)
\terr := cmd.Run()
\tif err != nil {
\t\t_ = os.WriteFile("job_result.txt", []byte("rollback\\n"), 0644)
\t\tfmt.Println(`{"ok":false,"state":"rollback"}`)
\t\tos.Exit(4)
\t}
\t_ = os.WriteFile("job_result.tmp", []byte("committed\\n"), 0644)
\t_ = os.Rename("job_result.tmp", "job_result.txt")
\tfmt.Println(`{"ok":true,"state":"committed","prio":7}`)
}
"""
    specs.append({
        "pair_id": "w40-a-go-02",
        "split": "train",
        "language": "go",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Go hoisie/mustache + flock + child sqlite3 transaction with DB constraint rollback chaos",
        "files": {
            "go.mod": go_mod_1,
            "mustache/mustache.go": mustache_go,
            "main.go": main_go_02,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, prio INTEGER NOT NULL);",
            "seed_sql": "INSERT INTO jobs(name, prio) VALUES ('boot', 1);",
        },
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "db_constraint_error", "table": "jobs", "message": "jobs frozen"}],
        "effect_tags": ["fs.lock", "proc.exec", "db.exec", "fs.rename", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_711_200_000_000,
        "rng_seed": "w40-a-go-02-seed",
    })

    # --- Train Repo 2: dimchansky/utfbom (Apache-2.0, pure Go stdlib) ---
    repo2 = "dimchansky/utfbom"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    utfbom_go = read_repo_file("track_a", repo2, "utfbom.go")
    go_mod_2 = "module w40utfbom\n\ngo 1.21\n"

    main_go_03 = """\
package main

import (
\t"bytes"
\t"encoding/hex"
\t"fmt"
\t"io"
\t"os"
\t"w40utfbom/utfbom"
)

func main() {
\traw, err := os.ReadFile("input.bin")
\tif err != nil {
\t\t_ = os.WriteFile("bom_report.json", []byte(`{"ok":false,"err":"eacces"}`), 0600)
\t\tfmt.Println(`{"ok":false,"err":"eacces"}`)
\t\tos.Exit(3)
\t}
\tsr, enc := utfbom.Skip(bytes.NewReader(raw))
\tclean, _ := io.ReadAll(sr)
\t_ = os.WriteFile("clean.bin", clean, 0600)
\t_ = os.Chmod("clean.bin", 0640)
\tfmt.Printf(`{"ok":true,"encoding":"%s","cleanLen":%d,"hex":"%s"}`+"\\n", enc.String(), len(clean), hex.EncodeToString(clean))
}
"""
    specs.append({
        "pair_id": "w40-a-go-03",
        "split": "train",
        "language": "go",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Go dimchansky/utfbom binary BOM stripping + chmod with EACCES chaos",
        "files": {
            "go.mod": go_mod_2,
            "utfbom/utfbom.go": utfbom_go,
            "main.go": main_go_03,
            "input.bin": b"\xef\xbb\xbfhello-bom\x00\x01",
        },
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_eacces", "path": "input.bin"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "fs.chmod", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_711_300_000_000,
        "rng_seed": "w40-a-go-03-seed",
    })

    main_go_04 = """\
package main

import (
\t"bytes"
\t"fmt"
\t"io"
\t"os"
\t"os/exec"
\t"strings"
\t"w40utfbom/utfbom"
)

func main() {
\traw, _ := os.ReadFile("doc.bin")
\tsr, enc := utfbom.Skip(bytes.NewReader(raw))
\tclean, _ := io.ReadAll(sr)
\t_ = os.WriteFile("stripped.txt", clean, 0644)
\tcmd := exec.Command("bash", "verify_line.sh", string(clean))
\tout, err := cmd.Output()
\tif err != nil {
\t\t_ = os.WriteFile("verify.json", []byte(`{"ok":false,"childFailed":true}`), 0644)
\t\tfmt.Println(`{"ok":false,"childFailed":true}`)
\t\tos.Exit(6)
\t}
\tres := fmt.Sprintf(`{"ok":true,"enc":"%s","child":"%s"}`, enc.String(), strings.TrimSpace(string(out)))
\t_ = os.WriteFile("verify.tmp", []byte(res), 0644)
\t_ = os.Rename("verify.tmp", "verify.json")
\tfmt.Println(res)
}
"""
    verify_sh_04 = """\
#!/usr/bin/env bash
set -euo pipefail
s="$1"
printf '%d\\n' "${#s}"
"""
    specs.append({
        "pair_id": "w40-a-go-04",
        "split": "train",
        "language": "go",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Go dimchansky/utfbom + child bash script verification with proc_nonzero_exit chaos",
        "files": {
            "go.mod": go_mod_2,
            "utfbom/utfbom.go": utfbom_go,
            "verify_line.sh": verify_sh_04,
            "main.go": main_go_04,
            "doc.bin": b"\xef\xbb\xbfalpha-beta-gamma",
        },
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 11, "stderr": "verify failed\n"}],
        "effect_tags": ["fs.readBytes", "proc.exec", "fs.rename", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_711_400_000_000,
        "rng_seed": "w40-a-go-04-seed",
    })

    # --- Train Repo 3: natefinch/atomic (MIT, pure Go stdlib) ---
    repo3 = "natefinch/atomic"
    _, meta3 = ensure_oss_repo("track_a", repo3)
    atomic_go = read_repo_file("track_a", repo3, "atomic.go")
    file_unix_go = read_repo_file("track_a", repo3, "file_unix.go")
    go_mod_3 = "module w40atomic\n\ngo 1.21\n"

    main_go_05 = """\
package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
\t"w40atomic/atomic"
)

func main() {
\traw, err := os.ReadFile("manifest.in")
\tif err != nil {
\t\t_ = os.WriteFile("out.tmp", []byte(`{"ok":false,"missing":true}`), 0600)
\t\t_ = atomic.ReplaceFile("out.tmp", "manifest.out")
\t\tfmt.Println(`{"ok":false,"missing":true}`)
\t\tos.Exit(2)
\t}
\tvar m map[string]string
\t_ = json.Unmarshal(raw, &m)
\tout, _ := json.Marshal(map[string]any{"ok": true, "release": m["release"]})
\t_ = os.WriteFile("out.tmp", out, 0600)
\t_ = atomic.ReplaceFile("out.tmp", "manifest.out")
\t_ = os.Chmod("manifest.out", 0640)
\tfmt.Println(string(out))
}
"""
    specs.append({
        "pair_id": "w40-a-go-05",
        "split": "train",
        "language": "go",
        "repo": repo3,
        "repo_meta": meta3,
        "title": "Go natefinch/atomic ReplaceFile atomic swap + chmod with ENOENT chaos",
        "files": {
            "go.mod": go_mod_3,
            "atomic/atomic.go": atomic_go,
            "atomic/file_unix.go": file_unix_go,
            "main.go": main_go_05,
            "manifest.in": '{"release":"v4.2"}',
        },
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "manifest.in"}],
        "effect_tags": ["fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_711_500_000_000,
        "rng_seed": "w40-a-go-05-seed",
    })

    # --- Eval Repo 1: cenkalti/backoff (MIT, pure Go stdlib) ---
    repo_ev = "cenkalti/backoff"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    bo_files: dict[str, str] = {}
    for fn in ["backoff.go", "error.go", "exponential.go", "retry.go", "ticker.go", "timer.go"]:
        bo_files[f"backoff/{fn}"] = read_repo_file("track_a", repo_ev, fn)
    go_mod_ev = "module w40backoff\n\ngo 1.23\n"

    main_go_ev01 = """\
package main

import (
\t"context"
\t"fmt"
\t"io"
\t"net/http"
\t"os"
\t"strings"
\t"time"
\t"w40backoff/backoff"
)

func fetchHealth(baseURL string) (int, string, error) {
\tattempts := 0
\tbo := backoff.NewConstantBackOff(1 * time.Millisecond)
\tbody, err := backoff.Retry(context.Background(), func() (string, error) {
\t\tattempts++
\t\tresp, err := http.Get(baseURL + "/v1/health")
\t\tif err != nil {
\t\t\treturn "", err
\t\t}
\t\tdefer resp.Body.Close()
\t\tif resp.StatusCode == 503 {
\t\t\treturn "", fmt.Errorf("status 503")
\t\t}
\t\traw, _ := io.ReadAll(resp.Body)
\t\treturn strings.TrimSpace(string(raw)), nil
\t}, backoff.WithBackOff(bo), backoff.WithMaxTries(3))
\treturn attempts, body, err
}

func main() {
\tbaseURL := strings.TrimRight(os.Getenv("API_BASE_URL"), "/")
\tattempts, body, err := fetchHealth(baseURL)
\tif err != nil {
\t\tos.Exit(1)
\t}
\tmsg := fmt.Sprintf(`{"attempts":%d,"body":%s}`, attempts, body)
\t_ = os.WriteFile("health.tmp", []byte(msg), 0644)
\t_ = os.Rename("health.tmp", "health.json")
\tfmt.Println(msg)
}
"""
    specs.append({
        "pair_id": "w40-a-go-ev01",
        "split": "eval",
        "language": "go",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "Go cenkalti/backoff HTTP health check with 503 retry counterfactual",
        "files": {
            "go.mod": go_mod_ev,
            **bo_files,
            "main.go": main_go_ev01,
        },
        "http_routes": [
            {"method": "GET", "path": "/v1/health", "status": 200, "body": {"ok": True, "region": "us-west"}},
        ],
        "compile_cmd": ["go", "build", "-o", "app", "."],
        "cmd": ["./app"],
        "faults": [{"kind": "http_status_override", "url_pattern": "/v1/health", "status": 503, "at_call_index": 0}],
        "effect_tags": ["http.request", "fs.rename", "chaos.http_503"],
        "fake_epoch_ms": 1_711_600_000_000,
        "rng_seed": "w40-a-go-ev01-seed",
    })

    return specs


def _rust_specs() -> list[dict[str, Any]]:
    """3 strictly disjoint Rust OSS repos: 2 train (4 pairs = 8 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: BurntSushi/same-file (MIT) ---
    repo1 = "BurntSushi/same-file"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    sf_unix = read_repo_file("track_a", repo1, "src/unix.rs")

    main_rs_01 = """\
mod unix;
#[derive(Debug, PartialEq, Eq)]
pub struct Handle(unix::Handle);
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn check_identity(a: &str, b: &str) -> Result<bool, std::io::Error> {
    let h1 = unix::Handle::from_path(a)?;
    let h2 = unix::Handle::from_path(b)?;
    Ok(h1 == h2)
}

fn main() {
    let same = match check_identity("primary.txt", "alias.txt") {
        Ok(v) => v,
        Err(_) => {
            fs::write("check.json", "{\\"ok\\":false,\\"reason\\":\\"enoent\\"}\\n").unwrap();
            println!("{{\\"ok\\":false,\\"reason\\":\\"enoent\\"}}");
            std::process::exit(2);
        }
    };
    let out = format!("{{\\"ok\\":true,\\"same\\":{}}}", same);
    fs::write("check.tmp", format!("{}\\n", out)).unwrap();
    fs::rename("check.tmp", "check.json").unwrap();
    fs::set_permissions("check.json", fs::Permissions::from_mode(0o600)).unwrap();
    println!("{}", out);
}
"""
    sf_compile = ["rustc", "--edition=2021", "-A", "warnings", "main.rs", "-o", "app"]
    specs.append({
        "pair_id": "w40-a-rs-01",
        "split": "train",
        "language": "rust",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Rust BurntSushi/same-file unix Handle inode identity + rename/chmod with ENOENT chaos",
        "files": {
            "unix.rs": sf_unix,
            "main.rs": main_rs_01,
            "primary.txt": "alpha\n",
            "alias.txt": "beta\n",
        },
        "compile_cmd": sf_compile,
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "alias.txt"}],
        "effect_tags": ["fs.stat", "fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_712_100_000_000,
        "rng_seed": "w40-a-rs-01-seed",
    })

    main_rs_02 = """\
mod unix;
#[derive(Debug, PartialEq, Eq)]
pub struct Handle(unix::Handle);
use std::fs;
use std::process::Command;

fn frame_bytes(raw: &[u8]) -> Vec<u8> {
    let header: [u8; 4] = [0x57, 0x34, 0x30, raw.len() as u8];
    let mut framed = Vec::new();
    framed.extend_from_slice(&header);
    framed.extend_from_slice(raw);
    framed
}

fn main() {
    let h = unix::Handle::from_path("data.bin").unwrap();
    let raw = fs::read("data.bin").unwrap();
    let framed = frame_bytes(&raw);
    fs::write("framed.bin", &framed).unwrap();
    let _same = h == unix::Handle::from_path("data.bin").unwrap();

    let status = Command::new("sqlite3")
        .args(["-bail", "app.db", "INSERT INTO blobs(name, size_bytes) VALUES ('framed.bin', 12);"])
        .output()
        .unwrap();
    if !status.status.success() {
        fs::write("result.json", "{\\"ok\\":false,\\"db\\":\\"constraint_error\\"}\\n").unwrap();
        println!("{{\\"ok\\":false,\\"db\\":\\"constraint_error\\"}}");
        std::process::exit(4);
    }
    println!("{{\\"ok\\":true,\\"bytes\\":{}}}", framed.len());
}
"""
    specs.append({
        "pair_id": "w40-a-rs-02",
        "split": "train",
        "language": "rust",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Rust BurntSushi/same-file binary framing + sqlite3 proc.exec with DB constraint chaos",
        "files": {
            "unix.rs": sf_unix,
            "main.rs": main_rs_02,
            "data.bin": b"\x10\x20\x30\x40\x50\x60\x70\x80",
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE blobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, size_bytes INTEGER NOT NULL);",
        },
        "compile_cmd": sf_compile,
        "cmd": ["./app"],
        "faults": [{"kind": "db_constraint_error", "table": "blobs", "message": "quota exceeded"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "proc.exec", "db.exec", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_712_200_000_000,
        "rng_seed": "w40-a-rs-02-seed",
    })

    # --- Train Repo 2: mrhooray/crc-rs (MIT) ---
    repo2 = "mrhooray/crc-rs"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    crc_table = read_repo_file("track_a", repo2, "src/table.rs")
    crc_util = read_repo_file("track_a", repo2, "src/util.rs")
    crc32_rs = read_repo_file("track_a", repo2, "src/crc32.rs")

    crc_root_header = """\
pub mod crc_catalog {
    #[derive(Clone, Copy)]
    pub struct Algorithm<W> {
        pub width: u8,
        pub poly: W,
        pub init: W,
        pub refin: bool,
        pub refout: bool,
        pub xorout: W,
        pub check: W,
        pub residue: W,
    }
    pub const CRC_32_ISO_HDLC: Algorithm<u32> = Algorithm {
        width: 32, poly: 0x04c11db7, init: 0xffffffff,
        refin: true, refout: true, xorout: 0xffffffff,
        check: 0xcbf43926, residue: 0xdebb20e3,
    };
}
pub use crc_catalog::Algorithm;
pub trait Width: 'static {}
impl Width for u32 {}
pub trait Implementation {
    type Data<W>;
}
mod private {
    pub trait Sealed {}
    impl Sealed for super::Table<0> {}
    impl Sealed for super::Table<1> {}
    impl Sealed for super::Table<16> {}
}
#[derive(Copy, Clone)]
pub struct Table<const L: usize> {}
pub type NoTable = Table<0>;
impl<const L: usize> Implementation for Table<L> {
    type Data<W> = [[W; 256]; L];
}
pub struct Crc<W: Width, I: Implementation = Table<1>> {
    pub algorithm: &'static Algorithm<W>,
    pub data: I::Data<W>,
}
pub struct Digest<'a, W: Width, I: Implementation = Table<1>> {
    crc: &'a Crc<W, I>,
    value: W,
}
mod table;
mod util;
mod crc32;
"""
    main_rs_03 = crc_root_header + """\
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn compute_crc_frame(raw: &[u8]) -> (u32, Vec<u8>) {
    let engine = Crc::<u32>::new(&crc_catalog::CRC_32_ISO_HDLC);
    let checksum = engine.checksum(raw);
    let mut out_bin = raw.to_vec();
    out_bin.extend_from_slice(&checksum.to_be_bytes());
    (checksum, out_bin)
}

fn main() {
    let raw = match fs::read("packet.bin") {
        Ok(b) => b,
        Err(_) => {
            fs::write("crc_out.json", "{\\"ok\\":false,\\"err\\":\\"enoent\\"}\\n").unwrap();
            println!("{{\\"ok\\":false,\\"err\\":\\"enoent\\"}}");
            std::process::exit(2);
        }
    };
    let (checksum, out_bin) = compute_crc_frame(&raw);
    fs::write("packet_crc.bin", &out_bin).unwrap();
    fs::set_permissions("packet_crc.bin", fs::Permissions::from_mode(0o600)).unwrap();
    let js = format!("{{\\"ok\\":true,\\"crc32\\":\\"{:08x}\\",\\"len\\":{}}}", checksum, out_bin.len());
    fs::write("crc_out.tmp", format!("{}\\n", js)).unwrap();
    fs::rename("crc_out.tmp", "crc_out.json").unwrap();
    println!("{}", js);
}
"""
    specs.append({
        "pair_id": "w40-a-rs-03",
        "split": "train",
        "language": "rust",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Rust mrhooray/crc-rs binary CRC-32 framing + chmod/rename with ENOENT chaos",
        "files": {
            "table.rs": crc_table,
            "util.rs": crc_util,
            "crc32.rs": crc32_rs,
            "main.rs": main_rs_03,
            "packet.bin": b"123456789\x00\xab\xcd",
        },
        "compile_cmd": ["rustc", "--edition=2021", "-A", "warnings", "main.rs", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "packet.bin"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "fs.chmod", "fs.rename", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_712_300_000_000,
        "rng_seed": "w40-a-rs-03-seed",
    })

    main_rs_04 = crc_root_header + """\
use std::fs;
use std::process::Command;

fn sign_chunk(raw: &[u8]) -> String {
    let engine = Crc::<u32>::new(&crc_catalog::CRC_32_ISO_HDLC);
    format!("{:08x}", engine.checksum(raw))
}

fn main() {
    let raw = fs::read("chunk.bin").unwrap();
    let checksum = sign_chunk(&raw);
    let out = Command::new("bash")
        .args(["sign_crc.sh", &checksum])
        .output()
        .unwrap();
    if !out.status.success() {
        fs::write("signed.json", "{\\"ok\\":false,\\"childExit\\":19}\\n").unwrap();
        println!("{{\\"ok\\":false,\\"childExit\\":19}}");
        std::process::exit(5);
    }
    let sig = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let js = format!("{{\\"ok\\":true,\\"crc32\\":\\"{}\\",\\"sig\\":\\"{}\\"}}", checksum, sig);
    fs::write("signed.tmp", format!("{}\\n", js)).unwrap();
    fs::rename("signed.tmp", "signed.json").unwrap();
    println!("{}", js);
}
"""
    sign_sh = "#!/usr/bin/env bash\nprintf 'sig:%s\\n' \"$1\"\n"
    specs.append({
        "pair_id": "w40-a-rs-04",
        "split": "train",
        "language": "rust",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Rust mrhooray/crc-rs + child bash signer with proc_nonzero_exit chaos",
        "files": {
            "table.rs": crc_table,
            "util.rs": crc_util,
            "crc32.rs": crc32_rs,
            "sign_crc.sh": sign_sh,
            "main.rs": main_rs_04,
            "chunk.bin": b"wave40-rust-crc\x00\x01",
        },
        "compile_cmd": ["rustc", "--edition=2021", "-A", "warnings", "main.rs", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 19, "stderr": "signer offline\n"}],
        "effect_tags": ["fs.readBytes", "proc.exec", "fs.rename", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_712_400_000_000,
        "rng_seed": "w40-a-rs-04-seed",
    })

    # --- Eval Repo 1: unicode-rs/unicode-width (MIT/Apache-2.0) ---
    repo_ev = "unicode-rs/unicode-width"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    width_info_rs = read_repo_file("track_a", repo_ev, "src/gen/width_info.rs")

    main_rs_ev01 = """\
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WidthInfo(pub u16);
mod width_info;
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn encode_widths(text: &str) -> Vec<u8> {
    let mut codes = Vec::new();
    for line in text.lines() {
        let wi = match line.trim() {
            "lf" => WidthInfo::LINE_FEED,
            "emoji" => WidthInfo::EMOJI_MODIFIER,
            "regional" => WidthInfo::REGIONAL_INDICATOR,
            _ => WidthInfo::DEFAULT,
        };
        codes.extend_from_slice(&wi.0.to_be_bytes());
    }
    codes
}

fn main() {
    let raw = match fs::read("widths.txt") {
        Ok(b) => b,
        Err(_) => {
            fs::write("widths_out.json", "{\\"ok\\":false,\\"err\\":\\"eacces\\"}\\n").unwrap();
            println!("{{\\"ok\\":false,\\"err\\":\\"eacces\\"}}");
            std::process::exit(3);
        }
    };
    let text = String::from_utf8_lossy(&raw);
    let codes = encode_widths(&text);
    fs::write("widths.bin", &codes).unwrap();
    fs::set_permissions("widths.bin", fs::Permissions::from_mode(0o600)).unwrap();
    let js = format!("{{\\"ok\\":true,\\"bytes\\":{}}}", codes.len());
    fs::write("widths_out.tmp", format!("{}\\n", js)).unwrap();
    fs::rename("widths_out.tmp", "widths_out.json").unwrap();
    println!("{}", js);
}
"""
    specs.append({
        "pair_id": "w40-a-rs-ev01",
        "split": "eval",
        "language": "rust",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "Rust unicode-width binary encoding + chmod/rename with EACCES chaos",
        "files": {
            "width_info.rs": width_info_rs,
            "main.rs": main_rs_ev01,
            "widths.txt": "lf\nemoji\nregional\ndefault\n",
        },
        "compile_cmd": ["rustc", "--edition=2021", "-A", "warnings", "main.rs", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_eacces", "path": "widths.txt"}],
        "effect_tags": ["fs.readText", "fs.writeBytes", "fs.chmod", "fs.rename", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_712_500_000_000,
        "rng_seed": "w40-a-rs-ev01-seed",
    })

    return specs


def _c_specs() -> list[dict[str, Any]]:
    """3 strictly disjoint compact C OSS repos: 2 train (4 pairs = 8 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: rafagafe/base64 (MIT) ---
    repo1 = "rafagafe/base64"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    b64_h = read_repo_file("track_a", repo1, "base64.h")
    b64_c = read_repo_file("track_a", repo1, "base64.c")

    main_c_01 = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/time.h>
#include "base64.h"

static void encode_token(const uint8_t *rnd, size_t n, char *out) {
    bintob64(out, rnd, n);
}

int main(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    uint8_t rnd[6];
    if (getrandom(rnd, sizeof(rnd), 0) != (ssize_t)sizeof(rnd)) return 9;
    char tok[32];
    encode_token(rnd, sizeof(rnd), tok);

    FILE *lfp = fopen("audit.log.tmp", "w");
    FILE *in = fopen("job.txt", "r");
    int rc = 0;
    char buf[64] = "missing";
    if (!in) {
        fprintf(lfp, "ERROR job missing tok=%s\n", tok);
        rc = 2;
    } else {
        if (fgets(buf, sizeof(buf), in)) {
            buf[strcspn(buf, "\r\n")] = '\0';
        }
        fclose(in);
        fprintf(lfp, "INFO job=%s ts=%ld tok=%s\n", buf, (long)tv.tv_sec, tok);
    }
    fclose(lfp);
    rename("audit.log.tmp", "audit.log");
    chmod("audit.log", 0600);
    struct stat st;
    stat("audit.log", &st);
    printf("{\"rc\":%d,\"ts\":%ld,\"tok\":\"%s\",\"job\":\"%s\",\"logBytes\":%ld}\n",
           rc, (long)tv.tv_sec, tok, buf, (long)st.st_size);
    return rc;
}
"""
    specs.append({
        "pair_id": "w40-a-c-01",
        "split": "train",
        "language": "c",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "C rafagafe/base64 deterministic clock/RNG + atomic rename/chmod/stat with ENOENT chaos",
        "files": {
            "base64.h": b64_h,
            "base64.c": b64_c,
            "main.c": main_c_01,
            "job.txt": "nightly-backup\n",
        },
        "compile_cmd": ["gcc", "-O0", "-w", "main.c", "base64.c", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "job.txt"}],
        "effect_tags": ["time.now", "rand.bytes", "fs.rename", "fs.chmod", "fs.stat", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_713_100_000_000,
        "rng_seed": "w40-a-c-01-seed",
    })

    main_c_02 = r"""
#include <fcntl.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>
#include "base64.h"

static size_t roundtrip_frame(const uint8_t *in, size_t n, char *b64_out, uint8_t *bin_out) {
    bintob64(b64_out, in, n);
    uint8_t *end = (uint8_t *)b64tobin(bin_out, b64_out);
    if (!end) return 0;
    size_t m = (size_t)(end - bin_out);
    for (size_t i = 0; i < m; i++) bin_out[i] ^= 0x5a;
    return m;
}

int main(void) {
    int lfd = open("app.lock", O_CREAT | O_RDWR, 0644);
    flock(lfd, LOCK_EX | LOCK_NB);

    FILE *fp = fopen("secret.bin", "rb");
    if (!fp) {
        FILE *ofp = fopen("result.json", "w");
        fputs("{\"ok\":false,\"err\":\"eacces\"}\n", ofp);
        fclose(ofp);
        flock(lfd, LOCK_UN);
        close(lfd);
        puts("{\"ok\":false,\"err\":\"eacces\"}");
        return 3;
    }
    uint8_t buf[64], dec[64];
    char b64[128];
    size_t n = fread(buf, 1, sizeof(buf), fp);
    fclose(fp);
    size_t m = roundtrip_frame(buf, n, b64, dec);
    FILE *out = fopen("xor.bin", "wb");
    fwrite(dec, 1, m, out);
    fclose(out);
    flock(lfd, LOCK_UN);
    close(lfd);
    printf("{\"ok\":true,\"b64\":\"%s\",\"bytes\":%zu}\n", b64, m);
    return 0;
}
"""
    specs.append({
        "pair_id": "w40-a-c-02",
        "split": "train",
        "language": "c",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "C rafagafe/base64 + flock + binary roundtrip codec with EACCES chaos",
        "files": {
            "base64.h": b64_h,
            "base64.c": b64_c,
            "main.c": main_c_02,
            "secret.bin": b"\x00\x11\x22\x33\x44\x55\x66\x77",
        },
        "compile_cmd": ["gcc", "-O0", "-w", "main.c", "base64.c", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_eacces", "path": "secret.bin"}],
        "effect_tags": ["fs.lock", "fs.readBytes", "fs.writeBytes", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_713_200_000_000,
        "rng_seed": "w40-a-c-02-seed",
    })

    # --- Train Repo 2: rmind/rhashmap (BSD-2-Clause) ---
    repo2 = "rmind/rhashmap"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    rhm_h = read_repo_file("track_a", repo2, "src/rhashmap.h")
    rhm_c = read_repo_file("track_a", repo2, "src/rhashmap.c")
    rhm_fd = read_repo_file("track_a", repo2, "src/fastdiv.h")
    rhm_u = read_repo_file("track_a", repo2, "src/utils.h")
    rhm_m = read_repo_file("track_a", repo2, "src/murmurhash.c")
    rhm_s = read_repo_file("track_a", repo2, "src/siphash.c")
    rhm_files = {
        "rhashmap.h": rhm_h,
        "rhashmap.c": rhm_c,
        "fastdiv.h": rhm_fd,
        "utils.h": rhm_u,
        "murmurhash.c": rhm_m,
        "siphash.c": rhm_s,
    }
    rhm_compile = ["gcc", "-O0", "-w", "main.c", "rhashmap.c", "murmurhash.c", "siphash.c", "-o", "app"]

    main_c_03 = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "rhashmap.h"

static unsigned int load_unique_keys(rhashmap_t *hm, FILE *fp) {
    char line[64];
    unsigned int unique = 0;
    while (fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;
        size_t len = strlen(line);
        if (!rhashmap_get(hm, line, len)) {
            rhashmap_put(hm, line, len, (void *)1);
            unique++;
        }
    }
    return unique;
}

int main(void) {
    rhashmap_t *hm = rhashmap_create(0, RHM_NONCRYPTO);
    FILE *fp = fopen("kv.txt", "r");
    if (!fp) {
        rhashmap_destroy(hm);
        FILE *ofp = fopen("counts.json", "w");
        fputs("{\"ok\":false,\"count\":0}\n", ofp);
        fclose(ofp);
        puts("{\"ok\":false,\"count\":0}");
        return 2;
    }
    unsigned int sz = load_unique_keys(hm, fp);
    fclose(fp);
    int has_alpha = rhashmap_get(hm, "alpha", 5) != NULL;
    FILE *tmp = fopen("counts.tmp", "w");
    fprintf(tmp, "{\"ok\":true,\"unique\":%u,\"hasAlpha\":%s}\n", sz, has_alpha ? "true" : "false");
    fclose(tmp);
    rename("counts.tmp", "counts.json");
    chmod("counts.json", 0640);
    printf("{\"ok\":true,\"unique\":%u,\"hasAlpha\":%s}\n", sz, has_alpha ? "true" : "false");
    rhashmap_destroy(hm);
    return 0;
}
"""
    specs.append({
        "pair_id": "w40-a-c-03",
        "split": "train",
        "language": "c",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "C rmind/rhashmap deduplication + atomic rename/chmod with ENOENT chaos",
        "files": {
            **rhm_files,
            "main.c": main_c_03,
            "kv.txt": "alpha\nbeta\nalpha\ngamma\n",
        },
        "compile_cmd": rhm_compile,
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "kv.txt"}],
        "effect_tags": ["fs.readText", "fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_713_300_000_000,
        "rng_seed": "w40-a-c-03-seed",
    })

    main_c_04 = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include "rhashmap.h"

static unsigned int populate_map(void) {
    rhashmap_t *hm = rhashmap_create(0, RHM_NONCRYPTO);
    rhashmap_put(hm, "k1", 2, (void *)"v1");
    rhashmap_put(hm, "k2", 2, (void *)"v2");
    unsigned int sz = 0;
    uintmax_t iter = RHM_WALK_BEGIN;
    size_t klen = 0;
    void *val = NULL;
    while (rhashmap_walk(hm, &iter, &klen, &val) != NULL) sz++;
    rhashmap_destroy(hm);
    return sz;
}

int main(void) {
    unsigned int sz = populate_map();
    pid_t pid = fork();
    if (pid == 0) {
        execlp("bash", "bash", "persist.sh", "2", (char *)NULL);
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    if (code != 0) {
        FILE *ofp = fopen("sync.json", "w");
        fprintf(ofp, "{\"ok\":false,\"childExit\":%d}\n", code);
        fclose(ofp);
        printf("{\"ok\":false,\"childExit\":%d}\n", code);
        return 5;
    }
    printf("{\"ok\":true,\"keys\":%u,\"childExit\":0}\n", sz);
    return 0;
}
"""
    persist_sh_04 = "#!/usr/bin/env bash\nprintf 'keys=%s\\n' \"$1\" > persisted.txt\n"
    specs.append({
        "pair_id": "w40-a-c-04",
        "split": "train",
        "language": "c",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "C rmind/rhashmap + fork/exec child script with proc_nonzero_exit chaos",
        "files": {
            **rhm_files,
            "persist.sh": persist_sh_04,
            "main.c": main_c_04,
        },
        "compile_cmd": rhm_compile,
        "cmd": ["./app"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 13, "stderr": "persist error\n"}],
        "effect_tags": ["proc.exec", "fs.writeText", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_713_400_000_000,
        "rng_seed": "w40-a-c-04-seed",
    })

    # --- Eval Repo 1: openxc/emhashmap (BSD-2-Clause) ---
    repo_ev = "openxc/emhashmap"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    em_h = read_repo_file("track_a", repo_ev, "emhashmap.h")
    em_c = read_repo_file("track_a", repo_ev, "emhashmap.c")

    main_c_ev01 = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/time.h>
#include "emhashmap.h"

static int index_entries(HashMap *hm) {
    static int v1 = 10, v2 = 20;
    emhashmap_put(hm, 101, &v1);
    emhashmap_put(hm, 202, &v2);
    return emhashmap_size(hm);
}

static size_t seal_payload(const uint8_t *rnd, const uint8_t *data, size_t n, uint8_t *out) {
    memcpy(out, rnd, 4);
    memcpy(out + 4, data, n);
    return n + 4;
}

int main(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    uint8_t rnd[4];
    if (getrandom(rnd, sizeof(rnd), 0) != 4) return 9;

    HashMap hm;
    emhashmap_initialize(&hm, 8, 0.75f);
    int cnt = index_entries(&hm);
    FILE *fp = fopen("events.bin", "rb");
    if (!fp) {
        emhashmap_deinitialize(&hm);
        printf("{\"ok\":false,\"entries\":%d,\"err\":\"enoent\"}\n", cnt);
        return 2;
    }
    uint8_t data[32];
    size_t n = fread(data, 1, sizeof(data), fp);
    fclose(fp);
    emhashmap_deinitialize(&hm);

    uint8_t out_bin[36];
    size_t total = seal_payload(rnd, data, n, out_bin);
    FILE *ofp = fopen("sealed.tmp", "wb");
    fwrite(out_bin, 1, total, ofp);
    fclose(ofp);
    rename("sealed.tmp", "sealed.bin");
    printf("{\"ok\":true,\"ts\":%ld,\"entries\":%d,\"outBytes\":%zu}\n",
           (long)tv.tv_sec, cnt, total);
    return 0;
}
"""
    specs.append({
        "pair_id": "w40-a-c-ev01",
        "split": "eval",
        "language": "c",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "C openxc/emhashmap binary sealing + det clock/RNG + rename with ENOENT chaos",
        "files": {
            "emhashmap.h": em_h,
            "emhashmap.c": em_c,
            "main.c": main_c_ev01,
            "events.bin": b"\xde\xad\xbe\xef\x01\x02",
        },
        "compile_cmd": ["gcc", "-O0", "-w", "main.c", "emhashmap.c", "-o", "app"],
        "cmd": ["./app"],
        "faults": [{"kind": "fs_enoent", "path": "events.bin"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "fs.rename", "time.now", "rand.bytes", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_713_500_000_000,
        "rng_seed": "w40-a-c-ev01-seed",
    })

    return specs


def _js_specs() -> list[dict[str, Any]]:
    """3 strictly disjoint Node/JS OSS repos (zero external deps): 2 train (4 pairs = 8 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: ygoe/msgpack.js (MIT) ---
    repo1 = "ygoe/msgpack.js"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    msgpack_js = read_repo_file("track_a", repo1, "msgpack.js")

    driver_js_01 = """\
const fs = require("fs");
const msgpack = require("./msgpack.js");

function readInput(path) {
  return fs.readFileSync(path);
}

function transformRecord(raw) {
  const obj = msgpack.deserialize(new Uint8Array(raw));
  obj.processed = true;
  return { obj, encoded: Buffer.from(msgpack.serialize(obj)) };
}

function writeAtomic(buf) {
  fs.writeFileSync("output.tmp", buf);
  fs.renameSync("output.tmp", "output.mpk");
  fs.chmodSync("output.mpk", 0o600);
}

function run() {
  let raw;
  try {
    raw = readInput("input.mpk");
  } catch (err) {
    const out = { ok: false, err: err.code || "ENOENT" };
    fs.writeFileSync("decoded.json", JSON.stringify(out));
    console.log(JSON.stringify(out));
    process.exit(2);
  }
  const { obj, encoded } = transformRecord(raw);
  writeAtomic(encoded);
  console.log(JSON.stringify({ ok: true, id: obj.id, bytes: encoded.length, hex: encoded.toString("hex") }));
}
run();
"""
    mpk_bytes = b"\x82\xa2id\x2a\xa3tag\xa2v2"
    specs.append({
        "pair_id": "w40-a-js-01",
        "split": "train",
        "language": "javascript",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Node.js ygoe/msgpack.js binary MessagePack round-trip + rename/chmod with ENOENT chaos",
        "files": {
            "msgpack.js": msgpack_js,
            "driver.js": driver_js_01,
            "input.mpk": mpk_bytes,
        },
        "cmd": ["node", "driver.js"],
        "faults": [{"kind": "fs_enoent", "path": "input.mpk"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_714_100_000_000,
        "rng_seed": "w40-a-js-01-seed",
    })

    driver_js_02 = """\
const fs = require("fs");
const { spawnSync } = require("child_process");
const msgpack = require("./msgpack.js");

function packFrame(tag, count) {
  return Buffer.from(msgpack.serialize({ tag, count }));
}

function verifyChild(path) {
  return spawnSync("bash", ["check_frame.sh", path], { encoding: "utf8" });
}

function run() {
  const ts = Math.floor(Date.now() / 1000);
  const packed = packFrame("batch", 3);
  fs.writeFileSync("frame.bin", packed);
  const child = verifyChild("frame.bin");
  if (child.status !== 0) {
    const out = { ok: false, childExit: child.status, ts };
    fs.writeFileSync("summary.json", JSON.stringify(out));
    console.log(JSON.stringify(out));
    process.exit(5);
  }
  const out = { ok: true, childOut: child.stdout.trim(), ts, bytes: packed.length };
  fs.writeFileSync("summary.tmp", JSON.stringify(out));
  fs.renameSync("summary.tmp", "summary.json");
  console.log(JSON.stringify(out));
}
run();
"""
    check_frame_sh = "#!/usr/bin/env bash\nn=$(wc -c < \"$1\")\nprintf '%d\\n' \"$n\"\n"
    specs.append({
        "pair_id": "w40-a-js-02",
        "split": "train",
        "language": "javascript",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Node.js ygoe/msgpack.js + det time.now + child bash verifier with proc_nonzero_exit chaos",
        "files": {
            "msgpack.js": msgpack_js,
            "check_frame.sh": check_frame_sh,
            "driver.js": driver_js_02,
        },
        "cmd": ["node", "driver.js"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 23, "stderr": "check failed\n"}],
        "effect_tags": ["time.now", "fs.writeBytes", "proc.exec", "fs.rename", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_714_200_000_000,
        "rng_seed": "w40-a-js-02-seed",
    })

    # --- Train Repo 2: lukeed/ms (MIT, zero external deps!) ---
    repo2 = "lukeed/ms"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    ms_src = read_repo_file("track_a", repo2, "src/index.js")

    driver_js_03 = """\
import fs from "fs";
import http from "http";
import { parse, format } from "./ms.mjs";

function fetchOnce(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let data = "";
      res.on("data", (c) => { data += c; });
      res.on("end", () => resolve({ status: res.statusCode, body: data }));
    }).on("error", reject);
  });
}

function summarizeTtl(ttlStr) {
  const millis = parse(ttlStr);
  return { millis, pretty: format(millis, true) };
}

async function run() {
  const base = process.env.API_BASE_URL.replace(/\\/+$/, "");
  let attempts = 0;
  let resp = null;
  while (attempts < 3) {
    attempts++;
    resp = await fetchOnce(base + "/v1/policy");
    if (resp.status === 200) break;
  }
  const parsed = JSON.parse(resp.body);
  const ttlInfo = summarizeTtl(parsed.ttl);
  const out = { ok: true, attempts, ...ttlInfo };
  fs.writeFileSync("policy.tmp", JSON.stringify(out));
  fs.renameSync("policy.tmp", "policy.json");
  console.log(JSON.stringify(out));
}
run();
"""
    specs.append({
        "pair_id": "w40-a-js-03",
        "split": "train",
        "language": "javascript",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Node.js lukeed/ms duration parser + loopback HTTP 503 retry counterfactual",
        "files": {
            "ms.mjs": ms_src,
            "driver.mjs": driver_js_03,
        },
        "http_routes": [
            {"method": "GET", "path": "/v1/policy", "status": 200, "body": {"ttl": "2m 30s"}},
        ],
        "cmd": ["node", "driver.mjs"],
        "faults": [{"kind": "http_status_override", "url_pattern": "/v1/policy", "status": 503, "at_call_index": 0}],
        "effect_tags": ["http.request", "fs.rename", "chaos.http_503"],
        "fake_epoch_ms": 1_714_300_000_000,
        "rng_seed": "w40-a-js-03-seed",
    })

    driver_js_04 = """\
import fs from "fs";
import { spawnSync } from "child_process";
import { parse } from "./ms.mjs";

function computeWindowMs(spec) {
  return parse(spec);
}

function insertWindow(msVal) {
  const sql = `BEGIN; INSERT INTO windows(label, ms) VALUES ('retry', ${msVal}); COMMIT;`;
  return spawnSync("sqlite3", ["-bail", "app.db", sql], { encoding: "utf8" });
}

function run() {
  const msVal = computeWindowMs("45s");
  const proc = insertWindow(msVal);
  if (proc.status !== 0) {
    const errOut = { ok: false, ms: msVal, dbError: true };
    fs.writeFileSync("win.json", JSON.stringify(errOut));
    console.log(JSON.stringify(errOut));
    process.exit(4);
  }
  const okOut = { ok: true, ms: msVal, dbError: false };
  fs.writeFileSync("win.tmp", JSON.stringify(okOut));
  fs.renameSync("win.tmp", "win.json");
  console.log(JSON.stringify(okOut));
}
run();
"""
    specs.append({
        "pair_id": "w40-a-js-04",
        "split": "train",
        "language": "javascript",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Node.js lukeed/ms + child sqlite3 DB commit with constraint rollback chaos",
        "files": {
            "ms.mjs": ms_src,
            "driver.mjs": driver_js_04,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE windows (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, ms INTEGER NOT NULL);",
        },
        "cmd": ["node", "driver.mjs"],
        "faults": [{"kind": "db_constraint_error", "table": "windows", "message": "windows readonly"}],
        "effect_tags": ["proc.exec", "db.exec", "fs.rename", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_714_400_000_000,
        "rng_seed": "w40-a-js-04-seed",
    })

    # --- Eval Repo 1: alexei/sprintf.js (BSD-3-Clause) ---
    repo_ev = "alexei/sprintf.js"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    sprintf_js = read_repo_file("track_a", repo_ev, "src/sprintf.js")

    driver_js_ev01 = """\
const fs = require("fs");
const { sprintf } = require("./sprintf.js");

function formatMetrics(data) {
  return sprintf("svc=%s p99=%.2fms ok=%d\\n", data.svc, data.p99, data.ok);
}

function run() {
  let data;
  try {
    data = JSON.parse(fs.readFileSync("metrics.json", "utf8"));
  } catch (err) {
    const out = { ok: false, code: err.code || "EACCES" };
    fs.writeFileSync("report.txt", sprintf("ERR:%s\\n", out.code));
    console.log(JSON.stringify(out));
    process.exit(3);
  }
  const line = formatMetrics(data);
  fs.writeFileSync("report.tmp", line);
  fs.renameSync("report.tmp", "report.txt");
  fs.chmodSync("report.txt", 0o640);
  const st = fs.statSync("report.txt");
  console.log(JSON.stringify({ ok: true, bytes: st.size, line: line.trim() }));
}
run();
"""
    specs.append({
        "pair_id": "w40-a-js-ev01",
        "split": "eval",
        "language": "javascript",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "Node.js alexei/sprintf.js report formatter + rename/chmod/stat with EACCES chaos",
        "files": {
            "sprintf.js": sprintf_js,
            "driver.js": driver_js_ev01,
            "metrics.json": json.dumps({"svc": "billing", "p99": 12.5, "ok": 42}),
        },
        "cmd": ["node", "driver.js"],
        "faults": [{"kind": "fs_eacces", "path": "metrics.json"}],
        "effect_tags": ["fs.readText", "fs.rename", "fs.chmod", "fs.stat", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_714_500_000_000,
        "rng_seed": "w40-a-js-ev01-seed",
    })

    return specs


def _ruby_specs() -> list[dict[str, Any]]:
    """3 strictly disjoint Ruby OSS repos: 2 train (4 pairs = 8 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: socketry/timers (MIT) ---
    repo1 = "socketry/timers"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    timers_events = read_repo_file("track_a", repo1, "lib/timers/events.rb")
    timers_heap = read_repo_file("track_a", repo1, "lib/timers/priority_heap.rb")
    timers_timer = read_repo_file("track_a", repo1, "lib/timers/timer.rb")

    driver_rb_01 = """\
require "json"
require_relative "timers/priority_heap"
require_relative "timers/timer"
require_relative "timers/events"

def run_scheduler
  File.open("sched.lock", File::RDWR | File::CREAT, 0o644) do |lf|
    lf.flock(File::LOCK_EX | File::LOCK_NB)
    begin
      items = JSON.parse(File.read("schedule.json"))
    rescue Errno::ENOENT
      out = { "ok" => false, "err" => "enoent" }
      File.write("fired.json", JSON.generate(out))
      puts JSON.generate(out)
      exit 2
    ensure
      lf.flock(File::LOCK_UN)
    end
    events = Timers::Events.new
    fired = []
    items.each do |it|
      events.schedule(it["at"], -> { fired << it["name"] })
    end
    events.fire(10)
    out = { "ok" => true, "fired" => fired }
    File.write("fired.tmp", JSON.generate(out))
    File.rename("fired.tmp", "fired.json")
    File.chmod(0o600, "fired.json")
    puts JSON.generate(out)
  end
end

run_scheduler
"""
    specs.append({
        "pair_id": "w40-a-rb-01",
        "split": "train",
        "language": "ruby",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Ruby socketry/timers priority-heap scheduler + flock/rename/chmod with ENOENT chaos",
        "files": {
            "timers/priority_heap.rb": timers_heap,
            "timers/timer.rb": timers_timer,
            "timers/events.rb": timers_events,
            "driver.rb": driver_rb_01,
            "schedule.json": json.dumps([
                {"at": 8, "name": "flush"},
                {"at": 3, "name": "ingest"},
                {"at": 15, "name": "later"},
            ]),
        },
        "cmd": ["ruby", "driver.rb"],
        "faults": [{"kind": "fs_enoent", "path": "schedule.json"}],
        "effect_tags": ["fs.lock", "fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_715_100_000_000,
        "rng_seed": "w40-a-rb-01-seed",
    })

    driver_rb_02 = """\
require "json"
require "net/http"
require "uri"
require_relative "timers/priority_heap"
require_relative "timers/timer"
require_relative "timers/events"

def poll_api
  uri = URI.parse(ENV["API_BASE_URL"].chomp("/") + "/v1/jobs")
  attempts = 0
  body = nil
  3.times do
    attempts += 1
    res = Net::HTTP.get_response(uri)
    if res.code == "200"
      body = JSON.parse(res.body)
      break
    end
  end
  events = Timers::Events.new
  order = []
  (body["jobs"] || []).each { |j| events.schedule(j["prio"], -> { order << j["id"] }) }
  events.fire(100)
  out = { "attempts" => attempts, "order" => order }
  File.write("order.tmp", JSON.generate(out))
  File.rename("order.tmp", "order.json")
  puts JSON.generate(out)
end

poll_api
"""
    specs.append({
        "pair_id": "w40-a-rb-02",
        "split": "train",
        "language": "ruby",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "Ruby socketry/timers + Net::HTTP loopback API with HTTP 503 retry counterfactual",
        "files": {
            "timers/priority_heap.rb": timers_heap,
            "timers/timer.rb": timers_timer,
            "timers/events.rb": timers_events,
            "driver.rb": driver_rb_02,
        },
        "http_routes": [
            {"method": "GET", "path": "/v1/jobs", "status": 200, "body": {"jobs": [{"id": "b", "prio": 5}, {"id": "a", "prio": 2}]}},
        ],
        "cmd": ["ruby", "driver.rb"],
        "faults": [{"kind": "http_status_override", "url_pattern": "/v1/jobs", "status": 503, "at_call_index": 0}],
        "effect_tags": ["http.request", "fs.rename", "chaos.http_503"],
        "fake_epoch_ms": 1_715_200_000_000,
        "rng_seed": "w40-a-rb-02-seed",
    })

    # --- Train Repo 2: tilo/smarter_csv (MIT) ---
    repo2 = "tilo/smarter_csv"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    hash_tx = read_repo_file("track_a", repo2, "lib/smarter_csv/hash_transformations.rb")
    hdr_tx = read_repo_file("track_a", repo2, "lib/smarter_csv/header_transformations.rb")

    driver_rb_03 = """\
require "json"
require_relative "smarter_csv/hash_transformations"

def pack_records
  ts = Time.now.to_i
  begin
    raw = JSON.parse(File.read("rows.json"))
  rescue Errno::EACCES
    out = { "ok" => false, "err" => "eacces", "ts" => ts }
    File.write("packed.json", JSON.generate(out))
    puts JSON.generate(out)
    exit 3
  end
  cleaned = raw.map do |r|
    SmarterCSV::HashTransformations.transform(r, { remove_empty_values: true, remove_zero_values: false, convert_values_to_numeric: true })
  end
  blob = [cleaned.length, cleaned.first["qty"].to_i, ts].pack("NNN")
  File.binwrite("packed.bin", blob)
  puts JSON.generate({ "ok" => true, "rows" => cleaned.length, "ts" => ts, "hex" => blob.unpack1("H*") })
end

pack_records
"""
    specs.append({
        "pair_id": "w40-a-rb-03",
        "split": "train",
        "language": "ruby",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Ruby tilo/smarter_csv hash transform + binary pack + det time.now with EACCES chaos",
        "files": {
            "smarter_csv/hash_transformations.rb": hash_tx,
            "driver.rb": driver_rb_03,
            "rows.json": json.dumps([{"sku": "A1", "qty": "12", "note": ""}, {"sku": "B2", "qty": "5", "note": "ok"}]),
        },
        "cmd": ["ruby", "driver.rb"],
        "faults": [{"kind": "fs_eacces", "path": "rows.json"}],
        "effect_tags": ["fs.writeBytes", "time.now", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_715_300_000_000,
        "rng_seed": "w40-a-rb-03-seed",
    })

    driver_rb_04 = """\
require "json"
require "open3"
require_relative "smarter_csv/header_transformations"

def import_headers
  raw_headers = ["User Name", "Total USD"]
  norm = SmarterCSV::HeaderTransformations.transform(raw_headers, { downcase_header: true, strip_whitespace: true, strings_as_keys: true })
  sql = "BEGIN; INSERT INTO cols(name) VALUES ('#{norm[0]}'), ('#{norm[1]}'); COMMIT;"
  _out, _err, status = Open3.capture3("sqlite3", "-bail", "app.db", sql)
  if !status.success?
    res = { "ok" => false, "norm" => norm, "db" => "constraint_error" }
    File.write("import.json", JSON.generate(res))
    puts JSON.generate(res)
    exit 4
  end
  res = { "ok" => true, "norm" => norm }
  File.write("import.tmp", JSON.generate(res))
  File.rename("import.tmp", "import.json")
  puts JSON.generate(res)
end

import_headers
"""
    specs.append({
        "pair_id": "w40-a-rb-04",
        "split": "train",
        "language": "ruby",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "Ruby tilo/smarter_csv header transform + child sqlite3 DB commit with constraint chaos",
        "files": {
            "smarter_csv/header_transformations.rb": hdr_tx,
            "driver.rb": driver_rb_04,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE cols (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL);",
        },
        "cmd": ["ruby", "driver.rb"],
        "faults": [{"kind": "db_constraint_error", "table": "cols", "message": "cols readonly"}],
        "effect_tags": ["proc.exec", "db.exec", "fs.rename", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_715_400_000_000,
        "rng_seed": "w40-a-rb-04-seed",
    })

    # --- Eval Repo 1: jm/toml (MIT) ---
    repo_ev = "jm/toml"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    toml_gen = read_repo_file("track_a", repo_ev, "lib/toml/generator.rb")
    toml_key = read_repo_file("track_a", repo_ev, "lib/toml/key.rb")
    toml_mp = read_repo_file("track_a", repo_ev, "lib/toml/monkey_patch.rb")

    driver_rb_ev01 = """\
$LOAD_PATH.unshift(__dir__)
require "json"
require "open3"
require "toml/key"
require "toml/monkey_patch"
require "toml/generator"

def export_toml
  doc = { "service" => "api", "port" => 8080 }
  body = TOML::Generator.new(doc).body
  File.write("app.toml.tmp", body)
  File.rename("app.toml.tmp", "app.toml")
  out, _err, status = Open3.capture3("bash", "validate_toml.sh", "app.toml")
  if !status.success?
    res = { "ok" => false, "childExit" => status.exitstatus }
    puts JSON.generate(res)
    exit 5
  end
  puts JSON.generate({ "ok" => true, "lines" => out.strip.to_i })
end

export_toml
"""
    val_sh = "#!/usr/bin/env bash\nn=0\nwhile IFS= read -r _; do n=$((n+1)); done < \"$1\"\nprintf '%d\\n' \"$n\"\n"
    specs.append({
        "pair_id": "w40-a-rb-ev01",
        "split": "eval",
        "language": "ruby",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "Ruby jm/toml generator + atomic rename + child bash validator with proc_nonzero_exit chaos",
        "files": {
            "toml/key.rb": toml_key,
            "toml/monkey_patch.rb": toml_mp,
            "toml/generator.rb": toml_gen,
            "validate_toml.sh": val_sh,
            "driver.rb": driver_rb_ev01,
        },
        "cmd": ["ruby", "driver.rb"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 14, "stderr": "toml invalid\n"}],
        "effect_tags": ["fs.rename", "proc.exec", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_715_500_000_000,
        "rng_seed": "w40-a-rb-ev01-seed",
    })

    return specs


def _php_specs() -> list[dict[str, Any]]:
    """3 strictly disjoint PHP OSS repos: 2 train (5 pairs = 10 rows) + 1 eval (1 pair = 2 rows)."""
    specs: list[dict[str, Any]] = []

    # --- Train Repo 1: paragonie/constant_time_encoding (MIT) ---
    repo1 = "paragonie/constant_time_encoding"
    _, meta1 = ensure_oss_repo("track_a", repo1)
    ct_binary = read_repo_file("track_a", repo1, "src/Binary.php")
    ct_iface = read_repo_file("track_a", repo1, "src/EncoderInterface.php")
    ct_hex = read_repo_file("track_a", repo1, "src/Hex.php")

    driver_php_01 = """\
<?php
require_once __DIR__ . '/src/Binary.php';
require_once __DIR__ . '/src/EncoderInterface.php';
require_once __DIR__ . '/src/Hex.php';
use ParagonIE\\ConstantTime\\Hex;

function seal_token(): int {
    $ts = time();
    $hdr = pack('N', $ts);
    if (!file_exists('token.bin')) {
        $out = ['ok' => false, 'err' => 'enoent', 'ts' => $ts];
        file_put_contents('sealed.json', json_encode($out));
        echo json_encode($out) . "\\n";
        return 2;
    }
    $raw = file_get_contents('token.bin');
    $combined = $hdr . $raw;
    file_put_contents('sealed.tmp', $combined);
    rename('sealed.tmp', 'sealed.bin');
    $out = ['ok' => true, 'ts' => $ts, 'hex' => Hex::encode($combined), 'bytes' => strlen($combined)];
    echo json_encode($out) . "\\n";
    return 0;
}
exit(seal_token());
"""
    specs.append({
        "pair_id": "w40-a-php-01",
        "split": "train",
        "language": "php",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "PHP paragonie/constant_time_encoding binary Hex codec + det time.now + rename with ENOENT chaos",
        "files": {
            "src/Binary.php": ct_binary,
            "src/EncoderInterface.php": ct_iface,
            "src/Hex.php": ct_hex,
            "driver.php": driver_php_01,
            "token.bin": b"\x00\xca\xfe\xba\xbe\x01",
        },
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "fs_enoent", "path": "token.bin"}],
        "effect_tags": ["fs.readBytes", "fs.writeBytes", "time.now", "fs.rename", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_716_100_000_000,
        "rng_seed": "w40-a-php-01-seed",
    })

    driver_php_02 = """\
<?php
require_once __DIR__ . '/src/Binary.php';
require_once __DIR__ . '/src/EncoderInterface.php';
require_once __DIR__ . '/src/Hex.php';
use ParagonIE\\ConstantTime\\Hex;

function decode_locked(): int {
    $lf = fopen('codec.lock', 'c+');
    flock($lf, LOCK_EX | LOCK_NB);
    $raw = @file_get_contents('secret.hex');
    if ($raw === false) {
        flock($lf, LOCK_UN);
        fclose($lf);
        $out = ['ok' => false, 'err' => 'eacces'];
        file_put_contents('decoded.json', json_encode($out));
        echo json_encode($out) . "\\n";
        return 3;
    }
    $bin = Hex::decode(trim($raw));
    file_put_contents('decoded.bin', $bin);
    chmod('decoded.bin', 0600);
    $st = stat('decoded.bin');
    flock($lf, LOCK_UN);
    fclose($lf);
    echo json_encode(['ok' => true, 'bytes' => $st['size']]) . "\\n";
    return 0;
}
exit(decode_locked());
"""
    specs.append({
        "pair_id": "w40-a-php-02",
        "split": "train",
        "language": "php",
        "repo": repo1,
        "repo_meta": meta1,
        "title": "PHP paragonie/constant_time_encoding locked Hex decode + chmod/stat with EACCES chaos",
        "files": {
            "src/Binary.php": ct_binary,
            "src/EncoderInterface.php": ct_iface,
            "src/Hex.php": ct_hex,
            "driver.php": driver_php_02,
            "secret.hex": "00010203deadbeef\n",
        },
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "fs_eacces", "path": "secret.hex"}],
        "effect_tags": ["fs.lock", "fs.writeBytes", "fs.chmod", "fs.stat", "chaos.fs_eacces"],
        "fake_epoch_ms": 1_716_200_000_000,
        "rng_seed": "w40-a-php-02-seed",
    })

    # --- Train Repo 2: jenssegers/optimus (MIT) ---
    repo2 = "jenssegers/optimus"
    _, meta2 = ensure_oss_repo("track_a", repo2)
    optimus_php = read_repo_file("track_a", repo2, "src/Optimus.php")

    driver_php_03 = """\
<?php
require_once __DIR__ . '/src/Optimus.php';
use Jenssegers\\Optimus\\Optimus;

function run_migration(): int {
    $opt = new Optimus(1580030173, 59260789, 1163945558);
    $enc1 = $opt->encode(101);
    $enc2 = $opt->encode(202);
    $pdo = new PDO('sqlite:app.db');
    $pdo->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
    $pdo->beginTransaction();
    try {
        $stmt = $pdo->prepare('INSERT INTO encoded_ids(raw_id, obf_id) VALUES (?, ?)');
        $stmt->execute([101, $enc1]);
        $stmt->execute([202, $enc2]);
        $pdo->commit();
        $out = ['ok' => true, 'committed' => 2, 'enc1' => $enc1, 'enc2' => $enc2];
        $rc = 0;
    } catch (PDOException $e) {
        $pdo->rollBack();
        $out = ['ok' => false, 'committed' => 0, 'rolledBack' => true];
        $rc = 4;
    }
    file_put_contents('mig.tmp', json_encode($out));
    rename('mig.tmp', 'mig.json');
    chmod('mig.json', 0640);
    echo json_encode($out) . "\\n";
    return $rc;
}
exit(run_migration());
"""
    specs.append({
        "pair_id": "w40-a-php-03",
        "split": "train",
        "language": "php",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "PHP jenssegers/optimus + PDO SQLite transaction rollback on DB constraint error",
        "files": {
            "src/Optimus.php": optimus_php,
            "driver.php": driver_php_03,
        },
        "initial_db": {
            "path": "app.db",
            "schema_sql": "CREATE TABLE encoded_ids (id INTEGER PRIMARY KEY AUTOINCREMENT, raw_id INTEGER NOT NULL, obf_id INTEGER NOT NULL);",
            "seed_sql": "INSERT INTO encoded_ids(raw_id, obf_id) VALUES (1, 999);",
        },
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "db_constraint_error", "table": "encoded_ids", "message": "duplicate constraint"}],
        "effect_tags": ["db.exec", "fs.rename", "fs.chmod", "chaos.db_constraint_error"],
        "fake_epoch_ms": 1_716_300_000_000,
        "rng_seed": "w40-a-php-03-seed",
    })

    driver_php_04 = """\
<?php
require_once __DIR__ . '/src/Optimus.php';
use Jenssegers\\Optimus\\Optimus;

function fetch_and_encode(): int {
    $opt = new Optimus(1580030173, 59260789, 1163945558);
    $url = rtrim(getenv('API_BASE_URL'), '/') . '/v1/user';
    $ctx = stream_context_create(['http' => ['ignore_errors' => true, 'timeout' => 3]]);
    $attempts = 0;
    $data = null;
    for ($i = 0; $i < 3; $i++) {
        $attempts++;
        $body = file_get_contents($url, false, $ctx);
        $statusLine = $http_response_header[0] ?? '';
        if (strpos($statusLine, ' 200 ') !== false) {
            $data = json_decode($body, true);
            break;
        }
    }
    $obf = $opt->encode((int)$data['id']);
    $out = ['attempts' => $attempts, 'rawId' => (int)$data['id'], 'obfId' => $obf];
    file_put_contents('user.tmp', json_encode($out));
    rename('user.tmp', 'user.json');
    echo json_encode($out) . "\\n";
    return 0;
}
exit(fetch_and_encode());
"""
    specs.append({
        "pair_id": "w40-a-php-04",
        "split": "train",
        "language": "php",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "PHP jenssegers/optimus + loopback HTTP fetch with HTTP 503 retry counterfactual",
        "files": {
            "src/Optimus.php": optimus_php,
            "driver.php": driver_php_04,
        },
        "http_routes": [
            {"method": "GET", "path": "/v1/user", "status": 200, "body": {"id": 42}},
        ],
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "http_status_override", "url_pattern": "/v1/user", "status": 503, "at_call_index": 0}],
        "effect_tags": ["http.request", "fs.rename", "chaos.http_503"],
        "fake_epoch_ms": 1_716_400_000_000,
        "rng_seed": "w40-a-php-04-seed",
    })

    driver_php_05 = """\
<?php
require_once __DIR__ . '/src/Optimus.php';
use Jenssegers\\Optimus\\Optimus;

function verify_via_child(): int {
    $opt = new Optimus(1580030173, 59260789, 1163945558);
    $obf = $opt->encode(77);
    $desc = [1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
    $proc = proc_open(['bash', 'audit_id.sh', (string)$obf], $desc, $pipes);
    $stdout = trim(stream_get_contents($pipes[1]));
    fclose($pipes[1]);
    fclose($pipes[2]);
    $code = proc_close($proc);
    if ($code !== 0) {
        $out = ['ok' => false, 'childExit' => $code, 'obf' => $obf];
        file_put_contents('audit.json', json_encode($out));
        echo json_encode($out) . "\\n";
        return 5;
    }
    $out = ['ok' => true, 'childOut' => $stdout, 'obf' => $obf];
    file_put_contents('audit.tmp', json_encode($out));
    rename('audit.tmp', 'audit.json');
    echo json_encode($out) . "\\n";
    return 0;
}
exit(verify_via_child());
"""
    audit_sh = "#!/usr/bin/env bash\nprintf 'verified:%s\\n' \"$1\"\n"
    specs.append({
        "pair_id": "w40-a-php-05",
        "split": "train",
        "language": "php",
        "repo": repo2,
        "repo_meta": meta2,
        "title": "PHP jenssegers/optimus + proc_open child script with proc_nonzero_exit chaos",
        "files": {
            "src/Optimus.php": optimus_php,
            "audit_id.sh": audit_sh,
            "driver.php": driver_php_05,
        },
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "proc_nonzero_exit", "cmd": "bash", "exit_code": 21, "stderr": "audit failed\n"}],
        "effect_tags": ["proc.exec", "fs.rename", "chaos.proc_nonzero_exit"],
        "fake_epoch_ms": 1_716_500_000_000,
        "rng_seed": "w40-a-php-05-seed",
    })

    # --- Eval Repo 1: sebastianbergmann/version (BSD-3-Clause) ---
    repo_ev = "sebastianbergmann/version"
    _, meta_ev = ensure_oss_repo("track_a", repo_ev)
    version_php = read_repo_file("track_a", repo_ev, "src/Version.php")

    driver_php_ev01 = """\
<?php
require_once __DIR__ . '/src/Version.php';
use SebastianBergmann\\Version;

function build_version_info(): int {
    $raw = @file_get_contents('release.txt');
    if ($raw === false) {
        $v = new Version('4.0', '.');
        $rc = 2;
        $fallback = true;
    } else {
        $v = new Version(trim($raw), '.');
        $rc = 0;
        $fallback = false;
    }
    $out = ['version' => $v->asString(), 'fallback' => $fallback];
    file_put_contents('version.tmp', json_encode($out));
    rename('version.tmp', 'version.json');
    chmod('version.json', 0644);
    echo json_encode($out) . "\\n";
    return $rc;
}
exit(build_version_info());
"""
    specs.append({
        "pair_id": "w40-a-php-ev01",
        "split": "eval",
        "language": "php",
        "repo": repo_ev,
        "repo_meta": meta_ev,
        "title": "PHP sebastianbergmann/version semver + rename/chmod with ENOENT fallback to dev",
        "files": {
            "src/Version.php": version_php,
            "driver.php": driver_php_ev01,
            "release.txt": "4.0.2\n",
        },
        "cmd": ["php", "driver.php"],
        "faults": [{"kind": "fs_enoent", "path": "release.txt"}],
        "effect_tags": ["fs.readText", "fs.rename", "fs.chmod", "chaos.fs_enoent"],
        "fake_epoch_ms": 1_716_600_000_000,
        "rng_seed": "w40-a-php-ev01-seed",
    })

    return specs


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest all Track A Capture v2 paired Happy + Chaos rows with fault-tolerant isolation."""
    all_specs: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in (
        ("python", _py_specs),
        ("go", _go_specs),
        ("rust", _rust_specs),
        ("c", _c_specs),
        ("javascript", _js_specs),
        ("ruby", _ruby_specs),
        ("php", _php_specs),
    ):
        try:
            all_specs.extend(fn())
        except Exception as exc:
            errors.append({"task_id": f"track_a:{label}", "error": f"{type(exc).__name__}: {exc}"})

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for spec in all_specs:
        pid = spec["pair_id"]
        try:
            happy_row, chaos_row = build_track_a_pair_rows(**spec)
            if spec["split"] == "eval":
                eval_rows.extend([happy_row, chaos_row])
            else:
                train_rows.extend([happy_row, chaos_row])
        except Exception as exc:
            errors.append({"task_id": pid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
