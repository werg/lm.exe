"""Track 6 — `cli-stateful-world` (20 tasks: 10 JS/TS + 10 Python, 5 causal pairs).

Brand-new JS/TS and Python `executionKind: "cli"` & `worldMode: "stateful"` tasks with live
mutable `fs`/`kv`/`env` (`initialWorld` -> `expectedFinalWorld`) plus hybrid `http.request`
and `shell.exec`, strictly disjoint from Wave 4/5/6/Stage 12/RealExecBench v1.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from tinker_js.runner import Bridge
from tinker_py.codec import encode_readable

TRACK_NAME = "cli-stateful-world"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tool_msg(calls: list[tuple[str, str, list[Any]]], thinking: str) -> dict[str, Any]:
    tool_calls = [
        {
            "type": "function",
            "id": cid,
            "function": {"name": op, "arguments": _json_compact({"arguments": args})},
        }
        for cid, op, args in calls
    ]
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": tool_calls,
    }


def _complete_msg(action: dict[str, Any], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": "```json\n" + _json_compact(action) + "\n```"},
        ],
    }


def _run_scripted_via_bridge(
    bridge: Bridge,
    *,
    task: dict[str, Any],
    actions: list[dict[str, Any]],
    pair_id: str | None,
    lang: str,
    features: list[str],
    tier: int = 4,
) -> dict[str, Any]:
    started = bridge.request("start", task=task)
    session_id = started["sessionId"]
    messages = copy.deepcopy(started["messages"])
    try:
        grade: dict[str, Any] = {}
        for idx, act in enumerate(actions):
            is_final = idx == len(actions) - 1
            messages.append(copy.deepcopy(act))
            step_act = act if act.get("tool_calls") else act["content"][-1]["text"]
            res = bridge.request("step", sessionId=session_id, action=step_act, generatedTokens=0)
            messages.extend(copy.deepcopy(res.get("messages") or []))
            if is_final:
                if not res.get("done"):
                    raise AssertionError(f"{task['id']}: final action did not finish episode")
                grade = res.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                if not grade.get("success"):
                    raise AssertionError(f"{task['id']}: live bridge grade failed: {grade}")
            elif res.get("done"):
                raise AssertionError(f"{task['id']}: premature done at step {idx}: {res.get('grade')}")
    finally:
        bridge.request("close", sessionId=session_id)

    src_blob = task.get("source") or _json_compact({"entryFile": task.get("entryFile"), "files": sorted((task.get("files") or {}).items())})
    source_hash = _sha256(src_blob)
    schema = "readable-py-execution/1" if lang == "py" else "readable-js-execution/1"
    all_feats = sorted(set(["polyglot-bench-v1", TRACK_NAME, lang, *features, *(["causal-pair"] if pair_id else [])]))
    return {
        "schema": schema,
        "id": task["id"],
        "family": task["family"],
        "language": lang,
        "track": TRACK_NAME,
        "split": "test",
        "pair_id": pair_id,
        "sourceHash": source_hash,
        "split_component": _sha256(f"{TRACK_NAME}:{task['family']}:{source_hash}"),
        "task": task,
        "messages": messages,
        "metadata": {
            "track": TRACK_NAME,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "language": lang,
            "tier": tier,
            "features": all_feats,
            "executionKind": task.get("executionKind", "function"),
            "worldMode": task.get("worldMode", "stateful"),
            "externalCalls": int(grade.get("externalCalls") or 0),
            "worldCalls": int(grade.get("worldCalls") or 0),
        },
    }


def _build_js_ts_items(bridge: Bridge) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Pair 1 (JS CLI + Stateful World): Freight Manifest Sync (2 tasks, identical prompt/world flip)
    # -------------------------------------------------------------------------
    js_sync_src = """async function main(argv, stdin) {
  const depot = await env.get('PEB_DEPOT');
  const rawCfg = await fs.readText('/depot/policy.json');
  const prevSeq = await kv.get('manifest:seq');
  const cfg = JSON.parse(rawCfg);
  const lines = stdin.trim().split('\\n').filter(Boolean);
  let totalKg = 0;
  for (const ln of lines) {
    const [, kgStr] = ln.split(':');
    totalKg += Number(kgStr);
  }
  const status = totalKg > cfg.maxKg ? 'OVERWEIGHT' : 'READY';
  const nextSeq = (prevSeq ?? 0) + 1;
  const report = JSON.stringify({depot, seq: nextSeq, count: lines.length, totalKg, status});
  await kv.set('manifest:seq', nextSeq);
  await kv.set('manifest:last', status);
  await fs.writeText('/depot/report.json', report);
  console.log(status + ':' + totalKg + ':seq=' + nextSeq);
  return status === 'READY' ? 0 : 1;
}"""
    stdin_manifest = "crateA:140\ncrateB:210\ncrateC:95\n"
    for side, max_kg, status, exit_code in (
        ("ready", 500, "READY", 0),
        ("overweight", 400, "OVERWEIGHT", 1),
    ):
        policy_txt = _json_compact({"maxKg": max_kg})
        report_txt = _json_compact({"depot": "rotterdam", "seq": 8, "count": 3, "totalKg": 445, "status": status})
        stdout_txt = f"{status}:445:seq=8\n"
        task = {
            "id": f"peb-clist-js-manifest-{side}",
            "family": "peb-clist-js-depot-manifest",
            "language": "js",
            "source": js_sync_src,
            "entry": "main",
            "executionMode": "native",
            "executionKind": "cli",
            "argv": ["node", "manifest.js", "--strict"],
            "stdin": stdin_manifest,
            "expectedCli": {"exitCode": exit_code, "stdout": stdout_txt, "stderr": ""},
            "worldMode": "stateful",
            "initialWorld": {
                "env": {"PEB_DEPOT": "rotterdam"},
                "fs": {"/depot/policy.json": policy_txt},
                "kv": {"manifest:seq": 7},
            },
            "expectedFinalWorld": {
                "fs": {"/depot/policy.json": policy_txt, "/depot/report.json": report_txt},
                "kv": {"manifest:seq": 8, "manifest:last": status},
            },
            "args": [],
            "fixture": {"calls": []},
        }
        actions = [
            _tool_msg(
                [
                    ("c1", "env.get", ["PEB_DEPOT"]),
                    ("c2", "fs.readText", ["/depot/policy.json"]),
                    ("c3", "kv.get", ["manifest:seq"]),
                ],
                "Batch commutative reads for depot env, policy JSON, and sequence counter.",
            ),
            _tool_msg(
                [("c4", "kv.set", ["manifest:seq", 8])],
                f"Parsed totalKg=445 vs maxKg={max_kg} -> status={status}; increment manifest:seq to 8.",
            ),
            _tool_msg(
                [("c5", "kv.set", ["manifest:last", status])],
                f"Record manifest:last={status} in KV.",
            ),
            _tool_msg(
                [("c6", "fs.writeText", ["/depot/report.json", report_txt])],
                "Write final manifest report JSON to /depot/report.json.",
            ),
            _complete_msg(
                {"type": "complete", "kind": "cli", "exitCode": exit_code, "stdout": stdout_txt, "stderr": ""},
                f"Complete CLI with exitCode={exit_code} and stdout line.",
            ),
        ]
        rows.append(_run_scripted_via_bridge(
            bridge, task=task, actions=actions,
            pair_id="peb-clist-pair-js-manifest", lang="js",
            features=["cli", "stateful-world", "batched-reads", "fs", "kv", "env"],
        ))

    # -------------------------------------------------------------------------
    # Pair 2 (TS Stateful World + Hybrid http.request): Certificate Renewal (2 tasks)
    # -------------------------------------------------------------------------
    ts_cert_src = """async function renewCert(domain: string): Promise<Record<string, any>> {
  const hasOld = await fs.exists('/certs/' + domain + '.pem');
  const prevAttempts = (await kv.get('attempts:' + domain)) ?? 0;
  const resp = await fetch('https://acme.peb/renew/' + domain, {method: 'POST', headers: {'x-old': String(hasOld)}, body: domain});
  if (resp.status === 200) {
    await fs.writeText('/certs/' + domain + '.pem', resp.body);
    await kv.set('attempts:' + domain, 0);
    await kv.set('status:' + domain, 'active');
    return {domain, renewed: true, status: 200};
  }
  await fs.appendText('/certs/errors.log', domain + ':' + resp.status + '\\n');
  await kv.set('attempts:' + domain, prevAttempts + 1);
  await kv.set('status:' + domain, 'retry');
  return {domain, renewed: false, status: resp.status};
}"""
    for side, status_code, body_txt in (("ok", 200, "CERT-V2-PEM"), ("err503", 503, "rate-limited")):
        renewed = status_code == 200
        http_args = ["https://acme.peb/renew/api.peb", "POST", {"x-old": "true"}, "api.peb"]
        http_res = {"status": status_code, "url": "https://acme.peb/renew/api.peb", "headers": {}, "body": body_txt}
        init_fs = {"/certs/api.peb.pem": "CERT-V1-PEM", "/certs/errors.log": ""}
        if renewed:
            exp_fs = {"/certs/api.peb.pem": body_txt, "/certs/errors.log": ""}
            exp_kv = {"attempts:api.peb": 0, "status:api.peb": "active"}
        else:
            exp_fs = {"/certs/api.peb.pem": "CERT-V1-PEM", "/certs/errors.log": "api.peb:503\n"}
            exp_kv = {"attempts:api.peb": 2, "status:api.peb": "retry"}
        out_val = {"domain": "api.peb", "renewed": renewed, "status": status_code}
        task = {
            "id": f"peb-clist-ts-cert-{side}",
            "family": "peb-clist-ts-acme-renew",
            "language": "ts",
            "source": ts_cert_src,
            "entry": "renewCert",
            "executionMode": "native",
            "worldMode": "stateful",
            "initialWorld": {"fs": init_fs, "kv": {"attempts:api.peb": 1}, "env": {}},
            "expectedFinalWorld": {"fs": exp_fs, "kv": exp_kv},
            "declaredTools": ["http.request"],
            "args": ["api.peb"],
            "expectedOutcome": {"kind": "return", "arguments": ["api.peb"], "value": out_val},
            "fixture": {"calls": [{"operation": "http.request", "arguments": http_args, "status": "fulfilled", "result": http_res}]},
        }
        actions = [
            _tool_msg(
                [("c1", "fs.exists", ["/certs/api.peb.pem"]), ("c2", "kv.get", ["attempts:api.peb"])],
                "Check existing certificate and previous retry attempt count in parallel.",
            ),
            _tool_msg([("c3", "http.request", http_args)], "Send POST renewal request to ACME endpoint."),
        ]
        if renewed:
            actions.extend([
                _tool_msg([("c4", "fs.writeText", ["/certs/api.peb.pem", body_txt])], "HTTP 200: overwrite certificate PEM."),
                _tool_msg([("c5", "kv.set", ["attempts:api.peb", 0])], "Reset attempts counter to 0."),
                _tool_msg([("c6", "kv.set", ["status:api.peb", "active"])], "Mark certificate status active."),
            ])
        else:
            actions.extend([
                _tool_msg([("c4", "fs.appendText", ["/certs/errors.log", "api.peb:503\n"])], "HTTP 503: append failure line to errors.log."),
                _tool_msg([("c5", "kv.set", ["attempts:api.peb", 2])], "Increment retry attempts to 2."),
                _tool_msg([("c6", "kv.set", ["status:api.peb", "retry"])], "Mark certificate status retry."),
            ])
        actions.append(_complete_msg(
            {"type": "complete", "kind": "return", "arguments": ["api.peb"], "value": out_val},
            "Return certificate renewal verdict.",
        ))
        rows.append(_run_scripted_via_bridge(
            bridge, task=task, actions=actions,
            pair_id="peb-clist-pair-ts-cert-http", lang="ts",
            features=["typescript", "stateful-world", "http.request", "batched-reads", "fs", "kv"],
        ))

    # -------------------------------------------------------------------------
    # Pair 3 (JS CLI + Stateful World): --apply vs --dry-run migration (2 tasks)
    # -------------------------------------------------------------------------
    js_prune_src = """async function main(argv, stdin) {
  const apply = argv.includes('--apply');
  const stale = await kv.get('cache:staleKey');
  const draft = await fs.readText('/stage/next.conf');
  if (apply) {
    await fs.rename('/stage/next.conf', '/live/active.conf');
    await kv.delete('cache:staleKey');
    await kv.set('deploy:mode', 'applied');
    console.log('APPLIED:' + stale + ':' + draft.length);
  } else {
    console.log('DRYRUN:' + stale + ':' + draft.length);
  }
  return 0;
}"""
    for side, flag in (("apply", "--apply"), ("dryrun", "--dry-run")):
        is_apply = flag == "--apply"
        stdout_txt = f"{'APPLIED' if is_apply else 'DRYRUN'}:old-v3:12\n"
        init_world = {
            "fs": {"/stage/next.conf": "workers=4;\n\n"},
            "kv": {"cache:staleKey": "old-v3"},
            "env": {},
        }
        if is_apply:
            exp_world = {"fs": {"/live/active.conf": "workers=4;\n\n"}, "kv": {"deploy:mode": "applied"}}
        else:
            exp_world = {"fs": {"/stage/next.conf": "workers=4;\n\n"}, "kv": {"cache:staleKey": "old-v3"}}
        task = {
            "id": f"peb-clist-js-prune-{side}",
            "family": "peb-clist-js-config-promote",
            "language": "js",
            "source": js_prune_src,
            "entry": "main",
            "executionMode": "native",
            "executionKind": "cli",
            "argv": ["node", "promote.js", flag],
            "stdin": "",
            "expectedCli": {"exitCode": 0, "stdout": stdout_txt, "stderr": ""},
            "worldMode": "stateful",
            "initialWorld": init_world,
            "expectedFinalWorld": exp_world,
            "args": [],
            "fixture": {"calls": []},
        }
        actions = [
            _tool_msg(
                [("c1", "kv.get", ["cache:staleKey"]), ("c2", "fs.readText", ["/stage/next.conf"])],
                "Read stale KV key and staged config text in parallel.",
            ),
        ]
        if is_apply:
            actions.extend([
                _tool_msg([("c3", "fs.rename", ["/stage/next.conf", "/live/active.conf"])], "Move staged config to /live/active.conf."),
                _tool_msg([("c4", "kv.delete", ["cache:staleKey"])], "Delete stale KV entry."),
                _tool_msg([("c5", "kv.set", ["deploy:mode", "applied"])], "Set deploy:mode=applied."),
            ])
        actions.append(_complete_msg(
            {"type": "complete", "kind": "cli", "exitCode": 0, "stdout": stdout_txt, "stderr": ""},
            f"Complete config promotion CLI in {side} mode.",
        ))
        rows.append(_run_scripted_via_bridge(
            bridge, task=task, actions=actions,
            pair_id="peb-clist-pair-js-apply-flag", lang="js",
            features=["cli", "stateful-world", "fs.rename", "kv.delete"],
        ))

    # -------------------------------------------------------------------------
    # 4 JS/TS Singletons (shell.exec, fs.mkdir/copyFile/unlink, CLI error exit, hybrid http+shell)
    # -------------------------------------------------------------------------
    # Singleton 1: JS CLI + shell.exec + fs.writeText
    js_sh_src = """async function main(argv, stdin) {
  const pkg = argv[2] ?? 'app.tgz';
  const out = await host.shellExec('sha256sum /dist/' + pkg);
  const hash = out.stdout.trim().split(' ')[0].slice(0, 10);
  await fs.writeText('/dist/SHA256', pkg + '=' + hash + '\\n');
  await kv.set('artifact:sha', hash);
  console.log('SIGNED:' + hash);
  return 0;
}"""
    task_sh = {
        "id": "peb-clist-js-shell-sign",
        "family": "peb-clist-js-artifact-signer",
        "language": "js",
        "source": js_sh_src,
        "entry": "main",
        "executionMode": "native",
        "executionKind": "cli",
        "argv": ["node", "sign.js", "bundle-2.tgz"],
        "stdin": "",
        "expectedCli": {"exitCode": 0, "stdout": "SIGNED:9f84c210ab\n", "stderr": ""},
        "worldMode": "stateful",
        "initialWorld": {"fs": {"/dist/bundle-2.tgz": "binary-stub"}, "kv": {}, "env": {}},
        "expectedFinalWorld": {
            "fs": {"/dist/bundle-2.tgz": "binary-stub", "/dist/SHA256": "bundle-2.tgz=9f84c210ab\n"},
            "kv": {"artifact:sha": "9f84c210ab"},
        },
        "declaredTools": ["shell.exec"],
        "args": [],
        "fixture": {
            "calls": [{
                "operation": "shell.exec",
                "arguments": ["sha256sum /dist/bundle-2.tgz"],
                "status": "fulfilled",
                "result": {"exitCode": 0, "stdout": "9f84c210ab55ee  /dist/bundle-2.tgz\n", "stderr": ""},
            }]
        },
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_sh,
        actions=[
            _tool_msg([("c1", "shell.exec", ["sha256sum /dist/bundle-2.tgz"])], "Run sha256sum via shell.exec."),
            _tool_msg([("c2", "fs.writeText", ["/dist/SHA256", "bundle-2.tgz=9f84c210ab\n"])], "Write digest file."),
            _tool_msg([("c3", "kv.set", ["artifact:sha", "9f84c210ab"])], "Persist digest in KV."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 0, "stdout": "SIGNED:9f84c210ab\n", "stderr": ""}, "Emit SIGNED output."),
        ],
        pair_id=None, lang="js", features=["cli", "stateful-world", "shell.exec", "fs", "kv"],
    ))

    # Singleton 2: TS Stateful fs.mkdir + fs.copyFile + fs.readdir + fs.unlink + kv.keys
    ts_fs_src = """async function archiveBatch(srcDir: string, dstDir: string): Promise<Record<string, any>> {
  const entries = await fs.readdir(srcDir);
  await fs.mkdir(dstDir);
  for (const name of entries) {
    await fs.copyFile(srcDir + '/' + name, dstDir + '/' + name);
    await fs.unlink(srcDir + '/' + name);
  }
  const keys = await kv.keys();
  await kv.set('archived:count', entries.length);
  return {moved: entries, existingKeys: keys.length};
}"""
    task_ts_fs = {
        "id": "peb-clist-ts-fs-archive",
        "family": "peb-clist-ts-batch-archiver",
        "language": "ts",
        "source": ts_fs_src,
        "entry": "archiveBatch",
        "executionMode": "native",
        "worldMode": "stateful",
        "initialWorld": {
            "fs": {"/inbox/a.csv": "1,2", "/inbox/b.csv": "3,4"},
            "kv": {"job:id": "j9"},
            "env": {},
        },
        "expectedFinalWorld": {
            "fs": {"/archive/a.csv": "1,2", "/archive/b.csv": "3,4"},
            "kv": {"job:id": "j9", "archived:count": 2},
        },
        "args": ["/inbox", "/archive"],
        "expectedOutcome": {"kind": "return", "arguments": ["/inbox", "/archive"], "value": {"moved": ["a.csv", "b.csv"], "existingKeys": 1}},
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_ts_fs,
        actions=[
            _tool_msg([("c1", "fs.readdir", ["/inbox"])], "List /inbox entries."),
            _tool_msg([("c2", "fs.mkdir", ["/archive"])], "Create /archive directory."),
            _tool_msg([("c3", "fs.copyFile", ["/inbox/a.csv", "/archive/a.csv"])], "Copy a.csv to /archive."),
            _tool_msg([("c4", "fs.unlink", ["/inbox/a.csv"])], "Remove /inbox/a.csv."),
            _tool_msg([("c5", "fs.copyFile", ["/inbox/b.csv", "/archive/b.csv"])], "Copy b.csv to /archive."),
            _tool_msg([("c6", "fs.unlink", ["/inbox/b.csv"])], "Remove /inbox/b.csv."),
            _tool_msg([("c7", "kv.keys", [])], "Inspect existing KV keys."),
            _tool_msg([("c8", "kv.set", ["archived:count", 2])], "Store archived:count=2."),
            _complete_msg({"type": "complete", "kind": "return", "arguments": ["/inbox", "/archive"], "value": {"moved": ["a.csv", "b.csv"], "existingKeys": 1}}, "Return archive summary."),
        ],
        pair_id=None, lang="ts", features=["typescript", "stateful-world", "fs.mkdir", "fs.copyFile", "fs.unlink", "kv.keys"],
    ))

    # Singleton 3: JS CLI error exit code + stderr when env/fs guard fails
    js_guard_src = """async function main(argv, stdin) {
  const token = await env.get('DEPLOY_TOKEN');
  const hasLock = await fs.exists('/run/deploy.lock');
  if (!token || hasLock) {
    console.error('ABORT:token=' + Boolean(token) + ':lock=' + hasLock);
    return 2;
  }
  await fs.writeText('/run/deploy.lock', token);
  console.log('LOCKED');
  return 0;
}"""
    task_guard = {
        "id": "peb-clist-js-cli-lock-abort",
        "family": "peb-clist-js-deploy-lock",
        "language": "js",
        "source": js_guard_src,
        "entry": "main",
        "executionMode": "native",
        "executionKind": "cli",
        "argv": ["node", "lock.js"],
        "stdin": "",
        "expectedCli": {"exitCode": 2, "stdout": "", "stderr": "ABORT:token=true:lock=true\n"},
        "worldMode": "stateful",
        "initialWorld": {"env": {"DEPLOY_TOKEN": "tok-88"}, "fs": {"/run/deploy.lock": "held"}, "kv": {}},
        "expectedFinalWorld": {"fs": {"/run/deploy.lock": "held"}, "kv": {}},
        "args": [],
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_guard,
        actions=[
            _tool_msg(
                [("c1", "env.get", ["DEPLOY_TOKEN"]), ("c2", "fs.exists", ["/run/deploy.lock"])],
                "Check DEPLOY_TOKEN and /run/deploy.lock in parallel.",
            ),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 2, "stdout": "", "stderr": "ABORT:token=true:lock=true\n"}, "Lock already present; exit with code 2."),
        ],
        pair_id=None, lang="js", features=["cli", "stateful-world", "stderr", "exit-code", "batched-reads"],
    ))

    # Singleton 4: TS Hybrid http.request + shell.exec + fs/kv commit
    ts_hyb_src = """async function publishRelease(ver: string): Promise<Record<string, any>> {
  const check = await host.shellExec('verify-tag ' + ver);
  if (check.exitCode !== 0) {
    await kv.set('release:err', check.stderr.trim());
    return {published: false, ver};
  }
  const resp = await fetch('https://rel.peb/publish', {method: 'POST', headers: {'content-type': 'text/plain'}, body: ver});
  await fs.writeText('/releases/current.txt', ver + ':' + resp.body);
  await kv.set('release:live', ver);
  return {published: resp.status === 201, ver, tag: resp.body};
}"""
    task_hyb = {
        "id": "peb-clist-ts-hybrid-publish",
        "family": "peb-clist-ts-release-publisher",
        "language": "ts",
        "source": ts_hyb_src,
        "entry": "publishRelease",
        "executionMode": "native",
        "worldMode": "stateful",
        "initialWorld": {"fs": {}, "kv": {}, "env": {}},
        "expectedFinalWorld": {"fs": {"/releases/current.txt": "v3.4.0:rel-77"}, "kv": {"release:live": "v3.4.0"}},
        "declaredTools": ["http.request", "shell.exec"],
        "args": ["v3.4.0"],
        "expectedOutcome": {"kind": "return", "arguments": ["v3.4.0"], "value": {"published": True, "ver": "v3.4.0", "tag": "rel-77"}},
        "fixture": {
            "calls": [
                {"operation": "shell.exec", "arguments": ["verify-tag v3.4.0"], "status": "fulfilled", "result": {"exitCode": 0, "stdout": "ok\n", "stderr": ""}},
                {"operation": "http.request", "arguments": ["https://rel.peb/publish", "POST", {"content-type": "text/plain"}, "v3.4.0"], "status": "fulfilled", "result": {"status": 201, "url": "https://rel.peb/publish", "headers": {}, "body": "rel-77"}},
            ]
        },
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_hyb,
        actions=[
            _tool_msg([("c1", "shell.exec", ["verify-tag v3.4.0"])], "Verify git tag via shell.exec."),
            _tool_msg([("c2", "http.request", ["https://rel.peb/publish", "POST", {"content-type": "text/plain"}, "v3.4.0"])], "POST release to registry."),
            _tool_msg([("c3", "fs.writeText", ["/releases/current.txt", "v3.4.0:rel-77"])], "Write /releases/current.txt."),
            _tool_msg([("c4", "kv.set", ["release:live", "v3.4.0"])], "Update release:live in KV."),
            _complete_msg({"type": "complete", "kind": "return", "arguments": ["v3.4.0"], "value": {"published": True, "ver": "v3.4.0", "tag": "rel-77"}}, "Return publish result."),
        ],
        pair_id=None, lang="ts", features=["typescript", "stateful-world", "http.request", "shell.exec", "fs", "kv"],
    ))

    assert len(rows) == 10, f"Expected 10 JS/TS cli-stateful tasks, got {len(rows)}"
    return rows


def _build_py_items(bridge: Bridge) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Pair 4 (Py CLI + Stateful World): Meter Reconciliation (2 tasks, identical prompt/world flip)
    # -------------------------------------------------------------------------
    py_rec_src = """import json, os, sys


def main():
    site = os.getenv("METER_SITE") or "unknown"
    with open("/meter/tariff.json", "r") as fh:
        tariff = json.loads(fh.read())
    prev_bal = kv.get("meter:balance") or 0
    kwh = 0
    for line in sys.stdin.read().splitlines():
        if "," in line:
            _, val = line.split(",", 1)
            kwh += int(val.strip())
    cost = kwh * tariff["rate"]
    new_bal = prev_bal - cost
    verdict = "DEFICIT" if new_bal < 0 else "COVERED"
    kv.set("meter:balance", new_bal)
    with open("/meter/statement.txt", "w") as fh:
        fh.write(f"{site}:{verdict}:{new_bal}")
    print(f"{verdict} kwh={kwh} bal={new_bal}")
    return 0 if verdict == "COVERED" else 1
"""
    meter_stdin = "m1,15\nm2,25\n"
    for side, prev_bal, new_bal, verdict, code in (
        ("covered", 500, 300, "COVERED", 0),
        ("deficit", 150, -50, "DEFICIT", 1),
    ):
        tariff_txt = _json_compact({"rate": 5})
        stmt_txt = f"alpine-1:{verdict}:{new_bal}"
        stdout_txt = f"{verdict} kwh=40 bal={new_bal}\n"
        task = {
            "id": f"peb-clist-py-meter-{side}",
            "family": "peb-clist-py-meter-reconcile",
            "language": "py",
            "source": py_rec_src,
            "entry": "main",
            "executionKind": "cli",
            "argv": ["python", "meter.py"],
            "stdin": meter_stdin,
            "expectedCli": {"exitCode": code, "stdout": stdout_txt, "stderr": ""},
            "worldMode": "stateful",
            "initialWorld": {
                "env": {"METER_SITE": "alpine-1"},
                "fs": {"/meter/tariff.json": tariff_txt},
                "kv": {"meter:balance": prev_bal},
            },
            "expectedFinalWorld": {
                "fs": {"/meter/tariff.json": tariff_txt, "/meter/statement.txt": stmt_txt},
                "kv": {"meter:balance": new_bal},
            },
            "args": [],
            "fixture": {"calls": []},
        }
        actions = [
            _tool_msg(
                [
                    ("c1", "env.get", ["METER_SITE"]),
                    ("c2", "fs.readText", ["/meter/tariff.json"]),
                    ("c3", "kv.get", ["meter:balance"]),
                ],
                "Batch commutative reads for METER_SITE, tariff JSON, and current KV balance.",
            ),
            _tool_msg([("c4", "kv.set", ["meter:balance", new_bal])], f"cost=40*5=200 -> new_bal={new_bal}; update KV."),
            _tool_msg([("c5", "fs.writeText", ["/meter/statement.txt", stmt_txt])], "Write statement text."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": code, "stdout": stdout_txt, "stderr": ""}, f"Complete CLI with exitCode={code}."),
        ]
        rows.append(_run_scripted_via_bridge(
            bridge, task=task, actions=actions,
            pair_id="peb-clist-pair-py-meter", lang="py",
            features=["cli", "stateful-world", "batched-reads", "fs", "kv", "env"],
        ))

    # -------------------------------------------------------------------------
    # Pair 5 (Py Stateful World + Hybrid http.request + shell.exec): Webhook Sync (2 tasks)
    # -------------------------------------------------------------------------
    py_wh_src = """import json, os, subprocess, urllib.request


def run(hook_url, payload_path):
    exists = os.path.exists(payload_path)
    body = open(payload_path).read() if exists else "{}"
    req = urllib.request.Request(hook_url, data=body.encode("utf-8"), method="POST")
    resp = urllib.request.urlopen(req)
    status = resp.status
    text = resp.read().decode("utf-8")
    if status == 200:
        proc = subprocess.run(["notify-ok", text], capture_output=True, text=True)
        kv.set("hook:state", "delivered:" + proc.stdout.strip())
        with open("/var/hook.ok", "w") as fh:
            fh.write(text)
        return {"ok": True, "reply": text}
    kv.set("hook:state", f"failed:{status}")
    return {"ok": False, "status": status}
"""
    for side, st_code, body_r in (("ok200", 200, "ack-41"), ("err502", 502, "bad-gw")):
        http_req_arg = {"method": "POST", "url": "https://hooks.peb/ingest", "headers": {}, "body": '{"k":1}'}
        http_res = {"status": st_code, "url": "https://hooks.peb/ingest", "headers": {}, "body": body_r}
        fixture_calls: list[dict[str, Any]] = [
            {"operation": "http.request", "arguments": [http_req_arg], "status": "fulfilled", "result": http_res}
        ]
        if st_code == 200:
            fixture_calls.append({
                "operation": "shell.exec",
                "arguments": [{"args": ["notify-ok", body_r], "shell": False}],
                "status": "fulfilled",
                "result": {"returncode": 0, "stdout": "notified\n", "stderr": ""},
            })
            exp_fs = {"/var/payload.json": '{"k":1}', "/var/hook.ok": body_r}
            exp_kv = {"hook:state": "delivered:notified"}
            ret_val = {"ok": True, "reply": body_r}
        else:
            exp_fs = {"/var/payload.json": '{"k":1}'}
            exp_kv = {"hook:state": "failed:502"}
            ret_val = {"ok": False, "status": 502}
        raw_args = ["https://hooks.peb/ingest", "/var/payload.json"]
        task = {
            "id": f"peb-clist-py-webhook-{side}",
            "family": "peb-clist-py-hybrid-webhook",
            "language": "py",
            "source": py_wh_src,
            "entry": "run",
            "worldMode": "stateful",
            "initialWorld": {"fs": {"/var/payload.json": '{"k":1}'}, "kv": {}, "env": {}},
            "expectedFinalWorld": {"fs": exp_fs, "kv": exp_kv},
            "declaredTools": ["http.request", "shell.exec"],
            "args": encode_readable(raw_args),
            "expectedOutcome": {"kind": "return", "arguments": encode_readable(raw_args), "value": encode_readable(ret_val)},
            "fixture": {"calls": fixture_calls},
        }
        actions = [
            _tool_msg([("c1", "fs.exists", ["/var/payload.json"])], "Check payload file existence."),
            _tool_msg([("c2", "fs.readText", ["/var/payload.json"])], "Read payload JSON."),
            _tool_msg([("c3", "http.request", [http_req_arg])], "POST payload to webhook endpoint."),
        ]
        if st_code == 200:
            actions.extend([
                _tool_msg([("c4", "shell.exec", [{"args": ["notify-ok", body_r], "shell": False}])], "Run notify-ok command."),
                _tool_msg([("c5", "kv.set", ["hook:state", "delivered:notified"])], "Record delivered state in KV."),
                _tool_msg([("c6", "fs.writeText", ["/var/hook.ok", body_r])], "Write ack file /var/hook.ok."),
            ])
        else:
            actions.append(_tool_msg([("c4", "kv.set", ["hook:state", "failed:502"])], "Record failed:502 in KV."))
        actions.append(_complete_msg(
            {"type": "complete", "kind": "return", "arguments": encode_readable(raw_args), "value": encode_readable(ret_val)},
            "Return webhook sync outcome.",
        ))
        rows.append(_run_scripted_via_bridge(
            bridge, task=task, actions=actions,
            pair_id="peb-clist-pair-py-webhook-hybrid", lang="py",
            features=["stateful-world", "http.request", "shell.exec", "fs", "kv"],
        ))

    # -------------------------------------------------------------------------
    # 6 Python Singletons covering full stateful CLI + FS/KV/Env/Shell surface
    # -------------------------------------------------------------------------
    # Py Singleton 1: CLI + fs.mkdir + fs.writeText + fs.appendText + fs.stat + kv.set
    py_s1_src = """import os, sys


def main():
    os.mkdir("/logs/run1")
    with open("/logs/run1/out.log", "w") as fh:
        fh.write("INIT\\n")
    with open("/logs/run1/out.log", "a") as fh:
        fh.write("DONE\\n")
    st = os.stat("/logs/run1/out.log")
    kv.set("log:size", st["size"])
    print(f"BYTES={st['size']}")
    return 0
"""
    task_py1 = {
        "id": "peb-clist-py-cli-log-stat",
        "family": "peb-clist-py-log-rotator",
        "language": "py",
        "source": py_s1_src,
        "entry": "main",
        "executionKind": "cli",
        "argv": ["python", "rotator.py"],
        "stdin": "",
        "expectedCli": {"exitCode": 0, "stdout": "BYTES=10\n", "stderr": ""},
        "worldMode": "stateful",
        "initialWorld": {"fs": {}, "kv": {}, "env": {}},
        "expectedFinalWorld": {"fs": {"/logs/run1/out.log": "INIT\nDONE\n"}, "kv": {"log:size": 10}},
        "args": [],
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py1,
        actions=[
            _tool_msg([("c1", "fs.mkdir", ["/logs/run1"])], "Create /logs/run1 directory."),
            _tool_msg([("c2", "fs.writeText", ["/logs/run1/out.log", "INIT\n"])], "Write INIT header."),
            _tool_msg([("c3", "fs.appendText", ["/logs/run1/out.log", "DONE\n"])], "Append DONE trailer."),
            _tool_msg([("c4", "fs.stat", ["/logs/run1/out.log"])], "Stat /logs/run1/out.log to obtain byte size."),
            _tool_msg([("c5", "kv.set", ["log:size", 10])], "Store byte size 10 in KV."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 0, "stdout": "BYTES=10\n", "stderr": ""}, "Print BYTES=10."),
        ],
        pair_id=None, lang="py", features=["cli", "stateful-world", "fs.mkdir", "fs.appendText", "fs.stat"],
    ))

    # Py Singleton 2: CLI missing file -> stderr + exitCode 2
    py_s2_src = """import os, sys


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "/etc/missing.ini"
    if not os.path.exists(target):
        print(f"MISSING:{target}", file=sys.stderr)
        return 2
    print(open(target).read().strip())
    return 0
"""
    task_py2 = {
        "id": "peb-clist-py-cli-missing-err",
        "family": "peb-clist-py-config-cat",
        "language": "py",
        "source": py_s2_src,
        "entry": "main",
        "executionKind": "cli",
        "argv": ["python", "cat_cfg.py", "/etc/app.ini"],
        "stdin": "",
        "expectedCli": {"exitCode": 2, "stdout": "", "stderr": "MISSING:/etc/app.ini\n"},
        "worldMode": "stateful",
        "initialWorld": {"fs": {"/etc/other.ini": "x=1"}, "kv": {}, "env": {}},
        "expectedFinalWorld": {"fs": {"/etc/other.ini": "x=1"}, "kv": {}},
        "args": [],
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py2,
        actions=[
            _tool_msg([("c1", "fs.exists", ["/etc/app.ini"])], "Check whether /etc/app.ini exists."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 2, "stdout": "", "stderr": "MISSING:/etc/app.ini\n"}, "Missing file; write stderr and exit 2."),
        ],
        pair_id=None, lang="py", features=["cli", "stateful-world", "stderr", "exit-code"],
    ))

    # Py Singleton 3: Stateful fs.rename + fs.copyFile + fs.unlink + kv.has + kv.delete
    py_s3_src = """import os, shutil


def run(src_path, bak_path, tmp_path):
    shutil.copyfile(src_path, bak_path)
    os.rename(src_path, tmp_path)
    os.remove(tmp_path)
    had = kv.has("old:flag")
    if had:
        kv.delete("old:flag")
    kv.set("backup:ready", True)
    return {"backed_up": bak_path, "cleared_flag": had}
"""
    s3_args = ["/data/a.txt", "/data/a.bak", "/data/a.tmp"]
    s3_ret = {"backed_up": "/data/a.bak", "cleared_flag": True}
    task_py3 = {
        "id": "peb-clist-py-stateful-swap",
        "family": "peb-clist-py-file-swapper",
        "language": "py",
        "source": py_s3_src,
        "entry": "run",
        "worldMode": "stateful",
        "initialWorld": {"fs": {"/data/a.txt": "payload-7"}, "kv": {"old:flag": 1}, "env": {}},
        "expectedFinalWorld": {"fs": {"/data/a.bak": "payload-7"}, "kv": {"backup:ready": True}},
        "args": encode_readable(s3_args),
        "expectedOutcome": {"kind": "return", "arguments": encode_readable(s3_args), "value": encode_readable(s3_ret)},
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py3,
        actions=[
            _tool_msg([("c1", "fs.copyFile", ["/data/a.txt", "/data/a.bak"])], "Copy source to backup."),
            _tool_msg([("c2", "fs.rename", ["/data/a.txt", "/data/a.tmp"])], "Rename source to temporary file."),
            _tool_msg([("c3", "fs.unlink", ["/data/a.tmp"])], "Delete temporary file."),
            _tool_msg([("c4", "kv.has", ["old:flag"])], "Check old:flag in KV."),
            _tool_msg([("c5", "kv.delete", ["old:flag"])], "Delete old:flag."),
            _tool_msg([("c6", "kv.set", ["backup:ready", True])], "Set backup:ready=True."),
            _complete_msg({"type": "complete", "kind": "return", "arguments": encode_readable(s3_args), "value": encode_readable(s3_ret)}, "Return swap summary."),
        ],
        pair_id=None, lang="py", features=["stateful-world", "fs.copyFile", "fs.rename", "fs.unlink", "kv.delete"],
    ))

    # Py Singleton 4: CLI + hybrid shell.exec + fs.readText + fs.writeText
    py_s4_src = """import subprocess


def main():
    spec = open("/build/spec.txt").read().strip()
    proc = subprocess.run(["lint-spec", spec], capture_output=True, text=True)
    with open("/build/lint.out", "w") as fh:
        fh.write(proc.stdout.strip())
    print("LINT:" + proc.stdout.strip())
    return proc.returncode
"""
    task_py4 = {
        "id": "peb-clist-py-cli-shell-lint",
        "family": "peb-clist-py-spec-linter",
        "language": "py",
        "source": py_s4_src,
        "entry": "main",
        "executionKind": "cli",
        "argv": ["python", "lint.py"],
        "stdin": "",
        "expectedCli": {"exitCode": 0, "stdout": "LINT:0-warnings\n", "stderr": ""},
        "worldMode": "stateful",
        "initialWorld": {"fs": {"/build/spec.txt": "schema-v4"}, "kv": {}, "env": {}},
        "expectedFinalWorld": {"fs": {"/build/spec.txt": "schema-v4", "/build/lint.out": "0-warnings"}, "kv": {}},
        "declaredTools": ["shell.exec"],
        "args": [],
        "fixture": {
            "calls": [{
                "operation": "shell.exec",
                "arguments": [{"args": ["lint-spec", "schema-v4"], "shell": False}],
                "status": "fulfilled",
                "result": {"returncode": 0, "stdout": "0-warnings\n", "stderr": ""},
            }]
        },
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py4,
        actions=[
            _tool_msg([("c1", "fs.readText", ["/build/spec.txt"])], "Read /build/spec.txt."),
            _tool_msg([("c2", "shell.exec", [{"args": ["lint-spec", "schema-v4"], "shell": False}])], "Run lint-spec via shell.exec."),
            _tool_msg([("c3", "fs.writeText", ["/build/lint.out", "0-warnings"])], "Write lint output file."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 0, "stdout": "LINT:0-warnings\n", "stderr": ""}, "Emit LINT result."),
        ],
        pair_id=None, lang="py", features=["cli", "stateful-world", "shell.exec", "fs"],
    ))

    # Py Singleton 5: Stateful fs.readdir + env.keys + kv.keys inventory
    py_s5_src = """import os


def run(folder):
    files = sorted(os.listdir(folder))
    env_k = sorted(env.keys())
    kv_k = sorted(kv.keys())
    kv.set("inv:files", len(files))
    return {"files": files, "envCount": len(env_k), "kvBefore": kv_k}
"""
    s5_args = ["/drop"]
    s5_ret = {"files": ["alpha.json", "beta.json"], "envCount": 2, "kvBefore": ["k1"]}
    task_py5 = {
        "id": "peb-clist-py-stateful-inventory",
        "family": "peb-clist-py-world-inventory",
        "language": "py",
        "source": py_s5_src,
        "entry": "run",
        "worldMode": "stateful",
        "initialWorld": {
            "fs": {"/drop/beta.json": "{}", "/drop/alpha.json": "{}"},
            "kv": {"k1": "v1"},
            "env": {"APP_A": "1", "APP_B": "2"},
        },
        "expectedFinalWorld": {
            "fs": {"/drop/beta.json": "{}", "/drop/alpha.json": "{}"},
            "kv": {"k1": "v1", "inv:files": 2},
        },
        "args": encode_readable(s5_args),
        "expectedOutcome": {"kind": "return", "arguments": encode_readable(s5_args), "value": encode_readable(s5_ret)},
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py5,
        actions=[
            _tool_msg(
                [("c1", "fs.readdir", ["/drop"]), ("c2", "env.keys", []), ("c3", "kv.keys", [])],
                "Batch commutative inspection of /drop directory, env keys, and kv keys.",
            ),
            _tool_msg([("c4", "kv.set", ["inv:files", 2])], "Persist inv:files=2."),
            _complete_msg({"type": "complete", "kind": "return", "arguments": encode_readable(s5_args), "value": encode_readable(s5_ret)}, "Return inventory report."),
        ],
        pair_id=None, lang="py", features=["stateful-world", "batched-reads", "fs.readdir", "env.keys", "kv.keys"],
    ))

    # Py Singleton 6: CLI stdin JSON dedup with kv.get / kv.set
    py_s6_src = """import json, sys


def main():
    seen = kv.get("dedup:seen") or []
    kept = []
    for raw in sys.stdin.read().splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        if item["id"] not in seen:
            seen.append(item["id"])
            kept.append(item["id"])
    kv.set("dedup:seen", seen)
    print("KEPT=" + ",".join(kept))
    return 0
"""
    task_py6 = {
        "id": "peb-clist-py-cli-dedup",
        "family": "peb-clist-py-stream-dedup",
        "language": "py",
        "source": py_s6_src,
        "entry": "main",
        "executionKind": "cli",
        "argv": ["python", "dedup.py"],
        "stdin": '{"id":"e1"}\n{"id":"e2"}\n{"id":"e3"}\n{"id":"e2"}\n',
        "expectedCli": {"exitCode": 0, "stdout": "KEPT=e2,e3\n", "stderr": ""},
        "worldMode": "stateful",
        "initialWorld": {"fs": {}, "kv": {"dedup:seen": ["e1"]}, "env": {}},
        "expectedFinalWorld": {"fs": {}, "kv": {"dedup:seen": ["e1", "e2", "e3"]}},
        "args": [],
        "fixture": {"calls": []},
    }
    rows.append(_run_scripted_via_bridge(
        bridge, task=task_py6,
        actions=[
            _tool_msg([("c1", "kv.get", ["dedup:seen"])], "Read previously seen IDs from KV."),
            _tool_msg([("c2", "kv.set", ["dedup:seen", ["e1", "e2", "e3"]])], "Persist updated seen ID list."),
            _complete_msg({"type": "complete", "kind": "cli", "exitCode": 0, "stdout": "KEPT=e2,e3\n", "stderr": ""}, "Emit deduplicated IDs."),
        ],
        pair_id=None, lang="py", features=["cli", "stateful-world", "stdin", "kv"],
    ))

    assert len(rows) == 10, f"Expected 10 Py cli-stateful tasks, got {len(rows)}"
    return rows


def export_cli_stateful_track(bridge: Bridge) -> list[dict[str, Any]]:
    rows = _build_js_ts_items(bridge) + _build_py_items(bridge)
    assert len(rows) == 20, f"Expected 20 cli-stateful-world tasks, got {len(rows)}"
    return rows
