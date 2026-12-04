"""Translate and natively verify the python-dotenv file and process-environment workload."""
import ast
import base64
from collections import Counter
import json
from pathlib import Path
import tempfile
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "location_code"))
from native import ROOT, checkout, content, encode, json_bytes, key, save, sha256
sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.transform_cli import mismatches, observe
from tinker_multimodal.writing_packet import install_prompt

SOURCE = {"repo": "https://github.com/theskumar/python-dotenv", "revision": "16e660d384b942b11879b44500afbbe021650448", "license":"BSD-3-Clause"}
FLASK = {"repo": "https://github.com/pallets/flask", "revision": "49943b5a94413a530761350f04e896f76e8d620e", "license":"BSD-3-Clause"}
OUT = ROOT / "runs/dotenv-workload"
BASE = "dotenv-workload/release/"
ID = "native-python-dotenv-js-workload"
TARGET = {"language":"javascript", "entry":"main.cjs", "build_cmd":[], "run_interface":{"kind":"cli","exports":["program"]}}
PYTHON = {**TARGET, "language":"python", "entry":"main.py"}


def parameters(tree, name):
    fun = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    deco, = [node for node in fun.decorator_list if isinstance(node, ast.Call) and
             isinstance(node.func, ast.Attribute) and node.func.attr == "parametrize"]
    return deco.args[1].elts


def case(name, reqs, expected, files=None, final_files=None):
    return {"id":name, "requests":reqs, "returns":expected, "files":files or {}, "final_files":final_files or {}}


def inputs(repo, flask):
    def tests(name):
        return ast.parse(content(repo, SOURCE, "tests/" + name + ".py"))
    cases = []
    for row in parameters(tests("test_parser"), "test_parse_stream"):
        text, oracle = row.elts
        bindings = []
        for binding in oracle.elts:
            args = {e.arg:e.value for e in binding.keywords}
            orig = {e.arg:ast.literal_eval(e.value) for e in args["original"].keywords}
            bindings.append([ast.literal_eval(args["key"]), ast.literal_eval(args["value"]), orig["string"],
                             orig["line"], ast.literal_eval(args["error"])])
        cases.append(case(f"tests/test_parser.py:{row.lineno}", [{"op":"parse", "text":ast.literal_eval(text)}], [bindings]))
    tree = tests("test_main")
    for row in parameters(tree, "test_dotenv_values_string_io"):
        env, text, interpolate, result = ast.literal_eval(row)
        cases.append(case(f"tests/test_main.py:{row.lineno}", [{"op":"values", "text":text, "env":env,
                                                                "interpolate":interpolate}], [result]))
    for row in parameters(tree, "test_set_key"):
        before, name, value, result, after = ast.literal_eval(row)
        cases.append(case(f"tests/test_main.py:{row.lineno}", [{"op":"set", "path":".env", "key":name, "value":value}],
                          [list(result)], {".env":before}, {".env":after}))
    cli = tests("test_cli")
    for row in parameters(cli, "test_set_quote_options"):
        quote, name, value, after = ast.literal_eval(row)
        cases.append(case(f"tests/test_cli.py:{row.lineno}", [{"op":"set", "path":".env", "key":name,
                          "value":value, "quote":quote}], [[True,name,value]], {".env":""}, {".env":after}))
    for row in parameters(cli, "test_set_export"):
        path = ast.literal_eval(row.elts[0].args[0])
        flag, name, value, after = map(ast.literal_eval, row.elts[1:])
        cases.append(case(f"tests/test_cli.py:{row.lineno}", [{"op":"set", "path":path, "key":name, "value":value,
                          "export":flag == "true"}], [[True,name,value]], {}, {path:after}))
    def file_case(fn, body, req, result, after=None, env=None):
        opts = {"op":req.pop("op"), "path":".env", **req}
        if env is not None:
            opts["env"] = env
        cases.append(case("tests/test_main.py/" + fn, [opts], [result], {} if body is None else {".env":body},
                          {} if after is None else {".env":after}))
    file_case("test_set_key_no_file", None, {"op":"set","key":"foo","value":"bar"}, [True,"foo","bar"], "foo='bar'\n")
    file_case("test_get_key_no_file", None, {"op":"get","key":"foo"}, None)
    file_case("test_get_key_not_found", "", {"op":"get","key":"foo"}, None)
    file_case("test_get_key_ok", "foo=bar", {"op":"get","key":"foo"}, "bar")
    file_case("test_get_key_none", "foo", {"op":"get","key":"foo"}, None)
    file_case("test_set_key_encoding", "", {"op":"set","key":"a","value":"é","encoding":"latin-1"},
              [True,"a","é"], "a='é'\n")
    file_case("test_get_key_encoding", "é=è", {"op":"get","key":"é","encoding":"latin-1"}, "è")
    file_case("test_unset_encoding", "é=x", {"op":"unset","key":"é","encoding":"latin-1"}, [True,"é"], "")
    file_case("test_unset_with_value", "a=b\nc=d", {"op":"unset","key":"a"}, [True,"a"], "c=d")
    file_case("test_unset_no_value", "foo", {"op":"unset","key":"foo"}, [True,"foo"], "")
    file_case("test_unset_non_existent_file", None, {"op":"unset","key":"foo"}, [None,"foo"])
    for fn, body, env, override, output in (
        ("existing_file", "a=b", {}, False, {"a":"b"}),
        ("existing_variable_no_override", "a=b", {"a":"c"}, False, {"a":"c"}),
        ("existing_variable_override", "a=b", {"a":"c"}, True, {"a":"b"}),
        ("redefine_var_used_in_file_no_override", 'a=b\nd="${a}"', {"a":"c"}, False, {"a":"c","d":"c"}),
        ("redefine_var_used_in_file_with_override", 'a=b\nd="${a}"', {"a":"c"}, True, {"a":"b","d":"b"}),
    ):
        file_case("test_load_dotenv_" + fn, body, {"op":"load","override":override}, [True,output], env=env)
    for name in (c["id"].rsplit("/", 1)[-1] for c in cases if ".py/test_" in c["id"]):
        if name not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}:
            raise ValueError(f"unbound test function {name}")
    files = {path:content(flask, FLASK, "tests/test_apps/" + path) for path in (".env",".flaskenv")}
    held = [case("flask/tests/test_cli.py/test_load_dotenv", [
        {"op":"load","path":".env","override":False,"env":{"EGGS":"3"}},
        {"op":"load","path":".flaskenv","override":False}],
        [[True, {"EGGS":"3","FOO":"env","SPAM":"1","HAM":"火腿"}],
         [True, {"EGGS":"3","FOO":"env","SPAM":"1","HAM":"火腿","BAR":"bar"}]],files),
        case("flask/tests/test_cli.py/test_dotenv_path", [{"op":"load","path":".flaskenv","override":False}],
             [[True,{"FOO":"flaskenv","BAR":"bar","EGGS":"0"}]],files)]
    seen = set()
    unique = []
    for c in cases:
        tag = key([c["requests"], c["files"]])
        if tag not in seen:
            unique.append(c)
            seen.add(tag)
    if any(key([c["requests"], c["files"]]) in seen for c in held):
        raise ValueError("Flask input duplicated a training case")
    return unique, held


def materialize(root, files):
    for name, body in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body)


def capture(item, native, target):
    encoding = item["requests"][0].get("encoding", "utf-8")
    inp = {"id":item["id"], "argv":[], "stdin":encode(json_bytes(item["requests"])), "stdout_codec":"json",
           "files":{path:encode(body.encode(encoding)) for path,body in item["files"].items()}, "lineage":[item["id"]]}
    obs, _ = observe(inp, native)
    repeated, _ = observe(inp, native)
    returns = json.loads(base64.b64decode(obs["stdout"])) if obs["exit"] == 0 else None
    if obs != repeated or json_bytes(returns) != json_bytes(item["returns"]):
        raise ValueError(f"native result failed authored expectation for {item['id']}: {obs}")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "world"
        root.mkdir()
        for path, body in {**item["files"], **item["final_files"]}.items():
            (root/path).write_bytes(body.encode(encoding))
        for path in item["final_files"]:
            (root/path).chmod(0o600)
        if repo_snapshot.snapshot(root) != obs["world_sha256"]:
            raise ValueError(f"native final-world mode or bytes differ from upstream for {item['id']}")
    inp["expected"] = obs
    got, _ = observe(inp, target)
    if diff := mismatches(inp, got):
        raise ValueError(f"{item['id']}: port differs {diff} {got}")
    return inp


def views(row, files, mode):
    with tempfile.TemporaryDirectory() as temp, episode(row, Path(temp)) as env:
        starter = row["verifier"].get("target_starter_files", {})
        edits = [({"file":"dst://LICENSE","copy_from":"src://LICENSE"} if p == "LICENSE" else
                  {"file":"dst://"+p, "content":body}) for p,body in sorted(files.items()) if p not in starter]
        if mode == "one_shot":
            install_prompt(env, row, mode)
            answer = json.dumps({"edits": edits}, ensure_ascii=False)
            messages = [*env.messages, {"role":"assistant","content":answer}]
            verdict = env.step(answer)
        else:
            checked_call(env, "repo.read", {"path":"src://main.py","mode":"file"})
            for edit in edits:
                checked_call(env, "repo.edit", {"edits":[edit]})
            proof = checked_call(env, "repo.run_test", {})
            if not proof["passed"]:
                raise ValueError("reference failed public tests")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in proof.items() if k != "run_seconds"}, sort_keys=True)
            verdict = env.step("Submit the verified dotenv port.")
            messages = env.messages
        if not verdict.passed or not verdict.metrics.get("submitted_final"):
            raise ValueError(row["id"] + " failed normal environment grading")
        artifact = verdict.metrics["artifact"]
        keep = {k:row[k] for k in ("split","language","source_language","oss_repo","oss_commit","oss_license","provenance")}
        return {**keep,"id":row["id"]+"/"+mode,"task_id":row["id"],"view":mode,"source":"offline_source_based_port",
                "artifact":artifact,"artifact_id":artifact["artifact_id"],"passed":True,"messages":messages,
                "mechanistic_trace":"The JS parser preserves original spans, line numbers and errors. The file layer "
                "resolves variables in iteration order and uses a private replacement file on updates. The complete "
                "target passed native comparisons of returns, process environment, stderr and filesystem."}


def main():
    repo = checkout(SOURCE, OUT / "source")
    flask = checkout(FLASK, OUT / "flask")
    source = {"main.py": (HERE / "main.py").read_text(), "LICENSE":content(repo,SOURCE,"LICENSE")}
    for name in ("__init__.py","main.py","parser.py","variables.py"):
        source["dotenv/"+name] = content(repo, SOURCE, "src/dotenv/"+name)
    target = {p.name:p.read_text() for p in (HERE/"target").glob("*.cjs")}
    target["LICENSE"] = source["LICENSE"]
    train, held = inputs(repo,flask)
    actual, failures = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        materialize(work/"source",source)
        materialize(work/"target",target)
        a = transform_script.prepare(work/"source", PYTHON)
        b = transform_script.prepare(work/"target", TARGET)
        for item in train + held:
            try:
                actual[item["id"]] = capture(item, a, b)
            except (OSError,ValueError,RuntimeError) as exc:
                failures[item["id"]] = str(exc)
        if not failures:
            ordered = held[0]
            first, second = ordered["requests"]
            wrong = {**actual[ordered["id"]], "stdin":encode(json_bytes([
                {**first, "path":second["path"]}, {**second, "path":first["path"]}]))}
            control, _ = observe(wrong, b)
            if mismatches(wrong, control) != ["stdout"] or json.loads(base64.b64decode(control["stdout"]))[-1][1]["FOO"] != "flaskenv":
                raise ValueError("the Flask consumer did not distinguish reversed configuration precedence")
    save(OUT/"attempts.json",json_bytes(failures))
    if failures:
        raise ValueError(f"{len(failures)} failed inputs, see attempts.json")
    rows, teachers = [], []
    def task(tag, items, split):
        ident = "python-dotenv-to-js/" + tag
        groups = {}
        for item in items:
            groups.setdefault(item["requests"][0]["op"], []).append(actual[item["id"]])
        pub = [panel[0] for panel in groups.values()]
        private = [c for panel in groups.values() for c in panel if c not in pub]
        if not private:
            raise ValueError("no concealed verification")
        return {"id":ident,"task_id":ident,"schema":"repo-transform-cli/v1","split":split,"language":"javascript",
                "source_language":"python","oss_repo":SOURCE["repo"],"oss_commit":SOURCE["revision"],
                "oss_license":SOURCE["license"],"provenance":[SOURCE],"source_entry":"main.py","source_files":sorted(source),
                "domain":"dotenv_process_and_files","track":"whole_workload_translation",
                "prompt":"Port the supplied python-dotenv workload and its runtime closure to Node.js. The main.py "
                "entry reads JSON requests and returns one JSON array. Translate all six operations and their file "
                "and environment effects. Preserve raw binding spans and warnings, environment precedence, exit "
                "status, rewrites, file bytes and permissions. Publish main.cjs and copy src://LICENSE to dst://LICENSE.",
                "verifier":{"kind":"repo_transform_cli","workspace_files":source,"target_contract":TARGET,
                "required_source_copies":{"LICENSE":"LICENSE"},"public_cases":pub,"private_cases":private}}
    whole = task("workload",train,"train")
    rows.append(whole)
    for mode in ("one_shot","incremental"):
        teachers.append(views(whole,target,mode))
    for module, ops in (("parser.cjs", {"parse","values"}), ("dotenv.cjs", {"set","get","unset","load","values"})):
        rung = task(module, [i for i in train if i["requests"][0]["op"] in ops], "train")
        rung["verifier"]["target_starter_files"] = {p:body for p,body in target.items() if p != module}
        rung["verifier"]["target_edit_files"] = [module]
        rung["prompt"] += f" The supplied target starter needs dst://{module}. Complete that module."
        rows.append(rung)
        teachers.append(views(rung,target,"incremental"))
    heldrow = task("held-flask",held,"dev")
    heldrow["provenance"].append(FLASK)
    save(OUT/"dev.private.jsonl",json_bytes(heldrow))
    dest = OUT/"release"
    exports = {}
    for kind, data in (("interactive",rows),("teacher",teachers)):
        raw = b"".join(json_bytes(r) for r in data)
        save(dest/(kind+".jsonl"),raw)
        exports[kind] = sha256(raw).hexdigest()
    report = {"counts":{"interactive":len(rows),"teacher":len(teachers),"train_cases":len(train),"held":len(held)},
              "ops":dict(Counter(i["requests"][0]["op"] for i in train)),"exports":exports,
              "native_and_target_checks_sha256":key(actual),"source":SOURCE,"held_project":FLASK,
              "held_wrong_load_order_rejected":True,
              "source_sha256":key(source),"target_sha256":key(target),"assistance":"offline source-based JS port",
              "artifact":teachers[0]["artifact"],"scope":"file and process-environment API workload closure"}
    save(dest/"report.json",json_bytes(report))
    save(HERE/"observed.json",json_bytes(report))
    notice = source["LICENSE"].encode()
    save(dest/"LICENSE",notice)
    save(dest/"registry.json",json_bytes({"inventory_entry":{"id":ID,"operator":"transpile","evidence":"native_reference",
         "path":BASE+"report.json","select":["counts","ops","source","exports","artifact"],
         "rows":[BASE+k+".jsonl" for k in exports],"row_sha256":{BASE+k+".jsonl":["exports",k] for k in exports},
         "supporting_notices":[{**SOURCE,"path":"LICENSE","runs_copy":BASE+"LICENSE","sha256":sha256(notice).hexdigest()}]},
         "sources":[{"path":BASE+"interactive.jsonl","inventory":ID,"pool":"visual_loop_sources"},
                    {"path":BASE+"teacher.jsonl","inventory":ID,"pool":"likelihood_rl_sources","privileged_trace":True}]}))
    print(report["counts"])


if __name__ == "__main__":
    main()
