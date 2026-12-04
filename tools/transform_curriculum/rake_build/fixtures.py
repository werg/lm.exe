"""Rake regression workloads adapted from pinned tests and Racc's consumer rule."""
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import tempfile

from native import content

HERE = Path(__file__).resolve().parent


@dataclass
class Fixture:
    lineage: list[str]
    tasks: list[dict]
    steps: list[dict]
    files: dict[str, str] = field(default_factory=dict)
    after: dict[str, str] = field(default_factory=dict)
    directories: list[str] = field(default_factory=list)
    stderr: str = ""
    traces: list[list[str]] = field(default_factory=list)


def task(name, deps=(), kind="task", action=True, **options):
    plan = {"name": name, "deps": list(deps), "type": kind, **options}
    if action is not False:
        plan["action"] = {} if action is True else action
    return plan


def process(*argv):
    return {"op": "process", "argv": list(argv)}


def invoke(name, **options):
    return {"task": name, **options}


def reenable(*names):
    return [invoke(name, op="reenable") for name in names]


def training(repo, source):
    def f(testfile, method, *args, support=(), **kwargs):
        path = f"test/test_rake_{testfile}.rb"
        text = content(repo, source, path)
        if not re.search(rf"^  def {re.escape(method)}\b", text, re.MULTILINE):
            raise ValueError(f"{path}: missing upstream test {method}")
        return Fixture([path + "/" + method, *support], *args, **kwargs)

    chain = [
        task("fileA", kind="file", action=process("concat", "", "contentA\n")),
        task("fileB", ["fileA"], "file", process("concat", "fileA", "transformationB\n")),
        task("fileC", ["fileB"], "file", process("concat", "fileB", "transformationC\n")),
        task("default", ["fileC"], action=False),
    ]
    outputs = {"fileA": "contentA\n", "fileB": "contentA\ntransformationB\n",
               "fileC": "contentA\ntransformationB\ntransformationC\n"}
    chain_lineage = ["test/support/rakefile_definitions.rb/rakefile_file_chains"]
    copy = [task("build", kind="create", action={"op": "mkdir"}),
            task("build/copies", kind="create", action={"op": "mkdir"})]
    mapping = {f"build/copies/foo{i}": f"src/foo{i}" for i in range(2)}
    for dest, path in mapping.items():
        copy.append(task(dest, [path, "build/copies"], "file", process("copy", path)))
    copy.append(task("run", mapping, action=False))
    file_utils = content(repo, source, "test/test_rake_file_utils.rb")

    def callback(label, tag, body):
        match = re.search(rf'command "{label}\.rb", <<-{tag}\n(.*?)^    {tag}$',
                          file_utils, re.S | re.MULTILINE)
        if not match:
            raise ValueError(f"unbound Rake helper {label}")
        return {f"{label}.rb": "ARGV.shift\n" + match[1], f"{label}.py": body}

    environment = callback("check_environment", "CHECK_ENVIRONMENT",
                           "import os, sys\nsys.exit(os.environ.get(sys.argv[2]) != sys.argv[3])\n")
    echo = callback("echocommand", "ECHOCOMMAND", 'print("echocommand.rb")\n')
    return [
        f("task", "test_no_double_invoke", [task("t1", ["t2", "t3"]), task("t2", ["t3"]), task("t3")],
          [invoke("t1")], traces=[["t3", "t2", "t1"]]),
        f("task", "test_invoke_with_circular_dependencies", [task("t1", ["t2"]), task("t2", ["t1"])],
          [invoke("t1"), invoke("t1")], traces=[[], []]),
        f("task", "test_can_double_invoke_with_reenable", [task("t1")],
          [invoke("t1"), *reenable("t1"), invoke("t1")], traces=[["t1"], [], ["t1"]]),
        f("task", "test_can_triple_invoke_after_exception_with_reenable",
          [task("t1", action={"op": "fail_once", "message": "Some error"})],
          [invoke("t1"), invoke("t1"), *reenable("t1"), invoke("t1"), invoke("t1")],
          traces=[["t1"], [], [], ["t1"], []]),
        f("task", "test_dry_run_prevents_actions", [task("t1")],
          [invoke("t1", dryrun=True)], stderr="** Execute (dry run) t1\n", traces=[[]]),
        f("task", "test_prerequisite_tasks_honors_namespaces",
          [task("b"), task("X:a", ["b", "c"]), task("X:b"), task("c")], [invoke("X:a")],
          traces=[["X:b", "c", "X:a"]]),
        f("task_arguments", "test_creating_new_argument_scopes", [task("parent", ["child"], args=["p"]),
          task("child", args=["c", "p"])], [invoke("parent", args=[1, 2, 3])], traces=[["child", "parent"]]),
        f("functional", "test_update_midway_through_chaining_to_file_task", chain, [invoke("default")],
          after=outputs, traces=[["fileA", "fileB", "fileC"]], support=chain_lineage),
        f("functional", "test_update_midway_through_chaining_to_file_task", chain,
          [invoke("default", mtimes={"fileA": 1600000002, "fileB": 1600000001, "fileC": 1600000001})],
          files=outputs, traces=[["fileB", "fileC"]], support=chain_lineage),
        f("functional", "test_update_midway_through_chaining_to_file_task", chain,
          [invoke("default", dryrun=True)], traces=[[]], support=chain_lineage,
          stderr="".join(f"** Execute (dry run) {name}\n" for name in ["fileA", "fileB", "fileC", "default"])),
        f("functional", "test_file_creation_task", copy, [invoke("build"), invoke("run"), *reenable("run", *mapping),
          invoke("run", mtimes={"build/copies": 1900000000})], files={p: "" for p in mapping.values()},
          after={p: "" for p in mapping}, directories=["build", "build/copies"],
          traces=[["build"], ["build/copies", *mapping], [], [], [], []],
          support=["test/support/rakefile_definitions.rb/rakefile_file_creation"]),
        f("file_task", "test_needed_eh_build_all", [task("a", kind="file")],
          [invoke("a", op="needed"), invoke("a", op="needed", build_all=True)], files={"a": ""}, traces=[[], []]),
        f("file_task", "test_existing_file_depends_on_non_existing_file",
          [task("old", ["new"], "file"), task("new", kind="file")],
          [invoke("old")], files={"old": ""}, traces=[["new", "old"]]),
        f("file_utils", "test_sh_failure", [task("fail", action=process("exit", "1", ""))],
          [invoke("fail"), invoke("fail")], traces=[["fail"], []]),
        f("file_utils", "test_sh_with_env", [
            task("environment", action={"op": "process", "script": "check_environment",
                "argv": ["RAKE_TEST_SH", "someval"], "env": {"RAKE_TEST_SH": "someval"}}),
        ], [invoke("environment")], files=environment, traces=[["environment"]]),
        f("file_utils", "test_sh_with_spawn_options", [
            task("echo", action={"op": "process", "script": "echocommand"}),
        ], [invoke("echo")], files=echo, traces=[["echo"]]),
        f("test_task", "test_task_order_only_prerequisites_key",
          [task("a", ["b"], order=["c"]), task("b"), task("c")], [invoke("a")],
          traces=[["b", "c", "a"]]),
    ]


def held(repo, pin):
    rakefile = content(repo, pin, "Rakefile")
    rule = re.search(r"^file 'lib/racc/parser-text\.rb' => .*?^end$(?=\n\njavasrc)", rakefile, re.MULTILINE | re.S)
    if not rule:
        raise ValueError("the upstream Racc rule could not be located")
    path = "lib/racc/parser-text.rb"
    assets = ["lib/racc/parser.rb", "lib/racc/info.rb"]
    files = {name: content(repo, pin, name) for name in assets}
    files.update({
        "Rakefile": rakefile,
        "racc_action.rb": "def file(_spec)\n  yield Struct.new(:name).new(ARGV.fetch(0))\nend\n" + rule[0] + "\n",
        "racc_action.py": (HERE / "racc_action.py").read_text(),
        "RACC-BSDL": content(repo, pin, "BSDL"),
    })
    tasks = [task(path, [*assets, "Rakefile"], "file", {"op": "process", "script": "racc_action"}),
             task("srcs", [path], action=False)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for file, body in files.items():
            dest = root / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body)
        subprocess.run(["ruby", "racc_action.rb", path], cwd=root, check=True, capture_output=True)
        generated = (root / path).read_text()
        if 'PARSER_TEXT' not in generated or 'class Parser' not in generated or 'Racc' not in generated:
            raise ValueError("Racc rule did not build the parser source")
    lineage = ["racc/Rakefile/lib/racc/parser-text.rb", "racc/Rakefile/task:srcs", *("racc/" + x for x in assets)]
    fresh = Fixture(lineage, tasks, [invoke("srcs")], files, {path: generated}, traces=[[path]])
    up_to_date = Fixture(lineage, tasks, [
        invoke("srcs", mtimes={filespec: 1600000001 for filespec in [*assets, "Rakefile"]}
               | {path: 1600000002}),
    ], {**files, path: generated}, traces=[[]])
    stale = Fixture(lineage, tasks, [
        invoke("srcs", mtimes={filespec: 1600000002 for filespec in [*assets, "Rakefile"]}
               | {path: 1600000001}),
    ], {**files, path: generated}, traces=[[path]])
    return [fresh, up_to_date, stale]
