"""Pinned reachable CommonJS closures and scoped behavioral scenario inputs."""

PINS = {
    # Git pins for published Fastify queue / pool and npm containment utilities.
    "fastq": ("mcollina/fastq", "a864e24338f6aea1b47dc7e36e9bceebbf3af90a", "ISC", "LICENSE", {"queue.js": "queue.js"}),
    "reusify": ("mcollina/reusify", "89420d4369258d0b768aaebfb1843951193d315d", "MIT", "LICENSE", {"index.js": "reusify.js"}),
    "is-glob": ("micromatch/is-glob", "627ca7e552c69e8d62d620b4715a2658267b3d17", "MIT", "LICENSE", {"index.js": "index.js"}),
    "is-extglob": ("jonschlinkert/is-extglob", "10a74787acbe79abf02141c5d487950d1b197b15", "MIT", "LICENSE", {"index.js": "index.js"}),
    "once": ("isaacs/once", "0e614d9f5a7e6f0305c625f6b581f6d80b33b8a6", "ISC", "LICENSE", {"once.js": "once.js"}),
    "wrappy": ("npm/wrappy", "71d91b6dc5bdeac37e218c2cf03f9ab55b60d214", "ISC", "LICENSE", {"index.js": "wrappy.js"}),
    "ansi-gray": ("jonschlinkert/ansi-gray", "59eee870847ef07fc355192e083c14f1ed13d8f8", "MIT", "LICENSE", {"index.js": "index.js"}),
    "ansi-wrap": ("jonschlinkert/ansi-wrap", "45c711c242b916fe56db9865b955322ca7d5e32e", "MIT", "LICENSE", {"index.js": "index.js"}),
}


def call(method, *args, **options):
    return {"method": method, "args": list(args), **options}


def on(receiver, method, *args):
    return call(method, *args, receiver=receiver)


def fixture(name, *calls, **world):
    return {"id": name, "calls": list(calls), **world}


WORKLOADS = {
    "fastq": ("train", "fastq/queue.js", ("fastq", "reusify"), [
        fixture("paused-order", call(None, {"$fs": "stat"}, 2, saveAs="q"),
                on("q", "pause"), on("q", "push", "package.json"),
                on("q", "push", "node_modules"), on("q", "unshift", "README.md"),
                on("q", "getQueue"), on("q", "length"), on("q", "running"), on("q", "idle")),
        fixture("kill-only-first-instance", call(None, {"$fs": "stat"}, 1, saveAs="a"),
                call(None, {"$fs": "stat"}, 2, saveAs="b"),
                on("a", "pause"), on("b", "pause"), on("a", "push", "LICENSE"),
                on("b", "push", "README.md"), on("a", "killAndDrain"),
                on("a", "getQueue"), on("b", "getQueue"), on("a", "idle"), on("b", "idle")),
        fixture("concurrency-validation", call(None, {"$fs": "stat"}, 0, saveAs="invalid"),
                call(None, {"$fs": "stat"}, 1, saveAs="q"), on("q", "running"),
                on("q", "idle"), on("q", "length")),
        fixture("callback-completes-and-reuses-pool", call(None, {"$fs": "mkdir"}, 1, saveAs="q"),
                call("push", "cache", receiver="q", callback=True),
                on("q", "length"), call("push", "cache", receiver="q", callback=True),
                call("push", "log", receiver="q", callback=True), on("q", "idle")),
    ]),
    "is-glob": ("train", "is-glob/index.js", ("is-glob", "is-extglob"), [
        fixture("path-selection", call(None, "src/**/*.js"), call(None, "src/index.js"),
                call(None, "!src/index.js"), call(None, r"src/\[fixture\]/index.js"),
                call(None, "src/[fixture]/index.js")),
        fixture("extglob-and-braces", call(None, "@(lib|src)/*.js"), call(None, "+(a|b)"),
                call(None, "packages/{cli,api}/index.js"), call(None, r"\!(node_modules)")),
        fixture("strict-versus-permissive", call(None, "abc["), call(None, "abc[", {"strict": False}),
                call(None, "foo?bar"), call(None, "foo?bar", {"strict": False}),
                call(None, ""), call(None, False), call(None, ["src/*.js"])),
        fixture("long-literal-prefix", call(None, "a" * 4096 + "*.js"), call(None, "a" * 4096),
                call(None, "a" * 4096 + "/@(dist|build)")),
    ]),
    "once": ("dev", "once/once.js", ("once", "wrappy"), [
        fixture("single-write-first-argument-wins", call(None, {"$fs": "mkdirSync"}, saveAs="f"),
                on("f", None, "cache"), on("f", None, "never-created"), on("f", None, "cache")),
        fixture("strict-repeat", call("strict", {"$fs": "mkdirSync"}, saveAs="f"),
                on("f", None, "tmp"), on("f", None, "never-created")),
        fixture("independent-wrappers", call(None, {"$fs": "mkdirSync"}, saveAs="a"),
                call(None, {"$fs": "mkdirSync"}, saveAs="b"),
                on("a", None, "left"), on("b", None, "right"), on("a", None, "ignored")),
        fixture("exception-consumes-a-call", call(None, {"$fs": "mkdirSync"}, saveAs="f"),
                on("f", None, "already"), on("f", None, "ignored"), dirs=["already"]),
    ]),
    "ansi-gray": ("dev", "ansi-gray/index.js", ("ansi-gray", "ansi-wrap"), [
        fixture("ordinary-format", call(None, "build ready"), call(None, ""), call(None, "⚙ Ready")),
        fixture("retain-existing-sequences", call(None, "\x1b[31mred\x1b[39m"),
                call(None, "one\ntwo"), call(None, "\t")),
        fixture("coercions", call(None, 0), call(None, None), call(None, False),
                call(None, ["two", "values"])),
        fixture("long-log-line", call(None, "ready " * 780)),
    ]),
}
