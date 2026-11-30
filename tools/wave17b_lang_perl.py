#!/usr/bin/env python3
"""Wave 17B + RealPolyglotBench v2 Part 2 — Real-OSS Perl Builder (strace -f + _RecordingHttpProxy).

Train (20 tasks, 10 divergent pairs, 5 disjoint GitHub OSS repos, 4 live handovers):
  1. Perl-Toolchain-Gang/YAML-Tiny     (pure-Perl YAML parser/serializer)
  2. neilb/Text-Diff                   (pure-Perl unified/table diff library)
  3. dagolden/Capture-Tiny             (pure-Perl stdout/stderr capture library)
  4. Perl-Toolchain-Gang/HTTP-Tiny     (pure-Perl HTTP/1.1 client library)
  5. Perl-Toolchain-Gang/CPAN-Meta-Requirements (pure-Perl version range algebra)

Benchmark Part 2 `perl-messy-io` (10 tasks, 5 divergent pairs, 3 completely disjoint GitHub OSS repos, 2 live handovers):
  6. rjbs/Email-Simple                 (pure-Perl RFC-2822 email parser/header editor)
  7. Perl-Toolchain-Gang/Module-Metadata (pure-Perl package/version metadata extractor)
  8. dagolden/HTTP-CookieJar           (pure-Perl RFC-6265 cookie jar)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave17b_oss_lib import (  # noqa: E402
    DEFAULT_BENCH_SHARDS_DIR,
    DEFAULT_TRAIN_SHARDS_DIR,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)


def _mk_perl_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    entry_file: str,
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "perl",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": entry_file,
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        task["httpFixtures"] = http_fixtures
    return task


def _run_repo_tasks(
    repo: str,
    file_map: dict[str, str],
    pair_specs: list[dict[str, Any]],
    *,
    wave: str,
    track: str,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {**vendored, spec["entry_file"]: spec["entry_src"]}
                ta = _mk_perl_task(
                    tid=spec["id_a"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_a"],
                    initial_world=spec["world_a"],
                    http_fixtures=spec.get("http_a"),
                )
                tb = _mk_perl_task(
                    tid=spec["id_b"],
                    family=spec["family"],
                    files=files,
                    entry_file=spec["entry_file"],
                    argv=spec["argv_b"],
                    initial_world=spec["world_b"],
                    http_fixtures=spec.get("http_b"),
                )
                try:
                    pair_rows = export_real_io_pair(
                        ta,
                        tb,
                        oss_meta=oss_meta,
                        oss_files=oss_files,
                        pair_id=spec["pair_id"],
                        wave=wave,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[perl/{track}] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[perl/{track}] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[perl/{track}] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_train() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "wave17b-real-io-remaining8"
    track = "wave17b-perl-real-io"

    # 1. Perl-Toolchain-Gang/YAML-Tiny — parse sandbox YAML + HTTP override + write YAML + POST + unlink
    yaml_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use YAML::Tiny;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $cfg_path = $ARGV[0] || "cfg/service.yml";
my $yaml = YAML::Tiny->read($cfg_path) or die YAML::Tiny->errstr;
my $doc = $yaml->[0];
my $svc = $doc->{service} // "unknown";

my $http = HTTP::Tiny->new;
my $r1 = $http->get("$base/v1/replicas?svc=$svc");
die "get failed" unless $r1->{success};
$doc->{replicas} = $r1->{content};

$yaml->write("out_service.yml") or die YAML::Tiny->errstr;

my $r2 = $http->post("$base/v1/apply", {
    headers => { "Content-Type" => "text/plain" },
    content => "svc=$svc&replicas=$doc->{replicas}",
});
die "post failed" unless $r2->{success};
unlink "deploy.lock";
print "PERL_YAML:$svc:$doc->{replicas}:$r2->{content}\n";
'''
    _run_repo_tasks(
        "Perl-Toolchain-Gang/YAML-Tiny",
        {"lib/YAML/Tiny.pm": "lib/YAML/Tiny.pm"},
        [
            {
                "pair_id": "w17b-perl-yaml-01",
                "family": "w17b-perl-yaml-deploy",
                "entry_file": "main.pl",
                "entry_src": yaml_entry,
                "id_a": "w17b-perl-yaml-01a",
                "id_b": "w17b-perl-yaml-01b",
                "argv_a": ["cfg/service.yml"],
                "argv_b": ["cfg/service.yml"],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_VAR": "x"},
                    "fs": {"cfg/service.yml": "---\nservice: checkout\nreplicas: 2\n", "deploy.lock": "1", "cfg/ignore.yml": "---\na: 1\n"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "UNUSED_VAR": "x"},
                    "fs": {"cfg/service.yml": "---\nservice: checkout\nreplicas: 2\n", "deploy.lock": "1", "cfg/ignore.yml": "---\na: 1\n"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"svc": "checkout"}, "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/apply", "status": 200, "body": "scaled-5"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"svc": "checkout"}, "status": 200, "body": "1"},
                    {"method": "POST", "path": "/v1/apply", "status": 200, "body": "scaled-1"},
                ],
            },
            {
                "pair_id": "w17b-perl-yaml-02",
                "family": "w17b-perl-yaml-deploy",
                "entry_file": "main.pl",
                "entry_src": yaml_entry,
                "id_a": "w17b-perl-yaml-02a",
                "id_b": "w17b-perl-yaml-02b",
                "argv_a": ["cfg/a.yml"],
                "argv_b": ["cfg/b.yml"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/a.yml": "---\nservice: indexer\nreplicas: 1\n", "cfg/b.yml": "---\nservice: notifier\nreplicas: 1\n", "deploy.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/a.yml": "---\nservice: indexer\nreplicas: 1\n", "cfg/b.yml": "---\nservice: notifier\nreplicas: 1\n", "deploy.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"svc": "indexer"}, "status": 200, "body": "3"},
                    {"method": "POST", "path": "/v1/apply", "status": 200, "body": "ok-idx"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/replicas", "query": {"svc": "notifier"}, "status": 200, "body": "4"},
                    {"method": "POST", "path": "/v1/apply", "status": 200, "body": "ok-not"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 2. neilb/Text-Diff — diff local sandbox config against remote HTTP baseline + write patch + POST
    diff_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use Text::Diff qw(diff);

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, "<", "cfg/local.conf" or die "open local.conf: $!";
my $local_txt = do { local $/; <$fi> };
close $fi;

my $http = HTTP::Tiny->new;
my $r1 = $http->get("$base/v1/baseline");
die "get failed" unless $r1->{success};
my $remote_txt = $r1->{content};

my $patch = diff(\$remote_txt, \$local_txt, { STYLE => "Unified", CONTEXT => 1 });
open my $fo, ">", "drift.patch" or die "open patch: $!";
print {$fo} $patch;
close $fo;

my $has_drift = length($patch) > 0 ? "DRIFT" : "CLEAN";
my $r2 = $http->post("$base/v1/drift", {
    headers => { "Content-Type" => "text/plain" },
    content => $has_drift,
});
die "post failed" unless $r2->{success};
unlink "drift.lock";
print "PERL_DIFF:$has_drift:" . length($patch) . ":$r2->{content}\n";
'''
    _run_repo_tasks(
        "neilb/Text-Diff",
        {
            "lib/Text/Diff.pm": "lib/Text/Diff.pm",
            "lib/Text/Diff/Config.pm": "lib/Text/Diff/Config.pm",
            "lib/Text/Diff/Table.pm": "lib/Text/Diff/Table.pm",
        },
        [
            {
                "pair_id": "w17b-perl-diff-01",
                "family": "w17b-perl-diff-drift",
                "entry_file": "main.pl",
                "entry_src": diff_entry,
                "id_a": "w17b-perl-diff-01a",
                "id_b": "w17b-perl-diff-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/local.conf": "port=8080\nworkers=4\n", "drift.lock": "1", "cfg/unused.conf": "x=1\n"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/local.conf": "port=8080\nworkers=8\n", "drift.lock": "1", "cfg/unused.conf": "x=1\n"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/baseline", "status": 200, "body": "port=8080\nworkers=4\n"},
                    {"method": "POST", "path": "/v1/drift", "status": 200, "body": "ack-clean"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/baseline", "status": 200, "body": "port=8080\nworkers=4\n"},
                    {"method": "POST", "path": "/v1/drift", "status": 200, "body": "ack-drift"},
                ],
            },
            {
                "pair_id": "w17b-perl-diff-02",
                "family": "w17b-perl-diff-drift",
                "entry_file": "main.pl",
                "entry_src": diff_entry,
                "id_a": "w17b-perl-diff-02a",
                "id_b": "w17b-perl-diff-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/local.conf": "mode=strict\ntimeout=10\n", "drift.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/local.conf": "mode=strict\ntimeout=10\n", "drift.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/baseline", "status": 200, "body": "mode=strict\ntimeout=30\n"},
                    {"method": "POST", "path": "/v1/drift", "status": 200, "body": "diff-logged"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/baseline", "status": 200, "body": "mode=strict\ntimeout=10\n"},
                    {"method": "POST", "path": "/v1/drift", "status": 200, "body": "match-ok"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 3. dagolden/Capture-Tiny — capture stdout/stderr of worker block + HTTP upload + write log
    cap_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use Capture::Tiny qw(capture);

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, "<", "data/tasks.txt" or die "open tasks: $!";
my @lines = map { chomp; $_ } <$fi>;
close $fi;

my ($out, $err) = capture {
    for my $ln (@lines) {
        if ($ln =~ /^ERR:(.+)/) {
            print STDERR "warn=$1\n";
        } else {
            print STDOUT "ok=$ln\n";
        }
    }
};

my $http = HTTP::Tiny->new;
my $r = $http->post("$base/v1/logs", {
    headers => { "Content-Type" => "text/plain" },
    content => "OUT:$out|ERR:$err",
});
die "post failed" unless $r->{success};

open my $fo, ">", "captured.txt" or die "open captured: $!";
print {$fo} "OUT:\n${out}ERR:\n${err}ACK:$r->{content}\n";
close $fo;
unlink "capture.lock";
print "PERL_CAP:$r->{content}\n";
'''
    _run_repo_tasks(
        "dagolden/Capture-Tiny",
        {"lib/Capture/Tiny.pm": "lib/Capture/Tiny.pm"},
        [
            {
                "pair_id": "w17b-perl-cap-01",
                "family": "w17b-perl-capture-logs",
                "entry_file": "main.pl",
                "entry_src": cap_entry,
                "id_a": "w17b-perl-cap-01a",
                "id_b": "w17b-perl-cap-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/tasks.txt": "step1\nstep2\n", "capture.lock": "1", "data/other.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/tasks.txt": "step1\nERR:timeout\n", "capture.lock": "1", "data/other.txt": "x"},
                },
                "http_a": [{"method": "POST", "path": "/v1/logs", "status": 200, "body": "clean-batch"}],
                "http_b": [{"method": "POST", "path": "/v1/logs", "status": 200, "body": "alert-sent"}],
            },
            {
                "pair_id": "w17b-perl-cap-02",
                "family": "w17b-perl-capture-logs",
                "entry_file": "main.pl",
                "entry_src": cap_entry,
                "id_a": "w17b-perl-cap-02a",
                "id_b": "w17b-perl-cap-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/tasks.txt": "jobA\n", "capture.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"data/tasks.txt": "ERR:disk\njobB\n", "capture.lock": "1"},
                },
                "http_a": [{"method": "POST", "path": "/v1/logs", "status": 200, "body": "ok-A"}],
                "http_b": [{"method": "POST", "path": "/v1/logs", "status": 200, "body": "err-B"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 4. Perl-Toolchain-Gang/HTTP-Tiny — vendored HTTP::Tiny with 503->200 retry + sandbox write + unlink
    httptiny_entry = r'''use strict;
use warnings;
use HTTP::Tiny;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, "<", "cfg/target.txt" or die "open target: $!";
my $target = <$fi>;
close $fi;
$target =~ s/[\r\n]+$//;

my $http = HTTP::Tiny->new(agent => "tinker-perl-oss");
my $res;
for my $try (1..3) {
    $res = $http->get("$base/v1/feed?name=$target");
    last if $res->{status} == 200;
}
open my $fo, ">", "feed.txt" or die "open feed: $!";
print {$fo} "status=$res->{status} body=$res->{content}\n";
close $fo;
unlink "feed.lock";
print "PERL_HTTPTINY:$res->{status}:$res->{content}\n";
'''
    _run_repo_tasks(
        "Perl-Toolchain-Gang/HTTP-Tiny",
        {"lib/HTTP/Tiny.pm": "lib/HTTP/Tiny.pm"},
        [
            {
                "pair_id": "w17b-perl-httptiny-01",
                "family": "w17b-perl-httptiny-retry",
                "entry_file": "main.pl",
                "entry_src": httptiny_entry,
                "id_a": "w17b-perl-httptiny-01a",
                "id_b": "w17b-perl-httptiny-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/target.txt": "prices\n", "feed.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/target.txt": "prices\n", "feed.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/feed",
                        "query": {"name": "prices"},
                        "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "usd=100"}],
                    }
                ],
                "http_b": [
                    {
                        "method": "GET",
                        "path": "/v1/feed",
                        "query": {"name": "prices"},
                        "responses": [{"status": 503, "body": "busy"}, {"status": 503, "body": "still-busy"}, {"status": 200, "body": "usd=105"}],
                    }
                ],
            },
            {
                "pair_id": "w17b-perl-httptiny-02",
                "family": "w17b-perl-httptiny-retry",
                "entry_file": "main.pl",
                "entry_src": httptiny_entry,
                "id_a": "w17b-perl-httptiny-02a",
                "id_b": "w17b-perl-httptiny-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/target.txt": "orders\n", "feed.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/target.txt": "refunds\n", "feed.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/feed", "query": {"name": "orders"}, "status": 200, "body": "count=12"}],
                "http_b": [{"method": "GET", "path": "/v1/feed", "query": {"name": "refunds"}, "status": 200, "body": "count=2"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # 5. Perl-Toolchain-Gang/CPAN-Meta-Requirements — evaluate version constraints against HTTP candidate
    cmr_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use CPAN::Meta::Requirements;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $req = CPAN::Meta::Requirements->new;
open my $fi, "<", "cfg/deps.txt" or die "open deps: $!";
while (my $line = <$fi>) {
    chomp $line;
    next unless $line =~ /^(\S+)\s+(.+)$/;
    $req->add_string_requirement($1, $2);
}
close $fi;

my $http = HTTP::Tiny->new;
my $r = $http->get("$base/v1/candidate");
die "get failed" unless $r->{success};
my ($mod, $ver) = split /=/, $r->{content}, 2;
$ver =~ s/[\r\n]+$//;
my $ok = $req->accepts_module($mod, $ver) ? "ACCEPT" : "REJECT";

open my $fo, ">", "decision.txt" or die "open decision: $!";
print {$fo} "$mod=$ver:$ok\n";
close $fo;
unlink "deps.lock";
print "PERL_CMR:$mod:$ver:$ok\n";
'''
    _run_repo_tasks(
        "Perl-Toolchain-Gang/CPAN-Meta-Requirements",
        {"lib/CPAN/Meta/Requirements.pm": "lib/CPAN/Meta/Requirements.pm"},
        [
            {
                "pair_id": "w17b-perl-cmr-01",
                "family": "w17b-perl-cmr-deps",
                "entry_file": "main.pl",
                "entry_src": cmr_entry,
                "id_a": "w17b-perl-cmr-01a",
                "id_b": "w17b-perl-cmr-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/deps.txt": "Foo::Bar >= 1.20, < 2.00\n", "deps.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/deps.txt": "Foo::Bar >= 1.20, < 2.00\n", "deps.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [{"method": "GET", "path": "/v1/candidate", "status": 200, "body": "Foo::Bar=1.55"}],
                "http_b": [{"method": "GET", "path": "/v1/candidate", "status": 200, "body": "Foo::Bar=2.10"}],
            },
            {
                "pair_id": "w17b-perl-cmr-02",
                "family": "w17b-perl-cmr-deps",
                "entry_file": "main.pl",
                "entry_src": cmr_entry,
                "id_a": "w17b-perl-cmr-02a",
                "id_b": "w17b-perl-cmr-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/deps.txt": "Baz::Qux >= 0.50, != 0.70\n", "deps.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/deps.txt": "Baz::Qux >= 0.50, != 0.70\n", "deps.lock": "1"},
                },
                "http_a": [{"method": "GET", "path": "/v1/candidate", "status": 200, "body": "Baz::Qux=0.70"}],
                "http_b": [{"method": "GET", "path": "/v1/candidate", "status": 200, "body": "Baz::Qux=0.80"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    return rows, errors


def build_bench() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    wave = "real-polyglot-bench-v2-part2"
    track = "perl-messy-io"

    # Bench Repo 1: rjbs/Email-Simple — parse sandbox RFC2822 email, query HTTP policy, rewrite header, POST, unlink -> 2 pairs (4 tasks, 1 handover)
    email_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use Email::Simple;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, "<", "mail/in.eml" or die "open in.eml: $!";
my $raw = do { local $/; <$fi> };
close $fi;

my $email = Email::Simple->new($raw);
my $subj = $email->header("Subject") // "";
my $http = HTTP::Tiny->new;
my $r1 = $http->get("$base/v1/classify?subj=$subj");
die "get failed" unless $r1->{success};
$email->header_set("X-Route", $r1->{content});

open my $fo, ">", "routed.eml" or die "open routed.eml: $!";
print {$fo} $email->as_string;
close $fo;

my $r2 = $http->post("$base/v1/deliver", {
    headers => { "Content-Type" => "text/plain" },
    content => "route=$r1->{content}",
});
die "post failed" unless $r2->{success};
unlink "mail/queue.lock";
print "PERL_EMAIL:$subj:$r1->{content}:$r2->{content}\n";
'''
    _run_repo_tasks(
        "rjbs/Email-Simple",
        {
            "lib/Email/Simple.pm": "lib/Email/Simple.pm",
            "lib/Email/Simple/Header.pm": "lib/Email/Simple/Header.pm",
            "lib/Email/Simple/Creator.pm": "lib/Email/Simple/Creator.pm",
        },
        [
            {
                "pair_id": "rpbv2-perl-email-01",
                "family": "rpbv2-perl-email-route",
                "entry_file": "main.pl",
                "entry_src": email_entry,
                "id_a": "rpbv2-perl-email-01a",
                "id_b": "rpbv2-perl-email-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"mail/in.eml": "From: a@x.io\nTo: b@x.io\nSubject:invoice\n\nPlease pay.\n", "mail/queue.lock": "1", "mail/unused.eml": "skip"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"mail/in.eml": "From: a@x.io\nTo: b@x.io\nSubject:alert\n\nDisk full.\n", "mail/queue.lock": "1", "mail/unused.eml": "skip"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/classify", "query": {"subj": "invoice"}, "status": 200, "body": "finance"},
                    {"method": "POST", "path": "/v1/deliver", "status": 200, "body": "queued-fin"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/classify", "query": {"subj": "alert"}, "status": 200, "body": "oncall"},
                    {"method": "POST", "path": "/v1/deliver", "status": 200, "body": "paged-ops"},
                ],
            },
            {
                "pair_id": "rpbv2-perl-email-02",
                "family": "rpbv2-perl-email-route",
                "entry_file": "main.pl",
                "entry_src": email_entry,
                "id_a": "rpbv2-perl-email-02a",
                "id_b": "rpbv2-perl-email-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"mail/in.eml": "From: c@x.io\nSubject:digest\n\nWeekly.\n", "mail/queue.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"mail/in.eml": "From: c@x.io\nSubject:digest\n\nWeekly.\n", "mail/queue.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/classify", "query": {"subj": "digest"}, "status": 200, "body": "archive"},
                    {"method": "POST", "path": "/v1/deliver", "status": 200, "body": "stored-arc"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/classify", "query": {"subj": "digest"}, "status": 200, "body": "spam"},
                    {"method": "POST", "path": "/v1/deliver", "status": 200, "body": "dropped"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 2: dagolden/HTTP-CookieJar — manage cookies across 2 HTTP calls + write state + unlink -> 2 pairs (4 tasks, 1 handover)
    jar_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use HTTP::CookieJar;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
open my $fi, "<", "cfg/user.txt" or die "open user: $!";
my $user = <$fi>;
close $fi;
$user =~ s/[\r\n]+$//;

my $jar = HTTP::CookieJar->new;
my $http = HTTP::Tiny->new;
my $r1 = $http->post("$base/v1/login", {
    headers => { "Content-Type" => "text/plain" },
    content => "user=$user",
});
die "login failed" unless $r1->{success};
if (my $sc = $r1->{headers}{"set-cookie"}) {
    $jar->add("http://api.local/v1/login", $sc);
}
my $hdr = $jar->cookie_header("http://api.local/v1/profile");
my $r2 = $http->get("$base/v1/profile", {
    headers => ($hdr ? { "Cookie" => $hdr } : {}),
});
die "profile failed" unless $r2->{success};

my @cookies = $jar->cookies_for("http://api.local/v1/profile");
open my $fo, ">", "session.txt" or die "open session: $!";
print {$fo} "profile=$r2->{content}\ncookies=" . scalar(@cookies) . "\n";
close $fo;
unlink "login.lock";
print "PERL_JAR:$r2->{content}:" . scalar(@cookies) . "\n";
'''
    _run_repo_tasks(
        "dagolden/HTTP-CookieJar",
        {"lib/HTTP/CookieJar.pm": "lib/HTTP/CookieJar.pm"},
        [
            {
                "pair_id": "rpbv2-perl-jar-01",
                "family": "rpbv2-perl-cookiejar-session",
                "entry_file": "main.pl",
                "entry_src": jar_entry,
                "id_a": "rpbv2-perl-jar-01a",
                "id_b": "rpbv2-perl-jar-01b",
                "argv_a": [],
                "argv_b": [],
                "handover_a": True,
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/user.txt": "ada\n", "login.lock": "1", "cfg/skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/user.txt": "grace\n", "login.lock": "1", "cfg/skip.txt": "x"},
                },
                "http_a": [
                    {"method": "POST", "path": "/v1/login", "bodyContains": "ada", "status": 200, "responseHeaders": {"Set-Cookie": "sid=ada99; Path=/"}, "body": "ok"},
                    {"method": "GET", "path": "/v1/profile", "headers": {"Cookie": "sid=ada99"}, "status": 200, "body": "role=admin"},
                ],
                "http_b": [
                    {"method": "POST", "path": "/v1/login", "bodyContains": "grace", "status": 200, "responseHeaders": {"Set-Cookie": "sid=grc42; Path=/"}, "body": "ok"},
                    {"method": "GET", "path": "/v1/profile", "headers": {"Cookie": "sid=grc42"}, "status": 200, "body": "role=editor"},
                ],
            },
            {
                "pair_id": "rpbv2-perl-jar-02",
                "family": "rpbv2-perl-cookiejar-session",
                "entry_file": "main.pl",
                "entry_src": jar_entry,
                "id_a": "rpbv2-perl-jar-02a",
                "id_b": "rpbv2-perl-jar-02b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/user.txt": "linus\n", "login.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"cfg/user.txt": "linus\n", "login.lock": "1"},
                },
                "http_a": [
                    {"method": "POST", "path": "/v1/login", "status": 200, "responseHeaders": {"Set-Cookie": "sid=tok1; Path=/"}, "body": "ok"},
                    {"method": "GET", "path": "/v1/profile", "headers": {"Cookie": "sid=tok1"}, "status": 200, "body": "tier=pro"},
                ],
                "http_b": [
                    {"method": "POST", "path": "/v1/login", "status": 200, "body": "ok-nocookie"},
                    {"method": "GET", "path": "/v1/profile", "status": 200, "body": "tier=guest"},
                ],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    # Bench Repo 3: Perl-Toolchain-Gang/Module-Metadata — parse sandbox .pm package & version + HTTP publish -> 1 pair (2 tasks)
    mm_entry = r'''use strict;
use warnings;
use HTTP::Tiny;
use Module::Metadata;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $info = Module::Metadata->new_from_file("pkg/Sample.pm");
my $pkg = $info->name // "unknown";
my $ver = $info->version($pkg) // "0";

my $http = HTTP::Tiny->new;
my $r = $http->post("$base/v1/index", {
    headers => { "Content-Type" => "text/plain" },
    content => "$pkg=$ver",
});
die "post failed" unless $r->{success};

open my $fo, ">", "meta.txt" or die "open meta: $!";
print {$fo} "$pkg:$ver:$r->{content}\n";
close $fo;
unlink "index.lock";
print "PERL_META:$pkg:$ver:$r->{content}\n";
'''
    _run_repo_tasks(
        "Perl-Toolchain-Gang/Module-Metadata",
        {"lib/Module/Metadata.pm": "lib/Module/Metadata.pm"},
        [
            {
                "pair_id": "rpbv2-perl-meta-01",
                "family": "rpbv2-perl-modmeta-index",
                "entry_file": "main.pl",
                "entry_src": mm_entry,
                "id_a": "rpbv2-perl-meta-01a",
                "id_b": "rpbv2-perl-meta-01b",
                "argv_a": [],
                "argv_b": [],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"pkg/Sample.pm": "package Demo::Alpha;\nour $VERSION = '1.42';\n1;\n", "index.lock": "1", "pkg/Skip.pm": "1;\n"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local"},
                    "fs": {"pkg/Sample.pm": "package Demo::Beta;\nour $VERSION = '2.09';\n1;\n", "index.lock": "1", "pkg/Skip.pm": "1;\n"},
                },
                "http_a": [{"method": "POST", "path": "/v1/index", "status": 200, "body": "indexed-alpha"}],
                "http_b": [{"method": "POST", "path": "/v1/index", "status": 200, "body": "indexed-beta"}],
            },
        ],
        wave=wave,
        track=track,
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "bench", "both"), default="both")
    args = ap.parse_args()
    if args.split in ("train", "both"):
        t_rows, t_errs = build_train()
        write_shard(t_rows, DEFAULT_TRAIN_SHARDS_DIR / "perl.jsonl")
        print(f"[perl train] wrote {len(t_rows)} rows, {len(t_errs)} errors", file=sys.stderr)
    if args.split in ("bench", "both"):
        b_rows, b_errs = build_bench()
        write_shard(b_rows, DEFAULT_BENCH_SHARDS_DIR / "perl.jsonl")
        print(f"[perl bench] wrote {len(b_rows)} rows, {len(b_errs)} errors", file=sys.stderr)


if __name__ == "__main__":
    main()
