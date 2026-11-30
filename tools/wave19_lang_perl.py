#!/usr/bin/env python3
"""Wave 19 — Real-OSS Perl Bottleneck Scaling Builder (`strace -f` + `_RecordingHttpProxy`).

8 brand-new disjoint GitHub OSS Perl repos x 4 tasks (2 divergent causal pairs) = 32 tasks,
16 divergent pairs, 8 live `context.handover` trajectories:
  1. libwww-perl/HTTP-Date            (RFC-1123/ISO-8601 HTTP date parser/formatter)
  2. haarg/Role-Tiny                  (lightweight OOP role composition library)
  3. plicease/File-Which              (cross-platform PATH executable finder)
  4. miyagawa/cpanfile                (multi-file Perl dependency manifest parser)
  5. mschout/perl-text-template       (pure-Perl text/config template engine)
  6. makamaka/JSON-PP                 (pure-Perl JSON encoder/decoder)
  7. dagolden/Path-Tiny               (atomic filesystem & path manipulation library)
  8. makamaka/Text-CSV                (pure-Perl RFC-4180 CSV parser/serializer)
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

from wave19_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE19_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

PERL_HTTP_HELPER = r'''package App::Http;
use strict;
use warnings;
use HTTP::Tiny;

sub get_with_retry {
    my ($base, $path, $token, $max_attempts) = @_;
    $max_attempts ||= 2;
    my $http = HTTP::Tiny->new;
    my $tries = 0;
    my $res;
    while ($tries < $max_attempts) {
        $tries++;
        my %hdrs = ();
        $hdrs{"Authorization"} = "Bearer $token" if defined $token && length $token;
        $res = $http->get("$base$path", { headers => \%hdrs });
        last if $res->{status} != 503 && $res->{status} != 429;
    }
    return ($res, $tries);
}

sub get_with_refresh {
    my ($base, $path, $token) = @_;
    my $http = HTTP::Tiny->new;
    my $res = $http->get("$base$path", { headers => { "Authorization" => "Bearer $token" } });
    my $refreshed = 0;
    if ($res->{status} == 401) {
        my $rf = $http->post("$base/v1/auth/refresh", {
            headers => { "Content-Type" => "text/plain" },
            content => "token=$token",
        });
        if ($rf->{success}) {
            $token = $rf->{content};
            $token =~ s/[\r\n]+$//;
            $refreshed = 1;
            $res = $http->get("$base$path", { headers => { "Authorization" => "Bearer $token" } });
        }
    }
    return ($res, $token, $refreshed);
}

sub post_text {
    my ($base, $path, $token, $body) = @_;
    my $http = HTTP::Tiny->new;
    my %hdrs = ("Content-Type" => "text/plain");
    $hdrs{"Authorization"} = "Bearer $token" if defined $token && length $token;
    return $http->post("$base$path", { headers => \%hdrs, content => $body });
}

1;
'''

PERL_STORE_HELPER = r'''package App::Store;
use strict;
use warnings;

sub read_file {
    my ($path) = @_;
    open my $fh, "<", $path or die "open $path: $!";
    local $/;
    my $txt = <$fh>;
    close $fh;
    return $txt;
}

sub write_file {
    my ($path, $content) = @_;
    open my $fh, ">", $path or die "write $path: $!";
    print $fh $content;
    close $fh;
}

sub unlink_if {
    my ($path) = @_;
    unlink $path if -e $path;
}

1;
'''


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
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    track = "wave19-perl-real-io"
    try:
        with clone_oss_repo(repo) as (rdir, oss_meta):
            vendored = read_oss_files(rdir, file_map)
            oss_files = list(file_map.values())
            for spec in pair_specs:
                files = {
                    **vendored,
                    "lib/App/Http.pm": PERL_HTTP_HELPER,
                    "lib/App/Store.pm": PERL_STORE_HELPER,
                    spec["entry_file"]: spec["entry_src"],
                }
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
                        wave=WAVE19_NAME,
                        track=track,
                        handover_a=spec.get("handover_a", False),
                        handover_b=spec.get("handover_b", False),
                    )
                    rows.extend(pair_rows)
                    print(f"[wave19/perl] OK {spec['pair_id']} ({repo})", file=sys.stderr, flush=True)
                except Exception as exc:
                    errors.append({"repo": repo, "pair_id": spec["pair_id"], "error": str(exc)[:300]})
                    print(f"[wave19/perl] FAIL {spec['pair_id']}: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:300]})
        print(f"[wave19/perl] CLONE FAIL {repo}: {exc}", file=sys.stderr, flush=True)


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # 1. libwww-perl/HTTP-Date — RFC-1123/ISO-8601 expiry audit + 503 retry + FS write + unlink
    http_date_entry = r'''use strict;
use warnings;
use lib "lib";
use HTTP::Date qw(str2time time2iso);
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "tok0";
my $max_ret = int($ENV{MAX_RETRIES} // 2);
my $in_path = $ARGV[0] || "cfg/window.txt";
my $raw = App::Store::read_file($in_path);
my ($ref_line, $item) = split /\r?\n/, $raw;
my $ref_ts = str2time($ref_line, "GMT");

my ($res, $tries) = App::Http::get_with_retry($base, "/v1/expiry?item=$item", $token, $max_ret);
my $exp_str = $res->{content};
$exp_str =~ s/[\r\n]+$//;
my $exp_ts = str2time($exp_str, "GMT");
my $delta = $exp_ts - $ref_ts;
my $state = $delta >= 0 ? "FRESH" : "EXPIRED";
my $iso = time2iso($exp_ts);

my $summary = "item=$item state=$state delta=$delta iso=$iso tries=$tries\n";
App::Store::write_file("audit_date.txt", $summary);
my $ack = App::Http::post_text($base, "/v1/date-audit", $token, $summary);
App::Store::unlink_if("pending.lock");
print "HTTP_DATE:$item:$state:$delta:$tries:$ack->{content}\n";
'''
    _run_repo_tasks(
        "libwww-perl/HTTP-Date",
        {"lib/HTTP/Date.pm": "lib/HTTP/Date.pm"},
        [
            {
                "pair_id": "w19-perl-httpdate-p1",
                "family": "w19-perl-httpdate",
                "entry_file": "main.pl",
                "entry_src": http_date_entry,
                "id_a": "w19-perl-httpdate-p1a",
                "id_b": "w19-perl-httpdate-p1b",
                "argv_a": ["cfg/window.txt"],
                "argv_b": ["cfg/window.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-a", "MAX_RETRIES": "3", "UNUSED": "1"},
                    "fs": {"cfg/window.txt": "Mon, 01 Jun 2026 10:00:00 GMT\ncert-api\n", "pending.lock": "1", "skip.txt": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-a", "MAX_RETRIES": "3", "UNUSED": "1"},
                    "fs": {"cfg/window.txt": "Mon, 01 Jun 2026 14:00:00 GMT\ncert-api\n", "pending.lock": "1", "skip.txt": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/expiry", "query": {"item": "cert-api"}, "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "Mon, 01 Jun 2026 12:00:00 GMT"},
                    ]},
                    {"method": "POST", "path": "/v1/date-audit", "status": 200, "body": "logged"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/expiry", "query": {"item": "cert-api"}, "responses": [
                        {"status": 503, "body": "busy"},
                        {"status": 200, "body": "Mon, 01 Jun 2026 12:00:00 GMT"},
                    ]},
                    {"method": "POST", "path": "/v1/date-audit", "status": 200, "body": "logged"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-httpdate-p2",
                "family": "w19-perl-httpdate",
                "entry_file": "main.pl",
                "entry_src": http_date_entry,
                "id_a": "w19-perl-httpdate-p2a",
                "id_b": "w19-perl-httpdate-p2b",
                "argv_a": ["cfg/w2.txt"],
                "argv_b": ["cfg/w2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-b", "MAX_RETRIES": "2"},
                    "fs": {"cfg/w2.txt": "2026-07-10 08:30:00Z\ntok-edge\n", "pending.lock": "9"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t-b", "MAX_RETRIES": "2"},
                    "fs": {"cfg/w2.txt": "2026-07-10 08:30:00Z\ntok-edge\n", "pending.lock": "9"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/expiry", "query": {"item": "tok-edge"}, "status": 200, "body": "2026-07-10 09:00:00Z"},
                    {"method": "POST", "path": "/v1/date-audit", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/expiry", "query": {"item": "tok-edge"}, "status": 200, "body": "2026-07-10 08:00:00Z"},
                    {"method": "POST", "path": "/v1/date-audit", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 2. haarg/Role-Tiny — OOP Role composition + 401 refresh + FS write + unlink
    role_entry = r'''use strict;
use warnings;
use lib "lib";
use App::Http;
use App::Store;

{
    package AuditRole;
    use Role::Tiny;
    sub tag_score {
        my ($self, $raw) = @_;
        my $bonus = $self->{tier} eq "gold" ? 25 : 5;
        return $raw + $bonus;
    }
}
{
    package StrictRole;
    use Role::Tiny;
    sub apply_cap {
        my ($self, $v) = @_;
        return $v > 100 ? 100 : $v;
    }
}
{
    package Account;
    use Role::Tiny::With;
    with "AuditRole";
    sub new { my ($cls, %a) = @_; bless \%a, $cls; }
}

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "stale";
my $strict = $ENV{STRICT_CAP} // "0";
my $cfg = App::Store::read_file($ARGV[0] || "cfg/acct.txt");
chomp $cfg;
my ($acct_id, $tier) = split /:/, $cfg;

my $obj = Account->new(id => $acct_id, tier => $tier);
Role::Tiny->apply_roles_to_object($obj, "StrictRole") if $strict eq "1";

my ($res, $tok2, $refreshed) = App::Http::get_with_refresh($base, "/v1/score?id=$acct_id", $token);
my $raw = int($res->{content});
my $final = $obj->tag_score($raw);
$final = $obj->apply_cap($final) if $obj->does("StrictRole");
my $out = "acct=$acct_id tier=$tier strict=$strict raw=$raw final=$final refreshed=$refreshed\n";
App::Store::write_file("score.txt", $out);
my $ack = App::Http::post_text($base, "/v1/score-commit", $tok2, $out);
App::Store::unlink_if("score.lock");
print "ROLE_TINY:$acct_id:$final:$refreshed:$ack->{content}\n";
'''
    _run_repo_tasks(
        "haarg/Role-Tiny",
        {"lib/Role/Tiny.pm": "lib/Role/Tiny.pm", "lib/Role/Tiny/With.pm": "lib/Role/Tiny/With.pm"},
        [
            {
                "pair_id": "w19-perl-roletiny-p1",
                "family": "w19-perl-roletiny",
                "entry_file": "main.pl",
                "entry_src": role_entry,
                "id_a": "w19-perl-roletiny-p1a",
                "id_b": "w19-perl-roletiny-p1b",
                "argv_a": ["cfg/acct.txt"],
                "argv_b": ["cfg/acct.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-tok", "STRICT_CAP": "1"},
                    "fs": {"cfg/acct.txt": "u101:gold\n", "score.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-tok", "STRICT_CAP": "0"},
                    "fs": {"cfg/acct.txt": "u101:gold\n", "score.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/score", "query": {"id": "u101"}, "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "92"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "new-tok"},
                    {"method": "POST", "path": "/v1/score-commit", "status": 200, "body": "saved"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score", "query": {"id": "u101"}, "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "92"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "new-tok"},
                    {"method": "POST", "path": "/v1/score-commit", "status": 200, "body": "saved"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-roletiny-p2",
                "family": "w19-perl-roletiny",
                "entry_file": "main.pl",
                "entry_src": role_entry,
                "id_a": "w19-perl-roletiny-p2a",
                "id_b": "w19-perl-roletiny-p2b",
                "argv_a": ["cfg/acct2.txt"],
                "argv_b": ["cfg/acct2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fresh-tok", "STRICT_CAP": "0"},
                    "fs": {"cfg/acct2.txt": "u202:gold\n", "score.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "fresh-tok", "STRICT_CAP": "0"},
                    "fs": {"cfg/acct2.txt": "u202:std\n", "score.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/score", "query": {"id": "u202"}, "status": 200, "body": "60"},
                    {"method": "POST", "path": "/v1/score-commit", "status": 200, "body": "ack-gold"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/score", "query": {"id": "u202"}, "status": 200, "body": "60"},
                    {"method": "POST", "path": "/v1/score-commit", "status": 200, "body": "ack-std"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 3. plicease/File-Which — check configured tool binaries on PATH + HTTP report + FS write
    which_entry = r'''use strict;
use warnings;
use lib "lib";
use File::Which qw(which);
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "probe";
my $req_txt = App::Store::read_file($ARGV[0] || "cfg/tools.txt");
my @tools = grep { length $_ } map { s/^\s+|\s+$//gr } split /\r?\n/, $req_txt;

my ($res, $tries) = App::Http::get_with_retry($base, "/v1/extra-tool", $token, 2);
my $extra = $res->{content};
$extra =~ s/^\s+|\s+$//g;
push @tools, $extra if length $extra;

my @found;
my @missing;
for my $t (@tools) {
    my $p = which($t);
    if (defined $p && length $p) {
        push @found, $t;
    } else {
        push @missing, $t;
    }
}
my $report = "found=" . join(",", @found) . ";missing=" . join(",", @missing) . ";tries=$tries\n";
App::Store::write_file("probe_report.txt", $report);
my $ack = App::Http::post_text($base, "/v1/probe-ack", $token, $report);
App::Store::unlink_if("probe.tmp");
print "FILE_WHICH:" . scalar(@found) . ":" . scalar(@missing) . ":$ack->{content}\n";
'''
    _run_repo_tasks(
        "plicease/File-Which",
        {"lib/File/Which.pm": "lib/File/Which.pm"},
        [
            {
                "pair_id": "w19-perl-filewhich-p1",
                "family": "w19-perl-filewhich",
                "entry_file": "main.pl",
                "entry_src": which_entry,
                "id_a": "w19-perl-filewhich-p1a",
                "id_b": "w19-perl-filewhich-p1b",
                "argv_a": ["cfg/tools.txt"],
                "argv_b": ["cfg/tools.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pr1"},
                    "fs": {"cfg/tools.txt": "sh\nperl\n", "probe.tmp": "old"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pr1"},
                    "fs": {"cfg/tools.txt": "sh\nnonexistent_wave19_bin\n", "probe.tmp": "old"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-tool", "status": 200, "body": "awk"},
                    {"method": "POST", "path": "/v1/probe-ack", "status": 200, "body": "healthy"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-tool", "status": 200, "body": "awk"},
                    {"method": "POST", "path": "/v1/probe-ack", "status": 200, "body": "degraded"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-filewhich-p2",
                "family": "w19-perl-filewhich",
                "entry_file": "main.pl",
                "entry_src": which_entry,
                "id_a": "w19-perl-filewhich-p2a",
                "id_b": "w19-perl-filewhich-p2b",
                "argv_a": ["cfg/tools2.txt"],
                "argv_b": ["cfg/tools2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pr2"},
                    "fs": {"cfg/tools2.txt": "bash\n", "probe.tmp": "x"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pr2"},
                    "fs": {"cfg/tools2.txt": "bash\n", "probe.tmp": "x"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-tool", "responses": [
                        {"status": 503, "body": "retry"},
                        {"status": 200, "body": "curl"},
                    ]},
                    {"method": "POST", "path": "/v1/probe-ack", "status": 200, "body": "ok2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-tool", "status": 200, "body": "definitely_missing_w19"},
                    {"method": "POST", "path": "/v1/probe-ack", "status": 200, "body": "warn2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 4. miyagawa/cpanfile — 5-file real OSS Perl repo parsing sandbox cpanfile + HTTP registry check
    cpanfile_entry = r'''use strict;
use warnings;
use lib "lib";
use Module::CPANfile;
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "reg";
my $phase = $ARGV[1] || "runtime";
my $cf = Module::CPANfile->load($ARGV[0] || "cfg/cpanfile");
my $prereqs = $cf->prereqs;
my $reqs = $prereqs->requirements_for($phase, "requires")->as_string_hash;

my @mods = sort keys %$reqs;
my ($res, $tok2, $refreshed) = App::Http::get_with_refresh($base, "/v1/banned?phase=$phase", $token);
my %banned = map { $_ => 1 } grep { length $_ } split /,/, $res->{content};

my @allowed;
my @blocked;
for my $m (@mods) {
    if ($banned{$m}) {
        push @blocked, "$m=$reqs->{$m}";
    } else {
        push @allowed, "$m=$reqs->{$m}";
    }
}
my $report = "phase=$phase allowed=" . join(",", @allowed) . " blocked=" . join(",", @blocked) . " refreshed=$refreshed\n";
App::Store::write_file("deps_audit.txt", $report);
my $ack = App::Http::post_text($base, "/v1/deps-report", $tok2, $report);
App::Store::unlink_if("deps.lock");
print "CPANFILE:$phase:" . scalar(@allowed) . ":" . scalar(@blocked) . ":$ack->{content}\n";
'''
    _run_repo_tasks(
        "miyagawa/cpanfile",
        {
            "lib/Module/CPANfile.pm": "lib/Module/CPANfile.pm",
            "lib/Module/CPANfile/Environment.pm": "lib/Module/CPANfile/Environment.pm",
            "lib/Module/CPANfile/Prereq.pm": "lib/Module/CPANfile/Prereq.pm",
            "lib/Module/CPANfile/Prereqs.pm": "lib/Module/CPANfile/Prereqs.pm",
            "lib/Module/CPANfile/Requirement.pm": "lib/Module/CPANfile/Requirement.pm",
        },
        [
            {
                "pair_id": "w19-perl-cpanfile-p1",
                "family": "w19-perl-cpanfile",
                "entry_file": "main.pl",
                "entry_src": cpanfile_entry,
                "id_a": "w19-perl-cpanfile-p1a",
                "id_b": "w19-perl-cpanfile-p1b",
                "argv_a": ["cfg/cpanfile", "runtime"],
                "argv_b": ["cfg/cpanfile", "test"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t1"},
                    "fs": {
                        "cfg/cpanfile": "requires 'JSON::PP', '4.0';\nrequires 'HTTP::Tiny', '0.080';\non 'test' => sub {\n  requires 'Test::More', '0.98';\n};\n",
                        "deps.lock": "1",
                    },
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "t1"},
                    "fs": {
                        "cfg/cpanfile": "requires 'JSON::PP', '4.0';\nrequires 'HTTP::Tiny', '0.080';\non 'test' => sub {\n  requires 'Test::More', '0.98';\n};\n",
                        "deps.lock": "1",
                    },
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/banned", "query": {"phase": "runtime"}, "responses": [
                        {"status": 401, "body": "no"},
                        {"status": 200, "body": "HTTP::Tiny"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "t2"},
                    {"method": "POST", "path": "/v1/deps-report", "status": 200, "body": "recorded"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/banned", "query": {"phase": "test"}, "status": 200, "body": ""},
                    {"method": "POST", "path": "/v1/deps-report", "status": 200, "body": "recorded-test"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-cpanfile-p2",
                "family": "w19-perl-cpanfile",
                "entry_file": "main.pl",
                "entry_src": cpanfile_entry,
                "id_a": "w19-perl-cpanfile-p2a",
                "id_b": "w19-perl-cpanfile-p2b",
                "argv_a": ["cfg/cpanfile2", "runtime"],
                "argv_b": ["cfg/cpanfile2", "runtime"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ok"},
                    "fs": {"cfg/cpanfile2": "requires 'Path::Tiny', '0.120';\nrequires 'Role::Tiny', '2.0';\n", "deps.lock": "2"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ok"},
                    "fs": {"cfg/cpanfile2": "requires 'Path::Tiny', '0.120';\nrequires 'Role::Tiny', '2.0';\n", "deps.lock": "2"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/banned", "query": {"phase": "runtime"}, "status": 200, "body": "Role::Tiny"},
                    {"method": "POST", "path": "/v1/deps-report", "status": 200, "body": "flagged"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/banned", "query": {"phase": "runtime"}, "status": 200, "body": ""},
                    {"method": "POST", "path": "/v1/deps-report", "status": 200, "body": "clean"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 5. mschout/perl-text-template — render sandbox template with HTTP params + write rendered config + POST
    tmpl_entry = r'''use strict;
use warnings;
use lib "lib";
use Text::Template;
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $env_name = $ENV{DEPLOY_ENV} // "staging";
my $token = $ENV{API_TOKEN} // "tmpl";
my $tmpl_txt = App::Store::read_file($ARGV[0] || "cfg/nginx.tmpl");

my ($res, $tries) = App::Http::get_with_retry($base, "/v1/upstream?env=$env_name", $token, 3);
my ($host, $port) = split /:/, $res->{content};
$port =~ s/[\r\n]+$//;

my $t = Text::Template->new(TYPE => "STRING", SOURCE => $tmpl_txt);
my $rendered = $t->fill_in(HASH => { env => $env_name, host => $host, port => $port, tries => $tries });
App::Store::write_file("rendered.conf", $rendered);
my $ack = App::Http::post_text($base, "/v1/config-push", $token, $rendered);
App::Store::unlink_if("render.lock");
print "TEMPLATE:$env_name:$host:$port:$tries:$ack->{content}\n";
'''
    _run_repo_tasks(
        "mschout/perl-text-template",
        {
            "lib/Text/Template.pm": "lib/Text/Template.pm",
            "lib/Text/Template/Preprocess.pm": "lib/Text/Template/Preprocess.pm",
        },
        [
            {
                "pair_id": "w19-perl-template-p1",
                "family": "w19-perl-template",
                "entry_file": "main.pl",
                "entry_src": tmpl_entry,
                "id_a": "w19-perl-template-p1a",
                "id_b": "w19-perl-template-p1b",
                "argv_a": ["cfg/nginx.tmpl"],
                "argv_b": ["cfg/nginx.tmpl"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "DEPLOY_ENV": "prod", "API_TOKEN": "tk1"},
                    "fs": {"cfg/nginx.tmpl": "env={$env}\nupstream={$host}:{$port}\ntries={$tries}\n", "render.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "DEPLOY_ENV": "canary", "API_TOKEN": "tk1"},
                    "fs": {"cfg/nginx.tmpl": "env={$env}\nupstream={$host}:{$port}\ntries={$tries}\n", "render.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/upstream", "query": {"env": "prod"}, "responses": [
                        {"status": 503, "body": "wait"},
                        {"status": 200, "body": "10.0.1.5:8443"},
                    ]},
                    {"method": "POST", "path": "/v1/config-push", "status": 200, "body": "deployed-prod"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/upstream", "query": {"env": "canary"}, "status": 200, "body": "10.0.9.2:8080"},
                    {"method": "POST", "path": "/v1/config-push", "status": 200, "body": "deployed-canary"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-template-p2",
                "family": "w19-perl-template",
                "entry_file": "main.pl",
                "entry_src": tmpl_entry,
                "id_a": "w19-perl-template-p2a",
                "id_b": "w19-perl-template-p2b",
                "argv_a": ["cfg/svc.tmpl"],
                "argv_b": ["cfg/svc.tmpl"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "DEPLOY_ENV": "eu", "API_TOKEN": "tk2"},
                    "fs": {"cfg/svc.tmpl": "[{$env}] {$host}/{$port}\n", "render.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "DEPLOY_ENV": "eu", "API_TOKEN": "tk2"},
                    "fs": {"cfg/svc.tmpl": "[{$env}] {$host}/{$port}/{$tries}\n", "render.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/upstream", "query": {"env": "eu"}, "status": 200, "body": "eu-gw:9000"},
                    {"method": "POST", "path": "/v1/config-push", "status": 200, "body": "ok-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/upstream", "query": {"env": "eu"}, "responses": [
                        {"status": 429, "body": "slow"},
                        {"status": 200, "body": "eu-gw:9001"},
                    ]},
                    {"method": "POST", "path": "/v1/config-push", "status": 200, "body": "ok-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 6. makamaka/JSON-PP — decode sandbox JSON + HTTP pricing refresh + canonical JSON write + POST
    jsonpp_entry = r'''use strict;
use warnings;
use lib "lib";
use JSON::PP ();
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "jtok";
my $json = JSON::PP->new->utf8->canonical(1);

my $raw = App::Store::read_file($ARGV[0] || "cfg/cart.json");
my $cart = $json->decode($raw);
my $sku = $cart->{sku};
my $qty = int($cart->{qty});

my ($res, $tok2, $refreshed) = App::Http::get_with_refresh($base, "/v1/price?sku=$sku", $token);
my $pobj = $json->decode($res->{content});
my $unit = int($pobj->{unit_cents});
my $disc = int($pobj->{discount_pct} // 0);
my $total = int(($unit * $qty * (100 - $disc)) / 100);

my $out_obj = {
    sku => $sku,
    qty => $qty,
    total_cents => $total,
    refreshed => $refreshed,
};
my $encoded = $json->encode($out_obj);
App::Store::write_file("invoice.json", "$encoded\n");
my $ack = App::Http::post_text($base, "/v1/invoice", $tok2, $encoded);
App::Store::unlink_if("cart.lock");
print "JSON_PP:$sku:$total:$refreshed:$ack->{content}\n";
'''
    _run_repo_tasks(
        "makamaka/JSON-PP",
        {"lib/JSON/PP.pm": "lib/JSON/PP.pm", "lib/JSON/PP/Boolean.pm": "lib/JSON/PP/Boolean.pm"},
        [
            {
                "pair_id": "w19-perl-jsonpp-p1",
                "family": "w19-perl-jsonpp",
                "entry_file": "main.pl",
                "entry_src": jsonpp_entry,
                "id_a": "w19-perl-jsonpp-p1a",
                "id_b": "w19-perl-jsonpp-p1b",
                "argv_a": ["cfg/cart.json"],
                "argv_b": ["cfg/cart.json"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "exp-1"},
                    "fs": {"cfg/cart.json": '{"sku":"bolt-9","qty":4}\n', "cart.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "exp-1"},
                    "fs": {"cfg/cart.json": '{"sku":"bolt-9","qty":10}\n', "cart.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/price", "query": {"sku": "bolt-9"}, "responses": [
                        {"status": 401, "body": "auth"},
                        {"status": 200, "body": '{"unit_cents":250,"discount_pct":10}'},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "fresh-1"},
                    {"method": "POST", "path": "/v1/invoice", "status": 200, "body": "inv-1"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/price", "query": {"sku": "bolt-9"}, "responses": [
                        {"status": 401, "body": "auth"},
                        {"status": 200, "body": '{"unit_cents":250,"discount_pct":20}'},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "fresh-1"},
                    {"method": "POST", "path": "/v1/invoice", "status": 200, "body": "inv-2"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-jsonpp-p2",
                "family": "w19-perl-jsonpp",
                "entry_file": "main.pl",
                "entry_src": jsonpp_entry,
                "id_a": "w19-perl-jsonpp-p2a",
                "id_b": "w19-perl-jsonpp-p2b",
                "argv_a": ["cfg/cart2.json"],
                "argv_b": ["cfg/cart2.json"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ok-tok"},
                    "fs": {"cfg/cart2.json": '{"sku":"gear-3","qty":3}\n', "cart.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ok-tok"},
                    "fs": {"cfg/cart2.json": '{"sku":"gear-3","qty":3}\n', "cart.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/price", "query": {"sku": "gear-3"}, "status": 200, "body": '{"unit_cents":500,"discount_pct":0}'},
                    {"method": "POST", "path": "/v1/invoice", "status": 200, "body": "paid-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/price", "query": {"sku": "gear-3"}, "status": 200, "body": '{"unit_cents":500,"discount_pct":25}'},
                    {"method": "POST", "path": "/v1/invoice", "status": 200, "body": "paid-b"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 7. dagolden/Path-Tiny — real Path::Tiny lines/spew/append/remove + HTTP sync
    pathtiny_entry = r'''use strict;
use warnings;
use lib "lib";
use Path::Tiny qw(path);
use App::Http;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "pt";
my $src = path($ARGV[0] || "cfg/hosts.txt");
my @hosts = grep { length $_ && $_ !~ /^#/ } $src->lines_utf8({ chomp => 1 });

my ($res, $tries) = App::Http::get_with_retry($base, "/v1/extra-hosts", $token, 2);
my @extra = grep { length $_ } split /\s+/, $res->{content};
my %seen;
my @merged = sort grep { !$seen{$_}++ } (@hosts, @extra);

my $out_dir = path("out");
$out_dir->mkpath;
my $out_file = $out_dir->child("hosts.merged");
$out_file->spew_utf8(join("\n", @merged) . "\n");

my $ack = App::Http::post_text($base, "/v1/hosts-sync", $token, join(",", @merged));
my $stale = path("stale.flag");
$stale->remove if $stale->exists;
print "PATH_TINY:" . scalar(@merged) . ":$tries:$ack->{content}\n";
'''
    _run_repo_tasks(
        "dagolden/Path-Tiny",
        {"lib/Path/Tiny.pm": "lib/Path/Tiny.pm"},
        [
            {
                "pair_id": "w19-perl-pathtiny-p1",
                "family": "w19-perl-pathtiny",
                "entry_file": "main.pl",
                "entry_src": pathtiny_entry,
                "id_a": "w19-perl-pathtiny-p1a",
                "id_b": "w19-perl-pathtiny-p1b",
                "argv_a": ["cfg/hosts.txt"],
                "argv_b": ["cfg/hosts.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pt1"},
                    "fs": {"cfg/hosts.txt": "# cluster\nweb-1\nweb-2\n", "stale.flag": "yes"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pt1"},
                    "fs": {"cfg/hosts.txt": "# cluster\nweb-1\n", "stale.flag": "yes"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-hosts", "responses": [
                        {"status": 503, "body": "retry"},
                        {"status": 200, "body": "web-3 web-2"},
                    ]},
                    {"method": "POST", "path": "/v1/hosts-sync", "status": 200, "body": "synced-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-hosts", "status": 200, "body": "web-4"},
                    {"method": "POST", "path": "/v1/hosts-sync", "status": 200, "body": "synced-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-pathtiny-p2",
                "family": "w19-perl-pathtiny",
                "entry_file": "main.pl",
                "entry_src": pathtiny_entry,
                "id_a": "w19-perl-pathtiny-p2a",
                "id_b": "w19-perl-pathtiny-p2b",
                "argv_a": ["cfg/h2.txt"],
                "argv_b": ["cfg/h2.txt"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pt2"},
                    "fs": {"cfg/h2.txt": "db-a\ndb-b\n", "stale.flag": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "pt2"},
                    "fs": {"cfg/h2.txt": "db-a\ndb-b\n", "stale.flag": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-hosts", "status": 200, "body": "db-c"},
                    {"method": "POST", "path": "/v1/hosts-sync", "status": 200, "body": "ok-3"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-hosts", "status": 200, "body": "db-a"},
                    {"method": "POST", "path": "/v1/hosts-sync", "status": 200, "body": "ok-2"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    # 8. makamaka/Text-CSV (Text::CSV_PP) — parse sandbox CSV + HTTP rate multiplier + write normalized CSV
    csv_entry = r'''use strict;
use warnings;
use lib "lib";
use Text::CSV_PP;
use App::Http;
use App::Store;

my $base = $ENV{API_BASE_URL} or die "missing API_BASE_URL";
my $token = $ENV{API_TOKEN} // "csv";
my $csv = Text::CSV_PP->new({ binary => 1, eol => "\n" });

my ($res, $tok2, $refreshed) = App::Http::get_with_refresh($base, "/v1/fx-rate", $token);
my $mult = int($res->{content});

my $raw = App::Store::read_file($ARGV[0] || "cfg/sales.csv");
my @lines = grep { length $_ } split /\r?\n/, $raw;
shift @lines; # header

my $sum = 0;
my @out_rows = ("item,scaled\n");
for my $line (@lines) {
    $csv->parse($line) or die "bad csv: $line";
    my ($name, $amt) = $csv->fields();
    my $scaled = int($amt) * $mult;
    $sum += $scaled;
    $csv->combine($name, $scaled);
    push @out_rows, $csv->string();
}
my $out_txt = join("", @out_rows);
App::Store::write_file("scaled.csv", $out_txt);
my $ack = App::Http::post_text($base, "/v1/sales-total", $tok2, "sum=$sum&refreshed=$refreshed");
App::Store::unlink_if("sales.lock");
print "TEXT_CSV:$sum:$mult:$refreshed:$ack->{content}\n";
'''
    _run_repo_tasks(
        "makamaka/Text-CSV",
        {"lib/Text/CSV_PP.pm": "lib/Text/CSV_PP.pm"},
        [
            {
                "pair_id": "w19-perl-textcsv-p1",
                "family": "w19-perl-textcsv",
                "entry_file": "main.pl",
                "entry_src": csv_entry,
                "id_a": "w19-perl-textcsv-p1a",
                "id_b": "w19-perl-textcsv-p1b",
                "argv_a": ["cfg/sales.csv"],
                "argv_b": ["cfg/sales.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-old"},
                    "fs": {"cfg/sales.csv": "item,amount\n\"Widget, Pro\",12\nGadget,8\n", "sales.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-old"},
                    "fs": {"cfg/sales.csv": "item,amount\n\"Widget, Pro\",12\nGadget,20\n", "sales.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/fx-rate", "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "c-new"},
                    {"method": "POST", "path": "/v1/sales-total", "status": 200, "body": "posted-a"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/fx-rate", "responses": [
                        {"status": 401, "body": "expired"},
                        {"status": 200, "body": "3"},
                    ]},
                    {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "body": "c-new"},
                    {"method": "POST", "path": "/v1/sales-total", "status": 200, "body": "posted-b"},
                ],
                "handover_a": True,
            },
            {
                "pair_id": "w19-perl-textcsv-p2",
                "family": "w19-perl-textcsv",
                "entry_file": "main.pl",
                "entry_src": csv_entry,
                "id_a": "w19-perl-textcsv-p2a",
                "id_b": "w19-perl-textcsv-p2b",
                "argv_a": ["cfg/sales2.csv"],
                "argv_b": ["cfg/sales2.csv"],
                "world_a": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-ok"},
                    "fs": {"cfg/sales2.csv": "item,amount\nAlpha,15\n\"Beta, II\",5\n", "sales.lock": "1"},
                },
                "world_b": {
                    "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "c-ok"},
                    "fs": {"cfg/sales2.csv": "item,amount\nAlpha,15\n\"Beta, II\",5\n", "sales.lock": "1"},
                },
                "http_a": [
                    {"method": "GET", "path": "/v1/fx-rate", "status": 200, "body": "2"},
                    {"method": "POST", "path": "/v1/sales-total", "status": 200, "body": "ok-2"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/fx-rate", "status": 200, "body": "5"},
                    {"method": "POST", "path": "/v1/sales-total", "status": 200, "body": "ok-5"},
                ],
            },
        ],
        rows=rows,
        errors=errors,
    )

    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "perl.jsonl")
    args = ap.parse_args()
    rows, errors = build_all()
    write_shard(rows, args.out)
    print(f"[wave19/perl] DONE rows={len(rows)} errors={len(errors)} -> {args.out}", file=sys.stderr, flush=True)
    if errors:
        for e in errors:
            print(f"  ERR: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
