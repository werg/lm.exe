#!/usr/bin/env python3
"""Wave 33 Ruby Real-OSS Bridge Side-Effect Task Builder (24 train / 6 eval across 6 disjoint MIT/BSD repos).

Train repos (4 x 6 = 24 rows, 12 counterfactual pairs):
  1. mustache/mustache          (MIT)          - Mustache template engine
  2. piotrmurach/strings-case   (MIT)          - Case conversion library
  3. piotrmurach/tty-option     (MIT)          - Declarative CLI option parser
  4. ruby/csv                   (BSD-2-Clause) - RFC 4180 CSV parser & serializer

Eval repos (4 + 2 = 6 rows, 3 counterfactual pairs):
  5. janlelis/paint             (MIT)          - ANSI terminal color/styling engine
  6. TwP/inifile                (MIT)          - INI configuration parser & writer
"""

from __future__ import annotations

from typing import Any

from wave33_common import (
    build_and_export_bridge_task,
    collect_repo_tree,
    read_repo_files,
    verify_pair_divergence,
)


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
# 1. mustache/mustache (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_mustache() -> list[dict[str, Any]]:
    repo = "mustache/mustache"
    vendor_files, meta, oss_files = collect_repo_tree("ruby", repo, "lib", dest_prefix="lib/", suffix=".rb")
    rows: list[dict[str, Any]] = []

    # Pair 1: CLI + HTTP GET (with retry) + Mustache.render + FS write/overwrite + HTTP POST + unlink
    main_cli1 = r'''require "fileutils"
require "json"
require "net/http"
require "uri"
require "mustache"

base = ENV.fetch("API_BASE_URL")
max_tries = Integer(ENV.fetch("MAX_RETRIES", "2"))
channel = ARGV[0] || "release"

tpl = File.read("templates/notice.mustache")
r1 = nil
tries = 0
max_tries.times do
  tries += 1
  r1 = Net::HTTP.get_response(URI("#{base}/v1/notice-ctx?channel=#{channel}"))
  break unless r1.code == "503" || r1.code == "429"
end
unless r1.code == "200"
  File.delete("locks/tpl.lock") if File.exist?("locks/tpl.lock")
  puts "MUSTACHE_ERR code=#{r1.code} tries=#{tries}"
  exit 1
end

ctx = JSON.parse(r1.body)
rendered = Mustache.render(tpl, ctx)
FileUtils.mkdir_p("out")
File.write("out/rendered.txt", rendered)
check = File.read("out/rendered.txt")
final_body = "#{check.strip}\n--channel=#{channel}\n"
File.write("out/rendered.txt", final_body)
r2 = Net::HTTP.post(URI("#{base}/v1/publish"), final_body, "Content-Type" => "text/plain")
File.delete("locks/tpl.lock")
puts "MUSTACHE_OK channel=#{channel} bytes=#{final_body.bytesize} tries=#{tries} ack=#{r2.body.strip}"
'''
    files1 = {**vendor_files, "main.rb": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3", "UNUSED_FLAG": "0"},
        "fs": {
            "templates/notice.mustache": "Project {{name}}:{{#urgent}} [URGENT]{{/urgent}} {{#items}}{{id}}={{val}};{{/items}}\n",
            "locks/tpl.lock": "held\n",
            "keep/readme.txt": "stay\n",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-mustache-cli-a",
            "family": "w33-rb-mustache-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["prod"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/notice-ctx", "query": {"channel": "prod"},
                 "responses": [
                     {"status": 503, "body": "retry"},
                     {"status": 200, "body": '{"name":"Orion","urgent":true,"items":[{"id":"a","val":1},{"id":"b","val":2}]}'},
                 ]},
                {"method": "POST", "path": "/v1/publish", "status": 200, "body": "pub-prod"},
            ],
        },
        {
            "id": "w33-rb-mustache-cli-b",
            "family": "w33-rb-mustache-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["canary"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/notice-ctx", "query": {"channel": "canary"},
                 "status": 200,
                 "body": '{"name":"Vega","urgent":false,"items":[{"id":"x","val":9}]}'},
                {"method": "POST", "path": "/v1/publish", "status": 200, "body": "pub-canary"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-mustache-cli",
        features=["cli", "http-retry", "fs-overwrite", "fs-unlink"],
    ))

    # Pair 2: CLI Mustache HTML escaping vs raw triple-braces + stdin JSON
    main_cli2 = r'''require "fileutils"
require "json"
require "mustache"

mode = ENV.fetch("ESCAPE_MODE", "escaped")
data = JSON.parse($stdin.read)
tpl = mode == "raw" ? File.read("tpl/raw.mustache") : File.read("tpl/safe.mustache")
out = Mustache.render(tpl, data)
FileUtils.mkdir_p("out")
File.write("out/doc.html", out)
File.delete("tmp/job.lock")
puts "TPL_DONE mode=#{mode} bytes=#{out.bytesize}"
'''
    files2 = {**vendor_files, "main.rb": main_cli2}
    iw2 = {
        "env": {"ESCAPE_MODE": "escaped"},
        "fs": {
            "tpl/safe.mustache": "<p>{{title}}</p>{{^empty}}<ul>{{#tags}}<li>{{.}}</li>{{/tags}}</ul>{{/empty}}\n",
            "tpl/raw.mustache": "<p>{{{title}}}</p>{{^empty}}<ul>{{#tags}}<li>{{{.}}}</li>{{/tags}}</ul>{{/empty}}\n",
            "tmp/job.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-mustache-esc-a",
            "family": "w33-rb-mustache-esc",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": '{"title":"A & <B>","empty":false,"tags":["v1","x>y"]}',
            "initialWorld": iw2,
        },
        {
            "id": "w33-rb-mustache-esc-b",
            "family": "w33-rb-mustache-esc",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": '{"title":"A & <B>","empty":false,"tags":["v1","x>y"]}',
            "initialWorld": {**iw2, "env": {"ESCAPE_MODE": "raw"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-mustache-esc",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode with stateful FS + structured return
    main_fn = r'''require "fileutils"
require "mustache"

module ReportGen
  def self.build(tpl_path, out_path, ctx)
    tpl = File.read(tpl_path)
    prefix = ENV.fetch("BANNER_PREFIX", "")
    rendered = prefix + Mustache.render(tpl, ctx)
    FileUtils.mkdir_p(File.dirname(out_path))
    File.write(out_path, rendered)
    { "output" => rendered, "length" => rendered.length }
  end
end
'''
    files3 = {**vendor_files, "main.rb": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-mustache-fn-a",
            "family": "w33-rb-mustache-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "ReportGen.build",
            "files": files3,
            "args": ["tpl/card.mustache", "out/card.txt", {"user": "Ada", "admin": True}],
            "initialWorld": {
                "env": {"BANNER_PREFIX": "[LIVE] "},
                "fs": {"tpl/card.mustache": "Hi {{user}}{{#admin}} (admin){{/admin}}!"},
            },
        },
        {
            "id": "w33-rb-mustache-fn-b",
            "family": "w33-rb-mustache-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "ReportGen.build",
            "files": files3,
            "args": ["tpl/card.mustache", "out/card.txt", {"user": "Bob", "admin": False}],
            "initialWorld": {
                "env": {"BANNER_PREFIX": "[TEST] "},
                "fs": {"tpl/card.mustache": "Hi {{user}}{{#admin}} (admin){{/admin}}!"},
            },
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-mustache-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. piotrmurach/strings-case (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_strings_case() -> list[dict[str, Any]]:
    repo = "piotrmurach/strings-case"
    vendor_files, meta, oss_files = collect_repo_tree("ruby", repo, "lib", dest_prefix="lib/", suffix=".rb")
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''require "fileutils"
require "net/http"
require "uri"
require "strings/case"

base = ENV.fetch("API_BASE_URL")
style = ARGV[0] || "snake"
items = File.read("data/names.txt").lines.map(&:strip).reject(&:empty?)
r1 = Net::HTTP.get_response(URI("#{base}/v1/extra?style=#{style}"))
items << r1.body.strip unless r1.body.strip.empty?

converted = items.map do |name|
  case style
  when "camel" then Strings::Case.camelcase(name)
  when "pascal" then Strings::Case.pascalcase(name)
  when "kebab" then Strings::Case.kebabcase(name)
  when "const" then Strings::Case.constcase(name)
  else Strings::Case.snakecase(name)
  end
end

FileUtils.mkdir_p("out")
payload = converted.join("\n") + "\n"
File.write("out/converted.txt", payload)
r2 = Net::HTTP.post(URI("#{base}/v1/ack"), payload, "Content-Type" => "text/plain")
File.delete("locks/case.lock")
puts "CASE_OK style=#{style} count=#{converted.length} first=#{converted.first} ack=#{r2.body.strip}"
'''
    files1 = {**vendor_files, "main.rb": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/names.txt": "httpRequestId\nuser_profile_name\n", "locks/case.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-strcase-cli-a",
            "family": "w33-rb-strcase-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["kebab"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/extra", "query": {"style": "kebab"}, "status": 200, "body": "MaxRetryLimit"},
                {"method": "POST", "path": "/v1/ack", "status": 200, "body": "ok-kebab"},
            ],
        },
        {
            "id": "w33-rb-strcase-cli-b",
            "family": "w33-rb-strcase-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["const"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/extra", "query": {"style": "const"}, "status": 200, "body": "MaxRetryLimit"},
                {"method": "POST", "path": "/v1/ack", "status": 200, "body": "ok-const"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-strcase-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI acronym-aware pascalcase conversion from stdin
    main_cli2 = r'''require "fileutils"
require "strings/case"

acronyms = ENV.fetch("ACRONYMS", "").split(",").reject(&:empty?)
sc = Strings::Case.new(acronyms: acronyms)
lines = $stdin.read.lines.map(&:strip).reject(&:empty?)
out = lines.map { |l| "#{sc.pascalcase(l)}=>#{sc.constcase(l)}" }
FileUtils.mkdir_p("out")
File.write("out/headers.txt", out.join("\n") + "\n")
File.delete("tmp/in.flag")
puts "ACRONYM_OK count=#{out.length} first=#{out.first}"
'''
    files2 = {**vendor_files, "main.rb": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-strcase-acro-a",
            "family": "w33-rb-strcase-acro",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": "api_url\nhtml_parser\n",
            "initialWorld": {"env": {"ACRONYMS": "API,URL,HTML"}, "fs": {"tmp/in.flag": "1"}},
        },
        {
            "id": "w33-rb-strcase-acro-b",
            "family": "w33-rb-strcase-acro",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": "api_url\nhtml_parser\n",
            "initialWorld": {"env": {"ACRONYMS": ""}, "fs": {"tmp/in.flag": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-strcase-acro",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode with stateful FS + structured return / error throw
    main_fn = r'''require "fileutils"
require "strings/case"

def normalize_keys(in_path, out_path, style)
  raise ArgumentError, "bad style: #{style}" unless %w[snake camel path].include?(style)
  keys = File.read(in_path).lines.map(&:strip).reject(&:empty?)
  mapped = keys.map do |k|
    case style
    when "snake" then Strings::Case.snakecase(k)
    when "camel" then Strings::Case.camelcase(k)
    else Strings::Case.pathcase(k)
    end
  end
  FileUtils.mkdir_p(File.dirname(out_path))
  File.write(out_path, mapped.join("\n") + "\n")
  { "style" => style, "keys" => mapped }
end
'''
    files3 = {**vendor_files, "main.rb": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-strcase-fn-a",
            "family": "w33-rb-strcase-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "normalize_keys",
            "files": files3,
            "args": ["in/k.txt", "out/k.txt", "path"],
            "initialWorld": {"fs": {"in/k.txt": "OrderLineItem\nBillingAddress\n"}},
        },
        {
            "id": "w33-rb-strcase-fn-b",
            "family": "w33-rb-strcase-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "normalize_keys",
            "files": files3,
            "args": ["in/k.txt", "out/k.txt", "camel"],
            "initialWorld": {"fs": {"in/k.txt": "OrderLineItem\nBillingAddress\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-strcase-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. piotrmurach/tty-option (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_tty_option() -> list[dict[str, Any]]:
    repo = "piotrmurach/tty-option"
    vendor_files, meta, oss_files = collect_repo_tree("ruby", repo, "lib", dest_prefix="lib/", suffix=".rb")
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''require "fileutils"
require "json"
require "net/http"
require "uri"
require "tty/option"

class DeployCmd
  include TTY::Option

  option :env do
    short "-e"
    long "--env NAME"
    default "dev"
    permit %w[dev staging prod]
  end

  option :replicas do
    short "-r"
    long "--replicas NUM"
    convert :int
    default 1
  end

  flag :dry_run do
    short "-d"
    long "--dry-run"
    default false
  end

  argument :service do
    required
  end
end

cmd = DeployCmd.new
cmd.parse(ARGV)
base = ENV.fetch("API_BASE_URL")
if cmd.params.errors.any?
  FileUtils.mkdir_p("out")
  File.write("out/errors.txt", cmd.params.errors.summary + "\n")
  File.delete("locks/deploy.lock")
  puts "OPT_ERR count=#{cmd.params.errors.size}"
  exit 2
end

cfg = File.read("config/cluster.txt").strip
svc = cmd.params[:service]
env_name = cmd.params[:env]
reps = cmd.params[:replicas]
dry = cmd.params[:dry_run]
r1 = Net::HTTP.get_response(URI("#{base}/v1/quota?env=#{env_name}"))
quota = Integer(r1.body.strip)
allowed = reps <= quota

summary = JSON.generate({
  "cluster" => cfg, "service" => svc, "env" => env_name,
  "replicas" => reps, "quota" => quota, "allowed" => allowed, "dry_run" => dry,
})
FileUtils.mkdir_p("out")
File.write("out/plan.json", summary + "\n")
r2 = Net::HTTP.post(URI("#{base}/v1/deploy-plan"), summary, "Content-Type" => "application/json")
File.delete("locks/deploy.lock")
puts "OPT_OK svc=#{svc} env=#{env_name} allowed=#{allowed} ack=#{r2.body.strip}"
'''
    files1 = {**vendor_files, "main.rb": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"config/cluster.txt": "eu-west-1\n", "locks/deploy.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-ttyopt-deploy-a",
            "family": "w33-rb-ttyopt-deploy",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["-e", "prod", "-r", "3", "--dry-run", "payments"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/quota", "query": {"env": "prod"}, "status": 200, "body": "5"},
                {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "accepted"},
            ],
        },
        {
            "id": "w33-rb-ttyopt-deploy-b",
            "family": "w33-rb-ttyopt-deploy",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["-e", "staging", "-r", "8", "payments"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/quota", "query": {"env": "staging"}, "status": 200, "body": "4"},
                {"method": "POST", "path": "/v1/deploy-plan", "status": 200, "body": "over-quota"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-ttyopt-deploy",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI option parsing with environment variables + validation error branch
    main_cli2 = r'''require "fileutils"
require "tty/option"

class WorkerCmd
  include TTY::Option

  environment :workers do
    convert :int
    default 2
  end

  option :mode do
    short "-m"
    long "--mode MODE"
    permit %w[fast safe]
    default "safe"
  end

  option :tags do
    short "-t"
    long "--tags TAGS"
    convert :list
    default []
  end
end

cmd = WorkerCmd.new
cmd.parse(ARGV, ENV)
FileUtils.mkdir_p("out")
if cmd.params.errors.any?
  File.write("out/status.txt", "INVALID\n")
  File.delete("tmp/run.lock")
  puts "WORKER_INVALID errors=#{cmd.params.errors.size}"
  exit 1
end
line = "mode=#{cmd.params[:mode]} workers=#{cmd.params[:workers]} tags=#{cmd.params[:tags].join('|')}\n"
File.write("out/status.txt", line)
File.delete("tmp/run.lock")
puts "WORKER_OK #{line.strip}"
'''
    files2 = {**vendor_files, "main.rb": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-ttyopt-env-a",
            "family": "w33-rb-ttyopt-env",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": ["-m", "fast", "-t", "gpu,batch"],
            "stdin": "",
            "initialWorld": {"env": {"WORKERS": "6"}, "fs": {"tmp/run.lock": "1"}},
        },
        {
            "id": "w33-rb-ttyopt-env-b",
            "family": "w33-rb-ttyopt-env",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": ["-m", "turbo", "-t", "cpu"],
            "stdin": "",
            "initialWorld": {"env": {"WORKERS": "2"}, "fs": {"tmp/run.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-ttyopt-env",
        features=["cli", "exit-code-branch", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''require "fileutils"
require "tty/option"

class FilterCmd
  include TTY::Option
  option :limit do
    short "-n"
    long "--limit NUM"
    convert :int
    default 2
  end
  flag :reverse do
    short "-r"
    default false
  end
end

def run_filter(in_path, out_path, cli_args)
  cmd = FilterCmd.new
  cmd.parse(cli_args)
  lines = File.read(in_path).lines.map(&:strip).reject(&:empty?)
  lines = lines.reverse if cmd.params[:reverse]
  picked = lines.first(cmd.params[:limit])
  FileUtils.mkdir_p(File.dirname(out_path))
  File.write(out_path, picked.join("\n") + "\n")
  { "picked" => picked, "reverse" => cmd.params[:reverse] }
end
'''
    files3 = {**vendor_files, "main.rb": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-ttyopt-fn-a",
            "family": "w33-rb-ttyopt-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "run_filter",
            "files": files3,
            "args": ["in/items.txt", "out/picked.txt", ["-n", "2"]],
            "initialWorld": {"fs": {"in/items.txt": "alpha\nbeta\ngamma\ndelta\n"}},
        },
        {
            "id": "w33-rb-ttyopt-fn-b",
            "family": "w33-rb-ttyopt-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "run_filter",
            "files": files3,
            "args": ["in/items.txt", "out/picked.txt", ["-n", "3", "-r"]],
            "initialWorld": {"fs": {"in/items.txt": "alpha\nbeta\ngamma\ndelta\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-ttyopt-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. ruby/csv (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_ruby_csv() -> list[dict[str, Any]]:
    repo = "ruby/csv"
    vendor_files, meta, oss_files = collect_repo_tree("ruby", repo, "lib", dest_prefix="lib/", suffix=".rb")
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''require "fileutils"
require "net/http"
require "uri"
require_relative "lib/csv"

base = ENV.fetch("API_BASE_URL")
min_amt = Integer(ENV.fetch("MIN_AMOUNT", "0"))
region = ARGV[0] || "us"

table = CSV.parse(File.read("data/orders.csv"), headers: true)
r1 = Net::HTTP.get_response(URI("#{base}/v1/tax?region=#{region}"))
tax_pct = Integer(r1.body.strip)

kept = []
total_cents = 0
table.each do |row|
  amt = Integer(row["amount"])
  next if amt < min_amt
  gross = amt + (amt * tax_pct / 100)
  total_cents += gross
  kept << [row["id"], row["item"], gross]
end

out_csv = CSV.generate do |csv|
  csv << %w[id item gross]
  kept.each { |r| csv << r }
end
FileUtils.mkdir_p("out")
File.write("out/ledger.csv", out_csv)
r2 = Net::HTTP.post(URI("#{base}/v1/ledger-commit"), "region=#{region}&count=#{kept.length}&total=#{total_cents}", "Content-Type" => "text/plain")
File.delete("locks/csv.lock")
puts "CSV_OK region=#{region} rows=#{kept.length} total=#{total_cents} ack=#{r2.body.strip}"
'''
    files1 = {**vendor_files, "main.rb": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "MIN_AMOUNT": "200"},
        "fs": {
            "data/orders.csv": "id,item,amount\n1,\"widget, small\",150\n2,gadget,300\n3,gizmo,500\n",
            "locks/csv.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-csv-ledger-a",
            "family": "w33-rb-csv-ledger",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["us"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tax", "query": {"region": "us"}, "status": 200, "body": "10"},
                {"method": "POST", "path": "/v1/ledger-commit", "status": 200, "body": "posted-us"},
            ],
        },
        {
            "id": "w33-rb-csv-ledger-b",
            "family": "w33-rb-csv-ledger",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": ["eu"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "MIN_AMOUNT": "100"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/tax", "query": {"region": "eu"}, "status": 200, "body": "20"},
                {"method": "POST", "path": "/v1/ledger-commit", "status": 200, "body": "posted-eu"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-csv-ledger",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI delimiter conversion (TSV/semicolon -> canonical CSV) from stdin
    main_cli2 = r'''require "fileutils"
require_relative "lib/csv"

col_sep = ENV.fetch("COL_SEP", ";")
rows = CSV.parse($stdin.read, col_sep: col_sep, headers: true)
out_csv = CSV.generate(force_quotes: true) do |csv|
  csv << rows.headers
  rows.each { |r| csv << r.fields.map { |v| v.to_s.strip } }
end
FileUtils.mkdir_p("out")
File.write("out/canonical.csv", out_csv)
File.delete("tmp/raw.flag")
puts "CSV_CONV rows=#{rows.length} cols=#{rows.headers.length}"
'''
    files2 = {**vendor_files, "main.rb": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-csv-conv-a",
            "family": "w33-rb-csv-conv",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": "k;v\na;10\nb;20\n",
            "initialWorld": {"env": {"COL_SEP": ";"}, "fs": {"tmp/raw.flag": "1"}},
        },
        {
            "id": "w33-rb-csv-conv-b",
            "family": "w33-rb-csv-conv",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files2,
            "argv": [],
            "stdin": "k|v|tag\nx|1|ok\ny|2|new\nz|3|end\n",
            "initialWorld": {"env": {"COL_SEP": "|"}, "fs": {"tmp/raw.flag": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-csv-conv",
        features=["cli", "stdin", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''require "fileutils"
require_relative "lib/csv"

def summarize_csv(in_path, out_path, target_status)
  table = CSV.parse(File.read(in_path), headers: true)
  matched = table.select { |r| r["status"] == target_status }
  sum = matched.sum { |r| Integer(r["score"]) }
  out_text = CSV.generate do |csv|
    csv << %w[name score]
    matched.each { |r| csv << [r["name"], r["score"]] }
  end
  FileUtils.mkdir_p(File.dirname(out_path))
  File.write(out_path, out_text)
  { "status" => target_status, "count" => matched.length, "sum" => sum }
end
'''
    files3 = {**vendor_files, "main.rb": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-csv-fn-a",
            "family": "w33-rb-csv-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "summarize_csv",
            "files": files3,
            "args": ["in/scores.csv", "out/filtered.csv", "pass"],
            "initialWorld": {"fs": {"in/scores.csv": "name,status,score\nA,pass,90\nB,fail,40\nC,pass,85\n"}},
        },
        {
            "id": "w33-rb-csv-fn-b",
            "family": "w33-rb-csv-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "summarize_csv",
            "files": files3,
            "args": ["in/scores.csv", "out/filtered.csv", "fail"],
            "initialWorld": {"fs": {"in/scores.csv": "name,status,score\nA,pass,90\nB,fail,40\nC,pass,85\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-rb-csv-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. janlelis/paint (Eval, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_paint() -> list[dict[str, Any]]:
    repo = "janlelis/paint"
    vendor_files, meta, oss_files = read_repo_files(
        "ruby",
        repo,
        {
            "lib/paint.rb": "lib/paint.rb",
            "lib/paint/constants.rb": "lib/paint/constants.rb",
            "lib/paint/rgb_colors.rb": "lib/paint/rgb_colors.rb",
            "lib/paint/util.rb": "lib/paint/util.rb",
            "lib/paint/version.rb": "lib/paint/version.rb",
        },
    )
    rows: list[dict[str, Any]] = []

    main_cli = r'''require "fileutils"
require "net/http"
require "uri"
require "paint"

base = ENV.fetch("API_BASE_URL")
Paint.mode = Integer(ENV.fetch("PAINT_MODE", "256"))
msg = File.read("data/banner.txt").strip
r1 = Net::HTTP.get_response(URI("#{base}/v1/theme"))
color = r1.body.strip.to_sym

styled = Paint[msg, color, :bold]
plain = Paint.unpaint(styled)
FileUtils.mkdir_p("out")
File.write("out/banner.ansi", styled + "\n")
r2 = Net::HTTP.post(URI("#{base}/v1/banner-ack"), "len=#{styled.bytesize}&plain=#{plain}", "Content-Type" => "text/plain")
File.delete("locks/paint.lock")
puts "PAINT_OK mode=#{Paint.mode} color=#{color} styled_len=#{styled.bytesize} plain=#{plain} ack=#{r2.body.strip}"
'''
    files1 = {**vendor_files, "main.rb": main_cli}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "PAINT_MODE": "256"},
        "fs": {"data/banner.txt": "DEPLOY READY\n", "locks/paint.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-rb-paint-cli-a",
            "family": "w33-rb-paint-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/theme", "status": 200, "body": "green"},
                {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ok-ansi"},
            ],
        },
        {
            "id": "w33-rb-paint-cli-b",
            "family": "w33-rb-paint-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "PAINT_MODE": "0"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/theme", "status": 200, "body": "red"},
                {"method": "POST", "path": "/v1/banner-ack", "status": 200, "body": "ok-plain"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-rb-paint-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Function mode
    main_fn = r'''require "fileutils"
require "paint"

def style_log(in_path, out_path, mode_num, color_name)
  Paint.mode = mode_num
  lines = File.read(in_path).lines.map(&:strip).reject(&:empty?)
  rendered = lines.map { |l| Paint[l, color_name.to_sym] }
  FileUtils.mkdir_p(File.dirname(out_path))
  File.write(out_path, rendered.join("\n") + "\n")
  { "mode" => mode_num, "first_bytes" => rendered.first.bytesize, "plain_first" => Paint.unpaint(rendered.first) }
end
'''
    files2 = {**vendor_files, "main.rb": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-rb-paint-fn-a",
            "family": "w33-rb-paint-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "style_log",
            "files": files2,
            "args": ["in/log.txt", "out/log.ansi", 8, "cyan"],
            "initialWorld": {"fs": {"in/log.txt": "step-1\nstep-2\n"}},
        },
        {
            "id": "w33-rb-paint-fn-b",
            "family": "w33-rb-paint-fn",
            "language": "ruby",
            "executionKind": "function",
            "entryFile": "main.rb",
            "entry": "style_log",
            "files": files2,
            "args": ["in/log.txt", "out/log.ansi", 0, "cyan"],
            "initialWorld": {"fs": {"in/log.txt": "step-1\nstep-2\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-rb-paint-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 6. TwP/inifile (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_inifile() -> list[dict[str, Any]]:
    repo = "TwP/inifile"
    vendor_files, meta, oss_files = read_repo_files("ruby", repo, {"lib/inifile.rb": "lib/inifile.rb"})
    main_cli = r'''require "fileutils"
require "net/http"
require "uri"
require "inifile"

base = ENV.fetch("API_BASE_URL")
section = ARGV[0] || "database"
ini = IniFile.load("config/app.ini")
r1 = Net::HTTP.get_response(URI("#{base}/v1/ini-patch?section=#{section}"))
patch = IniFile.new(content: r1.body)
ini.merge!(patch)

FileUtils.mkdir_p("out")
ini.write(filename: "out/merged.ini")
r2 = Net::HTTP.post(URI("#{base}/v1/ini-ack"), ini[section].sort.map { |k, v| "#{k}=#{v}" }.join(";"), "Content-Type" => "text/plain")
File.delete("locks/ini.lock")
puts "INI_OK section=#{section} keys=#{ini[section].size} ack=#{r2.body.strip}"
'''
    files = {**vendor_files, "main.rb": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {
            "config/app.ini": "[database]\nhost = 127.0.0.1\nport = 5432\n\n[cache]\nttl = 60\n",
            "locks/ini.lock": "1",
        },
    }
    return _export_pair(
        {
            "id": "w33-rb-inifile-cli-a",
            "family": "w33-rb-inifile-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files,
            "argv": ["database"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ini-patch", "query": {"section": "database"}, "status": 200,
                 "body": "[database]\nhost = db.prod.local\npool = 16\n"},
                {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ok-db"},
            ],
        },
        {
            "id": "w33-rb-inifile-cli-b",
            "family": "w33-rb-inifile-cli",
            "language": "ruby",
            "executionKind": "cli",
            "entryFile": "main.rb",
            "files": files,
            "argv": ["cache"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/ini-patch", "query": {"section": "cache"}, "status": 200,
                 "body": "[cache]\nttl = 300\neviction = lru\n"},
                {"method": "POST", "path": "/v1/ini-ack", "status": 200, "body": "ok-cache"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-rb-inifile-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_ruby_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_mustache())
    train.extend(_build_strings_case())
    train.extend(_build_tty_option())
    train.extend(_build_ruby_csv())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_paint())
    ev.extend(_build_inifile())
    return train, ev
