"""60 Real-OSS Multi-File Ruby Task Specs for Wave 30B.

Layout:
  - 5 Eval repos  (10 eval rows: 5 Track A exec-stateful + 5 Track B bugfix-test)
  - 13 Train repos (50 train rows: 25 Track A exec-stateful + 25 Track B bugfix-test)
  Total: 60 Ruby tasks across 18 strictly disjoint real OSS repositories.
"""

from __future__ import annotations

from typing import Any

EXEC = "wave30b_exec_json"
BUGFIX = "wave30b_native_bugfix"


def _exec(
    tid: str,
    split: str,
    repo: str,
    oss_files: list[str],
    initial_work_files: dict[str, str],
    driver_source: str,
    watched_final_files: list[str],
    return_schema_desc: str,
    trace_summary: str,
) -> dict[str, Any]:
    return {
        "id": tid,
        "split": split,
        "language": "ruby",
        "kind": EXEC,
        "oss_repo": repo,
        "oss_files": oss_files,
        "initial_work_files": initial_work_files,
        "driver_path": "driver.rb",
        "driver_source": driver_source,
        "watched_final_files": watched_final_files,
        "return_schema_desc": return_schema_desc,
        "trace_summary": trace_summary,
    }


def _bugfix(
    tid: str,
    split: str,
    repo: str,
    oss_files: list[str],
    target_file: str,
    orig_snippet: str,
    buggy_snippet: str,
    bug_explanation: str,
    test_driver_source: str,
    initial_work_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "id": tid,
        "split": split,
        "language": "ruby",
        "kind": BUGFIX,
        "oss_repo": repo,
        "oss_files": oss_files,
        "target_file": target_file,
        "orig_snippet": orig_snippet,
        "buggy_snippet": buggy_snippet,
        "bug_explanation": bug_explanation,
        "initial_work_files": initial_work_files or {},
        "test_driver_path": "test_driver.rb",
        "test_driver_source": test_driver_source,
    }


# Common file sets per Ruby repo
ERUBI_FILES = ["lib/erubi.rb", "lib/erubi/capture_end.rb"]
TTY_TREE_FILES = [
    "lib/tty/tree/version.rb",
    "lib/tty/tree/node.rb",
    "lib/tty/tree/hash_walker.rb",
    "lib/tty/tree/path_walker.rb",
    "lib/tty/tree/directory_renderer.rb",
    "lib/tty/tree/number_renderer.rb",
    "lib/tty/tree.rb",
]
CONN_POOL_FILES = [
    "lib/connection_pool/version.rb",
    "lib/connection_pool/timed_stack.rb",
    "lib/connection_pool/wrapper.rb",
    "lib/connection_pool/fork.rb",
    "lib/connection_pool.rb",
]
TOML_RB_FILES = [
    "lib/toml-rb/version.rb",
    "lib/toml-rb/errors.rb",
    "lib/toml-rb/string.rb",
    "lib/toml-rb/datetime.rb",
    "lib/toml-rb/keyvalue.rb",
    "lib/toml-rb/inline_table.rb",
    "lib/toml-rb/table.rb",
    "lib/toml-rb/table_array.rb",
    "lib/toml-rb/dumper.rb",
    "lib/toml-rb/parser.rb",
    "lib/toml-rb.rb",
]
DRY_INFLECTOR_FILES = [
    "lib/dry/inflector/version.rb",
    "lib/dry/inflector/acronyms.rb",
    "lib/dry/inflector/rules.rb",
    "lib/dry/inflector/inflections/defaults.rb",
    "lib/dry/inflector/inflections.rb",
    "lib/dry/inflector.rb",
]
DOTENV_FILES = [
    "lib/dotenv/missing_keys.rb",
    "lib/dotenv/substitutions/variable.rb",
    "lib/dotenv/substitutions/command.rb",
    "lib/dotenv/parser.rb",
    "lib/dotenv/environment.rb",
    "lib/dotenv/diff.rb",
]
POWERPACK_FILES = [
    "lib/powerpack/array/butfirst.rb",
    "lib/powerpack/array/butlast.rb",
    "lib/powerpack/enumerable/average.rb",
    "lib/powerpack/enumerable/drop_last.rb",
    "lib/powerpack/enumerable/exactly.rb",
    "lib/powerpack/enumerable/frequencies.rb",
    "lib/powerpack/enumerable/several.rb",
    "lib/powerpack/enumerable/take_last.rb",
    "lib/powerpack/hash/symbolize_keys.rb",
    "lib/powerpack/string/blank.rb",
    "lib/powerpack/string/remove_prefix.rb",
    "lib/powerpack/string/remove_suffix.rb",
    "lib/powerpack/string/squish.rb",
    "lib/powerpack/numeric/neg.rb",
    "lib/powerpack/numeric/pos.rb",
]
EQUATABLE_FILES = ["lib/equatable/version.rb", "lib/equatable.rb"]
TTY_COLOR_FILES = [
    "lib/tty/color/version.rb",
    "lib/tty/color/support.rb",
    "lib/tty/color/mode.rb",
    "lib/tty/color.rb",
]
PROGRESSBAR_FILES = [
    "lib/ruby-progressbar/errors/invalid_progress_error.rb",
    "lib/ruby-progressbar/progress.rb",
    "lib/ruby-progressbar/components/percentage.rb",
    "lib/ruby-progressbar/components/bar.rb",
    "lib/ruby-progressbar/components/title.rb",
    "lib/ruby-progressbar/format/molecule.rb",
    "lib/ruby-progressbar/format/string.rb",
    "lib/ruby-progressbar/format/formatter.rb",
]
CRASS_FILES = [
    "lib/crass/version.rb",
    "lib/crass/scanner.rb",
    "lib/crass/token-scanner.rb",
    "lib/crass/tokenizer.rb",
]
DIFF_LCS_CORE_FILES = [
    "lib/diff/lcs/version.rb",
    "lib/diff/lcs/frozen_value.rb",
    "lib/diff/lcs/change.rb",
    "lib/diff/lcs/internals.rb",
]
DIFF_LCS_BLOCK_FILES = [
    "lib/diff/lcs/version.rb",
    "lib/diff/lcs/frozen_value.rb",
    "lib/diff/lcs/change.rb",
    "lib/diff/lcs/block.rb",
]
JWT_FILES = [
    "lib/jwt/base64.rb",
    "lib/jwt/error.rb",
    "lib/jwt/claims/numeric.rb",
    "lib/jwt/claims/expiration.rb",
    "lib/jwt/claims/issuer.rb",
    "lib/jwt/claims/audience.rb",
    "lib/jwt/claims/subject.rb",
    "lib/jwt/claims/not_before.rb",
    "lib/jwt/claims/required.rb",
    "lib/jwt/claims/jwt_id.rb",
]
DRY_INIT_FILES = [
    "lib/dry/initializer/definition.rb",
    "lib/dry/initializer/builders/signature.rb",
    "lib/dry/initializer/builders/reader.rb",
    "lib/dry/initializer/builders/attribute.rb",
    "lib/dry/initializer/builders/initializer.rb",
    "lib/dry/initializer/builders.rb",
    "lib/dry/initializer/config.rb",
]
PROTO_HTTP_FILES = [
    "lib/protocol/http/quoted_string.rb",
    "lib/protocol/http/cookie.rb",
    "lib/protocol/http/header/split.rb",
    "lib/protocol/http/header/cache_control.rb",
    "lib/protocol/http/header/etag.rb",
]
RACK_FILES = [
    "lib/rack/constants.rb",
    "lib/rack/headers.rb",
    "lib/rack/etag.rb",
]
HASHIE_FILES = [
    "lib/hashie/extensions/stringify_keys.rb",
    "lib/hashie/extensions/pretty_inspect.rb",
    "lib/hashie/hash.rb",
    "lib/hashie/clash.rb",
    "lib/hashie/extensions/coercion.rb",
]
LOGGER_FILES = [
    "lib/logger/version.rb",
    "lib/logger/errors.rb",
    "lib/logger/severity.rb",
    "lib/logger/formatter.rb",
    "lib/logger/period.rb",
    "lib/logger/log_device.rb",
]


def get_ruby_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # =========================================================================
    # EVAL REPOS (5 repos -> 5 exec + 5 bugfix = 10 eval Ruby rows)
    # =========================================================================

    # 1. jeremyevans/erubi (EVAL)
    specs.append(_exec(
        "w30b-ruby-exec-eval-001", "eval", "jeremyevans/erubi", ERUBI_FILES,
        {"work/template.erb": "<ul>\n<% items.each do |it| -%>\n  <li><%= it[:name] %>: <%== it[:badge] %></li>\n<% end -%>\n</ul>\n"},
        """require 'erubi'
require 'erubi/capture_end'

def run_task(work_dir)
  tpl = File.read(File.join(work_dir, 'template.erb'))
  items = [
    { name: 'A&B', badge: '<b>1</b>' },
    { name: '<script>', badge: '<i>2</i>' }
  ]
  eng = Erubi::Engine.new(tpl, escape: true)
  rendered = eval(eng.src)
  File.write(File.join(work_dir, 'rendered.html'), rendered)
  puts "lines=#{rendered.lines.size}"
  { "escaped_amp" => rendered.include?('&amp;'), "raw_bold" => rendered.include?('<b>1</b>'), "bytes" => rendered.bytesize }
end
""",
        ["work/rendered.html"],
        "object with keys `escaped_amp` (boolean), `raw_bold` (boolean), `bytes` (integer)",
        "Compiles work/template.erb with Erubi::Engine(escape: true), evaluates <%= (escaped) vs <%== (raw), writes work/rendered.html.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-eval-001", "eval", "jeremyevans/erubi", ERUBI_FILES,
        "lib/erubi.rb",
        """    def add_expression(indicator, code)
      if ((indicator == '=') ^ @escape)
        add_expression_result(code)
      else
        add_expression_result_escaped(code)
      end
    end""",
        """    def add_expression(indicator, code)
      if ((indicator == '==') ^ @escape)
        add_expression_result(code)
      else
        add_expression_result_escaped(code)
      end
    end""",
        "In Erubi::Engine#add_expression, indicator comparison was mutated from '==' to '=' polarity (comparing against '==' instead of '='), inverting HTML escaping for <%= and <%==.",
        """require 'erubi'

val = '<b>&"</b>'
out_esc = eval(Erubi::Engine.new('<%= val %>', escape: true).src)
out_raw = eval(Erubi::Engine.new('<%== val %>', escape: true).src)
out_default = eval(Erubi::Engine.new('<%= val %>', escape: false).src)

raise "expected escaped HTML, got #{out_esc.inspect}" unless out_esc == '&lt;b&gt;&amp;&quot;&lt;/b&gt;'
raise "expected raw HTML for <%==, got #{out_raw.inspect}" unless out_raw == val
raise "expected unescaped when escape:false, got #{out_default.inspect}" unless out_default == val
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-eval-001"
""",
    ))

    # 2. piotrmurach/tty-tree (EVAL)
    specs.append(_exec(
        "w30b-ruby-exec-eval-002", "eval", "piotrmurach/tty-tree", TTY_TREE_FILES,
        {"work/spec.json": '{"app": ["main.rb", {"lib": ["a.rb", "b.rb"]}, "README.md"]}\n'},
        """require 'json'
require 'tty/tree'

def run_task(work_dir)
  spec = JSON.parse(File.read(File.join(work_dir, 'spec.json')))
  walker = TTY::Tree::HashWalker.new
  walker.traverse(spec)
  tree = TTY::Tree.new(spec)
  rendered = tree.render
  File.write(File.join(work_dir, 'tree.txt'), rendered)
  puts "nodes=#{tree.nodes.size}"
  { "dirs" => walker.dirs_count, "files" => walker.files_count, "lines" => rendered.lines.size }
end
""",
        ["work/tree.txt"],
        "object with keys `dirs` (integer), `files` (integer), `lines` (integer)",
        "Parses work/spec.json, traverses with TTY::Tree HashWalker, writes directory tree rendering to work/tree.txt.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-eval-002", "eval", "piotrmurach/tty-tree", TTY_TREE_FILES,
        "lib/tty/tree/hash_walker.rb",
        """        when Hash
          return if @level != -1 && level + 1 > @level""",
        """        when Hash
          return if @level != -1 && level + 1 >= @level""",
        "In TTY::Tree::HashWalker#walk, the level cutoff used `>=` instead of `>`, prematurely pruning hashes at exact `@level`.",
        """require 'tty/tree'

data = { 'root' => ['a.txt', { 'sub' => ['b.txt'] }] }
t1 = TTY::Tree.new(data, level: 2)
names = t1.nodes.map { |n| n.name.to_s }
raise "expected sub at level 2, got #{names.inspect}" unless names.include?('sub') && names.include?('b.txt')
t0 = TTY::Tree.new(data, level: 1)
names0 = t0.nodes.map { |n| n.name.to_s }
raise "did not expect sub at level 1, got #{names0.inspect}" if names0.include?('sub')
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-eval-002"
""",
    ))

    # 3. mperham/connection_pool (EVAL)
    specs.append(_exec(
        "w30b-ruby-exec-eval-003", "eval", "mperham/connection_pool", CONN_POOL_FILES,
        {"work/jobs.txt": "alpha\nbeta\ngamma\n"},
        """require 'connection_pool'

def run_task(work_dir)
  counter = 0
  pool = ConnectionPool.new(size: 2, timeout: 1) { counter += 1; "conn-#{counter}" }
  jobs = File.readlines(File.join(work_dir, 'jobs.txt'), chomp: true)
  log = []
  jobs.each do |job|
    pool.with do |c|
      log << "#{c}:#{job}"
    end
  end
  closed = []
  pool.shutdown { |c| closed << c }
  File.write(File.join(work_dir, 'pool.log'), log.join("\\n") + "\\n")
  puts "created=#{counter} closed=#{closed.size}"
  { "created" => counter, "closed" => closed, "size" => pool.size, "available" => pool.available }
end
""",
        ["work/pool.log"],
        "object with keys `created` (integer), `closed` (array of strings), `size` (integer), `available` (integer)",
        "Checks out connections sequentially from ConnectionPool(size: 2), reuses conn-1, shuts down pool, writes work/pool.log.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-eval-003", "eval", "mperham/connection_pool", CONN_POOL_FILES,
        "lib/connection_pool/timed_stack.rb",
        """      if @shutdown_block
        @created -= 1 unless @created == 0
        @shutdown_block.call(obj)""",
        """      if @shutdown_block
        @created += 1 unless @created == 0
        @shutdown_block.call(obj)""",
        "In ConnectionPool::TimedStack#push, returning a checked-out connection during shutdown incremented `@created` instead of decrementing it.",
        """require 'connection_pool'

n = 0
stack = ConnectionPool::TimedStack.new(size: 2) { n += 1; "c#{n}" }
c1 = stack.pop
c2 = stack.pop
closed = []
stack.shutdown { |c| closed << c }
stack.push(c1)
stack.push(c2)
raise "expected 2 closed connections, got #{closed.inspect}" unless closed == ['c1', 'c2']
raise "expected empty stack (available == 2), got available=#{stack.max - stack.instance_variable_get(:@created)}" unless stack.instance_variable_get(:@created) == 0
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-eval-003"
""",
    ))

    # 4. emancu/toml-rb (EVAL)
    specs.append(_exec(
        "w30b-ruby-exec-eval-004", "eval", "emancu/toml-rb", TOML_RB_FILES,
        {"work/config.toml": 'title = "demo"\n[server]\nhost = "127.0.0.1"\nports = [8080, 8443]\nenabled = true\n'},
        """require 'toml-rb'

def run_task(work_dir)
  cfg = TomlRB.load_file(File.join(work_dir, 'config.toml'))
  cfg['server']['ports'] << 9000
  cfg['server']['workers'] = 4
  dumped = TomlRB.dump(cfg)
  File.write(File.join(work_dir, 'updated.toml'), dumped)
  reparsed = TomlRB.parse(dumped)
  puts "title=#{reparsed['title']} ports=#{reparsed['server']['ports'].size}"
  { "host" => reparsed['server']['host'], "ports" => reparsed['server']['ports'], "workers" => reparsed['server']['workers'], "enabled" => reparsed['server']['enabled'] }
end
""",
        ["work/updated.toml"],
        "object with keys `host` (string), `ports` (array of integers), `workers` (integer), `enabled` (boolean)",
        "Loads work/config.toml via TomlRB.load_file, mutates server table, dumps with TomlRB.dump to work/updated.toml, reparses.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-eval-004", "eval", "emancu/toml-rb", TOML_RB_FILES,
        "lib/toml-rb/dumper.rb",
        """    def print_prefix(prefix, extra_brackets = false)
      new_prefix = prefix.join(".")
      new_prefix = "[" + new_prefix + "]" if extra_brackets

      @toml_str << "[" + new_prefix + "]\\n"
    end""",
        """    def print_prefix(prefix, extra_brackets = false)
      new_prefix = prefix.join("/")
      new_prefix = "[" + new_prefix + "]" if extra_brackets

      @toml_str << "[" + new_prefix + "]\\n"
    end""",
        "In TomlRB::Dumper#print_prefix, nested table prefixes were joined with '/' instead of '.', producing invalid dotted TOML table headers.",
        """require 'toml-rb'

src = { 'a' => { 'b' => { 'val' => 7 } }, 'items' => [{ 'id' => 1 }, { 'id' => 2 }] }
dumped = TomlRB.dump(src)
raise "missing [a.b] header in:\\n#{dumped}" unless dumped.include?('[a.b]')
parsed = TomlRB.parse(dumped)
raise "roundtrip mismatch: #{parsed.inspect}" unless parsed == src
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-eval-004"
""",
    ))

    # 5. dry-rb/dry-inflector (EVAL)
    specs.append(_exec(
        "w30b-ruby-exec-eval-005", "eval", "dry-rb/dry-inflector", DRY_INFLECTOR_FILES,
        {"work/models.txt": "blog_posts\nadmin/http_requests\npeople\n"},
        """require 'dry/inflector'

def run_task(work_dir)
  inflector = Dry::Inflector.new do |inf|
    inf.acronym('HTTP')
  end
  rows = File.readlines(File.join(work_dir, 'models.txt'), chomp: true)
  out = rows.map do |r|
    cls = inflector.classify(r)
    fk = inflector.foreign_key(cls)
    "#{r} -> #{cls} (#{fk})"
  end
  File.write(File.join(work_dir, 'mapping.txt'), out.join("\\n") + "\\n")
  puts "mapped=#{out.size}"
  { "classified" => rows.map { |r| inflector.classify(r) }, "ordinals" => [1, 2, 3, 11, 22].map { |n| inflector.ordinalize(n) } }
end
""",
        ["work/mapping.txt"],
        "object with keys `classified` (array of strings) and `ordinals` (array of strings)",
        "Configures Dry::Inflector with acronym HTTP, classifies and creates foreign keys for models in work/models.txt, writes work/mapping.txt.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-eval-005", "eval", "dry-rb/dry-inflector", DRY_INFLECTOR_FILES,
        "lib/dry/inflector.rb",
        """    def foreign_key(input)
      "#{underscore(demodulize(input))}_id"
    end""",
        """    def foreign_key(input)
      "#{underscore(input)}_id"
    end""",
        "In Dry::Inflector#foreign_key, `demodulize` was omitted so namespaced class names kept module path prefixes.",
        """require 'dry/inflector'

inf = Dry::Inflector.new
raise "expected message_id, got #{inf.foreign_key('Message').inspect}" unless inf.foreign_key('Message') == 'message_id'
raise "expected user_id, got #{inf.foreign_key('Admin::User').inspect}" unless inf.foreign_key('Admin::User') == 'user_id'
raise "expected order_item_id, got #{inf.foreign_key('Shop::Billing::OrderItem').inspect}" unless inf.foreign_key('Shop::Billing::OrderItem') == 'order_item_id'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-eval-005"
""",
    ))

    # =========================================================================
    # TRAIN REPOS (13 repos -> 25 exec + 25 bugfix = 50 train Ruby rows)
    # =========================================================================

    # 1. bkeepers/dotenv (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-001", "train", "bkeepers/dotenv", DOTENV_FILES,
        {"work/.env": "HOST=localhost\nPORT=5432\nURL=\"postgres://${HOST}:${PORT}/app\"\nRAW='${HOST}'\n"},
        """require 'dotenv/missing_keys'
require 'dotenv/substitutions/variable'
require 'dotenv/substitutions/command'
require 'dotenv/parser'
require 'dotenv/environment'

def run_task(work_dir)
  env = Dotenv::Environment.new(File.join(work_dir, '.env'))
  lines = env.keys.sort.map { |k| "#{k}=#{env[k]}" }
  File.write(File.join(work_dir, 'parsed.txt'), lines.join("\\n") + "\\n")
  puts "keys=#{env.size}"
  { "url" => env["URL"], "raw" => env["RAW"], "port" => env["PORT"] }
end
""",
        ["work/parsed.txt"],
        "object with keys `url` (string), `raw` (string), `port` (string)",
        "Parses work/.env with Dotenv::Environment, expands ${HOST}/${PORT} in double quotes while keeping single-quoted RAW literal.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-002", "train", "bkeepers/dotenv", DOTENV_FILES,
        {"work/before.env": "A=1\nB=old\nC=keep\n", "work/after.env": "A=1\nB=new\nD=added\n"},
        """require 'dotenv/missing_keys'
require 'dotenv/substitutions/variable'
require 'dotenv/substitutions/command'
require 'dotenv/parser'
require 'dotenv/environment'
require 'dotenv/diff'

def run_task(work_dir)
  before = Dotenv::Environment.new(File.join(work_dir, 'before.env'))
  after = Dotenv::Environment.new(File.join(work_dir, 'after.env'))
  diff = Dotenv::Diff.new(a: before, b: after)
  summary = "added=#{diff.added.keys.sort.join(',')} removed=#{diff.removed.keys.sort.join(',')} changed=#{diff.changed.keys.sort.join(',')}\\n"
  File.write(File.join(work_dir, 'diff.txt'), summary)
  puts summary.strip
  { "added" => diff.added, "removed" => diff.removed, "changed" => diff.changed, "any" => diff.any? }
end
""",
        ["work/diff.txt"],
        "object with keys `added` (object), `removed` (object), `changed` (object mapping key to [old, new]), `any` (boolean)",
        "Computes Dotenv::Diff between before.env and after.env, writing summary to work/diff.txt.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-001", "train", "bkeepers/dotenv", DOTENV_FILES,
        "lib/dotenv/parser.rb",
        """      # Unescape characters and performs substitutions unless value is single quoted
      if maybe_quote != "'"
        value = unescape_characters(value)
        self.class.substitutions.each { |proc| value = proc.call(value, @hash) }
      end""",
        """      # Unescape characters and performs substitutions unless value is single quoted
      if maybe_quote != '"'
        value = unescape_characters(value)
        self.class.substitutions.each { |proc| value = proc.call(value, @hash) }
      end""",
        "In Dotenv::Parser#parse_value, the quote guard checked `!= '\"'` instead of `!= \"'\"`, disabling variable substitution on double-quoted values and mistakenly running it on single-quoted values.",
        """require 'dotenv/substitutions/variable'
require 'dotenv/parser'

h = Dotenv::Parser.call("HOST=api.local\\nURL=\\"https://${HOST}/v1\\"\\nLIT='${HOST}'\\n")
raise "expected expanded URL, got #{h['URL'].inspect}" unless h['URL'] == 'https://api.local/v1'
raise "expected literal single-quoted value, got #{h['LIT'].inspect}" unless h['LIT'] == '${HOST}'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-001"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-002", "train", "bkeepers/dotenv", DOTENV_FILES,
        "lib/dotenv/diff.rb",
        """    def removed
      a.slice(*(a.keys - b.keys))
    end""",
        """    def removed
      b.slice(*(a.keys - b.keys))
    end""",
        "In Dotenv::Diff#removed, slicing `b` instead of `a` returned an empty hash since removed keys only exist in `a`.",
        """require 'dotenv/diff'

d = Dotenv::Diff.new(a: { 'K1' => 'v1', 'K2' => 'v2' }, b: { 'K1' => 'v1', 'K3' => 'v3' })
raise "expected removed K2=>v2, got #{d.removed.inspect}" unless d.removed == { 'K2' => 'v2' }
raise "expected added K3=>v3, got #{d.added.inspect}" unless d.added == { 'K3' => 'v3' }
raise "expected env with K2=>nil, got #{d.env.inspect}" unless d.env == { 'K3' => 'v3', 'K2' => nil }
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-002"
""",
    ))

    # 2. bbatsov/powerpack (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-003", "train", "bbatsov/powerpack", POWERPACK_FILES,
        {"work/nums.txt": "10,20,30,20,40\n"},
        """require 'powerpack/array/butfirst'
require 'powerpack/array/butlast'
require 'powerpack/enumerable/average'
require 'powerpack/enumerable/drop_last'
require 'powerpack/enumerable/exactly'
require 'powerpack/enumerable/frequencies'
require 'powerpack/enumerable/several'
require 'powerpack/enumerable/take_last'

def run_task(work_dir)
  nums = File.read(File.join(work_dir, 'nums.txt')).strip.split(',').map(&:to_i)
  report = "avg=#{nums.average} butfirst=#{nums.butfirst.join(',')} last2=#{nums.take_last(2).join(',')}\\n"
  File.write(File.join(work_dir, 'stats.txt'), report)
  puts report.strip
  {
    "average" => nums.average,
    "butfirst" => nums.butfirst,
    "butlast" => nums.butlast,
    "exactly_two_20s" => nums.exactly?(2) { |n| n == 20 },
    "several_gt_15" => nums.several? { |n| n > 15 },
    "drop_last_2" => nums.drop_last(2)
  }
end
""",
        ["work/stats.txt"],
        "object with keys `average` (float), `butfirst` (array of ints), `butlast` (array of ints), `exactly_two_20s` (bool), `several_gt_15` (bool), `drop_last_2` (array of ints)",
        "Loads integers from work/nums.txt and computes powerpack Array/Enumerable statistics, writing work/stats.txt.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-004", "train", "bbatsov/powerpack", POWERPACK_FILES,
        {"work/raw.txt": "  pre_hello   world_suf  \n   \n  pre_foo\t\tbar_suf\n"},
        """require 'powerpack/string/blank'
require 'powerpack/string/remove_prefix'
require 'powerpack/string/remove_suffix'
require 'powerpack/string/squish'
require 'powerpack/hash/symbolize_keys'
require 'powerpack/numeric/neg'
require 'powerpack/numeric/pos'

def run_task(work_dir)
  lines = File.readlines(File.join(work_dir, 'raw.txt'), chomp: true)
  cleaned = lines.reject(&:blank?).map { |s| s.squish.remove_prefix('pre_').remove_suffix('_suf') }
  File.write(File.join(work_dir, 'clean.txt'), cleaned.join("\\n") + "\\n")
  puts "kept=#{cleaned.size}"
  { "cleaned" => cleaned, "blank_count" => lines.count(&:blank?), "neg_check" => (-5).neg?, "pos_check" => 0.pos? }
end
""",
        ["work/clean.txt"],
        "object with keys `cleaned` (array of strings), `blank_count` (int), `neg_check` (bool), `pos_check` (bool)",
        "Filters blank lines with String#blank?, normalizes with squish/remove_prefix/remove_suffix, writes work/clean.txt.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-003", "train", "bbatsov/powerpack", POWERPACK_FILES,
        "lib/powerpack/enumerable/exactly.rb",
        """            found_count += 1
            return false if found_count > n
          end
        end
      end

      n == found_count""",
        """            found_count += 1
            return false if found_count >= n
          end
        end
      end

      n == found_count""",
        "In Enumerable#exactly?, early exit checked `found_count >= n` instead of `found_count > n`, causing blockless calls to return false as soon as `n` truthy elements were reached.",
        """require 'powerpack/enumerable/exactly'

raise 'expected [1, false, nil].exactly?(1) to be true' unless [1, false, nil].exactly?(1)
raise 'expected [1, 2, 3].exactly?(3) to be true' unless [1, 2, 3].exactly?(3)
raise 'expected [1, 2, 3].exactly?(2) to be false' if [1, 2, 3].exactly?(2)
raise 'expected [false, nil].exactly?(0) to be true' unless [false, nil].exactly?(0)
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-003"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-004", "train", "bbatsov/powerpack", POWERPACK_FILES,
        "lib/powerpack/string/squish.rb",
        """    def squish!
      strip!
      gsub!(/\\s+/, ' ')
      self
    end""",
        """    def squish!
      strip!
      sub!(/\\s+/, ' ')
      self
    end""",
        "In String#squish!, `sub!` only collapsed the first run of whitespace instead of all internal runs (`gsub!`).",
        """require 'powerpack/string/squish'

raise "got #{'  a   b   c  '.squish.inspect}" unless '  a   b   c  '.squish == 'a b c'
raise "got #{"\\tfoo\\n\\nbar  baz".squish.inspect}" unless "\\tfoo\\n\\nbar  baz".squish == 'foo bar baz'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-004"
""",
    ))

    # 3. piotrmurach/equatable (1 exec + 1 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-005", "train", "piotrmurach/equatable", EQUATABLE_FILES,
        {"work/points.txt": "1,2\n3,4\n1,2\n"},
        """require 'equatable'

class Point2D
  include Equatable
  attr_reader :x, :y
  def initialize(x, y)
    @x = x
    @y = y
  end
end

def run_task(work_dir)
  pts = File.readlines(File.join(work_dir, 'points.txt'), chomp: true).map do |ln|
    x, y = ln.split(',').map(&:to_i)
    Point2D.new(x, y)
  end
  uniq_pts = pts.uniq
  File.write(File.join(work_dir, 'uniq.txt'), uniq_pts.map(&:inspect).join("\\n") + "\\n")
  puts "uniq=#{uniq_pts.size}"
  { "total" => pts.size, "uniq_count" => uniq_pts.size, "first_eq_third" => (pts[0] == pts[2]), "first_inspect" => pts[0].inspect }
end
""",
        ["work/uniq.txt"],
        "object with keys `total` (int), `uniq_count` (int), `first_eq_third` (bool), `first_inspect` (string)",
        "Builds Point2D instances including Equatable, deduplicates via hash/eql?, writes inspected unique points to work/uniq.txt.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-005", "train", "piotrmurach/equatable", EQUATABLE_FILES,
        "lib/equatable.rb",
        """    def eql?(other)
      instance_of?(other.class) && compare?(__method__, other)
    end""",
        """    def eql?(other)
      is_a?(other.class) && compare?(__method__, other)
    end""",
        "In Equatable::Methods#eql?, `is_a?` instead of `instance_of?` allowed a subclass instance to be `eql?` to a superclass instance with the same attributes.",
        """require 'equatable'

class BaseItem
  include Equatable
  attr_reader :id
  def initialize(id); @id = id; end
end
class SubItem < BaseItem; end

b = BaseItem.new(5)
s = SubItem.new(5)
raise 'expected BaseItem == SubItem to be true' unless b == s
raise 'expected SubItem.eql?(BaseItem) to be false' if s.eql?(b)
raise 'expected BaseItem.eql?(BaseItem) to be true' unless b.eql?(BaseItem.new(5))
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-005"
""",
    ))

    # 4. piotrmurach/tty-color (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-006", "train", "piotrmurach/tty-color", TTY_COLOR_FILES,
        {"work/terms.txt": "xterm-256color\nscreen-16color\nvt100\ndummy\n"},
        """require 'tty/color'

def run_task(work_dir)
  terms = File.readlines(File.join(work_dir, 'terms.txt'), chomp: true)
  results = terms.map do |t|
    m = TTY::Color::Mode.new({ 'TERM' => t }).from_term
    s = TTY::Color::Support.new({ 'TERM' => t }).from_term
    [t, m == TTY::Color::NoValue ? -1 : m, s == TTY::Color::NoValue ? nil : s]
  end
  File.write(File.join(work_dir, 'modes.txt'), results.map { |r| r.join(':') }.join("\\n") + "\\n")
  puts "checked=#{results.size}"
  { "modes" => results.map { |r| r[1] }, "supports" => results.map { |r| r[2] } }
end
""",
        ["work/modes.txt"],
        "object with keys `modes` (array of ints) and `supports` (array of booleans or null)",
        "Evaluates TTY::Color::Mode#from_term and Support#from_term across TERM strings from work/terms.txt.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-007", "train", "piotrmurach/tty-color", TTY_COLOR_FILES,
        {"work/envs.json": '[{"TERM":"xterm-direct"},{"TERM":"xterm-256color","NO_COLOR":"1"},{"TERM":"dumb","COLORTERM":"truecolor"},{"TERM":"xterm-8bit","NO_COLOR":""}]\n'},
        """require 'json'
require 'tty/color'

def run_task(work_dir)
  envs = JSON.parse(File.read(File.join(work_dir, 'envs.json')))
  rows = envs.map do |env|
    sup = TTY::Color::Support.new(env)
    mod = TTY::Color::Mode.new(env)
    {
      "term" => env["TERM"],
      "disabled" => sup.disabled?,
      "from_term" => (v = sup.from_term; v == TTY::Color::NoValue ? nil : v),
      "mode_from_term" => (m = mod.from_term; m == TTY::Color::NoValue ? -1 : m)
    }
  end
  File.write(File.join(work_dir, 'env_report.json'), JSON.generate(rows))
  puts "disabled_count=#{rows.count { |r| r['disabled'] }}"
  { "rows" => rows }
end
""",
        ["work/env_report.json"],
        "object with key `rows` (array of objects with `term`, `disabled`, `from_term`, `mode_from_term`)",
        "Inspects NO_COLOR and TERM handling in TTY::Color::Support and TTY::Color::Mode on work/envs.json.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-006", "train", "piotrmurach/tty-color", TTY_COLOR_FILES,
        "lib/tty/color/mode.rb",
        """        when /[-+](\\d+)color/ then $1.to_i
        when /[-+](\\d+)bit/   then 2**$1.to_i""",
        """        when /[-+](\\d+)color/ then $1.to_i
        when /[-+](\\d+)bit/   then $1.to_i""",
        "In TTY::Color::Mode#from_term, the `Nbit` pattern returned `$1.to_i` instead of `2**$1.to_i`.",
        """require 'tty/color'

m8 = TTY::Color::Mode.new({ 'TERM' => 'xterm-8bit' }).from_term
m4 = TTY::Color::Mode.new({ 'TERM' => 'screen-4bit' }).from_term
raise "expected 256 for xterm-8bit, got #{m8.inspect}" unless m8 == 256
raise "expected 16 for screen-4bit, got #{m4.inspect}" unless m4 == 16
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-006"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-007", "train", "piotrmurach/tty-color", TTY_COLOR_FILES,
        "lib/tty/color/support.rb",
        """      def disabled?
        no_color = @env["NO_COLOR"]
        !(no_color.nil? || no_color.empty?)
      end""",
        """      def disabled?
        no_color = @env["NO_COLOR"]
        !no_color.nil?
      end""",
        "In TTY::Color::Support#disabled?, an empty `NO_COLOR=\"\"` env var was treated as disabling color instead of being ignored per the NO_COLOR spec.",
        """require 'tty/color'

raise 'empty NO_COLOR should not disable color' if TTY::Color::Support.new({ 'NO_COLOR' => '' }).disabled?
raise 'absent NO_COLOR should not disable color' if TTY::Color::Support.new({}).disabled?
raise 'non-empty NO_COLOR must disable color' unless TTY::Color::Support.new({ 'NO_COLOR' => '1' }).disabled?
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-007"
""",
    ))

    # 5. jfelchner/ruby-progressbar (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-008", "train", "jfelchner/ruby-progressbar", PROGRESSBAR_FILES,
        {"work/steps.txt": "total=200\nstart=20\nadvance=55\n"},
        """require 'ruby-progressbar/errors/invalid_progress_error'
require 'ruby-progressbar/progress'
require 'ruby-progressbar/components/percentage'
require 'ruby-progressbar/components/bar'

def run_task(work_dir)
  kv = File.readlines(File.join(work_dir, 'steps.txt'), chomp: true).map { |l| l.split('=') }.to_h
  prog = ProgressBar::Progress.new(total: kv['total'].to_i)
  prog.start(at: kv['start'].to_i)
  prog.progress += kv['advance'].to_i
  pct = ProgressBar::Components::Percentage.new(progress: prog)
  bar = ProgressBar::Components::Bar.new(progress: prog, length: 20, progress_mark: '#', remainder_mark: '.')
  rendered = bar.to_s
  File.write(File.join(work_dir, 'bar.txt'), "#{rendered} #{pct.justified_percentage}%\\n")
  puts "pct=#{pct.percentage} abs=#{prog.absolute}"
  { "percentage" => pct.percentage, "precision" => pct.percentage_with_precision.strip, "absolute" => prog.absolute, "bar" => rendered }
end
""",
        ["work/bar.txt"],
        "object with keys `percentage` (string), `precision` (string), `absolute` (int), `bar` (string)",
        "Constructs ProgressBar::Progress with total=200, starts at 20, advances by 55, renders percentage and 20-char bar.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-009", "train", "jfelchner/ruby-progressbar", PROGRESSBAR_FILES,
        {"work/fmt.txt": "%t: |%b| %p%%\n"},
        """require 'ruby-progressbar/format/molecule'
require 'ruby-progressbar/format/string'

def run_task(work_dir)
  raw = File.read(File.join(work_dir, 'fmt.txt')).chomp
  fs = ProgressBar::Format::String.new(raw)
  non_bar = fs.non_bar_molecules.map(&:key)
  bar_mols = fs.bar_molecules.map(&:key)
  File.write(File.join(work_dir, 'parsed_fmt.txt'), "non_bar=#{non_bar.join(',')}\\nbar=#{bar_mols.join(',')}\\n")
  puts "disp_len=#{fs.displayable_length}"
  { "non_bar" => non_bar, "bar" => bar_mols, "displayable_length" => fs.displayable_length }
end
""",
        ["work/parsed_fmt.txt"],
        "object with keys `non_bar` (array of strings), `bar` (array of strings), `displayable_length` (int)",
        "Parses format string work/fmt.txt with ProgressBar::Format::String into bar and non-bar molecules.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-008", "train", "jfelchner/ruby-progressbar", PROGRESSBAR_FILES,
        "lib/ruby-progressbar/progress.rb",
        """  def percentage_completed
    return 0   if total.nil?
    return 100 if total == 0

    # progress / total * 100
    #
    # Doing this way so we can avoid converting each
    # number to a float and then back to an integer.
    #
    (progress * 100 / total).to_i
  end""",
        """  def percentage_completed
    return 0   if total.nil?
    return 0   if total == 0

    # progress / total * 100
    #
    # Doing this way so we can avoid converting each
    # number to a float and then back to an integer.
    #
    (progress * 100 / total).to_i
  end""",
        "In ProgressBar::Progress#percentage_completed, zero total returned 0 instead of 100.",
        """require 'ruby-progressbar/errors/invalid_progress_error'
require 'ruby-progressbar/progress'

p0 = ProgressBar::Progress.new(total: 0)
raise "expected 100 for total==0, got #{p0.percentage_completed}" unless p0.percentage_completed == 100
p1 = ProgressBar::Progress.new(total: 80)
p1.progress = 20
raise "expected 25, got #{p1.percentage_completed}" unless p1.percentage_completed == 25
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-008"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-009", "train", "jfelchner/ruby-progressbar", PROGRESSBAR_FILES,
        "lib/ruby-progressbar/progress.rb",
        """  def absolute
    progress - starting_position
  end""",
        """  def absolute
    progress + starting_position
  end""",
        "In ProgressBar::Progress#absolute, `starting_position` was added instead of subtracted from `progress`.",
        """require 'ruby-progressbar/errors/invalid_progress_error'
require 'ruby-progressbar/progress'

p = ProgressBar::Progress.new(total: 100)
p.start(at: 15)
p.progress = 60
raise "expected absolute 45, got #{p.absolute}" unless p.absolute == 45
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-009"
""",
    ))

    # 6. rgrove/crass (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-010", "train", "rgrove/crass", CRASS_FILES,
        {"work/style.css": "h1.title { color: #ff00aa; margin: 12px 0; }\n"},
        """require 'crass/version'
require 'crass/scanner'
require 'crass/token-scanner'
require 'crass/tokenizer'

def run_task(work_dir)
  css = File.read(File.join(work_dir, 'style.css'))
  tokens = Crass::Tokenizer.tokenize(css)
  non_ws = tokens.reject { |t| t[:node] == :whitespace }
  nodes = non_ws.map { |t| "#{t[:node]}:#{t[:raw]}" }
  File.write(File.join(work_dir, 'tokens.txt'), nodes.join("\\n") + "\\n")
  puts "tokens=#{non_ws.size}"
  { "total_tokens" => tokens.size, "non_ws_count" => non_ws.size, "first_three" => nodes[0, 3] }
end
""",
        ["work/tokens.txt"],
        "object with keys `total_tokens` (int), `non_ws_count` (int), `first_three` (array of strings)",
        "Tokenizes work/style.css via Crass::Tokenizer, filters whitespace tokens, writes token list to work/tokens.txt.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-011", "train", "rgrove/crass", CRASS_FILES,
        {"work/expr.css": "calc(100% - 24px)\n"},
        """require 'crass/version'
require 'crass/scanner'
require 'crass/token-scanner'
require 'crass/tokenizer'

def run_task(work_dir)
  css = File.read(File.join(work_dir, 'expr.css')).strip
  tokens = Crass::Tokenizer.tokenize(css)
  ts = Crass::TokenScanner.new(tokens)
  collected = ts.collect do
    3.times { ts.consume }
  end
  ts.reconsume
  peeked = ts.peek
  File.write(File.join(work_dir, 'scan.txt'), collected.map { |t| t[:raw] }.join('|') + "\\n")
  puts "pos=#{ts.pos} peek=#{peeked[:raw]}"
  { "collected_raw" => collected.map { |t| t[:raw] }, "pos_after_reconsume" => ts.pos, "peek_node" => peeked[:node].to_s }
end
""",
        ["work/scan.txt"],
        "object with keys `collected_raw` (array of strings), `pos_after_reconsume` (int), `peek_node` (string)",
        "Uses Crass::TokenScanner#collect and #reconsume on tokens from work/expr.css.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-010", "train", "rgrove/crass", CRASS_FILES,
        "lib/crass/token-scanner.rb",
        """    def collect
      start = @pos
      yield
      @tokens[start...@pos] || []
    end""",
        """    def collect
      start = @pos
      yield
      @tokens[start..@pos] || []
    end""",
        "In Crass::TokenScanner#collect, inclusive range `..` included one extra unconsumed token beyond `@pos` instead of exclusive `...`.",
        """require 'crass/token-scanner'

ts = Crass::TokenScanner.new([:a, :b, :c, :d])
got = ts.collect { ts.consume; ts.consume }
raise "expected [:a, :b], got #{got.inspect}" unless got == [:a, :b]
raise "expected peek :c, got #{ts.peek.inspect}" unless ts.peek == :c
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-010"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-011", "train", "rgrove/crass", CRASS_FILES,
        "lib/crass/scanner.rb",
        """    def reconsume
      @scanner.unscan
      @pos -= 1 if @pos > 0
    end""",
        """    def reconsume
      @scanner.unscan
      @pos += 1 if @pos > 0
    end""",
        "In Crass::Scanner#reconsume, `@pos` was incremented instead of decremented, desynchronizing `@pos` from `@scanner`.",
        """require 'crass/scanner'

sc = Crass::Scanner.new('abc')
c1 = sc.consume
c2 = sc.consume
sc.reconsume
raise "expected pos 1 after reconsume, got #{sc.pos}" unless sc.pos == 1
c2_again = sc.consume
raise "expected 'b', got #{c2_again.inspect}" unless c2_again == 'b'
raise "expected pos 2, got #{sc.pos}" unless sc.pos == 2
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-011"
""",
    ))

    # 7. halostatue/diff-lcs (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-012", "train", "halostatue/diff-lcs", DIFF_LCS_CORE_FILES,
        {"work/a.txt": "alpha\nbeta\ngamma\ndelta\n", "work/b.txt": "alpha\ngamma\nepsilon\ndelta\n"},
        """require 'diff/lcs/version'
require 'diff/lcs/change'
require 'diff/lcs/internals'

def run_task(work_dir)
  a = File.readlines(File.join(work_dir, 'a.txt'), chomp: true)
  b = File.readlines(File.join(work_dir, 'b.txt'), chomp: true)
  matches = Diff::LCS::Internals.lcs(a, b)
  common = matches.each_with_index.select { |m, _| !m.nil? }.map { |_, i| a[i] }
  File.write(File.join(work_dir, 'lcs.txt'), common.join("\\n") + "\\n")
  puts "common=#{common.size}"
  { "matches" => matches, "common" => common }
end
""",
        ["work/lcs.txt"],
        "object with keys `matches` (array of int or null) and `common` (array of strings)",
        "Computes LCS index map via Diff::LCS::Internals.lcs on work/a.txt and work/b.txt, writes common lines to work/lcs.txt.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-013", "train", "halostatue/diff-lcs", DIFF_LCS_BLOCK_FILES,
        {"work/ops.txt": "- 1 old1\n- 2 old2\n+ 1 new1\n"},
        """require 'diff/lcs/version'
require 'diff/lcs/change'
require 'diff/lcs/block'

def run_task(work_dir)
  changes = File.readlines(File.join(work_dir, 'ops.txt'), chomp: true).map do |ln|
    act, pos, el = ln.split(' ', 3)
    Diff::LCS::Change.new(act, pos.to_i, el)
  end
  blk = Diff::LCS::Block.from_chunk(changes)
  summary = "op=#{blk.op} diff_size=#{blk.diff_size} ins=#{blk.insert.size} rem=#{blk.remove.size}\\n"
  File.write(File.join(work_dir, 'block.txt'), summary)
  puts summary.strip
  { "op" => blk.op, "diff_size" => blk.diff_size, "insert_count" => blk.insert.size, "remove_count" => blk.remove.size }
end
""",
        ["work/block.txt"],
        "object with keys `op` (string), `diff_size` (int), `insert_count` (int), `remove_count` (int)",
        "Constructs Diff::LCS::Change records from work/ops.txt and aggregates them via Diff::LCS::Block.from_chunk.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-012", "train", "halostatue/diff-lcs", DIFF_LCS_BLOCK_FILES,
        "lib/diff/lcs/block.rb",
        """  def diff_size = insert.size - remove.size""",
        """  def diff_size = remove.size - insert.size""",
        "In Diff::LCS::Block#diff_size, operand order was reversed (`remove.size - insert.size` instead of `insert.size - remove.size`).",
        """require 'diff/lcs/version'
require 'diff/lcs/change'
require 'diff/lcs/block'

chunk = [
  Diff::LCS::Change.new('-', 0, 'a'),
  Diff::LCS::Change.new('+', 0, 'x'),
  Diff::LCS::Change.new('+', 1, 'y'),
  Diff::LCS::Change.new('+', 2, 'z')
]
blk = Diff::LCS::Block.from_chunk(chunk)
raise "expected diff_size 2, got #{blk.diff_size}" unless blk.diff_size == 2
raise "expected op '!', got #{blk.op.inspect}" unless blk.op == '!'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-012"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-013", "train", "halostatue/diff-lcs", DIFF_LCS_BLOCK_FILES,
        "lib/diff/lcs/change.rb",
        """  def self.simplify(event)
    case event.action
    when "-", "<"
      event.class.new("-", event.old_position, event.old_element, event.new_position, nil)
    when "+", ">"
      event.class.new("+", event.old_position, nil, event.new_position, event.new_element)
    else
      event
    end
  end""",
        """  def self.simplify(event)
    case event.action
    when "-", "<"
      event.class.new("-", event.old_position, nil, event.new_position, event.old_element)
    when "+", ">"
      event.class.new("+", event.old_position, nil, event.new_position, event.new_element)
    else
      event
    end
  end""",
        "In Diff::LCS::ContextChange.simplify, deletion placed `old_element` into `new_element` instead of `old_element`.",
        """require 'diff/lcs/version'
require 'diff/lcs/change'

ev = Diff::LCS::ContextChange.new('<', 2, 'removed_line', 2, 'x')
s = Diff::LCS::ContextChange.simplify(ev)
raise "expected action '-', got #{s.action.inspect}" unless s.action == '-'
raise "expected old_element 'removed_line', got #{s.old_element.inspect}" unless s.old_element == 'removed_line'
raise "expected new_element nil, got #{s.new_element.inspect}" unless s.new_element.nil?
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-013"
""",
    ))

    # 8. jwt/ruby-jwt (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-014", "train", "jwt/ruby-jwt", JWT_FILES,
        {"work/claims.json": '{"iss":"auth.svc","sub":"user-42","aud":["web","api"],"jti":"tok-9"}\n'},
        """require 'json'
require 'jwt/base64'
require 'jwt/error'
require 'jwt/claims/issuer'
require 'jwt/claims/subject'
require 'jwt/claims/audience'
require 'jwt/claims/required'

Ctx = Struct.new(:payload)

def run_task(work_dir)
  payload = JSON.parse(File.read(File.join(work_dir, 'claims.json')))
  ctx = Ctx.new(payload)
  JWT::Claims::Issuer.new(issuers: ['auth.svc']).verify!(context: ctx)
  JWT::Claims::Subject.new(expected_subject: 'user-42').verify!(context: ctx)
  JWT::Claims::Audience.new(expected_audience: 'api').verify!(context: ctx)
  JWT::Claims::Required.new(required_claims: %w[iss sub jti]).verify!(context: ctx)
  encoded = JWT::Base64.url_encode(JSON.generate(payload))
  decoded = JSON.parse(JWT::Base64.url_decode(encoded))
  File.write(File.join(work_dir, 'token.b64'), encoded + "\\n")
  puts "verified=true len=#{encoded.size}"
  { "verified" => true, "sub" => decoded["sub"], "b64_has_pad" => encoded.include?('=') }
end
""",
        ["work/token.b64"],
        "object with keys `verified` (bool), `sub` (string), `b64_has_pad` (bool)",
        "Validates JWT claims from work/claims.json with Issuer, Subject, Audience, Required verifiers and url-safe base64 encodes payload.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-015", "train", "jwt/ruby-jwt", JWT_FILES,
        {"work/batch.json": '[{"iss":"good","sub":"s1"},{"iss":"bad","sub":"s2"},{"sub":"s3"}]\n'},
        """require 'json'
require 'jwt/error'
require 'jwt/claims/issuer'
require 'jwt/claims/required'

Ctx = Struct.new(:payload)

def run_task(work_dir)
  items = JSON.parse(File.read(File.join(work_dir, 'batch.json')))
  iss_v = JWT::Claims::Issuer.new(issuers: ['good'])
  req_v = JWT::Claims::Required.new(required_claims: ['iss', 'sub'])
  statuses = items.map do |p|
    begin
      req_v.verify!(context: Ctx.new(p))
      iss_v.verify!(context: Ctx.new(p))
      'ok'
    rescue JWT::MissingRequiredClaim
      'missing_claim'
    rescue JWT::InvalidIssuerError
      'invalid_issuer'
    end
  end
  File.write(File.join(work_dir, 'statuses.txt'), statuses.join("\\n") + "\\n")
  puts statuses.join(',')
  { "statuses" => statuses, "ok_count" => statuses.count('ok') }
end
""",
        ["work/statuses.txt"],
        "object with keys `statuses` (array of strings) and `ok_count` (int)",
        "Runs JWT::Claims::Required and Issuer verifiers over batch payloads in work/batch.json, recording status per item.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-014", "train", "jwt/ruby-jwt", JWT_FILES,
        "lib/jwt/claims/expiration.rb",
        """        raise JWT::ExpiredSignature, 'Signature has expired' if exp.to_i <= (Time.now.to_i - leeway)""",
        """        raise JWT::ExpiredSignature, 'Signature has expired' if exp.to_i <= (Time.now.to_i + leeway)""",
        "In JWT::Claims::Expiration#verify!, leeway was added instead of subtracted from `Time.now.to_i`, shrinking validity instead of granting grace period.",
        """require 'jwt/error'
require 'jwt/claims/expiration'

Ctx = Struct.new(:payload)
now = Time.now.to_i
# Token expired 10s ago should pass with 30s leeway
JWT::Claims::Expiration.new(leeway: 30).verify!(context: Ctx.new({ 'exp' => now - 10 }))
# Token expired 60s ago should fail with 30s leeway
failed = false
begin
  JWT::Claims::Expiration.new(leeway: 30).verify!(context: Ctx.new({ 'exp' => now - 60 }))
rescue JWT::ExpiredSignature
  failed = true
end
raise 'expected ExpiredSignature for exp=now-60' unless failed
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-014"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-015", "train", "jwt/ruby-jwt", JWT_FILES,
        "lib/jwt/claims/issuer.rb",
        """      def expected_issuer?(iss)
        return false if iss.nil?
        return issuers.include?(iss) unless iss.is_a?(String)""",
        """      def expected_issuer?(iss)
        return true if iss.nil?
        return issuers.include?(iss) unless iss.is_a?(String)""",
        "In JWT::Claims::Issuer#expected_issuer?, a missing (`nil`) issuer claim returned `true` instead of `false`, bypassing issuer verification.",
        """require 'jwt/error'
require 'jwt/claims/issuer'

Ctx = Struct.new(:payload)
v = JWT::Claims::Issuer.new(issuers: ['trusted'])
v.verify!(context: Ctx.new({ 'iss' => 'trusted' }))
raised = false
begin
  v.verify!(context: Ctx.new({ 'sub' => 'u1' }))
rescue JWT::InvalidIssuerError
  raised = true
end
raise 'expected InvalidIssuerError when iss is missing' unless raised
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-015"
""",
    ))

    # 9. dry-rb/dry-initializer (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-016", "train", "dry-rb/dry-initializer", DRY_INIT_FILES,
        {"work/attrs.txt": "param:name:false\noption:role:true\n"},
        """require 'dry/initializer/builders'
require 'dry/initializer/definition'

def run_task(work_dir)
  defs = File.readlines(File.join(work_dir, 'attrs.txt'), chomp: true).map do |ln|
    kind, nm, opt = ln.split(':')
    Dry::Initializer::Definition.new(source: nm.to_sym, option: (kind == 'option'), optional: (opt == 'true'), target: nm.to_sym, reader: :public)
  end
  names = defs.map(&:name)
  codes = defs.map(&:code)
  File.write(File.join(work_dir, 'readers.rb'), codes.join("\\n") + "\\n")
  puts "defs=#{defs.size}"
  { "names" => names, "option_flags" => defs.map(&:option), "equal_self" => (defs[0] == defs[0]) }
end
""",
        ["work/readers.rb"],
        "object with keys `names` (array of strings), `option_flags` (array of booleans), `equal_self` (boolean)",
        "Constructs Dry::Initializer::Definition objects from work/attrs.txt and generates reader code via Builders::Reader.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-017", "train", "dry-rb/dry-initializer", DRY_INIT_FILES,
        {"work/fields.txt": "host:public\nsecret:private\n"},
        """require 'dry/initializer/builders'
require 'dry/initializer/definition'

def run_task(work_dir)
  lines = File.readlines(File.join(work_dir, 'fields.txt'), chomp: true)
  generated = {}
  lines.each do |ln|
    name, vis = ln.split(':')
    d = Dry::Initializer::Definition.new(source: name.to_sym, option: true, target: name.to_sym, reader: vis.to_sym)
    generated[name] = Dry::Initializer::Builders::Reader[d]
  end
  File.write(File.join(work_dir, 'gen_summary.txt'), generated.map { |k, v| "#{k}:private=#{v.include?('private :')}" }.join("\\n") + "\\n")
  puts "generated=#{generated.size}"
  { "host_has_attr_reader" => generated["host"].include?("attr_reader :host"), "secret_is_private" => generated["secret"].include?("private :secret") }
end
""",
        ["work/gen_summary.txt"],
        "object with keys `host_has_attr_reader` (bool) and `secret_is_private` (bool)",
        "Generates public and private reader definitions using Dry::Initializer::Builders::Reader.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-016", "train", "dry-rb/dry-initializer", DRY_INIT_FILES,
        "lib/dry/initializer/definition.rb",
        """      def name
        @name ||= "#{option ? "option" : "parameter"} '#{source}'"
      end""",
        """      def name
        @name ||= "#{option ? "parameter" : "option"} '#{source}'"
      end""",
        "In Dry::Initializer::Definition#name, the ternary branches were swapped, labeling options as 'parameter' and parameters as 'option'.",
        """require 'dry/initializer/builders'
require 'dry/initializer/definition'

d_opt = Dry::Initializer::Definition.new(source: :timeout, option: true, target: :timeout)
d_par = Dry::Initializer::Definition.new(source: :url, option: false, target: :url)
raise "got #{d_opt.name.inspect}" unless d_opt.name == "option 'timeout'"
raise "got #{d_par.name.inspect}" unless d_par.name == "parameter 'url'"
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-016"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-017", "train", "dry-rb/dry-initializer", DRY_INIT_FILES,
        "lib/dry/initializer/builders/reader.rb",
        """        def attribute_line
          return unless @reader

          "attr_reader :#{@target}" unless @null
        end""",
        """        def attribute_line
          return unless @reader

          "attr_reader :#{@target}" if @null
        end""",
        "In Dry::Initializer::Builders::Reader#attribute_line, `if @null` was inverted from `unless @null`, suppressing `attr_reader` for non-nullable attributes.",
        """require 'dry/initializer/builders'
require 'dry/initializer/definition'

d = Dry::Initializer::Definition.new(source: :email, option: true, target: :email, reader: :public, null: false)
code = Dry::Initializer::Builders::Reader[d]
raise "expected attr_reader :email in:\\n#{code}" unless code.include?('attr_reader :email')
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-017"
""",
    ))

    # 10. socketry/protocol-http (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-018", "train", "socketry/protocol-http", PROTO_HTTP_FILES,
        {"work/cc.txt": "Public, max-age=3600, s-maxage=7200, Must-Revalidate\n"},
        """require 'protocol/http/header/cache_control'
require 'protocol/http/header/etag'

def run_task(work_dir)
  raw = File.read(File.join(work_dir, 'cc.txt')).strip
  cc = Protocol::HTTP::Header::CacheControl.parse(raw)
  etag = Protocol::HTTP::Header::ETag.new('W/"abc123"')
  summary = "public=#{cc.public?} max_age=#{cc.max_age} s_maxage=#{cc.s_maxage} weak=#{etag.weak?}\\n"
  File.write(File.join(work_dir, 'cache.txt'), summary)
  puts summary.strip
  {
    "public" => cc.public?,
    "private" => cc.private?,
    "must_revalidate" => cc.must_revalidate?,
    "max_age" => cc.max_age,
    "s_maxage" => cc.s_maxage,
    "etag_weak" => etag.weak?
  }
end
""",
        ["work/cache.txt"],
        "object with keys `public` (bool), `private` (bool), `must_revalidate` (bool), `max_age` (int), `s_maxage` (int), `etag_weak` (bool)",
        "Parses Cache-Control header from work/cc.txt via Protocol::HTTP::Header::CacheControl and checks weak ETag.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-019", "train", "socketry/protocol-http", PROTO_HTTP_FILES,
        {"work/cookie.txt": "session_id=xyz789; Path=/app; HttpOnly; Max-Age=600\n"},
        """require 'protocol/http/cookie'

def run_task(work_dir)
  raw = File.read(File.join(work_dir, 'cookie.txt')).strip
  c = Protocol::HTTP::Cookie.parse(raw)
  quoted = Protocol::HTTP::QuotedString.quote('hello "world"')
  unquoted = Protocol::HTTP::QuotedString.unquote(quoted)
  File.write(File.join(work_dir, 'cookie.out'), c.to_s + "\\n")
  puts "name=#{c.name} val=#{c.value}"
  { "name" => c.name, "value" => c.value, "directives" => c.directives, "quoted" => quoted, "unquoted" => unquoted }
end
""",
        ["work/cookie.out"],
        "object with keys `name` (string), `value` (string), `directives` (object), `quoted` (string), `unquoted` (string)",
        "Parses Set-Cookie string from work/cookie.txt with Protocol::HTTP::Cookie and exercises QuotedString quote/unquote.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-018", "train", "socketry/protocol-http", PROTO_HTTP_FILES,
        "lib/protocol/http/header/cache_control.rb",
        """				def << value
					super(value.downcase)
				end""",
        """				def << value
					super(value)
				end""",
        "In Protocol::HTTP::Header::CacheControl#<<, directives were not downcased before storage, causing case-insensitive checks like `public?` and `max_age` to fail on uppercase input.",
        """require 'protocol/http/header/cache_control'

cc = Protocol::HTTP::Header::CacheControl.new
cc << 'PUBLIC, MAX-AGE=120, No-Store'
raise 'expected public? true' unless cc.public?
raise 'expected no_store? true' unless cc.no_store?
raise "expected max_age 120, got #{cc.max_age.inspect}" unless cc.max_age == 120
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-018"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-019", "train", "socketry/protocol-http", PROTO_HTTP_FILES,
        "lib/protocol/http/cookie.rb",
        """			def self.parse_directives(strings)
				strings.collect do |string|
					key, value = string.split("=", 2)
					[key, value || true]
				end.to_h
			end""",
        """			def self.parse_directives(strings)
				strings.collect do |string|
					key, value = string.split("=", 2)
					[key, value || false]
				end.to_h
			end""",
        "In Protocol::HTTP::Cookie.parse_directives, flag directives without `=` (like `HttpOnly`, `Secure`) defaulted to `false` instead of `true` and were then serialized as `HttpOnly=false`.",
        """require 'protocol/http/cookie'

c = Protocol::HTTP::Cookie.parse('sid=abc; HttpOnly; Secure; Path=/')
raise "expected HttpOnly=>true, got #{c.directives.inspect}" unless c.directives['HttpOnly'] == true && c.directives['Secure'] == true
raise "unexpected to_s: #{c.to_s.inspect}" unless c.to_s == 'sid=abc;HttpOnly;Secure;Path=/'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-019"
""",
    ))

    # 11. rack/rack (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-020", "train", "rack/rack", RACK_FILES,
        {"work/req.txt": "Content-Type: text/plain\nX-Custom-ID: abc123\nCache-Control: no-store\n"},
        """require 'rack/constants'
require 'rack/headers'

def run_task(work_dir)
  hdrs = Rack::Headers.new
  File.readlines(File.join(work_dir, 'req.txt'), chomp: true).each do |ln|
    k, v = ln.split(': ', 2)
    hdrs[k] = v
  end
  hdrs.delete('X-CUSTOM-ID')
  hdrs['X-Handled'] = 'yes'
  out = hdrs.keys.sort.map { |k| "#{k}: #{hdrs[k]}" }
  File.write(File.join(work_dir, 'norm_headers.txt'), out.join("\\n") + "\\n")
  puts "count=#{hdrs.size}"
  { "keys" => hdrs.keys.sort, "content_type" => hdrs['CONTENT-TYPE'], "has_custom" => hdrs.key?('x-custom-id') }
end
""",
        ["work/norm_headers.txt"],
        "object with keys `keys` (array of lowercase header strings), `content_type` (string), `has_custom` (bool)",
        "Normalizes HTTP headers with Rack::Headers case-insensitive lookup/deletion and writes work/norm_headers.txt.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-021", "train", "rack/rack", RACK_FILES,
        {"work/body.txt": "hello rack etag\n"},
        """require 'rack/constants'
require 'rack/headers'
require 'rack/etag'

def run_task(work_dir)
  body_text = File.read(File.join(work_dir, 'body.txt'))
  app = ->(_env) { [200, Rack::Headers['Content-Type' => 'text/plain'], [body_text]] }
  mw = Rack::ETag.new(app)
  status, headers, _body = mw.call({})
  etag = headers['etag']
  cc = headers['cache-control']
  File.write(File.join(work_dir, 'etag.txt'), "#{status}\\n#{etag}\\n#{cc}\\n")
  puts "status=#{status} weak=#{etag.start_with?('W/')}"
  { "status" => status, "etag" => etag, "cache_control" => cc }
end
""",
        ["work/etag.txt"],
        "object with keys `status` (int), `etag` (string), `cache_control` (string)",
        "Runs Rack::ETag middleware over a 200 response with work/body.txt, computing weak SHA256 ETag and default cache-control.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-020", "train", "rack/rack", RACK_FILES,
        "lib/rack/headers.rb",
        """    def delete(key)
      super(downcase_key(key))
    end""",
        """    def delete(key)
      super(key)
    end""",
        "In Rack::Headers#delete, `downcase_key` was bypassed so deleting mixed-case keys like `'Content-Type'` failed to remove `'content-type'`.",
        """require 'rack/headers'

h = Rack::Headers['Content-Type' => 'text/html', 'X-Trace' => '99']
removed = h.delete('CONTENT-TYPE')
raise "expected 'text/html', got #{removed.inspect}" unless removed == 'text/html'
raise "expected key removed, still present: #{h.keys.inspect}" if h.key?('content-type')
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-020"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-021", "train", "rack/rack", RACK_FILES,
        "lib/rack/etag.rb",
        """      def etag_status?(status)
        status == 200 || status == 201
      end""",
        """      def etag_status?(status)
        status == 200
      end""",
        "In Rack::ETag#etag_status?, HTTP 201 Created responses were excluded from ETag generation.",
        """require 'rack/constants'
require 'rack/headers'
require 'rack/etag'

app201 = ->(_env) { [201, Rack::Headers['Content-Type' => 'application/json'], ['{"id":1}']] }
status, headers, _ = Rack::ETag.new(app201).call({})
raise "expected 201, got #{status}" unless status == 201
raise "expected ETag on 201 response, got #{headers.inspect}" unless headers['etag'] && headers['etag'].start_with?('W/"')
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-021"
""",
    ))

    # 12. intridea/hashie (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-022", "train", "intridea/hashie", HASHIE_FILES,
        {"work/query.txt": "role=admin\nactive=true\nlimit=25\n"},
        """require 'hashie/hash'
require 'hashie/clash'

def run_task(work_dir)
  kv = File.readlines(File.join(work_dir, 'query.txt'), chomp: true).map { |l| l.split('=', 2) }.to_h
  c = Hashie::Clash.new
  c.where!.role(kv['role']).active(kv['active'] == 'true')._end!.limit(kv['limit'].to_i).order(:id, :desc)
  h = Hashie::Hash[c].to_hash(stringify_keys: true)
  File.write(File.join(work_dir, 'query.out'), "limit=#{h['limit']} role=#{h['where']['role']}\\n")
  puts "keys=#{h.keys.sort.join(',')}"
  { "where" => h["where"], "limit" => h["limit"], "order" => h["order"].map(&:to_s) }
end
""",
        ["work/query.out"],
        "object with keys `where` (object), `limit` (int), `order` (array of strings)",
        "Builds nested query hash via Hashie::Clash bang-chaining and converts keys with Hashie::Hash#to_hash(stringify_keys: true).",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-023", "train", "intridea/hashie", HASHIE_FILES,
        {"work/record.txt": "count=42\nratio=3.5\nlabel=ok\n"},
        """require 'hashie/hash'
require 'hashie/extensions/coercion'

class CoercedRecord < Hashie::Hash
  include Hashie::Extensions::Coercion
  coerce_key :count, Integer
  coerce_key :ratio, Float
  coerce_key :label, Symbol
end

def run_task(work_dir)
  rec = CoercedRecord.new
  File.readlines(File.join(work_dir, 'record.txt'), chomp: true).each do |ln|
    k, v = ln.split('=', 2)
    rec[k.to_sym] = v
  end
  File.write(File.join(work_dir, 'types.txt'), rec.map { |k, v| "#{k}:#{v.class}" }.sort.join("\\n") + "\\n")
  puts "count=#{rec[:count]} ratio=#{rec[:ratio]}"
  { "count" => rec[:count], "ratio" => rec[:ratio], "label_is_sym" => rec[:label].is_a?(Symbol) }
end
""",
        ["work/types.txt"],
        "object with keys `count` (int), `ratio` (float), `label_is_sym` (bool)",
        "Coerces string fields from work/record.txt into Integer, Float, and Symbol using Hashie::Extensions::Coercion.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-022", "train", "intridea/hashie", HASHIE_FILES,
        "lib/hashie/clash.rb",
        """      when 1
        val = args.first
        val = self.class.new(self[key]).merge(val) if self[key].is_a?(::Hash) && val.is_a?(::Hash)""",
        """      when 1
        val = args.first
        val = val if self[key].is_a?(::Hash) && val.is_a?(::Hash)""",
        "In Hashie::Clash#_merge_store, repeated hash options overwrote the existing hash instead of merging with it.",
        """require 'hashie/hash'
require 'hashie/clash'

c = Hashie::Clash.new.where(active: true).where(role: 'admin')
raise "expected merged where hash, got #{c[:where].inspect}" unless c[:where] == { active: true, role: 'admin' }
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-022"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-023", "train", "intridea/hashie", HASHIE_FILES,
        "lib/hashie/hash.rb",
        """          if options[:stringify_keys]
            k.to_s
          elsif options[:symbolize_keys] && k.respond_to?(:to_sym)
            k.to_sym""",
        """          if options[:stringify_keys]
            k
          elsif options[:symbolize_keys] && k.respond_to?(:to_sym)
            k.to_sym""",
        "In Hashie::Hash#to_hash, `options[:stringify_keys]` left symbol keys unstringified instead of calling `k.to_s`.",
        """require 'hashie/hash'

h = Hashie::Hash[name: 'Ada', nested: Hashie::Hash[age: 36]]
out = h.to_hash(stringify_keys: true)
raise "expected string keys, got #{out.inspect}" unless out == { 'name' => 'Ada', 'nested' => { 'age' => 36 } }
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-023"
""",
    ))

    # 13. ruby/logger (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-ruby-exec-024", "train", "ruby/logger", LOGGER_FILES,
        {"work/events.txt": "INFO|boot|started\nWARN|disk|85pct\n"},
        """require 'logger/version'
require 'logger/severity'
require 'logger/formatter'

def run_task(work_dir)
  fmt = Logger::Formatter.new
  fmt.datetime_format = '%Y-%m-%d %H:%M:%S'
  fixed_t = Time.utc(2026, 5, 10, 8, 30, 0)
  lines = File.readlines(File.join(work_dir, 'events.txt'), chomp: true).map do |ln|
    sev, prog, msg = ln.split('|', 3)
    raw = fmt.call(sev, fixed_t, prog, msg)
    raw.sub(/#\\d+\\]/, '#PID]')
  end
  File.write(File.join(work_dir, 'app.log'), lines.join)
  puts "logged=#{lines.size}"
  { "lines" => lines.map(&:chomp), "warn_level" => Logger::Severity::WARN, "error_level" => Logger::Severity::ERROR }
end
""",
        ["work/app.log"],
        "object with keys `lines` (array of formatted log strings), `warn_level` (int), `error_level` (int)",
        "Formats log events from work/events.txt using Logger::Formatter with fixed UTC timestamp and normalized PID.",
    ))
    specs.append(_exec(
        "w30b-ruby-exec-025", "train", "ruby/logger", LOGGER_FILES,
        {"work/now.txt": "2026-03-18 14:22:00\n"},
        """require 'logger/period'

def run_task(work_dir)
  y, mo, d, h, mi, s = File.read(File.join(work_dir, 'now.txt')).strip.split(/[- :]/).map(&:to_i)
  now = Time.mktime(y, mo, d, h, mi, s)
  nxt = %w[daily weekly monthly].map { |p| [p, Logger::Period.next_rotate_time(now, p).strftime('%Y-%m-%d %H:%M:%S')] }.to_h
  prv = %w[daily weekly monthly].map { |p| [p, Logger::Period.previous_period_end(now, p).strftime('%Y-%m-%d %H:%M:%S')] }.to_h
  File.write(File.join(work_dir, 'schedule.txt'), nxt.map { |k, v| "#{k}=#{v}" }.join("\\n") + "\\n")
  puts "daily=#{nxt['daily']}"
  { "next_rotate" => nxt, "prev_end" => prv }
end
""",
        ["work/schedule.txt"],
        "object with keys `next_rotate` (object mapping daily/weekly/monthly to timestamp strings) and `prev_end` (same)",
        "Computes daily, weekly, and monthly log rotation boundaries with Logger::Period for 2026-03-18 14:22:00 UTC.",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-024", "train", "ruby/logger", LOGGER_FILES,
        "lib/logger/period.rb",
        """      when 'weekly', :weekly
        t = Time.mktime(now.year, now.month, now.mday) + SiD * (7 - now.wday)""",
        """      when 'weekly', :weekly
        t = Time.mktime(now.year, now.month, now.mday) + SiD * (6 - now.wday)""",
        "In Logger::Period.next_rotate_time, weekly rotation used `(6 - now.wday)` instead of `(7 - now.wday)`, rotating on Saturday instead of Sunday.",
        """require 'logger/period'

# 2026-03-18 is Wednesday (wday == 3); next Sunday is 2026-03-22
now = Time.mktime(2026, 3, 18, 10, 0, 0)
nxt = Logger::Period.next_rotate_time(now, 'weekly')
raise "expected 2026-03-22, got #{nxt.strftime('%Y-%m-%d')}" unless nxt.strftime('%Y-%m-%d') == '2026-03-22'
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-024"
""",
    ))
    specs.append(_bugfix(
        "w30b-ruby-bugfix-025", "train", "ruby/logger", LOGGER_FILES,
        "lib/logger/formatter.rb",
        """    def format_datetime(time)
      time.strftime(@datetime_format || DatetimeFormat)
    end""",
        """    def format_datetime(time)
      time.strftime(DatetimeFormat)
    end""",
        "In Logger::Formatter#format_datetime, custom `@datetime_format` was ignored in favor of the default `DatetimeFormat` constant.",
        """require 'logger/formatter'

fmt = Logger::Formatter.new
fmt.datetime_format = '%Y/%m/%d'
line = fmt.call('INFO', Time.utc(2026, 1, 5, 9, 0, 0), 'app', 'hi')
raise "expected custom date 2026/01/05 in #{line.inspect}" unless line.include?('[2026/01/05 #')
puts "WAVE30B_TEST_PASS:w30b-ruby-bugfix-025"
""",
    ))

    return specs
