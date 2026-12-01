"""60 Real-OSS Multi-File PHP Task Specs for Wave 30B.

Layout:
  - 5 Eval repos   (10 eval rows: 5 Track A exec-stateful + 5 Track B bugfix-test)
  - 13 Train repos (50 train rows: 25 Track A exec-stateful + 25 Track B bugfix-test)
  Total: 60 PHP tasks across 18 strictly disjoint real OSS repositories.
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
        "language": "php",
        "kind": EXEC,
        "oss_repo": repo,
        "oss_files": oss_files,
        "initial_work_files": initial_work_files,
        "driver_path": "driver.php",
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
        "language": "php",
        "kind": BUGFIX,
        "oss_repo": repo,
        "oss_files": oss_files,
        "target_file": target_file,
        "orig_snippet": orig_snippet,
        "buggy_snippet": buggy_snippet,
        "bug_explanation": bug_explanation,
        "initial_work_files": initial_work_files or {},
        "test_driver_path": "test_driver.php",
        "test_driver_source": test_driver_source,
    }


# Common verbatim file sets per PHP repo
CLUE_ARGS_FILES = ["src/UnclosedQuotesException.php", "src/functions.php"]
SABRE_URI_FILES = ["lib/InvalidUriException.php", "lib/Version.php", "lib/functions.php"]
CLI_PARSER_FILES = [
    "src/exceptions/Exception.php",
    "src/exceptions/AmbiguousOptionException.php",
    "src/exceptions/OptionDoesNotAllowArgumentException.php",
    "src/exceptions/RequiredOptionArgumentMissingException.php",
    "src/exceptions/UnknownOptionException.php",
    "src/Parser.php",
]
PIPELINE_FILES = [
    "src/StageInterface.php",
    "src/ProcessorInterface.php",
    "src/PipelineInterface.php",
    "src/PipelineBuilderInterface.php",
    "src/FingersCrossedProcessor.php",
    "src/InterruptibleProcessor.php",
    "src/Pipeline.php",
    "src/PipelineBuilder.php",
]
MIMEY_FILES = [
    "src/MimeTypesInterface.php",
    "src/MimeTypes.php",
    "src/MimeMappingBuilder.php",
    "src/MimeMappingGenerator.php",
]
DOT_NOTATION_FILES = ["src/Dot.php", "src/helpers.php"]
DFLYDEV_DOT_FILES = [
    "src/Exception/DataException.php",
    "src/Exception/InvalidPathException.php",
    "src/Exception/MissingPathException.php",
    "src/DataInterface.php",
    "src/Util.php",
    "src/Data.php",
]
SPATIE_REGEX_FILES = [
    "src/Exceptions/RegexFailed.php",
    "src/Helpers/Arr.php",
    "src/Helpers/Str.php",
    "src/RegexResult.php",
    "src/MatchResult.php",
    "src/MatchAllResult.php",
    "src/ReplaceResult.php",
    "src/Regex.php",
]
SPATIE_ONCE_FILES = ["src/Backtrace.php", "src/Cache.php", "src/functions.php"]
SPATIE_COLOR_CONTRAST_FILES = [
    "src/Exceptions/InvalidColorValue.php",
    "src/Validate.php",
    "src/Convert.php",
    "src/Color.php",
    "src/Hex.php",
    "src/Rgb.php",
    "src/Contrast.php",
]
SPATIE_COLOR_CMYK_FILES = [
    "src/Exceptions/InvalidColorValue.php",
    "src/Validate.php",
    "src/Color.php",
    "src/Convert.php",
    "src/Hex.php",
    "src/Rgb.php",
]
SEB_DIFF_FILES = [
    "src/Exception/Exception.php",
    "src/Exception/NoMiddleSnakeFoundException.php",
    "src/Line.php",
    "src/Chunk.php",
    "src/Diff.php",
    "src/MyersDiff.php",
    "src/Output/DiffOutputBuilderInterface.php",
    "src/Output/DiffOnlyOutputBuilder.php",
    "src/Differ.php",
    "src/Parser.php",
]
PHP_JWT_FILES = [
    "src/JWTExceptionWithPayloadInterface.php",
    "src/BeforeValidException.php",
    "src/ExpiredException.php",
    "src/SignatureInvalidException.php",
    "src/Key.php",
    "src/JWT.php",
]
CRON_FILES = [
    "src/Cron/FieldInterface.php",
    "src/Cron/AbstractField.php",
    "src/Cron/MinutesField.php",
    "src/Cron/HoursField.php",
    "src/Cron/MonthField.php",
]
FASTROUTE_PARSER_FILES = [
    "src/Exception.php",
    "src/BadRouteException.php",
    "src/RouteParser.php",
    "src/RouteParser/Std.php",
]
FASTROUTE_DISPATCH_FILES = [
    "src/Exception.php",
    "src/BadRouteException.php",
    "src/Route.php",
    "src/RouteParser.php",
    "src/RouteParser/Std.php",
    "src/DataGenerator.php",
    "src/DataGenerator/RegexBasedAbstract.php",
    "src/DataGenerator/GroupCountBased.php",
    "src/Dispatcher.php",
    "src/Dispatcher/Result/Matched.php",
    "src/Dispatcher/Result/MethodNotAllowed.php",
    "src/Dispatcher/Result/NotMatched.php",
    "src/Dispatcher/RegexBasedAbstract.php",
    "src/Dispatcher/GroupCountBased.php",
]
SEMVER_FILES = [
    "src/Constraint/ConstraintInterface.php",
    "src/Constraint/Bound.php",
    "src/Constraint/MatchAllConstraint.php",
    "src/Constraint/MatchNoneConstraint.php",
    "src/Constraint/Constraint.php",
    "src/Constraint/MultiConstraint.php",
    "src/Comparator.php",
]
SABRE_EMITTER_FILES = [
    "lib/EmitterInterface.php",
    "lib/EmitterTrait.php",
    "lib/Emitter.php",
]
SABRE_PROMISE_FILES = [
    "lib/Loop/Loop.php",
    "lib/Loop/functions.php",
    "lib/PromiseAlreadyResolvedException.php",
    "lib/Promise.php",
    "lib/Promise/functions.php",
]
NETTE_PAGINATOR_FILES = [
    "src/StaticClass.php",
    "src/SmartObject.php",
    "src/exceptions.php",
    "src/Utils/ObjectHelpers.php",
    "src/Utils/Paginator.php",
]
NETTE_ARRAYS_FILES = [
    "src/StaticClass.php",
    "src/exceptions.php",
    "src/Utils/Arrays.php",
    "src/Utils/ArrayList.php",
    "src/Utils/ArrayHash.php",
]
JMESPATH_FILES = [
    "src/SyntaxErrorException.php",
    "src/Utils.php",
    "src/Lexer.php",
]


def get_php_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # =========================================================================
    # EVAL REPOS (5 repos -> 5 exec + 5 bugfix = 10 eval PHP rows)
    # =========================================================================

    # 1. clue/arguments (EVAL)
    specs.append(_exec(
        "w30b-php-exec-eval-001", "eval", "clue/arguments", CLUE_ARGS_FILES,
        {"work/cmd.txt": "deploy --env=\"prod west\" --tag='v1\\'2' --dry-run\n"},
        """<?php
require_once __DIR__ . '/src/UnclosedQuotesException.php';
require_once __DIR__ . '/src/functions.php';

function run_task(string $workDir): array {
    $cmd = trim(file_get_contents("$workDir/cmd.txt"));
    $tokens = Clue\\Arguments\\split($cmd);
    file_put_contents("$workDir/tokens.txt", implode("\\n", $tokens) . "\\n");
    echo "count=" . count($tokens) . "\\n";
    return ["count" => count($tokens), "tokens" => $tokens];
}
""",
        ["work/tokens.txt"],
        "object with keys `count` (integer) and `tokens` (array of strings)",
        "Splits shell command in work/cmd.txt via Clue\\Arguments\\split respecting double/single quotes and escapes.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-eval-001", "eval", "clue/arguments", CLUE_ARGS_FILES,
        "src/functions.php",
        """                if ($c === '\\\\' && isset($command[$i + 1]) && ($command[$i + 1] === "'" || $command[$i + 1] === '\\\\')) {
                    // escaped single quote or backslash ends up as char in argument
                    $part .= $command[++$i];
                    continue;
                }""",
        """                if ($c === '\\\\' && isset($command[$i + 1]) && ($command[$i + 1] === '\\\\')) {
                    // escaped single quote or backslash ends up as char in argument
                    $part .= $command[++$i];
                    continue;
                }""",
        "In Clue\\Arguments\\split, escaped single quotes (`\\'`) inside single-quoted strings were dropped from the escape guard, causing premature quote termination and UnclosedQuotesException.",
        """<?php
require_once __DIR__ . '/src/UnclosedQuotesException.php';
require_once __DIR__ . '/src/functions.php';

$got = Clue\\Arguments\\split("say 'it\\'s ok' now");
if ($got !== ['say', "it's ok", 'now']) {
    fwrite(STDERR, "Mismatch: " . json_encode($got) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-eval-001\\n";
""",
    ))

    # 2. sabre-io/uri (EVAL)
    specs.append(_exec(
        "w30b-php-exec-eval-002", "eval", "sabre-io/uri", SABRE_URI_FILES,
        {"work/links.txt": "HTTPS://Example.COM:443/a/b/../c/./page.html?q=1\n../other/doc.txt\n"},
        """<?php
require_once __DIR__ . '/lib/InvalidUriException.php';
require_once __DIR__ . '/lib/Version.php';
require_once __DIR__ . '/lib/functions.php';

function run_task(string $workDir): array {
    $lines = file("$workDir/links.txt", FILE_IGNORE_NEW_LINES);
    $norm = Sabre\\Uri\\normalize($lines[0]);
    $resolved = Sabre\\Uri\\resolve($norm, $lines[1]);
    $parts = Sabre\\Uri\\split('/alpha/beta/gamma.txt');
    file_put_contents("$workDir/uris.txt", "$norm\\n$resolved\\n");
    echo "resolved=$resolved\\n";
    return ["normalized" => $norm, "resolved" => $resolved, "split" => $parts];
}
""",
        ["work/uris.txt"],
        "object with keys `normalized` (string), `resolved` (string), `split` (2-element array of strings)",
        "Normalizes uppercase scheme/host and default port 443, collapses dot segments, and resolves relative link via Sabre\\Uri.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-eval-002", "eval", "sabre-io/uri", SABRE_URI_FILES,
        "lib/functions.php",
        """        if (null !== $parts['port'] && isset($defaultPorts[$parts['scheme']]) && $defaultPorts[$parts['scheme']] === $parts['port']) {
            // Removing default ports.
            unset($parts['port']);
        }""",
        """        if (null !== $parts['port'] && isset($defaultPorts[$parts['scheme']]) && $defaultPorts[$parts['scheme']] !== $parts['port']) {
            // Removing default ports.
            unset($parts['port']);
        }""",
        "In Sabre\\Uri\\normalize, the port comparison used `!==` instead of `===`, stripping non-default ports while leaving default ports (80/443) attached.",
        """<?php
require_once __DIR__ . '/lib/InvalidUriException.php';
require_once __DIR__ . '/lib/functions.php';

$n1 = Sabre\\Uri\\normalize('https://example.org:443/path');
$n2 = Sabre\\Uri\\normalize('https://example.org:8443/path');
if ($n1 !== 'https://example.org/path' || $n2 !== 'https://example.org:8443/path') {
    fwrite(STDERR, "Got n1=$n1 n2=$n2\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-eval-002\\n";
""",
    ))

    # 3. sebastianbergmann/cli-parser (EVAL)
    specs.append(_exec(
        "w30b-php-exec-eval-003", "eval", "sebastianbergmann/cli-parser", CLI_PARSER_FILES,
        {"work/argv.json": '["tool","-v","-o","out.log","--format=json","--","input.txt"]\n'},
        """<?php
require_once __DIR__ . '/src/exceptions/Exception.php';
require_once __DIR__ . '/src/exceptions/AmbiguousOptionException.php';
require_once __DIR__ . '/src/exceptions/OptionDoesNotAllowArgumentException.php';
require_once __DIR__ . '/src/exceptions/RequiredOptionArgumentMissingException.php';
require_once __DIR__ . '/src/exceptions/UnknownOptionException.php';
require_once __DIR__ . '/src/Parser.php';

function run_task(string $workDir): array {
    $argv = json_decode(file_get_contents("$workDir/argv.json"), true);
    $parser = new SebastianBergmann\\CliParser\\Parser();
    [$opts, $nonOpts] = $parser->parse($argv, 'vo:', ['format=']);
    file_put_contents("$workDir/parsed.json", json_encode(["options" => $opts, "args" => $nonOpts]));
    echo "opts=" . count($opts) . " args=" . count($nonOpts) . "\\n";
    return ["options" => $opts, "non_options" => $nonOpts];
}
""",
        ["work/parsed.json"],
        "object with keys `options` (array of [name, value_or_null] pairs) and `non_options` (array of strings)",
        "Parses short/long CLI options and `--` positional args from work/argv.json via SebastianBergmann\\CliParser\\Parser.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-eval-003", "eval", "sebastianbergmann/cli-parser", CLI_PARSER_FILES,
        "src/Parser.php",
        """                if ($i + 1 < $argumentLength) {
                    $options[] = [$option, substr($argument, $i + 1)];

                    break;
                }""",
        """                if ($i + 1 < $argumentLength) {
                    $options[] = [$option, substr($argument, $i)];

                    break;
                }""",
        "In Parser::parseShortOption, inline short-option arguments sliced from `$i` instead of `$i + 1`, prepending the option letter itself to the argument value.",
        """<?php
require_once __DIR__ . '/src/exceptions/Exception.php';
require_once __DIR__ . '/src/exceptions/AmbiguousOptionException.php';
require_once __DIR__ . '/src/exceptions/OptionDoesNotAllowArgumentException.php';
require_once __DIR__ . '/src/exceptions/RequiredOptionArgumentMissingException.php';
require_once __DIR__ . '/src/exceptions/UnknownOptionException.php';
require_once __DIR__ . '/src/Parser.php';

$p = new SebastianBergmann\\CliParser\\Parser();
[$opts, $rest] = $p->parse(['cmd', '-freport.csv', 'tail'], 'f:');
if ($opts !== [['f', 'report.csv']] || $rest !== ['tail']) {
    fwrite(STDERR, "Unexpected: " . json_encode([$opts, $rest]) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-eval-003\\n";
""",
    ))

    # 4. thephpleague/pipeline (EVAL)
    specs.append(_exec(
        "w30b-php-exec-eval-004", "eval", "thephpleague/pipeline", PIPELINE_FILES,
        {"work/seed.txt": "6\n"},
        """<?php
foreach (['StageInterface','ProcessorInterface','PipelineInterface','PipelineBuilderInterface','FingersCrossedProcessor','InterruptibleProcessor','Pipeline','PipelineBuilder'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $seed = (int) trim(file_get_contents("$workDir/seed.txt"));
    $builder = (new League\\Pipeline\\PipelineBuilder())
        ->add(fn($x) => $x + 4)
        ->add(fn($x) => $x * 3)
        ->add(fn($x) => $x - 5);
    $full = $builder->build()->process($seed);
    $inter = $builder->build(new League\\Pipeline\\InterruptibleProcessor(fn($x) => $x <= 20))->process($seed);
    file_put_contents("$workDir/result.txt", "full=$full\\ninter=$inter\\n");
    echo "full=$full inter=$inter\\n";
    return ["full" => $full, "interruptible" => $inter];
}
""",
        ["work/result.txt"],
        "object with keys `full` (integer) and `interruptible` (integer)",
        "Runs League\\Pipeline with FingersCrossedProcessor vs InterruptibleProcessor(<=20) starting from seed=6.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-eval-004", "eval", "thephpleague/pipeline", PIPELINE_FILES,
        "src/InterruptibleProcessor.php",
        """            if (true !== $check($payload)) {
                return $payload;
            }""",
        """            if (true === $check($payload)) {
                return $payload;
            }""",
        "In League\\Pipeline\\InterruptibleProcessor::process, the check polarity was inverted (`true ===` instead of `true !==`), halting when the continue predicate returned true.",
        """<?php
foreach (['StageInterface','ProcessorInterface','PipelineInterface','PipelineBuilderInterface','FingersCrossedProcessor','InterruptibleProcessor','Pipeline','PipelineBuilder'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$p = (new League\\Pipeline\\PipelineBuilder())
    ->add(fn($x) => $x + 2)
    ->add(fn($x) => $x * 10)
    ->add(fn($x) => $x + 999)
    ->build(new League\\Pipeline\\InterruptibleProcessor(fn($x) => $x < 50));
$out = $p->process(5);
if ($out !== 70) {
    fwrite(STDERR, "Expected 70, got $out\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-eval-004\\n";
""",
    ))

    # 5. ralouphie/mimey (EVAL)
    specs.append(_exec(
        "w30b-php-exec-eval-005", "eval", "ralouphie/mimey", MIMEY_FILES,
        {"work/defs.txt": "application/x-widget:wdg\napplication/x-widget:wgt\ntext/x-notes:nts\n"},
        """<?php
foreach (['MimeTypesInterface','MimeTypes','MimeMappingBuilder','MimeMappingGenerator'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $builder = Mimey\\MimeMappingBuilder::blank();
    foreach (file("$workDir/defs.txt", FILE_IGNORE_NEW_LINES) as $ln) {
        [$mime, $ext] = explode(':', $ln, 2);
        $builder->add($mime, $ext, false, false);
    }
    $builder->save("$workDir/compiled_map.php", 0);
    $loaded = Mimey\\MimeMappingBuilder::load("$workDir/compiled_map.php");
    $mt = new Mimey\\MimeTypes($loaded->getMapping());
    echo "primary_ext=" . $mt->getExtension('application/x-widget') . "\\n";
    return [
        "mime_for_wgt" => $mt->getMimeType('wgt'),
        "primary_ext" => $mt->getExtension('application/x-widget'),
        "all_widget_exts" => $mt->getAllExtensions('application/x-widget'),
        "missing" => $mt->getMimeType('unknown')
    ];
}
""",
        ["work/compiled_map.php"],
        "object with keys `mime_for_wgt` (string), `primary_ext` (string), `all_widget_exts` (array of strings), `missing` (null)",
        "Builds MIME mappings from work/defs.txt with MimeMappingBuilder::blank(), saves compiled PHP array, reloads via MimeTypes.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-eval-005", "eval", "ralouphie/mimey", MIMEY_FILES,
        "src/MimeMappingBuilder.php",
        """		if ($prepend_extension) {
			array_unshift($existing_extensions, $extension);
		} else {
			$existing_extensions[] = $extension;
		}""",
        """		if ($prepend_extension) {
			$existing_extensions[] = $extension;
		} else {
			array_unshift($existing_extensions, $extension);
		}""",
        "In MimeMappingBuilder::add, `$prepend_extension` branches were swapped so prepending appended at the end and non-prepending unshifted to the front.",
        """<?php
foreach (['MimeTypesInterface','MimeTypes','MimeMappingBuilder','MimeMappingGenerator'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$b = Mimey\\MimeMappingBuilder::blank();
$b->add('text/custom', 'c1', true);
$b->add('text/custom', 'c2', true);
$mt = new Mimey\\MimeTypes($b->getMapping());
if ($mt->getExtension('text/custom') !== 'c2' || $mt->getAllExtensions('text/custom') !== ['c2', 'c1']) {
    fwrite(STDERR, "Bad order: " . json_encode($mt->getAllExtensions('text/custom')) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-eval-005\\n";
""",
    ))

    # =========================================================================
    # TRAIN REPOS (13 repos -> 25 exec + 25 bugfix = 50 train PHP rows)
    # =========================================================================

    # 1. adbario/php-dot-notation (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-001", "train", "adbario/php-dot-notation", DOT_NOTATION_FILES,
        {"work/cfg.json": '{"db":{"host":"10.0.0.1","ports":[5432]},"flags":{"beta":true}}\n'},
        """<?php
require_once __DIR__ . '/src/Dot.php';
require_once __DIR__ . '/src/helpers.php';

function run_task(string $workDir): array {
    $d = dot(json_decode(file_get_contents("$workDir/cfg.json"), true));
    $d->push('db.ports', 5433);
    $d->add('db.host', 'ignored');
    $d->set('db.name', 'prod');
    $flat = $d->flatten();
    file_put_contents("$workDir/flat.json", json_encode($flat));
    echo "count=" . count($flat) . "\\n";
    return ["host" => $d->get('db.host'), "ports" => $d->get('db.ports'), "flat" => $flat];
}
""",
        ["work/flat.json"],
        "object with keys `host` (string), `ports` (array of ints), `flat` (object of dotted keys)",
        "Loads work/cfg.json into Adbar\\Dot via dot(), pushes port, verifies add() preserves existing host, flattens to work/flat.json.",
    ))
    specs.append(_exec(
        "w30b-php-exec-002", "train", "adbario/php-dot-notation", DOT_NOTATION_FILES,
        {"work/state.json": '{"user":{"name":"Ada","token":"sec123"},"roles":["admin"]}\n'},
        """<?php
require_once __DIR__ . '/src/Dot.php';
require_once __DIR__ . '/src/helpers.php';

function run_task(string $workDir): array {
    $d = dot(json_decode(file_get_contents("$workDir/state.json"), true));
    $tok = $d->pull('user.token');
    $d->mergeRecursiveDistinct('user', ['name' => 'Grace', 'active' => true]);
    file_put_contents("$workDir/after.json", $d->toJson());
    echo "pulled=$tok has_token=" . ($d->has('user.token') ? '1' : '0') . "\\n";
    return ["pulled" => $tok, "has_token" => $d->has('user.token'), "user" => $d->get('user')];
}
""",
        ["work/after.json"],
        "object with keys `pulled` (string), `has_token` (bool), `user` (object)",
        "Pulls user.token, merges user fields via mergeRecursiveDistinct, writes JSON to work/after.json.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-001", "train", "adbario/php-dot-notation", DOT_NOTATION_FILES,
        "src/Dot.php",
        """        $value = $this->get($key, $default);
        $this->delete($key);

        return $value;""",
        """        $this->delete($key);
        $value = $this->get($key, $default);

        return $value;""",
        "In Adbar\\Dot::pull, `$this->delete($key)` ran before `$this->get($key, $default)`, always returning the default instead of the pulled value.",
        """<?php
require_once __DIR__ . '/src/Dot.php';
require_once __DIR__ . '/src/helpers.php';

$d = dot(['a' => ['b' => 'secret', 'c' => 1]]);
$val = $d->pull('a.b', 'missing');
if ($val !== 'secret' || $d->has('a.b') || $d->get('a.c') !== 1) {
    fwrite(STDERR, "Bad pull: val=" . json_encode($val) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-001\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-002", "train", "adbario/php-dot-notation", DOT_NOTATION_FILES,
        "src/Dot.php",
        """        foreach ($items as $key => $value) {
            if (is_array($value) && !empty($value)) {
                $flatten[] = $this->flatten($delimiter, $value, $prepend . $key . $delimiter);
            } else {
                $flatten[] = [$prepend . $key => $value];
            }
        }""",
        """        foreach ($items as $key => $value) {
            if (is_array($value) && !empty($value)) {
                $flatten[] = $this->flatten($delimiter, $value, $key . $delimiter);
            } else {
                $flatten[] = [$prepend . $key => $value];
            }
        }""",
        "In Adbar\\Dot::flatten, recursive calls dropped `$prepend`, losing outer ancestor prefixes for nesting depth >= 3.",
        """<?php
require_once __DIR__ . '/src/Dot.php';
require_once __DIR__ . '/src/helpers.php';

$d = dot(['a' => ['b' => ['c' => 42]]]);
$flat = $d->flatten();
if ($flat !== ['a.b.c' => 42]) {
    fwrite(STDERR, "Got: " . json_encode($flat) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-002\\n";
""",
    ))

    # 2. dflydev/dflydev-dot-access-data (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-003", "train", "dflydev/dflydev-dot-access-data", DFLYDEV_DOT_FILES,
        {"work/base.json": '{"svc":{"tags":["v1"],"retries":2}}\n'},
        """<?php
foreach (['Exception/DataException','Exception/InvalidPathException','Exception/MissingPathException','DataInterface','Util','Data'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $data = new Dflydev\\DotAccessData\\Data(json_decode(file_get_contents("$workDir/base.json"), true));
    $data->append('svc.tags', 'v2');
    $data->import(['svc' => ['tags' => ['v3'], 'retries' => 5]], Dflydev\\DotAccessData\\DataInterface::MERGE);
    $exported = $data->export();
    file_put_contents("$workDir/out.json", json_encode($exported));
    echo "tags=" . implode(',', $exported['svc']['tags']) . "\\n";
    return $exported;
}
""",
        ["work/out.json"],
        "object matching exported nested structure with key `svc` (`tags` array of strings, `retries` int)",
        "Uses Dflydev\\DotAccessData\\Data::append and import(MERGE) on work/base.json and exports to work/out.json.",
    ))
    specs.append(_exec(
        "w30b-php-exec-004", "train", "dflydev/dflydev-dot-access-data", DFLYDEV_DOT_FILES,
        {"work/defaults.json": '{"a":{"x":1,"y":2},"b":10}\n'},
        """<?php
foreach (['Exception/DataException','Exception/InvalidPathException','Exception/MissingPathException','DataInterface','Util','Data'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $data = new Dflydev\\DotAccessData\\Data(json_decode(file_get_contents("$workDir/defaults.json"), true));
    $data->import(['a' => ['x' => 99, 'z' => 3], 'b' => 20], Dflydev\\DotAccessData\\DataInterface::PRESERVE);
    $data->remove('a.y');
    $out = ["a" => $data->get('a'), "b" => $data->get('b'), "has_y" => $data->has('a.y')];
    file_put_contents("$workDir/preserved.json", json_encode($out));
    echo "x=" . $out['a']['x'] . " z=" . $out['a']['z'] . "\\n";
    return $out;
}
""",
        ["work/preserved.json"],
        "object with keys `a` (object), `b` (int), `has_y` (bool)",
        "Imports overlay in PRESERVE mode keeping existing keys intact, removes a.y, writes work/preserved.json.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-003", "train", "dflydev/dflydev-dot-access-data", DFLYDEV_DOT_FILES,
        "src/Util.php",
        """        return $mode === DataInterface::PRESERVE ? $to : $from;""",
        """        return $mode === DataInterface::PRESERVE ? $from : $to;""",
        "In Dflydev\\DotAccessData\\Util::mergeAssocArray, scalar conflict resolution returned `$from` on PRESERVE and `$to` on REPLACE, inverting both modes.",
        """<?php
foreach (['Exception/DataException','Exception/InvalidPathException','Exception/MissingPathException','DataInterface','Util','Data'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$d1 = new Dflydev\\DotAccessData\\Data(['k' => 'orig']);
$d1->import(['k' => 'new'], Dflydev\\DotAccessData\\DataInterface::PRESERVE);
$d2 = new Dflydev\\DotAccessData\\Data(['k' => 'orig']);
$d2->import(['k' => 'new'], Dflydev\\DotAccessData\\DataInterface::REPLACE);
if ($d1->get('k') !== 'orig' || $d2->get('k') !== 'new') {
    fwrite(STDERR, "Got d1=" . $d1->get('k') . " d2=" . $d2->get('k') . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-003\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-004", "train", "dflydev/dflydev-dot-access-data", DFLYDEV_DOT_FILES,
        "src/Data.php",
        """        if (!is_array($currentValue[$endKey])) {
            // Promote this key to an array.
            // TODO: Is this really what we want to do?
            $currentValue[$endKey] = [$currentValue[$endKey]];
        }""",
        """        if (!is_array($currentValue[$endKey])) {
            // Promote this key to an array.
            // TODO: Is this really what we want to do?
            $currentValue[$endKey] = [];
        }""",
        "In Dflydev\\DotAccessData\\Data::append, promoting an existing scalar value discarded it (`[]`) instead of wrapping it (`[$currentValue[$endKey]]`).",
        """<?php
foreach (['Exception/DataException','Exception/InvalidPathException','Exception/MissingPathException','DataInterface','Util','Data'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$d = new Dflydev\\DotAccessData\\Data(['tag' => 'first']);
$d->append('tag', 'second');
if ($d->get('tag') !== ['first', 'second']) {
    fwrite(STDERR, "Got: " . json_encode($d->get('tag')) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-004\\n";
""",
    ))

    # 3. spatie/regex (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-005", "train", "spatie/regex", SPATIE_REGEX_FILES,
        {"work/log.txt": "ERR-404 user=alice\nOK-200 user=bob\nERR-503 user=carol\n"},
        """<?php
foreach (['Exceptions/RegexFailed','Helpers/Arr','Helpers/Str','RegexResult','MatchResult','MatchAllResult','ReplaceResult','Regex'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $text = file_get_contents("$workDir/log.txt");
    $all = Spatie\\Regex\\Regex::matchAll('/ERR-(\\d+) user=(\\w+)/', $text);
    $hits = [];
    foreach ($all->results() as $m) {
        $hits[] = ["code" => (int) $m->group(1), "user" => $m->group(2)];
    }
    $firstMissing = Spatie\\Regex\\Regex::match('/WARN-(\\d+)/', $text)->resultOr('none');
    file_put_contents("$workDir/hits.json", json_encode($hits));
    echo "hits=" . count($hits) . "\\n";
    return ["hits" => $hits, "warn_fallback" => $firstMissing];
}
""",
        ["work/hits.json"],
        "object with keys `hits` (array of {code: int, user: string}) and `warn_fallback` (string)",
        "Extracts all ERR-<code> user=<name> matches from work/log.txt via Spatie\\Regex::matchAll and checks resultOr fallback.",
    ))
    specs.append(_exec(
        "w30b-php-exec-006", "train", "spatie/regex", SPATIE_REGEX_FILES,
        {"work/prices.txt": "apple=$10 banana=$25 cherry=$40\n"},
        """<?php
foreach (['Exceptions/RegexFailed','Helpers/Arr','Helpers/Str','RegexResult','MatchResult','MatchAllResult','ReplaceResult','Regex'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $line = trim(file_get_contents("$workDir/prices.txt"));
    $rep = Spatie\\Regex\\Regex::replace('/\\$(\\d+)/', function (Spatie\\Regex\\MatchResult $m) {
        return '$' . ((int) $m->group(1) * 2);
    }, $line, 2);
    file_put_contents("$workDir/updated.txt", $rep->result() . "\\n");
    echo "replaced=" . $rep->count() . "\\n";
    return ["result" => $rep->result(), "count" => $rep->count()];
}
""",
        ["work/updated.txt"],
        "object with keys `result` (string) and `count` (integer)",
        "Doubles first 2 dollar prices in work/prices.txt using Spatie\\Regex::replace with callable and limit=2.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-005", "train", "spatie/regex", SPATIE_REGEX_FILES,
        "src/MatchResult.php",
        """    public function resultOr(string $default): string
    {
        return $this->result() ?? $default;
    }""",
        """    public function resultOr(string $default): string
    {
        return $default;
    }""",
        "In Spatie\\Regex\\MatchResult::resultOr, the actual matched result was ignored and `$default` was unconditionally returned.",
        """<?php
foreach (['Exceptions/RegexFailed','Helpers/Arr','Helpers/Str','RegexResult','MatchResult','MatchAllResult','ReplaceResult','Regex'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$r1 = Spatie\\Regex\\Regex::match('/abc/', 'xxabcyy')->resultOr('fallback');
$r2 = Spatie\\Regex\\Regex::match('/zzz/', 'xxabcyy')->resultOr('fallback');
if ($r1 !== 'abc' || $r2 !== 'fallback') {
    fwrite(STDERR, "Got r1=$r1 r2=$r2\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-005\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-006", "train", "spatie/regex", SPATIE_REGEX_FILES,
        "src/ReplaceResult.php",
        """        $result = preg_replace($pattern, $replacement, $subject, $limit, $count);

        return [$result, $count];""",
        """        $result = preg_replace($pattern, $replacement, $subject, 1, $count);

        return [$result, $count];""",
        "In Spatie\\Regex\\ReplaceResult::doReplacement, `$limit` was hardcoded to `1`, preventing multi-match replacements.",
        """<?php
foreach (['Exceptions/RegexFailed','Helpers/Arr','Helpers/Str','RegexResult','MatchResult','MatchAllResult','ReplaceResult','Regex'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$r = Spatie\\Regex\\Regex::replace('/a/', 'X', 'abaca');
if ($r->result() !== 'XbXcX' || $r->count() !== 3) {
    fwrite(STDERR, "Got result=" . $r->result() . " count=" . $r->count() . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-006\\n";
""",
    ))

    # 4. spatie/once (1 exec + 1 bugfix)
    specs.append(_exec(
        "w30b-php-exec-007", "train", "spatie/once", SPATIE_ONCE_FILES,
        {"work/nums.txt": "5\n9\n"},
        """<?php
foreach (['Backtrace','Cache','functions'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

class CounterBox {
    public int $calls = 0;
    public function compute(int $x): int {
        return once(function () use ($x) {
            $this->calls++;
            return $x * $x;
        });
    }
}

function run_task(string $workDir): array {
    $nums = array_map('intval', file("$workDir/nums.txt", FILE_IGNORE_NEW_LINES));
    $box = new CounterBox();
    $v1 = $box->compute($nums[0]);
    $v2 = $box->compute($nums[0]);
    $v3 = $box->compute($nums[1]);
    Spatie\\Once\\Cache::getInstance()->flush();
    $v4 = $box->compute($nums[0]);
    file_put_contents("$workDir/calls.txt", "calls={$box->calls}\\n");
    echo "calls={$box->calls} vals=$v1,$v2,$v3,$v4\\n";
    return ["values" => [$v1, $v2, $v3, $v4], "calls" => $box->calls];
}
""",
        ["work/calls.txt"],
        "object with keys `values` (array of 4 ints) and `calls` (int)",
        "Memoizes CounterBox::compute per object/arguments using spatie/once, verifies cache hit and post-flush recompute.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-007", "train", "spatie/once", SPATIE_ONCE_FILES,
        "src/Cache.php",
        """    public function has(object $object, string $backtraceHash): bool
    {
        if (! isset($this->values[$object])) {

            return false;
        }

        return array_key_exists($backtraceHash, $this->values[$object]);
    }""",
        """    public function has(object $object, string $backtraceHash): bool
    {
        if (! isset($this->values[$object])) {

            return false;
        }

        return isset($this->values[$object][$backtraceHash]);
    }""",
        "In Spatie\\Once\\Cache::has, `isset()` returned false for cached `null` values instead of `array_key_exists()`, causing closures returning `null` to re-execute on every call.",
        """<?php
foreach (['Backtrace','Cache','functions'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

class NullableLookup {
    public int $runs = 0;
    public function find(): ?string {
        return once(function () {
            $this->runs++;
            return null;
        });
    }
}

$obj = new NullableLookup();
$obj->find();
$obj->find();
$obj->find();
if ($obj->runs !== 1) {
    fwrite(STDERR, "Expected 1 run for cached null, got {$obj->runs}\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-007\\n";
""",
    ))

    # 5. spatie/color (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-008", "train", "spatie/color", SPATIE_COLOR_CONTRAST_FILES,
        {"work/colors.txt": "#ff8000\n#000000\n#ffffff\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Spatie\\\\Color\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

function run_task(string $workDir): array {
    $hexes = file("$workDir/colors.txt", FILE_IGNORE_NEW_LINES);
    $orange = Spatie\\Color\\Hex::fromString($hexes[0]);
    $black = Spatie\\Color\\Hex::fromString($hexes[1]);
    $white = Spatie\\Color\\Hex::fromString($hexes[2]);
    $rgb = (string) $orange->toRgb();
    $ratioBW = Spatie\\Color\\Contrast::ratio($black, $white);
    $ratioOB = Spatie\\Color\\Contrast::ratio($orange, $black);
    file_put_contents("$workDir/color.txt", "$rgb\\nBW=$ratioBW\\nOB=$ratioOB\\n");
    echo "rgb=$rgb bw=$ratioBW\\n";
    return ["rgb" => $rgb, "bw_contrast" => $ratioBW, "orange_black_contrast" => $ratioOB];
}
""",
        ["work/color.txt"],
        "object with keys `rgb` (string), `bw_contrast` (float), `orange_black_contrast` (float)",
        "Converts #ff8000 to RGB and computes WCAG contrast ratios via Spatie\\Color\\Contrast.",
    ))
    specs.append(_exec(
        "w30b-php-exec-009", "train", "spatie/color", SPATIE_COLOR_CMYK_FILES,
        {"work/cmyk.txt": "0.0,0.5,1.0,0.0\n0.2,0.0,0.4,0.5\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Spatie\\\\Color\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

function run_task(string $workDir): array {
    $out = [];
    foreach (file("$workDir/cmyk.txt", FILE_IGNORE_NEW_LINES) as $ln) {
        [$c, $m, $y, $k] = array_map('floatval', explode(',', $ln));
        $rgb = Spatie\\Color\\Convert::cmykValueToRgb($c, $m, $y, $k);
        $hex = (string) (new Spatie\\Color\\Rgb($rgb[0], $rgb[1], $rgb[2]))->toHex();
        $out[] = ["rgb" => $rgb, "hex" => $hex];
    }
    file_put_contents("$workDir/converted.json", json_encode($out));
    echo "converted=" . count($out) . "\\n";
    return ["items" => $out];
}
""",
        ["work/converted.json"],
        "object with key `items` (array of {rgb: [r,g,b], hex: string})",
        "Converts CMYK tuples from work/cmyk.txt to RGB and Hex via Spatie\\Color\\Convert and Rgb::toHex.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-008", "train", "spatie/color", SPATIE_COLOR_CONTRAST_FILES,
        "src/Contrast.php",
        """        return round(
            ($l1 > $l2)
                ? ($l1 + 0.05) / ($l2 + 0.05)
                : ($l2 + 0.05) / ($l1 + 0.05),
            2
        );""",
        """        return round(
            ($l1 < $l2)
                ? ($l1 + 0.05) / ($l2 + 0.05)
                : ($l2 + 0.05) / ($l1 + 0.05),
            2
        );""",
        "In Spatie\\Color\\Contrast::ratio, the luminance comparison was flipped (`<` instead of `>`), dividing darker by lighter and returning ratios <= 1.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Spatie\\\\Color\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

$r = Spatie\\Color\\Contrast::ratio(Spatie\\Color\\Hex::fromString('#000000'), Spatie\\Color\\Hex::fromString('#ffffff'));
if (abs($r - 21.0) > 0.01) {
    fwrite(STDERR, "Expected 21.0, got $r\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-008\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-009", "train", "spatie/color", SPATIE_COLOR_CMYK_FILES,
        "src/Convert.php",
        """        return [
            (int) (255 * (1 - $cyan) * (1 - $key)),
            (int) (255 * (1 - $magenta) * (1 - $key)),
            (int) (255 * (1 - $yellow) * (1 - $key)),
        ];""",
        """        return [
            (int) (255 * (1 - $cyan) * (1 - $key)),
            (int) (255 * (1 - $yellow) * (1 - $key)),
            (int) (255 * (1 - $magenta) * (1 - $key)),
        ];""",
        "In Spatie\\Color\\Convert::cmykValueToRgb, green and blue channels swapped `$magenta` and `$yellow`.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Spatie\\\\Color\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

// Pure magenta (0,1,0,0) -> RGB(255, 0, 255)
$rgb = Spatie\\Color\\Convert::cmykValueToRgb(0.0, 1.0, 0.0, 0.0);
if ($rgb !== [255, 0, 255]) {
    fwrite(STDERR, "Expected [255,0,255], got " . json_encode($rgb) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-009\\n";
""",
    ))

    # 6. sebastianbergmann/diff (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-010", "train", "sebastianbergmann/diff", SEB_DIFF_FILES,
        {"work/old.txt": "line1\nline2\nline3\n", "work/new.txt": "line1\nline2_mod\nline3\nline4\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'SebastianBergmann\\\\Diff\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 23)) . '.php';
    }
});

function run_task(string $workDir): array {
    $from = file_get_contents("$workDir/old.txt");
    $to = file_get_contents("$workDir/new.txt");
    $differ = new SebastianBergmann\\Diff\\Differ(new SebastianBergmann\\Diff\\Output\\DiffOnlyOutputBuilder("--- Original\\n+++ New\\n"));
    $out = $differ->diff($from, $to);
    file_put_contents("$workDir/patch.diff", $out);
    $raw = $differ->diffToArray($from, $to);
    $added = count(array_filter($raw, fn($e) => $e[1] === SebastianBergmann\\Diff\\Differ::ADDED));
    $removed = count(array_filter($raw, fn($e) => $e[1] === SebastianBergmann\\Diff\\Differ::REMOVED));
    echo "added=$added removed=$removed\\n";
    return ["added" => $added, "removed" => $removed, "total_ops" => count($raw)];
}
""",
        ["work/patch.diff"],
        "object with keys `added` (int), `removed` (int), `total_ops` (int)",
        "Computes diff between work/old.txt and work/new.txt using Differ + MyersDiff + DiffOnlyOutputBuilder.",
    ))
    specs.append(_exec(
        "w30b-php-exec-011", "train", "sebastianbergmann/diff", SEB_DIFF_FILES,
        {"work/sample.patch": "--- a/app.php\n+++ b/app.php\n@@ -1,3 +1,3 @@\n alpha\n-beta\n+BETA\n gamma\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'SebastianBergmann\\\\Diff\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 23)) . '.php';
    }
});

function run_task(string $workDir): array {
    $parser = new SebastianBergmann\\Diff\\Parser();
    $diffs = $parser->parse(file_get_contents("$workDir/sample.patch"));
    $d = $diffs[0];
    $chunk = $d->chunks()[0];
    $summary = [];
    foreach ($chunk->lines() as $ln) {
        $summary[] = ["type" => $ln->type(), "content" => $ln->content()];
    }
    file_put_contents("$workDir/parsed_diff.json", json_encode($summary));
    echo "from=" . $d->from() . " to=" . $d->to() . " lines=" . count($summary) . "\\n";
    return ["from" => $d->from(), "to" => $d->to(), "start" => $chunk->start(), "end" => $chunk->end(), "lines" => $summary];
}
""",
        ["work/parsed_diff.json"],
        "object with keys `from` (string), `to` (string), `start` (int), `end` (int), `lines` (array of {type: int, content: string})",
        "Parses unified diff work/sample.patch via SebastianBergmann\\Diff\\Parser into Diff/Chunk/Line objects.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-010", "train", "sebastianbergmann/diff", SEB_DIFF_FILES,
        "src/Parser.php",
        """                    if ($marker !== '+' && $marker !== '\\\\') {
                        $fromLinesLeft--;
                    }

                    if ($marker !== '-' && $marker !== '\\\\') {
                        $toLinesLeft--;
                    }""",
        """                    if ($marker !== '-' && $marker !== '\\\\') {
                        $fromLinesLeft--;
                    }

                    if ($marker !== '+' && $marker !== '\\\\') {
                        $toLinesLeft--;
                    }""",
        "In SebastianBergmann\\Diff\\Parser::parse, `$fromLinesLeft` and `$toLinesLeft` decrement conditions swapped `'+'` and `'-'`, miscounting chunk lines when insertions != deletions.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'SebastianBergmann\\\\Diff\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 23)) . '.php';
    }
});

$patch = "--- a/f.txt\\n+++ b/f.txt\\n@@ -1,1 +1,4 @@\\n-old\\n+n1\\n+n2\\n+n3\\n+n4\\n--- a/g.txt\\n+++ b/g.txt\\n@@ -1,1 +1,1 @@\\n-x\\n+y\\n";
$diffs = (new SebastianBergmann\\Diff\\Parser())->parse($patch);
if (count($diffs) !== 2 || count($diffs[0]->chunks()[0]->lines()) !== 5 || $diffs[1]->from() !== 'a/g.txt') {
    fwrite(STDERR, "Expected 2 file diffs and 5 lines in first chunk, got diffs=" . count($diffs) . " lines0=" . count($diffs[0]->chunks()[0]->lines()) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-010\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-011", "train", "sebastianbergmann/diff", SEB_DIFF_FILES,
        "src/Differ.php",
        """        foreach ($start as $token) {
            $diff[] = [$token, self::OLD];
        }

        foreach ((new MyersDiff)->calculate(array_values($from), array_values($to)) as $entry) {
            $diff[] = $entry;
        }

        foreach ($end as $token) {
            $diff[] = [$token, self::OLD];
        }""",
        """        foreach ($start as $token) {
            $diff[] = [$token, self::OLD];
        }

        foreach ((new MyersDiff)->calculate(array_values($from), array_values($to)) as $entry) {
            $diff[] = $entry;
        }

        foreach ($end as $token) {
            $diff[] = [$token, self::ADDED];
        }""",
        "In SebastianBergmann\\Diff\\Differ::diffToArray, unchanged common suffix lines `$end` were tagged as `self::ADDED` instead of `self::OLD`.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'SebastianBergmann\\\\Diff\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 23)) . '.php';
    }
});

$differ = new SebastianBergmann\\Diff\\Differ(new SebastianBergmann\\Diff\\Output\\DiffOnlyOutputBuilder());
$arr = $differ->diffToArray("a\\nb\\nsame\\n", "a\\nc\\nsame\\n");
$last = end($arr);
if ($last !== ["same\\n", SebastianBergmann\\Diff\\Differ::OLD]) {
    fwrite(STDERR, "Unexpected suffix entry: " . json_encode($last) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-011\\n";
""",
    ))

    # 7. firebase/php-jwt (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-012", "train", "firebase/php-jwt", PHP_JWT_FILES,
        {"work/payload.json": '{"iss":"demo","sub":"u99","iat":1700000000,"exp":1700003600}\n'},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Firebase\\\\JWT\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

function run_task(string $workDir): array {
    $secret = 'super-secret-hmac-key-32-bytes!!';
    Firebase\\JWT\\JWT::$timestamp = 1700000100;
    $payload = json_decode(file_get_contents("$workDir/payload.json"), true);
    $jwt = Firebase\\JWT\\JWT::encode($payload, $secret, 'HS256');
    file_put_contents("$workDir/token.jwt", $jwt . "\\n");
    $decoded = (array) Firebase\\JWT\\JWT::decode($jwt, new Firebase\\JWT\\Key($secret, 'HS256'));
    echo "segments=" . count(explode('.', $jwt)) . " sub=" . $decoded['sub'] . "\\n";
    return ["segments" => count(explode('.', $jwt)), "decoded" => $decoded];
}
""",
        ["work/token.jwt"],
        "object with keys `segments` (int) and `decoded` (object with iss, sub, iat, exp)",
        "Signs work/payload.json with HS256 using Firebase\\JWT\\JWT at fixed timestamp 1700000100 and verifies decode.",
    ))
    specs.append(_exec(
        "w30b-php-exec-013", "train", "firebase/php-jwt", PHP_JWT_FILES,
        {"work/cases.json": '[{"sub":"ok","exp":1700000200},{"sub":"grace","exp":1700000090},{"sub":"expired","exp":1700000000}]\n'},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Firebase\\\\JWT\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

function run_task(string $workDir): array {
    $secret = 'another-hmac-key-32-bytes-long!!';
    Firebase\\JWT\\JWT::$timestamp = 1700000100;
    Firebase\\JWT\\JWT::$leeway = 20;
    $cases = json_decode(file_get_contents("$workDir/cases.json"), true);
    $results = [];
    foreach ($cases as $c) {
        $tok = Firebase\\JWT\\JWT::encode($c, $secret, 'HS256');
        try {
            $dec = Firebase\\JWT\\JWT::decode($tok, new Firebase\\JWT\\Key($secret, 'HS256'));
            $results[$c['sub']] = 'valid';
        } catch (Firebase\\JWT\\ExpiredException $e) {
            $results[$c['sub']] = 'expired';
        }
    }
    file_put_contents("$workDir/check.json", json_encode($results));
    echo "valid=" . count(array_filter($results, fn($v) => $v === 'valid')) . "\\n";
    return $results;
}
""",
        ["work/check.json"],
        "object mapping `ok`, `grace`, `expired` to `'valid'` or `'expired'`",
        "Tests JWT expiration and 20s leeway across 3 payloads at fixed timestamp 1700000100.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-012", "train", "firebase/php-jwt", PHP_JWT_FILES,
        "src/JWT.php",
        """        // Check if this token has expired.
        if (isset($payload->exp) && ($timestamp - static::$leeway) >= $payload->exp) {""",
        """        // Check if this token has expired.
        if (isset($payload->exp) && ($timestamp + static::$leeway) >= $payload->exp) {""",
        "In Firebase\\JWT\\JWT::decode, `$leeway` was added instead of subtracted from `$timestamp`, rejecting valid tokens within the leeway grace window.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Firebase\\\\JWT\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

$secret = 'unit-test-secret-key-32-bytes!!!';
Firebase\\JWT\\JWT::$timestamp = 1000;
Firebase\\JWT\\JWT::$leeway = 30;
$tok = Firebase\\JWT\\JWT::encode(['sub' => 'u1', 'exp' => 980], $secret, 'HS256');
$dec = Firebase\\JWT\\JWT::decode($tok, new Firebase\\JWT\\Key($secret, 'HS256'));
if ($dec->sub !== 'u1') {
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-012\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-013", "train", "firebase/php-jwt", PHP_JWT_FILES,
        "src/JWT.php",
        """        if (!self::verify("{$headb64}.{$bodyb64}", $sig, $key->getKeyMaterial(), $header->alg)) {
            throw new SignatureInvalidException('Signature verification failed');
        }""",
        """        if (self::verify("{$headb64}.{$bodyb64}", $sig, $key->getKeyMaterial(), $header->alg)) {
            throw new SignatureInvalidException('Signature verification failed');
        }""",
        "In Firebase\\JWT\\JWT::decode, the `!` negation on `self::verify(...)` was removed, rejecting valid signatures and accepting forged ones.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Firebase\\\\JWT\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 13)) . '.php';
    }
});

$secret = 'unit-test-secret-key-32-bytes!!!';
$other  = 'wrong-test-secret-key-32-bytes!!';
$tok = Firebase\\JWT\\JWT::encode(['sub' => 'ok'], $secret, 'HS256');
$dec = Firebase\\JWT\\JWT::decode($tok, new Firebase\\JWT\\Key($secret, 'HS256'));
if ($dec->sub !== 'ok') exit(1);
$rejected = false;
try {
    Firebase\\JWT\\JWT::decode($tok, new Firebase\\JWT\\Key($other, 'HS256'));
} catch (Firebase\\JWT\\SignatureInvalidException $e) {
    $rejected = true;
}
if (!$rejected) {
    fwrite(STDERR, "Invalid signature was not rejected!\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-013\\n";
""",
    ))

    # 8. dragonmantank/cron-expression (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-014", "train", "dragonmantank/cron-expression", CRON_FILES,
        {"work/exprs.txt": "*/15\n10-20/5\nJAN,JUN,DEC\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Cron\\\\')) {
        require_once __DIR__ . '/src/Cron/' . str_replace('\\\\', '/', substr($cls, 5)) . '.php';
    }
});

function run_task(string $workDir): array {
    $lines = file("$workDir/exprs.txt", FILE_IGNORE_NEW_LINES);
    $minField = new Cron\\MinutesField();
    $monField = new Cron\\MonthField();
    $r1 = $minField->getRangeForExpression($lines[0], 59);
    $r2 = $minField->getRangeForExpression($lines[1], 59);
    $dt = new DateTimeImmutable('2026-06-15 10:30:00', new DateTimeZone('UTC'));
    $satMin = $minField->isSatisfiedBy($dt, $lines[0], false);
    $satMon = $monField->isSatisfiedBy($dt, $lines[2], false);
    file_put_contents("$workDir/ranges.json", json_encode(["r1" => $r1, "r2" => $r2]));
    echo "satMin=" . ($satMin ? 'true' : 'false') . " satMon=" . ($satMon ? 'true' : 'false') . "\\n";
    return ["r1" => $r1, "r2" => $r2, "sat_min" => $satMin, "sat_mon" => $satMon];
}
""",
        ["work/ranges.json"],
        "object with keys `r1` (array of ints), `r2` (array of ints), `sat_min` (bool), `sat_mon` (bool)",
        "Evaluates Cron\\MinutesField and MonthField expressions from work/exprs.txt on 2026-06-15 10:30:00 UTC.",
    ))
    specs.append(_exec(
        "w30b-php-exec-015", "train", "dragonmantank/cron-expression", CRON_FILES,
        {"work/start.txt": "2026-03-10 09:17:00\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Cron\\\\')) {
        require_once __DIR__ . '/src/Cron/' . str_replace('\\\\', '/', substr($cls, 5)) . '.php';
    }
});

function run_task(string $workDir): array {
    $ts = trim(file_get_contents("$workDir/start.txt"));
    $d1 = new DateTimeImmutable($ts, new DateTimeZone('UTC'));
    (new Cron\\MinutesField())->increment($d1, false, '0,15,30,45');
    $d2 = new DateTimeImmutable($ts, new DateTimeZone('UTC'));
    (new Cron\\MonthField())->increment($d2, false);
    $d3 = new DateTimeImmutable($ts, new DateTimeZone('UTC'));
    (new Cron\\MonthField())->increment($d3, true);
    $out = [
        "next_quarter_min" => $d1->format('Y-m-d H:i'),
        "next_month" => $d2->format('Y-m-d H:i'),
        "prev_month" => $d3->format('Y-m-d H:i'),
    ];
    file_put_contents("$workDir/advanced.json", json_encode($out));
    echo $out['next_quarter_min'] . " | " . $out['next_month'] . "\\n";
    return $out;
}
""",
        ["work/advanced.json"],
        "object with keys `next_quarter_min`, `next_month`, `prev_month` (timestamp strings)",
        "Advances UTC DateTimeImmutable using MinutesField::increment and MonthField::increment (forward and inverted).",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-014", "train", "dragonmantank/cron-expression", CRON_FILES,
        "src/Cron/MonthField.php",
        """        if (! $invert) {
            $date = $date->modify('first day of next month');
            $date = $date->setTime(0, 0);
        } else {
            $date = $date->modify('last day of previous month');
            $date = $date->setTime(23, 59);
        }""",
        """        if (! $invert) {
            $date = $date->modify('first day of next month');
            $date = $date->setTime(23, 59);
        } else {
            $date = $date->modify('last day of previous month');
            $date = $date->setTime(0, 0);
        }""",
        "In Cron\\MonthField::increment, forward and inverted time resets were swapped (23:59 vs 00:00).",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Cron\\\\')) {
        require_once __DIR__ . '/src/Cron/' . str_replace('\\\\', '/', substr($cls, 5)) . '.php';
    }
});

$mf = new Cron\\MonthField();
$d1 = new DateTimeImmutable('2026-04-15 12:30:00', new DateTimeZone('UTC'));
$mf->increment($d1, false);
$d2 = new DateTimeImmutable('2026-04-15 12:30:00', new DateTimeZone('UTC'));
$mf->increment($d2, true);
if ($d1->format('Y-m-d H:i') !== '2026-05-01 00:00' || $d2->format('Y-m-d H:i') !== '2026-03-31 23:59') {
    fwrite(STDERR, "Got d1=" . $d1->format('Y-m-d H:i') . " d2=" . $d2->format('Y-m-d H:i') . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-014\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-015", "train", "dragonmantank/cron-expression", CRON_FILES,
        "src/Cron/MonthField.php",
        """        $value = $this->convertLiterals($value);

        return $this->isSatisfied((int) $date->format('m'), $value);""",
        """        return $this->isSatisfied((int) $date->format('m'), $value);""",
        "In Cron\\MonthField::isSatisfiedBy, `$this->convertLiterals($value)` was dropped so literal month names like `MAR` or `JAN-JUN` failed to match.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Cron\\\\')) {
        require_once __DIR__ . '/src/Cron/' . str_replace('\\\\', '/', substr($cls, 5)) . '.php';
    }
});

$mf = new Cron\\MonthField();
$dt = new DateTimeImmutable('2026-03-15 00:00:00', new DateTimeZone('UTC'));
if (!$mf->isSatisfiedBy($dt, 'MAR', false) || !$mf->isSatisfiedBy($dt, 'FEB-APR', false)) {
    fwrite(STDERR, "Literal month match failed!\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-015\\n";
""",
    ))

    # 9. nikic/FastRoute (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-016", "train", "nikic/FastRoute", FASTROUTE_PARSER_FILES,
        {"work/routes.txt": "/users/{id:\\d+}[/{action}]\n/static/health\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'FastRoute\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 10)) . '.php';
    }
});

function run_task(string $workDir): array {
    $parser = new FastRoute\\RouteParser\\Std();
    $lines = file("$workDir/routes.txt", FILE_IGNORE_NEW_LINES);
    $parsed = [];
    foreach ($lines as $rt) {
        $parsed[$rt] = $parser->parse($rt);
    }
    file_put_contents("$workDir/parsed_routes.json", json_encode($parsed));
    echo "variants=" . count($parsed[$lines[0]]) . "\\n";
    return ["parsed" => $parsed, "first_variant_count" => count($parsed[$lines[0]])];
}
""",
        ["work/parsed_routes.json"],
        "object with keys `parsed` (object mapping route pattern to array of parsed route variants) and `first_variant_count` (int)",
        "Parses route templates with optional segments from work/routes.txt via FastRoute\\RouteParser\\Std.",
    ))
    specs.append(_exec(
        "w30b-php-exec-017", "train", "nikic/FastRoute", FASTROUTE_DISPATCH_FILES,
        {"work/requests.txt": "GET /items/42\nHEAD /items/42\nPOST /items/42\nGET /missing\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'FastRoute\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 10)) . '.php';
    }
});

function run_task(string $workDir): array {
    $parser = new FastRoute\\RouteParser\\Std();
    $gen = new FastRoute\\DataGenerator\\GroupCountBased();
    foreach ($parser->parse('/items/{id:\\d+}') as $rd) {
        $gen->addRoute('GET', $rd, 'show_item');
    }
    $dispatcher = new FastRoute\\Dispatcher\\GroupCountBased($gen->getData());
    $out = [];
    foreach (file("$workDir/requests.txt", FILE_IGNORE_NEW_LINES) as $ln) {
        [$method, $uri] = explode(' ', $ln, 2);
        $r = $dispatcher->dispatch($method, $uri);
        if ($r instanceof FastRoute\\Dispatcher\\Result\\Matched) {
            $out[] = ["req" => $ln, "status" => "matched", "handler" => $r->handler, "vars" => $r->variables];
        } elseif ($r instanceof FastRoute\\Dispatcher\\Result\\MethodNotAllowed) {
            $out[] = ["req" => $ln, "status" => "method_not_allowed", "allowed" => $r->allowedMethods];
        } else {
            $out[] = ["req" => $ln, "status" => "not_matched"];
        }
    }
    file_put_contents("$workDir/dispatch.json", json_encode($out));
    echo "dispatched=" . count($out) . "\\n";
    return ["results" => $out];
}
""",
        ["work/dispatch.json"],
        "object with key `results` (array of dispatch outcome objects in request order)",
        "Compiles route table via GroupCountBased DataGenerator and dispatches GET/HEAD/POST/missing requests from work/requests.txt.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-016", "train", "nikic/FastRoute", FASTROUTE_PARSER_FILES,
        "src/RouteParser/Std.php",
        """        if ($numOptionals !== count($segments) - 1) {""",
        """        if ($numOptionals !== count($segments)) {""",
        "In FastRoute\\RouteParser\\Std::parse, comparing `$numOptionals !== count($segments)` instead of `count($segments) - 1` caused every valid route (including routes with 0 or 1 optional segment) to throw BadRouteException.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'FastRoute\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 10)) . '.php';
    }
});

$p = new FastRoute\\RouteParser\\Std();
$r = $p->parse('/user/{id:\\d+}[/{name}]');
if (count($r) !== 2) {
    fwrite(STDERR, "Expected 2 variants, got " . count($r) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-016\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-017", "train", "nikic/FastRoute", FASTROUTE_DISPATCH_FILES,
        "src/Dispatcher/RegexBasedAbstract.php",
        """        // For HEAD requests, attempt fallback to GET
        if ($httpMethod === 'HEAD') {""",
        """        // For HEAD requests, attempt fallback to GET
        if ($httpMethod === 'OPTIONS') {""",
        "In FastRoute\\Dispatcher\\RegexBasedAbstract::dispatch, HEAD fallback checked `$httpMethod === 'OPTIONS'` instead of `'HEAD'`, breaking HEAD-to-GET route matching.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'FastRoute\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 10)) . '.php';
    }
});

$parser = new FastRoute\\RouteParser\\Std();
$gen = new FastRoute\\DataGenerator\\GroupCountBased();
foreach ($parser->parse('/health') as $rd) {
    $gen->addRoute('GET', $rd, 'health_ok');
}
$disp = new FastRoute\\Dispatcher\\GroupCountBased($gen->getData());
$res = $disp->dispatch('HEAD', '/health');
if (!($res instanceof FastRoute\\Dispatcher\\Result\\Matched) || $res->handler !== 'health_ok') {
    fwrite(STDERR, "Expected HEAD /health to fall back to GET handler\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-017\\n";
""",
    ))

    # 10. composer/semver (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-018", "train", "composer/semver", SEMVER_FILES,
        {"work/pairs.txt": "1.2.3,1.2.4\n2.0.0,2.0.0-alpha.1\n1.10.0,1.2.0\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Composer\\\\Semver\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 16)) . '.php';
    }
});

function run_task(string $workDir): array {
    $rows = [];
    foreach (file("$workDir/pairs.txt", FILE_IGNORE_NEW_LINES) as $ln) {
        [$a, $b] = explode(',', $ln);
        $rows[] = [
            "a" => $a,
            "b" => $b,
            "gt" => Composer\\Semver\\Comparator::greaterThan($a, $b),
            "lt" => Composer\\Semver\\Comparator::lessThan($a, $b),
            "eq" => Composer\\Semver\\Comparator::equalTo($a, $b),
        ];
    }
    file_put_contents("$workDir/cmp.json", json_encode($rows));
    echo "pairs=" . count($rows) . "\\n";
    return ["comparisons" => $rows];
}
""",
        ["work/cmp.json"],
        "object with key `comparisons` (array of {a, b, gt, lt, eq})",
        "Compares version pairs from work/pairs.txt using Composer\\Semver\\Comparator.",
    ))
    specs.append(_exec(
        "w30b-php-exec-019", "train", "composer/semver", SEMVER_FILES,
        {"work/versions.txt": "1.0.0.0\n1.5.0.0\n2.0.0.0\n2.1.0.0\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Composer\\\\Semver\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 16)) . '.php';
    }
});

function run_task(string $workDir): array {
    $range = new Composer\\Semver\\Constraint\\MultiConstraint([
        new Composer\\Semver\\Constraint\\Constraint('>=', '1.2.0.0'),
        new Composer\\Semver\\Constraint\\Constraint('<', '2.0.0.0'),
    ], true);
    $matched = [];
    foreach (file("$workDir/versions.txt", FILE_IGNORE_NEW_LINES) as $v) {
        if ($range->matches(new Composer\\Semver\\Constraint\\Constraint('==', $v))) {
            $matched[] = $v;
        }
    }
    file_put_contents("$workDir/matched.txt", implode("\\n", $matched) . "\\n");
    echo "matched=" . count($matched) . "\\n";
    return ["matched" => $matched, "constraint_str" => (string) $range];
}
""",
        ["work/matched.txt"],
        "object with keys `matched` (array of version strings) and `constraint_str` (string)",
        "Filters versions in work/versions.txt against conjunctive MultiConstraint (>=1.2.0.0, <2.0.0.0).",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-018", "train", "composer/semver", SEMVER_FILES,
        "src/Comparator.php",
        """    public static function greaterThan($version1, $version2)
    {
        return self::compare($version1, '>', $version2);
    }""",
        """    public static function greaterThan($version1, $version2)
    {
        return self::compare($version1, '>=', $version2);
    }""",
        "In Composer\\Semver\\Comparator::greaterThan, operator `'>='` was used instead of `'>'`, making equal versions return true for strict greater-than.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Composer\\\\Semver\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 16)) . '.php';
    }
});

if (Composer\\Semver\\Comparator::greaterThan('1.2.0', '1.2.0')) {
    fwrite(STDERR, "1.2.0 must not be greaterThan 1.2.0\\n");
    exit(1);
}
if (!Composer\\Semver\\Comparator::greaterThan('1.2.1', '1.2.0')) {
    fwrite(STDERR, "1.2.1 must be greaterThan 1.2.0\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-018\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-019", "train", "composer/semver", SEMVER_FILES,
        "src/Comparator.php",
        """    public static function lessThan($version1, $version2)
    {
        return self::compare($version1, '<', $version2);
    }""",
        """    public static function lessThan($version1, $version2)
    {
        return self::compare($version1, '<=', $version2);
    }""",
        "In Composer\\Semver\\Comparator::lessThan, operator `'<='` was used instead of `'<'`, returning true for equal versions.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Composer\\\\Semver\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 16)) . '.php';
    }
});

if (Composer\\Semver\\Comparator::lessThan('3.0.0', '3.0.0')) {
    fwrite(STDERR, "3.0.0 must not be lessThan 3.0.0\\n");
    exit(1);
}
if (!Composer\\Semver\\Comparator::lessThan('2.9.9', '3.0.0')) {
    fwrite(STDERR, "2.9.9 must be lessThan 3.0.0\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-019\\n";
""",
    ))

    # 11. sabre-io/event (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-020", "train", "sabre-io/event", SABRE_EMITTER_FILES,
        {"work/events.txt": "boot\nping\n"},
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Sabre\\\\Event\\\\')) {
        require_once __DIR__ . '/lib/' . str_replace('\\\\', '/', substr($cls, 12)) . '.php';
    }
});

function run_task(string $workDir): array {
    $em = new Sabre\\Event\\Emitter();
    $trace = [];
    $em->on('boot', function ($x) use (&$trace) { $trace[] = "low:$x"; }, 200);
    $em->on('boot', function ($x) use (&$trace) { $trace[] = "high:$x"; }, 50);
    $em->on('ping', function ($x) use (&$trace) { $trace[] = "stop:$x"; return false; }, 10);
    $em->on('ping', function ($x) use (&$trace) { $trace[] = "never:$x"; }, 20);
    $res = [];
    foreach (file("$workDir/events.txt", FILE_IGNORE_NEW_LINES) as $ev) {
        $res[$ev] = $em->emit($ev, ['ok']);
    }
    file_put_contents("$workDir/trace.txt", implode("\\n", $trace) . "\\n");
    echo "events=" . count($trace) . "\\n";
    return ["trace" => $trace, "results" => $res];
}
""",
        ["work/trace.txt"],
        "object with keys `trace` (array of strings) and `results` (object mapping event name to bool)",
        "Dispatches prioritized listeners via Sabre\\Event\\Emitter and halts propagation when a listener returns false.",
    ))
    specs.append(_exec(
        "w30b-php-exec-021", "train", "sabre-io/event", SABRE_PROMISE_FILES,
        {"work/val.txt": "12\n"},
        """<?php
require_once __DIR__ . '/lib/Loop/functions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Sabre\\\\Event\\\\')) {
        require_once __DIR__ . '/lib/' . str_replace('\\\\', '/', substr($cls, 12)) . '.php';
    }
});

function run_task(string $workDir): array {
    $n = (int) trim(file_get_contents("$workDir/val.txt"));
    $p = new Sabre\\Event\\Promise();
    $final = null;
    $p->then(fn($v) => $v + 8)->then(fn($v) => $v * 3)->then(function ($v) use (&$final) { $final = $v; });
    $p->fulfill($n);
    Sabre\\Event\\Loop\\run();
    file_put_contents("$workDir/promise.txt", (string) $final . "\\n");
    echo "final=$final\\n";
    return ["final" => $final, "state" => $p->state];
}
""",
        ["work/promise.txt"],
        "object with keys `final` (int) and `state` (int)",
        "Chains Sabre\\Event\\Promise::then transformations, fulfills with 12 from work/val.txt, and drives Sabre\\Event\\Loop\\run().",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-020", "train", "sabre-io/event", SABRE_EMITTER_FILES,
        "lib/EmitterTrait.php",
        """            foreach ($this->listeners($eventName) as $listener) {
                $result = \\call_user_func_array($listener, $arguments);
                if (false === $result) {
                    return false;
                }
            }""",
        """            foreach ($this->listeners($eventName) as $listener) {
                $result = \\call_user_func_array($listener, $arguments);
                if (false === $result) {
                    continue;
                }
            }""",
        "In Sabre\\Event\\EmitterTrait::emit, returning `false` from a listener used `continue` instead of `return false`, failing to cancel subsequent listeners.",
        """<?php
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Sabre\\\\Event\\\\')) {
        require_once __DIR__ . '/lib/' . str_replace('\\\\', '/', substr($cls, 12)) . '.php';
    }
});

$em = new Sabre\\Event\\Emitter();
$called = [];
$em->on('e', function () use (&$called) { $called[] = 1; return false; }, 10);
$em->on('e', function () use (&$called) { $called[] = 2; }, 20);
$ok = $em->emit('e');
if ($ok !== false || $called !== [1]) {
    fwrite(STDERR, "Got ok=" . json_encode($ok) . " called=" . json_encode($called) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-020\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-021", "train", "sabre-io/event", SABRE_PROMISE_FILES,
        "lib/Promise.php",
        """        $this->state = self::REJECTED;
        $this->value = $reason;
        foreach ($this->subscribers as $subscriber) {
            $this->invokeCallback($subscriber[0], $subscriber[2]);
        }""",
        """        $this->state = self::REJECTED;
        $this->value = $reason;
        foreach ($this->subscribers as $subscriber) {
            $this->invokeCallback($subscriber[0], $subscriber[1]);
        }""",
        "In Sabre\\Event\\Promise::reject, subscribers were invoked with `$subscriber[1]` (onFulfilled) instead of `$subscriber[2]` (onRejected).",
        """<?php
require_once __DIR__ . '/lib/Loop/functions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Sabre\\\\Event\\\\')) {
        require_once __DIR__ . '/lib/' . str_replace('\\\\', '/', substr($cls, 12)) . '.php';
    }
});

$p = new Sabre\\Event\\Promise();
$got = '';
$p->then(
    function ($v) use (&$got) { $got = "fulfilled"; },
    function (Throwable $e) use (&$got) { $got = "rejected:" . $e->getMessage(); }
);
$p->reject(new RuntimeException('boom'));
Sabre\\Event\\Loop\\run();
if ($got !== 'rejected:boom') {
    fwrite(STDERR, "Expected rejected:boom, got $got\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-021\\n";
""",
    ))

    # 12. nette/utils (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-022", "train", "nette/utils", NETTE_PAGINATOR_FILES,
        {"work/page.txt": "items=53\nper_page=10\npage=6\n"},
        """<?php
require_once __DIR__ . '/src/exceptions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Nette\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 6)) . '.php';
    }
});

function run_task(string $workDir): array {
    $kv = [];
    foreach (file("$workDir/page.txt", FILE_IGNORE_NEW_LINES) as $ln) {
        [$k, $v] = explode('=', $ln);
        $kv[$k] = (int) $v;
    }
    $pg = new Nette\\Utils\\Paginator();
    $pg->setItemCount($kv['items'])->setItemsPerPage($kv['per_page'])->setPage($kv['page']);
    $out = [
        "page_count" => $pg->getPageCount(),
        "offset" => $pg->getOffset(),
        "length" => $pg->getLength(),
        "is_first" => $pg->isFirst(),
        "is_last" => $pg->isLast(),
        "first_item" => $pg->getFirstItemOnPage(),
        "last_item" => $pg->getLastItemOnPage(),
    ];
    file_put_contents("$workDir/paginator.json", json_encode($out));
    echo "pages=" . $out['page_count'] . " len=" . $out['length'] . "\\n";
    return $out;
}
""",
        ["work/paginator.json"],
        "object with keys `page_count`, `offset`, `length`, `is_first`, `is_last`, `first_item`, `last_item`",
        "Configures Nette\\Utils\\Paginator for 53 items, 10/page, page 6, writing metrics to work/paginator.json.",
    ))
    specs.append(_exec(
        "w30b-php-exec-023", "train", "nette/utils", NETTE_ARRAYS_FILES,
        {"work/tree.json": '{"a":[1,[2,3]],"b":{"c":4,"d":[5]}}\n'},
        """<?php
require_once __DIR__ . '/src/exceptions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Nette\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 6)) . '.php';
    }
});

function run_task(string $workDir): array {
    $arr = json_decode(file_get_contents("$workDir/tree.json"), true);
    $flat = Nette\\Utils\\Arrays::flatten($arr);
    $merged = Nette\\Utils\\Arrays::mergeTree(['x' => 1, 'sub' => ['k' => 'new']], ['x' => 9, 'sub' => ['k' => 'old', 'keep' => true]]);
    $list = Nette\\Utils\\ArrayList::from($flat);
    $list[] = 6;
    file_put_contents("$workDir/flat.txt", implode(',', iterator_to_array($list)) . "\\n");
    echo "sum=" . array_sum($flat) . "\\n";
    return ["flat" => $flat, "merged" => $merged, "list_count" => count($list)];
}
""",
        ["work/flat.txt"],
        "object with keys `flat` (array of ints), `merged` (object), `list_count` (int)",
        "Flattens work/tree.json via Nette\\Utils\\Arrays::flatten, tests mergeTree and ArrayList.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-022", "train", "nette/utils", NETTE_PAGINATOR_FILES,
        "src/Utils/Paginator.php",
        """	public function getOffset(): int
	{
		return $this->getPageIndex() * $this->itemsPerPage;
	}""",
        """	public function getOffset(): int
	{
		return $this->getPage() * $this->itemsPerPage;
	}""",
        "In Nette\\Utils\\Paginator::getOffset, 1-based `getPage()` was multiplied instead of 0-based `getPageIndex()`, shifting offsets forward by one full page.",
        """<?php
require_once __DIR__ . '/src/exceptions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Nette\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 6)) . '.php';
    }
});

$pg = (new Nette\\Utils\\Paginator())->setItemCount(35)->setItemsPerPage(10)->setPage(1);
if ($pg->getOffset() !== 0) {
    fwrite(STDERR, "Page 1 offset expected 0, got " . $pg->getOffset() . "\\n");
    exit(1);
}
$pg->setPage(2);
if ($pg->getOffset() !== 10) {
    fwrite(STDERR, "Page 2 offset expected 10, got " . $pg->getOffset() . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-022\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-023", "train", "nette/utils", NETTE_ARRAYS_FILES,
        "src/Utils/Arrays.php",
        """		$cb = $preserveKeys
			? function ($v, $k) use (&$res): void { $res[$k] = $v; }
			: function ($v) use (&$res): void { $res[] = $v; };""",
        """		$cb = $preserveKeys
			? function ($v) use (&$res): void { $res[] = $v; }
			: function ($v, $k) use (&$res): void { $res[$k] = $v; };""",
        "In Nette\\Utils\\Arrays::flatten, the `$preserveKeys` ternary branches were swapped.",
        """<?php
require_once __DIR__ . '/src/exceptions.php';
spl_autoload_register(function (string $cls): void {
    if (str_starts_with($cls, 'Nette\\\\')) {
        require_once __DIR__ . '/src/' . str_replace('\\\\', '/', substr($cls, 6)) . '.php';
    }
});

$in = ['a' => ['x' => 1, 'y' => 2], 'b' => ['x' => 3]];
$flat = Nette\\Utils\\Arrays::flatten($in, false);
$kept = Nette\\Utils\\Arrays::flatten($in, true);
if ($flat !== [1, 2, 3] || $kept !== ['x' => 3, 'y' => 2]) {
    fwrite(STDERR, "Got flat=" . json_encode($flat) . " kept=" . json_encode($kept) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-023\\n";
""",
    ))

    # 13. mtdowling/jmespath.php (2 exec + 2 bugfix)
    specs.append(_exec(
        "w30b-php-exec-024", "train", "mtdowling/jmespath.php", JMESPATH_FILES,
        {"work/expr.txt": "people[?age >= `30`].name | [0:2]\n"},
        """<?php
foreach (['SyntaxErrorException','Utils','Lexer'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $expr = trim(file_get_contents("$workDir/expr.txt"));
    $lexer = new JmesPath\\Lexer();
    $tokens = $lexer->tokenize($expr);
    $types = array_map(fn($t) => $t['type'], $tokens);
    file_put_contents("$workDir/types.txt", implode(',', $types) . "\\n");
    echo "tokens=" . count($tokens) . "\\n";
    return ["count" => count($tokens), "types" => $types];
}
""",
        ["work/types.txt"],
        "object with keys `count` (int) and `types` (array of token type strings)",
        "Tokenizes JMESPath filter+pipe+slice expression from work/expr.txt via JmesPath\\Lexer.",
    ))
    specs.append(_exec(
        "w30b-php-exec-025", "train", "mtdowling/jmespath.php", JMESPATH_FILES,
        {"work/items.json": '["a","b","c","d","e","f"]\n'},
        """<?php
foreach (['SyntaxErrorException','Utils','Lexer'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

function run_task(string $workDir): array {
    $items = json_decode(file_get_contents("$workDir/items.json"), true);
    $s1 = JmesPath\\Utils::slice($items, 1, 5, 2);
    $s2 = JmesPath\\Utils::slice($items, null, null, -1);
    $s3 = JmesPath\\Utils::slice("abcdef", 1, -1, 1);
    $truthy = [
        "zero" => JmesPath\\Utils::isTruthy(0),
        "empty_arr" => JmesPath\\Utils::isTruthy([]),
        "empty_str" => JmesPath\\Utils::isTruthy(''),
        "zero_str" => JmesPath\\Utils::isTruthy('0'),
    ];
    file_put_contents("$workDir/slices.json", json_encode(["s1" => $s1, "s2" => $s2, "s3" => $s3]));
    echo "s3=$s3\\n";
    return ["s1" => $s1, "s2" => $s2, "s3" => $s3, "truthy" => $truthy];
}
""",
        ["work/slices.json"],
        "object with keys `s1` (array), `s2` (array), `s3` (string), `truthy` (object of booleans)",
        "Executes Python-style JmesPath\\Utils::slice (step 2, reverse -1, string slice) and JmesPath\\Utils::isTruthy semantics.",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-024", "train", "mtdowling/jmespath.php", JMESPATH_FILES,
        "src/Utils.php",
        """        if (!$value) {
            return $value === 0 || $value === 0.0 || $value === '0';
        }""",
        """        if (!$value) {
            return false;
        }""",
        "In JmesPath\\Utils::isTruthy, JMESPath spec requires numeric `0`, `0.0`, and non-empty string `'0'` to be truthy, whereas PHP `!$value` treats them as falsy.",
        """<?php
foreach (['SyntaxErrorException','Utils'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

if (!JmesPath\\Utils::isTruthy(0) || !JmesPath\\Utils::isTruthy('0')) {
    fwrite(STDERR, "0 and '0' must be truthy in JMESPath!\\n");
    exit(1);
}
if (JmesPath\\Utils::isTruthy('') || JmesPath\\Utils::isTruthy([]) || JmesPath\\Utils::isTruthy(false)) {
    fwrite(STDERR, "Empty string/array/false must be falsy!\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-024\\n";
""",
    ))
    specs.append(_bugfix(
        "w30b-php-bugfix-025", "train", "mtdowling/jmespath.php", JMESPATH_FILES,
        "src/Utils.php",
        """        if ($start === null) {
            $start = $step < 0 ? $length - 1 : 0;
        } else {
            $start = self::adjustEndpoint($length, $start, $step);
        }""",
        """        if ($start === null) {
            $start = $step < 0 ? $length : 0;
        } else {
            $start = self::adjustEndpoint($length, $start, $step);
        }""",
        "In JmesPath\\Utils::adjustSlice, negative-step default `$start` was set to `$length` instead of `$length - 1`, causing out-of-bounds access on reverse slices `[::-1]`.",
        """<?php
foreach (['SyntaxErrorException','Utils'] as $c) {
    require_once __DIR__ . "/src/$c.php";
}

$rev = JmesPath\\Utils::slice(['a', 'b', 'c'], null, null, -1);
if ($rev !== ['c', 'b', 'a']) {
    fwrite(STDERR, "Got: " . json_encode($rev) . "\\n");
    exit(1);
}
echo "WAVE30B_TEST_PASS:w30b-php-bugfix-025\\n";
""",
    ))

    return specs
