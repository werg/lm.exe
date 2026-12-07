"""Track S1: Strictly Sequential Large Mainstream Polyglot Real-OSS Git Bugfix Miner.

Mines genuine upstream git bug-fix commits across:
  - Ruby (`ruby`), PHP (`php`), Java (`java`), TypeScript/JavaScript (`typescript`/`javascript`),
    Rust (`rust`, zero-dep std-only, <20s compile), and C++ (`cpp`, -j1 build).

Strict Guarantees:
  - Strictly sequential (`--workers 1`), `OMP_NUM_THREADS=1`, `CARGO_BUILD_JOBS=1`, `MAKEFLAGS=-j1`.
  - Ephemeral shallow clone (`--depth 80`) into `_work/` with IMMEDIATE `shutil.rmtree` after every repo.
  - Real upstream regression tests ONLY: parent + upstream test FAILS live inside Bubblewrap
    (`LargeRepoExecLoopEnv`, `isolate_test_commands=True`), and parent + upstream non-test source patch PASSES!
  - `>= 20` files per repo (preferring 30-500+ files), permissive licenses only, `<= 2` tasks per repo.
  - Zero `// BUG:` / `# BUG:` / `/* BUG` comments.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import difflib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import time
from typing import Any

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, _is_test_path

from .common import (
    LINEAGE,
    OUT_DIR,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    count_tree_scale,
    dir_has_bug_comment,
    load_jsonl_checkpoint,
    low_ram_env,
    make_work_tempdir,
    pack_dir_to_workspace_tar_gz,
    trim_huge_non_source_blobs,
)

TRACK = "stage6_stretch_mainstream_polyglot"
SUBTRACK = "large_repo_git_bugfix"

_BUG_GREP_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|crash|panic|leak|overflow|underflow|race|"
    r"regression|error|wrong|incorrect|edge|nil|null|bounds|escape|parse|invalid|"
    r"fail|fails|failing|hang|deadlock|corrupt|handle|prevent|avoid|issue|resolve|"
    r"correct|broken|missing|check|guard|clamp|truncate|utf|unicode|empty|zero|"
    r"exception|typeerror|syntax|encoding|decode|encode|regex|match|split|trim)\b",
    re.IGNORECASE,
)
_SKIP_SUBJECT_RE = re.compile(
    r"^(merge\b|revert\b|bump\b|chore\b|ci\b|docs?\b|style\b|release\b|version\b|"
    r"deps\b|build\(deps\)|prepare release|update readme|format\b|lint\b)",
    re.IGNORECASE,
)

_LANG_SRC_EXTS: dict[str, frozenset[str]] = {
    "ruby": frozenset({".rb"}),
    "php": frozenset({".php"}),
    "java": frozenset({".java"}),
    "typescript": frozenset({".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"}),
    "javascript": frozenset({".js", ".mjs", ".cjs", ".ts", ".mts"}),
    "rust": frozenset({".rs"}),
    "cpp": frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".inl"}),
}

_DOC_OR_META_EXTS = frozenset({
    ".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".lock", ".sum", ".json",
    ".gitignore", ".editorconfig", ".png", ".jpg", ".svg", ".ico", ".pdf",
    ".xml", ".gemspec", ".neon", ".dist", ".ini",
})

_INFRA_FAIL_PATTERNS = (
    "ModuleNotFoundError",
    "No module named",
    "Cannot find module",
    "ERR_MODULE_NOT_FOUND",
    "no matching package named",
    "failed to select a version for",
    "network is unreachable",
    "Temporary failure in name resolution",
    "command not found",
    "cannot load such file --",
    "LoadError",
    "Class \"PHPUnit\\",
    "package org.junit",
    "package org.hamcrest",
    "package org.mockito",
    "package org.assertj",
    "package com.google.common",
    "package org.slf4j",
    "Fatal error: Uncaught Error: Class",
    "Fatal error: Uncaught Error: Trait",
)


@dataclass(frozen=True)
class S1RepoCandidate:
    slug: str
    language: str  # ruby | php | java | typescript | rust | cpp
    max_tasks: int = 2
    subpath: str = ""  # optional subdir for multi-module Java/Rust repos


# Compact, standards-compliant PHPUnit TestCase compatibility runner (written to /tmp at runtime)
_PHP_RUNNER_SRC = r'''<?php
declare(strict_types=1);

namespace PHPUnit\Framework {
    class AssertionFailedError extends \Exception {}
    class IncompleteTestError extends \Exception {}
    class SkippedTestError extends \Exception {}

    class Assert {
        public static int $assertions = 0;
        public static function fail(string $msg = ''): never {
            throw new AssertionFailedError($msg ?: 'Failed asserting.');
        }
        public static function assertTrue($cond, string $msg = ''): void {
            self::$assertions++;
            if ($cond !== true) self::fail($msg ?: 'Expected true, got ' . var_export($cond, true));
        }
        public static function assertFalse($cond, string $msg = ''): void {
            self::$assertions++;
            if ($cond !== false) self::fail($msg ?: 'Expected false, got ' . var_export($cond, true));
        }
        public static function assertNull($val, string $msg = ''): void {
            self::$assertions++;
            if ($val !== null) self::fail($msg ?: 'Expected null, got ' . var_export($val, true));
        }
        public static function assertNotNull($val, string $msg = ''): void {
            self::$assertions++;
            if ($val === null) self::fail($msg ?: 'Expected non-null.');
        }
        public static function assertSame($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if ($expected !== $actual) self::fail($msg ?: 'Expected same: ' . var_export($expected, true) . ' !== ' . var_export($actual, true));
        }
        public static function assertNotSame($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if ($expected === $actual) self::fail($msg ?: 'Expected not same.');
        }
        public static function assertEquals($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if ($expected != $actual) self::fail($msg ?: 'Expected equal: ' . var_export($expected, true) . ' != ' . var_export($actual, true));
        }
        public static function assertNotEquals($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if ($expected == $actual) self::fail($msg ?: 'Expected not equal.');
        }
        public static function assertEqualsCanonicalizing($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (is_array($expected) && is_array($actual)) { sort($expected); sort($actual); }
            if ($expected != $actual) self::fail($msg ?: 'Expected canonical equal.');
        }
        public static function assertCount(int $expected, $haystack, string $msg = ''): void {
            self::$assertions++;
            $c = is_countable($haystack) ? count($haystack) : -1;
            if ($c !== $expected) self::fail($msg ?: "Expected count $expected, got $c");
        }
        public static function assertEmpty($actual, string $msg = ''): void {
            self::$assertions++;
            if (!empty($actual)) self::fail($msg ?: 'Expected empty.');
        }
        public static function assertNotEmpty($actual, string $msg = ''): void {
            self::$assertions++;
            if (empty($actual)) self::fail($msg ?: 'Expected non-empty.');
        }
        public static function assertContains($needle, $haystack, string $msg = ''): void {
            self::$assertions++;
            $ok = is_array($haystack) ? in_array($needle, $haystack, true) : (is_iterable($haystack) && in_array($needle, iterator_to_array($haystack), true));
            if (!$ok) self::fail($msg ?: 'Expected haystack to contain needle.');
        }
        public static function assertNotContains($needle, $haystack, string $msg = ''): void {
            self::$assertions++;
            $ok = is_array($haystack) ? in_array($needle, $haystack, true) : false;
            if ($ok) self::fail($msg ?: 'Expected haystack not to contain needle.');
        }
        public static function assertStringContainsString(string $needle, string $haystack, string $msg = ''): void {
            self::$assertions++;
            if ($needle !== '' && strpos($haystack, $needle) === false) self::fail($msg ?: "Expected '$haystack' to contain '$needle'");
        }
        public static function assertStringNotContainsString(string $needle, string $haystack, string $msg = ''): void {
            self::$assertions++;
            if ($needle !== '' && strpos($haystack, $needle) !== false) self::fail($msg ?: "Did not expect '$needle'");
        }
        public static function assertStringStartsWith(string $prefix, string $str, string $msg = ''): void {
            self::$assertions++;
            if (!str_starts_with($str, $prefix)) self::fail($msg ?: "Expected '$str' to start with '$prefix'");
        }
        public static function assertStringEndsWith(string $suffix, string $str, string $msg = ''): void {
            self::$assertions++;
            if (!str_ends_with($str, $suffix)) self::fail($msg ?: "Expected '$str' to end with '$suffix'");
        }
        public static function assertMatchesRegularExpression(string $pat, string $str, string $msg = ''): void {
            self::$assertions++;
            if (!preg_match($pat, $str)) self::fail($msg ?: "Pattern $pat did not match $str");
        }
        public static function assertInstanceOf(string $expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (!($actual instanceof $expected)) self::fail($msg ?: "Expected instance of $expected");
        }
        public static function assertIsArray($v, string $msg = ''): void { self::$assertions++; if (!is_array($v)) self::fail($msg ?: 'Expected array'); }
        public static function assertIsString($v, string $msg = ''): void { self::$assertions++; if (!is_string($v)) self::fail($msg ?: 'Expected string'); }
        public static function assertIsInt($v, string $msg = ''): void { self::$assertions++; if (!is_int($v)) self::fail($msg ?: 'Expected int'); }
        public static function assertIsFloat($v, string $msg = ''): void { self::$assertions++; if (!is_float($v)) self::fail($msg ?: 'Expected float'); }
        public static function assertIsBool($v, string $msg = ''): void { self::$assertions++; if (!is_bool($v)) self::fail($msg ?: 'Expected bool'); }
        public static function assertIsObject($v, string $msg = ''): void { self::$assertions++; if (!is_object($v)) self::fail($msg ?: 'Expected object'); }
        public static function assertNan($v, string $msg = ''): void { self::$assertions++; if (!is_float($v) || !is_nan($v)) self::fail($msg ?: 'Expected NAN'); }
        public static function assertInfinite($v, string $msg = ''): void { self::$assertions++; if (!is_float($v) || !is_infinite($v)) self::fail($msg ?: 'Expected INF'); }
        public static function assertFileExists(string $f, string $msg = ''): void { self::$assertions++; if (!file_exists($f)) self::fail($msg ?: "Missing file $f"); }
        public static function assertEqualsWithDelta($expected, $actual, float $delta, string $msg = ''): void {
            self::$assertions++;
            if (abs($expected - $actual) > $delta) self::fail($msg ?: "Expected $expected +/- $delta, got $actual");
        }
        public static function assertEqualsIgnoringCase(string $expected, string $actual, string $msg = ''): void {
            self::$assertions++;
            if (strtolower($expected) !== strtolower($actual)) self::fail($msg ?: "Expected $expected (ci), got $actual");
        }
        public static function assertArrayHasKey($key, $arr, string $msg = ''): void {
            self::$assertions++;
            $ok = is_array($arr) ? array_key_exists($key, $arr) : ($arr instanceof \ArrayAccess && $arr->offsetExists($key));
            if (!$ok) self::fail($msg ?: "Array missing key $key");
        }
        public static function assertArrayNotHasKey($key, $arr, string $msg = ''): void {
            self::$assertions++;
            $ok = is_array($arr) ? array_key_exists($key, $arr) : false;
            if ($ok) self::fail($msg ?: "Array should not have key $key");
        }
        public static function assertGreaterThan($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (!($actual > $expected)) self::fail($msg ?: "Expected $actual > $expected");
        }
        public static function assertLessThan($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (!($actual < $expected)) self::fail($msg ?: "Expected $actual < $expected");
        }
        public static function assertGreaterThanOrEqual($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (!($actual >= $expected)) self::fail($msg ?: "Expected $actual >= $expected");
        }
        public static function assertLessThanOrEqual($expected, $actual, string $msg = ''): void {
            self::$assertions++;
            if (!($actual <= $expected)) self::fail($msg ?: "Expected $actual <= $expected");
        }
        public static function assertJsonStringEqualsJsonString(string $exp, string $act, string $msg = ''): void {
            self::$assertions++;
            if (json_decode($exp, true) != json_decode($act, true)) self::fail($msg ?: 'JSON mismatch');
        }
    }

    abstract class TestCase extends Assert {
        public ?string $_expExc = null;
        public ?string $_expExcMsg = null;
        public function __construct(?string $name = null) {}
        protected function setUp(): void {}
        protected function tearDown(): void {}
        public static function setUpBeforeClass(): void {}
        public static function tearDownAfterClass(): void {}
        public function expectException(string $cls): void { $this->_expExc = $cls; }
        public function expectExceptionMessage(string $msg): void { $this->_expExcMsg = $msg; }
        public function expectExceptionMessageMatches(string $pat): void {}
        public function expectExceptionCode($code): void {}
        public function markTestSkipped(string $msg = ''): never { throw new SkippedTestError($msg); }
        public function markTestIncomplete(string $msg = ''): never { throw new IncompleteTestError($msg); }
        public function expectNotToPerformAssertions(): void {}
        public function addToAssertionCount(int $n): void { self::$assertions += $n; }
    }
}

namespace PHPUnit\Framework\Attributes {
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::IS_REPEATABLE)]
    class DataProvider { public function __construct(public string $methodName) {} }
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::IS_REPEATABLE)]
    class DataProviderExternal { public function __construct(public string $className, public string $methodName) {} }
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::TARGET_CLASS | \Attribute::IS_REPEATABLE)]
    class CoversClass { public function __construct(public string $className) {} }
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::TARGET_CLASS | \Attribute::IS_REPEATABLE)]
    class CoversNothing {}
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::TARGET_CLASS | \Attribute::IS_REPEATABLE)]
    class Group { public function __construct(public string $name) {} }
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::TARGET_CLASS | \Attribute::IS_REPEATABLE)]
    class RequiresPhp { public function __construct(public string $versionRequirement) {} }
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::TARGET_CLASS | \Attribute::IS_REPEATABLE)]
    class RequiresPhpExtension { public function __construct(public string $extension, public ?string $versionRequirement = null) {} }
    #[\Attribute(\Attribute::TARGET_METHOD)]
    class DoesNotPerformAssertions {}
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::IS_REPEATABLE)]
    class Depends { public function __construct(public string $methodName) {} }
    #[\Attribute(\Attribute::TARGET_METHOD)]
    class Test {}
    #[\Attribute(\Attribute::TARGET_METHOD | \Attribute::IS_REPEATABLE)]
    class TestWith { public function __construct(public array $data) {} }
}

namespace Symfony\Bridge\PhpUnit {
    trait ExpectDeprecationTrait {
        public function expectDeprecation(string $message = ''): void {}
    }
}

namespace {
    if (!function_exists('trigger_deprecation')) {
        function trigger_deprecation(string $package, string $version, string $message, mixed ...$args): void {}
    }
    $cwd = getcwd();
    $classmap = [];
    $it = new \RecursiveIteratorIterator(new \RecursiveDirectoryIterator($cwd, \FilesystemIterator::SKIP_DOTS));
    foreach ($it as $fi) {
        if ($fi->getExtension() !== 'php') continue;
        $p = $fi->getPathname();
        if (str_contains($p, '/.git/') || str_contains($p, '/vendor/')) continue;
        $src = @file_get_contents($p);
        if ($src === false) continue;
        $ns = '';
        if (preg_match('/^\s*namespace\s+([^;{]+)\s*[;{]/m', $src, $nm)) $ns = trim($nm[1]) . '\\';
        if (preg_match_all('/^\s*(?:(?:final|abstract|readonly)\s+)*(?:class|interface|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]*)/m', $src, $cm)) {
            foreach ($cm[1] as $cn) $classmap[strtolower($ns . $cn)] = $p;
        }
    }
    $psr4 = [];
    $psr0 = [];
    $filesInc = [];
    if (is_file($cwd . '/composer.json')) {
        $cj = json_decode(file_get_contents($cwd . '/composer.json'), true) ?: [];
        foreach (['autoload', 'autoload-dev'] as $sec) {
            foreach ($cj[$sec]['psr-4'] ?? [] as $ns => $dirs) {
                foreach ((array)$dirs as $d) $psr4[$ns][] = rtrim($cwd . '/' . trim($d, '/'), '/') . '/';
            }
            foreach ($cj[$sec]['psr-0'] ?? [] as $ns => $dirs) {
                foreach ((array)$dirs as $d) $psr0[$ns][] = rtrim($cwd . '/' . trim($d, '/'), '/') . '/';
            }
            foreach ($cj[$sec]['files'] ?? [] as $f) $filesInc[] = $cwd . '/' . ltrim($f, '/');
        }
    }
    foreach ($filesInc as $f) { if (is_file($f)) require_once $f; }
    spl_autoload_register(function (string $class) use ($classmap, $psr4, $psr0, $cwd): void {
        $lk = strtolower(ltrim($class, '\\'));
        if (isset($classmap[$lk]) && is_file($classmap[$lk])) { require_once $classmap[$lk]; return; }
        foreach ($psr4 as $ns => $dirs) {
            if ($ns === '' || str_starts_with($class, $ns)) {
                $rel = str_replace('\\', '/', substr($class, strlen($ns))) . '.php';
                foreach ($dirs as $d) { if (is_file($d . $rel)) { require_once $d . $rel; return; } }
            }
        }
        foreach ($psr0 as $ns => $dirs) {
            if ($ns === '' || str_starts_with($class, $ns)) {
                $rel = str_replace(['\\', '_'], '/', $class) . '.php';
                foreach ($dirs as $d) { if (is_file($d . $rel)) { require_once $d . $rel; return; } }
            }
        }
        foreach (['src', 'lib', 'tests', 'test', 'Tests'] as $base) {
            $p = $cwd . '/' . $base . '/' . str_replace('\\', '/', $class) . '.php';
            if (is_file($p)) { require_once $p; return; }
        }
    });

    $targets = array_slice($argv, 1);
    $before = get_declared_classes();
    foreach ($targets as $tf) { require_once $tf; }
    $after = array_diff(get_declared_classes(), $before);

    $passed = 0; $failed = 0; $skipped = 0;
    foreach ($after as $cls) {
        $rc = new \ReflectionClass($cls);
        if ($rc->isAbstract() || !$rc->isSubclassOf(\PHPUnit\Framework\TestCase::class)) continue;
        $cls::setUpBeforeClass();
        foreach ($rc->getMethods(\ReflectionMethod::IS_PUBLIC) as $m) {
            $name = $m->getName();
            $doc = (string)($m->getDocComment() ?: '');
            $isTest = str_starts_with($name, 'test') || str_contains($doc, '@test');
            foreach ($m->getAttributes() as $a) {
                if (str_ends_with($a->getName(), 'Test')) $isTest = true;
            }
            if (!$isTest) continue;
            $datasets = [[]];
            $provNames = [];
            if (preg_match_all('/@dataProvider\s+([A-Za-z0-9_]+)/', $doc, $pm)) {
                $provNames = array_merge($provNames, $pm[1]);
            }
            foreach ($m->getAttributes() as $a) {
                if (str_ends_with($a->getName(), 'DataProvider')) {
                    $args = $a->getArguments();
                    if ($args) $provNames[] = $args[0];
                }
            }
            if ($provNames) {
                $datasets = [];
                foreach ($provNames as $pn) {
                    $inst0 = $rc->newInstanceWithoutConstructor();
                    $pmeth = $rc->getMethod($pn);
                    $pmeth->setAccessible(true);
                    $res = $pmeth->invoke($pmeth->isStatic() ? null : $inst0);
                    foreach ($res as $k => $row) $datasets[] = array_values((array)$row);
                }
            }
            foreach ($datasets as $idx => $dargs) {
                $inst = new $cls();
                $inst->_expExc = null; $inst->_expExcMsg = null;
                try {
                    $su = $rc->getMethod('setUp'); $su->setAccessible(true); $su->invoke($inst);
                    $m->invokeArgs($inst, $dargs);
                    if ($inst->_expExc !== null) {
                        throw new \PHPUnit\Framework\AssertionFailedError("Expected exception {$inst->_expExc} was not thrown");
                    }
                    $passed++;
                } catch (\PHPUnit\Framework\SkippedTestError | \PHPUnit\Framework\IncompleteTestError $e) {
                    $skipped++;
                } catch (\Throwable $e) {
                    if ($inst->_expExc !== null && ($e instanceof $inst->_expExc || is_a($e, $inst->_expExc))) {
                        if ($inst->_expExcMsg !== null && !str_contains($e->getMessage(), $inst->_expExcMsg)) {
                            $failed++;
                            fwrite(STDERR, "FAIL {$cls}::{$name}[{$idx}]: Exception message mismatch: " . $e->getMessage() . "\n");
                        } else {
                            $passed++;
                        }
                    } else {
                        $failed++;
                        fwrite(STDERR, "FAIL {$cls}::{$name}[{$idx}]: " . get_class($e) . ": " . $e->getMessage() . "\n");
                    }
                } finally {
                    try { $td = $rc->getMethod('tearDown'); $td->setAccessible(true); $td->invoke($inst); } catch (\Throwable $_) {}
                }
            }
        }
        $cls::tearDownAfterClass();
    }
    echo "PHP_TEST_SUMMARY passed={$passed} failed={$failed} skipped={$skipped}\n";
    if ($failed > 0 || $passed === 0) exit(1);
    exit(0);
}
'''

# Compact standards-compliant JUnit 4 + JUnit 5 compatibility shim & runner (written to /tmp at runtime)
_JAVA_SHIM_GEN_PY = r'''
import os, sys, pathlib
out = pathlib.Path(sys.argv[1])
files = {
"org/junit/Test.java": """package org.junit;
import java.lang.annotation.*;
@Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD)
public @interface Test { Class<? extends Throwable> expected() default None.class; long timeout() default 0L;
  class None extends Throwable { private None() {} } }
""",
"org/junit/Before.java": "package org.junit; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface Before {}\n",
"org/junit/After.java": "package org.junit; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface After {}\n",
"org/junit/BeforeClass.java": "package org.junit; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface BeforeClass {}\n",
"org/junit/AfterClass.java": "package org.junit; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface AfterClass {}\n",
"org/junit/Ignore.java": "package org.junit; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target({ElementType.METHOD, ElementType.TYPE}) public @interface Ignore { String value() default \"\"; }\n",
"org/junit/Assert.java": """package org.junit;
import java.util.*;
public class Assert {
  public static void fail() { throw new AssertionError("fail"); }
  public static void fail(String m) { throw new AssertionError(m); }
  public static void assertTrue(boolean c) { if (!c) fail("expected true"); }
  public static void assertTrue(String m, boolean c) { if (!c) fail(m); }
  public static void assertFalse(boolean c) { if (c) fail("expected false"); }
  public static void assertFalse(String m, boolean c) { if (c) fail(m); }
  public static void assertNull(Object o) { if (o != null) fail("expected null, got " + o); }
  public static void assertNull(String m, Object o) { if (o != null) fail(m); }
  public static void assertNotNull(Object o) { if (o == null) fail("expected non-null"); }
  public static void assertNotNull(String m, Object o) { if (o == null) fail(m); }
  public static void assertEquals(Object a, Object b) { if (!Objects.equals(a, b)) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(String m, Object a, Object b) { if (!Objects.equals(a, b)) fail(m + ": expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(long a, long b) { if (a != b) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(String m, long a, long b) { if (a != b) fail(m + ": expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(double a, double b, double d) { if (Double.isNaN(a) ? !Double.isNaN(b) : Math.abs(a - b) > d) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(String m, double a, double b, double d) { if (Double.isNaN(a) ? !Double.isNaN(b) : Math.abs(a - b) > d) fail(m); }
  public static void assertNotEquals(Object a, Object b) { if (Objects.equals(a, b)) fail("expected not equal"); }
  public static void assertNotEquals(String m, Object a, Object b) { if (Objects.equals(a, b)) fail(m); }
  public static void assertSame(Object a, Object b) { if (a != b) fail("expected same"); }
  public static void assertSame(String m, Object a, Object b) { if (a != b) fail(m); }
  public static void assertNotSame(Object a, Object b) { if (a == b) fail("expected not same"); }
  public static void assertArrayEquals(byte[] a, byte[] b) { if (!Arrays.equals(a, b)) fail("byte[] mismatch"); }
  public static void assertArrayEquals(int[] a, int[] b) { if (!Arrays.equals(a, b)) fail("int[] mismatch"); }
  public static void assertArrayEquals(char[] a, char[] b) { if (!Arrays.equals(a, b)) fail("char[] mismatch"); }
  public static void assertArrayEquals(Object[] a, Object[] b) { if (!Arrays.deepEquals(a, b)) fail("Object[] mismatch"); }
  public static void assertArrayEquals(String m, byte[] a, byte[] b) { if (!Arrays.equals(a, b)) fail(m); }
  public static void assertArrayEquals(String m, Object[] a, Object[] b) { if (!Arrays.deepEquals(a, b)) fail(m); }
  public interface ThrowingRunnable { void run() throws Throwable; }
  public static <T extends Throwable> T assertThrows(Class<T> cls, ThrowingRunnable r) {
    try { r.run(); } catch (Throwable t) { if (cls.isInstance(t)) return cls.cast(t); fail("wrong throwable " + t); }
    fail("expected " + cls.getName()); return null;
  }
  public static <T extends Throwable> T assertThrows(String m, Class<T> cls, ThrowingRunnable r) { return assertThrows(cls, r); }
  public static void assertEquals(float a, float b, float d) { if (Float.isNaN(a) ? !Float.isNaN(b) : Math.abs(a - b) > d) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(String m, float a, float b, float d) { if (Float.isNaN(a) ? !Float.isNaN(b) : Math.abs(a - b) > d) fail(m); }
  public static <T> void assertThat(T actual, org.hamcrest.Matcher<? super T> matcher) { if (!matcher.matches(actual)) fail("assertThat failed on: " + actual); }
  public static <T> void assertThat(String reason, T actual, org.hamcrest.Matcher<? super T> matcher) { if (!matcher.matches(actual)) fail(reason + ": " + actual); }
}
""",
"org/hamcrest/Matcher.java": "package org.hamcrest; public interface Matcher<T> { boolean matches(Object item); }\n",
"org/hamcrest/CoreMatchers.java": """package org.hamcrest;
import java.util.*;
public class CoreMatchers {
  public static <T> Matcher<T> is(T v) { return item -> Objects.equals(item, v); }
  public static <T> Matcher<T> is(Matcher<T> m) { return m; }
  public static <T> Matcher<T> equalTo(T v) { return item -> Objects.equals(item, v); }
  public static <T> Matcher<T> not(T v) { return item -> !Objects.equals(item, v); }
  public static <T> Matcher<T> not(Matcher<T> m) { return item -> !m.matches(item); }
  public static Matcher<Object> nullValue() { return item -> item == null; }
  public static Matcher<Object> notNullValue() { return item -> item != null; }
  public static Matcher<String> containsString(String s) { return item -> item != null && item.toString().contains(s); }
  public static Matcher<String> startsWith(String s) { return item -> item != null && item.toString().startsWith(s); }
  public static Matcher<String> endsWith(String s) { return item -> item != null && item.toString().endsWith(s); }
  public static <T> Matcher<T> instanceOf(Class<?> c) { return item -> c.isInstance(item); }
}
""",
"org/hamcrest/Matchers.java": "package org.hamcrest; public class Matchers extends CoreMatchers {}\n",
"org/hamcrest/MatcherAssert.java": """package org.hamcrest;
public class MatcherAssert {
  public static <T> void assertThat(T actual, Matcher<? super T> m) { if (!m.matches(actual)) throw new AssertionError("assertThat failed: " + actual); }
  public static <T> void assertThat(String reason, T actual, Matcher<? super T> m) { if (!m.matches(actual)) throw new AssertionError(reason + ": " + actual); }
  public static void assertThat(String reason, boolean assertion) { if (!assertion) throw new AssertionError(reason); }
}
""",
"org/junit/jupiter/api/Test.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface Test {}\n",
"org/junit/jupiter/api/BeforeEach.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface BeforeEach {}\n",
"org/junit/jupiter/api/AfterEach.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface AfterEach {}\n",
"org/junit/jupiter/api/BeforeAll.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface BeforeAll {}\n",
"org/junit/jupiter/api/AfterAll.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface AfterAll {}\n",
"org/junit/jupiter/api/Disabled.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target({ElementType.METHOD, ElementType.TYPE}) public @interface Disabled { String value() default \"\"; }\n",
"org/junit/jupiter/api/DisplayName.java": "package org.junit.jupiter.api; import java.lang.annotation.*; @Retention(RetentionPolicy.RUNTIME) @Target({ElementType.METHOD, ElementType.TYPE}) public @interface DisplayName { String value(); }\n",
"org/junit/jupiter/api/function/Executable.java": "package org.junit.jupiter.api.function; @FunctionalInterface public interface Executable { void execute() throws Throwable; }\n",
"org/junit/jupiter/api/Assertions.java": """package org.junit.jupiter.api;
import java.util.*; import java.util.function.Supplier; import org.junit.jupiter.api.function.Executable;
public class Assertions {
  public static void fail() { throw new AssertionError("fail"); }
  public static void fail(String m) { throw new AssertionError(m); }
  public static void assertTrue(boolean c) { if (!c) fail("expected true"); }
  public static void assertTrue(boolean c, String m) { if (!c) fail(m); }
  public static void assertTrue(boolean c, Supplier<String> m) { if (!c) fail(m.get()); }
  public static void assertFalse(boolean c) { if (c) fail("expected false"); }
  public static void assertFalse(boolean c, String m) { if (c) fail(m); }
  public static void assertNull(Object o) { if (o != null) fail("expected null, got " + o); }
  public static void assertNull(Object o, String m) { if (o != null) fail(m); }
  public static void assertNotNull(Object o) { if (o == null) fail("expected non-null"); }
  public static void assertNotNull(Object o, String m) { if (o == null) fail(m); }
  public static void assertEquals(Object a, Object b) { if (!Objects.equals(a, b)) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(Object a, Object b, String m) { if (!Objects.equals(a, b)) fail(m + ": expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(long a, long b) { if (a != b) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(int a, int b) { if (a != b) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertEquals(double a, double b, double d) { if (Double.isNaN(a) ? !Double.isNaN(b) : Math.abs(a - b) > d) fail("expected <" + a + "> but was <" + b + ">"); }
  public static void assertNotEquals(Object a, Object b) { if (Objects.equals(a, b)) fail("expected not equal"); }
  public static void assertSame(Object a, Object b) { if (a != b) fail("expected same"); }
  public static void assertNotSame(Object a, Object b) { if (a == b) fail("expected not same"); }
  public static void assertArrayEquals(byte[] a, byte[] b) { if (!Arrays.equals(a, b)) fail("byte[] mismatch"); }
  public static void assertArrayEquals(int[] a, int[] b) { if (!Arrays.equals(a, b)) fail("int[] mismatch"); }
  public static void assertArrayEquals(char[] a, char[] b) { if (!Arrays.equals(a, b)) fail("char[] mismatch"); }
  public static void assertArrayEquals(Object[] a, Object[] b) { if (!Arrays.deepEquals(a, b)) fail("Object[] mismatch"); }
  public static void assertIterableEquals(Iterable<?> a, Iterable<?> b) {
    List<Object> la = new ArrayList<>(), lb = new ArrayList<>();
    a.forEach(la::add); b.forEach(lb::add); assertEquals(la, lb);
  }
  public static <T extends Throwable> T assertThrows(Class<T> cls, Executable r) {
    try { r.execute(); } catch (Throwable t) { if (cls.isInstance(t)) return cls.cast(t); fail("wrong throwable " + t); }
    fail("expected " + cls.getName()); return null;
  }
  public static <T extends Throwable> T assertThrows(Class<T> cls, Executable r, String m) { return assertThrows(cls, r); }
  public static void assertDoesNotThrow(Executable r) { try { r.execute(); } catch (Throwable t) { fail("unexpected throwable " + t); } }
}
""",
"MiniJUnitRunner.java": """import java.lang.reflect.*; import java.util.*;
public class MiniJUnitRunner {
  public static void main(String[] args) throws Exception {
    int passed = 0, failed = 0, skipped = 0;
    for (String cn : args) {
      Class<?> c = Class.forName(cn);
      if (Modifier.isAbstract(c.getModifiers())) continue;
      if (c.isAnnotationPresent(org.junit.Ignore.class) || c.isAnnotationPresent(org.junit.jupiter.api.Disabled.class)) continue;
      List<Method> befores = new ArrayList<>(), afters = new ArrayList<>(), beforeAll = new ArrayList<>(), afterAll = new ArrayList<>(), tests = new ArrayList<>();
      for (Method m : c.getDeclaredMethods()) {
        m.setAccessible(true);
        if (m.isAnnotationPresent(org.junit.Before.class) || m.isAnnotationPresent(org.junit.jupiter.api.BeforeEach.class)) befores.add(m);
        if (m.isAnnotationPresent(org.junit.After.class) || m.isAnnotationPresent(org.junit.jupiter.api.AfterEach.class)) afters.add(m);
        if (m.isAnnotationPresent(org.junit.BeforeClass.class) || m.isAnnotationPresent(org.junit.jupiter.api.BeforeAll.class)) beforeAll.add(m);
        if (m.isAnnotationPresent(org.junit.AfterClass.class) || m.isAnnotationPresent(org.junit.jupiter.api.AfterAll.class)) afterAll.add(m);
        if (m.isAnnotationPresent(org.junit.Test.class) || m.isAnnotationPresent(org.junit.jupiter.api.Test.class)) tests.add(m);
      }
      tests.sort(Comparator.comparing(Method::getName));
      for (Method m : beforeAll) m.invoke(null);
      Constructor<?> ctor = c.getDeclaredConstructor();
      ctor.setAccessible(true);
      for (Method t : tests) {
        if (t.isAnnotationPresent(org.junit.Ignore.class) || t.isAnnotationPresent(org.junit.jupiter.api.Disabled.class)) { skipped++; continue; }
        if (t.getParameterCount() > 0) { skipped++; continue; }
        Class<? extends Throwable> exp = org.junit.Test.None.class;
        org.junit.Test j4 = t.getAnnotation(org.junit.Test.class);
        if (j4 != null) exp = j4.expected();
        Object inst = ctor.newInstance();
        try {
          for (Method b : befores) b.invoke(inst);
          t.invoke(inst);
          if (exp != org.junit.Test.None.class) {
            failed++;
            System.err.println("FAIL " + cn + "#" + t.getName() + ": expected " + exp.getName());
          } else { passed++; }
        } catch (InvocationTargetException ite) {
          Throwable cause = ite.getCause();
          if (exp != org.junit.Test.None.class && exp.isInstance(cause)) { passed++; }
          else { failed++; System.err.println("FAIL " + cn + "#" + t.getName() + ": " + cause); }
        } finally {
          for (Method a : afters) { try { a.invoke(inst); } catch (Throwable ignored) {} }
        }
      }
      for (Method m : afterAll) { try { m.invoke(null); } catch (Throwable ignored) {} }
    }
    System.out.println("JAVA_TEST_SUMMARY passed=" + passed + " failed=" + failed + " skipped=" + skipped);
    if (failed > 0 || passed == 0) System.exit(1);
  }
}
"""
}
for rel, txt in files.items():
    p = out / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
'''

_PHP_RUNNER_B64 = base64.b64encode(_PHP_RUNNER_SRC.encode("utf-8")).decode("ascii")
_JAVA_SHIM_GEN_B64 = base64.b64encode(_JAVA_SHIM_GEN_PY.encode("utf-8")).decode("ascii")


def _slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")


def _git_out(repo_dir: Path, args: list[str], *, timeout_s: int = 20) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), *args],
        text=True,
        errors="replace",
        timeout=timeout_s,
        env=low_ram_env(),
    )


def _git_show_bytes(repo_dir: Path, rev: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", f"{rev}:{rel_path}"],
        timeout=20,
        env=low_ram_env(),
    )


def _export_git_tree(repo_dir: Path, rev: str, dst: Path) -> None:
    """Export ALL tracked files at `rev` ignoring `.gitattributes` `export-ignore` (crucial for PHP/Java tests!)."""
    idx_file = dst.parent / f".gitidx_{os.getpid()}"
    env = low_ram_env({"GIT_INDEX_FILE": str(idx_file)})
    try:
        subprocess.run(
            ["git", "-C", str(repo_dir), "read-tree", rev],
            check=True, timeout=30, env=env, capture_output=True,
        )
        prefix = str(dst).rstrip("/") + "/"
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout-index", "-a", "-f", f"--prefix={prefix}"],
            check=True, timeout=30, env=env, capture_output=True,
        )
    finally:
        idx_file.unlink(missing_ok=True)


def _is_probable_test_file(rel: str, language: str) -> bool:
    if _is_test_path(rel):
        return True
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in ("_test", "testing", "testcases", "benchmarks", "benches", "fuzz", "regress", "regressions", "tests", "test", "spec", "specs") for p in parts[:-1]):
        return True
    name = PurePosixPath(low).name
    if language == "ruby" and (name.startswith("test_") or name.endswith("_test.rb") or name.endswith("_spec.rb")):
        return True
    if language == "php" and (name.endswith("test.php") or name.endswith("_test.php") or name.endswith(".phpt")):
        return True
    if language == "java" and (name.endswith("test.java") or name.endswith("tests.java") or name.startswith("test")):
        return True
    if language in ("typescript", "javascript") and (".test." in name or ".spec." in name or name.endswith("-test.js") or name.endswith("_test.js") or name.endswith("-test.ts")):
        return True
    if language == "cpp" and ("test" in name or "test" in parts[:-1]):
        return True
    if language == "rust" and ("tests/" in low or name.endswith("_test.rs") or name == "tests.rs"):
        return True
    return False


def _is_doc_or_ci_path(rel: str) -> bool:
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in (".github", ".gitlab", ".circleci", "docs", "doc", "examples", "example", "website", "benchmarks", ".vscode") for p in parts):
        return True
    name = PurePosixPath(low).name
    if name in ("changelog", "changelog.md", "changes.md", "changes.rst", "changes", "history.md", "news", "news.md", "readme", "readme.md", "readme.rst", "authors", "contributors", "license", "gemfile.lock"):
        return True
    return False


def _run_in_bwrap(ws: Path, language: str, test_cmd: str, timeout_s: float) -> dict[str, Any]:
    """Run `test_cmd` inside exact `LargeRepoExecLoopEnv` Bubblewrap isolation (`isolate_test_commands=True`)."""
    env_upd = low_ram_env()
    os.environ["PATH"] = env_upd["PATH"]
    dummy_row = {
        "id": "probe",
        "language": language,
        "verifier": {
            "kind": "large_repo_bugfix",
            "test_cmd": test_cmd,
            "isolate_test_commands": True,
            "timeout_s": timeout_s,
            "workspace_files": {"README": "probe"},
        },
    }
    env = LargeRepoExecLoopEnv(dummy_row, max_turns=2)
    env.workspace_dir = ws
    env.isolate_tests = True
    return env._exec_command(
        test_cmd,
        cwd=ws,
        extra_env={
            "OMP_NUM_THREADS": "1",
            "CARGO_BUILD_JOBS": "1",
            "MAKEFLAGS": "-j1",
            "GOMAXPROCS": "1",
        },
        timeout_s=timeout_s,
    )


def _is_infra_failure(res: dict[str, Any]) -> bool:
    if res.get("timed_out"):
        return True
    combined = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
    for pat in _INFRA_FAIL_PATTERNS:
        if pat in combined:
            return True
    return False


def _rust_has_external_deps(ws: Path, subpath: str = "") -> bool:
    cargo_toml = (ws / subpath / "Cargo.toml") if subpath else (ws / "Cargo.toml")
    if not cargo_toml.is_file():
        return True
    txt = cargo_toml.read_text(encoding="utf-8", errors="replace")
    in_dep = False
    for raw in txt.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            low = line.lower()
            in_dep = (
                low == "[dependencies]"
                or (low.startswith("[dependencies.") and "dev" not in low)
                or (low.startswith("[target.") and ".dependencies" in low and "dev-dependencies" not in low)
            )
            continue
        if in_dep and "=" in line:
            if "path =" in line or "path=" in line or "optional = true" in line or "optional=true" in line:
                continue
            return True
    return False


def _detect_cmake_test_flags(ws: Path) -> list[str]:
    cm = ws / "CMakeLists.txt"
    if not cm.is_file():
        return []
    txt = cm.read_text(encoding="utf-8", errors="replace")[:50000]
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON"]
    for m in re.finditer(r"option\s*\(\s*([A-Za-z0-9_]*TESTS?[A-Za-z0-9_]*)\b", txt, re.IGNORECASE):
        opt = m.group(1)
        up = opt.upper()
        if any(bad in up for bad in ("FUZZ", "BENCH", "INSTALL", "SANITIZ", "VALGRIND", "COVERAGE", "DISABLE", "SKIP", "NO_")):
            continue
        flag = f"-D{opt}=ON"
        if flag not in flags:
            flags.append(flag)
    return flags[:8]


def _java_fqcn_from_file(ws: Path, rel: str) -> str | None:
    p = ws / rel
    if not p.is_file():
        return None
    txt = p.read_text(encoding="utf-8", errors="replace")[:8000]
    m_pkg = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", txt, re.M)
    cls = PurePosixPath(rel).stem
    return f"{m_pkg.group(1)}.{cls}" if m_pkg else cls


def _find_java_roots(ws: Path, src_files: list[str], test_files: list[str], subpath: str = "") -> tuple[list[str], list[str]]:
    main_roots: list[str] = []
    test_roots: list[str] = []
    # Collect all src/main/java and src/test/java directories in the repo (handles multi-module repos!)
    for p in sorted(ws.rglob("src/main/java")):
        if p.is_dir() and ".git" not in p.parts:
            rel = p.relative_to(ws).as_posix()
            if rel not in main_roots:
                main_roots.append(rel)
    for p in sorted(ws.rglob("src/test/java")):
        if p.is_dir() and ".git" not in p.parts:
            rel = p.relative_to(ws).as_posix()
            if rel not in test_roots:
                test_roots.append(rel)
    if not main_roots and (ws / "src").is_dir():
        main_roots.append("src")
    if not test_roots and (ws / "test").is_dir():
        test_roots.append("test")
    return main_roots, test_roots


def _candidate_test_commands(
    cand: S1RepoCandidate,
    ws: Path,
    src_files: list[str],
    test_files: list[str],
) -> list[tuple[str, float]]:
    cmds: list[tuple[str, float]] = []

    if cand.language == "ruby":
        rb_tests = [tf for tf in test_files if tf.endswith(".rb")]
        if rb_tests:
            inc_dirs = ["lib", "test"]
            for extra in ("test/lib", "tests", "spec"):
                if (ws / extra).is_dir() and extra not in inc_dirs:
                    inc_dirs.append(extra)
            for tf in rb_tests:
                pdir = PurePosixPath(tf).parent.as_posix()
                if pdir and pdir != "." and pdir not in inc_dirs:
                    inc_dirs.append(pdir)
            inc_str = ":".join(inc_dirs[:6])
            tlist = " ".join(rb_tests[:3])
            if len(rb_tests) == 1:
                cmds.append((f"ruby -I{inc_str} {rb_tests[0]}", 25.0))
            cmds.append((
                f"ruby -I{inc_str} -e 'ARGV.each {{ |f| require File.expand_path(f) }}' {tlist}",
                25.0,
            ))

    elif cand.language == "php":
        php_tests = [tf for tf in test_files if tf.endswith(".php")]
        if php_tests:
            tlist = " ".join(php_tests[:3])
            # Try direct php first if test doesn't reference PHPUnit
            t0_txt = (ws / php_tests[0]).read_text(encoding="utf-8", errors="replace")[:4000] if (ws / php_tests[0]).is_file() else ""
            if "PHPUnit" not in t0_txt and "TestCase" not in t0_txt:
                cmds.append((f"php {php_tests[0]}", 25.0))
            # Standards-compliant offline PHPUnit runner (executes unmodified real upstream PHPUnit test classes)
            cmds.append((
                f"python3 -c 'import base64,pathlib; pathlib.Path(\"/tmp/s6_phpunit.php\").write_bytes(base64.b64decode(\"{_PHP_RUNNER_B64}\"))' && "
                f"php /tmp/s6_phpunit.php {tlist}",
                25.0,
            ))

    elif cand.language == "java":
        java_tests = [tf for tf in test_files if tf.endswith(".java")]
        main_roots, test_roots = _find_java_roots(ws, src_files, java_tests, cand.subpath)
        if main_roots and java_tests:
            target_tfs = java_tests[:2]
            fqcns = [fc for tf in target_tfs if (fc := _java_fqcn_from_file(ws, tf))]
            if fqcns:
                tf_args = " ".join(target_tfs)
                fqcn_args = " ".join(fqcns)
                # Prefer only relevant modules if repo has many modules (src module + test module)
                needed_main_roots: list[str] = []
                for pth in [*src_files, *target_tfs]:
                    if "/src/" in pth:
                        mod_pref = pth.split("/src/", 1)[0]
                        mr = f"{mod_pref}/src/main/java"
                        if mr in main_roots and mr not in needed_main_roots:
                            needed_main_roots.append(mr)
                if not needed_main_roots:
                    needed_main_roots = [
                        mr for mr in main_roots
                        if not any(bad in mr.lower() for bad in ("perf", "bench", "example", "sample", "demo", "jmh"))
                    ][:6]
                else:
                    for mr in main_roots:
                        if mr not in needed_main_roots and len(needed_main_roots) < 6:
                            if not any(bad in mr.lower() for bad in ("perf", "bench", "example", "sample", "demo", "jmh")):
                                needed_main_roots.append(mr)
                main_find = " ".join(f"$(find {mr} -name '*.java' ! -name 'module-info.java')" for mr in needed_main_roots)
                # Gather non-test helper java files across test roots
                helpers: list[str] = []
                for tr in test_roots:
                    if any(bad in tr.lower() for bad in ("perf", "bench", "example", "sample", "demo", "jmh")):
                        continue
                    for p in sorted((ws / tr).rglob("*.java")):
                        if p.name == "module-info.java":
                            continue
                        rel = p.relative_to(ws).as_posix()
                        if rel in target_tfs:
                            continue
                        if not p.name.endswith(("Test.java", "Tests.java", "_Test.java")):
                            helpers.append(rel)
                helper_find = (" " + " ".join(helpers[:20])) if helpers else ""
                # Resources classpath if present
                cp_extra = ""
                for res_dir in sorted(ws.rglob("src/*/resources")):
                    if res_dir.is_dir() and ".git" not in res_dir.parts:
                        cp_extra += f":{res_dir.relative_to(ws).as_posix()}"
                cmds.append((
                    f"rm -rf /tmp/s6_jshim /tmp/s6_jcls && mkdir -p /tmp/s6_jshim /tmp/s6_jcls && "
                    f"python3 -c 'import base64; exec(base64.b64decode(\"{_JAVA_SHIM_GEN_B64}\").decode())' /tmp/s6_jshim && "
                    f"javac -encoding UTF-8 -d /tmp/s6_jcls $(find /tmp/s6_jshim -name '*.java') {main_find} {tf_args}{helper_find} && "
                    f"java -Xmx256m -cp /tmp/s6_jcls{cp_extra} MiniJUnitRunner {fqcn_args}",
                    35.0,
                ))

    elif cand.language in ("typescript", "javascript"):
        js_tests = [tf for tf in test_files if tf.endswith((".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"))]
        if js_tests:
            tlist = " ".join(js_tests[:3])
            has_ts = any(t.endswith((".ts", ".mts", ".cts")) for t in js_tests)
            if has_ts:
                cmds.append((f"node --experimental-strip-types --test {tlist}", 25.0))
                cmds.append((f"node --experimental-strip-types {js_tests[0]}", 25.0))
            else:
                cmds.append((f"node --test {tlist}", 25.0))
                cmds.append((f"node {js_tests[0]}", 25.0))

    elif cand.language == "rust":
        base_dir = (ws / cand.subpath) if cand.subpath else ws
        cargo_toml = base_dir / "Cargo.toml"
        crate_name = ""
        edition = "2021"
        if cargo_toml.is_file():
            ct = cargo_toml.read_text(encoding="utf-8", errors="replace")
            m_name = re.search(r'^\s*name\s*=\s*"([^"]+)"', ct, re.M)
            if m_name:
                crate_name = m_name.group(1).replace("-", "_")
            m_ed = re.search(r'^\s*edition\s*=\s*"(\d+)"', ct, re.M)
            if m_ed:
                edition = m_ed.group(1)
        lib_rel = f"{cand.subpath}/src/lib.rs" if cand.subpath else "src/lib.rs"
        int_test_files = [
            tf for tf in test_files
            if tf.endswith(".rs") and "/tests/" in f"/{tf}" and PurePosixPath(tf).name != "mod.rs"
        ]
        # Strict <20s compile+test guardrail for Rust
        if (ws / lib_rel).is_file() and crate_name:
            if int_test_files:
                tf = int_test_files[0]
                cmds.append((
                    f"rustc --edition={edition} --crate-type=lib --crate-name={crate_name} {lib_rel} -o /tmp/lib{crate_name}.rlib && "
                    f"rustc --edition={edition} --test {tf} --extern {crate_name}=/tmp/lib{crate_name}.rlib -o /tmp/s6_rtest && /tmp/s6_rtest",
                    20.0,
                ))
            cmds.append((
                f"rustc --edition={edition} --test --crate-name={crate_name} {lib_rel} -o /tmp/s6_rtest && /tmp/s6_rtest",
                20.0,
            ))
        manifest_arg = f"--manifest-path {cand.subpath}/Cargo.toml " if cand.subpath else ""
        if int_test_files:
            cmds.append((
                f"CARGO_BUILD_JOBS=1 CARGO_TARGET_DIR=/tmp/s6_cargo cargo test --offline -j 1 {manifest_arg}--test {PurePosixPath(int_test_files[0]).stem}",
                20.0,
            ))
        cmds.append((
            f"CARGO_BUILD_JOBS=1 CARGO_TARGET_DIR=/tmp/s6_cargo cargo test --offline -j 1 {manifest_arg}--lib",
            20.0,
        ))

    elif cand.language == "cpp":
        cpp_tests = [tf for tf in test_files if tf.endswith((".cc", ".cpp", ".cxx"))]
        # Fast direct g++ compile for single test file (header-only or small src)
        if cpp_tests:
            incs = []
            for d in ("include", "single_include", "src", "test", "tests", "."):
                if (ws / d).is_dir():
                    incs.append(f"-I{d}")
            src_cands = [
                sf for sf in src_files
                if sf.endswith((".cc", ".cpp", ".cxx")) and not _is_probable_test_file(sf, "cpp")
            ]
            # Only try direct g++ if few cpp sources (e.g., header-only libs)
            if len(src_cands) <= 4:
                inc_str = " ".join(incs)
                extra_srcs = " ".join(src_cands)
                cmds.append((
                    f"g++ -std=c++17 -O1 {inc_str} {cpp_tests[0]} {extra_srcs} -o /tmp/s6_cpptest && /tmp/s6_cpptest",
                    35.0,
                ))
        if (ws / "CMakeLists.txt").is_file():
            flags = " ".join(_detect_cmake_test_flags(ws))
            cmds.append((
                f"rm -rf /tmp/s6_build && cmake -S . -B /tmp/s6_build {flags} && "
                f"cmake --build /tmp/s6_build -j1 && ctest --test-dir /tmp/s6_build --output-on-failure",
                60.0,
            ))
        if (ws / "Makefile").is_file():
            mk_txt = (ws / "Makefile").read_text(encoding="utf-8", errors="replace")[:30000]
            if re.search(r"^test\s*:", mk_txt, re.M):
                cmds.append(("rm -rf /tmp/s6_mk && cp -r . /tmp/s6_mk && make -C /tmp/s6_mk -j1 test", 55.0))
            elif re.search(r"^check\s*:", mk_txt, re.M):
                cmds.append(("rm -rf /tmp/s6_mk && cp -r . /tmp/s6_mk && make -C /tmp/s6_mk -j1 check", 55.0))

    return cmds


def _compute_minimal_replace_ops(rel_path: str, old_text: str, new_text: str) -> list[dict[str, Any]]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    ops: list[dict[str, Any]] = []
    groups = list(sm.get_grouped_opcodes(n=4))
    cur = old_text
    for grp in groups:
        i1, i2 = grp[0][1], grp[-1][2]
        j1, j2 = grp[0][3], grp[-1][4]
        pad = 0
        while True:
            s_i1 = max(0, i1 - pad)
            s_i2 = min(len(old_lines), i2 + pad)
            s_j1 = max(0, j1 - pad)
            s_j2 = min(len(new_lines), j2 + pad)
            old_seg = "".join(old_lines[s_i1:s_i2])
            new_seg = "".join(new_lines[s_j1:s_j2])
            if old_seg and cur.count(old_seg) == 1:
                break
            pad += 4
            if s_i1 == 0 and s_i2 == len(old_lines):
                break
        ops.append({"file": rel_path, "old": old_seg, "new": new_seg})
        cur = cur.replace(old_seg, new_seg, 1)
    if cur != new_text:
        raise RuntimeError(f"Minimal replace reconstruction mismatch for {rel_path}")
    return ops


def build_bugfix_teacher_plans(
    slug: str,
    src_files: list[str],
    test_files: list[str],
    subject: str,
    old_src_map: dict[str, str],
    new_src_map: dict[str, str],
    *,
    use_handover: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build clean multi-turn teacher plan with batched `repo.read`, `<write_file>`/`repo.edit`, optional handover."""
    read_reqs: list[dict[str, Any]] = [{"path": sf, "mode": "outline"} for sf in src_files[:6]]
    if test_files:
        read_reqs.append({"path": test_files[0], "start_line": 1, "end_line": 120})

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect `{slug}` module layout via `repo.atlas` before running upstream tests.",
            "tool": "repo.atlas",
            "args": {},
        },
        {
            "thinking": "Run the real upstream test suite on the parent checkout to observe exact failure diagnostics.",
            "tool": "repo.run_test",
            "args": {},
            "allow_fail": True,
        },
        {
            "thinking": "Parallel-batch read the outlines of affected source files and the failing upstream regression test.",
            "tool": "repo.read",
            "args": {"requests": read_reqs[:12]},
        },
    ]

    if use_handover:
        gold_plan.append({
            "thinking": "Compact diagnostic context with `context.handover` before applying multi-file edits.",
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Repo: {slug}. Reproduced failing upstream test(s) ({', '.join(test_files[:3])}). "
                    f"Target source file(s) to patch: {', '.join(src_files)}. Next: apply minimal fix and re-run repo.run_test."
                )
            },
        })

    compact_batch: dict[str, str] = {}
    large_edits: list[tuple[str, list[dict[str, Any]]]] = []
    for sf in src_files:
        old_txt = old_src_map[sf]
        new_txt = new_src_map[sf]
        if len(new_txt) <= 7000:
            compact_batch[sf] = new_txt
        else:
            ops = _compute_minimal_replace_ops(sf, old_txt, new_txt)
            if sum(len(o["old"]) + len(o["new"]) for o in ops) > 24000:
                raise RuntimeError(f"Edit diff too large for compact teacher turn in {sf}")
            large_edits.append((sf, ops))

    if compact_batch:
        items = list(compact_batch.items())
        for i in range(0, len(items), 2):
            chunk = dict(items[i : i + 2])
            fnames = ", ".join(chunk.keys())
            gold_plan.append({
                "thinking": f"Apply the root-cause fix in `{fnames}` using zero-escape `<write_file>` to resolve: {subject}",
                "write_files": chunk,
            })

    for sf, ops in large_edits:
        gold_plan.append({
            "thinking": f"Apply surgical fix hunk(s) in `{sf}` via `repo.edit` to resolve: {subject}",
            "tool": "repo.edit",
            "args": {"edits": ops},
        })

    gold_plan.extend([
        {
            "thinking": "Re-run the real upstream test suite inside Bubblewrap to confirm the fix passes with zero regressions.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All upstream regression tests pass cleanly. Emit final concise summary without tool calls.",
            "submit": f"Fixed the upstream issue in `{slug}` ({', '.join(src_files)}): {subject}. Verified upstream tests pass cleanly.",
        },
    ])

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: submit unmodified parent checkout without fixing the bug.",
            "submit": "No edits applied (negative control for parent commit failure).",
        }
    ]
    return gold_plan, neg_plan


def _scan_candidate_commits(cand: S1RepoCandidate, repo_dir: Path, max_scan: int = 80) -> list[dict[str, Any]]:
    raw = _git_out(repo_dir, ["log", "--no-merges", f"-n{max_scan}", "--format=%H\t%P\t%s"])
    src_exts = _LANG_SRC_EXTS[cand.language]
    candidates: list[dict[str, Any]] = []

    for line in raw.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        fix_sha, parents_str, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        parents = parents_str.split()
        if len(parents) != 1:
            continue
        parent_sha = parents[0]
        if _SKIP_SUBJECT_RE.search(subject):
            continue
        if not _BUG_GREP_RE.search(subject):
            continue

        try:
            ns_out = _git_out(repo_dir, ["diff", "--name-status", "--no-renames", parent_sha, fix_sha], timeout_s=10)
        except Exception:
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        disqualify = False
        for dline in ns_out.splitlines():
            cols = dline.split("\t")
            if len(cols) < 2:
                continue
            status, rel = cols[0].strip(), cols[1].strip()
            if status not in ("M", "A"):
                disqualify = True
                break
            if _is_doc_or_ci_path(rel):
                continue
            if _is_probable_test_file(rel, cand.language):
                test_files.append(rel)
                continue
            ext = PurePosixPath(rel).suffix.lower()
            if ext in src_exts:
                if status != "M":
                    disqualify = True
                    break
                if cand.subpath and not rel.startswith(cand.subpath + "/"):
                    disqualify = True
                    break
                src_files.append(rel)
            elif ext in _DOC_OR_META_EXTS:
                if PurePosixPath(rel).name in ("Cargo.toml", "Cargo.lock", "package.json", "package-lock.json", "composer.json", "composer.lock", "pom.xml", "build.gradle"):
                    disqualify = True
                    break
            else:
                disqualify = True
                break

        if disqualify or not (1 <= len(src_files) <= 8) or len(test_files) < 1 or len(test_files) > 8:
            continue
        if any(_is_test_path(sf) for sf in src_files):
            continue

        try:
            numstat = _git_out(repo_dir, ["diff", "--numstat", parent_sha, fix_sha, "--", *src_files], timeout_s=10)
            changed = 0
            for nl in numstat.splitlines():
                cols = nl.split("\t")
                if len(cols) >= 2 and cols[0].isdigit() and cols[1].isdigit():
                    changed += int(cols[0]) + int(cols[1])
            if not (1 <= changed <= 280):
                continue
        except Exception:
            continue

        candidates.append({
            "fix_sha": fix_sha,
            "parent_sha": parent_sha,
            "subject": subject,
            "src_files": sorted(src_files),
            "test_files": sorted(test_files),
            "changed_lines": changed,
        })

    # Prefer multi-file fixes first, then clean compact diffs
    candidates.sort(key=lambda c: (0 if len(c["src_files"]) >= 2 else 1, c["changed_lines"]))
    return candidates


def mine_single_s1_repo(
    cand: S1RepoCandidate,
    *,
    out_dir: Path = OUT_DIR,
    checkpoint_path: Path,
    min_files: int = 20,
    max_commits_to_try: int = 8,
) -> dict[str, Any]:
    """Strictly sequential, ephemeral-clone single-repo miner with immediate cleanup."""
    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "slug": cand.slug,
        "language": cand.language,
        "tasks": [],
        "status": "ok",
        "error": None,
        "commits_scanned": 0,
        "commits_tried": 0,
    }
    try:
        with clone_repo_ephemeral(cand.slug, depth=80, timeout_s=90, out_dir=out_dir) as (repo_dir, prov):
            if cand.language == "rust" and _rust_has_external_deps(repo_dir, cand.subpath):
                summary["status"] = "skipped_rust_external_deps"
                return summary

            head_files, head_bytes = count_tree_scale(repo_dir)
            if head_files < min_files:
                summary["status"] = f"skipped_too_few_files({head_files}f)"
                return summary

            bug_hit = dir_has_bug_comment(repo_dir)
            if bug_hit:
                summary["status"] = f"skipped_upstream_bug_comment({bug_hit})"
                return summary

            commits = _scan_candidate_commits(cand, repo_dir, max_scan=80)
            summary["commits_scanned"] = len(commits)
            if not commits:
                summary["status"] = "no_candidate_commits"
                return summary

            used_file_sets: list[set[str]] = []
            infra_failures = 0
            eff_max_try = 4 if cand.language == "cpp" else min(max_commits_to_try, 7)

            for cm in commits:
                if len(summary["tasks"]) >= cand.max_tasks:
                    break
                if summary["commits_tried"] >= eff_max_try:
                    break
                if infra_failures >= 2:
                    summary["status"] = "stopped_infra_deps"
                    break

                sf_set = set(cm["src_files"])
                if sf_set in used_file_sets and len(sf_set) == 1 and len(summary["tasks"]) >= 1:
                    continue

                summary["commits_tried"] += 1
                fix_sha = cm["fix_sha"]
                parent_sha = cm["parent_sha"]
                src_files = cm["src_files"]
                test_files = cm["test_files"]
                subject = cm["subject"]

                old_src_map: dict[str, str] = {}
                new_src_map: dict[str, str] = {}
                bad_src = False
                for sf in src_files:
                    try:
                        raw_old = _git_show_bytes(repo_dir, parent_sha, sf)
                        raw_new = _git_show_bytes(repo_dir, fix_sha, sf)
                        if len(raw_old) > 220_000 or len(raw_new) > 220_000 or b"\x00" in raw_old[:4096]:
                            bad_src = True
                            break
                        old_src_map[sf] = raw_old.decode("utf-8")
                        new_src_map[sf] = raw_new.decode("utf-8")
                        if old_src_map[sf] == new_src_map[sf]:
                            bad_src = True
                            break
                    except Exception:
                        bad_src = True
                        break
                if bad_src:
                    continue

                with make_work_tempdir("s1_ws_", out_dir=out_dir) as td:
                    ws = td / "repo"
                    ws.mkdir()
                    _export_git_tree(repo_dir, parent_sha, ws)
                    trim_huge_non_source_blobs(ws, set(src_files) | set(test_files))

                    try:
                        for tf in test_files:
                            raw_t = _git_show_bytes(repo_dir, fix_sha, tf)
                            tp = ws / tf
                            tp.parent.mkdir(parents=True, exist_ok=True)
                            tp.write_bytes(raw_t)
                    except Exception:
                        continue

                    fcount, tbytes = count_tree_scale(ws)
                    if fcount < min_files:
                        continue
                    if dir_has_bug_comment(ws) is not None:
                        continue

                    cmd_cands = _candidate_test_commands(cand, ws, src_files, test_files)
                    if not cmd_cands:
                        continue

                    verified_cmd = None
                    for test_cmd, timeout_s in cmd_cands:
                        parent_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)
                        if parent_res.get("passed"):
                            continue
                        if _is_infra_failure(parent_res):
                            infra_failures += 1
                            continue

                        for sf in src_files:
                            (ws / sf).write_text(new_src_map[sf], encoding="utf-8")
                        child_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)
                        for sf in src_files:
                            (ws / sf).write_text(old_src_map[sf], encoding="utf-8")

                        if child_res.get("passed") and child_res.get("exit_code") == 0:
                            verified_cmd = (test_cmd, timeout_s, parent_res, child_res)
                            break
                        elif _is_infra_failure(child_res):
                            infra_failures += 1

                    if verified_cmd is None:
                        continue

                    test_cmd, timeout_s, parent_res, child_res = verified_cmd
                    short_sha = fix_sha[:10]
                    task_id = f"s6p-s1-{cand.language}-{_slug_id(cand.slug)}-{short_sha}"

                    try:
                        gold_plan, neg_plan = build_bugfix_teacher_plans(
                            cand.slug,
                            src_files,
                            test_files,
                            subject,
                            old_src_map,
                            new_src_map,
                            use_handover=(len(src_files) >= 3),
                        )
                    except Exception:
                        continue

                    ws_rel, ws_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                        task_id, ws, out_dir=out_dir
                    )

                    fail_tail = ((parent_res.get("stderr") or "") + "\n" + (parent_res.get("stdout") or "")).strip()
                    fail_tail = "\n".join(fail_tail.splitlines()[-18:])[:1200]
                    prompt_text = (
                        f"You are working on a real upstream {cand.language.upper()} repository (`{cand.slug}`, "
                        f"{packed_files} files, {packed_bytes // 1024} KB).\n"
                        f"A regression test suite is currently failing on this checkout. "
                        f"Explore the repository with `repo.atlas`, `repo.search`, `repo.read`, and `repo.run_test`, "
                        f"diagnose the root cause, apply the minimal fix in the non-test source files without modifying tests, "
                        f"re-run `repo.run_test` until all tests pass, and then submit a concise summary.\n\n"
                        f"Reported issue summary: {subject}"
                    )

                    row: dict[str, Any] = {
                        "schema": "lm-exe-large-repo/v1",
                        "id": task_id,
                        "split": "pending",
                        "track": TRACK,
                        "subtrack": SUBTRACK,
                        "operator": "large_repo_bugfix",
                        "engine_family": "large_repo_exec_loop",
                        "env_type": "LargeRepoExecLoopEnv",
                        "lineage": LINEAGE,
                        "language": cand.language,
                        "source_language": cand.language,
                        "oss_repo": prov["repo"],
                        "oss_commit": fix_sha,
                        "oss_parent_commit": parent_sha,
                        "oss_license": prov["license"],
                        "file_count": packed_files,
                        "workspace_bytes": packed_bytes,
                        "edited_file_count": len(src_files),
                        "changed_lines": cm["changed_lines"],
                        "provenance": [
                            {
                                "repo": prov["repo"],
                                "slug": cand.slug,
                                "revision": fix_sha,
                                "parent_revision": parent_sha,
                                "license": prov["license"],
                                "commit_subject": subject,
                                "src_files": src_files,
                                "test_files": test_files,
                            }
                        ],
                        "prompt": prompt_text,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "verifier": {
                            "kind": "large_repo_bugfix",
                            "language": cand.language,
                            "workspace_tar_gz": ws_rel,
                            "workspace_tar_sha256": ws_sha,
                            "test_cmd": test_cmd,
                            "isolate_test_commands": True,
                            "timeout_s": max(25.0, float(timeout_s)),
                            "forbid_test_edits": True,
                            "allow_custom_test_cmd": False,
                            "failing_symptom": fail_tail,
                            "target_files": src_files,
                        },
                    }
                    rec = {
                        "row": row,
                        "gold_plan": gold_plan,
                        "neg_plan": neg_plan,
                        "mine_receipt": {
                            "parent_exit_code": parent_res.get("exit_code"),
                            "parent_passed": bool(parent_res.get("passed")),
                            "parent_duration_s": parent_res.get("duration_s"),
                            "child_exit_code": child_res.get("exit_code"),
                            "child_passed": bool(child_res.get("passed")),
                            "child_duration_s": child_res.get("duration_s"),
                        },
                    }
                    append_jsonl_checkpoint(checkpoint_path, rec)
                    summary["tasks"].append(task_id)
                    used_file_sets.append(sf_set)
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    finally:
        summary["elapsed_s"] = round(time.monotonic() - t0, 1)

    return summary


def mine_track_s1_sequential(
    candidates: list[S1RepoCandidate],
    *,
    out_dir: Path = OUT_DIR,
    lang_targets: dict[str, int],
    total_target: int = 38,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Strictly sequential (--workers 1) Track S1 mining loop with resumable JSONL checkpointing."""
    ckpts_dir = out_dir / "checkpoints"
    ckpt_path = ckpts_dir / "track_s1_mined.jsonl"
    done_log_path = ckpts_dir / "track_s1_repos_tried.jsonl"

    existing_records = load_jsonl_checkpoint(ckpt_path) if resume else []
    tried_slugs: set[str] = set()
    if resume and done_log_path.is_file():
        for rec in load_jsonl_checkpoint(done_log_path):
            if rec.get("slug"):
                tried_slugs.add(str(rec["slug"]))

    lang_counts: dict[str, int] = {}
    for rec in existing_records:
        lg = str((rec.get("row") or {}).get("language") or "")
        lang_counts[lg] = lang_counts.get(lg, 0) + 1

    print(
        f"[Track S1] Starting sequential mine (--workers 1): {len(existing_records)} resumed "
        f"({lang_counts}), target={total_target}, tried={len(tried_slugs)}.",
        flush=True,
    )

    for idx, cand in enumerate(candidates, 1):
        if len(existing_records) >= total_target and all(
            lang_counts.get(lg, 0) >= tgt for lg, tgt in lang_targets.items()
        ):
            break
        if cand.slug in tried_slugs:
            continue
        cur_lg = lang_counts.get(cand.language, 0)
        tgt_lg = lang_targets.get(cand.language, 6)
        if cur_lg >= tgt_lg + 2:
            continue

        print(
            f"  [S1 {idx:3d}/{len(candidates)}] Cloning & mining {cand.language:10s} {cand.slug} "
            f"(have {cur_lg}/{tgt_lg}, total {len(existing_records)}/{total_target})...",
            flush=True,
        )
        summary = mine_single_s1_repo(cand, out_dir=out_dir, checkpoint_path=ckpt_path)
        append_jsonl_checkpoint(done_log_path, summary)
        tried_slugs.add(cand.slug)

        n_new = len(summary["tasks"])
        if n_new > 0:
            existing_records = load_jsonl_checkpoint(ckpt_path)
            lang_counts = {}
            for rec in existing_records:
                lg = str((rec.get("row") or {}).get("language") or "")
                lang_counts[lg] = lang_counts.get(lg, 0) + 1
            print(
                f"      + FOUND {n_new} task(s) from {cand.slug} in {summary['elapsed_s']}s "
                f"-> {lang_counts} (total={len(existing_records)})",
                flush=True,
            )
        else:
            print(
                f"      - 0 tasks from {cand.slug} ({summary['status']}"
                f"{': ' + summary['error'] if summary.get('error') else ''}, "
                f"scanned={summary['commits_scanned']}, tried={summary['commits_tried']}, {summary['elapsed_s']}s)",
                flush=True,
            )

    return load_jsonl_checkpoint(ckpt_path)
