#!/usr/bin/env python3
"""Wave 33 PHP Real-OSS Bridge Side-Effect Task Builder (24 train / 6 eval across 6 disjoint MIT repos).

Train repos (4 x 6 = 24 rows, 12 counterfactual pairs):
  1. tuupola/base32     (MIT) - RFC 4648 / Crockford Base32 codec
  2. tuupola/base62     (MIT) - Base62 byte & integer codec
  3. bramus/router      (MIT) - HTTP URL router & dispatcher
  4. symfony/dotenv     (MIT) - .env parser & environment loader

Eval repos (4 + 2 = 6 rows, 3 counterfactual pairs):
  5. webmozarts/glob    (MIT) - Glob pattern matcher & filter
  6. tuupola/base58     (MIT) - Bitcoin/Flickr Base58 codec
"""

from __future__ import annotations

from typing import Any

from wave33_common import (
    build_and_export_bridge_task,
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
# 1. tuupola/base32 (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_base32() -> list[dict[str, Any]]:
    repo = "tuupola/base32"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {
            "src/Base32/BaseEncoder.php": "src/Base32/BaseEncoder.php",
            "src/Base32/PhpEncoder.php": "src/Base32/PhpEncoder.php",
            "src/Base32/GmpEncoder.php": "src/Base32/GmpEncoder.php",
            "src/Base32.php": "src/Base32.php",
        },
    )
    loader = (
        "<?php\n"
        "require_once __DIR__ . '/src/Base32/BaseEncoder.php';\n"
        "require_once __DIR__ . '/src/Base32/PhpEncoder.php';\n"
        "require_once __DIR__ . '/src/Base32/GmpEncoder.php';\n"
        "require_once __DIR__ . '/src/Base32.php';\n"
        "use Tuupola\\Base32;\n"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = loader + r'''
$base = getenv('API_BASE_URL');
$charset = getenv('B32_CHARSET') ?: 'rfc4648';
$mode = $argv[1] ?? 'encode';
$opts = ($charset === 'crockford')
    ? ['characters' => Base32::CROCKFORD, 'padding' => false]
    : ['characters' => Base32::RFC4648, 'padding' => '='];
$codec = new Base32($opts);

$local = trim(file_get_contents('data/prefix.txt'));
$remote = trim(file_get_contents($base . '/v1/b32-in?mode=' . urlencode($mode)));
if (!is_dir('out')) { mkdir('out', 0755, true); }

if ($mode === 'encode') {
    $res = $codec->encode($local . ':' . $remote);
} else {
    $res = $codec->decode($remote);
}
file_put_contents('out/b32.txt', $res . "\n");
$ctx = stream_context_create([
    'http' => [
        'method' => 'POST',
        'header' => "Content-Type: text/plain\r\n",
        'content' => $res,
    ],
]);
$ack = trim(file_get_contents($base . '/v1/b32-ack', false, $ctx));
unlink('locks/b32.lock');
echo "PHP_B32 mode={$mode} charset={$charset} result={$res} ack={$ack}\n";
'''
    files1 = {**vendor_files, "main.php": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "B32_CHARSET": "rfc4648"},
        "fs": {"data/prefix.txt": "tok\n", "locks/b32.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-b32-cli-a",
            "family": "w33-php-b32-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["encode"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b32-in", "query": {"mode": "encode"}, "status": 200, "body": "alpha"},
                {"method": "POST", "path": "/v1/b32-ack", "status": 200, "body": "ok-rfc"},
            ],
        },
        {
            "id": "w33-php-b32-cli-b",
            "family": "w33-php-b32-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["encode"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "B32_CHARSET": "crockford"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b32-in", "query": {"mode": "encode"}, "status": 200, "body": "alpha"},
                {"method": "POST", "path": "/v1/b32-ack", "status": 200, "body": "ok-crockford"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b32-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI integer encoding/decoding from stdin + stage overwrite
    main_cli2 = loader + r'''
$codec = new Base32(['characters' => Base32::CROCKFORD, 'padding' => false]);
$lines = array_filter(array_map('trim', explode("\n", trim(stream_get_contents(STDIN)))));
$out = [];
$sum = 0;
foreach ($lines as $n) {
    $enc = $codec->encodeInteger((int)$n);
    $dec = $codec->decodeInteger($enc);
    $sum += $dec;
    $out[] = "{$n}=>{$enc}";
}
if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/ids.txt', "draft\n");
file_put_contents('out/ids.txt', implode("\n", $out) . "\n");
unlink('tmp/b32.flag');
echo "PHP_B32_INT count=" . count($out) . " sum={$sum}\n";
'''
    files2 = {**vendor_files, "main.php": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-php-b32-int-a",
            "family": "w33-php-b32-int",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "32\n1024\n65535\n",
            "initialWorld": {"fs": {"tmp/b32.flag": "1"}},
        },
        {
            "id": "w33-php-b32-int-b",
            "family": "w33-php-b32-int",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "7\n512\n",
            "initialWorld": {"fs": {"tmp/b32.flag": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b32-int",
        features=["cli", "stdin", "fs-overwrite", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = loader + r'''
function transform_b32(string $inPath, string $outPath, bool $decode): array {
    $codec = new Base32(['characters' => Base32::RFC4648, 'padding' => '=']);
    $raw = trim(file_get_contents($inPath));
    $res = $decode ? $codec->decode($raw) : $codec->encode($raw);
    $dir = dirname($outPath);
    if (!is_dir($dir)) { mkdir($dir, 0755, true); }
    file_put_contents($outPath, $res . "\n");
    return ['mode' => $decode ? 'decode' : 'encode', 'result' => $res, 'len' => strlen($res)];
}
'''
    files3 = {**vendor_files, "main.php": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-php-b32-fn-a",
            "family": "w33-php-b32-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "transform_b32",
            "files": files3,
            "args": ["in/v.txt", "out/v.txt", False],
            "initialWorld": {"fs": {"in/v.txt": "wave33\n"}},
        },
        {
            "id": "w33-php-b32-fn-b",
            "family": "w33-php-b32-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "transform_b32",
            "files": files3,
            "args": ["in/v.txt", "out/v.txt", True],
            "initialWorld": {"fs": {"in/v.txt": "O5QXMZJTMQ======\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b32-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 2. tuupola/base62 (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_base62() -> list[dict[str, Any]]:
    repo = "tuupola/base62"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {
            "src/Base62/BaseEncoder.php": "src/Base62/BaseEncoder.php",
            "src/Base62/PhpEncoder.php": "src/Base62/PhpEncoder.php",
            "src/Base62/GmpEncoder.php": "src/Base62/GmpEncoder.php",
            "src/Base62/BcmathEncoder.php": "src/Base62/BcmathEncoder.php",
            "src/Base62.php": "src/Base62.php",
        },
    )
    loader = (
        "<?php\n"
        "require_once __DIR__ . '/src/Base62/BaseEncoder.php';\n"
        "require_once __DIR__ . '/src/Base62/PhpEncoder.php';\n"
        "require_once __DIR__ . '/src/Base62/GmpEncoder.php';\n"
        "require_once __DIR__ . '/src/Base62/BcmathEncoder.php';\n"
        "require_once __DIR__ . '/src/Base62.php';\n"
        "use Tuupola\\Base62;\n"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = loader + r'''
$base = getenv('API_BASE_URL');
$alphabet = getenv('B62_ALPHABET') === 'inverted' ? Base62::INVERTED : Base62::GMP;
$codec = new Base62(['characters' => $alphabet]);
$seed = trim(file_get_contents('data/seed.txt'));
$remote = trim(file_get_contents($base . '/v1/b62-msg'));
$encoded = $codec->encode($seed . '|' . $remote);
$roundtrip = $codec->decode($encoded);
if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/token.b62', $encoded . "\n");
$ctx = stream_context_create([
    'http' => [
        'method' => 'POST',
        'header' => "Content-Type: text/plain\r\n",
        'content' => $encoded,
    ],
]);
$ack = trim(file_get_contents($base . '/v1/b62-store', false, $ctx));
unlink('locks/b62.lock');
echo "PHP_B62 enc={$encoded} match=" . ($roundtrip === $seed . '|' . $remote ? '1' : '0') . " ack={$ack}\n";
'''
    files1 = {**vendor_files, "main.php": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "B62_ALPHABET": "gmp"},
        "fs": {"data/seed.txt": "s9\n", "locks/b62.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-b62-cli-a",
            "family": "w33-php-b62-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b62-msg", "status": 200, "body": "order-101"},
                {"method": "POST", "path": "/v1/b62-store", "status": 200, "body": "ok-gmp"},
            ],
        },
        {
            "id": "w33-php-b62-cli-b",
            "family": "w33-php-b62-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "B62_ALPHABET": "inverted"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b62-msg", "status": 200, "body": "order-101"},
                {"method": "POST", "path": "/v1/b62-store", "status": 200, "body": "ok-inv"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b62-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI short-URL integer mapper
    main_cli2 = loader + r'''
$codec = new Base62();
$prefix = getenv('URL_PREFIX') ?: 'https://s.io/';
$nums = array_filter(array_map('trim', explode("\n", trim(file_get_contents('data/ids.txt')))));
$lines = [];
foreach ($nums as $n) {
    $lines[] = $prefix . $codec->encodeInteger((int)$n);
}
if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/links.txt', implode("\n", $lines) . "\n");
unlink('data/ids.lock');
echo "PHP_LINKS count=" . count($lines) . " first=" . $lines[0] . "\n";
'''
    files2 = {**vendor_files, "main.php": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-php-b62-links-a",
            "family": "w33-php-b62-links",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"URL_PREFIX": "https://a.io/"}, "fs": {"data/ids.txt": "125\n98765\n", "data/ids.lock": "1"}},
        },
        {
            "id": "w33-php-b62-links-b",
            "family": "w33-php-b62-links",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {"env": {"URL_PREFIX": "https://b.io/"}, "fs": {"data/ids.txt": "4096\n", "data/ids.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b62-links",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = loader + r'''
function encode_int_batch(string $inPath, string $outPath, bool $inverted): array {
    $codec = new Base62(['characters' => $inverted ? Base62::INVERTED : Base62::GMP]);
    $nums = array_map('intval', array_filter(array_map('trim', explode("\n", trim(file_get_contents($inPath))))));
    $encoded = array_map(fn($n) => $codec->encodeInteger($n), $nums);
    $dir = dirname($outPath);
    if (!is_dir($dir)) { mkdir($dir, 0755, true); }
    file_put_contents($outPath, implode(",", $encoded) . "\n");
    return ['inverted' => $inverted, 'encoded' => $encoded];
}
'''
    files3 = {**vendor_files, "main.php": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-php-b62-fn-a",
            "family": "w33-php-b62-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "encode_int_batch",
            "files": files3,
            "args": ["in/n.txt", "out/n.b62", False],
            "initialWorld": {"fs": {"in/n.txt": "61\n62\n3844\n"}},
        },
        {
            "id": "w33-php-b62-fn-b",
            "family": "w33-php-b62-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "encode_int_batch",
            "files": files3,
            "args": ["in/n.txt", "out/n.b62", True],
            "initialWorld": {"fs": {"in/n.txt": "61\n62\n3844\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-b62-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 3. bramus/router (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_bramus_router() -> list[dict[str, Any]]:
    repo = "bramus/router"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {"src/Bramus/Router/Router.php": "src/Bramus/Router/Router.php"},
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = r'''<?php
require_once __DIR__ . '/src/Bramus/Router/Router.php';
use Bramus\Router\Router;

$base = getenv('API_BASE_URL');
$reqPath = $argv[1] ?? '/users/7';
$method = strtoupper($argv[2] ?? 'GET');
$_SERVER['REQUEST_METHOD'] = $method;
$_SERVER['REQUEST_URI'] = $reqPath;
$_SERVER['SCRIPT_NAME'] = '/index.php';

$role = trim(file_get_contents('config/role.txt'));
$router = new Router();
$result = '';

$router->get('/users/(\d+)', function ($id) use (&$result, $base, $role) {
    $profile = trim(file_get_contents($base . '/v1/user-info?id=' . $id));
    $result = "USER:{$id}:{$role}:{$profile}";
});
$router->post('/orders/([a-z0-9-]+)', function ($oid) use (&$result, $base, $role) {
    $ctx = stream_context_create([
        'http' => [
            'method' => 'POST',
            'header' => "Content-Type: text/plain\r\n",
            'content' => "order={$oid}&role={$role}",
        ],
    ]);
    $ack = trim(file_get_contents($base . '/v1/order-submit', false, $ctx));
    $result = "ORDER:{$oid}:{$ack}";
});
$router->set404(function () use (&$result, $reqPath) {
    $result = "NOT_FOUND:{$reqPath}";
});
$router->run();

if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/dispatch.log', $result . "\n");
unlink('locks/router.lock');
echo "ROUTER_OK {$result}\n";
'''
    files1 = {**vendor_files, "main.php": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"config/role.txt": "admin\n", "locks/router.lock": "1"},
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-router-cli-a",
            "family": "w33-php-router-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["/users/42", "GET"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/user-info", "query": {"id": "42"}, "status": 200, "body": "alice"},
            ],
        },
        {
            "id": "w33-php-router-cli-b",
            "family": "w33-php-router-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["/orders/ord-99", "POST"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "POST", "path": "/v1/order-submit", "status": 200, "body": "queued"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-router-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI before-middleware + mount + 404 fallback
    main_cli2 = r'''<?php
require_once __DIR__ . '/src/Bramus/Router/Router.php';
use Bramus\Router\Router;

$uri = $argv[1] ?? '/api/v1/ping';
$auth = getenv('AUTH_TOKEN') ?: '';
$_SERVER['REQUEST_METHOD'] = 'GET';
$_SERVER['REQUEST_URI'] = $uri;
$_SERVER['SCRIPT_NAME'] = '/index.php';

$trace = [];
$router = new Router();
$router->before('GET', '/api/.*', function () use (&$trace, $auth) {
    $trace[] = $auth !== '' ? 'auth:ok' : 'auth:anon';
});
$router->mount('/api/v1', function () use ($router, &$trace) {
    $router->get('/ping', function () use (&$trace) { $trace[] = 'handler:ping'; });
    $router->get('/items/(\w+)', function ($slug) use (&$trace) { $trace[] = "handler:item:{$slug}"; });
});
$router->set404(function () use (&$trace) { $trace[] = 'handler:404'; });
$router->run();

if (!is_dir('out')) { mkdir('out', 0755, true); }
$out = implode('|', $trace);
file_put_contents('out/trace.txt', $out . "\n");
unlink('tmp/req.lock');
echo "MOUNT_OK {$out}\n";
'''
    files2 = {**vendor_files, "main.php": main_cli2}
    rows.extend(_export_pair(
        {
            "id": "w33-php-router-mount-a",
            "family": "w33-php-router-mount",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": ["/api/v1/items/widget"],
            "stdin": "",
            "initialWorld": {"env": {"AUTH_TOKEN": "sec123"}, "fs": {"tmp/req.lock": "1"}},
        },
        {
            "id": "w33-php-router-mount-b",
            "family": "w33-php-router-mount",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": ["/api/v1/unknown"],
            "stdin": "",
            "initialWorld": {"env": {"AUTH_TOKEN": ""}, "fs": {"tmp/req.lock": "1"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-router-mount",
        features=["cli", "fs-unlink"],
    ))

    # Pair 3: Function mode
    main_fn = r'''<?php
require_once __DIR__ . '/src/Bramus/Router/Router.php';
use Bramus\Router\Router;

function dispatch_route(string $method, string $uri, string $logPath): array {
    $_SERVER['REQUEST_METHOD'] = strtoupper($method);
    $_SERVER['REQUEST_URI'] = $uri;
    $_SERVER['SCRIPT_NAME'] = '/index.php';
    $router = new Router();
    $res = ['status' => 404, 'route' => 'none'];
    $router->get('/docs/(\w+)/(\d+)', function ($cat, $num) use (&$res) {
        $res = ['status' => 200, 'route' => "doc:{$cat}:{$num}"];
    });
    $router->set404(function () use (&$res, $uri) {
        $res = ['status' => 404, 'route' => "miss:{$uri}"];
    });
    $router->run();
    $dir = dirname($logPath);
    if (!is_dir($dir)) { mkdir($dir, 0755, true); }
    file_put_contents($logPath, $res['status'] . ' ' . $res['route'] . "\n");
    return $res;
}
'''
    files3 = {**vendor_files, "main.php": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-php-router-fn-a",
            "family": "w33-php-router-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "dispatch_route",
            "files": files3,
            "args": ["GET", "/docs/guide/12", "out/route.log"],
            "initialWorld": {"fs": {"keep.txt": "ok"}},
        },
        {
            "id": "w33-php-router-fn-b",
            "family": "w33-php-router-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "dispatch_route",
            "files": files3,
            "args": ["GET", "/docs/guide/abc", "out/route.log"],
            "initialWorld": {"fs": {"keep.txt": "ok"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-router-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 4. symfony/dotenv (Train, 6 rows / 3 pairs)
# ---------------------------------------------------------------------------

def _build_symfony_dotenv() -> list[dict[str, Any]]:
    repo = "symfony/dotenv"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {
            "src/Exception/ExceptionInterface.php": "Exception/ExceptionInterface.php",
            "src/Exception/FormatExceptionContext.php": "Exception/FormatExceptionContext.php",
            "src/Exception/FormatException.php": "Exception/FormatException.php",
            "src/Exception/PathException.php": "Exception/PathException.php",
            "src/Dotenv.php": "Dotenv.php",
        },
    )
    loader = (
        "<?php\n"
        "require_once __DIR__ . '/src/Exception/ExceptionInterface.php';\n"
        "require_once __DIR__ . '/src/Exception/FormatExceptionContext.php';\n"
        "require_once __DIR__ . '/src/Exception/FormatException.php';\n"
        "require_once __DIR__ . '/src/Exception/PathException.php';\n"
        "require_once __DIR__ . '/src/Dotenv.php';\n"
        "use Symfony\\Component\\Dotenv\\Dotenv;\n"
    )
    rows: list[dict[str, Any]] = []

    main_cli1 = loader + r'''
$base = getenv('API_BASE_URL');
$envName = $argv[1] ?? 'dev';
$dotenv = new Dotenv();
$local = $dotenv->parse(file_get_contents('config/.env'), 'config/.env');
$remoteRaw = file_get_contents($base . '/v1/dotenv?env=' . urlencode($envName));
$remote = $dotenv->parse($remoteRaw, 'remote.env');
$merged = array_merge($local, $remote);
ksort($merged);

$lines = [];
foreach ($merged as $k => $v) {
    $lines[] = "{$k}={$v}";
}
if (!is_dir('out')) { mkdir('out', 0755, true); }
$body = implode("\n", $lines) . "\n";
file_put_contents('out/resolved.env', $body);
$ctx = stream_context_create([
    'http' => [
        'method' => 'POST',
        'header' => "Content-Type: text/plain\r\n",
        'content' => $body,
    ],
]);
$ack = trim(file_get_contents($base . '/v1/dotenv-ack', false, $ctx));
unlink('locks/env.lock');
echo "SYMFONY_DOTENV env={$envName} keys=" . count($merged) . " dsn={$merged['APP_DSN']} ack={$ack}\n";
'''
    files1 = {**vendor_files, "main.php": main_cli1}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {
            "config/.env": "APP_HOST=localhost\nAPP_PORT=8000\nAPP_DSN=\"http://${APP_HOST}:${APP_PORT}\"\n",
            "locks/env.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-dotenv-cli-a",
            "family": "w33-php-dotenv-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["prod"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/dotenv", "query": {"env": "prod"}, "status": 200,
                 "body": "APP_HOST=api.prod\nAPP_PORT=443\nAPP_DSN=\"https://${APP_HOST}:${APP_PORT}\"\n"},
                {"method": "POST", "path": "/v1/dotenv-ack", "status": 200, "body": "ok-prod"},
            ],
        },
        {
            "id": "w33-php-dotenv-cli-b",
            "family": "w33-php-dotenv-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["qa"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/dotenv", "query": {"env": "qa"}, "status": 200,
                 "body": "APP_HOST=qa.internal\nAPP_DEBUG=1\n"},
                {"method": "POST", "path": "/v1/dotenv-ack", "status": 200, "body": "ok-qa"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-dotenv-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: CLI variable expansion & default syntax `${VAR:-default}` + load vs overload
    main_cli2 = loader + r'''
$dotenv = new Dotenv();
$overload = getenv('ALLOW_OVERLOAD') === '1';
if ($overload) {
    $dotenv->overload('env/base.env', 'env/extra.env');
} else {
    $dotenv->load('env/base.env', 'env/extra.env');
}
$tier = $_ENV['TIER'] ?? getenv('TIER');
$workers = $_ENV['WORKERS'] ?? getenv('WORKERS');
$url = $_ENV['SERVICE_URL'] ?? getenv('SERVICE_URL');
$out = "tier={$tier} workers={$workers} url={$url}\n";
if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/summary.txt', $out);
unlink('env/pending.flag');
echo "DOTENV_LOAD overload=" . ($overload ? '1' : '0') . " " . trim($out) . "\n";
'''
    files2 = {**vendor_files, "main.php": main_cli2}
    iw2 = {
        "env": {"ALLOW_OVERLOAD": "1", "TIER": "platinum"},
        "fs": {
            "env/base.env": "TIER=bronze\nWORKERS=2\nSERVICE_URL=\"https://${TIER}.svc\"\n",
            "env/extra.env": "TIER=gold\nWORKERS=8\n",
            "env/pending.flag": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-dotenv-load-a",
            "family": "w33-php-dotenv-load",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": iw2,
        },
        {
            "id": "w33-php-dotenv-load-b",
            "family": "w33-php-dotenv-load",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files2,
            "argv": [],
            "stdin": "",
            "initialWorld": {**iw2, "env": {"ALLOW_OVERLOAD": "0", "TIER": "platinum"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-dotenv-load",
        features=["cli", "env-precedence", "fs-unlink"],
    ))

    # Pair 3: Function mode returning parsed map vs FormatException on malformed .env
    main_fn = loader + r'''
function parse_env_file(string $inPath, string $outPath): array {
    $dotenv = new Dotenv();
    $raw = file_get_contents($inPath);
    try {
        $vars = $dotenv->parse($raw, $inPath);
    } catch (\Throwable $e) {
        $dir = dirname($outPath);
        if (!is_dir($dir)) { mkdir($dir, 0755, true); }
        file_put_contents($outPath, "ERR:" . get_class($e) . "\n");
        throw $e;
    }
    ksort($vars);
    $dir = dirname($outPath);
    if (!is_dir($dir)) { mkdir($dir, 0755, true); }
    file_put_contents($outPath, json_encode($vars, JSON_UNESCAPED_SLASHES) . "\n");
    return $vars;
}
'''
    files3 = {**vendor_files, "main.php": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-php-dotenv-fn-a",
            "family": "w33-php-dotenv-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "parse_env_file",
            "files": files3,
            "args": ["in/ok.env", "out/parsed.json"],
            "initialWorld": {"fs": {"in/ok.env": "A=hello\nB=\"${A}_world\"\n"}},
        },
        {
            "id": "w33-php-dotenv-fn-b",
            "family": "w33-php-dotenv-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "parse_env_file",
            "files": files3,
            "args": ["in/ok.env", "out/parsed.json"],
            "initialWorld": {"fs": {"in/ok.env": "A=\"unterminated\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="train",
        pair_id="w33-pair-php-dotenv-fn",
        features=["function", "error-throw"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 5. cocur/slugify (Eval, 4 rows / 2 pairs)
# ---------------------------------------------------------------------------

def _build_cocur_slugify() -> list[dict[str, Any]]:
    repo = "cocur/slugify"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {
            "src/SlugifyInterface.php": "src/SlugifyInterface.php",
            "src/RuleProvider/RuleProviderInterface.php": "src/RuleProvider/RuleProviderInterface.php",
            "src/RuleProvider/DefaultRuleProvider.php": "src/RuleProvider/DefaultRuleProvider.php",
            "src/Slugify.php": "src/Slugify.php",
        },
    )
    loader = (
        "<?php\n"
        "require_once __DIR__ . '/src/SlugifyInterface.php';\n"
        "require_once __DIR__ . '/src/RuleProvider/RuleProviderInterface.php';\n"
        "require_once __DIR__ . '/src/RuleProvider/DefaultRuleProvider.php';\n"
        "require_once __DIR__ . '/src/Slugify.php';\n"
        "use Cocur\\Slugify\\Slugify;\n"
    )
    rows: list[dict[str, Any]] = []

    main_cli = loader + r'''
$base = getenv('API_BASE_URL');
$sep = getenv('SLUG_SEP') ?: '-';
$ruleset = $argv[1] ?? 'default';
$slugify = new Slugify(['separator' => $sep, 'rulesets' => ['default', $ruleset]]);
$titles = array_values(array_filter(array_map('trim', explode("\n", trim(file_get_contents('data/titles.txt'))))));
$remoteTitle = trim(file_get_contents($base . '/v1/title?ruleset=' . urlencode($ruleset)));
$titles[] = $remoteTitle;
$slugs = array_map(fn($t) => $slugify->slugify($t), $titles);

if (!is_dir('out')) { mkdir('out', 0755, true); }
$body = implode("\n", $slugs) . "\n";
file_put_contents('out/slugs.txt', $body);
$ctx = stream_context_create([
    'http' => [
        'method' => 'POST',
        'header' => "Content-Type: text/plain\r\n",
        'content' => $body,
    ],
]);
$ack = trim(file_get_contents($base . '/v1/slugs-ack', false, $ctx));
unlink('locks/slug.lock');
echo "SLUG_OK ruleset={$ruleset} sep={$sep} count=" . count($slugs) . " last=" . end($slugs) . " ack={$ack}\n";
'''
    files1 = {**vendor_files, "main.php": main_cli}
    iw1 = {
        "env": {"API_BASE_URL": "http://api.local", "SLUG_SEP": "-"},
        "fs": {
            "data/titles.txt": "Hello World 2026!\nÜber Café Guide\n",
            "locks/slug.lock": "1",
        },
    }
    rows.extend(_export_pair(
        {
            "id": "w33-php-slugify-cli-a",
            "family": "w33-php-slugify-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["german"],
            "stdin": "",
            "initialWorld": iw1,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/title", "query": {"ruleset": "german"}, "status": 200, "body": "Straße & Größe"},
                {"method": "POST", "path": "/v1/slugs-ack", "status": 200, "body": "ok-de"},
            ],
        },
        {
            "id": "w33-php-slugify-cli-b",
            "family": "w33-php-slugify-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files1,
            "argv": ["french"],
            "stdin": "",
            "initialWorld": {**iw1, "env": {"API_BASE_URL": "http://api.local", "SLUG_SEP": "_"}},
            "httpFixtures": [
                {"method": "GET", "path": "/v1/title", "query": {"ruleset": "french"}, "status": 200, "body": "Straße & Größe"},
                {"method": "POST", "path": "/v1/slugs-ack", "status": 200, "body": "ok-fr"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-php-slugify-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    ))

    # Pair 2: Function mode
    main_fn = loader + r'''
function slugify_manifest(string $inPath, string $outPath, string $sep, bool $lowercase): array {
    $slugify = new Slugify(['separator' => $sep, 'lowercase' => $lowercase]);
    $lines = array_values(array_filter(array_map('trim', explode("\n", trim(file_get_contents($inPath))))));
    $slugs = array_map(fn($l) => $slugify->slugify($l), $lines);
    $dir = dirname($outPath);
    if (!is_dir($dir)) { mkdir($dir, 0755, true); }
    file_put_contents($outPath, implode("\n", $slugs) . "\n");
    return ['sep' => $sep, 'lowercase' => $lowercase, 'slugs' => $slugs];
}
'''
    files2 = {**vendor_files, "main.php": main_fn}
    rows.extend(_export_pair(
        {
            "id": "w33-php-slugify-fn-a",
            "family": "w33-php-slugify-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "slugify_manifest",
            "files": files2,
            "args": ["in/items.txt", "out/slugs.txt", "-", True],
            "initialWorld": {"fs": {"in/items.txt": "Release Notes v2\nAPI Quick Start!\n"}},
        },
        {
            "id": "w33-php-slugify-fn-b",
            "family": "w33-php-slugify-fn",
            "language": "php",
            "executionKind": "function",
            "entryFile": "main.php",
            "entry": "slugify_manifest",
            "files": files2,
            "args": ["in/items.txt", "out/slugs.txt", "_", False],
            "initialWorld": {"fs": {"in/items.txt": "Release Notes v2\nAPI Quick Start!\n"}},
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-php-slugify-fn",
        features=["function", "sandbox-fs"],
    ))
    return rows


# ---------------------------------------------------------------------------
# 6. tuupola/base58 (Eval, 2 rows / 1 pair)
# ---------------------------------------------------------------------------

def _build_base58() -> list[dict[str, Any]]:
    repo = "tuupola/base58"
    vendor_files, meta, oss_files = read_repo_files(
        "php",
        repo,
        {
            "src/Base58/BaseEncoder.php": "src/Base58/BaseEncoder.php",
            "src/Base58/PhpEncoder.php": "src/Base58/PhpEncoder.php",
            "src/Base58/GmpEncoder.php": "src/Base58/GmpEncoder.php",
            "src/Base58/BcmathEncoder.php": "src/Base58/BcmathEncoder.php",
            "src/Base58.php": "src/Base58.php",
        },
    )
    main_cli = r'''<?php
require_once __DIR__ . '/src/Base58/BaseEncoder.php';
require_once __DIR__ . '/src/Base58/PhpEncoder.php';
require_once __DIR__ . '/src/Base58/GmpEncoder.php';
require_once __DIR__ . '/src/Base58/BcmathEncoder.php';
require_once __DIR__ . '/src/Base58.php';
use Tuupola\Base58;

$base = getenv('API_BASE_URL');
$flavor = $argv[1] ?? 'bitcoin';
$codec = new Base58(['characters' => $flavor === 'flickr' ? Base58::FLICKR : Base58::BITCOIN]);
$tag = trim(file_get_contents('data/tag.txt'));
$payload = trim(file_get_contents($base . '/v1/b58-src?flavor=' . urlencode($flavor)));
$enc = $codec->encode($tag . ':' . $payload);
if (!is_dir('out')) { mkdir('out', 0755, true); }
file_put_contents('out/b58.txt', $enc . "\n");
$ctx = stream_context_create([
    'http' => [
        'method' => 'POST',
        'header' => "Content-Type: text/plain\r\n",
        'content' => $enc,
    ],
]);
$ack = trim(file_get_contents($base . '/v1/b58-ack', false, $ctx));
unlink('locks/b58.lock');
echo "PHP_B58 flavor={$flavor} enc={$enc} ack={$ack}\n";
'''
    files = {**vendor_files, "main.php": main_cli}
    iw = {
        "env": {"API_BASE_URL": "http://api.local"},
        "fs": {"data/tag.txt": "key\n", "locks/b58.lock": "1"},
    }
    return _export_pair(
        {
            "id": "w33-php-b58-cli-a",
            "family": "w33-php-b58-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files,
            "argv": ["bitcoin"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b58-src", "query": {"flavor": "bitcoin"}, "status": 200, "body": "addr-77"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-btc"},
            ],
        },
        {
            "id": "w33-php-b58-cli-b",
            "family": "w33-php-b58-cli",
            "language": "php",
            "executionKind": "cli",
            "entryFile": "main.php",
            "files": files,
            "argv": ["flickr"],
            "stdin": "",
            "initialWorld": iw,
            "httpFixtures": [
                {"method": "GET", "path": "/v1/b58-src", "query": {"flavor": "flickr"}, "status": 200, "body": "addr-77"},
                {"method": "POST", "path": "/v1/b58-ack", "status": 200, "body": "ok-flk"},
            ],
        },
        oss_meta=meta,
        oss_files=oss_files,
        split="eval",
        pair_id="w33-pair-php-b58-cli",
        features=["cli", "http-proxy", "fs-unlink"],
    )


def build_php_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_base32())
    train.extend(_build_base62())
    train.extend(_build_bramus_router())
    train.extend(_build_symfony_dotenv())

    ev: list[dict[str, Any]] = []
    ev.extend(_build_cocur_slugify())
    ev.extend(_build_base58())
    return train, ev
