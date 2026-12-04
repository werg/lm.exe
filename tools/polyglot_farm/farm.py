#!/usr/bin/env python3
"""Run pinned upstream OSS suites; each completed case is saved independently."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / 'cases.json').read_text())

def run_command(args, cwd, timeout):
    return subprocess.run(args, cwd=cwd, text=True, errors='replace', stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=timeout, check=False)

def fingerprint(case, tool_dirs=()):
    inputs = [json.dumps(case, sort_keys=True).encode(), Path(__file__).read_bytes(),
              os.pathsep.join(map(str, tool_dirs)).encode()]
    return hashlib.sha256(b'\0'.join(inputs)).hexdigest()


def snapshot(root):
    files = {}
    for path in root.rglob('*'):
        key = str(path.relative_to(root))
        if path.is_symlink():
            files[key] = {'symlink': os.readlink(path)}
        elif path.is_file():
            with path.open('rb') as stream:
                files[key] = {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    return files


def tool_path(path):
    return path / 'bin' if (path / 'bin').is_dir() else path


def sandbox_command(case, work, tool_dirs):
    paths = [*(tool_path(path) for path in tool_dirs), Path('/usr/bin'), Path('/bin')]
    args = ['bwrap', '--unshare-all', '--die-with-parent', '--clearenv',
            '--proc', '/proc', '--dev', '/dev', '--bind', str(work / 'tmp'), '/tmp',
            '--ro-bind', '/usr', '/usr']
    for path in ('/bin', '/lib', '/lib64', '/sbin'):
        if Path(path).is_symlink():
            args += ['--symlink', os.readlink(path), path]
        elif Path(path).exists():
            args += ['--ro-bind', path, path]
    for path in ('/nix/store', '/etc/alternatives', '/etc/ld.so.cache', '/etc/passwd', '/etc/group', '/etc/localtime'):
        if Path(path).exists():
            args += ['--ro-bind', path, path]
    for path in tool_dirs:
        args += ['--ro-bind', str(path), str(path)]
    env = {'PATH': ':'.join(map(str, paths)), 'HOME': '/work/home', 'TMPDIR': '/work/tmp',
           'LANG': 'C.UTF-8', 'GOTOOLCHAIN': 'local', 'GOPROXY': 'off', 'CARGO_NET_OFFLINE': 'true'}
    env.update(case.get('env', {}))
    for key, value in env.items():
        args += ['--setenv', key, value]
    args += ['--bind', str(work), '/work',
             '--chdir', str(Path('/work/source') / case.get('cwd', '.')),
             '--', 'strace', '-f', '-qq', '-s', '200', '-e',
             'trace=%file,%network,%process', '-o', '/work/syscalls.log']
    return args + case['command']


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2)
        tmp.write('\n')
    os.replace(tmp.name, path)


def acquire(case, cache):
    cache.mkdir(parents=True, exist_ok=True)
    repo = cache / (case['id'] + '.git')
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            candidate = Path(tmp) / 'source.git'
            subprocess.run(['git', 'init', '--quiet', '--bare', str(candidate)], check=True, timeout=30)
            fetch = run_command(['git', '-C', str(candidate), 'fetch', '--depth=1', case['source'], case['revision']], cache, 180)
            if fetch.returncode:
                raise RuntimeError('fetch failed: ' + fetch.stderr[-2000:])
            candidate.rename(repo)
    revision = case['revision']
    found = run_command(['git', '-C', str(repo), 'cat-file', '-e', revision + '^{commit}'], cache, 30)
    if found.returncode:
        fetch = run_command(['git', '-C', str(repo), 'fetch', '--depth=1', case['source'], revision], cache, 180)
        if fetch.returncode:
            raise RuntimeError('fetch failed: ' + fetch.stderr[-2000:])
    return repo


def execute(case, cache, out, tool_dirs=()):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / (case['id'] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run_case(case, cache, out, tool_dirs)


def run_case(case, cache, out, tool_dirs):
    case_hash = fingerprint(case, tool_dirs)
    result_path = out / (case['id'] + '.json')
    if result_path.exists():
        try:
            previous = json.loads(result_path.read_text())
            if previous.get('case_hash') == case_hash and previous.get('status') == 'verified':
                return previous
        except (OSError, ValueError):
            pass
    result = {'id': case['id'], 'language': case['language'], 'case_hash': case_hash,
              'source': case['source'], 'revision': case['revision'], 'license': case['license'],
              'license_path': case['license_path'], 'command': case['command'], 'status': 'unavailable'}
    try:
        search_path = os.pathsep.join(map(str, (*(tool_path(path) for path in tool_dirs), '/usr/bin', '/bin')))
        runtime = {}
        for binary in ('git', 'bwrap', 'strace', case['command'][0], *case.get('requires', [])):
            path = shutil.which(binary, path=search_path)
            if not path:
                raise RuntimeError('missing executable: ' + binary)
            real_path = Path(path).resolve()
            with real_path.open('rb') as stream:
                runtime[binary] = {'path': str(real_path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
        result['runtime'] = runtime
        repo = acquire(case, cache)
        with tempfile.TemporaryDirectory(prefix='polyglot-farm-') as tmp:
            work = Path(tmp) / 'work'
            work.mkdir()
            for name in ('home', 'tmp'):
                (work / name).mkdir()
            source = work / 'source'
            source.mkdir()
            # Export the commit tree, including upstream tests marked export-ignore.
            git = ['git', '-C', str(repo)]
            git_env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
            subprocess.run(git + ['read-tree', case['revision']], env=git_env, check=True, timeout=60)
            # checkout-index honors an explicit list of paths for suites in very large repositories.
            checkout = git + ['--work-tree=' + str(source), 'checkout-index', '--prefix', str(source) + '/']
            if 'paths' in case:
                paths = subprocess.check_output(git + ['ls-files', '-z', '--', *case['paths'], case['license_path']],
                                                env=git_env, timeout=60)
                subprocess.run(checkout + ['-z', '--stdin'], input=paths, env=git_env, check=True, timeout=120)
            else:
                subprocess.run(checkout + ['-a'], env=git_env, check=True, timeout=120)
            license_file = source / case['license_path']
            if not license_file.is_file():
                raise RuntimeError('license file missing')
            result['license_sha256'] = hashlib.sha256(license_file.read_bytes()).hexdigest()
            before = snapshot(source)
            p = run_command(sandbox_command(case, work, tool_dirs), work, case.get('timeout', 120))
            after = snapshot(source)
            created_or_changed = {key: value for key, value in after.items() if before.get(key) != value}
            removed = sorted(before.keys() - after.keys())
            output_artifacts = all(key in created_or_changed for key in case.get('artifacts', ()))
            result.update(exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr,
                          source_world={'created_or_changed': created_or_changed, 'removed': removed})
            trace = work / 'syscalls.log'
            if not trace.exists():
                raise RuntimeError('native observation unavailable: ' + p.stderr[-2000:])
            trace_bytes = trace.read_bytes()
            counts = Counter(match.decode() for match in re.findall(rb'^\s*(?:\d+\s+)?([a-z_0-9]+)\(', trace_bytes, re.M))
            result.update(syscalls=dict(sorted(counts.items())), trace_sha256=hashlib.sha256(trace_bytes).hexdigest())
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(trace, out / (case['id'] + '.strace'))
            observations = all(counts[key] >= minimum for key, minimum in case.get('syscall_minimums', {}).items())
            matches = all(re.search(pattern, p.stdout, re.M) for pattern in case['expect'])
            matches = matches and all(re.search(pattern, p.stderr, re.M) for pattern in case.get('stderr_expect', ()))
            unexpected = any(re.search(pattern, p.stdout, re.M) for pattern in case.get('reject', ()))
            unexpected = unexpected or any(re.search(pattern, p.stderr, re.M) for pattern in case.get('stderr_reject', ()))
            result['status'] = 'verified' if p.returncode == 0 and matches and not unexpected and counts and observations and output_artifacts else 'failed'
    except Exception as exc:
        result['error'] = str(exc)
    result['recorded_at_unix'] = time.time()
    atomic_json(result_path, result)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/polyglot-farm'))
    parser.add_argument('--cache', type=Path, default=Path('runs/polyglot-farm-cache'))
    parser.add_argument('--case', action='append', help='case ID; may be repeated')
    parser.add_argument('--jobs', type=int, default=3, help='maximum concurrent isolated CPU jobs')
    parser.add_argument('--tool-dir', type=Path, action='append', default=[],
                        help='read-only toolchain directory with commands at its root or in bin/')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    tool_mounts = [path.absolute() for path in args.tool_dir]
    chosen = [c for c in CASES if not args.case or c['id'] in args.case]
    if args.case and set(args.case) != {c['id'] for c in chosen}:
        parser.error('unknown case ID')
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(execute, case, args.cache.resolve(), args.out.resolve(), tool_mounts)
                   for case in chosen]
        for future in as_completed(futures):
            result = future.result()
            print(result['id'], result['status'], result.get('error', ''), flush=True)
        results = [future.result() for future in futures]
    manifest = {'purpose': 'upstream verification, not a training split', 'results': [{k: v for k, v in r.items() if k not in ('stdout', 'stderr')} for r in results]}
    atomic_json(args.out / 'manifest.json', manifest)
    return int(any(r['status'] != 'verified' for r in results))

if __name__ == '__main__':
    raise SystemExit(main())
