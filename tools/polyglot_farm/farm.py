#!/usr/bin/env python3
"""Run pinned upstream OSS suites; each completed case is saved independently."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / 'cases.json').read_text())

def run_command(args, cwd, timeout):
    return subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=timeout, check=False)

def execute(case, cache, out):
    case_hash = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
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
        for binary in ['git', case['command'][0]]:
            if not shutil.which(binary):
                raise RuntimeError('missing executable: ' + binary)
        cache.mkdir(parents=True, exist_ok=True)
        repo = cache / (case['id'] + '.git')
        if not repo.exists():
            p = run_command(['git', 'clone', '--bare', '--filter=blob:none', case['source'], str(repo)], cache, 180)
            if p.returncode:
                shutil.rmtree(repo, ignore_errors=True)
                raise RuntimeError('clone failed: ' + p.stderr[-2000:])
        p = run_command(['git', '-C', str(repo), 'cat-file', '-e', case['revision'] + '^{commit}'], cache, 30)
        if p.returncode:
            p = run_command(['git', '-C', str(repo), 'fetch', 'origin', case['revision']], cache, 180)
            if p.returncode:
                raise RuntimeError('fetch failed: ' + p.stderr[-2000:])
        with tempfile.TemporaryDirectory(prefix='polyglot-farm-') as tmp:
            tmp = Path(tmp)
            archive = tmp / 'source.tar'
            with archive.open('wb') as f:
                subprocess.run(['git', '-C', str(repo), 'archive', case['revision']], stdout=f, check=True, timeout=60)
            with tarfile.open(archive) as tar:
                tar.extractall(tmp / 'source', filter='data')
            source = tmp / 'source'
            if not (source / case['license_path']).is_file():
                raise RuntimeError('license file missing')
            p = run_command(case['command'], source / case.get('cwd', '.'), case.get('timeout', 120))
            result.update(exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr)
            result['status'] = 'verified' if p.returncode == 0 and all(re.search(pattern, p.stdout, re.M) for pattern in case['expect']) else 'failed'
    except Exception as exc:
        result['error'] = str(exc)
    result['recorded_at_unix'] = time.time()
    out.mkdir(parents=True, exist_ok=True)
    tmp_path = result_path.with_suffix('.tmp')
    tmp_path.write_text(json.dumps(result, indent=2) + '\n')
    os.replace(tmp_path, result_path)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/polyglot-farm'))
    parser.add_argument('--cache', type=Path, default=Path('runs/polyglot-farm-cache'))
    parser.add_argument('--case', action='append', help='case ID; may be repeated')
    args = parser.parse_args()
    chosen = [c for c in CASES if not args.case or c['id'] in args.case]
    if args.case and set(args.case) != {c['id'] for c in chosen}:
        parser.error('unknown case ID')
    results = [execute(c, args.cache.resolve(), args.out.resolve()) for c in chosen]
    manifest = {'purpose': 'upstream verification, not a training split', 'results': [{k: v for k, v in r.items() if k not in ('stdout', 'stderr')} for r in results]}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'manifest.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(temp, path)
    for r in results:
        print(r['id'], r['status'], r.get('error', ''))
    return int(any(r['status'] != 'verified' for r in results))

if __name__ == '__main__':
    raise SystemExit(main())
