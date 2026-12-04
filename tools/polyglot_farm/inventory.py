#!/usr/bin/env python3
"""Build a deduplicated lead list from pinned Nixpkgs package metadata."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import subprocess
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
REVISION = '478c8314389ef60a6286b825d8ab363ab62f73bd'
NIXPKGS = 'tarball+https://releases.nixos.org/nixpkgs/nixpkgs-27.05pre1133810.478c8314389e/nixexprs.tar.zst?narHash=sha256-Nk%2BeBvdls%2ByiU9jMbA5oNgWcqnMhd3heBx%2Be1hha4UI%3D'


def upstream_key(homepage):
    parsed = urlparse(homepage)
    parts = parsed.path.strip('/').split('/')
    if parsed.hostname in {'github.com', 'codeberg.org'} and len(parts) >= 2:
        path = '/'.join(parts[:2]).removesuffix('.git')
    else:
        path = parsed.path.rstrip('/')
    return ((parsed.hostname or '') + '/' + path.lstrip('/')).lower()


def leads(groups, limit):
    seen = set()
    rows = []
    for batch in itertools.zip_longest(*groups.values()):
        for row in batch:
            if row is None:
                continue
            key = upstream_key(row['homepage'])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            if len(rows) == limit:
                return rows
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nixpkgs', help='local path to the recorded Nixpkgs snapshot')
    parser.add_argument('--limit', type=int, default=400)
    parser.add_argument('--out', type=Path, default=ROOT / 'inventory.json')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    if args.nixpkgs:
        snapshot = Path(args.nixpkgs).resolve()
        if (snapshot / '.git-revision').read_text().strip() != REVISION:
            parser.error('--nixpkgs must point to the recorded Nixpkgs snapshot')
    expression = (
        f'import {ROOT / "inventory.nix"} {{ nixpkgs = '
        + (f'builtins.toPath {json.dumps(str(Path(args.nixpkgs).resolve()))}' if args.nixpkgs else
           f'(builtins.getFlake {json.dumps(NIXPKGS)}).outPath')
        + '; }'
    )
    command = ['nix', '--extra-experimental-features', 'nix-command flakes', 'eval',
               '--impure', '--json', '--expr', expression]
    rows = leads(json.loads(subprocess.check_output(command)), args.limit)
    for row in rows:
        location, line = row['position'].rsplit(':', 1)
        _, marker, suffix = location.partition('/pkgs/')
        if not marker:
            raise ValueError(f'Unexpected package metadata location: {location}')
        meta_path = f'pkgs/{suffix}'
        row['position'] = f'https://github.com/NixOS/nixpkgs/blob/{REVISION}/{meta_path}#L{line}'
    report = {'nixpkgs_revision': REVISION, 'status': 'package metadata leads pending source and native verification',
              'count': len(rows), 'ecosystems': dict(Counter(row['ecosystem'] for row in rows)), 'candidates': rows}
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'candidates'}))


if __name__ == '__main__':
    main()
