"""Pinned native command pairs and fixtures drawn from upstream regression tests."""
from __future__ import annotations

import ast
import base64
import os
from pathlib import Path
import subprocess
import tempfile

from tinker_multimodal import transform_cli, transform_script

from collect import canonical, final_world, observed_answer, sha

PYTHON = Path('/usr/bin/python3')
DOCFORMATTER_PYTHON = Path('/nix/store/wfbjq35kxs6x83c3ncpfxdyl5gbhdx4h-python3-3.12.6/bin/python3.12')
CLICK = Path('/usr/lib/python3/dist-packages/click')
CLICK_UPSTREAM = {'repo': 'https://github.com/pallets/click',
                  'revision': '934813e4d421071a1b3db3973c02fe2721359a6e', 'license': 'BSD-3-Clause'}
PROJECTS = {
    'python-dotenv': {
        'repo': 'https://github.com/theskumar/python-dotenv', 'license': 'BSD-3-Clause', 'split': 'train',
        'fix': 'f7b18d9c72d1abcc2ad4023424b84f5bee30d266', 'parent': '751f8c148222e58aa173c83c4e5e6cfccb2cc124',
        'tree': 'src/dotenv', 'root': 'src', 'module': 'dotenv', 'test': 'tests/test_main.py', 'issue': 661,
    },
    'docformatter': {
        'repo': 'https://github.com/PyCQA/docformatter', 'license': 'MIT', 'split': 'heldout',
        'fix': '671c85f71643304dfeb7ae79c264c4f01c226181', 'parent': 'f7b366a1be12de02b4c0a58362c818f4adf56582',
        'tree': 'docformatter.py', 'root': '', 'module': 'docformatter', 'test': 'test_docformatter.py', 'issue': 74,
    },
    'pyjson5': {
        'repo': 'https://github.com/dpranke/pyjson5', 'license': 'Apache-2.0', 'split': 'heldout',
        'fix': 'b2429e618bacb6fc7886244c89ae1066ec5f0437', 'parent': '91a6daedae552a1c150622b73ff63e84aaa5c927',
        'tree': 'json5', 'root': '', 'module': 'json5', 'test': 'tests/tool_test.py', 'issue': 162,
    },
}
UNTOKENIZE = {'repo': 'https://github.com/myint/untokenize', 'revision': '2d7bcd60abd61e0b6a5c20bf42031b1bd51c3fcb',
              'license': 'MIT'}


def git(checkout, *args):
    return subprocess.check_output(['git', '-C', str(checkout), *args])


def checked_repository(root, name, repo, revision):
    checkout = root / name
    if not checkout.exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', repo, checkout], check=True)
    if git(checkout, 'config', '--get', 'remote.origin.url').decode().strip() != repo:
        raise ValueError(f'{name}: unexpected upstream origin')
    if git(checkout, 'rev-parse', revision).decode().strip() != revision:
        raise ValueError(f'{name}: upstream commit mismatch')
    return checkout


def show(checkout, revision, path):
    return git(checkout, 'show', f'{revision}:{path}').decode()


def tests_named(module, prefix):
    return [function for function in ast.walk(module)
            if isinstance(function, ast.FunctionDef) and function.name.startswith(prefix)]


def named(module, name):
    return next(function for function in tests_named(module, name) if function.name == name)


def calls(function, name):
    return [node for node in ast.walk(function) if isinstance(node, ast.Call) and
            (getattr(node.func, 'id', '') == name or getattr(node.func, 'attr', '') == name)]


def case(name, argv, *, stdin='', files=None, expected=None, diff=None):
    return {'name': name, 'argv': argv, 'stdin': base64.b64encode(stdin.encode()).decode(),
            'files': {path: base64.b64encode(body.encode()).decode() for path, body in (files or {}).items()},
            'expected_fields': expected or {}, 'expected_pair_difference': diff}


def cases_for(name, test_source):
    module = ast.parse(test_source)
    if name == 'python-dotenv':
        fn = named(module, 'test_set_key')
        cases = ast.literal_eval(fn.decorator_list[0].args[1])
        indices = (10, len(cases) - 3, len(cases) - 2, len(cases) - 1)
        return [case(f'test_set_key-{i}', ['-f', '.env', 'set', key, value], files={'.env': before},
                     expected={'exit': 0, 'file': ['.env', after]}, diff=['world'] if '\\' in value else [])
                for i in indices for before, key, value, _, after in [cases[i]]]
    if name == 'docformatter':
        result = []
        for test, diff in [('test_end_to_end_with_no_wrapping_2', ['world']),
                           ('test_end_to_end_no_wrapping_period', ['world']),
                           ('test_end_to_end_with_wrapping', [])]:
            fn = named(module, test)
            source = ast.literal_eval(calls(fn, 'temporary_file')[0].args[0])
            argv = [ast.literal_eval(arg) for arg in calls(fn, 'run_docformatter')[0].args[0].elts
                    if isinstance(arg, ast.Constant)]
            body = source
            # The original CLI test asserts a unified diff. Translate it to the resulting byte fixture.
            if test != 'test_end_to_end_with_no_wrapping_2':
                patch = ast.literal_eval(calls(fn, 'assertEqual')[0].args[0]).splitlines(keepends=True)
                body = ''.join(line[1:] for line in patch[1:] if line.startswith((' ', '+')))
            result.append(case(test, ['--in-place', *argv, 'fixture.py'], files={'fixture.py': source},
                               expected={'exit': 0, 'file': ['fixture.py', body]}, diff=diff))
        return result
    result = []
    for test in ('test_invalid_input', 'test_as_json'):
        for index, call in enumerate(calls(named(module, test), 'check')):
            args = ast.literal_eval(call.args[0])
            kw = {key.arg: ast.literal_eval(key.value) for key in call.keywords}
            diff = ['exception', 'stderr'] if test == 'test_invalid_input' else []
            result.append(case(f'{test}-{index}', args, stdin=kw.get('stdin', ''),
                               expected={'exit': kw.get('returncode', 0), 'stdout': kw['out'],
                                         'stderr': kw.get('err', '')}, diff=diff))
    return result


def notice(checkout, ref, out):
    raw = show(checkout, ref['revision'], 'LICENSE').encode()
    digest = sha(raw)
    path = f'notices/{digest}'
    (out / path).write_bytes(raw)
    return {**ref, 'path': 'LICENSE', 'sha256': digest, 'runs_copy': f'faulty-apply-curriculum/{path}'}


def environment(project):
    imports = '/target/' + project['root']
    if project['module'] == 'dotenv':
        imports += ':/deps'
    env = {'PYTHONPATH': imports, 'PYTHONUTF8': '1'}
    if project['module'] == 'docformatter':
        env['PYTHONWARNINGS'] = 'ignore::DeprecationWarning'
    return env


def execute(project, checkout, revision, cases, dependency):
    if dependency:
        paths = subprocess.check_output(['nix-store', '-qR', DOCFORMATTER_PYTHON.parents[1]], text=True).splitlines()
        mounts = tuple(arg for path in paths for arg in ('--ro-bind', path, path))
        argv = (str(DOCFORMATTER_PYTHON), '-BS')
    else:
        mounts, argv = transform_script.runtime('python')
    sources = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        paths = git(checkout, 'ls-tree', '-r', '--name-only', revision, '--', project['tree']).decode().splitlines()
        for path in paths:
            if path.endswith(('.py', '.g')):
                sources[path] = show(checkout, revision, path)
        if dependency:
            sources['untokenize.py'] = dependency
        for path, body in sources.items():
            output = root / path
            output.parent.mkdir(exist_ok=True, parents=True)
            output.write_text(body)
        mounts += ('--ro-bind', work, '/target')
        if project['module'] == 'dotenv':
            mounts += ('--ro-bind', str(CLICK), '/deps/click')
        program = transform_script.ScriptTarget(mounts, (*argv, '-m', project['module']), root)
        results = []
        for fixture in cases:
            native = {k: v for k, v in fixture.items() if k in {'argv', 'stdin', 'files'}}
            native['env'] = environment(project)
            samples = []
            for _ in range(2):
                actual = []
                raw, _ = transform_cli.observe(native, program, world_observer=lambda world: actual.append(final_world(world)))
                result = observed_answer(raw, actual[0], 'python')
                if result['exit'] and result['stderr'].startswith('Traceback (most recent call last):\n'):
                    result['exception'] = result['stderr'].rstrip().splitlines()[-1].split(':', 1)[0]
                samples.append(result)
            if samples[0] != samples[1]:
                raise ValueError(f"{project['module']}/{fixture['name']}: observations changed between fresh executions")
            results.append(samples[0])
    return sources, results


def collect_projects(upstreams, out, names):
    (out / 'notices').mkdir(parents=True, exist_ok=True)
    dependency_checkout = checked_repository(upstreams, 'untokenize', UNTOKENIZE['repo'], UNTOKENIZE['revision'])
    dependency = show(dependency_checkout, UNTOKENIZE['revision'], 'untokenize.py')
    for name in names:
        project = PROJECTS[name]
        binary = DOCFORMATTER_PYTHON if name == 'docformatter' else PYTHON
        runtime = {'version': subprocess.check_output([binary, '--version'], text=True).strip(),
                   'sha256': sha(binary.read_bytes())}
        if name == 'python-dotenv':
            revision = CLICK_UPSTREAM['revision']
            click = checked_repository(upstreams, 'click', CLICK_UPSTREAM['repo'], revision)
            if git(click, 'rev-parse', '8.1.8^{commit}').decode().strip() != revision:
                raise ValueError('Click 8.1.8 tag differs from the pinned upstream commit')
            paths = git(click, 'ls-tree', '-r', '--name-only', revision, '--', 'src/click').decode().splitlines()
            expected = {path.removeprefix('src/click/'): sha(git(click, 'show', f'{revision}:{path}'))
                        for path in paths if path.endswith('.py')}
            installed = {path.relative_to(CLICK).as_posix(): sha(path.read_bytes()) for path in CLICK.rglob('*.py')}
            if not installed or installed != expected:
                raise ValueError('installed Click modules differ from pinned upstream Python sources')
            package = subprocess.check_output(['dpkg-query', '-W', '-f=${Version}', 'python3-click'], text=True).strip()
            runtime['click'] = {**CLICK_UPSTREAM, 'tag': '8.1.8', 'distribution_version': package,
                                'matched_python_modules': len(installed),
                                'python_module_sha256': sha(canonical(installed).encode())}
        checkout = checked_repository(upstreams, name, project['repo'], project['fix'])
        if git(checkout, 'rev-parse', f"{project['fix']}^").decode().strip() != project['parent']:
            raise ValueError(f'{name}: expected the direct parent of the fix')
        test_source = show(checkout, project['fix'], project['test'])
        cases = cases_for(name, test_source)
        provenance = {}
        observations = {}
        notices = []
        old_umask = os.umask(0o002)
        try:
            for role, revision in (('faulty', project['parent']), ('corrected', project['fix'])):
                ref = {'repo': project['repo'], 'license': project['license'], 'revision': revision}
                provenance[role] = [ref]
                notices.append(notice(checkout, ref, out))
                dependency_source = None
                if name == 'docformatter':
                    dependency_source = dependency
                    provenance[role].append(UNTOKENIZE)
                if name == 'python-dotenv':
                    provenance[role].append(CLICK_UPSTREAM)
                observations[role] = execute(project, checkout, revision, cases, dependency_source)
        finally:
            os.umask(old_umask)
        if name == 'docformatter':
            notices.append(notice(dependency_checkout, UNTOKENIZE, out))
        if name == 'python-dotenv':
            click_license = Path('/usr/share/doc/python3-click/copyright').read_bytes()
            digest = sha(click_license)
            path = f'notices/{digest}'
            (out / path).write_bytes(click_license)
            notices.append({**CLICK_UPSTREAM, 'path': 'debian/copyright', 'sha256': digest, 'runs_copy': f'faulty-apply-curriculum/{path}'})
        for i, fixture in enumerate(cases):
            faulty, corrected = (observations[role][1][i] for role in ('faulty', 'corrected'))
            for key, expected in fixture['expected_fields'].items():
                value = corrected[key] if key != 'file' else corrected['world'][expected[0]]['content']
                wanted = expected if key != 'file' else expected[1]
                if value != wanted:
                    raise ValueError(f"{name}/{fixture['name']}: upstream expectation for {key} differs: {value!r} != {wanted!r}")
            if sorted(key for key in faulty if faulty[key] != corrected[key]) != fixture['expected_pair_difference']:
                raise ValueError(f"{name}/{fixture['name']}: unexpected pair difference: {faulty!r} != {corrected!r}")
        yield name, project, cases, provenance, observations, {
            'runtime': runtime, 'notices': notices, 'fixture_blob_sha256': sha(test_source.encode())}
