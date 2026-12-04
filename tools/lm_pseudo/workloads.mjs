const numberInputs = [
  0, 1, 2, -3, 3.5, {$number: 'NaN'}, {$number: 'Infinity'}, {$number: '-Infinity'},
  Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER + 1, '3', ' 2 ', 'foo', '', null,
  {$undefined: true}, true, false, {}, [], [3],
];

const call = (method, ...args) => ({method, args});
const file = (path, text) => ({path, text});

export const workloads = [
  {
    id: 'is-odd', split: 'train', entry: 'is-odd',
    files: {'is-odd/index.js': 'is-odd/index.cjs', 'is-number/index.js': 'is-number/index.cjs'},
    cases: numberInputs.map((input, i) => ({id: `operand-${i}`, calls: [call(null, input)]})),
  },
  {
    id: 'jsonfile', split: 'train', entry: 'jsonfile',
    files: {'jsonfile/index.js': 'jsonfile/index.js', 'universalify/index.js': 'universalify/index.js'},
    cases: [
      {id: 'pretty-crlf', calls: [
        call('writeFileSync', 'config.json', {enabled: true, nested: {name: 'München'}}, {spaces: 2, EOL: '\r\n', mode: 416}),
        call('readFileSync', 'config.json', 'utf8'),
      ]},
      {id: 'callback-and-promise', calls: [
        call('writeFile', 'cache.json', {versions: [1, 2, 3]}, {spaces: 2}),
        {...call('readFile', 'cache.json'), callback: true},
        call('readFile', 'cache.json'),
      ]},
      {id: 'bom-and-null', files: [file('bom.json', '\ufeff{"hi":"💡"}'), file('null.json', 'null\n')], calls: [
        call('readFileSync', 'bom.json'), call('readFile', 'bom.json', 'utf8'),
        call('readFileSync', 'null.json'), call('readFile', 'null.json'),
      ]},
      {id: 'bad-and-missing', files: [file('bad.json', '{"hi":')], calls: [
        call('readFileSync', 'bad.json', {throws: false}), call('readFileSync', 'bad.json'),
        call('readFileSync', 'missing.json'), call('readFileSync', 'missing.json', {throws: false}),
        call('readFile', 'bad.json', {throws: false}), call('readFile', 'bad.json'),
        call('readFile', 'missing.json'),
      ]},
      {id: 'append-and-overwrite', files: [file('log.json', '')], calls: [
        call('writeFileSync', 'log.json', {warn: 1}, {flag: 'a'}),
        call('writeFileSync', 'log.json', {warn: 2}, {flag: 'a'}),
        call('readFileSync', 'log.json', {throws: false}),
        call('writeFileSync', 'log.json', {warn: 3}),
        call('readFileSync', 'log.json'),
      ]},
      {id: 'write-conflicts', dirs: ['cache'], files: [file('exists.json', '{"keep":true}\n')], calls: [
        call('writeFileSync', 'exists.json', {keep: false}, {flag: 'wx'}),
        call('writeFile', 'missing/data.json', {}),
        call('writeFileSync', 'cache', {bad: true}),
        call('readFileSync', 'exists.json'),
      ]},
    ],
  },
  {
    id: 'strip-json-comments', split: 'train', entry: 'strip-json-comments',
    files: {'strip-json-comments/index.js': 'strip-json-comments/index.js'},
    cases: [
      {id: 'comments-and-string-marker', calls: [
        call(null, '{ /* documentation */ "url": "https://example.test/a/*b*/", "key": 1 // trailing\n}'),
        call(null, '{ /* documentation */ "url": "https://example.test/a/*b*/", "key": 1 // trailing\n}', {whitespace: false}),
      ]},
      {id: 'line-ending-variants', calls: [call(null, '// title\r\n{"key":1}\r\n// end'), call(null, '// heading\n{"key":1}\n')]},
      {id: 'unterminated', calls: [call(null, '{"k":1} /* unmatched'), call(null, '{"k":1} // eof', {whitespace: false})]},
      {id: 'quotes', calls: [call(null, JSON.stringify(['a"//b', '\\"', '/* literal */'])), call(null, '')]},
    ],
  },
  {
    id: 'is-plain-object', split: 'train', entry: 'is-plain-object',
    files: {'is-plain-object/index.js': 'is-plain-object/index.js', 'isobject/index.js': 'isobject/index.js'},
    cases: [
      {id: 'objects-and-arrays', calls: [call(null, {}), call(null, {x: 1}), call(null, {items: [1]}), call(null, []), call(null, [1])]},
      {id: 'constructors-and-primitives', calls: [
        call(null, {constructor: 'Object'}), call(null, {constructor: null}), call(null, null),
        call(null, {$undefined: true}), call(null, 'text'), call(null, 5), call(null, false),
      ]},
    ],
  },
  {
    id: 'find-up', split: 'dev', entry: 'find-up',
    files: {
      'find-up/index.js': 'find-up/index.js',
      'path-exists/index.js': 'path-exists/index.js',
      'pinkie-promise/index.js': 'pinkie-promise/index.js',
    },
    cases: [
      {id: 'nearest-ancestor', dirs: ['repo/packages/api/deep'], files: [
        file('repo/package.json', '{"name":"repo"}\n'), file('repo/packages/api/package.json', '{"name":"api"}\n'),
      ], calls: [
        call('sync', 'package.json', {cwd: 'repo/packages/api/deep'}),
        call(null, 'package.json', {cwd: 'repo/packages/api/deep'}),
      ]},
      {id: 'miss-and-absolute', dirs: ['disjoint'], files: [file('marker.js', 'module.exports = 1\n')], calls: [
        call(null, 'never-exists', {cwd: 'disjoint'}), call('sync', 'never-exists', {cwd: 'disjoint'}),
        call('sync', '/tmp/world/marker.js', {cwd: 'disjoint'}), call(null, '/tmp/world/marker.js', {cwd: 'disjoint'}),
      ]},
      {id: 'deep-and-directory-marker', dirs: ['repo/src/current/deep', 'repo/.git'], files: [
        file('repo/.git/config', '[core]\nrepositoryformatversion = 0\n'),
      ], calls: [
        call('sync', '.git', {cwd: 'repo/src/current/deep'}),
        call(null, '.git/config', {cwd: 'repo/src/current/deep'}),
        call(null, '.git/does-not-exist', {cwd: 'repo/src/current/deep'}),
      ]},
    ],
  },
  {
    id: 'mkdirp', split: 'dev', entry: 'mkdirp',
    files: Object.fromEntries(['index.js', 'lib/find-made.js', 'lib/mkdirp-manual.js', 'lib/mkdirp-native.js', 'lib/opts-arg.js', 'lib/path-arg.js', 'lib/use-native.js'].map(path => [`mkdirp/${path}`, `mkdirp/${path}`])),
    cases: [
      {id: 'native-and-repeat', dirs: ['build'], calls: [call('sync', 'build/cache/assets', '750'), call('sync', 'build/cache/assets')]},
      {id: 'manual-and-normalize', dirs: ['build'], files: [file('build/keep.txt', 'ready')], calls: [
        call('manualSync', 'build/./cache/../exports/one', {mode: 448}), call('manualSync', 'build/exports'),
      ]},
      {id: 'legacy-dispatch', env: {__TESTING_MKDIRP_NODE_VERSION__: 'v10.11.0'}, calls: [
        call('sync', 'vendor/cache/store', '700'), call('sync', 'vendor/cache'),
      ]},
      {id: 'ordinary-file-blocks', files: [file('blocker', 'keep')], calls: [
        call('sync', 'blocker/nested'), call('manualSync', 'blocker'), call('nativeSync', 'blocker'),
      ]},
      {id: 'invalid-options-and-path', calls: [
        call('sync', 'bad', true), call('manualSync', 'bad\u0000path'), call('sync', 'valid', {mode: 488}),
      ]},
      {id: 'win-path-validation', env: {__TESTING_MKDIRP_PLATFORM__: 'win32'}, calls: [
        call('sync', 'bad:name'), call('nativeSync', 'good-name'),
      ]},
      {id: 'dispatch-with-native-functions', entry: 'mkdirp/lib/use-native.js', calls: [
        call('useNative', {mkdir: {$fs: 'mkdir'}}), call('useNativeSync', {mkdirSync: {$fs: 'mkdirSync'}}),
        call('useNative', {mkdir: {$fs: 'stat'}}), call('useNativeSync', {mkdirSync: {$fs: 'statSync'}}),
      ]},
      {id: 'dispatch-under-legacy-version', entry: 'mkdirp/lib/use-native.js',
        env: {__TESTING_MKDIRP_NODE_VERSION__: 'v10.11.0'}, calls: [
          call('useNative', {mkdir: {$fs: 'mkdir'}}), call('useNativeSync', {mkdirSync: {$fs: 'mkdirSync'}}),
        ]},
      {id: 'async-manual-and-native', dirs: ['release'], calls: [
        call('manual', 'release/manual/bin', '700'), call('native', 'release/native/bin', '750'),
        call(null, 'release/native/bin'), call(null, 'release/auto/bin', '700'),
      ]},
    ],
  },
];
