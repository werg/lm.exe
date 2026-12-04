# iniconfig to executable shared IR

The iniconfig 2.0.0 workload ports the three upstream runtime modules into ordinary
`lm.pseudo/1` instructions. The JSON boundary exposes package loading, source
line numbers, lookup with defaults, tokenization and comment detection. The port
covers the pinned version and UTF-8 input files. Python runs only the upstream
native oracle.

The builder extracts original cases from the pinned test suite and the published
`example.ini`. It independently opens real files, observes the final directory,
checks upstream assertions, and compares each complete semantic observation
across two native runs and the restored shared VM. It then publishes through the
ordinary dual-tree environment and checks the contents of the resulting artifact.
One encoder example and six Apply examples share that artifact. Eight upstream
case groups stay concealed from all reference prompts.

```sh
mkdir -p runs/stage17-native-non-js/upstream
git clone --depth 1 --branch v2.0.0 https://github.com/pytest-dev/iniconfig runs/stage17-native-non-js/upstream/iniconfig
.venv-tinker/bin/python tools/universal_ir/python_ini/course.py
```

The generated registry fragment and shards are in
`runs/stage17-native-non-js/release`. [Verification receipt](observed.json)
