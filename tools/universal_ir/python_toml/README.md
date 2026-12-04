# Tomli-W to executable shared IR

The two-module Tomli-W 1.0.0 artifact writes TOML from ordered string-key
mappings, strings, booleans, exactly representable integers and arrays.
A mapping uses a `$table` property with ordered key-value pairs so that
source order survives the JSON transport. The writer emits ordinary
`lm.pseudo/1` operations and uses the existing filesystem capability.

The builder runs pinned upstream tests to gather their original inputs
and check their assertions. The native oracle reruns each call group
in a fresh filesystem, and the shared VM must match its exact return values
and final filesystem. The real write test checks final UTF-8 bytes and
file mode. A replacement writer that returned the correct null value
without writing a file failed verification. Ten case groups stay concealed
from reference prompts. The verified boundary covers the selected JSON
data types. Python-specific date, decimal and arbitrary object inputs lie
outside that boundary.

```sh
mkdir -p runs/stage17-native-non-js/upstream
git clone --depth 1 --branch 1.0.0 https://github.com/hukkin/tomli-w runs/stage17-native-non-js/upstream/tomli-w
.venv-tinker/bin/python tools/universal_ir/python_toml/course_toml.py
```

The generated registry fragment and shards are in
`runs/stage17-native-non-js/tomli-w`. [Verification receipt](observed.json)
