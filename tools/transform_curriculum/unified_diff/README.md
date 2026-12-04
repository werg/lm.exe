# Stateful unified-diff port references

Three independent upstream patch implementations are exercised through a common filesystem CLI contract. The Python target uses patch-ng, the Go target uses go-gitdiff, and the JavaScript target uses the published jsdiff 5.2.0 CommonJS closure. The adapters accept an ordered list of patch filenames and apply ordinary text edits to existing paths. Go is built offline using the course's module-free build environment. The patch library inside each target is the pinned upstream implementation. [Python](https://github.com/conan-io/python-patch-ng/tree/1931f8c0f50d1cfa772b2496b5cf6a1ea17342df) · [Go](https://github.com/bluekeyes/go-gitdiff/tree/703f876c1784f15ce871acd16a5de80b660baf4f) · [JavaScript](https://github.com/kpdecker/jsdiff/tree/370a9df73e12f3f4f4f6f001ac19617c4f9c1052)

| Native world | Ordered upstream patches | Paths edited | Learner visibility |
| --- | ---: | --- | --- |
| Slugify public | 1 | `index.js`, `test.js` | Public verification |
| Slugify successive fixes | 4 | `index.js`, `test.js` | Concealed |
| Click Python-version cleanups | 2 | `src/click/core.py`, `tests/test_options.py` | Concealed |

Git constructs each input patch from consecutive pinned commits and independently applies the patch sequence. The final filesystem also matches the exact blobs from the final commit, including the unchanged notice and patch inputs. Each implementation reproduced the independent result in a fresh sandbox. Reversing the four-patch Slugify sequence and presenting the other real file in place of its first target were rejected by all three implementations. The verified profile covers existing regular UTF-8 files with ordinary context matching. The cohort measures final filesystem changes, exit status, and both output streams. [Slugify public commit](https://github.com/sindresorhus/slugify/commit/340c068eef427d3c85e4da2d4f740ba19d79f97e) · [Click final commit](https://github.com/pallets/click/commit/08b803cf32ceb2ae6a772c62d5da42757a897d44) · [Native and course receipt](evidence/observed.json)

The six directed tasks cover all ordered pairs of the three implementations. Verification installed the independent upstream target through the normal repository edit tool, ran the visible native world, and submitted the complete resulting artifact to verify both concealed worlds. All 18 directed observations passed. The six records are deterministic reference-qualified interactive tasks. No model calls were used.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/unified_diff/collect.py
```

[Training export, exact cases, and runnable artifact store](evidence/train-release.tar.xz) · [Upstream notices](evidence/notices)
