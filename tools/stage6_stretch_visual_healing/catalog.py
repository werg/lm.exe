"""Curated zero-overlap real-OSS catalogs for Stage 6.5 Stretch Phase 2.

Every candidate is dynamically filtered against ALL 54+ external pools
(stage6-unified-clean, stage6-stretch-polyglot-paradigm, wave48*, wave52*,
wave54*, wave55*, stage5-*, specialist-inputs.json, eval-stage5-operators.py,
real-polyglot-bench-v2) so zero-overlap is guaranteed before cloning a single repo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .common import OUT_DIR, load_excluded_repos, normalize_repo_canon


@dataclass(frozen=True)
class RepoCandidate:
    slug: str
    language: str  # javascript | typescript | python | go | c | cpp | ruby | php
    domain: str    # web_svg_ui | 3d_geom_dsp | crash_healing
    max_tasks: int = 2
    min_files: int = 12


# Track S3-B: Multi-file OSS Web / SVG / CSS / HTML / DOM / Color / Chart repos (>=10 files)
S3_WEB_SVG_CANDIDATES: list[RepoCandidate] = [
    # Go (zero-dep / fast go test)
    RepoCandidate("tdewolff/minify", "go", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("tdewolff/canvas", "go", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("lucasb-eyer/go-colorful", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("andybalholm/cascadia", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("PuerkitoBio/goquery", "go", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("fogleman/gg", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("aymerick/douceur", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("ajstarks/svgo", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("russross/blackfriday", "go", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("microcosm-cc/bluemonday", "go", "web_svg_ui", max_tasks=2, min_files=12),
    # JS / TS (Node built-in / zero-dep ESM / CJS)
    RepoCandidate("d3/d3-shape", "javascript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("d3/d3-scale", "javascript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("d3/d3-hierarchy", "javascript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("d3/d3-format", "javascript", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("d3/d3-time", "javascript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("d3/d3-interpolate", "javascript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("d3/d3-contour", "javascript", "web_svg_ui", max_tasks=2, min_files=10),
    RepoCandidate("d3/d3-chord", "javascript", "web_svg_ui", max_tasks=2, min_files=10),
    RepoCandidate("d3/d3-geo", "javascript", "web_svg_ui", max_tasks=2, min_files=20),
    RepoCandidate("d3/d3-array", "javascript", "web_svg_ui", max_tasks=2, min_files=20),
    RepoCandidate("Evercoder/culori", "javascript", "web_svg_ui", max_tasks=2, min_files=20),
    RepoCandidate("omgovich/colord", "typescript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("bgrins/TinyColor", "javascript", "web_svg_ui", max_tasks=2, min_files=10),
    RepoCandidate("preactjs/preact", "javascript", "web_svg_ui", max_tasks=2, min_files=20),
    RepoCandidate("MithrilJS/mithril.js", "javascript", "web_svg_ui", max_tasks=2, min_files=20),
    RepoCandidate("vanjs-org/van", "javascript", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("fb55/css-what", "typescript", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("fb55/domutils", "typescript", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("fb55/htmlparser2", "typescript", "web_svg_ui", max_tasks=2, min_files=15),
    # Python (pytest/unittest)
    RepoCandidate("Kozea/tinycss2", "python", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("scrapy/cssselect", "python", "web_svg_ui", max_tasks=2, min_files=12),
    RepoCandidate("mathandy/svgpathtools", "python", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("cduck/drawsvg", "python", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("miyuchina/mistletoe", "python", "web_svg_ui", max_tasks=2, min_files=15),
    RepoCandidate("mozilla/bleach", "python", "web_svg_ui", max_tasks=2, min_files=20),
]

# Track S3-C: Multi-file OSS 3D / CAD / Geometry / Shader / DSP repos (>=10 files)
S3_3D_GEOM_DSP_CANDIDATES: list[RepoCandidate] = [
    # Go (3D, geometry, CAD, raytracing, audio DSP, image processing)
    RepoCandidate("go-gl/mathgl", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("paulmach/orb", "go", "3d_geom_dsp", max_tasks=2, min_files=20),
    RepoCandidate("twpayne/go-geom", "go", "3d_geom_dsp", max_tasks=2, min_files=20),
    RepoCandidate("peterstace/simplefeatures", "go", "3d_geom_dsp", max_tasks=2, min_files=20),
    RepoCandidate("tidwall/rtree", "go", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("tidwall/geojson", "go", "3d_geom_dsp", max_tasks=2, min_files=12),
    RepoCandidate("fogleman/ln", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("fogleman/fauxgl", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("fogleman/sdf", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("go-audio/wav", "go", "3d_geom_dsp", max_tasks=2, min_files=10),
    RepoCandidate("go-audio/audio", "go", "3d_geom_dsp", max_tasks=2, min_files=10),
    RepoCandidate("go-audio/midi", "go", "3d_geom_dsp", max_tasks=2, min_files=12),
    RepoCandidate("mjibson/go-dsp", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("disintegration/imaging", "go", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("anthonynsimon/bild", "go", "3d_geom_dsp", max_tasks=2, min_files=20),
    # JS / TS (3D math, geometry, spatial index, audio/music theory, FFT)
    RepoCandidate("toji/gl-matrix", "javascript", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("mapbox/delaunator", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("mapbox/polylabel", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("mapbox/geojson-vt", "javascript", "3d_geom_dsp", max_tasks=2, min_files=12),
    RepoCandidate("mapbox/rbush", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("mapbox/cheap-ruler", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("mourner/flatbush", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("mourner/robust-predicates", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("velipso/polybooljs", "javascript", "3d_geom_dsp", max_tasks=2, min_files=12),
    RepoCandidate("w8r/martinez", "javascript", "3d_geom_dsp", max_tasks=2, min_files=12),
    RepoCandidate("indutny/fft.js", "javascript", "3d_geom_dsp", max_tasks=2, min_files=8),
    RepoCandidate("tonaljs/tonal", "typescript", "3d_geom_dsp", max_tasks=2, min_files=20),
    RepoCandidate("101arrowz/fflate", "typescript", "3d_geom_dsp", max_tasks=2, min_files=12),
    # Python (3D/CAD/geometry/mesh/audio)
    RepoCandidate("wolph/numpy-stl", "python", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("mozman/ezdxf", "python", "3d_geom_dsp", max_tasks=2, min_files=30),
    RepoCandidate("jiaaro/pydub", "python", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("pywavefront/PyWavefront", "python", "3d_geom_dsp", max_tasks=2, min_files=15),
    # C / C++
    RepoCandidate("syoyo/tinyobjloader", "cpp", "3d_geom_dsp", max_tasks=2, min_files=15),
    RepoCandidate("mapbox/earcut.hpp", "cpp", "3d_geom_dsp", max_tasks=2, min_files=15),
]

# Track S4-A: Large multi-file OSS (>=20 files) crash/corrupt-state/resilience git bugfixes
S4_CRASH_HEALING_CANDIDATES: list[RepoCandidate] = [
    # Go (DB/WAL/storage/archives/parsers/config — >=20 files)
    RepoCandidate("etcd-io/bbolt", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("tidwall/buntdb", "go", "crash_healing", max_tasks=2, min_files=10),
    RepoCandidate("tidwall/gjson", "go", "crash_healing", max_tasks=2, min_files=10),
    RepoCandidate("tidwall/sjson", "go", "crash_healing", max_tasks=2, min_files=8),
    RepoCandidate("klauspost/compress", "go", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("go-ini/ini", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("spf13/afero", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("spf13/cobra", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("hashicorp/hcl", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("hashicorp/go-version", "go", "crash_healing", max_tasks=2, min_files=10),
    RepoCandidate("hashicorp/golang-lru", "go", "crash_healing", max_tasks=2, min_files=12),
    RepoCandidate("valyala/fastjson", "go", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("magiconair/properties", "go", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("google/renameio", "go", "crash_healing", max_tasks=2, min_files=10),
    RepoCandidate("nutsdb/nutsdb", "go", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("rosedblabs/rosedb", "go", "crash_healing", max_tasks=2, min_files=20),
    # Python (DB/SQLite/cache/locks/archives/config/parsers — >=20 files)
    RepoCandidate("coleifer/peewee", "python", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("coleifer/huey", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("grantjenks/python-diskcache", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("tox-dev/filelock", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("omnilib/aiosqlite", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("simonw/sqlite-migrate", "python", "crash_healing", max_tasks=2, min_files=12),
    RepoCandidate("simonw/sqlite-transform", "python", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("jaraco/zipp", "python", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("agronholm/cbor2", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("DiffSK/configobj", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("tiran/defusedxml", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("martinblech/xmltodict", "python", "crash_healing", max_tasks=2, min_files=12),
    RepoCandidate("pyparsing/pyparsing", "python", "crash_healing", max_tasks=2, min_files=30),
    # C (parsers/archives/HTTP — >=20 files)
    RepoCandidate("akheron/jansson", "c", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("cktan/tomlc99", "c", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("nodejs/llhttp", "c", "crash_healing", max_tasks=2, min_files=20),
    # JS / TS (tar/zip/locks/fs/yaml/config/routing — >=20 files)
    RepoCandidate("isaacs/node-tar", "javascript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("isaacs/node-lru-cache", "typescript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("isaacs/minimatch", "typescript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("npm/write-file-atomic", "javascript", "crash_healing", max_tasks=2, min_files=12),
    RepoCandidate("jprichardson/node-fs-extra", "javascript", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("nodeca/js-yaml", "javascript", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("cthackers/adm-zip", "javascript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("thejoshwolfe/yauzl", "javascript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("yargs/yargs-parser", "javascript", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("fastify/find-my-way", "javascript", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("pillarjs/path-to-regexp", "typescript", "crash_healing", max_tasks=2, min_files=15),
    # Ruby (stdlib storage/archives/parsing — >=20 files)
    RepoCandidate("ruby/pstore", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/uri", "ruby", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("ruby/ipaddr", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/strscan", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/pathname", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/tempfile", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/time", "ruby", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("ruby/date", "ruby", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("rubyzip/rubyzip", "ruby", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("halostatue/minitar", "ruby", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("jeremyevans/sequel", "ruby", "crash_healing", max_tasks=2, min_files=40),
    # PHP (config/yaml/lock/archive/csv/http — >=20 files)
    RepoCandidate("symfony/yaml", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/lock", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/config", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("symfony/options-resolver", "php", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("symfony/dotenv", "php", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("symfony/finder", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/css-selector", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/dom-crawler", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/uid", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/routing", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("league/csv", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("league/uri", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("splitbrain/php-archive", "php", "crash_healing", max_tasks=2, min_files=15),
    RepoCandidate("symfony/mime", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/http-foundation", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("symfony/expression-language", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/property-access", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/serializer", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("symfony/var-exporter", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("symfony/string", "php", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("Seldaek/monolog", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("ramsey/uuid", "php", "crash_healing", max_tasks=2, min_files=30),
    RepoCandidate("python-attrs/attrs", "python", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("more-itertools/more-itertools", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("simplejson/simplejson", "python", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("dateutil/dateutil", "python", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("Ousret/charset_normalizer", "python", "crash_healing", max_tasks=2, min_files=20),
    RepoCandidate("encode/httpx", "python", "crash_healing", max_tasks=2, min_files=25),
    RepoCandidate("guzzle/psr7", "php", "crash_healing", max_tasks=2, min_files=25),
]


def filter_fresh_candidates(
    candidates: list[RepoCandidate],
    *,
    excluded: set[str] | None = None,
    out_dir: Path = OUT_DIR,
) -> list[RepoCandidate]:
    excl = excluded if excluded is not None else load_excluded_repos(own_out_dir=out_dir)
    seen: set[str] = set()
    fresh: list[RepoCandidate] = []
    for c in candidates:
        canon = normalize_repo_canon(c.slug)
        if canon in excl or canon in seen:
            continue
        seen.add(canon)
        fresh.append(c)
    return fresh
