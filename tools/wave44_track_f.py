#!/usr/bin/env python3
"""Track 44F — Geospatial (Natural Earth / GDAL + Shapely/PyProj/Rasterio) & GStreamer 1.28 Live Pipelines.

Harvests:
  - Real Natural Earth vector GeoJSONs (`nvkelso/natural-earth-vector`, Public Domain) and real
    GDAL autotest GeoTIFF (`OSGeo/gdal/autotest/gcore/data/byte.tif`, MIT), exercising CRS
    reprojection, clipping, spatial joins, topology repair, and GeoTIFF rasterization/NoData masks —
    verified independently via `artifact_handles.inspect_artifact`.
  - Live GStreamer 1.28.2 (`gst-launch-1.0` + `/usr/bin/python3` `gi.repository.Gst`) pipelines
    grounded in upstream `GStreamer/gstreamer` check tests (`LGPL-2.1`), exercising pad caps
    negotiation, PAUSED->PLAYING->EOS bus lifecycle, valve gating, buffer PTS probes, and flushing
    accurate seeks — verified independently via `ffprobe` (`inspect_artifact(..., kind="media")`)
    and segment-timestamp readers.

Family-level holdout (strictly disjoint between train and eval):
  - Train (5 families, 18 rows):
      1. `geo_crs_reprojection_and_area` (4 rows)
      2. `geo_clipping_and_spatial_join` (3 rows)
      3. `geo_topology_validation_and_repair` (3 rows)
      4. `gst_caps_negotiation_and_muxing` (4 rows)
      5. `gst_bus_eos_pause_and_timestamps` (4 rows)
  - Eval (2 COMPLETELY HELD-OUT families, 5 rows):
      6. `geo_rasterize_geotiff_nodata` (3 rows)
      7. `gst_seek_flush_and_segment_trim` (2 rows)
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from tinker_multilang.artifact_handles import inspect_artifact
from wave44_common import (
    TRACK_44F,
    base_env,
    decode_bytes_gz_b64,
    encode_bytes_gz_b64,
    extract_json_block,
    fetch_url_bytes,
    format_json_gold,
    get_gold_text,
    make_base_row,
    venv_python,
)

VERIFIER_KIND_44F_GEO = "wave44f_geospatial_live"
VERIFIER_KIND_44F_GST = "wave44f_gstreamer_live"

NE_REPO = "nvkelso/natural-earth-vector"
NE_LICENSE = "Public-Domain"
GDAL_REPO = "OSGeo/gdal"
GDAL_LICENSE = "MIT"
GST_REPO = "GStreamer/gstreamer"
GST_LICENSE = "LGPL-2.1"

_SYSTEM_PROMPT_GEO = (
    "You are an expert geospatial systems engineer (Shapely, PyProj, Rasterio/GDAL, RFC 7946 GeoJSON, GeoTIFF).\n"
    "Given a real Natural Earth or GDAL fixture and geospatial workflow task, output a single ```json ... ``` object:\n"
    "  - `workflow_kind`: one of `crs_reproject_area`, `clip_spatial_join`, `topology_repair`, or `rasterize_geotiff`.\n"
    "  - `target_crs`: explicit EPSG CRS string (e.g. `EPSG:3035`, `EPSG:4326`).\n"
    "  - `expected_metrics`: dict of key quantitative checks (`geodesic_area_km2` / `projected_area_km2` / `feature_count` / "
    "`invalid_geometry_count` / `nodata_pixels` / `band1_valid_mean`).\n"
    "  - `python_code`: executable Python script accepting `sys.argv[1]` (input directory) and `sys.argv[2]` (output artifact path) "
    "that produces the output `.geojson` or `.tif` artifact and prints JSON summary metrics."
)

_SYSTEM_PROMPT_GST = (
    "You are an expert GStreamer 1.28 multimedia pipeline engineer (caps negotiation, bus EOS, pad probes, flushing seek, segment timestamps).\n"
    "Given an upstream GStreamer test reference and live media pipeline task, output a single ```json ... ``` object:\n"
    "  - `pipeline_kind`: one of `caps_mux`, `bus_pause_eos_probe`, or `seek_flush_trim`.\n"
    "  - `expected_media`: dict verified independently by `ffprobe` (`format_name`, `codecs`, `sample_rate`, `channels`, `width`, `height`, `duration_s`).\n"
    "  - `expected_telemetry`: dict of GStreamer bus/pad-probe telemetry (`saw_eos`, `min_buffer_count`, `seek_applied`, `segment_start_ns`, `segment_stop_ns`).\n"
    "  - `python_code`: executable `/usr/bin/python3` (`gi.repository.Gst` / `gst-launch-1.0`) script accepting `sys.argv[1]` (output media path) "
    "that runs the live pipeline cleanly to `Gst.State.NULL` and prints JSON telemetry."
)


def _git_head_sha(repo: str) -> str:
    out = subprocess.check_output(
        ["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"],
        env=base_env(),
        text=True,
        timeout=20,
    ).strip()
    return out.split()[0]


def _fetch_raw(repo: str, sha: str, subpath: str) -> bytes:
    return fetch_url_bytes(f"https://raw.githubusercontent.com/{repo}/{sha}/{subpath}", timeout=30)


def _filter_ne_country(countries_fc: dict[str, Any], names: list[str]) -> dict[str, Any]:
    want = {n.lower() for n in names}
    feats = [
        f
        for f in countries_fc.get("features", [])
        if str((f.get("properties") or {}).get("NAME") or (f.get("properties") or {}).get("ADMIN") or "").lower() in want
    ]
    return {"type": "FeatureCollection", "features": feats}


def _filter_ne_continent(countries_fc: dict[str, Any], continent: str) -> dict[str, Any]:
    feats = [
        f
        for f in countries_fc.get("features", [])
        if str((f.get("properties") or {}).get("CONTINENT") or "").lower() == continent.lower()
    ]
    return {"type": "FeatureCollection", "features": feats}


def _corrupt_ring_bowtie(country_fc: dict[str, Any]) -> dict[str, Any]:
    """Create a realistic self-intersecting bowtie defect from a real Natural Earth country's bounding region."""
    fc = copy.deepcopy(country_fc)
    feat = fc["features"][0]
    geom = feat["geometry"]
    # Pick outer ring from Polygon or first MultiPolygon part and inject a classic edge-crossing twist
    ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
    if len(ring) >= 6:
        # Swap two non-adjacent vertices to create a real self-intersection while keeping real Natural Earth coords
        ring[1], ring[3] = ring[3], ring[1]
    return fc


# ---------------------------------------------------------------------------
# Geospatial Task Scripts (all run against real Natural Earth / GDAL files)
# ---------------------------------------------------------------------------

def _geo_reproject_code(target_crs: str) -> str:
    return f"""import json, sys, pathlib
from pyproj import Geod, Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform

in_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
fc = json.loads((in_dir / "input.geojson").read_text(encoding="utf-8"))
geod = Geod(ellps="WGS84")
tr = Transformer.from_crs("EPSG:4326", "{target_crs}", always_xy=True)

proj_area_m2 = 0.0
geod_area_m2 = 0.0
out_feats = []
for f in fc["features"]:
    g = shape(f["geometry"])
    ga, _ = geod.geometry_area_perimeter(g)
    geod_area_m2 += abs(float(ga))
    gp = transform(tr.transform, g)
    proj_area_m2 += abs(float(gp.area))
    out_feats.append({{"type": "Feature", "properties": f.get("properties", {{}}), "geometry": mapping(g)}})

out_fc = {{"type": "FeatureCollection", "features": out_feats}}
out_path.write_text(json.dumps(out_fc), encoding="utf-8")
print(json.dumps({{
    "target_crs": "{target_crs}",
    "feature_count": len(out_feats),
    "geodesic_area_km2": round(geod_area_m2 / 1e6, 3),
    "projected_area_km2": round(proj_area_m2 / 1e6, 3),
    "invalid_geometry_count": sum(1 for f in out_feats if not shape(f["geometry"]).is_valid),
}}))
"""


def _geo_clip_join_code(mode: str) -> str:
    return f"""import json, sys, pathlib
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

in_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
boundary_fc = json.loads((in_dir / "boundary.geojson").read_text(encoding="utf-8"))
layer_fc = json.loads((in_dir / "layer.geojson").read_text(encoding="utf-8"))
poly = unary_union([shape(f["geometry"]) for f in boundary_fc["features"]])

out_feats = []
for f in layer_fc["features"]:
    g = shape(f["geometry"])
    if "{mode}" == "points_within":
        if poly.contains(g):
            out_feats.append({{"type": "Feature", "properties": f.get("properties", {{}}), "geometry": mapping(g)}})
    else:
        if poly.intersects(g):
            clipped = g.intersection(poly)
            if not clipped.is_empty:
                out_feats.append({{"type": "Feature", "properties": f.get("properties", {{}}), "geometry": mapping(clipped)}})

out_path.write_text(json.dumps({{"type": "FeatureCollection", "features": out_feats}}), encoding="utf-8")
print(json.dumps({{
    "target_crs": "EPSG:4326",
    "feature_count": len(out_feats),
    "invalid_geometry_count": sum(1 for f in out_feats if not shape(f["geometry"]).is_valid),
}}))
"""


_GEO_TOPO_REPAIR_CODE = """import json, sys, pathlib
from pyproj import Geod
from shapely.geometry import shape, mapping
from shapely.validation import explain_validity, make_valid

in_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
fc = json.loads((in_dir / "input.geojson").read_text(encoding="utf-8"))
geod = Geod(ellps="WGS84")

was_invalid = 0
out_feats = []
area_m2 = 0.0
for f in fc["features"]:
    g = shape(f["geometry"])
    if not g.is_valid:
        was_invalid += 1
        g = make_valid(g)
    ga, _ = geod.geometry_area_perimeter(g)
    area_m2 += abs(float(ga))
    out_feats.append({"type": "Feature", "properties": f.get("properties", {}), "geometry": mapping(g)})

out_path.write_text(json.dumps({"type": "FeatureCollection", "features": out_feats}), encoding="utf-8")
print(json.dumps({
    "target_crs": "EPSG:4326",
    "repaired_count": was_invalid,
    "feature_count": len(out_feats),
    "invalid_geometry_count": sum(1 for f in out_feats if not shape(f["geometry"]).is_valid),
    "geodesic_area_km2": round(area_m2 / 1e6, 3),
}))
"""


def _geo_rasterize_code(target_crs: str, width: int, height: int, burn_val: float, nodata: float) -> str:
    return f"""import json, sys, pathlib, numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

in_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
fc = json.loads((in_dir / "input.geojson").read_text(encoding="utf-8"))
tr = Transformer.from_crs("EPSG:4326", "{target_crs}", always_xy=True)
geoms = [transform(tr.transform, shape(f["geometry"])) for f in fc["features"]]
minx = min(g.bounds[0] for g in geoms)
miny = min(g.bounds[1] for g in geoms)
maxx = max(g.bounds[2] for g in geoms)
maxy = max(g.bounds[3] for g in geoms)
pad_x = (maxx - minx) * 0.15
pad_y = (maxy - miny) * 0.15
tf = from_bounds(minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y, {width}, {height})

arr = rasterize(
    [(g, {burn_val}) for g in geoms],
    out_shape=({height}, {width}),
    transform=tf,
    fill={nodata},
    dtype="float32",
)
with rasterio.open(
    str(out_path),
    "w",
    driver="GTiff",
    height={height},
    width={width},
    count=1,
    dtype="float32",
    crs="{target_crs}",
    transform=tf,
    nodata={nodata},
) as dst:
    dst.write(arr, 1)

nodata_px = int(np.sum(arr == {nodata}))
valid = arr[arr != {nodata}]
print(json.dumps({{
    "target_crs": "{target_crs}",
    "width": {width},
    "height": {height},
    "nodata": {nodata},
    "nodata_pixels": nodata_px,
    "valid_pixels": int(valid.size),
    "band1_valid_mean": round(float(np.mean(valid)), 4) if valid.size else None,
}}))
"""


_GEO_WARP_GDAL_BYTE_CODE = """import json, sys, pathlib, numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

in_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
src_path = in_dir / "byte.tif"
dst_crs = "EPSG:4326"

with rasterio.open(str(src_path)) as src:
    tf, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
    kwargs = src.meta.copy()
    kwargs.update({"crs": dst_crs, "transform": tf, "width": w, "height": h, "nodata": 0})
    with rasterio.open(str(out_path), "w", **kwargs) as dst:
        reproject(
            source=rasterio.band(src, 1),
            destination=rasterio.band(dst, 1),
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=tf,
            dst_crs=dst_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

with rasterio.open(str(out_path)) as chk:
    arr = chk.read(1)
    nd = int(np.sum(arr == 0))
    valid = arr[arr != 0]
    print(json.dumps({
        "target_crs": dst_crs,
        "width": int(chk.width),
        "height": int(chk.height),
        "nodata": 0,
        "nodata_pixels": nd,
        "valid_pixels": int(valid.size),
        "band1_valid_mean": round(float(np.mean(valid)), 4) if valid.size else None,
    }))
"""


# ---------------------------------------------------------------------------
# GStreamer 1.28 Live Pipeline Scripts (executed via /usr/bin/python3 + Gst)
# ---------------------------------------------------------------------------

def _gst_caps_mux_code(launch_args: list[str]) -> str:
    args_json = json.dumps(launch_args)
    return f"""import json, subprocess, sys
out_path = sys.argv[1]
args = [a.replace("__OUT__", out_path) for a in {args_json}]
subprocess.run(["gst-launch-1.0", "-q", *args], check=True, timeout=15)
print(json.dumps({{"saw_eos": True, "min_buffer_count": 1, "seek_applied": False, "segment_start_ns": 0, "segment_stop_ns": -1}}))
"""


def _gst_bus_probe_code(pipeline_tpl: str, *, pause_first: bool = False, use_valve: bool = False, inject_eos_after: int = 0) -> str:
    return f"""import json, sys, time
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
Gst.init(None)

out_path = sys.argv[1]
pipe = Gst.parse_launch({json.dumps(pipeline_tpl)}.replace("__OUT__", out_path))
ident = pipe.get_by_name("probe_id")
pts_list = []
state_transitions = []

def on_buf(pad, info):
    buf = info.get_buffer()
    if buf is not None:
        pts_list.append(int(buf.pts))
        if {inject_eos_after} > 0 and len(pts_list) == {inject_eos_after}:
            pipe.send_event(Gst.Event.new_eos())
    return Gst.PadProbeReturn.OK

ident.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, on_buf)
bus = pipe.get_bus()

if {str(pause_first)}:
    pipe.set_state(Gst.State.PAUSED)
    ret, st, _ = pipe.get_state(5 * Gst.SECOND)
    state_transitions.append(st.value_nick)

if {str(use_valve)}:
    v = pipe.get_by_name("gate")
    v.set_property("drop", False)

pipe.set_state(Gst.State.PLAYING)
saw_eos = False
msg = bus.timed_pop_filtered(8 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
if msg is not None:
    if msg.type == Gst.MessageType.EOS:
        saw_eos = True
    elif msg.type == Gst.MessageType.ERROR:
        err, dbg = msg.parse_error()
        pipe.set_state(Gst.State.NULL)
        raise SystemExit(f"GstError: {{err}} {{dbg}}")

pipe.set_state(Gst.State.NULL)
print(json.dumps({{
    "saw_eos": saw_eos,
    "buffer_count": len(pts_list),
    "first_pts_ns": pts_list[0] if pts_list else -1,
    "last_pts_ns": pts_list[-1] if pts_list else -1,
    "state_transitions": state_transitions,
    "seek_applied": False,
    "segment_start_ns": 0,
    "segment_stop_ns": -1,
}}))
"""


def _gst_seek_trim_code(start_s: float, stop_s: float, out_enc: str, sample_rate: int, channels: int) -> str:
    start_ns = int(round(start_s * 1_000_000_000))
    stop_ns = int(round(stop_s * 1_000_000_000))
    return f"""import json, pathlib, subprocess, sys, tempfile
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
Gst.init(None)

out_path = sys.argv[1]
with tempfile.TemporaryDirectory(prefix="w44f_seeksrc_") as td:
    src_wav = str(pathlib.Path(td) / "source_2s.wav")
    num_bufs = int(round(2.0 * {sample_rate} / 1024))
    subprocess.run([
        "gst-launch-1.0", "-q",
        "audiotestsrc", "wave=sine", "freq=523", f"num-buffers={{num_bufs}}", "samplesperbuffer=1024",
        "!", "audio/x-raw,rate={sample_rate},channels={channels},format=S16LE",
        "!", "wavenc", "!", "filesink", f"location={{src_wav}}",
    ], check=True, timeout=15)

    pipe = Gst.parse_launch(
        f"filesrc location={{src_wav}} ! wavparse ! identity name=probe_id ! audioconvert ! {out_enc} ! filesink location={{out_path}}"
    )
    seg_info = {{"start": -1, "stop": -1}}
    pts_list = []

    def on_ev(pad, info):
        ev = info.get_event()
        if ev and ev.type == Gst.EventType.SEGMENT:
            seg = ev.parse_segment()
            seg_info["start"] = int(seg.start)
            seg_info["stop"] = int(seg.stop)
        return Gst.PadProbeReturn.OK

    def on_buf(pad, info):
        b = info.get_buffer()
        if b is not None:
            pts_list.append(int(b.pts))
        return Gst.PadProbeReturn.OK

    src_pad = pipe.get_by_name("probe_id").get_static_pad("src")
    src_pad.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, on_ev)
    src_pad.add_probe(Gst.PadProbeType.BUFFER, on_buf)

    bus = pipe.get_bus()
    pipe.set_state(Gst.State.PAUSED)
    pipe.get_state(5 * Gst.SECOND)

    ok_seek = pipe.seek(
        1.0, Gst.Format.TIME,
        Gst.SeekFlags.FLUSH | Gst.SeekFlags.ACCURATE,
        Gst.SeekType.SET, {start_ns},
        Gst.SeekType.SET, {stop_ns},
    )
    pipe.set_state(Gst.State.PLAYING)
    saw_eos = False
    msg = bus.timed_pop_filtered(8 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    if msg is not None:
        if msg.type == Gst.MessageType.EOS:
            saw_eos = True
        elif msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            pipe.set_state(Gst.State.NULL)
            raise SystemExit(f"GstSeekError: {{err}} {{dbg}}")

    pipe.set_state(Gst.State.NULL)
    print(json.dumps({{
        "saw_eos": saw_eos,
        "seek_applied": bool(ok_seek),
        "buffer_count": len(pts_list),
        "segment_start_ns": seg_info["start"],
        "segment_stop_ns": seg_info["stop"],
    }}))
"""


def _run_geo_script(code: str, input_files: dict[str, bytes], out_ext: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w44f_geo_") as td:
        in_dir = Path(td) / "in"
        in_dir.mkdir()
        for name, data in input_files.items():
            (in_dir / name).write_bytes(data)
        out_path = Path(td) / f"out{out_ext}"
        script_p = Path(td) / "run_geo.py"
        script_p.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [venv_python(), str(script_p), str(in_dir), str(out_path)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode != 0 or not out_path.is_file():
            return {"ok": False, "error": f"geo_exit:{proc.returncode}:{proc.stderr.strip()[:260]}"}
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
        kind = "geotiff" if out_ext == ".tif" else "geojson"
        art = inspect_artifact(out_path, kind=kind)
        return {"ok": True, "metrics": metrics, "inspect": art, "out_bytes": out_path.read_bytes()}


def _run_gst_script(code: str, out_ext: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w44f_gst_") as td:
        out_path = Path(td) / f"out{out_ext}"
        script_p = Path(td) / "run_gst.py"
        script_p.write_text(code, encoding="utf-8")
        # Use system /usr/bin/python3 which has native gi.repository.Gst 1.28.2!
        proc = subprocess.run(
            ["/usr/bin/python3", str(script_p), str(out_path)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode != 0 or not out_path.is_file():
            return {"ok": False, "error": f"gst_exit:{proc.returncode}:{proc.stderr.strip()[:260]}"}
        telem = json.loads(proc.stdout.strip().splitlines()[-1])
        art = inspect_artifact(out_path, kind="media")
        return {"ok": True, "telemetry": telem, "inspect": art}


def build_track_44f_rows(
    run_tmp: Path,
    *,
    artifacts_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest Natural Earth/GDAL geospatial fixtures + run live GStreamer 1.28 pipelines."""
    _ = run_tmp
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    art_sub = (artifacts_dir / "track44f") if artifacts_dir is not None else None
    if art_sub is not None:
        art_sub.mkdir(parents=True, exist_ok=True)

    ne_sha = _git_head_sha(NE_REPO)
    gdal_sha = _git_head_sha(GDAL_REPO)
    gst_sha = _git_head_sha(GST_REPO)

    countries_fc = json.loads(_fetch_raw(NE_REPO, ne_sha, "geojson/ne_110m_admin_0_countries.geojson").decode("utf-8"))
    places_fc = json.loads(_fetch_raw(NE_REPO, ne_sha, "geojson/ne_110m_populated_places_simple.geojson").decode("utf-8"))
    lakes_fc = json.loads(_fetch_raw(NE_REPO, ne_sha, "geojson/ne_110m_lakes.geojson").decode("utf-8"))
    rivers_fc = json.loads(_fetch_raw(NE_REPO, ne_sha, "geojson/ne_110m_rivers_lake_centerlines.geojson").decode("utf-8"))
    gdal_byte_tif = _fetch_raw(GDAL_REPO, gdal_sha, "autotest/gcore/data/byte.tif")

    # ------------------------------------------------------------------
    # PART 1: GEOSPATIAL (10 train + 3 eval = 13 rows)
    # ------------------------------------------------------------------
    geo_tasks: list[dict[str, Any]] = [
        # Train Family 1: geo_crs_reprojection_and_area (4)
        {
            "id": "w44f_tr_geo_reproj_switzerland",
            "split": "train",
            "family": "geo_crs_reprojection_and_area",
            "workflow_kind": "crs_reproject_area",
            "target_crs": "EPSG:3035",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Switzerland", "license": NE_LICENSE,
            "title": "Reproject Natural Earth Switzerland polygon to EPSG:3035 (LAEA Europe) and compare planar vs WGS84 geodesic area",
            "inputs": {"input.geojson": json.dumps(_filter_ne_country(countries_fc, ["Switzerland"])).encode("utf-8")},
            "code": _geo_reproject_code("EPSG:3035"),
        },
        {
            "id": "w44f_tr_geo_reproj_iceland",
            "split": "train",
            "family": "geo_crs_reprojection_and_area",
            "workflow_kind": "crs_reproject_area",
            "target_crs": "EPSG:3057",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Iceland", "license": NE_LICENSE,
            "title": "Reproject Natural Earth Iceland polygon to EPSG:3057 (ISN93 Lambert) and verify geodesic/planar area in km^2",
            "inputs": {"input.geojson": json.dumps(_filter_ne_country(countries_fc, ["Iceland"])).encode("utf-8")},
            "code": _geo_reproject_code("EPSG:3057"),
        },
        {
            "id": "w44f_tr_geo_reproj_japan",
            "split": "train",
            "family": "geo_crs_reprojection_and_area",
            "workflow_kind": "crs_reproject_area",
            "target_crs": "EPSG:32654",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Japan", "license": NE_LICENSE,
            "title": "Reproject Natural Earth Japan multipolygon to EPSG:32654 (UTM 54N) and verify area metrics",
            "inputs": {"input.geojson": json.dumps(_filter_ne_country(countries_fc, ["Japan"])).encode("utf-8")},
            "code": _geo_reproject_code("EPSG:32654"),
        },
        {
            "id": "w44f_tr_geo_reproj_uruguay",
            "split": "train",
            "family": "geo_crs_reprojection_and_area",
            "workflow_kind": "crs_reproject_area",
            "target_crs": "EPSG:32721",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Uruguay", "license": NE_LICENSE,
            "title": "Reproject Natural Earth Uruguay polygon to EPSG:32721 (UTM 21S) and verify area metrics",
            "inputs": {"input.geojson": json.dumps(_filter_ne_country(countries_fc, ["Uruguay"])).encode("utf-8")},
            "code": _geo_reproject_code("EPSG:32721"),
        },
        # Train Family 2: geo_clipping_and_spatial_join (3)
        {
            "id": "w44f_tr_geo_join_places_south_america",
            "split": "train",
            "family": "geo_clipping_and_spatial_join",
            "workflow_kind": "clip_spatial_join",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_populated_places_simple.geojson#SouthAmerica", "license": NE_LICENSE,
            "title": "Spatial join: Natural Earth populated places strictly contained within South America polygons",
            "inputs": {
                "boundary.geojson": json.dumps(_filter_ne_continent(countries_fc, "South America")).encode("utf-8"),
                "layer.geojson": json.dumps(places_fc).encode("utf-8"),
            },
            "code": _geo_clip_join_code("points_within"),
        },
        {
            "id": "w44f_tr_geo_clip_rivers_europe",
            "split": "train",
            "family": "geo_clipping_and_spatial_join",
            "workflow_kind": "clip_spatial_join",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_rivers_lake_centerlines.geojson#Europe", "license": NE_LICENSE,
            "title": "Clip Natural Earth river centerlines to European country union polygon",
            "inputs": {
                "boundary.geojson": json.dumps(_filter_ne_continent(countries_fc, "Europe")).encode("utf-8"),
                "layer.geojson": json.dumps(rivers_fc).encode("utf-8"),
            },
            "code": _geo_clip_join_code("clip_intersect"),
        },
        {
            "id": "w44f_tr_geo_clip_lakes_north_america",
            "split": "train",
            "family": "geo_clipping_and_spatial_join",
            "workflow_kind": "clip_spatial_join",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_lakes.geojson#NorthAmerica", "license": NE_LICENSE,
            "title": "Clip Natural Earth lakes against North America country boundary polygons",
            "inputs": {
                "boundary.geojson": json.dumps(_filter_ne_continent(countries_fc, "North America")).encode("utf-8"),
                "layer.geojson": json.dumps(lakes_fc).encode("utf-8"),
            },
            "code": _geo_clip_join_code("clip_intersect"),
        },
        # Train Family 3: geo_topology_validation_and_repair (3)
        {
            "id": "w44f_tr_geo_topo_repair_france",
            "split": "train",
            "family": "geo_topology_validation_and_repair",
            "workflow_kind": "topology_repair",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#France_bowtie", "license": NE_LICENSE,
            "title": "Detect and repair self-intersecting Natural Earth polygon ring (France) via make_valid",
            "inputs": {"input.geojson": json.dumps(_corrupt_ring_bowtie(_filter_ne_country(countries_fc, ["France"]))).encode("utf-8")},
            "code": _GEO_TOPO_REPAIR_CODE,
        },
        {
            "id": "w44f_tr_geo_topo_repair_germany",
            "split": "train",
            "family": "geo_topology_validation_and_repair",
            "workflow_kind": "topology_repair",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Germany_bowtie", "license": NE_LICENSE,
            "title": "Detect and repair self-intersecting Natural Earth polygon ring (Germany) via make_valid",
            "inputs": {"input.geojson": json.dumps(_corrupt_ring_bowtie(_filter_ne_country(countries_fc, ["Germany"]))).encode("utf-8")},
            "code": _GEO_TOPO_REPAIR_CODE,
        },
        {
            "id": "w44f_tr_geo_topo_repair_brazil",
            "split": "train",
            "family": "geo_topology_validation_and_repair",
            "workflow_kind": "topology_repair",
            "target_crs": "EPSG:4326",
            "out_ext": ".geojson",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Brazil_bowtie", "license": NE_LICENSE,
            "title": "Detect and repair self-intersecting Natural Earth polygon ring (Brazil) via make_valid",
            "inputs": {"input.geojson": json.dumps(_corrupt_ring_bowtie(_filter_ne_country(countries_fc, ["Brazil"]))).encode("utf-8")},
            "code": _GEO_TOPO_REPAIR_CODE,
        },
        # Eval HELD-OUT Family 4: geo_rasterize_geotiff_nodata (3)
        {
            "id": "w44f_ev_geo_rasterize_spain_epsg3035",
            "split": "eval",
            "family": "geo_rasterize_geotiff_nodata",
            "workflow_kind": "rasterize_geotiff",
            "target_crs": "EPSG:3035",
            "out_ext": ".tif",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_admin_0_countries.geojson#Spain_raster", "license": NE_LICENSE,
            "title": "Rasterize Natural Earth Spain polygon to EPSG:3035 GeoTIFF with explicit nodata=-9999.0",
            "inputs": {"input.geojson": json.dumps(_filter_ne_country(countries_fc, ["Spain"])).encode("utf-8")},
            "code": _geo_rasterize_code("EPSG:3035", 64, 64, 42.5, -9999.0),
        },
        {
            "id": "w44f_ev_geo_rasterize_lakes_epsg3857",
            "split": "eval",
            "family": "geo_rasterize_geotiff_nodata",
            "workflow_kind": "rasterize_geotiff",
            "target_crs": "EPSG:3857",
            "out_ext": ".tif",
            "repo": NE_REPO, "sha": ne_sha, "subpath": "geojson/ne_110m_lakes.geojson#Lakes_raster", "license": NE_LICENSE,
            "title": "Rasterize Natural Earth lakes to EPSG:3857 GeoTIFF with explicit nodata=-9999.0 and verify NoData mask",
            "inputs": {"input.geojson": json.dumps(lakes_fc).encode("utf-8")},
            "code": _geo_rasterize_code("EPSG:3857", 96, 48, 100.0, -9999.0),
        },
        {
            "id": "w44f_ev_geo_warp_gdal_byte_tif",
            "split": "eval",
            "family": "geo_rasterize_geotiff_nodata",
            "workflow_kind": "rasterize_geotiff",
            "target_crs": "EPSG:4326",
            "out_ext": ".tif",
            "repo": GDAL_REPO, "sha": gdal_sha, "subpath": "autotest/gcore/data/byte.tif", "license": GDAL_LICENSE,
            "title": "Reproject upstream GDAL byte.tif (EPSG:26711 -> EPSG:4326) with explicit nodata=0 and verify band stats",
            "inputs": {"byte.tif": gdal_byte_tif},
            "code": _GEO_WARP_GDAL_BYTE_CODE,
        },
    ]

    for spec in geo_tasks:
        tid = spec["id"]
        try:
            res = _run_geo_script(spec["code"], spec["inputs"], spec["out_ext"])
            if not res["ok"]:
                raise RuntimeError(f"Geo gold failed on {tid}: {res['error']}")

            # Inspect input fixture summary for prompt
            with tempfile.TemporaryDirectory(prefix="w44f_ins_") as td:
                in_summaries = {}
                for k, data in spec["inputs"].items():
                    p = Path(td) / k
                    p.write_bytes(data)
                    in_summaries[k] = inspect_artifact(p)

            art_rel = ""
            if art_sub is not None:
                fname = f"{tid}{spec['out_ext']}"
                (art_sub / fname).write_bytes(res["out_bytes"])
                art_rel = f"artifacts/track44f/{fname}"

            gold_obj = {
                "workflow_kind": spec["workflow_kind"],
                "target_crs": spec["target_crs"],
                "expected_metrics": res["metrics"],
                "python_code": spec["code"],
            }
            user_prompt = (
                f"### Geospatial Pipeline Task: {spec['title']}\n"
                f"- Upstream source: `{spec['repo']}` (`{spec['subpath']}`, commit `{spec['sha'][:12]}`, license `{spec['license']}`)\n"
                f"- Geospatial workflow family: `{spec['family']}` (target CRS=`{spec['target_crs']}`)\n\n"
                f"#### Input `artifact.inspect` summaries\n"
                f"```json\n{json.dumps(in_summaries, indent=2, sort_keys=True)}\n```\n\n"
                f"Implement the Shapely/PyProj/Rasterio script producing the `{spec['out_ext']}` output artifact "
                f"and exact quantitative metrics (verified independently via `artifact.inspect`)."
            )
            verifier = {
                "kind": VERIFIER_KIND_44F_GEO,
                "workflow_kind": spec["workflow_kind"],
                "target_crs": spec["target_crs"],
                "out_ext": spec["out_ext"],
                "inputs_gz_b64": {k: encode_bytes_gz_b64(v) for k, v in spec["inputs"].items()},
                "expected_metrics": res["metrics"],
                "expected_inspect": res["inspect"],
            }
            metadata = {
                "oss_repo": spec["repo"],
                "oss_commit": spec["sha"],
                "oss_subpath": spec["subpath"],
                "oss_license": spec["license"],
                "workflow_kind": spec["workflow_kind"],
                "target_crs": spec["target_crs"],
                "artifact_rel": art_rel,
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44F,
                family=spec["family"],
                language="python",
                system_prompt=_SYSTEM_PROMPT_GEO,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # ------------------------------------------------------------------
    # PART 2: GSTREAMER 1.28.2 LIVE PIPELINES (8 train + 2 eval = 10 rows)
    # ------------------------------------------------------------------
    gst_caps_excerpt = "\n".join(_fetch_raw(GST_REPO, gst_sha, "subprojects/gstreamer/tests/check/gst/gstcaps.c").decode("utf-8", errors="replace").splitlines()[:32])
    gst_bus_excerpt = "\n".join(_fetch_raw(GST_REPO, gst_sha, "subprojects/gstreamer/tests/check/gst/gstbus.c").decode("utf-8", errors="replace").splitlines()[:32])
    gst_seg_excerpt = "\n".join(_fetch_raw(GST_REPO, gst_sha, "subprojects/gstreamer/tests/check/gst/gstsegment.c").decode("utf-8", errors="replace").splitlines()[:32])

    gst_tasks: list[dict[str, Any]] = [
        # Train Family 5: gst_caps_negotiation_and_muxing (4)
        {
            "id": "w44f_tr_gst_caps_wav_44k_stereo",
            "split": "train",
            "family": "gst_caps_negotiation_and_muxing",
            "pipeline_kind": "caps_mux",
            "out_ext": ".wav",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstcaps.c#wav_44k",
            "excerpt": gst_caps_excerpt,
            "title": "GStreamer capsfilter negotiation: 44.1kHz stereo S16LE sine wave -> WAV",
            "code": _gst_caps_mux_code([
                "audiotestsrc", "wave=sine", "freq=440", "num-buffers=43", "samplesperbuffer=1024",
                "!", "audio/x-raw,rate=44100,channels=2,format=S16LE",
                "!", "wavenc", "!", "filesink", "location=__OUT__",
            ]),
        },
        {
            "id": "w44f_tr_gst_caps_flac_48k_mono",
            "split": "train",
            "family": "gst_caps_negotiation_and_muxing",
            "pipeline_kind": "caps_mux",
            "out_ext": ".flac",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstcaps.c#flac_48k",
            "excerpt": gst_caps_excerpt,
            "title": "GStreamer capsfilter + audioresample negotiation: 48kHz mono FLAC encoding",
            "code": _gst_caps_mux_code([
                "audiotestsrc", "wave=ticks", "num-buffers=47", "samplesperbuffer=1024",
                "!", "audio/x-raw,rate=48000,channels=1,format=S16LE",
                "!", "flacenc", "!", "filesink", "location=__OUT__",
            ]),
        },
        {
            "id": "w44f_tr_gst_caps_ffv1_mkv_video",
            "split": "train",
            "family": "gst_caps_negotiation_and_muxing",
            "pipeline_kind": "caps_mux",
            "out_ext": ".mkv",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstcaps.c#ffv1_mkv",
            "excerpt": gst_caps_excerpt,
            "title": "GStreamer video caps negotiation: 160x120 10fps videotestsrc -> FFV1 Matroska",
            "code": _gst_caps_mux_code([
                "videotestsrc", "pattern=smpte", "num-buffers=15",
                "!", "video/x-raw,width=160,height=120,framerate=10/1,format=I420",
                "!", "avenc_ffv1", "!", "matroskamux", "!", "filesink", "location=__OUT__",
            ]),
        },
        {
            "id": "w44f_tr_gst_caps_dual_av_matroska",
            "split": "train",
            "family": "gst_caps_negotiation_and_muxing",
            "pipeline_kind": "caps_mux",
            "out_ext": ".mkv",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstcaps.c#dual_av_mkv",
            "excerpt": gst_caps_excerpt,
            "title": "GStreamer multi-pad muxing: simultaneous FFV1 video + FLAC audio into Matroska container",
            "code": _gst_caps_mux_code([
                "matroskamux", "name=mux", "!", "filesink", "location=__OUT__",
                "videotestsrc", "pattern=ball", "num-buffers=10",
                "!", "video/x-raw,width=128,height=96,framerate=10/1,format=I420",
                "!", "avenc_ffv1", "!", "mux.",
                "audiotestsrc", "wave=sine", "num-buffers=43", "samplesperbuffer=1024",
                "!", "audio/x-raw,rate=44100,channels=1,format=S16LE",
                "!", "flacenc", "!", "mux.",
            ]),
        },
        # Train Family 6: gst_bus_eos_pause_and_timestamps (4)
        {
            "id": "w44f_tr_gst_bus_pause_play_eos_wav",
            "split": "train",
            "family": "gst_bus_eos_pause_and_timestamps",
            "pipeline_kind": "bus_pause_eos_probe",
            "out_ext": ".wav",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstbus.c#pause_play_eos",
            "excerpt": gst_bus_excerpt,
            "title": "GStreamer PAUSED preroll -> PLAYING -> EOS bus lifecycle with PTS pad probe",
            "code": _gst_bus_probe_code(
                "audiotestsrc num-buffers=25 samplesperbuffer=1024 ! audio/x-raw,rate=22050,channels=1,format=S16LE ! identity name=probe_id ! wavenc ! filesink location=__OUT__",
                pause_first=True,
            ),
        },
        {
            "id": "w44f_tr_gst_bus_video_pts_probe",
            "split": "train",
            "family": "gst_bus_eos_pause_and_timestamps",
            "pipeline_kind": "bus_pause_eos_probe",
            "out_ext": ".mkv",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstbus.c#video_pts_probe",
            "excerpt": gst_bus_excerpt,
            "title": "GStreamer video pad-probe PTS monotonicity (12 frames @ 12fps -> 1.0s Matroska)",
            "code": _gst_bus_probe_code(
                "videotestsrc num-buffers=12 ! video/x-raw,width=128,height=96,framerate=12/1,format=I420 ! identity name=probe_id ! avenc_ffv1 ! matroskamux ! filesink location=__OUT__",
                pause_first=True,
            ),
        },
        {
            "id": "w44f_tr_gst_bus_valve_open_flac",
            "split": "train",
            "family": "gst_bus_eos_pause_and_timestamps",
            "pipeline_kind": "bus_pause_eos_probe",
            "out_ext": ".flac",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstbus.c#valve_gate",
            "excerpt": gst_bus_excerpt,
            "title": "GStreamer valve gate control + pad probe + clean EOS into FLAC",
            "code": _gst_bus_probe_code(
                "audiotestsrc num-buffers=32 samplesperbuffer=1024 ! audio/x-raw,rate=32000,channels=2,format=S16LE ! valve name=gate drop=true ! identity name=probe_id ! flacenc ! filesink location=__OUT__",
                pause_first=False,
                use_valve=True,
            ),
        },
        {
            "id": "w44f_tr_gst_bus_explicit_eos_event",
            "split": "train",
            "family": "gst_bus_eos_pause_and_timestamps",
            "pipeline_kind": "bus_pause_eos_probe",
            "out_ext": ".wav",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstevent.c#explicit_eos",
            "excerpt": gst_bus_excerpt,
            "title": "GStreamer explicit EOS event injection after 20 buffers via pad probe",
            "code": _gst_bus_probe_code(
                "audiotestsrc num-buffers=60 samplesperbuffer=1024 ! audio/x-raw,rate=44100,channels=1,format=S16LE ! identity name=probe_id ! wavenc ! filesink location=__OUT__",
                pause_first=True,
                inject_eos_after=20,
            ),
        },
        # Eval HELD-OUT Family 7: gst_seek_flush_and_segment_trim (2)
        {
            "id": "w44f_ev_gst_seek_flush_trim_wav_1s",
            "split": "eval",
            "family": "gst_seek_flush_and_segment_trim",
            "pipeline_kind": "seek_flush_trim",
            "out_ext": ".wav",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstsegment.c#seek_trim_wav",
            "excerpt": gst_seg_excerpt,
            "title": "GStreamer flushing accurate seek [0.5s, 1.5s] segment trim on 44.1kHz stereo WAV",
            "code": _gst_seek_trim_code(0.5, 1.5, "wavenc", 44100, 2),
        },
        {
            "id": "w44f_ev_gst_seek_flush_trim_wav_48k_750ms",
            "split": "eval",
            "family": "gst_seek_flush_and_segment_trim",
            "pipeline_kind": "seek_flush_trim",
            "out_ext": ".wav",
            "subpath": "subprojects/gstreamer/tests/check/gst/gstsegment.c#seek_trim_wav_48k",
            "excerpt": gst_seg_excerpt,
            "title": "GStreamer flushing accurate seek [0.25s, 1.00s] segment trim on 48kHz mono WAV",
            "code": _gst_seek_trim_code(0.25, 1.00, "wavenc", 48000, 1),
        },
    ]

    for spec in gst_tasks:
        tid = spec["id"]
        try:
            res = _run_gst_script(spec["code"], spec["out_ext"])
            if not res["ok"]:
                raise RuntimeError(f"GStreamer gold failed on {tid}: {res['error']}")
            ins = res["inspect"]
            telem = res["telemetry"]
            streams = ins.get("streams") or []
            exp_media = {
                "format_name": ins.get("format_name"),
                "codecs": [s.get("codec_name") for s in streams],
                "stream_count": len(streams),
                "duration_s": round(float(ins["duration_s"]), 3) if ins.get("duration_s") is not None else None,
                "sample_rates": [s.get("sample_rate") for s in streams if s.get("sample_rate")],
                "channels": [s.get("channels") for s in streams if s.get("channels")],
                "dimensions": [[s.get("width"), s.get("height")] for s in streams if s.get("width")],
            }
            exp_telem = {
                "saw_eos": bool(telem.get("saw_eos")),
                "seek_applied": bool(telem.get("seek_applied")),
                "segment_start_ns": int(telem.get("segment_start_ns", 0)),
                "segment_stop_ns": int(telem.get("segment_stop_ns", -1)),
            }

            gold_obj = {
                "pipeline_kind": spec["pipeline_kind"],
                "expected_media": exp_media,
                "expected_telemetry": exp_telem,
                "python_code": spec["code"],
            }
            user_prompt = (
                f"### GStreamer 1.28 Live Pipeline Task: {spec['title']}\n"
                f"- Upstream source: `{GST_REPO}` (`{spec['subpath']}`, commit `{gst_sha[:12]}`, license `{GST_LICENSE}`)\n"
                f"- Media pipeline family: `{spec['family']}` (output ext=`{spec['out_ext']}`)\n\n"
                f"#### Upstream GStreamer test excerpt\n```c\n{spec['excerpt']}\n```\n\n"
                f"Implement a live GStreamer 1.28 pipeline script (`/usr/bin/python3` with `gi.repository.Gst` / `gst-launch-1.0`) "
                f"producing the target `{spec['out_ext']}` file, clean EOS teardown to `Gst.State.NULL`, and matching independent `ffprobe` & segment-timestamp checks."
            )
            verifier = {
                "kind": VERIFIER_KIND_44F_GST,
                "pipeline_kind": spec["pipeline_kind"],
                "out_ext": spec["out_ext"],
                "expected_media": exp_media,
                "expected_telemetry": exp_telem,
            }
            metadata = {
                "oss_repo": GST_REPO,
                "oss_commit": gst_sha,
                "oss_subpath": spec["subpath"],
                "oss_license": GST_LICENSE,
                "pipeline_kind": spec["pipeline_kind"],
                "duration_s": exp_media["duration_s"],
                "codecs": exp_media["codecs"],
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44F,
                family=spec["family"],
                language="python",
                system_prompt=_SYSTEM_PROMPT_GST,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_44f_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live independent verification via Shapely/PyProj/Rasterio `inspect_artifact` or GStreamer + `ffprobe`."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict) or not isinstance(pred.get("python_code"), str):
        return {"passed": False, "error": "missing_python_code"}

    ver = row["verifier"]
    kind = ver["kind"]

    if kind == VERIFIER_KIND_44F_GEO:
        if pred.get("workflow_kind") != ver["workflow_kind"] or pred.get("target_crs") != ver["target_crs"]:
            return {"passed": False, "error": f"geo_header_mismatch:{pred.get('workflow_kind')}/{pred.get('target_crs')}"}
        exp_m = ver["expected_metrics"]
        pred_m = pred.get("expected_metrics") or {}
        for k, v in exp_m.items():
            pv = pred_m.get(k)
            if isinstance(v, (int, float)) and isinstance(pv, (int, float)):
                if abs(float(pv) - float(v)) > max(1e-2, 1e-3 * abs(float(v))):
                    return {"passed": False, "error": f"pred_metric_mismatch:{k}:{pv}!={v}"}
            elif pv != v:
                return {"passed": False, "error": f"pred_metric_mismatch:{k}:{pv}!={v}"}

        inputs = {k: decode_bytes_gz_b64(b64) for k, b64 in ver["inputs_gz_b64"].items()}
        run = _run_geo_script(pred["python_code"], inputs, ver["out_ext"])
        if not run["ok"]:
            return {"passed": False, "error": run["error"]}

        # Independent check via artifact_handles.inspect_artifact!
        act_ins = run["inspect"]
        exp_ins = ver["expected_inspect"]
        if ver["out_ext"] == ".tif":
            if act_ins.get("crs") != exp_ins.get("crs"):
                return {"passed": False, "error": f"geotiff_crs_mismatch:{act_ins.get('crs')}!={exp_ins.get('crs')}"}
            if act_ins.get("width") != exp_ins.get("width") or act_ins.get("height") != exp_ins.get("height"):
                return {"passed": False, "error": "geotiff_dims_mismatch"}
            if act_ins.get("nodata") != exp_ins.get("nodata") or act_ins.get("nodata_pixels") != exp_ins.get("nodata_pixels"):
                return {"passed": False, "error": f"geotiff_nodata_mismatch:{act_ins.get('nodata_pixels')}!={exp_ins.get('nodata_pixels')}"}
            if abs(float(act_ins.get("band1_valid_mean") or 0) - float(exp_ins.get("band1_valid_mean") or 0)) > 0.05:
                return {"passed": False, "error": "geotiff_mean_mismatch"}
        else:
            if act_ins.get("invalid_geometry_count", 99) != 0:
                return {"passed": False, "error": f"geojson_invalid_geoms:{act_ins.get('invalid_geometry_count')}"}
            if act_ins.get("feature_count") != exp_ins.get("feature_count"):
                return {"passed": False, "error": f"geojson_feature_count:{act_ins.get('feature_count')}!={exp_ins.get('feature_count')}"}
            if abs(float(act_ins.get("geodesic_area_km2") or 0) - float(exp_ins.get("geodesic_area_km2") or 0)) > max(1.0, 0.005 * float(exp_ins.get("geodesic_area_km2") or 1.0)):
                return {"passed": False, "error": "geojson_area_mismatch"}
        return {"passed": True, "inspect_kind": act_ins.get("kind")}

    if kind == VERIFIER_KIND_44F_GST:
        if pred.get("pipeline_kind") != ver["pipeline_kind"]:
            return {"passed": False, "error": f"gst_kind_mismatch:{pred.get('pipeline_kind')}"}
        exp_med = ver["expected_media"]
        pred_med = pred.get("expected_media") or {}
        if pred_med.get("codecs") != exp_med["codecs"] or pred_med.get("format_name") != exp_med["format_name"]:
            return {"passed": False, "error": f"pred_media_mismatch:{pred_med}!={exp_med}"}
        exp_tel = ver["expected_telemetry"]
        pred_tel = pred.get("expected_telemetry") or {}
        for k in ("saw_eos", "seek_applied", "segment_start_ns", "segment_stop_ns"):
            if pred_tel.get(k) != exp_tel.get(k):
                return {"passed": False, "error": f"pred_telem_mismatch:{k}:{pred_tel.get(k)}!={exp_tel.get(k)}"}

        run = _run_gst_script(pred["python_code"], ver["out_ext"])
        if not run["ok"]:
            return {"passed": False, "error": run["error"]}
        telem = run["telemetry"]
        ins = run["inspect"]
        if not telem.get("saw_eos"):
            return {"passed": False, "error": "live_gst_no_eos"}
        if bool(telem.get("seek_applied")) != exp_tel["seek_applied"]:
            return {"passed": False, "error": "live_gst_seek_flag_mismatch"}
        if exp_tel["seek_applied"]:
            if int(telem.get("segment_start_ns", -1)) != exp_tel["segment_start_ns"] or int(telem.get("segment_stop_ns", -1)) != exp_tel["segment_stop_ns"]:
                return {"passed": False, "error": f"live_gst_segment_mismatch:{telem}"}
        streams = ins.get("streams") or []
        act_codecs = [s.get("codec_name") for s in streams]
        if act_codecs != exp_med["codecs"] or ins.get("format_name") != exp_med["format_name"]:
            return {"passed": False, "error": f"ffprobe_codec_mismatch:{act_codecs}/{ins.get('format_name')}"}
        act_dur = float(ins.get("duration_s") or 0.0)
        exp_dur = float(exp_med.get("duration_s") or 0.0)
        if exp_dur > 0 and abs(act_dur - exp_dur) > max(0.08, 0.08 * exp_dur):
            return {"passed": False, "error": f"ffprobe_duration_mismatch:{act_dur:.3f}!={exp_dur:.3f}"}
        return {"passed": True, "duration_s": round(act_dur, 4), "codecs": act_codecs}

    return {"passed": False, "error": f"unknown_44f_kind:{kind}"}


def make_track_44f_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    kind = row["verifier"]["kind"]
    negs: dict[str, str] = {}

    if kind == VERIFIER_KIND_44F_GEO:
        n1 = copy.deepcopy(gold)
        n1["target_crs"] = "EPSG:99999"
        negs["wrong_target_crs"] = format_json_gold(n1)

        n2 = copy.deepcopy(gold)
        for k, v in list(n2["expected_metrics"].items()):
            if isinstance(v, (int, float)):
                n2["expected_metrics"][k] = v + 12345
                break
        negs["wrong_geo_metric"] = format_json_gold(n2)

        n3 = copy.deepcopy(gold)
        if row["verifier"]["out_ext"] == ".tif":
            # Write GeoTIFF with wrong CRS & all-zero pixels
            n3["python_code"] = (
                "import json, sys, numpy as np, rasterio\n"
                "from rasterio.transform import from_bounds\n"
                "with rasterio.open(sys.argv[2], 'w', driver='GTiff', height=8, width=8, count=1, dtype='float32', crs='EPSG:4326', transform=from_bounds(0,0,1,1,8,8), nodata=-1.0) as d:\n"
                "    d.write(np.zeros((8,8), dtype='float32'), 1)\n"
                "print(json.dumps({'ok': False}))\n"
            )
        else:
            # Write empty FeatureCollection (0 features)
            n3["python_code"] = (
                "import json, sys, pathlib\n"
                "pathlib.Path(sys.argv[2]).write_text(json.dumps({'type':'FeatureCollection','features':[]}))\n"
                "print(json.dumps({'feature_count': 0}))\n"
            )
        negs["corrupted_geo_output_artifact"] = format_json_gold(n3)
    else:
        n1 = copy.deepcopy(gold)
        n1["expected_media"]["codecs"] = ["wrong_codec_xyz"]
        negs["wrong_ffprobe_codec"] = format_json_gold(n1)

        n2 = copy.deepcopy(gold)
        n2["expected_telemetry"]["saw_eos"] = False
        negs["missing_eos_telemetry"] = format_json_gold(n2)

        n3 = copy.deepcopy(gold)
        # Produce tiny 0.05s wrong-duration file instead of full/trimmed target duration
        n3["python_code"] = (
            "import json, subprocess, sys\n"
            "subprocess.run(['gst-launch-1.0', '-q', 'audiotestsrc', 'num-buffers=2', 'samplesperbuffer=512', '!', 'audio/x-raw,rate=44100,channels=1,format=S16LE', '!', 'wavenc', '!', 'filesink', f'location={sys.argv[1]}'], check=True)\n"
            "print(json.dumps({'saw_eos': True, 'seek_applied': False, 'segment_start_ns': 0, 'segment_stop_ns': -1}))\n"
        )
        negs["wrong_duration_or_format_media"] = format_json_gold(n3)

    return negs
