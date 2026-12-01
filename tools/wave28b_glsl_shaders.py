#!/usr/bin/env python3
"""Wave 28B: GLSL / WebGL2 Fragment & Multi-Frame Simulation Shaders + `render_shader` / `ShaderLoopEnv`.

100% Real OSS GLSL shader corpus executed & verified in headless Chrome 133 SwiftShader WebGL2:
  1. `glsl-image-to-shader`     (70 train / 18 eval)  verifier kind: `glsl_shader_render`
  2. `glsl-multiframe-sim-debug` (60 train / 18 eval) verifier kind: `glsl_sim_debug`
  3. `glsl-vloop-shader-refine` (70 train / 18 eval)  verifier kind: `glsl_vloop_refine`

Exposes:
  - `WebGL2RenderWorker`: persistent headless Chrome 133 SwiftShader WebGL2 worker supporting
    both single-pass `#version 300 es` fragment shaders and multi-frame ping-pong RGBA32F/RGBA16F
    FBO simulations, returning deterministic 256x256 PNGs and exact `gl.getShaderInfoLog` /
    `gl.getProgramInfoLog` diagnostics.
  - `RENDER_SHADER_TOOL_SPEC`, `render_shader(...)`, `ShaderLoopEnv`: drop-in visual-feedback
    tool loop compatible with `VisualLoopEnv` and `TmlV0Renderer`.
  - `verify_wave28b_prediction(row, pred_text=None) -> dict[str, Any]`: unified deterministic
    verifier covering all 3 verifier kinds.
"""

from __future__ import annotations

import argparse
import atexit
import base64
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import http.server
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAIN_MM_DIR = REPO_ROOT / "training" / "tinker_multimodal"
for _p in (str(REPO_ROOT), str(TOOLS_DIR), str(TRAIN_MM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_web_vision_lib as w23  # noqa: E402
from training.tinker_multimodal import visual_loop as vl  # noqa: E402

CHROME_BIN = "/usr/bin/google-chrome"
OSS_SHADER_ROOT = Path("/tmp/wave28b_oss_shaders")
OUT_ROOT = REPO_ROOT / "runs" / "wave28b-glsl-shaders"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_RENDER_SIZE = 256

# Strictly repo-disjoint OSS repo sets (verified 0 overlap!)
TRAIN_REPOS: frozenset[str] = frozenset(
    {
        "patriciogonzalezvivo/lygia",
        "mrdoob/three.js",
        "CesiumGS/cesium",
        "dmnsgn/glsl-tone-map",
        "jamieowen/glsl-blend",
        "stackgl/glsl-easings",
        "stackgl/glsl-smooth-min",
        "stackgl/glsl-specular-blinn-phong",
        "stackgl/glsl-diffuse-oren-nayar",
        "hughsk/glsl-hsv2rgb",
        "hughsk/glsl-dither",
        "hughsk/glsl-luma",
        "hughsk/glsl-fog",
        "Jam3/glsl-fast-gaussian-blur",
        "PavelDoGreat/WebGL-Fluid-Simulation",
        "pmneila/jsexp",
        "evanw/glfx.js",
    }
)

EVAL_REPOS: frozenset[str] = frozenset(
    {
        "BabylonJS/Babylon.js",
        "vanruesc/postprocessing",
        "spite/Wagner",
        "ashima/webgl-noise",
        "stegu/psrdnoise",
        "Erkaman/glsl-cos-palette",
        "Jam3/glsl-hsl2rgb",
        "mattdesl/glsl-film-grain",
        "cabbibo/glsl-curl-noise",
        "glslify/glsl-aastep",
        "stackgl/glsl-specular-beckmann",
        "stackgl/glsl-diffuse-lambert",
        "amandaghassaei/FluidSimulation",
        "skeeto/webgl-game-of-life",
        "evanw/webgl-water",
    }
)

assert TRAIN_REPOS.isdisjoint(EVAL_REPOS), "TRAIN_REPOS and EVAL_REPOS must be strictly disjoint!"

REPO_LICENSES: dict[str, str] = {
    "patriciogonzalezvivo/lygia": "Prosperity-3.0",
    "mrdoob/three.js": "MIT",
    "CesiumGS/cesium": "Apache-2.0",
    "dmnsgn/glsl-tone-map": "MIT",
    "jamieowen/glsl-blend": "MIT",
    "stackgl/glsl-easings": "MIT",
    "stackgl/glsl-smooth-min": "MIT",
    "stackgl/glsl-specular-blinn-phong": "MIT",
    "stackgl/glsl-diffuse-oren-nayar": "MIT",
    "hughsk/glsl-hsv2rgb": "MIT",
    "hughsk/glsl-dither": "MIT",
    "hughsk/glsl-luma": "MIT",
    "hughsk/glsl-fog": "MIT",
    "Jam3/glsl-fast-gaussian-blur": "MIT",
    "PavelDoGreat/WebGL-Fluid-Simulation": "MIT",
    "pmneila/jsexp": "BSD-3-Clause",
    "evanw/glfx.js": "MIT",
    "BabylonJS/Babylon.js": "Apache-2.0",
    "vanruesc/postprocessing": "Zlib",
    "spite/Wagner": "MIT",
    "ashima/webgl-noise": "MIT",
    "stegu/psrdnoise": "MIT",
    "Erkaman/glsl-cos-palette": "MIT",
    "Jam3/glsl-hsl2rgb": "MIT",
    "mattdesl/glsl-film-grain": "MIT",
    "cabbibo/glsl-curl-noise": "BSD-3-Clause",
    "glslify/glsl-aastep": "MIT",
    "stackgl/glsl-specular-beckmann": "MIT",
    "stackgl/glsl-diffuse-lambert": "MIT",
    "amandaghassaei/FluidSimulation": "MIT",
    "skeeto/webgl-game-of-life": "Unlicense",
    "evanw/webgl-water": "MIT",
}

_COMMIT_CACHE: dict[str, str] = {}


def repo_dir(repo: str) -> Path:
    return OSS_SHADER_ROOT / repo.replace("/", "__")


def get_repo_commit(repo: str) -> str:
    if repo in _COMMIT_CACHE:
        return _COMMIT_CACHE[repo]
    d = repo_dir(repo)
    sha = "unknown"
    if d.exists():
        res = subprocess.run(
            ["git", "-C", str(d), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
    _COMMIT_CACHE[repo] = sha
    return sha


def read_oss_file(repo: str, rel_path: str) -> str:
    p = repo_dir(repo) / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Missing OSS file {repo}/{rel_path} at {p}")
    return p.read_text(encoding="utf-8", errors="ignore")


def strip_glslify_pragmas(src: str) -> str:
    lines = []
    for line in src.splitlines():
        if re.match(r"^\s*#pragma\s+glslify\b", line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def resolve_lygia_includes(rel_path: str, *, _seen: set[Path] | None = None) -> str:
    """Resolve `#include "..."` directives from `patriciogonzalezvivo/lygia` into self-contained WebGL2 GLSL."""
    root = repo_dir("patriciogonzalezvivo/lygia").resolve()
    target = (root / rel_path).resolve()
    if _seen is None:
        _seen = set()
    if target in _seen:
        return ""
    _seen.add(target)
    raw = target.read_text(encoding="utf-8", errors="ignore")
    out_lines: list[str] = []
    for line in raw.splitlines():
        m = re.match(r'^\s*#include\s+"([^"]+)"\s*$', line)
        if m:
            inc_rel = m.group(1)
            inc_path = (target.parent / inc_rel).resolve()
            if not inc_path.exists():
                inc_path = (root / inc_rel.lstrip("/")).resolve()
            if inc_path.exists():
                sub_rel = inc_path.relative_to(root).as_posix()
                resolved = resolve_lygia_includes(sub_rel, _seen=_seen)
                if resolved:
                    out_lines.append(resolved)
                continue
        # Normalize WebGL1 texture2D -> WebGL2 texture inside lygia helpers
        if "texture2D(" in line and "#define" not in line:
            line = line.replace("texture2D(", "texture(")
        out_lines.append(line)
    return "\n".join(out_lines)


def clean_glsl_comments(src: str) -> str:
    """Remove bulky license block headers while keeping concise real OSS code."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    lines = [ln for ln in src.splitlines() if ln.strip() != ""]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Deterministic Input Reference Scenes (`u_tex0`) for Post-Processing Shaders
# ---------------------------------------------------------------------------

INPUT_SCENES_GLSL: dict[str, str] = {
    "hdr_spheres": """#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    // Rich HDR gradient backdrop + geometric color spheres + sharp grid lines
    vec3 sky = mix(vec3(0.08, 0.14, 0.32), vec3(1.85, 0.72, 0.25), pow(clamp(1.0 - uv.y, 0.0, 1.0), 1.4));
    vec3 col = sky;
    // Subtle checkerboard floor
    if (p.y < -0.25) {
        vec2 g = floor(vec2(p.x / (-p.y), 1.0 / (-p.y)) * 3.0);
        float chk = mod(g.x + g.y, 2.0);
        col = mix(vec3(0.15, 0.18, 0.22), vec3(0.88, 0.85, 0.78), chk);
    }
    // 3 lit spheres with high-contrast colors & specular highlights (great for tonemap/blur/edge/dither)
    vec3 centers[3];
    centers[0] = vec3(-0.45, 0.15, 0.34);
    centers[1] = vec3( 0.42, 0.20, 0.30);
    centers[2] = vec3( 0.02,-0.12, 0.28);
    vec3 albedos[3];
    albedos[0] = vec3(0.95, 0.22, 0.18);
    albedos[1] = vec3(0.16, 0.78, 0.88);
    albedos[2] = vec3(0.96, 0.82, 0.20);
    vec3 L = normalize(vec3(0.6, 0.75, 0.8));
    for (int i = 0; i < 3; i++) {
        vec2 d = p - centers[i].xy;
        float r = centers[i].z;
        float r2 = dot(d, d);
        if (r2 < r * r) {
            float z = sqrt(r * r - r2);
            vec3 N = normalize(vec3(d, z));
            float diff = max(dot(N, L), 0.0);
            vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
            float spec = pow(max(dot(N, H), 0.0), 28.0);
            col = albedos[i] * (0.18 + 1.15 * diff) + vec3(1.6) * spec;
        }
    }
    fragColor = vec4(col, 1.0);
}
""",
    "geometric_studio": """#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    vec3 col = mix(vec3(0.10, 0.12, 0.20), vec3(0.24, 0.32, 0.48), uv.y);
    // Diagonal color stripes
    float band = sin((uv.x * 5.0 + uv.y * 3.0) * 3.14159);
    col += 0.08 * vec3(band, -band * 0.5, 0.5 * band);
    // Crisp rotated box
    float a = 0.45;
    mat2 R = mat2(cos(a), -sin(a), sin(a), cos(a));
    vec2 q = abs(R * (p - vec2(-0.32, 0.12))) - vec2(0.26, 0.22);
    float dBox = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    if (dBox < 0.0) {
        col = mix(vec3(0.92, 0.36, 0.16), vec3(0.98, 0.78, 0.24), clamp(uv.x * 1.4, 0.0, 1.0));
    }
    // Crisp ring + inner disc
    float dCirc = length(p - vec2(0.36, -0.08));
    if (dCirc < 0.34) {
        col = mix(vec3(0.12, 0.72, 0.64), vec3(0.18, 0.35, 0.88), dCirc / 0.34);
    }
    if (abs(dCirc - 0.34) < 0.03) {
        col = vec3(0.96, 0.96, 0.98);
    }
    // High-contrast vertical bars at bottom for edge/halftone/pixelation clarity
    if (uv.y < 0.22) {
        float stripe = step(0.5, fract(uv.x * 10.0));
        col = mix(vec3(0.12, 0.14, 0.18), vec3(0.92, 0.88, 0.80), stripe);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
""",
    "color_wheel_grid": """#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
vec3 hsv2rgb_local(vec3 c) {
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    float ang = atan(p.y, p.x) / 6.2831853 + 0.5;
    vec3 col = hsv2rgb_local(vec3(ang, clamp(r * 1.1, 0.0, 1.0), 0.92 - 0.35 * smoothstep(0.65, 1.15, r)));
    vec2 g = abs(fract(uv * 8.0) - 0.5);
    float line = 1.0 - smoothstep(0.45, 0.49, max(g.x, g.y));
    col = mix(vec3(0.08, 0.09, 0.12), col, 0.85 + 0.15 * line);
    if (r < 0.22) {
        col = vec3(0.95 * (1.0 - r * 1.5));
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
""",
}

# ---------------------------------------------------------------------------
# Persistent Headless Chrome 133 SwiftShader WebGL2 Worker
# ---------------------------------------------------------------------------

_WEBGL2_RUNNER_HTML = r"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Wave28B WebGL2 Worker</title></head>
<body style="margin:0;background:#000;">
<canvas id="c" width="256" height="256"></canvas>
<script>
const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl2', {
  preserveDrawingBuffer: true,
  antialias: false,
  alpha: false,
  depth: false,
  stencil: false,
});

const EXT_FLOAT = gl ? gl.getExtension('EXT_color_buffer_float') : null;
const EXT_HALF = gl ? gl.getExtension('EXT_color_buffer_half_float') : null;
const EXT_LIN = gl ? gl.getExtension('OES_texture_float_linear') : null;

const FULLSCREEN_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

let quadBuf = null;
let quadVao = null;
if (gl) {
  quadVao = gl.createVertexArray();
  gl.bindVertexArray(quadVao);
  quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
}

function compileProgram(fsSource) {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs, FULLSCREEN_VS);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(vs) || 'vertex shader compile error';
    gl.deleteShader(vs);
    return { ok: false, stage: 'vertex', log };
  }
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs, fsSource);
  gl.compileShader(fs);
  const fsLog = (gl.getShaderInfoLog(fs) || '').trim();
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return { ok: false, stage: 'fragment', log: fsLog || 'fragment shader compile error' };
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.bindAttribLocation(prog, 0, 'a_pos');
  gl.linkProgram(prog);
  const progLog = (gl.getProgramInfoLog(prog) || '').trim();
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return { ok: false, stage: 'link', log: progLog || 'program link error' };
  }
  return { ok: true, prog, log: [fsLog, progLog].filter(Boolean).join('\n') };
}

function createFBO(w, h, useFloat, useLinear, wrapClamp) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  const filter = useLinear ? gl.LINEAR : gl.NEAREST;
  const wrap = wrapClamp ? gl.CLAMP_TO_EDGE : gl.REPEAT;
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  if (useFloat && EXT_FLOAT) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteFramebuffer(fb);
    gl.deleteTexture(tex);
    throw new Error('FBO incomplete: 0x' + status.toString(16));
  }
  return { tex, fb };
}

function deleteFBO(fbo) {
  if (!fbo) return;
  gl.deleteFramebuffer(fbo.fb);
  gl.deleteTexture(fbo.tex);
}

function drawQuad() {
  gl.bindVertexArray(quadVao);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.bindVertexArray(null);
}

function setCommonUniforms(prog, w, h, uTime, extraUniforms) {
  const locRes = gl.getUniformLocation(prog, 'u_resolution');
  if (locRes) gl.uniform2f(locRes, w, h);
  const locTexel = gl.getUniformLocation(prog, 'u_texel');
  if (locTexel) gl.uniform2f(locTexel, 1.0 / w, 1.0 / h);
  const locTime = gl.getUniformLocation(prog, 'u_time');
  if (locTime) gl.uniform1f(locTime, uTime);
  if (extraUniforms) {
    for (const [k, v] of Object.entries(extraUniforms)) {
      const loc = gl.getUniformLocation(prog, k);
      if (!loc) continue;
      if (typeof v === 'number') gl.uniform1f(loc, v);
      else if (Array.isArray(v) && v.length === 2) gl.uniform2f(loc, v[0], v[1]);
      else if (Array.isArray(v) && v.length === 3) gl.uniform3f(loc, v[0], v[1], v[2]);
      else if (Array.isArray(v) && v.length === 4) gl.uniform4f(loc, v[0], v[1], v[2], v[3]);
    }
  }
}

function renderSinglePass(job) {
  const w = job.width || 256;
  const h = job.height || 256;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const compiled = compileProgram(job.glsl);
  if (!compiled.ok) {
    return {
      ok: false,
      compiled: false,
      stage: compiled.stage,
      compiler_log: compiled.log,
      png_b64: null,
    };
  }
  let sceneFbo = null;
  try {
    if (job.input_scene_glsl) {
      const sc = compileProgram(job.input_scene_glsl);
      if (!sc.ok) {
        gl.deleteProgram(compiled.prog);
        return { ok: false, compiled: false, stage: 'input_scene', compiler_log: sc.log, png_b64: null };
      }
      sceneFbo = createFBO(w, h, true, true, true);
      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fb);
      gl.viewport(0, 0, w, h);
      gl.useProgram(sc.prog);
      setCommonUniforms(sc.prog, w, h, job.u_time || 0.0, null);
      drawQuad();
      gl.deleteProgram(sc.prog);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(compiled.prog);
    setCommonUniforms(compiled.prog, w, h, job.u_time || 0.0, job.uniforms || null);
    if (sceneFbo) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
      const locTex0 = gl.getUniformLocation(compiled.prog, 'u_tex0');
      if (locTex0) gl.uniform1i(locTex0, 0);
    }
    drawQuad();
    gl.finish();
    const dataUrl = canvas.toDataURL('image/png');
    const b64 = dataUrl.split(',')[1];
    return {
      ok: true,
      compiled: true,
      stage: 'ok',
      compiler_log: compiled.log,
      png_b64: b64,
    };
  } finally {
    deleteFBO(sceneFbo);
    gl.deleteProgram(compiled.prog);
  }
}

function renderMultiframeSim(job) {
  const w = job.width || 256;
  const h = job.height || 256;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const initRes = compileProgram(job.init_glsl);
  if (!initRes.ok) {
    return { ok: false, compiled: false, stage: 'init', compiler_log: initRes.log, png_b64: null, snapshots: {} };
  }
  const stepRes = compileProgram(job.step_glsl);
  if (!stepRes.ok) {
    gl.deleteProgram(initRes.prog);
    return { ok: false, compiled: false, stage: stepRes.stage, compiler_log: stepRes.log, png_b64: null, snapshots: {} };
  }
  const dispRes = compileProgram(job.display_glsl);
  if (!dispRes.ok) {
    gl.deleteProgram(initRes.prog);
    gl.deleteProgram(stepRes.prog);
    return { ok: false, compiled: false, stage: 'display', compiler_log: dispRes.log, png_b64: null, snapshots: {} };
  }

  const useFloat = job.use_float !== false;
  const useLinear = job.use_linear !== false;
  const wrapClamp = !!job.wrap_clamp;
  let fboA = null, fboB = null;
  try {
    fboA = createFBO(w, h, useFloat, useLinear, wrapClamp);
    fboB = createFBO(w, h, useFloat, useLinear, wrapClamp);

    // Initialize state into fboA (t=0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboA.fb);
    gl.viewport(0, 0, w, h);
    gl.useProgram(initRes.prog);
    setCommonUniforms(initRes.prog, w, h, 0.0, job.init_uniforms || null);
    drawQuad();

    const steps = Math.max(0, job.num_steps || 20);
    const snapSet = new Set(job.snapshot_steps || [steps]);
    const snapshots = {};

    function captureDisplay(srcTex, stepIdx) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, w, h);
      gl.useProgram(dispRes.prog);
      setCommonUniforms(dispRes.prog, w, h, stepIdx, job.display_uniforms || null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      const locState = gl.getUniformLocation(dispRes.prog, 'u_state');
      if (locState) gl.uniform1i(locState, 0);
      drawQuad();
      gl.finish();
      return canvas.toDataURL('image/png').split(',')[1];
    }

    let readFbo = fboA;
    let writeFbo = fboB;
    if (snapSet.has(0)) {
      snapshots['0'] = captureDisplay(readFbo.tex, 0);
    }

    for (let s = 1; s <= steps; s++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, writeFbo.fb);
      gl.viewport(0, 0, w, h);
      gl.useProgram(stepRes.prog);
      setCommonUniforms(stepRes.prog, w, h, s, job.step_uniforms || null);
      const locStep = gl.getUniformLocation(stepRes.prog, 'u_step');
      if (locStep) gl.uniform1f(locStep, s);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, readFbo.tex);
      const locState = gl.getUniformLocation(stepRes.prog, 'u_state');
      if (locState) gl.uniform1i(locState, 0);
      drawQuad();
      const tmp = readFbo;
      readFbo = writeFbo;
      writeFbo = tmp;
      if (snapSet.has(s)) {
        snapshots[String(s)] = captureDisplay(readFbo.tex, s);
      }
    }

    const finalPng = snapshots[String(steps)] || captureDisplay(readFbo.tex, steps);
    return {
      ok: true,
      compiled: true,
      stage: 'ok',
      compiler_log: stepRes.log,
      png_b64: finalPng,
      snapshots,
    };
  } catch (err) {
    return {
      ok: false,
      compiled: false,
      stage: 'runtime',
      compiler_log: String(err && err.message ? err.message : err),
      png_b64: null,
      snapshots: {},
    };
  } finally {
    deleteFBO(fboA);
    deleteFBO(fboB);
    gl.deleteProgram(initRes.prog);
    gl.deleteProgram(stepRes.prog);
    gl.deleteProgram(dispRes.prog);
  }
}

async function mainLoop() {
  if (!gl) {
    await fetch('/ready', { method: 'POST', body: JSON.stringify({ ok: false, error: 'no_webgl2' }) });
    return;
  }
  await fetch('/ready', {
    method: 'POST',
    body: JSON.stringify({
      ok: true,
      version: gl.getParameter(gl.VERSION),
      ext_float: !!EXT_FLOAT,
      ext_half: !!EXT_HALF,
      ext_lin: !!EXT_LIN,
    }),
  });
  while (true) {
    let resp;
    try {
      resp = await fetch('/next');
    } catch (e) {
      break;
    }
    if (!resp.ok) break;
    const job = await resp.json();
    if (job.cmd === 'quit') break;
    let out;
    try {
      if (job.mode === 'multiframe_sim') {
        out = renderMultiframeSim(job);
      } else {
        out = renderSinglePass(job);
      }
    } catch (e) {
      out = { ok: false, compiled: false, stage: 'exception', compiler_log: String(e), png_b64: null };
    }
    out.job_id = job.job_id;
    await fetch('/result', { method: 'POST', body: JSON.stringify(out) });
  }
}
mainLoop();
</script>
</body>
</html>
"""


class WebGL2RenderWorker:
    """Persistent headless Chrome 133 SwiftShader WebGL2 shader & ping-pong FBO worker."""

    def __init__(self, *, timeout_sec: float = 25.0) -> None:
        self.timeout_sec = float(timeout_sec)
        self._lock = threading.Lock()
        self._job_q: queue.Queue[dict[str, Any]] = queue.Queue()
        self._result_events: dict[str, threading.Event] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._ready_ev = threading.Event()
        self._ready_info: dict[str, Any] = {}
        self._server: http.server.ThreadingHTTPServer | None = None
        self._srv_thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._job_seq = 0
        self._closed = False
        self._start()

    def _start(self) -> None:
        worker = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/":
                    body = _WEBGL2_RUNNER_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/next":
                    try:
                        job = worker._job_q.get(timeout=15.0)
                    except queue.Empty:
                        job = {"cmd": "noop"}
                    if job.get("cmd") == "noop":
                        # Keep polling cleanly without returning noop to JS
                        while True:
                            try:
                                job = worker._job_q.get(timeout=15.0)
                                break
                            except queue.Empty:
                                if worker._closed:
                                    job = {"cmd": "quit"}
                                    break
                    body = json.dumps(job).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/ready":
                    worker._ready_info = payload
                    worker._ready_ev.set()
                elif self.path == "/result":
                    jid = str(payload.get("job_id", ""))
                    worker._results[jid] = payload
                    ev = worker._result_events.get(jid)
                    if ev is not None:
                        ev.set()
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        port = self._server.server_address[1]
        self._srv_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._srv_thread.start()

        self._tmp_dir = tempfile.TemporaryDirectory(prefix="wave28b_webgl2_", ignore_cleanup_errors=True)
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-first-run",
            f"--user-data-dir={self._tmp_dir.name}",
            f"http://127.0.0.1:{port}/",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not self._ready_ev.wait(timeout=self.timeout_sec):
            self.close()
            raise RuntimeError("Headless Chrome WebGL2 worker failed to initialize within timeout")
        if not self._ready_info.get("ok"):
            info = dict(self._ready_info)
            self.close()
            raise RuntimeError(f"WebGL2 context unavailable: {info}")

    def _restart(self) -> None:
        self.close()
        self._closed = False
        self._ready_ev.clear()
        self._ready_info = {}
        self._job_q = queue.Queue()
        self._result_events.clear()
        self._results.clear()
        self._start()

    def _submit(self, job: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._closed or (self._proc is not None and self._proc.poll() is not None):
                self._restart()
            self._job_seq += 1
            jid = f"j{self._job_seq}"
            job["job_id"] = jid
            ev = threading.Event()
            self._result_events[jid] = ev
            self._job_q.put(job)
            ok = ev.wait(timeout=self.timeout_sec)
            self._result_events.pop(jid, None)
            if not ok:
                self._restart()
                return {
                    "ok": False,
                    "compiled": False,
                    "stage": "timeout",
                    "compiler_log": f"WebGL2 render timed out after {self.timeout_sec}s",
                    "png_b64": None,
                }
            return self._results.pop(jid)

    def render_single_pass(
        self,
        glsl_source: str,
        *,
        width: int = DEFAULT_RENDER_SIZE,
        height: int = DEFAULT_RENDER_SIZE,
        u_time: float = 1.5,
        input_scene: str | None = None,
        uniforms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        job: dict[str, Any] = {
            "mode": "single_pass",
            "glsl": glsl_source,
            "width": int(width),
            "height": int(height),
            "u_time": float(u_time),
            "uniforms": uniforms or {},
        }
        if input_scene:
            if input_scene not in INPUT_SCENES_GLSL:
                raise ValueError(f"Unknown input_scene: {input_scene!r}")
            job["input_scene_glsl"] = INPUT_SCENES_GLSL[input_scene]
        res = self._submit(job)
        if res.get("ok") and res.get("png_b64"):
            png_bytes = base64.b64decode(res["png_b64"])
            with Image.open(io.BytesIO(png_bytes)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            res["image"] = arr
            res["png_bytes"] = png_bytes
        else:
            res["image"] = None
            res["png_bytes"] = None
        return res

    def render_multiframe_sim(
        self,
        *,
        init_glsl: str,
        step_glsl: str,
        display_glsl: str,
        num_steps: int = 20,
        snapshot_steps: list[int] | None = None,
        width: int = DEFAULT_RENDER_SIZE,
        height: int = DEFAULT_RENDER_SIZE,
        use_float: bool = True,
        use_linear: bool = True,
        wrap_clamp: bool = False,
        step_uniforms: dict[str, Any] | None = None,
        init_uniforms: dict[str, Any] | None = None,
        display_uniforms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        snaps = snapshot_steps if snapshot_steps is not None else [0, max(1, num_steps // 2), num_steps]
        job = {
            "mode": "multiframe_sim",
            "init_glsl": init_glsl,
            "step_glsl": step_glsl,
            "display_glsl": display_glsl,
            "num_steps": int(num_steps),
            "snapshot_steps": [int(s) for s in snaps],
            "width": int(width),
            "height": int(height),
            "use_float": bool(use_float),
            "use_linear": bool(use_linear),
            "wrap_clamp": bool(wrap_clamp),
            "step_uniforms": step_uniforms or {},
            "init_uniforms": init_uniforms or {},
            "display_uniforms": display_uniforms or {},
        }
        res = self._submit(job)
        if res.get("ok") and res.get("png_b64"):
            png_bytes = base64.b64decode(res["png_b64"])
            with Image.open(io.BytesIO(png_bytes)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            res["image"] = arr
            res["png_bytes"] = png_bytes
            snap_imgs: dict[int, np.ndarray] = {}
            for k, b64 in (res.get("snapshots") or {}).items():
                pb = base64.b64decode(b64)
                with Image.open(io.BytesIO(pb)) as im:
                    snap_imgs[int(k)] = np.asarray(im.convert("RGB"), dtype=np.uint8)
            res["snapshot_images"] = snap_imgs
        else:
            res["image"] = None
            res["png_bytes"] = None
            res["snapshot_images"] = {}
        return res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._job_q.put_nowait({"cmd": "quit"})
        except Exception:
            pass
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except Exception:
                pass
            self._tmp_dir = None


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_WORKER: WebGL2RenderWorker | None = None


def get_webgl2_worker() -> WebGL2RenderWorker:
    global _SINGLETON_WORKER
    with _SINGLETON_LOCK:
        if _SINGLETON_WORKER is None or _SINGLETON_WORKER._closed:
            _SINGLETON_WORKER = WebGL2RenderWorker()
            atexit.register(_shutdown_singleton_worker)
        return _SINGLETON_WORKER


def _shutdown_singleton_worker() -> None:
    global _SINGLETON_WORKER
    if _SINGLETON_WORKER is not None:
        _SINGLETON_WORKER.close()
        _SINGLETON_WORKER = None


# ---------------------------------------------------------------------------
# Image Metrics, Strips & GLSL Extraction
# ---------------------------------------------------------------------------


def compute_image_metrics(target_img: np.ndarray | Path | str, cand_img: np.ndarray | Path | str) -> dict[str, float]:
    t_u8 = vl._to_rgb_uint8(target_img)
    c_u8 = vl._to_rgb_uint8(cand_img)
    if c_u8.shape[:2] != t_u8.shape[:2]:
        c_u8 = vl._resize_u8(c_u8, t_u8.shape[1], t_u8.shape[0])
    tf = t_u8.astype(np.float32) / 255.0
    cf = c_u8.astype(np.float32) / 255.0
    l1 = float(np.mean(np.abs(cf - tf)))
    rmse = float(np.sqrt(np.mean((cf - tf) ** 2)))
    ssim = float(w23.compute_ssim(Image.fromarray(t_u8, mode="RGB"), Image.fromarray(c_u8, mode="RGB")))
    cand_std = float(np.std(cf))
    target_std = float(np.std(tf))
    return {
        "ssim": round(ssim, 6),
        "l1": round(l1, 6),
        "rmse": round(rmse, 6),
        "cand_std": round(cand_std, 6),
        "target_std": round(target_std, 6),
    }


def make_sim_strip_png(
    frames: list[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    panel_dim: int = 192,
    border: int = 2,
) -> Path:
    """Create a horizontal evolution strip PNG (`t=0 | t=mid | t=final`)."""
    n = len(frames)
    assert n >= 1
    out_w = n * panel_dim + (n + 1) * border
    out_h = panel_dim + 2 * border
    canvas = Image.new("RGB", (out_w, out_h), (205, 210, 220))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(frames):
        u8 = vl._resize_u8(vl._to_rgb_uint8(arr), panel_dim, panel_dim)
        x0 = border + idx * (panel_dim + border)
        y0 = border
        canvas.paste(Image.fromarray(u8, mode="RGB"), (x0, y0))
        vl._draw_label_pill(draw, x0 + 5, y0 + 5, label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def make_sim_debug_sheet_png(
    target_frames: list[tuple[str, np.ndarray]],
    buggy_frames: list[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    panel_dim: int = 176,
    border: int = 2,
) -> Path:
    """Create a 2-row evolution comparison sheet: row 1 = TARGET `t=0..t=N`, row 2 = BUGGY `t=0..t=N`."""
    n = len(target_frames)
    assert n == len(buggy_frames) and n >= 1
    out_w = n * panel_dim + (n + 1) * border
    out_h = 2 * panel_dim + 3 * border
    canvas = Image.new("RGB", (out_w, out_h), (205, 210, 220))
    draw = ImageDraw.Draw(canvas)
    for row_i, row_frames in enumerate((target_frames, buggy_frames)):
        y0 = border + row_i * (panel_dim + border)
        for col_i, (label, arr) in enumerate(row_frames):
            u8 = vl._resize_u8(vl._to_rgb_uint8(arr), panel_dim, panel_dim)
            x0 = border + col_i * (panel_dim + border)
            canvas.paste(Image.fromarray(u8, mode="RGB"), (x0, y0))
            vl._draw_label_pill(draw, x0 + 5, y0 + 5, label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def extract_glsl_code(text: str) -> str:
    """Extract `#version 300 es` GLSL shader code from raw text or fenced markdown."""
    if not text:
        return ""
    s = str(text).strip()
    # Prefer explicitly tagged glsl/frag/shader code fence
    m = re.search(r"```(?:glsl|frag|fragment|essl|c|shader)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        candidate = m.group(1).strip()
        if candidate:
            return candidate
    # Otherwise look for `#version 300 es` onward
    idx = s.find("#version")
    if idx >= 0:
        return s[idx:].strip()
    return s


def _extract_final_assistant_text(row: dict[str, Any]) -> str:
    for msg in reversed(row.get("messages") or []):
        if msg.get("role") == "assistant":
            return vl._extract_text_from_message_or_str(msg)
    return ""


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier (`verify_wave28b_prediction`)
# ---------------------------------------------------------------------------

WAVE28B_VERIFIER_KINDS = frozenset({"glsl_shader_render", "glsl_sim_debug", "glsl_vloop_refine"})

_PRELOAD_NOISE_FN_NAMES = frozenset(
    {
        "cnoise",
        "snoise",
        "snoise2",
        "snoise3",
        "gnoise",
        "gnoise3",
        "pnoise",
        "cellular",
        "psrdnoise",
        "curlNoise",
        "curl",
        "fbm",
        "voronoi",
        "worley",
        "worley2",
        "mod289",
        "permute",
    }
)


def extract_preloaded_noise_helper(gold_glsl: str) -> tuple[str, list[str]]:
    """Extract the upstream OSS pseudorandom noise library block (between GLSL header and `void main()`)
    along with its public entry-point signatures, excluding any local `ramp3` color-ramp helper.
    """
    lines = gold_glsl.splitlines()
    header_end = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(("#version ", "precision ", "uniform ", "out ", "#define SAMPLER_")):
            header_end = i + 1
    main_idx = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*void\s+main\s*\(", ln):
            main_idx = i
            break
    if main_idx is None or main_idx <= header_end:
        return "", []

    helper = "\n".join(lines[header_end:main_idx]).strip()
    # Strip any local `vec3 ramp3(...) { ... }` helper so color-ramp composition stays the model's task
    helper = re.sub(r"\n?vec3\s+ramp3\s*\([^)]*\)\s*\{[^}]*\}\s*", "\n", helper, flags=re.S).strip()

    sig_re = re.compile(
        r"^\s*((?:float|vec2|vec3|vec4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\))\s*(?:\{|$)",
        flags=re.M,
    )
    public_sigs: list[str] = []
    seen_sigs: set[str] = set()
    for m in sig_re.finditer(helper):
        sig = re.sub(r"\s+", " ", m.group(1)).strip()
        fname = m.group(2)
        if fname in _PRELOAD_NOISE_FN_NAMES and fname not in ("mod289", "permute"):
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                public_sigs.append(sig + ";")
    return helper, public_sigs


def format_preloaded_helper_note(oss_repo: str, sigs: list[str]) -> str:
    if not sigs:
        return ""
    sig_lines = "\n".join(f"  `{s}`" for s in sigs)
    return (
        f"Preloaded OSS noise library (`{oss_repo}`): the exact upstream noise helper functions below "
        "are ALREADY preloaded into the WebGL2 shader runtime — call them directly inside `void main()` "
        "without re-declaring their permutation/hash internals (re-declaring them is also accepted):\n"
        f"{sig_lines}"
    )


def inject_preloaded_helper(glsl_code: str, helper_glsl: str) -> str:
    """Prepend `helper_glsl` right after the GLSL header if the candidate shader does not already define it."""
    if not helper_glsl or not helper_glsl.strip():
        return glsl_code

    # Check if the candidate already declares any of the primary noise helper functions
    helper_fns = set(
        re.findall(
            r"^\s*(?:float|vec2|vec3|vec4|int|mat2|mat3|mat4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            helper_glsl,
            flags=re.M,
        )
    )
    check_fns = (helper_fns & _PRELOAD_NOISE_FN_NAMES) or helper_fns
    for fn in check_fns:
        if re.search(
            rf"^\s*(?:float|vec2|vec3|vec4|int|mat2|mat3|mat4)\s+{re.escape(fn)}\s*\(",
            glsl_code,
            flags=re.M,
        ):
            return glsl_code

    lines = glsl_code.splitlines()
    insert_idx = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith(("#version ", "precision ", "uniform ", "out ", "in ", "#define ", "#extension ")):
            insert_idx = i + 1
            continue
        break
    return "\n".join(lines[:insert_idx] + ["", helper_glsl.strip(), ""] + lines[insert_idx:])


def _render_for_verifier(glsl_code: str, verifier: dict[str, Any]) -> dict[str, Any]:
    preloaded = str(verifier.get("preloaded_helper_glsl") or "")
    if preloaded:
        glsl_code = inject_preloaded_helper(glsl_code, preloaded)
    worker = get_webgl2_worker()
    mode = str(verifier.get("render_mode") or "single_pass")
    size = int(verifier.get("render_size", DEFAULT_RENDER_SIZE))
    if mode == "multiframe_sim":
        sim_cfg = verifier["sim_config"]
        return worker.render_multiframe_sim(
            init_glsl=sim_cfg["init_glsl"],
            step_glsl=glsl_code,
            display_glsl=sim_cfg["display_glsl"],
            num_steps=int(sim_cfg.get("num_steps", 20)),
            snapshot_steps=[int(sim_cfg.get("num_steps", 20))],
            width=size,
            height=size,
            use_float=bool(sim_cfg.get("use_float", True)),
            use_linear=bool(sim_cfg.get("use_linear", True)),
            wrap_clamp=bool(sim_cfg.get("wrap_clamp", False)),
            step_uniforms=sim_cfg.get("step_uniforms"),
            init_uniforms=sim_cfg.get("init_uniforms"),
            display_uniforms=sim_cfg.get("display_uniforms"),
        )
    return worker.render_single_pass(
        glsl_code,
        width=size,
        height=size,
        u_time=float(verifier.get("u_time", 1.5)),
        input_scene=verifier.get("input_scene"),
        uniforms=verifier.get("uniforms"),
    )


def verify_wave28b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically verify any Wave 28B prediction across all 3 verifier kinds:
      - `glsl_shader_render` (SSIM >= 0.90, L1 <= 0.08, compile-clean)
      - `glsl_sim_debug`     (SSIM >= 0.94, L1 <= 0.04, compile-clean)
      - `glsl_vloop_refine`  (SSIM >= 0.90, L1 <= 0.08, compile-clean)
    """
    verifier = row["verifier"]
    kind = str(verifier.get("kind") or "")
    if kind not in WAVE28B_VERIFIER_KINDS:
        raise ValueError(f"Unsupported Wave 28B verifier kind: {kind!r}")

    raw_text = _extract_final_assistant_text(row) if pred_text is None else str(pred_text)
    glsl_code = extract_glsl_code(raw_text)
    if not glsl_code or "void main" not in glsl_code:
        return {
            "passed": False,
            "score": 0.0,
            "compiled": False,
            "compiler_log": "Missing GLSL fragment shader (`void main()` not found).",
            "ssim": 0.0,
            "l1": 1.0,
            "error": "missing_glsl_main",
        }

    render_res = _render_for_verifier(glsl_code, verifier)
    if not render_res.get("ok") or render_res.get("image") is None:
        return {
            "passed": False,
            "score": 0.0,
            "compiled": False,
            "stage": str(render_res.get("stage") or "fragment"),
            "compiler_log": str(render_res.get("compiler_log") or "GLSL compile/link failed"),
            "ssim": 0.0,
            "l1": 1.0,
            "error": "glsl_compile_error",
        }

    gt_path = w23.resolve_repo_path(verifier["target_png"])
    metrics = compute_image_metrics(gt_path, render_res["image"])
    min_ssim = float(verifier.get("min_ssim", 0.94 if kind == "glsl_sim_debug" else 0.90))
    max_l1 = float(verifier.get("max_l1", 0.04 if kind == "glsl_sim_debug" else 0.08))

    ssim = metrics["ssim"]
    l1 = metrics["l1"]
    passed = bool(ssim >= min_ssim and l1 <= max_l1)
    # Graded partial credit in [0, 1]
    score = max(0.0, min(1.0, 0.65 * max(ssim, 0.0) + 0.35 * max(0.0, 1.0 - l1 * 2.5)))
    if passed:
        score = max(score, 0.95)
        if ssim >= 0.999 and l1 <= 0.001:
            score = 1.0

    return {
        "passed": passed,
        "score": round(float(score), 6),
        "compiled": True,
        "compiler_log": str(render_res.get("compiler_log") or ""),
        "ssim": ssim,
        "l1": l1,
        "rmse": metrics["rmse"],
        "cand_std": metrics["cand_std"],
        "target_std": metrics["target_std"],
        "min_ssim": min_ssim,
        "max_l1": max_l1,
    }


# ---------------------------------------------------------------------------
# `render_shader` Visual-Feedback Tool & `ShaderLoopEnv` (VisualLoopEnv-compatible)
# ---------------------------------------------------------------------------

RENDER_SHADER_TOOL_SPEC: dict[str, Any] = {
    "name": "render_shader",
    "arg_key": "glsl_code",
    "description": (
        "Compile and render candidate `#version 300 es` GLSL fragment shader code in headless Chrome WebGL2 "
        "(SwiftShader) at 256x256. On compile/link error, returns exact `gl.getShaderInfoLog` / `gl.getProgramInfoLog`. "
        "On success, compares against the target (`TARGET | CANDIDATE | 3x DIFF`) and returns `ssim`, `l1`, "
        "`diagnostics` (`quadrant_l1`, `top_colors_target`, `top_colors_cand`, `centroid_shift_xy`), and `passed`."
    ),
    "extra_note": (
        "Always start with `#version 300 es` and `precision highp float;`, declare `out vec4 fragColor;`, "
        "use `texture(...)` instead of WebGL1 `texture2D(...)`, and avoid implicit int-to-float conversions."
    ),
}


def format_shader_tool_contract(*, max_turns: int = 4) -> str:
    spec = RENDER_SHADER_TOOL_SPEC
    return (
        f"Visual shader inspection tool available (up to {max_turns - 1} render checks before your final answer):\n"
        f"- `{spec['name']}({spec['arg_key']})`: {spec['description']}\n"
        f"{spec['extra_note']}\n"
        "To compile and inspect a draft, emit ONLY a tool call block:\n"
        f"{vl.TOOL_CALL_OPEN}\n"
        f'{{"name": "render_shader", "arguments": {{"glsl_code": "..."}}}}\n'
        f"{vl.TOOL_CALL_CLOSE}\n"
        "After inspecting the returned compiler log or `TARGET | CANDIDATE | 3x DIFF` comparison image and metrics, "
        "either call `render_shader` again to verify a fix or output ONLY the final verified `#version 300 es` GLSL shader without `<tool_call>`."
    )


def render_shader(
    glsl_code: str,
    verifier: dict[str, Any],
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Compile + render a candidate GLSL fragment shader in Chrome WebGL2, returning either:
      - real `gl.getShaderInfoLog` / `gl.getProgramInfoLog` on compilation error, OR
      - a real `TARGET | CANDIDATE | 3x DIFF` comparison PNG + SSIM/L1/quadrant/palette diagnostics.
    """
    code = extract_glsl_code(glsl_code)
    if not code or "void main" not in code:
        return {
            "image_path": None,
            "compiled": False,
            "stage": "parse",
            "compiler_log": "Missing GLSL fragment shader (`void main()` not found).",
            "ssim": 0.0,
            "l1": 1.0,
            "score": 0.0,
            "passed": False,
            "error": "missing_glsl_main",
        }

    render_res = _render_for_verifier(code, verifier)
    if not render_res.get("ok") or render_res.get("image") is None:
        return {
            "image_path": None,
            "compiled": False,
            "stage": str(render_res.get("stage") or "fragment"),
            "compiler_log": str(render_res.get("compiler_log") or "GLSL compile/link failed"),
            "ssim": 0.0,
            "l1": 1.0,
            "score": 0.0,
            "passed": False,
            "error": "glsl_compile_error",
        }

    gt_path = w23.resolve_repo_path(verifier["target_png"])
    cand_img = render_res["image"]
    metrics = compute_image_metrics(gt_path, cand_img)
    diag = vl.compute_visual_diagnostics(gt_path, cand_img, include_palette=True)
    size = int(verifier.get("render_size", DEFAULT_RENDER_SIZE))
    vl.make_comparison_png(gt_path, cand_img, out_path, max_panel_dim=size)

    kind = str(verifier.get("kind") or "glsl_vloop_refine")
    min_ssim = float(verifier.get("min_ssim", 0.94 if kind == "glsl_sim_debug" else 0.90))
    max_l1 = float(verifier.get("max_l1", 0.04 if kind == "glsl_sim_debug" else 0.08))
    ssim = metrics["ssim"]
    l1 = metrics["l1"]
    passed = bool(ssim >= min_ssim and l1 <= max_l1)
    score = max(0.0, min(1.0, 0.65 * max(ssim, 0.0) + 0.35 * max(0.0, 1.0 - l1 * 2.5)))
    if passed:
        score = max(score, 0.95)
        if ssim >= 0.999 and l1 <= 0.001:
            score = 1.0

    return {
        "image_path": vl._to_repo_rel_or_abs(out_path),
        "compiled": True,
        "compiler_log": str(render_res.get("compiler_log") or ""),
        "ssim": ssim,
        "l1": l1,
        "rmse": metrics["rmse"],
        "diagnostics": diag,
        "score": round(float(score), 6),
        "passed": passed,
    }


@dataclass
class ShaderStepResult:
    """Drop-in equivalent of `VisualStepResult` for `ShaderLoopEnv`."""

    done: bool
    reward: float
    passed: bool
    turn: int
    is_tool_call: bool
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)


class ShaderLoopEnv:
    """Multi-turn WebGL2 visual + compiler-error feedback environment (`render_shader`).

    Mirrors `VisualLoopEnv` (`training/tinker_multimodal/visual_loop.py`) with zero cross-file
    edit conflicts, ready for Wave 28B trajectory generation and Stage 17+ multimodal RL.
    """

    expected_tool = "render_shader"

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | str | None = None,
        max_turns: int = 4,
        obs_role: str = "tool",
        file_prefix: str | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.row = row
        self.verifier: dict[str, Any] = dict(row["verifier"])
        self.max_turns = int(max_turns)
        self.obs_role = str(obs_role)
        self.file_prefix = file_prefix or re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row.get("id", "shader")))

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="shader_loop_")
            self.artifact_dir = Path(self._temp_dir_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[ShaderStepResult] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def __enter__(self) -> ShaderLoopEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        src_msgs = self.row.get("messages") or []
        if len(src_msgs) >= 2 and src_msgs[0].get("role") == "system" and src_msgs[1].get("role") == "user":
            self.messages = [dict(src_msgs[0]), dict(src_msgs[1])]
        else:
            self.messages = []
        return list(self.messages)

    def _next_diff_path(self) -> Path:
        return self.artifact_dir / f"{self.file_prefix}__t{self.turn}_render_shader.png"

    def render_shader(self, glsl_code: str, *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path()
        return render_shader(glsl_code, self.verifier, out_path=target_out)

    def _build_assistant_message(self, tool_call_or_final: Any, thinking: str | None) -> dict[str, Any]:
        if isinstance(tool_call_or_final, dict) and tool_call_or_final.get("role") == "assistant":
            return dict(tool_call_or_final)
        if isinstance(tool_call_or_final, dict) and ("name" in tool_call_or_final or "tool" in tool_call_or_final):
            tname = str(tool_call_or_final.get("name") or tool_call_or_final.get("tool"))
            targs = tool_call_or_final.get("arguments", tool_call_or_final.get("args", {}))
            text = vl.format_tool_call(tname, dict(targs or {}))
        elif isinstance(tool_call_or_final, list):
            return {"role": "assistant", "content": list(tool_call_or_final)}
        else:
            text = str(tool_call_or_final)

        if thinking is not None:
            return {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking.strip()},
                    {"type": "text", "text": text},
                ],
            }
        return {"role": "assistant", "content": text}

    def _build_observation_message(self, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        img_path = result.get("image_path")
        if img_path:
            parts.append({"type": "image_path", "path": str(img_path)})
        payload = {"tool": tool_name, "turn": self.turn, **{k: v for k, v in result.items() if k != "image_path"}}
        if img_path:
            payload["comparison_layout"] = "cols=TARGET|CANDIDATE|3x_DIFF"
        parts.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
        return {"role": self.obs_role, "content": parts}

    def step(
        self,
        tool_call_or_final: str | dict[str, Any] | list[dict[str, Any]],
        *,
        thinking: str | None = None,
    ) -> ShaderStepResult:
        if self.done:
            raise RuntimeError("ShaderLoopEnv episode is already done; call reset() before stepping again.")

        self.turn += 1
        asst_msg = self._build_assistant_message(tool_call_or_final, thinking)
        self.messages.append(asst_msg)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_error: str | None = None
        try:
            parsed_call = vl.parse_tool_call(tool_call_or_final)
        except Exception as exc:
            parse_error = f"malformed_tool_call:{exc}"

        if parse_error is not None:
            tool_res = {"image_path": None, "compiled": False, "passed": False, "score": 0.0, "error": parse_error}
            obs_msg = self._build_observation_message(self.expected_tool, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            step_res = ShaderStepResult(
                done=self.done,
                reward=0.0,
                passed=False,
                turn=self.turn,
                is_tool_call=True,
                tool_name=None,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        if parsed_call is not None:
            tool_name, arguments = parsed_call
            if tool_name != self.expected_tool:
                tool_res = {
                    "image_path": None,
                    "compiled": False,
                    "passed": False,
                    "score": 0.0,
                    "error": f"wrong_tool_for_task:{tool_name}; expected {self.expected_tool}",
                }
            else:
                code = arguments.get("glsl_code") or arguments.get("code") or arguments.get("glsl") or ""
                tool_res = self.render_shader(str(code))
            obs_msg = self._build_observation_message(tool_name, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            passed = bool(tool_res.get("passed"))
            reward = float(tool_res.get("score", 0.0)) if self.done else 0.0
            step_res = ShaderStepResult(
                done=self.done,
                reward=reward,
                passed=passed,
                turn=self.turn,
                is_tool_call=True,
                tool_name=tool_name,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        # Final answer -> deterministic WebGL2 verification
        final_text = vl._extract_text_from_message_or_str(asst_msg)
        ver = verify_wave28b_prediction(self.row, final_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 0.0))
        self.done = True
        step_res = ShaderStepResult(
            done=True,
            reward=score,
            passed=passed,
            turn=self.turn,
            is_tool_call=False,
            tool_name=None,
            tool_result={},
            observation_message=None,
            metrics=ver,
            messages=list(self.messages),
        )
        self.history.append(step_res)
        return step_res


# ---------------------------------------------------------------------------
# End-to-End Wave 28B Dataset Builder, Live ShaderLoopEnv Rollout,
# Negative Checks, TmlV0Renderer Dry-Run, and Audit
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_T1 = (
    "You are an expert GPU graphics and WebGL2 GLSL ES 3.00 shader engineer. "
    "Given a target 256x256 rendered image (and optional input texture `u_tex0`) plus a shader specification, "
    "reason carefully about coordinate normalization, SDF geometry, raymarching, BRDF lighting, procedural noise, "
    "color spaces, and post-processing math, then output ONLY a complete, self-contained `#version 300 es` "
    "fragment shader inside a single ```glsl code block."
)

SYSTEM_PROMPT_T2 = (
    "You are an expert WebGL2 GLSL ES 3.00 simulation and shader debugging engineer. "
    "Given a visual comparison showing the TARGET render (or multi-frame ping-pong FBO evolution strip `t=0..t=N`) "
    "versus the BUGGY render along with the buggy `#version 300 es` fragment shader, diagnose the exact mathematical, "
    "stencil, sign, coordinate, channel, or lighting bug and output ONLY the repaired `#version 300 es` fragment shader "
    "inside a single ```glsl code block."
)

SYSTEM_PROMPT_T3 = (
    "You are an expert WebGL2 GLSL ES 3.00 shader engineer working in an iterative visual-and-compiler feedback loop. "
    "You can compile and visually inspect candidate fragment shaders via `render_shader(glsl_code)` before emitting "
    "your final verified `#version 300 es` shader. Carefully read any `gl.getShaderInfoLog` compiler errors or "
    "`TARGET | CANDIDATE | 3x DIFF` heatmap + SSIM/L1/quadrant/palette diagnostics to converge cleanly to the target render."
)


def _save_rgb_png(arr: np.ndarray, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vl._to_rgb_uint8(arr), mode="RGB").save(out_path, format="PNG", optimize=True)
    return out_path


def _ensure_input_scene_pngs(assets_dir: Path) -> dict[str, str]:
    worker = get_webgl2_worker()
    out: dict[str, str] = {}
    scene_dir = assets_dir / "input_scenes"
    for name, src in INPUT_SCENES_GLSL.items():
        p = scene_dir / f"{name}.png"
        if not p.exists():
            res = worker.render_single_pass(src)
            if not res.get("ok") or res.get("image") is None:
                raise RuntimeError(f"Failed to render input scene {name}: {res.get('compiler_log')}")
            _save_rgb_png(res["image"], p)
        out[name] = vl._to_repo_rel_or_abs(p)
    return out


def _wrap_glsl_fence(code: str) -> str:
    return f"```glsl\n{code.strip()}\n```"


def _build_t1_row(spec: Any, assets_dir: Path, input_scene_pngs: dict[str, str]) -> dict[str, Any]:
    worker = get_webgl2_worker()
    res = worker.render_single_pass(spec.gold_glsl, u_time=spec.u_time, input_scene=spec.input_scene)
    if not res.get("ok") or res.get("image") is None:
        raise RuntimeError(f"Track 1 gold failed for {spec.task_id}: {res.get('compiler_log')}")

    target_p = assets_dir / spec.split / "t1" / f"{spec.task_id}_target.png"
    _save_rgb_png(res["image"], target_p)
    target_rel = vl._to_repo_rel_or_abs(target_p)

    user_parts: list[dict[str, Any]] = []
    image_paths: list[str] = []
    if spec.input_scene:
        in_rel = input_scene_pngs[spec.input_scene]
        user_parts.append({"type": "image_path", "path": in_rel})
        image_paths.append(in_rel)
    user_parts.append({"type": "image_path", "path": target_rel})
    image_paths.append(target_rel)

    uniform_note = (
        "Uniforms bound at runtime: `uniform vec2 u_resolution;` (256x256), `uniform float u_time;` "
        f"(evaluated at `{spec.u_time}`)"
        + (f", and `uniform sampler2D u_tex0;` (the first image above, `{spec.input_scene}`)." if spec.input_scene else ".")
    )
    img_legend = (
        "Image 1 is the input texture `u_tex0`; Image 2 is the target 256x256 shader output."
        if spec.input_scene
        else "The image above is the target 256x256 WebGL2 fragment shader output."
    )
    preloaded_helper_glsl = ""
    preloaded_note = ""
    if spec.category == "procedural_noise":
        preloaded_helper_glsl, preloaded_sigs = extract_preloaded_noise_helper(spec.gold_glsl)
        preloaded_note = format_preloaded_helper_note(spec.oss_repo, preloaded_sigs)

    user_parts.append({
        "type": "text",
        "text": (
            f"Task: {spec.title}\n"
            f"{img_legend}\n\n"
            f"Specification:\n{spec.spec_text}\n\n"
            + (f"{preloaded_note}\n\n" if preloaded_note else "")
            + f"{uniform_note}\n"
            "Output a complete, compile-clean `#version 300 es` WebGL2 fragment shader (`out vec4 fragColor;`) "
            "inside a ```glsl code block."
        ),
    })

    thinking = (
        f"Let's analyze the target 256x256 render and specification for '{spec.title}' (category: {spec.category}).\n"
        f"1. Runtime contract: WebGL2 GLSL ES 3.00 (`#version 300 es`, `precision highp float;`, `out vec4 fragColor;`) "
        f"with `u_resolution = vec2(256.0)`"
        + (f" and input texture `u_tex0` sampled via `texture(u_tex0, uv)`." if spec.input_scene else " and procedural UV/ray evaluation.")
        + f"\n2. Core algorithm: {spec.thinking_notes}\n"
        "3. Sanity check: ensure no WebGL1 idioms (`gl_FragColor`, `texture2D`), explicit float literals (`0.0`, `1.0`) "
        "to avoid GLSL ES 3.00 implicit-cast errors, and clamped output RGB in `[0, 1]` with alpha `1.0`."
    )

    row: dict[str, Any] = {
        "id": spec.task_id,
        "split": spec.split,
        "family": "wave28b_glsl_shaders",
        "track": "glsl-image-to-shader",
        "task_type": spec.category,
        "oss_repo": spec.oss_repo,
        "oss_license": REPO_LICENSES.get(spec.oss_repo, "MIT"),
        "oss_file": spec.oss_file,
        "oss_commit": get_repo_commit(spec.oss_repo),
        "image_paths": image_paths,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_T1},
            {"role": "user", "content": user_parts},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": _wrap_glsl_fence(spec.gold_glsl)},
                ],
            },
        ],
        "verifier": {
            "kind": "glsl_shader_render",
            "render_mode": "single_pass",
            "render_size": DEFAULT_RENDER_SIZE,
            "u_time": float(spec.u_time),
            "input_scene": spec.input_scene,
            "target_png": target_rel,
            "min_ssim": 0.90,
            "max_l1": 0.08,
            **({"preloaded_helper_glsl": preloaded_helper_glsl} if preloaded_helper_glsl else {}),
        },
        "meta": {
            "title": spec.title,
            "category": spec.category,
            "num_turns": 1,
        },
    }
    ver = verify_wave28b_prediction(row)
    if not ver["passed"]:
        raise RuntimeError(f"Track 1 self-check failed for {spec.task_id}: {ver}")
    row["verifier"]["self_check_passed"] = True
    row["verifier"]["self_check_score"] = ver["score"]
    row["verifier"]["self_check_details"] = ver
    return row


def _build_t2_row(spec: Any, assets_dir: Path, input_scene_pngs: dict[str, str]) -> dict[str, Any]:
    worker = get_webgl2_worker()
    target_p = assets_dir / spec.split / "t2" / f"{spec.task_id}_target.png"
    sheet_p = assets_dir / spec.split / "t2" / f"{spec.task_id}_debug_sheet.png"

    if spec.render_mode == "multiframe_sim":
        cfg = spec.sim_config
        snaps = list(cfg["snapshot_steps"])
        rg = worker.render_multiframe_sim(
            init_glsl=cfg["init_glsl"],
            step_glsl=spec.gold_glsl,
            display_glsl=cfg["display_glsl"],
            num_steps=cfg["num_steps"],
            snapshot_steps=snaps,
            use_float=cfg["use_float"],
            use_linear=cfg["use_linear"],
            wrap_clamp=cfg["wrap_clamp"],
        )
        rb = worker.render_multiframe_sim(
            init_glsl=cfg["init_glsl"],
            step_glsl=spec.buggy_glsl,
            display_glsl=cfg["display_glsl"],
            num_steps=cfg["num_steps"],
            snapshot_steps=snaps,
            use_float=cfg["use_float"],
            use_linear=cfg["use_linear"],
            wrap_clamp=cfg["wrap_clamp"],
        )
        if not rg.get("ok") or rg.get("image") is None:
            raise RuntimeError(f"T2 sim gold failed {spec.task_id}: {rg.get('compiler_log')}")
        if not rb.get("ok") or rb.get("image") is None:
            raise RuntimeError(f"T2 sim buggy failed {spec.task_id}: {rb.get('compiler_log')}")
        _save_rgb_png(rg["image"], target_p)
        t_frames = [(f"TARGET t={s}", rg["snapshot_images"][s]) for s in snaps]
        b_frames = [(f"BUGGY t={s}", rb["snapshot_images"][s]) for s in snaps]
        make_sim_debug_sheet_png(t_frames, b_frames, sheet_p)
        bug_metrics = compute_image_metrics(rg["image"], rb["image"])
        layout_note = (
            f"The image above shows a 2-row WebGL2 ping-pong FBO simulation evolution strip "
            f"(Top row: TARGET at steps {snaps}; Bottom row: BUGGY at steps {snaps})."
        )
        sim_verifier_cfg = dict(cfg)
    else:
        rg = worker.render_single_pass(spec.gold_glsl, u_time=spec.u_time, input_scene=spec.input_scene)
        rb = worker.render_single_pass(spec.buggy_glsl, u_time=spec.u_time, input_scene=spec.input_scene)
        if not rg.get("ok") or rg.get("image") is None:
            raise RuntimeError(f"T2 single gold failed {spec.task_id}: {rg.get('compiler_log')}")
        if not rb.get("ok") or rb.get("image") is None:
            raise RuntimeError(f"T2 single buggy failed {spec.task_id}: {rb.get('compiler_log')}")
        _save_rgb_png(rg["image"], target_p)
        vl.make_comparison_png(rg["image"], rb["image"], sheet_p, labels=("TARGET", "BUGGY", "3x DIFF"), max_panel_dim=256)
        bug_metrics = compute_image_metrics(rg["image"], rb["image"])
        layout_note = "The image above shows `TARGET | BUGGY | 3x DIFF` rendered in Chrome WebGL2 at 256x256."
        sim_verifier_cfg = None

    if bug_metrics["ssim"] >= 0.94 and bug_metrics["l1"] <= 0.04:
        raise RuntimeError(f"T2 buggy shader too close to target for {spec.task_id}: {bug_metrics}")

    target_rel = vl._to_repo_rel_or_abs(target_p)
    sheet_rel = vl._to_repo_rel_or_abs(sheet_p)

    user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": sheet_rel}]
    image_paths = [sheet_rel]
    user_parts.append({
        "type": "text",
        "text": (
            f"Task: {spec.title}\n"
            f"{layout_note}\n"
            f"Measured buggy discrepancy vs target: SSIM={bug_metrics['ssim']:.4f}, L1={bug_metrics['l1']:.4f}.\n\n"
            f"Description:\n{spec.spec_text}\n\n"
            f"Buggy `#version 300 es` GLSL shader:\n```glsl\n{spec.buggy_glsl.strip()}\n```\n\n"
            "Diagnose the root cause and output ONLY the repaired `#version 300 es` fragment shader in a ```glsl block."
        ),
    })

    thinking = (
        f"Let's compare the TARGET and BUGGY outputs for '{spec.title}' (buggy SSIM={bug_metrics['ssim']:.4f}, L1={bug_metrics['l1']:.4f}).\n"
        f"1. Visual symptom & code inspection: {spec.bug_summary}.\n"
        f"2. Mathematical root cause: {spec.thinking_notes}\n"
        "3. Repair plan: fix the exact faulty expression/sign/stencil/weight in the `#version 300 es` shader while "
        "preserving all uniform bindings, FBO channel conventions, and numerical stability."
    )

    verifier_obj: dict[str, Any] = {
        "kind": "glsl_sim_debug",
        "render_mode": spec.render_mode,
        "render_size": DEFAULT_RENDER_SIZE,
        "u_time": float(spec.u_time),
        "input_scene": spec.input_scene,
        "target_png": target_rel,
        "min_ssim": 0.94,
        "max_l1": 0.04,
    }
    if sim_verifier_cfg is not None:
        verifier_obj["sim_config"] = sim_verifier_cfg

    row: dict[str, Any] = {
        "id": spec.task_id,
        "split": spec.split,
        "family": "wave28b_glsl_shaders",
        "track": "glsl-multiframe-sim-debug",
        "task_type": spec.category,
        "oss_repo": spec.oss_repo,
        "oss_license": REPO_LICENSES.get(spec.oss_repo, "MIT"),
        "oss_file": spec.oss_file,
        "oss_commit": get_repo_commit(spec.oss_repo),
        "image_paths": image_paths,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_T2},
            {"role": "user", "content": user_parts},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": _wrap_glsl_fence(spec.gold_glsl)},
                ],
            },
        ],
        "verifier": verifier_obj,
        "meta": {
            "title": spec.title,
            "category": spec.category,
            "render_mode": spec.render_mode,
            "bug_summary": spec.bug_summary,
            "buggy_glsl": spec.buggy_glsl,
            "buggy_metrics": bug_metrics,
            "num_turns": 1,
        },
    }
    ver = verify_wave28b_prediction(row)
    if not ver["passed"]:
        raise RuntimeError(f"Track 2 self-check failed for {spec.task_id}: {ver}")
    row["verifier"]["self_check_passed"] = True
    row["verifier"]["self_check_score"] = ver["score"]
    row["verifier"]["self_check_details"] = ver
    return row


def _format_diag_summary(tool_res: dict[str, Any]) -> str:
    diag = tool_res.get("diagnostics") or {}
    ql1 = diag.get("quadrant_l1") or {}
    worst_q = max(ql1.items(), key=lambda kv: kv[1])[0] if ql1 else "overall"
    t_cols = diag.get("top_colors_target") or []
    c_cols = diag.get("top_colors_cand") or []
    shift = diag.get("centroid_shift_xy")
    parts = [
        f"SSIM={tool_res.get('ssim', 0.0):.4f}, L1={tool_res.get('l1', 1.0):.4f}",
        f"highest quadrant L1 in `{worst_q}` ({ql1.get(worst_q, 0.0):.4f})" if ql1 else "",
        f"target palette {t_cols} vs candidate {c_cols}" if (t_cols and c_cols) else "",
        f"centroid shift dx/dy={shift}" if shift is not None else "",
    ]
    return "; ".join([p for p in parts if p])


def _build_t3_vloop_row(spec: Any, assets_dir: Path, input_scene_pngs: dict[str, str]) -> dict[str, Any]:
    """Execute a genuine 2-to-3-turn visual + compiler-error refinement loop LIVE via `ShaderLoopEnv`."""
    worker = get_webgl2_worker()
    rg = worker.render_single_pass(spec.gold_glsl, u_time=spec.u_time, input_scene=spec.input_scene)
    if not rg.get("ok") or rg.get("image") is None:
        raise RuntimeError(f"Track 3 gold failed for {spec.task_id}: {rg.get('compiler_log')}")

    t3_dir = assets_dir / spec.split / "t3"
    target_p = t3_dir / f"{spec.task_id}_target.png"
    _save_rgb_png(rg["image"], target_p)
    target_rel = vl._to_repo_rel_or_abs(target_p)

    user_parts: list[dict[str, Any]] = []
    image_paths: list[str] = []
    if spec.input_scene:
        in_rel = input_scene_pngs[spec.input_scene]
        user_parts.append({"type": "image_path", "path": in_rel})
        image_paths.append(in_rel)
    user_parts.append({"type": "image_path", "path": target_rel})
    image_paths.append(target_rel)

    uniform_note = (
        f"Uniforms: `u_resolution` (256x256), `u_time = {spec.u_time}`"
        + (f", `u_tex0` (Image 1: `{spec.input_scene}`)." if spec.input_scene else ".")
    )
    preloaded_helper_glsl = ""
    preloaded_note = ""
    if spec.category == "procedural_noise":
        preloaded_helper_glsl, preloaded_sigs = extract_preloaded_noise_helper(spec.gold_glsl)
        preloaded_note = format_preloaded_helper_note(spec.oss_repo, preloaded_sigs)

    user_parts.append({
        "type": "text",
        "text": (
            f"Task: {spec.title}\n"
            f"Specification:\n{spec.spec_text}\n{uniform_note}\n"
            + (f"\n{preloaded_note}\n" if preloaded_note else "")
            + f"\n{format_shader_tool_contract(max_turns=4)}"
        ),
    })

    base_row = {
        "id": spec.task_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_T3},
            {"role": "user", "content": user_parts},
        ],
        "verifier": {
            "kind": "glsl_vloop_refine",
            "render_mode": "single_pass",
            "render_size": DEFAULT_RENDER_SIZE,
            "u_time": float(spec.u_time),
            "input_scene": spec.input_scene,
            "target_png": target_rel,
            "min_ssim": 0.90,
            "max_l1": 0.08,
            **({"preloaded_helper_glsl": preloaded_helper_glsl} if preloaded_helper_glsl else {}),
        },
    }

    drafts = list(spec.vloop_drafts)
    # Ensure every visual draft compiles cleanly, fails the pass threshold (`not passed`),
    # has positive score (`> 0.05` so Turn 1 compile_error -> Turn 2 visual is strictly monotonic),
    # and for 2-stage visual loops satisfies `score_t1 + 0.015 < score_t2` strictly.
    def _eval_visual_candidate(glsl_src: str) -> tuple[bool, float, bool]:
        rr = worker.render_single_pass(glsl_src, u_time=spec.u_time, input_scene=spec.input_scene)
        if not rr.get("ok") or rr.get("image") is None:
            return False, 0.0, False
        mm = compute_image_metrics(rg["image"], rr["image"])
        p_ok = bool(mm["ssim"] >= 0.90 and mm["l1"] <= 0.08)
        sc = max(0.0, min(1.0, 0.65 * max(mm["ssim"], 0.0) + 0.35 * max(0.0, 1.0 - mm["l1"] * 2.5)))
        return True, sc, p_ok

    def _make_patched_visual(patch_line: str) -> str:
        ls = spec.gold_glsl.rstrip().splitlines()
        lb = len(ls) - 1
        while lb > 0 and ls[lb].strip() != "}":
            lb -= 1
        return "\n".join(ls[:lb] + [patch_line] + ls[lb:])

    _FALLBACK_COLOR_PATCHES: list[tuple[str, str]] = [
        (
            "    fragColor = vec4(clamp(vec3(fragColor.r * 1.20 + 0.24, fragColor.g * 0.50 + 0.02, fragColor.b * 0.28), 0.0, 1.0), 1.0);",
            "color palette shifted warm-amber (R boosted +0.24, G/B attenuated)",
        ),
        (
            "    fragColor = vec4(clamp(vec3(fragColor.b * 0.90 + 0.16, fragColor.r * 0.68 + 0.04, fragColor.g * 1.15 + 0.14), 0.0, 1.0), 1.0);",
            "RGB color channels cyclically permuted (`(b, r, g)`) with cool tint bias",
        ),
        (
            "    fragColor = vec4(clamp(vec3(fragColor.r * 0.32 + 0.02, fragColor.g * 0.92 + 0.14, fragColor.b * 1.25 + 0.24), 0.0, 1.0), 1.0);",
            "color palette shifted cool-cyan (R attenuated to 0.32x, G/B lifted)",
        ),
        (
            "    fragColor = vec4(clamp(vec3(fragColor.r * 0.85 + 0.28, fragColor.g * 0.35, fragColor.b * 0.95 + 0.26), 0.0, 1.0), 1.0);",
            "magenta-violet tint bias (green channel suppressed, red/blue lifted)",
        ),
    ]

    # Validate / calibrate the last visual draft (present in all 3 modes)
    vis_idx = len(drafts) - 1
    ok_v, sc_v, pass_v = _eval_visual_candidate(drafts[vis_idx]["glsl"])
    if (not ok_v) or pass_v or sc_v <= 0.05:
        for patch_line, patch_desc in _FALLBACK_COLOR_PATCHES:
            cand_gl = _make_patched_visual(patch_line)
            ok_c, sc_c, pass_c = _eval_visual_candidate(cand_gl)
            if ok_c and (not pass_c) and sc_c > 0.05:
                drafts[vis_idx]["glsl"] = cand_gl
                drafts[vis_idx]["defect"] = patch_desc
                sc_v = sc_c
                break

    # If 2-stage visual loop, guarantee coarse Turn 1 is strictly worse than Turn 2 (`sc0 + 0.015 < sc1`)
    if len(drafts) == 2 and drafts[0]["stage"] == "visual_coarse" and drafts[1]["stage"] == "visual_mid":
        # Rebuild coarse on top of the calibrated mid draft if mid changed or if non-monotonic
        ok_0, sc_0, pass_0 = _eval_visual_candidate(drafts[0]["glsl"])
        if (not ok_0) or pass_0 or not (sc_v > sc_0 + 0.015):
            mid_gl = drafts[1]["glsl"]
            mid_desc = drafts[1]["defect"]
            for shift_expr, shift_desc in [
                ("(gl_FragCoord.xy + vec2(48.0, -36.0))", "spatial UV shifted by (+48px, -36px)"),
                ("(gl_FragCoord.xy * 0.62 + u_resolution * 0.19)", "spatial zoom/offset error (0.62x UV scale)"),
                ("(u_resolution - gl_FragCoord.xy)", "horizontally and vertically inverted UV coordinates"),
            ]:
                cand_0 = mid_gl.replace("gl_FragCoord.xy", shift_expr, 1)
                ok_t, sc_t, pass_t = _eval_visual_candidate(cand_0)
                if ok_t and (not pass_t) and sc_v > sc_t + 0.015:
                    drafts[0]["glsl"] = cand_0
                    drafts[0]["defect"] = f"{shift_desc} AND {mid_desc}"
                    break

    env = ShaderLoopEnv(base_row, artifact_dir=t3_dir, max_turns=4, obs_role="tool", file_prefix=spec.task_id)
    turn_metrics: list[dict[str, Any]] = []
    defects_repaired: list[str] = []

    # Turn 1 tool call
    d1 = drafts[0]
    t1_thinking = (
        f"I will first draft a candidate `#version 300 es` fragment shader for '{spec.title}' "
        f"and run `render_shader` in Chrome WebGL2 to check compilation and compare its visual output against the target."
    )
    res1 = env.step({"name": "render_shader", "arguments": {"glsl_code": d1["glsl"]}}, thinking=t1_thinking)
    if res1.passed:
        raise RuntimeError(f"Track 3 Turn-1 draft unexpectedly passed for {spec.task_id}: {res1.tool_result}")
    if d1["stage"] == "compile_error" and res1.tool_result.get("compiled"):
        raise RuntimeError(f"Track 3 Turn-1 compile_error draft unexpectedly compiled for {spec.task_id}")
    if res1.tool_result.get("image_path"):
        image_paths.append(str(res1.tool_result["image_path"]))
    turn_metrics.append(dict(res1.tool_result))
    defects_repaired.append(d1["defect"])

    # Optional Turn 2 tool call (for 3-turn trajectories)
    if len(drafts) == 2:
        d2 = drafts[1]
        if d1["stage"] == "compile_error":
            clog = str(res1.tool_result.get("compiler_log") or "").strip().splitlines()
            clog_short = " | ".join(clog[:2])[:220]
            t2_thinking = (
                f"`render_shader` failed WebGL2 GLSL ES 3.00 compilation with real ANGLE/SwiftShader log: `{clog_short}`.\n"
                f"Root cause: {d1['defect']}. I will fix this compilation error so the shader compiles cleanly "
                "and call `render_shader` again to inspect the rendered visual output against the target."
            )
        else:
            diag1 = _format_diag_summary(res1.tool_result)
            t2_thinking = (
                f"Turn 1 compiled cleanly but failed visual match ({diag1}). "
                f"The `3x DIFF` heatmap reveals a clear spatial alignment/scale error combined with color mismatch ({d1['defect']}). "
                "I will first correct the UV coordinate framing and re-render via `render_shader` to verify geometric alignment."
            )
        res2 = env.step({"name": "render_shader", "arguments": {"glsl_code": d2["glsl"]}}, thinking=t2_thinking)
        if not res2.tool_result.get("compiled"):
            raise RuntimeError(f"Track 3 Turn-2 visual draft failed to compile for {spec.task_id}: {res2.tool_result}")
        if res2.passed:
            raise RuntimeError(f"Track 3 Turn-2 draft unexpectedly passed for {spec.task_id}: {res2.tool_result}")
        if float(res2.tool_result.get("score", 0.0)) <= float(res1.tool_result.get("score", 0.0)):
            raise RuntimeError(
                f"Track 3 non-monotonic progression for {spec.task_id}: "
                f"t1={res1.tool_result.get('score')} -> t2={res2.tool_result.get('score')}"
            )
        if res2.tool_result.get("image_path"):
            image_paths.append(str(res2.tool_result["image_path"]))
        turn_metrics.append(dict(res2.tool_result))
        defects_repaired.append(d2["defect"])
        last_res = res2
        last_defect = d2["defect"]
    else:
        last_res = res1
        last_defect = d1["defect"]

    # Final turn: inspect last real 3x DIFF heatmap & diagnostics, fix final defect, emit verified GLSL
    diag_last = _format_diag_summary(last_res.tool_result)
    final_thinking = (
        f"Inspecting the latest `TARGET | CANDIDATE | 3x DIFF` render and metrics ({diag_last}): "
        f"geometry is now aligned, and the remaining residual error is caused by {last_defect}.\n"
        f"Applying the exact color/shading formulation ({spec.thinking_notes}) eliminates the remaining diff. "
        "I am ready to output the final verified `#version 300 es` fragment shader."
    )
    res_final = env.step(_wrap_glsl_fence(spec.gold_glsl), thinking=final_thinking)
    if not res_final.passed:
        raise RuntimeError(f"Track 3 final verification failed for {spec.task_id}: {res_final.metrics}")

    row: dict[str, Any] = {
        "id": spec.task_id,
        "split": spec.split,
        "family": "wave28b_glsl_shaders",
        "track": "glsl-vloop-shader-refine",
        "task_type": spec.category,
        "oss_repo": spec.oss_repo,
        "oss_license": REPO_LICENSES.get(spec.oss_repo, "MIT"),
        "oss_file": spec.oss_file,
        "oss_commit": get_repo_commit(spec.oss_repo),
        "image_paths": image_paths,
        "messages": list(env.messages),
        "verifier": {
            **base_row["verifier"],
            "self_check_passed": True,
            "self_check_score": res_final.metrics["score"],
            "self_check_details": res_final.metrics,
        },
        "meta": {
            "title": spec.title,
            "category": spec.category,
            "tool_name": "render_shader",
            "vloop_mode": spec.vloop_mode,
            "num_turns": env.turn,
            "defects_repaired": defects_repaired,
            "turn1_draft_glsl": d1["glsl"],
            "turn_metrics": turn_metrics,
            "final_metrics": res_final.metrics,
        },
    }
    return row


def run_negative_checks(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify 100% rejection of solid black, solid white, syntax error, unfixed T2 buggy shaders, and T3 Turn-1 drafts."""
    solid_black = (
        "```glsl\n#version 300 es\nprecision highp float;\nout vec4 fragColor;\n"
        "void main() { fragColor = vec4(0.0, 0.0, 0.0, 1.0); }\n```"
    )
    solid_white = (
        "```glsl\n#version 300 es\nprecision highp float;\nout vec4 fragColor;\n"
        "void main() { fragColor = vec4(1.0, 1.0, 1.0, 1.0); }\n```"
    )
    syntax_err = (
        "```glsl\n#version 300 es\nprecision highp float;\nout vec4 fragColor;\n"
        "void main() { vec3 bad = 42; fragColor = vec4(bad); }\n```"
    )

    all_rows = train_rows + eval_rows
    # Run black/white/syntax on ALL 54 eval rows + 30 stratified train rows (10 per track)
    strat_train: list[dict[str, Any]] = []
    seen_t: Counter[str] = Counter()
    for r in train_rows:
        if seen_t[r["track"]] < 10:
            strat_train.append(r)
            seen_t[r["track"]] += 1
    generic_targets = eval_rows + strat_train

    checks: dict[str, dict[str, Any]] = {
        "solid_black": {"tested": 0, "rejected": 0, "leaks": []},
        "solid_white": {"tested": 0, "rejected": 0, "leaks": []},
        "syntax_error": {"tested": 0, "rejected": 0, "leaks": []},
        "unfixed_t2_buggy": {"tested": 0, "rejected": 0, "leaks": []},
        "t3_turn1_draft": {"tested": 0, "rejected": 0, "leaks": []},
    }

    for r in generic_targets:
        for key, pred in (("solid_black", solid_black), ("solid_white", solid_white), ("syntax_error", syntax_err)):
            v = verify_wave28b_prediction(r, pred)
            checks[key]["tested"] += 1
            if not v["passed"]:
                checks[key]["rejected"] += 1
            else:
                checks[key]["leaks"].append({"id": r["id"], "ssim": v.get("ssim"), "l1": v.get("l1")})
            if key == "syntax_error" and v.get("compiled"):
                checks[key]["leaks"].append({"id": r["id"], "error": "unexpectedly_compiled"})

    for r in all_rows:
        if r["track"] == "glsl-multiframe-sim-debug":
            buggy = r["meta"]["buggy_glsl"]
            v = verify_wave28b_prediction(r, _wrap_glsl_fence(buggy))
            checks["unfixed_t2_buggy"]["tested"] += 1
            if not v["passed"]:
                checks["unfixed_t2_buggy"]["rejected"] += 1
            else:
                checks["unfixed_t2_buggy"]["leaks"].append({"id": r["id"], "ssim": v.get("ssim"), "l1": v.get("l1")})
        elif r["track"] == "glsl-vloop-shader-refine":
            d1 = r["meta"]["turn1_draft_glsl"]
            v = verify_wave28b_prediction(r, _wrap_glsl_fence(d1))
            checks["t3_turn1_draft"]["tested"] += 1
            if not v["passed"]:
                checks["t3_turn1_draft"]["rejected"] += 1
            else:
                checks["t3_turn1_draft"]["leaks"].append({"id": r["id"], "ssim": v.get("ssim"), "l1": v.get("l1")})

    all_rejected = all(c["tested"] > 0 and c["rejected"] == c["tested"] and not c["leaks"] for c in checks.values())
    return {"all_rejected": all_rejected, "checks": checks}


def run_tml_v0_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Verify 100% of train & eval rows hydrate `ImageChunk`s and tokenize cleanly via `TmlV0Renderer` (zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        abs_p = w23.resolve_repo_path(blk["path"])
                        with Image.open(abs_p) as im:
                            rgb = im.convert("RGB")
                        parts.append({"type": "image", "image": rgb})
                    else:
                        parts.append(blk)
                new_content: Any = parts
            else:
                new_content = content
            out.append({"role": role, "content": new_content, "trainable": role == "assistant"})
        return out

    summary: dict[str, Any] = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
    all_ok = True
    overall_max = 0

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        img_counts: list[int] = []
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_imgs = 0
                min_expected_imgs = 2 if r["track"] == "glsl-vloop-shader-refine" else 1
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_imgs = max(row_imgs, n_img)
                    if n_img < min_expected_imgs:
                        raise ValueError(f"Expected >={min_expected_imgs} ImageChunks for {r['track']}, got {n_img}")
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if float((weights > 0).sum().item()) <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
                img_counts.append(row_imgs)
                overall_max = max(overall_max, row_max)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        ls = sorted(lengths)
        p95 = ls[int(0.95 * (len(ls) - 1))] if ls else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "min_image_chunks": min(img_counts) if img_counts else 0,
            "max_image_chunks": max(img_counts) if img_counts else 0,
            "sample_failures": failed[:5],
        }

    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    track_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()
    vloop_modes: Counter[str] = Counter()
    repos: Counter[str] = Counter()
    sim_count = 0
    for r in rows:
        tr = r["track"]
        track_counts[tr] += 1
        if r["verifier"].get("self_check_passed"):
            track_pass[tr] += 1
        cat_counts[r["task_type"]] += 1
        turn_counts[int(r["meta"].get("num_turns", 1))] += 1
        if r["meta"].get("vloop_mode"):
            vloop_modes[str(r["meta"]["vloop_mode"])] += 1
        if r["verifier"].get("render_mode") == "multiframe_sim":
            sim_count += 1
        repos[r["oss_repo"]] += 1
    return {
        "total": len(rows),
        "gold_passed": sum(track_pass.values()),
        "gold_pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 6),
        "by_track": {k: {"total": track_counts[k], "gold_passed": track_pass[k]} for k in sorted(track_counts)},
        "by_category": dict(sorted(cat_counts.items())),
        "by_turns": {str(k): v for k, v in sorted(turn_counts.items())},
        "vloop_modes": dict(sorted(vloop_modes.items())),
        "multiframe_fbo_sim_rows": sim_count,
        "unique_oss_repos": len(repos),
        "oss_repos": dict(sorted(repos.items())),
    }


def build_wave28b(
    *,
    out_dir: Path = OUT_ROOT,
    max_ctx: int = 65536,
    skip_dry_run: bool = False,
) -> dict[str, Any]:
    import wave28b_glsl_catalog as cat

    t0 = time.time()
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    input_scene_pngs = _ensure_input_scene_pngs(assets_dir)

    t1_tr_specs, t1_ev_specs = cat.build_track1_specs()
    t2_tr_specs, t2_ev_specs = cat.build_track2_specs()
    t3_tr_specs, t3_ev_specs = cat.build_track3_specs(t1_tr_specs, t1_ev_specs)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    print("[Wave 28B] Building Track 1: glsl-image-to-shader (70 train / 18 eval)...", flush=True)
    for sp in t1_tr_specs:
        train_rows.append(_build_t1_row(sp, assets_dir, input_scene_pngs))
    for sp in t1_ev_specs:
        eval_rows.append(_build_t1_row(sp, assets_dir, input_scene_pngs))

    print("[Wave 28B] Building Track 2: glsl-multiframe-sim-debug (60 train / 18 eval)...", flush=True)
    for sp in t2_tr_specs:
        train_rows.append(_build_t2_row(sp, assets_dir, input_scene_pngs))
    for sp in t2_ev_specs:
        eval_rows.append(_build_t2_row(sp, assets_dir, input_scene_pngs))

    print("[Wave 28B] Building Track 3: glsl-vloop-shader-refine via live ShaderLoopEnv (70 train / 18 eval)...", flush=True)
    for sp in t3_tr_specs:
        train_rows.append(_build_t3_vloop_row(sp, assets_dir, input_scene_pngs))
    for sp in t3_ev_specs:
        eval_rows.append(_build_t3_vloop_row(sp, assets_dir, input_scene_pngs))

    # Strict repo disjointness check
    train_repos = {r["oss_repo"] for r in train_rows}
    eval_repos = {r["oss_repo"] for r in eval_rows}
    overlap = sorted(train_repos & eval_repos)
    if overlap:
        raise RuntimeError(f"Train/Eval OSS repo overlap detected: {overlap}")

    # Write JSONL files
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(eval_path, eval_rows)

    print("[Wave 28B] Running gold re-verification via unified verify_wave28b_prediction...", flush=True)
    reverify_fail: list[dict[str, Any]] = []
    for r in train_rows + eval_rows:
        v = verify_wave28b_prediction(r)
        if not v["passed"]:
            reverify_fail.append({"id": r["id"], "result": v})
    if reverify_fail:
        raise RuntimeError(f"Gold re-verification failures: {reverify_fail[:5]}")

    print("[Wave 28B] Running negative checks (black, white, syntax err, unfixed T2 buggy, T3 Turn-1 drafts)...", flush=True)
    neg_report = run_negative_checks(train_rows, eval_rows)
    if not neg_report["all_rejected"]:
        raise RuntimeError(f"Negative checks had leaks: {json.dumps(neg_report, indent=2)}")

    dry_run: dict[str, Any]
    if skip_dry_run:
        dry_run = {"skipped": True, "all_ok": True}
    else:
        print(f"[Wave 28B] Running local TmlV0Renderer tokenization dry-run (max_ctx={max_ctx}, zero API calls)...", flush=True)
        dry_run = run_tml_v0_dry_run(train_rows, eval_rows, max_ctx=max_ctx)
        if not dry_run["all_ok"]:
            raise RuntimeError(f"TmlV0Renderer dry-run failed: {json.dumps(dry_run, indent=2)}")

    worker = get_webgl2_worker()
    audit = {
        "wave": "wave28b-glsl-shaders",
        "runtime": {
            "chrome_bin": CHROME_BIN,
            "webgl2_info": dict(worker._ready_info),
            "render_size": DEFAULT_RENDER_SIZE,
            "shader_loop_env": "tools/wave28b_glsl_shaders.py:ShaderLoopEnv",
            "tool_name": "render_shader",
            "unified_verifier": "tools/wave28b_glsl_shaders.py:verify_wave28b_prediction",
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "train": _summarize_split(train_rows),
        "eval": _summarize_split(eval_rows),
        "repo_disjointness": {
            "train_repo_count": len(train_repos),
            "eval_repo_count": len(eval_repos),
            "overlap_count": len(overlap),
            "overlap": overlap,
            "clean": len(overlap) == 0,
        },
        "gold_reverification": {
            "total": len(train_rows) + len(eval_rows),
            "passed": len(train_rows) + len(eval_rows) - len(reverify_fail),
            "failed": len(reverify_fail),
            "all_passed": len(reverify_fail) == 0,
        },
        "negative_checks": neg_report,
        "tml_v0_dry_run": dry_run,
    }
    audit_path = out_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Wave 28B] COMPLETE in {audit['elapsed_sec']}s | "
        f"Train={audit['train']['total']} Eval={audit['eval']['total']} | "
        f"Gold={audit['gold_reverification']['passed']}/{audit['gold_reverification']['total']} | "
        f"Repo overlap={len(overlap)} | Negatives rejected={neg_report['all_rejected']} | "
        f"TmlV0Renderer dry-run={dry_run['all_ok']} (max_tok={dry_run.get('overall_max_tokens')})",
        flush=True,
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Wave 28B GLSL/WebGL2 shader dataset.")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT, help="Output directory for JSONL, assets, and audit.json.")
    parser.add_argument("--max-ctx", type=int, default=65536, help="Max token context for TmlV0Renderer dry-run.")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer tokenization dry-run.")
    args = parser.parse_args()
    try:
        build_wave28b(out_dir=args.out_dir, max_ctx=args.max_ctx, skip_dry_run=args.skip_dry_run)
    finally:
        _shutdown_singleton_worker()


if __name__ == "__main__":
    main()
