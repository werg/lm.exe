#!/usr/bin/env python3
"""Real-OSS GLSL Shader Catalog & Task Harvester for Wave 28B.

Harvests verbatim GLSL algorithms from strictly repo-disjoint real OSS repositories in
`/tmp/wave28b_oss_shaders/` across all 3 Wave 28B tracks:
  - Track 1 (`glsl-image-to-shader`):     70 train / 18 eval
  - Track 2 (`glsl-multiframe-sim-debug`): 60 train / 18 eval
  - Track 3 (`glsl-vloop-shader-refine`): 70 train / 18 eval
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import wave28b_glsl_shaders as w28


@dataclass
class ShaderSpec:
    task_id: str
    split: str
    track: str
    category: str
    oss_repo: str
    oss_file: str
    title: str
    spec_text: str
    gold_glsl: str
    thinking_notes: str
    u_time: float = 1.5
    input_scene: str | None = None
    render_mode: str = "single_pass"
    sim_config: dict[str, Any] | None = None
    buggy_glsl: str | None = None
    bug_summary: str | None = None
    vloop_mode: str | None = None  # "compile_then_visual" | "two_stage_visual" | "one_stage_visual"
    vloop_drafts: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Verbatim OSS Source Extractors
# ---------------------------------------------------------------------------


def _extract_js_glsl_block(repo: str, rel_path: str, marker: str | None = None) -> str:
    raw = w28.read_oss_file(repo, rel_path)
    if marker:
        idx = raw.find(marker)
        if idx >= 0:
            raw = raw[idx:]
    m = re.search(r"`([^`]{40,})`", raw, flags=re.S)
    if m:
        return m.group(1).strip()
    return raw


def _lygia_header() -> str:
    return (
        "#version 300 es\n"
        "precision highp float;\n"
        "#define SAMPLER_TYPE sampler2D\n"
        "#define SAMPLER_FNC(TEX, UV) texture(TEX, UV)\n"
        "#define RESOLUTION u_resolution\n"
        "uniform vec2 u_resolution;\n"
        "uniform float u_time;\n"
        "out vec4 fragColor;\n"
    )


def _lygia_lib(rel_path: str, *, extra_defines: str = "") -> str:
    body = w28.resolve_lygia_includes(rel_path)
    body = w28.clean_glsl_comments(body)
    return (extra_defines + "\n" + body).strip()


def _load_clean_glsl(repo: str, rel_path: str) -> str:
    raw = w28.read_oss_file(repo, rel_path)
    raw = w28.strip_glslify_pragmas(raw)
    raw = re.sub(r"^\s*#version\b.*$", "", raw, flags=re.M)
    raw = raw.replace("texture2D(", "texture(")
    return w28.clean_glsl_comments(raw)


def _load_cesium_fn(fname: str) -> str:
    raw = w28.read_oss_file("CesiumGS/cesium", f"packages/engine/Source/Shaders/Builtin/Functions/{fname}")
    return w28.clean_glsl_comments(raw)


def _load_three_chunk(fname: str) -> str:
    raw = w28.read_oss_file("mrdoob/three.js", f"src/renderers/shaders/ShaderChunk/{fname}")
    m = re.search(r"export\s+default\s*(?:/\*.*?\*/\s*)?`(.*?)`\s*;", raw, flags=re.S)
    if not m:
        raise ValueError(f"Could not extract GLSL template literal from three.js/{fname}")
    return m.group(1).strip()


def _extract_tone_map_fn(fname: str) -> tuple[str, str]:
    body = _load_clean_glsl("dmnsgn/glsl-tone-map", f"packages/glsl-tone-map/{fname}")
    # Match single-argument `vec3 fn(vec3 ...)` entry point (skip multi-arg helpers like agxCdl)
    matches = re.findall(r"vec3\s+([a-zA-Z_]\w*)\s*\(\s*(?:const\s+)?vec3\s+[a-zA-Z_]\w*\s*\)", body)
    fn_name = matches[0] if matches else "tonemap"
    return body, fn_name


def _extract_blend_fn(fname: str) -> tuple[str, str]:
    body = _load_clean_glsl("jamieowen/glsl-blend", fname)
    # Remove any #pragma glslify require references by ensuring single-file blends
    m = re.search(r"vec3\s+(blend[A-Za-z0-9_]+)\s*\(\s*vec3\s+\w+\s*,\s*vec3\s+\w+\s*\)", body)
    fn_name = m.group(1) if m else "blendMode"
    return body, fn_name


# ---------------------------------------------------------------------------
# Reusable 3D Raymarching Scaffold (Parameterized by Real OSS SDF / BRDF)
# ---------------------------------------------------------------------------

def _make_raymarch_3d_shader(
    *,
    helper_code: str,
    sdf_expr: str,
    cam_pos: tuple[float, float, float],
    cam_target: tuple[float, float, float],
    light_dir: tuple[float, float, float],
    albedo: tuple[float, float, float],
    rim_color: tuple[float, float, float],
    bg_bot: tuple[float, float, float],
    bg_top: tuple[float, float, float],
    spec_expr: str = "pow(max(dot(N, normalize(L + V)), 0.0), 32.0)",
    diff_expr: str = "max(dot(N, L), 0.0)",
    floor_y: float = -0.85,
    extra_header: str = "",
) -> str:
    return f"""#version 300 es
precision highp float;
#define SAMPLER_TYPE sampler2D
#define SAMPLER_FNC(TEX, UV) texture(TEX, UV)
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
{extra_header}
{helper_code}

float mapScene(vec3 p) {{
    return {sdf_expr};
}}

vec3 calcNormal(vec3 p) {{
    vec2 e = vec2(0.0015, -0.0015);
    return normalize(
        e.xyy * mapScene(p + e.xyy) +
        e.yyx * mapScene(p + e.yyx) +
        e.yxy * mapScene(p + e.yxy) +
        e.xxx * mapScene(p + e.xxx)
    );
}}

void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 ro = vec3({cam_pos[0]:.3f}, {cam_pos[1]:.3f}, {cam_pos[2]:.3f});
    vec3 ta = vec3({cam_target[0]:.3f}, {cam_target[1]:.3f}, {cam_target[2]:.3f});
    vec3 ww = normalize(ta - ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = cross(uu, ww);
    vec3 rd = normalize(uv.x * uu + uv.y * vv + 1.65 * ww);

    vec3 bg = mix(vec3({bg_bot[0]:.3f}, {bg_bot[1]:.3f}, {bg_bot[2]:.3f}),
                  vec3({bg_top[0]:.3f}, {bg_top[1]:.3f}, {bg_top[2]:.3f}),
                  clamp(uv.y + 0.5, 0.0, 1.0));
    vec3 col = bg;

    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 84; i++) {{
        vec3 p = ro + rd * t;
        float d = mapScene(p);
        if (d < 0.0012) {{
            hit = true;
            break;
        }}
        if (t > 12.0) break;
        t += d;
    }}

    if (hit) {{
        vec3 p = ro + rd * t;
        vec3 N = calcNormal(p);
        vec3 L = normalize(vec3({light_dir[0]:.3f}, {light_dir[1]:.3f}, {light_dir[2]:.3f}));
        vec3 V = -rd;
        float diff = {diff_expr};
        float spec = {spec_expr};
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
        float ao = clamp(0.5 + 0.5 * N.y, 0.25, 1.0);
        vec3 base = vec3({albedo[0]:.3f}, {albedo[1]:.3f}, {albedo[2]:.3f});
        vec3 rim = vec3({rim_color[0]:.3f}, {rim_color[1]:.3f}, {rim_color[2]:.3f});
        col = base * (0.16 * ao + 0.88 * diff) + vec3(0.75) * spec + 0.35 * rim * fresnel;
    }} else if (rd.y < -0.01) {{
        float tf = ({floor_y:.3f} - ro.y) / rd.y;
        if (tf > 0.0 && tf < 14.0) {{
            vec3 fp = ro + rd * tf;
            float chk = mod(floor(fp.x * 2.5) + floor(fp.z * 2.5), 2.0);
            vec3 fcol = mix(vec3(0.14, 0.16, 0.20), vec3(0.26, 0.29, 0.35), chk);
            float sh = smoothstep(0.0, 0.85, mapScene(fp + vec3(0.0, 0.15, 0.0)));
            fcol *= 0.45 + 0.55 * sh;
            col = mix(fcol, bg, smoothstep(2.0, 12.0, tf));
        }}
    }}
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}}
"""


def _make_2d_sdf_shader(
    *,
    helper_code: str,
    sdf_call: str,
    thresh: float,
    fill_a: tuple[float, float, float],
    fill_b: tuple[float, float, float],
    bg_a: tuple[float, float, float],
    bg_b: tuple[float, float, float],
    contour_col: tuple[float, float, float],
    ring_freq: float = 24.0,
) -> str:
    return f"""{_lygia_header()}
{helper_code}

void main() {{
    vec2 st = gl_FragCoord.xy / u_resolution;
    float d = {sdf_call} - {thresh:.3f};
    vec3 bg = mix(vec3({bg_a[0]:.3f}, {bg_a[1]:.3f}, {bg_a[2]:.3f}),
                  vec3({bg_b[0]:.3f}, {bg_b[1]:.3f}, {bg_b[2]:.3f}), st.y);
    float rings = 0.5 + 0.5 * cos(d * {ring_freq:.1f} * 3.14159);
    bg = mix(bg, bg * 0.72 + vec3({contour_col[0]:.3f}, {contour_col[1]:.3f}, {contour_col[2]:.3f}) * 0.25, rings * exp(-abs(d) * 3.5));
    vec3 inside = mix(vec3({fill_a[0]:.3f}, {fill_a[1]:.3f}, {fill_a[2]:.3f}),
                      vec3({fill_b[0]:.3f}, {fill_b[1]:.3f}, {fill_b[2]:.3f}), clamp(st.x * 0.6 + st.y * 0.6, 0.0, 1.0));
    float mask = 1.0 - smoothstep(-0.006, 0.006, d);
    float edge = 1.0 - smoothstep(0.0, 0.014, abs(d));
    vec3 col = mix(bg, inside, mask);
    col = mix(col, vec3({contour_col[0]:.3f}, {contour_col[1]:.3f}, {contour_col[2]:.3f}), edge);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""


# ---------------------------------------------------------------------------
# TRACK 1: `glsl-image-to-shader` (70 Train / 18 Eval)
# ---------------------------------------------------------------------------


def build_track1_specs() -> tuple[list[ShaderSpec], list[ShaderSpec]]:
    train: list[ShaderSpec] = []
    ev: list[ShaderSpec] = []

    # ---- TRAIN 1A: patriciogonzalezvivo/lygia 2D SDF Shapes (12) ----
    lygia_2d_sdfs = [
        ("heart", "sdf/heartSDF.glsl", "heartSDF(st)", 0.52, (0.94, 0.20, 0.34), (1.00, 0.58, 0.42), (0.07, 0.06, 0.14), (0.16, 0.10, 0.24), (1.00, 0.88, 0.90), "2D heart signed distance field centered at (0.5, 0.5) with threshold 0.52, crimson-to-coral fill, warm contour rings"),
        ("star5", "sdf/starSDF.glsl", "starSDF(st, 5, 0.12)", 0.42, (0.98, 0.78, 0.16), (0.96, 0.42, 0.12), (0.06, 0.09, 0.18), (0.12, 0.20, 0.34), (1.00, 0.95, 0.72), "5-pointed 2D star SDF (V=5, s=0.12) at threshold 0.42 with gold-to-amber interior and navy contour field"),
        ("star8", "sdf/starSDF.glsl", "starSDF(st, 8, 0.18)", 0.44, (0.20, 0.86, 0.78), (0.14, 0.48, 0.92), (0.06, 0.07, 0.12), (0.10, 0.15, 0.26), (0.85, 0.98, 1.00), "8-pointed 2D star SDF (V=8, s=0.18) at threshold 0.44 with teal-to-azure interior"),
        ("gear", "sdf/gearSDF.glsl", "gearSDF(st, 0.14, 10)", 0.48, (0.76, 0.80, 0.88), (0.42, 0.52, 0.66), (0.08, 0.10, 0.14), (0.16, 0.18, 0.24), (0.96, 0.68, 0.22), "10-tooth mechanical gear 2D SDF (b=0.14, N=10) at threshold 0.48 with metallic steel gradient and amber iso-contours"),
        ("flower", "sdf/flowerSDF.glsl", "flowerSDF(st, 6)", 0.55, (0.92, 0.34, 0.76), (0.58, 0.28, 0.94), (0.06, 0.08, 0.12), (0.14, 0.18, 0.22), (0.98, 0.86, 0.96), "6-petal flower 2D SDF (N=6) at threshold 0.55 with magenta-to-violet gradient fill"),
        ("vesica", "sdf/vesicaSDF.glsl", "vesicaSDF(st, 0.22)", 0.38, (0.24, 0.82, 0.46), (0.12, 0.54, 0.56), (0.05, 0.10, 0.10), (0.12, 0.20, 0.22), (0.86, 1.00, 0.82), "Vesica piscis lens 2D SDF (w=0.22) at threshold 0.38 with emerald-to-teal gradient"),
        ("hex", "sdf/hexSDF.glsl", "hexSDF(st)", 0.55, (0.22, 0.66, 0.96), (0.18, 0.32, 0.82), (0.06, 0.08, 0.15), (0.14, 0.16, 0.28), (0.90, 0.95, 1.00), "Regular hexagon 2D SDF at threshold 0.55 with sky-to-cobalt interior and crisp white outline"),
        ("rhomb", "sdf/rhombSDF.glsl", "rhombSDF(st)", 0.54, (0.95, 0.50, 0.18), (0.86, 0.22, 0.36), (0.09, 0.07, 0.12), (0.18, 0.12, 0.18), (1.00, 0.92, 0.78), "Diamond rhombus 2D SDF at threshold 0.54 with tangerine-to-crimson fill"),
        ("cross", "sdf/crossSDF.glsl", "crossSDF(st, 0.85)", 0.46, (0.92, 0.92, 0.96), (0.58, 0.72, 0.92), (0.10, 0.08, 0.16), (0.20, 0.16, 0.32), (0.36, 0.92, 0.86), "Symmetric plus/cross 2D SDF (s=0.85) at threshold 0.46 with icy white-blue fill and cyan contour rings"),
        ("poly5", "sdf/polySDF.glsl", "polySDF(st, 5)", 0.52, (0.72, 0.90, 0.24), (0.24, 0.72, 0.42), (0.06, 0.10, 0.08), (0.12, 0.20, 0.16), (0.94, 1.00, 0.76), "Regular pentagon 2D SDF (V=5) at threshold 0.52 with lime-to-forest gradient"),
        ("tri", "sdf/triSDF.glsl", "triSDF(st)", 0.56, (0.96, 0.36, 0.52), (0.98, 0.74, 0.24), (0.07, 0.07, 0.14), (0.15, 0.13, 0.26), (1.00, 0.94, 0.84), "Equilateral triangle 2D SDF at threshold 0.56 with rose-to-gold gradient fill"),
        ("spiral", "sdf/spiralSDF.glsl", "spiralSDF(st, 0.14)", 0.08, (0.34, 0.88, 0.98), (0.52, 0.38, 0.98), (0.05, 0.06, 0.12), (0.12, 0.10, 0.22), (0.92, 0.96, 1.00), "Archimedean spiral 2D SDF (t=0.14) at threshold 0.08 with cyan-to-indigo gradient"),
    ]
    for slug, rel, call, thr, fa, fb, ba, bb, cc, desc in lygia_2d_sdfs:
        helper = _lygia_lib(rel)
        glsl = _make_2d_sdf_shader(helper_code=helper, sdf_call=call, thresh=thr, fill_a=fa, fill_b=fb, bg_a=ba, bg_b=bb, contour_col=cc)
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_lygia_sdf2d_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="2d_sdf",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file=rel,
            title=f"Lygia 2D SDF: {slug}",
            spec_text=(
                f"Synthesize a standalone `#version 300 es` WebGL2 fragment shader reproducing this 256x256 render: {desc}. "
                f"Use normalized UV `st = gl_FragCoord.xy / u_resolution`, evaluate the signed distance field with threshold `{thr:.3f}`, "
                f"shade exterior iso-contours (`cos(d * 24.0 * PI)` attenuated by `exp(-abs(d)*3.5)`), smoothstep anti-aliased edge (`0.014`), "
                f"and interior gradient from `rgb({fa[0]:.2f},{fa[1]:.2f},{fa[2]:.2f})` to `rgb({fb[0]:.2f},{fb[1]:.2f},{fb[2]:.2f})` "
                f"over vertical background `rgb({ba[0]:.2f},{ba[1]:.2f},{ba[2]:.2f})` -> `rgb({bb[0]:.2f},{bb[1]:.2f},{bb[2]:.2f})`."
            ),
            gold_glsl=glsl,
            thinking_notes=f"Normalized 2D UV `st` drives `{call}` shifted by `-{thr:.3f}` so `d=0` is the shape boundary. Exterior distance contours use exponentially damped cosine rings, interior uses a linear diagonal gradient, and `smoothstep` yields crisp anti-aliased silhouettes.",
        ))

    # ---- TRAIN 1B: patriciogonzalezvivo/lygia 3D Raymarched SDFs (8) ----
    lygia_3d_sdfs = [
        ("torus", "sdf/torusSDF.glsl", "torusSDF(p, vec2(0.58, 0.22))", (1.6, 1.15, 1.9), (0.0, -0.05, 0.0), (0.6, 0.85, 0.55), (0.90, 0.36, 0.22), (0.98, 0.78, 0.40), (0.07, 0.09, 0.16), (0.16, 0.22, 0.34), "Raymarched 3D torus (R=0.58, r=0.22) with Blinn-Phong specular, warm Fresnel rim, and checkered floor shadow"),
        ("boxframe", "sdf/boxFrameSDF.glsl", "boxFrameSDF(p, vec3(0.52, 0.52, 0.52), 0.09)", (1.65, 1.25, 1.85), (0.0, 0.0, 0.0), (0.7, 0.9, 0.45), (0.24, 0.72, 0.92), (0.68, 0.96, 1.00), (0.06, 0.08, 0.14), (0.14, 0.20, 0.30), "Raymarched 3D hollow box frame (half-extents 0.52, beam thickness 0.09) with cyan metallic shading"),
        ("octahedron", "sdf/octahedronSDF.glsl", "octahedronSDF(p, 0.76)", (1.45, 1.10, 1.80), (0.0, 0.0, 0.0), (0.55, 0.88, 0.62), (0.72, 0.34, 0.92), (0.96, 0.65, 1.00), (0.08, 0.06, 0.14), (0.18, 0.14, 0.28), "Raymarched 3D regular octahedron (s=0.76) with violet shading and magenta Fresnel rim"),
        ("capsule", "sdf/capsuleSDF.glsl", "capsuleSDF(p, vec3(-0.36, -0.22, 0.0), vec3(0.36, 0.30, 0.0), 0.24)", (1.25, 0.95, 1.95), (0.0, 0.0, 0.0), (0.65, 0.82, 0.58), (0.22, 0.84, 0.54), (0.76, 1.00, 0.82), (0.06, 0.10, 0.12), (0.14, 0.24, 0.26), "Raymarched tilted 3D capsule from (-0.36,-0.22,0) to (0.36,0.30,0) with radius 0.24 and emerald shading"),
        ("cone", "sdf/coneSDF.glsl", "coneSDF(p - vec3(0.0, 0.42, 0.0), vec2(0.55, 0.835), 0.92)", (1.40, 1.05, 1.85), (0.0, -0.05, 0.0), (0.68, 0.80, 0.52), (0.95, 0.66, 0.18), (1.00, 0.90, 0.55), (0.08, 0.09, 0.15), (0.20, 0.18, 0.28), "Raymarched 3D cone (apex at y=0.42, height 0.92, sin/cos=(0.55,0.835)) with golden Phong shading"),
        ("hexprism", "sdf/hexPrismSDF.glsl", "hexPrismSDF(p.xzy, vec2(0.54, 0.32))", (1.55, 1.20, 1.85), (0.0, 0.0, 0.0), (0.58, 0.90, 0.55), (0.32, 0.56, 0.96), (0.75, 0.90, 1.00), (0.06, 0.08, 0.15), (0.16, 0.20, 0.32), "Raymarched 3D vertical hexagonal prism (radius 0.54, half-height 0.32) with cobalt shading"),
        ("link", "sdf/linkSDF.glsl", "linkSDF(p, 0.24, 0.36, 0.13)", (1.45, 1.05, 1.90), (0.0, 0.0, 0.0), (0.62, 0.84, 0.60), (0.90, 0.28, 0.52), (1.00, 0.72, 0.86), (0.09, 0.07, 0.13), (0.20, 0.14, 0.24), "Raymarched 3D chain link (le=0.24, r1=0.36, r2=0.13) with rose-crimson shading"),
        ("ellipsoid", "sdf/ellipsoidSDF.glsl", "ellipsoidSDF(p, vec3(0.70, 0.42, 0.50))", (1.50, 1.05, 1.85), (0.0, 0.0, 0.0), (0.60, 0.85, 0.55), (0.34, 0.84, 0.76), (0.80, 1.00, 0.96), (0.07, 0.09, 0.15), (0.16, 0.24, 0.30), "Raymarched 3D triaxial ellipsoid (radii 0.70, 0.42, 0.50) with turquoise Blinn-Phong + Fresnel shading"),
    ]
    for slug, rel, expr, cpos, cta, ldir, alb, rim, bgb, bgt, desc in lygia_3d_sdfs:
        helper = _lygia_lib(rel)
        glsl = _make_raymarch_3d_shader(helper_code=helper, sdf_expr=expr, cam_pos=cpos, cam_target=cta, light_dir=ldir, albedo=alb, rim_color=rim, bg_bot=bgb, bg_top=bgt)
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_lygia_sdf3d_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="3d_raymarch_sdf",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file=rel,
            title=f"Lygia 3D Raymarched SDF: {slug}",
            spec_text=(
                f"Synthesize a `#version 300 es` WebGL2 raymarching fragment shader reproducing this 256x256 3D render: {desc}. "
                f"Camera at `{cpos}` looking at `{cta}` (focal length 1.65), directional light `normalize(vec3{ldir})`, "
                f"albedo `vec3{alb}`, Fresnel rim `vec3{rim}` (strength 0.35, power 3.0), Blinn-Phong specular power 32, "
                f"checkered ground plane at `y = -0.85`, and sRGB gamma `1/2.2`."
            ),
            gold_glsl=glsl,
            thinking_notes=f"Raymarch `{expr}` from camera {cpos} toward {cta} using 84 sphere-tracing steps (`eps=0.0012`). Tetrahedral finite-difference normals drive diffuse + Blinn-Phong specular (p=32) + Fresnel rim, with ground-plane intersection at y=-0.85 and soft SDF contact shadow.",
        ))

    # ---- TRAIN 1C: patriciogonzalezvivo/lygia Generative Noise & Procedural Fields (8) ----
    lygia_noise_specs = [
        ("snoise", "generative/snoise.glsl", "float v = 0.5 + 0.5 * snoise(uv * 5.0 + vec2(u_time * 0.4, 0.0));", (0.06, 0.14, 0.34), (0.18, 0.72, 0.80), (0.98, 0.92, 0.62), "2D Simplex noise at scale 5.0 with horizontal time offset `0.4*u_time`, mapped through deep-navy -> teal -> warm-cream ramp"),
        ("cnoise", "generative/cnoise.glsl", "float v = 0.5 + 0.5 * cnoise(uv * 6.0 + vec2(0.0, u_time * 0.3));", (0.12, 0.06, 0.24), (0.82, 0.26, 0.54), (1.00, 0.84, 0.42), "2D Classic Perlin noise at scale 6.0 with vertical time shift `0.3*u_time`, mapped through indigo -> magenta -> gold ramp"),
        ("gnoise", "generative/gnoise.glsl", "float v = clamp(gnoise(uv * 8.0 + vec2(u_time * 0.5)), 0.0, 1.0);", (0.08, 0.16, 0.10), (0.34, 0.74, 0.36), (0.94, 0.96, 0.76), "2D Value/Gradient noise at scale 8.0 with diagonal time shift `0.5*u_time`, mapped through forest -> emerald -> pale-lime ramp"),
        ("pnoise", "generative/pnoise.glsl", "float v = 0.5 + 0.5 * pnoise(uv * 6.0, vec2(6.0, 6.0));", (0.08, 0.10, 0.22), (0.28, 0.52, 0.94), (0.92, 0.96, 1.00), "Periodic tileable 2D Perlin noise (period 6x6) mapped through midnight -> cobalt -> ice-white ramp"),
        ("voronoi", "generative/voronoi.glsl", "vec3 vo = voronoi(uv * 5.5, u_time * 0.6); float v = clamp(1.0 - vo.z * 1.15, 0.0, 1.0);", (0.08, 0.08, 0.16), (0.92, 0.42, 0.18), (1.00, 0.92, 0.56), "2D animated Voronoi cellular field (scale 5.5, phase `0.6*u_time`) shaded by `1.0 - 1.15 * dist` in volcanic orange-gold palette"),
        ("worley", "generative/worley.glsl", "float v = clamp(worley(uv * 6.0) * 1.35, 0.0, 1.0);", (0.04, 0.12, 0.22), (0.16, 0.68, 0.86), (0.94, 0.98, 1.00), "2D Worley cellular F1 distance field (scale 6.0, gain 1.35) in ocean-blue to seafoam-white palette"),
        ("fbm", "generative/fbm.glsl", "float v = clamp(0.5 + 0.5 * fbm(uv * 3.8 + vec2(u_time * 0.25, 0.2)), 0.0, 1.0);", (0.10, 0.08, 0.18), (0.64, 0.34, 0.78), (0.98, 0.78, 0.58), "4-octave Fractal Brownian Motion (fBM over simplex noise, scale 3.8) mapped through plum -> orchid -> peach cloud ramp"),
        ("curl", "generative/curl.glsl", "vec2 c = curl(uv * 3.2 + vec2(u_time * 0.2)); float v = clamp(length(c) * 0.55, 0.0, 1.0);", (0.05, 0.08, 0.16), (0.18, 0.82, 0.68), (0.98, 0.94, 0.42), "2D divergence-free Curl Noise magnitude field (scale 3.2, gain 0.55) mapped through slate -> turquoise -> yellow ramp"),
    ]
    for slug, rel, expr, c0, c1, c2, desc in lygia_noise_specs:
        helper = _lygia_lib(rel)
        glsl = f"""{_lygia_header()}
{helper}

vec3 ramp3(float t, vec3 a, vec3 b, vec3 c) {{
    return t < 0.5 ? mix(a, b, t * 2.0) : mix(b, c, (t - 0.5) * 2.0);
}}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    {expr}
    vec3 col = ramp3(clamp(v, 0.0, 1.0),
                     vec3({c0[0]:.3f}, {c0[1]:.3f}, {c0[2]:.3f}),
                     vec3({c1[0]:.3f}, {c1[1]:.3f}, {c1[2]:.3f}),
                     vec3({c2[0]:.3f}, {c2[1]:.3f}, {c2[2]:.3f}));
    fragColor = vec4(col, 1.0);
}}
"""
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_lygia_noise_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="procedural_noise",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file=rel,
            title=f"Lygia Generative Noise: {slug}",
            spec_text=(
                f"Synthesize a `#version 300 es` WebGL2 fragment shader reproducing this 256x256 procedural noise field: {desc}. "
                f"Use `uv = gl_FragCoord.xy / u_resolution`, `u_time = 1.5`, and a 3-stop piecewise-linear color ramp "
                f"`c0=vec3{c0}`, `c1=vec3{c1}`, `c2=vec3{c2}`."
            ),
            gold_glsl=glsl,
            thinking_notes=f"Implement the Lygia `{slug}` generative algorithm on normalized `uv` at `u_time=1.5`, normalize scalar response into `[0,1]`, and interpolate linearly across the 3-stop palette.",
        ))

    # ---- TRAIN 1D: patriciogonzalezvivo/lygia Space Transforms & Patterns (4) ----
    lygia_space_specs = [
        ("brick", "space/brickTile.glsl", """vec4 bt = brickTile(uv, vec2(6.0, 10.0));
    vec2 f = bt.xy;
    float mortar = step(0.06, f.x) * step(0.08, f.y) * step(f.x, 0.94) * step(f.y, 0.92);
    float hash = fract(sin(dot(bt.zw, vec2(127.1, 311.7))) * 43758.5453);
    vec3 brickCol = mix(vec3(0.62, 0.24, 0.16), vec3(0.84, 0.42, 0.26), hash);
    vec3 col = mix(vec3(0.82, 0.80, 0.76), brickCol, mortar);""", "Staggered 6x10 terracotta brick tiling (`brickTile`) with per-brick deterministic color variation and light mortar lines"),
        ("hex", "space/hexTile.glsl", """vec4 ht = hexTile(uv * 6.0);
    float edge = 1.0 - smoothstep(0.42, 0.48, max(abs(ht.x), abs(ht.x) * 0.5 + abs(ht.y) * 0.866025));
    float h = fract(sin(dot(ht.zw, vec2(41.3, 289.1))) * 43758.5453);
    vec3 tileCol = mix(vec3(0.14, 0.44, 0.68), vec3(0.24, 0.84, 0.78), h);
    vec3 col = mix(vec3(0.06, 0.10, 0.18), tileCol, edge);""", "Hexagonal lattice tiling (`hexTile(uv * 6.0)`) with per-hex hash-tinted ocean/teal fills and dark grout borders"),
        ("kaleidoscope", "space/kaleidoscope.glsl", """vec2 ku = kaleidoscope(uv, 8.0, 0.25);
    float r = length(ku - 0.5);
    float w = 0.5 + 0.5 * sin(ku.x * 26.0 + ku.y * 18.0);
    vec3 col = mix(vec3(0.12, 0.10, 0.28), vec3(0.95, 0.36, 0.56), w);
    col = mix(col, vec3(0.98, 0.86, 0.30), smoothstep(0.32, 0.08, r));""", "8-fold kaleidoscope mirror symmetry (`kaleidoscope(uv, 8.0, 0.25)`) folding sinusoidal stripes and a golden core"),
        ("polar", "space/cart2polar.glsl", """vec2 pol = cart2polar(uv * 2.0 - 1.0);
    float rings = 0.5 + 0.5 * sin(pol.x * 24.0 - pol.y * 6.0);
    float spokes = 0.5 + 0.5 * cos(pol.y * 12.0);
    vec3 col = mix(vec3(0.08, 0.12, 0.24), vec3(0.24, 0.78, 0.92), rings * 0.7 + spokes * 0.3);
    col += 0.25 * vec3(0.96, 0.52, 0.20) * smoothstep(0.6, 0.0, pol.x);""", "Cartesian-to-polar spiral interference (`cart2polar(uv*2-1)`) with 6-arm spiral waves and 12 radial spokes"),
    ]
    for slug, rel, body_code, desc in lygia_space_specs:
        helper = _lygia_lib(rel)
        glsl = f"""{_lygia_header()}
{helper}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    {body_code}
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_lygia_space_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="space_pattern",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file=rel,
            title=f"Lygia Space Pattern: {slug}",
            spec_text=f"Synthesize a `#version 300 es` WebGL2 fragment shader reproducing this 256x256 procedural space pattern: {desc}.",
            gold_glsl=glsl,
            thinking_notes=f"Apply the Lygia `{rel}` coordinate transformation to normalized UV coordinates and shade the resulting cell/symmetric coordinates cleanly.",
        ))

    # ---- TRAIN 1E: stackgl/glsl-smooth-min (3) ----
    smin_specs = [
        ("exp", "exp.glsl", "smin(length(p - vec3(-0.34, 0.08, 0.0)) - 0.42, length(p - vec3(0.34, -0.06, 0.0)) - 0.38, 6.0)", (0.94, 0.40, 0.28), (1.00, 0.80, 0.52), "Exponential smooth-minimum (`smin` k=6.0) blending two 3D spheres at (-0.34,0.08,0) r=0.42 and (0.34,-0.06,0) r=0.38"),
        ("poly", "poly.glsl", "smin(length(p - vec3(-0.32, 0.0, 0.0)) - 0.40, length(max(abs(p - vec3(0.32, 0.04, 0.0)) - vec3(0.30), 0.0)) - 0.04, 0.28)", (0.24, 0.76, 0.90), (0.76, 0.96, 1.00), "Polynomial smooth-minimum (`smin` k=0.28) blending a 3D sphere (r=0.40) and rounded cube (half-extent 0.30, r=0.04)"),
        ("pow", "pow.glsl", "smin(max(length(p - vec3(0.0, 0.26, 0.0)) - 0.38, 0.001), max(length(p - vec3(0.0, -0.26, 0.0)) - 0.40, 0.001), 6.0) - 0.05", (0.68, 0.36, 0.94), (0.96, 0.70, 1.00), "Power smooth-minimum (`smin` k=6.0) vertically blending two stacked metaballs into an hourglass sculpture"),
    ]
    for slug, fname, expr, alb, rim, desc in smin_specs:
        helper = _load_clean_glsl("stackgl/glsl-smooth-min", fname)
        glsl = _make_raymarch_3d_shader(
            helper_code=helper,
            sdf_expr=expr,
            cam_pos=(0.95, 0.70, 2.15),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=(0.6, 0.85, 0.55),
            albedo=alb,
            rim_color=rim,
            bg_bot=(0.07, 0.08, 0.14),
            bg_top=(0.16, 0.20, 0.30),
        )
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_stackgl_smin_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="3d_raymarch_sdf",
            oss_repo="stackgl/glsl-smooth-min",
            oss_file=fname,
            title=f"stackgl Smooth-Min 3D Blend: {slug}",
            spec_text=f"Synthesize a `#version 300 es` WebGL2 raymarching fragment shader reproducing this 256x256 smooth-blended 3D SDF: {desc}, camera at `(0.95,0.70,2.15)` looking at origin, albedo `vec3{alb}`, rim `vec3{rim}`.",
            gold_glsl=glsl,
            thinking_notes=f"Combine the two 3D primitives with stackgl's `{fname}` `smin` operator inside the raymarching `mapScene(p)` function, estimate normals via finite differences, and shade with diffuse + specular + Fresnel + floor plane.",
        ))

    # ---- TRAIN 1F: stackgl BRDFs: Blinn-Phong (2) & Oren-Nayar (2) ----
    bp_helper = _load_clean_glsl("stackgl/glsl-specular-blinn-phong", "index.glsl")
    for idx, (shin, alb, ldir) in enumerate([
        (16.0, (0.88, 0.26, 0.24), (0.65, 0.78, 0.60)),
        (64.0, (0.18, 0.62, 0.92), (-0.55, 0.82, 0.62)),
    ], 1):
        glsl = _make_raymarch_3d_shader(
            helper_code=bp_helper,
            sdf_expr="min(length(p) - 0.66, length(vec2(length(p.xz) - 0.82, p.y + 0.15)) - 0.14)",
            cam_pos=(0.6, 0.9, 2.2),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=ldir,
            albedo=alb,
            rim_color=(0.95, 0.95, 1.0),
            bg_bot=(0.06, 0.07, 0.12),
            bg_top=(0.14, 0.18, 0.28),
            spec_expr=f"blinnPhongSpecular(L, V, N, {shin:.1f})",
        )
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_stackgl_blinn_phong_{idx}",
            split="train",
            track="glsl-image-to-shader",
            category="lighting_brdf",
            oss_repo="stackgl/glsl-specular-blinn-phong",
            oss_file="index.glsl",
            title=f"Blinn-Phong Specular BRDF Sphere+Ring (shininess={int(shin)})",
            spec_text=f"Synthesize a `#version 300 es` raymarching shader for a sphere (r=0.66) surrounded by a horizontal torus ring (R=0.82, r=0.14, y=-0.15) lit with Blinn-Phong specular (`shininess={shin:.1f}`), light `normalize(vec3{ldir})`, albedo `vec3{alb}`, camera `(0.6,0.9,2.2)`.",
            gold_glsl=glsl,
            thinking_notes=f"Raymarch the union of sphere and equatorial torus, then evaluate `blinnPhongSpecular(L, V, N, {shin:.1f})` with half-vector `normalize(V + L)` for crisp specular highlights.",
        ))

    on_helper = _load_clean_glsl("stackgl/glsl-diffuse-oren-nayar", "index.glsl")
    for idx, (rough, alb, ldir) in enumerate([
        (0.85, (0.86, 0.62, 0.40), (0.72, 0.68, 0.48)),
        (0.35, (0.42, 0.78, 0.56), (-0.60, 0.75, 0.55)),
    ], 1):
        glsl = _make_raymarch_3d_shader(
            helper_code=on_helper,
            sdf_expr="length(p) - 0.72",
            cam_pos=(0.0, 0.55, 2.05),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=ldir,
            albedo=alb,
            rim_color=(0.92, 0.86, 0.72),
            bg_bot=(0.08, 0.09, 0.12),
            bg_top=(0.18, 0.20, 0.26),
            diff_expr=f"orenNayarDiffuse(L, V, N, {rough:.2f}, 1.0)",
            spec_expr="0.08 * pow(max(dot(N, normalize(L + V)), 0.0), 12.0)",
        )
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_stackgl_oren_nayar_{idx}",
            split="train",
            track="glsl-image-to-shader",
            category="lighting_brdf",
            oss_repo="stackgl/glsl-diffuse-oren-nayar",
            oss_file="index.glsl",
            title=f"Oren-Nayar Rough Diffuse BRDF Sphere (roughness={rough:.2f})",
            spec_text=f"Synthesize a `#version 300 es` raymarching shader for a matte 3D sphere (r=0.72) shaded with the Oren-Nayar rough diffuse BRDF (`roughness={rough:.2f}`, `albedo=1.0`), light `normalize(vec3{ldir})`, base color `vec3{alb}`, camera `(0.0,0.55,2.05)`.",
            gold_glsl=glsl,
            thinking_notes=f"Evaluate the Oren-Nayar microfacet diffuse model with roughness {rough:.2f} using view/light elevation and azimuthal angles on the sphere surface normal.",
        ))

    # ---- TRAIN 1G: dmnsgn/glsl-tone-map (7) ----
    for fname, exposure, desc in [
        ("aces.glsl", 1.15, "Narkowicz ACES filmic tone mapping (exposure 1.15)"),
        ("agx.glsl", 1.25, "AgX filmic tone mapping with inset/outset matrices (exposure 1.25)"),
        ("filmic.glsl", 1.20, "Jim Hejl / Richard Burgess-Dawson Filmic tone mapping (exposure 1.20)"),
        ("lottes.glsl", 1.10, "Timothy Lottes tone mapping curve (exposure 1.10)"),
        ("reinhard2.glsl", 1.35, "Extended Reinhard2 tone mapping with white-point rolloff (exposure 1.35)"),
        ("uchimura.glsl", 1.15, "Uchimura Gran Turismo tone mapping curve (exposure 1.15)"),
        ("uncharted2.glsl", 1.40, "Uncharted 2 / Hable filmic tone mapping (exposure 1.40)"),
    ]:
        body, fn = _extract_tone_map_fn(fname)
        # Note: filmic.glsl already outputs sRGB; keep consistent gamma for non-filmic
        gamma_line = "col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));" if fname != "filmic.glsl" else "col = clamp(col, 0.0, 1.0);"
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 hdr = texture(u_tex0, uv).rgb * {exposure:.2f};
    vec3 col = {fn}(hdr);
    {gamma_line}
    fragColor = vec4(col, 1.0);
}}
"""
        slug = fname.replace(".glsl", "")
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_tonemap_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="color_tonemap",
            oss_repo="dmnsgn/glsl-tone-map",
            oss_file=f"packages/glsl-tone-map/{fname}",
            title=f"HDR Tone Mapping: {slug}",
            spec_text=(
                f"Given the input HDR texture `u_tex0` and the rendered target image, synthesize a `#version 300 es` "
                f"post-processing fragment shader applying {desc} to `texture(u_tex0, uv).rgb * {exposure:.2f}`"
                + (" (already gamma-encoded)." if fname == "filmic.glsl" else " followed by sRGB gamma `1/2.2`.")
            ),
            gold_glsl=glsl,
            input_scene="hdr_spheres",
            thinking_notes=f"Sample the floating-point HDR scene from `u_tex0`, scale by exposure {exposure:.2f}, apply the `{slug}` tone-mapping operator, and encode to display sRGB.",
        ))

    # ---- TRAIN 1H: jamieowen/glsl-blend (7) ----
    for fname, opacity, desc in [
        ("multiply.glsl", 0.85, "Multiply blend (opacity 0.85)"),
        ("screen.glsl", 0.85, "Screen blend (opacity 0.85)"),
        ("overlay.glsl", 0.90, "Overlay blend (opacity 0.90)"),
        ("soft-light.glsl", 0.90, "Soft-Light blend (opacity 0.90)"),
        ("hard-light.glsl", 0.85, "Hard-Light blend (opacity 0.85)"),
        ("difference.glsl", 0.90, "Difference blend (opacity 0.90)"),
        ("exclusion.glsl", 0.90, "Exclusion blend (opacity 0.90)"),
    ]:
        body, fn = _extract_blend_fn(fname)
        # Some jamieowen files (hard-light) call blendOverlay; inline overlay if needed
        extra_dep = ""
        if "blendOverlay" in body and fname != "overlay.glsl":
            ov_body, _ = _extract_blend_fn("overlay.glsl")
            extra_dep = ov_body + "\n"
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{extra_dep}{body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 base = texture(u_tex0, uv).rgb;
    vec3 blend = mix(vec3(0.96, 0.34, 0.22), vec3(0.18, 0.44, 0.92), clamp(uv.x * 0.65 + uv.y * 0.35, 0.0, 1.0));
    vec3 col = {fn}(base, blend, {opacity:.2f});
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""
        slug = fname.replace(".glsl", "").replace("-", "_")
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_blend_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="color_blend",
            oss_repo="jamieowen/glsl-blend",
            oss_file=fname,
            title=f"Photoshop Blend Mode: {slug}",
            spec_text=(
                f"Given input image `u_tex0`, synthesize a `#version 300 es` fragment shader that composites `u_tex0` with a diagonal "
                f"coral-to-cobalt gradient (`mix(vec3(0.96,0.34,0.22), vec3(0.18,0.44,0.92), uv.x*0.65 + uv.y*0.35)`) using {desc}."
            ),
            gold_glsl=glsl,
            input_scene="geometric_studio",
            thinking_notes=f"Sample `base` from `u_tex0`, synthesize the diagonal coral-to-cobalt `blend` layer, and apply `{fn}(base, blend, {opacity:.2f})`.",
        ))

    # ---- TRAIN 1I: hughsk/glsl-dither (3) ----
    luma_body = _load_clean_glsl("hughsk/glsl-luma", "index.glsl")
    for fname, fn_name, scene_name in [
        ("2x2.glsl", "dither2x2", "geometric_studio"),
        ("4x4.glsl", "dither4x4", "hdr_spheres"),
        ("8x8.glsl", "dither8x8", "color_wheel_grid"),
    ]:
        d_body = _load_clean_glsl("hughsk/glsl-dither", fname)
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{luma_body}
{d_body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 src = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);
    float d = {fn_name}(gl_FragCoord.xy, luma(src));
    vec3 col = mix(vec3(0.08, 0.11, 0.18), vec3(0.96, 0.93, 0.84), d);
    fragColor = vec4(col, 1.0);
}}
"""
        slug = fname.replace(".glsl", "")
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_dither_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="postprocess_filter",
            oss_repo="hughsk/glsl-dither",
            oss_file=fname,
            title=f"Ordered Bayer Dithering ({slug})",
            spec_text=(
                f"Given input image `u_tex0`, synthesize a `#version 300 es` ordered dithering shader using a {slug} Bayer threshold "
                f"matrix on pixel coordinates `gl_FragCoord.xy` and Rec.709 luminance `luma(src)`, mapping 0 -> `vec3(0.08,0.11,0.18)` "
                f"and 1 -> `vec3(0.96,0.93,0.84)`."
            ),
            gold_glsl=glsl,
            input_scene=scene_name,
            thinking_notes=f"Compute Rec.709 luminance of `u_tex0`, compare against the {slug} Bayer threshold matrix at `mod(gl_FragCoord.xy, ...)`, and map binary output to ink/cream duotone.",
        ))

    # ---- TRAIN 1J: hughsk/glsl-hsv2rgb (2), hughsk/glsl-luma (1), hughsk/glsl-fog (2) ----
    hsv_body = _load_clean_glsl("hughsk/glsl-hsv2rgb", "index.glsl")
    train.append(ShaderSpec(
        task_id="w28b_t1_train_hsv_wheel",
        split="train",
        track="glsl-image-to-shader",
        category="color_space",
        oss_repo="hughsk/glsl-hsv2rgb",
        oss_file="index.glsl",
        title="HSV Polar Swirl Spectrum",
        spec_text="Synthesize a `#version 300 es` fragment shader rendering a polar HSV spiral where `hue = fract(atan(p.y, p.x)/(2*PI) + r*0.45)`, `sat = clamp(r*1.15, 0, 1)`, `val = 1.0 - 0.35*smoothstep(0.55, 1.05, r)` over centered `p = uv*2 - 1`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{hsv_body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    float ang = atan(p.y, p.x) / 6.2831853 + 0.5;
    vec3 col = hsv2rgb(vec3(fract(ang + r * 0.45), clamp(r * 1.15, 0.0, 1.0), 1.0 - 0.35 * smoothstep(0.55, 1.05, r)));
    fragColor = vec4(col, 1.0);
}}
""",
        thinking_notes="Convert centered UV to polar `(r, ang)`, twist hue proportionally to radius `r * 0.45`, attenuate value near corners, and convert HSV to RGB.",
    ))
    train.append(ShaderSpec(
        task_id="w28b_t1_train_hsv_bands",
        split="train",
        track="glsl-image-to-shader",
        category="color_space",
        oss_repo="hughsk/glsl-hsv2rgb",
        oss_file="index.glsl",
        title="Quantized HSV Wave Ribbon",
        spec_text="Synthesize a `#version 300 es` fragment shader rendering 8 quantized horizontal HSV color ribbons deformed by `0.08 * sin(uv.x * 12.0)` with saturation `0.82` and vertical brightness modulation `0.55 + 0.45 * uv.y`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{hsv_body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float yw = uv.y + 0.08 * sin(uv.x * 12.0);
    float band = floor(yw * 8.0) / 8.0;
    vec3 col = hsv2rgb(vec3(fract(band + 0.1), 0.82, 0.55 + 0.45 * clamp(uv.y, 0.0, 1.0)));
    fragColor = vec4(col, 1.0);
}}
""",
        thinking_notes="Deform vertical coordinate by a 12-radian sine wave, quantize into 8 discrete hue bands, and evaluate `hsv2rgb`.",
    ))
    train.append(ShaderSpec(
        task_id="w28b_t1_train_luma_posterize",
        split="train",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="hughsk/glsl-luma",
        oss_file="index.glsl",
        title="5-Band Luminance Thermal Posterization",
        spec_text="Given input `u_tex0`, compute Rec.709 luminance `luma(src)`, quantize into 5 discrete levels (`floor(lum * 5.0) / 4.0`), and map through a 3-stop thermal ramp: navy `(0.08,0.10,0.28)` -> crimson `(0.86,0.22,0.34)` -> gold `(0.98,0.92,0.44)`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{luma_body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float lum = clamp(luma(clamp(texture(u_tex0, uv).rgb, 0.0, 1.0)), 0.0, 0.999);
    float q = floor(lum * 5.0) / 4.0;
    vec3 col = q < 0.5
        ? mix(vec3(0.08, 0.10, 0.28), vec3(0.86, 0.22, 0.34), q * 2.0)
        : mix(vec3(0.86, 0.22, 0.34), vec3(0.98, 0.92, 0.44), (q - 0.5) * 2.0);
    fragColor = vec4(col, 1.0);
}}
""",
        input_scene="geometric_studio",
        thinking_notes="Extract Rec.709 luminance from `u_tex0`, quantize into 5 uniform bands, and map through the navy-crimson-gold thermal ramp.",
    ))

    for fname, fn_call, density, fog_col, slug in [
        ("exp.glsl", "fogFactorExp(t, 0.22)", 0.22, (0.64, 0.76, 0.88), "exp"),
        ("exp2.glsl", "fogFactorExp2(t, 0.18)", 0.18, (0.86, 0.68, 0.56), "exp2"),
    ]:
        fog_body = _load_clean_glsl("hughsk/glsl-fog", fname)
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{fog_body}
float mapPillars(vec3 p) {{
    vec3 q = p;
    q.xz = mod(p.xz + 1.1, 2.2) - 1.1;
    float cyl = length(q.xz) - 0.28;
    float flr = p.y + 0.65;
    return min(cyl, flr);
}}
void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 ro = vec3(1.1, 0.45, 0.0);
    vec3 rd = normalize(vec3(uv.x, uv.y - 0.12, 1.4));
    vec3 fogC = vec3({fog_col[0]:.3f}, {fog_col[1]:.3f}, {fog_col[2]:.3f});
    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < 80; i++) {{
        float d = mapPillars(ro + rd * t);
        if (d < 0.002) {{ hit = true; break; }}
        if (t > 16.0) break;
        t += d;
    }}
    vec3 col = fogC;
    if (hit) {{
        vec3 p = ro + rd * t;
        vec2 e = vec2(0.002, -0.002);
        vec3 N = normalize(e.xyy*mapPillars(p+e.xyy)+e.yyx*mapPillars(p+e.yyx)+e.yxy*mapPillars(p+e.yxy)+e.xxx*mapPillars(p+e.xxx));
        float diff = max(dot(N, normalize(vec3(0.5, 0.8, -0.4))), 0.0);
        vec3 surf = vec3(0.24, 0.30, 0.38) * (0.25 + 0.75 * diff);
        float f = {fn_call};
        col = mix(surf, fogC, f);
    }}
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_fog_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="3d_raymarch_sdf",
            oss_repo="hughsk/glsl-fog",
            oss_file=fname,
            title=f"Infinite Pillars with Exponential Depth Fog ({slug})",
            spec_text=f"Synthesize a `#version 300 es` raymarching shader for an infinite 2.2-spaced grid of vertical cylinders (r=0.28) on floor `y=-0.65`, camera `(1.1,0.45,0)` looking along `+Z` (pitch -0.12), attenuated into fog color `vec3{fog_col}` via `{fn_call}`.",
            gold_glsl=glsl,
            thinking_notes=f"Tile XZ coordinates modulo 2.2 to raymarch infinite cylindrical columns, compute Lambertian shading, and blend into the atmospheric fog color using `{fn_call}`.",
        ))

    # ---- TRAIN 1K: Jam3/glsl-fast-gaussian-blur (2) ----
    for taps, direction, scene_name in [(5, (2.5, 0.0), "geometric_studio"), (9, (0.0, 2.5), "color_wheel_grid")]:
        gb_body = _load_clean_glsl("Jam3/glsl-fast-gaussian-blur", f"{taps}.glsl")
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{gb_body}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    fragColor = blur{taps}(u_tex0, uv, u_resolution, vec2({direction[0]:.1f}, {direction[1]:.1f}));
}}
"""
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_gaussian_blur{taps}",
            split="train",
            track="glsl-image-to-shader",
            category="postprocess_filter",
            oss_repo="Jam3/glsl-fast-gaussian-blur",
            oss_file=f"{taps}.glsl",
            title=f"Fast Linear-Sampled {taps}-Tap Gaussian Blur",
            spec_text=f"Given input image `u_tex0`, synthesize a `#version 300 es` separable {taps}-tap Gaussian blur shader with blur direction `vec2{direction}` and resolution `u_resolution`.",
            gold_glsl=glsl,
            input_scene=scene_name,
            thinking_notes=f"Implement the linear-interpolation-optimized {taps}-tap Gaussian kernel sampling `u_tex0` symmetrically along `vec2{direction} / u_resolution`.",
        ))

    # ---- TRAIN 1L: CesiumGS/cesium Builtin GLSL Functions (4) ----
    for slug, fname, main_body, scene_name, desc in [
        ("hsb2rgb", "HSBToRGB.glsl", """vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 col = czm_HSBToRGB(vec3(uv.x, 0.85, 0.25 + 0.75 * uv.y));
    fragColor = vec4(col, 1.0);""", None, "Cesium `czm_HSBToRGB` color sweep (hue=uv.x, saturation=0.85, brightness=0.25+0.75*uv.y)"),
        ("hsl2rgb", "HSLToRGB.glsl", """vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 col = czm_HSLToRGB(vec3(fract(uv.x + 0.15 * sin(uv.y * 6.28318)), 0.88, 0.15 + 0.70 * uv.y));
    fragColor = vec4(col, 1.0);""", None, "Cesium `czm_HSLToRGB` wavy spectrum (hue=uv.x + 0.15*sin(2*PI*uv.y), sat=0.88, lightness=0.15+0.70*uv.y)"),
        ("aces", "acesTonemapping.glsl", """vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 hdr = texture(u_tex0, uv).rgb * 1.30;
    vec3 col = pow(clamp(czm_acesTonemapping(hdr), 0.0, 1.0), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);""", "hdr_spheres", "Cesium `czm_acesTonemapping` applied to `u_tex0 * 1.30` with sRGB gamma `1/2.2`"),
        ("saturation", "saturation.glsl", """vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 src = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);
    float adj = mix(0.15, 2.20, uv.x);
    vec3 col = clamp(czm_saturation(src, adj), 0.0, 1.0);
    fragColor = vec4(col, 1.0);""", "color_wheel_grid", "Cesium `czm_saturation` split-ramp filter varying saturation adjustment linearly left-to-right from 0.15 to 2.20 on `u_tex0`"),
    ]:
        fn_code = _load_cesium_fn(fname)
        glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{fn_code}
void main() {{
    {main_body}
}}
"""
        train.append(ShaderSpec(
            task_id=f"w28b_t1_train_cesium_{slug}",
            split="train",
            track="glsl-image-to-shader",
            category="color_space" if scene_name is None else "color_tonemap",
            oss_repo="CesiumGS/cesium",
            oss_file=f"packages/engine/Source/Shaders/Builtin/Functions/{fname}",
            title=f"Cesium Builtin Shader: {slug}",
            spec_text=f"Synthesize a `#version 300 es` WebGL2 fragment shader reproducing this 256x256 render using {desc}.",
            gold_glsl=glsl,
            input_scene=scene_name,
            thinking_notes=f"Integrate Cesium's `{fname}` color transformation verbatim and drive it with normalized screen UV coordinates.",
        ))

    # ---- TRAIN 1M: mrdoob/three.js ShaderChunk (3) ----
    tm_chunk = _load_three_chunk("tonemapping_pars_fragment.glsl.js")
    # Extract ReinhardToneMapping & ACESFilmicToneMapping safely
    train.append(ShaderSpec(
        task_id="w28b_t1_train_threejs_reinhard",
        split="train",
        track="glsl-image-to-shader",
        category="color_tonemap",
        oss_repo="mrdoob/three.js",
        oss_file="src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js",
        title="Three.js ReinhardToneMapping Pass",
        spec_text="Given HDR input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing Three.js `ReinhardToneMapping` (`c*exp / (1 + c*exp)`) with `toneMappingExposure = 1.45` and sRGB gamma `1/2.2`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
#define saturate(a) clamp(a, 0.0, 1.0)
const float toneMappingExposure = 1.45;
vec3 ReinhardToneMapping(vec3 color) {{
    color *= toneMappingExposure;
    return saturate(color / (vec3(1.0) + color));
}}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 col = ReinhardToneMapping(texture(u_tex0, uv).rgb);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}}
""",
        input_scene="hdr_spheres",
        thinking_notes="Apply Three.js `ReinhardToneMapping` with exposure 1.45 to the linear HDR scene in `u_tex0`, followed by sRGB gamma encoding.",
    ))
    train.append(ShaderSpec(
        task_id="w28b_t1_train_threejs_aces_filmic",
        split="train",
        track="glsl-image-to-shader",
        category="color_tonemap",
        oss_repo="mrdoob/three.js",
        oss_file="src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js",
        title="Three.js ACESFilmicToneMapping (RRT+ODT)",
        spec_text="Given HDR input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing Three.js `ACESFilmicToneMapping` (Stephen Hill RRT+ODT matrices, exposure `1.25`) followed by sRGB gamma `1/2.2`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
#define saturate(a) clamp(a, 0.0, 1.0)
vec3 RRTAndODTFit(vec3 v) {{
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}}
vec3 ACESFilmicToneMapping(vec3 color) {{
    const mat3 ACESInputMat = mat3(
        vec3(0.59719, 0.07600, 0.02840),
        vec3(0.35458, 0.90834, 0.13383),
        vec3(0.04823, 0.01566, 0.83777)
    );
    const mat3 ACESOutputMat = mat3(
        vec3( 1.60475, -0.10208, -0.00327),
        vec3(-0.53108,  1.10813, -0.07276),
        vec3(-0.07367, -0.00605,  1.07602)
    );
    color *= 1.25 / 0.6;
    color = ACESInputMat * color;
    color = RRTAndODTFit(color);
    color = ACESOutputMat * color;
    return saturate(color);
}}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 col = ACESFilmicToneMapping(texture(u_tex0, uv).rgb);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}}
""",
        input_scene="hdr_spheres",
        thinking_notes="Use Three.js's ACES RRT+ODT input/output 3x3 matrices with pre-exposure `1.25 / 0.6` and gamma `1/2.2`.",
    ))
    train.append(ShaderSpec(
        task_id="w28b_t1_train_threejs_ggx_brdf",
        split="train",
        track="glsl-image-to-shader",
        category="lighting_brdf",
        oss_repo="mrdoob/three.js",
        oss_file="src/renderers/shaders/ShaderChunk/bsdfs.glsl.js",
        title="Three.js GGX Microfacet Specular Raymarched Sphere",
        spec_text="Synthesize a `#version 300 es` raymarching shader for a metallic 3D sphere (r=0.70) shaded with Three.js GGX Trowbridge-Reitz NDF `D_GGX(alpha, dotNH)` (`roughness=0.28`) + Schlick Fresnel (`F0=vec3(0.95,0.64,0.54)` copper) + Lambertian base.",
        gold_glsl=_make_raymarch_3d_shader(
            helper_code="""float D_GGX(float alpha, float dotNH) {
    float a2 = alpha * alpha;
    float denom = dotNH * dotNH * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * denom * denom);
}""",
            sdf_expr="length(p) - 0.70",
            cam_pos=(0.0, 0.50, 2.05),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=(0.60, 0.80, 0.55),
            albedo=(0.95, 0.64, 0.54),
            rim_color=(1.00, 0.82, 0.68),
            bg_bot=(0.06, 0.07, 0.12),
            bg_top=(0.16, 0.18, 0.28),
            spec_expr="0.35 * D_GGX(0.28 * 0.28, max(dot(N, normalize(L + V)), 0.0))",
        ),
        thinking_notes="Raymarch the r=0.70 sphere and evaluate Three.js's GGX Trowbridge-Reitz normal distribution function `D_GGX(alpha=0.28^2, dotNH)` for copper-tinted metallic specular response.",
    ))

    # =========================================================================
    # EVAL TRACK 1 (18 tasks — 100% strictly disjoint EVAL_REPOS!)
    # =========================================================================

    # 1. ashima/webgl-noise (4)
    ashima_specs = [
        ("simplex2d", "src/noise2D.glsl", "float v = 0.5 + 0.5 * (0.60 * snoise(uv * 4.5) + 0.30 * snoise(uv * 9.0) + 0.15 * snoise(uv * 18.0));", (0.06, 0.14, 0.28), (0.20, 0.68, 0.74), (0.98, 0.90, 0.58), "3-octave Ashima 2D Simplex fBM (scales 4.5, 9.0, 18.0 with weights 0.60, 0.30, 0.15) mapped through deep-blue -> teal -> sand ramp"),
        ("classic2d", "src/classicnoise2D.glsl", "float v = 1.0 - abs(cnoise(uv * 6.0 + vec2(0.4, 0.2)));", (0.10, 0.06, 0.20), (0.86, 0.32, 0.44), (1.00, 0.92, 0.66), "Ashima 2D Classic Perlin ridged noise `1.0 - abs(cnoise(uv*6 + (0.4,0.2)))` mapped through dark-plum -> coral -> pale-gold ramp"),
        ("cellular2d", "src/cellular2D.glsl", "vec2 F = cellular(uv * 6.5); float v = clamp(F.y - F.x, 0.0, 1.0) * 1.4;", (0.05, 0.10, 0.18), (0.22, 0.78, 0.66), (0.94, 1.00, 0.88), "Ashima 2D Worley cellular crystal ridges `1.4 * (F2 - F1)` at scale 6.5 in slate -> mint -> white palette"),
        ("simplex3d_sphere", "src/noise3D.glsl", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "3D raymarched sphere (r=0.72) textured with Ashima 3D Simplex marble bands `sin(p.y*8 + 3*snoise(p*3.2))` and Phong lighting"),
    ]
    for slug, rel, expr, c0, c1, c2, desc in ashima_specs:
        helper = _load_clean_glsl("ashima/webgl-noise", rel)
        if slug == "simplex3d_sphere":
            glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{helper}
void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 ro = vec3(0.0, 0.25, 2.05);
    vec3 rd = normalize(vec3(uv, -1.65));
    vec3 bg = mix(vec3(0.07, 0.08, 0.14), vec3(0.16, 0.20, 0.32), clamp(uv.y + 0.5, 0.0, 1.0));
    float b = dot(ro, rd);
    float c = dot(ro, ro) - 0.72 * 0.72;
    float h = b * b - c;
    vec3 col = bg;
    if (h > 0.0) {{
        float t = -b - sqrt(h);
        vec3 p = ro + rd * t;
        vec3 N = normalize(p);
        vec3 L = normalize(vec3(0.65, 0.80, 0.55));
        float band = 0.5 + 0.5 * sin(p.y * 8.0 + 3.0 * snoise(p * 3.2));
        vec3 alb = mix(vec3(0.16, 0.34, 0.68), vec3(0.95, 0.86, 0.72), band);
        float diff = max(dot(N, L), 0.0);
        float spec = pow(max(dot(N, normalize(L - rd)), 0.0), 32.0);
        col = alb * (0.20 + 0.85 * diff) + vec3(0.65) * spec;
    }}
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}}
"""
        else:
            glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{helper}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    {expr}
    float t = clamp(v, 0.0, 1.0);
    vec3 col = t < 0.5
        ? mix(vec3({c0[0]:.3f},{c0[1]:.3f},{c0[2]:.3f}), vec3({c1[0]:.3f},{c1[1]:.3f},{c1[2]:.3f}), t * 2.0)
        : mix(vec3({c1[0]:.3f},{c1[1]:.3f},{c1[2]:.3f}), vec3({c2[0]:.3f},{c2[1]:.3f},{c2[2]:.3f}), (t - 0.5) * 2.0);
    fragColor = vec4(col, 1.0);
}}
"""
        ev.append(ShaderSpec(
            task_id=f"w28b_t1_eval_ashima_{slug}",
            split="eval",
            track="glsl-image-to-shader",
            category="procedural_noise",
            oss_repo="ashima/webgl-noise",
            oss_file=rel,
            title=f"Ashima WebGL Noise: {slug}",
            spec_text=f"Synthesize a `#version 300 es` WebGL2 fragment shader reproducing this 256x256 render: {desc}.",
            gold_glsl=glsl,
            thinking_notes=f"Implement Ashima's `{rel}` noise algorithm and map the scalar/3D field to the target color palette cleanly.",
        ))

    # 2. stegu/psrdnoise (2)
    p2_code = _load_clean_glsl("stegu/psrdnoise", "src/psrdnoise2.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_psrdnoise2",
        split="eval",
        track="glsl-image-to-shader",
        category="procedural_noise",
        oss_repo="stegu/psrdnoise",
        oss_file="src/psrdnoise2.glsl",
        title="Stegu PSRDNoise 2D Flow-Shaded Ridges",
        spec_text="Synthesize a `#version 300 es` fragment shader using Stefan Gustavson's 2D periodic rotated simplex noise `psrdnoise(uv * 5.0, vec2(5.0), 1.5, grad)` combining value `0.5 + 0.5*n` and analytic gradient shading `0.5 + 0.5*dot(normalize(vec3(grad, 1.5)), normalize(vec3(0.6,0.7,0.8)))` into an ocean-indigo to gold palette.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
{p2_code}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 g1, g2;
    float n = 0.65 * psrdnoise(uv * 5.0, vec2(5.0), u_time, g1) + 0.35 * psrdnoise(uv * 10.0, vec2(10.0), u_time * 1.4, g2);
    vec2 g = 0.65 * g1 + 0.35 * g2;
    vec3 N = normalize(vec3(-g * 0.45, 1.0));
    float lit = clamp(dot(N, normalize(vec3(0.6, 0.7, 0.8))), 0.0, 1.0);
    float h = clamp(0.5 + 0.5 * n, 0.0, 1.0);
    vec3 base = mix(vec3(0.10, 0.22, 0.46), vec3(0.95, 0.78, 0.36), h);
    vec3 col = base * (0.30 + 0.85 * lit);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
""",
        thinking_notes="Use two octaves of `psrdnoise2` with analytic gradient vectors to form a perturbed surface normal `N`, lighting the height-colored terrain smoothly.",
    ))
    p3_code = _load_clean_glsl("stegu/psrdnoise", "src/psrdnoise3.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_psrdnoise3",
        split="eval",
        track="glsl-image-to-shader",
        category="procedural_noise",
        oss_repo="stegu/psrdnoise",
        oss_file="src/psrdnoise3.glsl",
        title="Stegu PSRDNoise 3D Bump-Mapped Sphere",
        spec_text="Synthesize a `#version 300 es` fragment shader rendering a 3D sphere (r=0.72) bump-mapped with 3D `psrdnoise(p*3.5, vec3(0.0), 1.5, g)` analytic gradient perturbation, terracotta-amber albedo, and Blinn-Phong lighting.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
{p3_code}
void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 ro = vec3(0.0, 0.2, 2.05);
    vec3 rd = normalize(vec3(uv, -1.65));
    vec3 col = mix(vec3(0.06, 0.08, 0.14), vec3(0.14, 0.18, 0.28), clamp(uv.y + 0.5, 0.0, 1.0));
    float b = dot(ro, rd);
    float c = dot(ro, ro) - 0.72 * 0.72;
    float h = b * b - c;
    if (h > 0.0) {{
        vec3 p = ro + rd * (-b - sqrt(h));
        vec3 N = normalize(p);
        vec3 g;
        float n = psrdnoise(p * 3.5, vec3(0.0), u_time, g);
        vec3 Nb = normalize(N - 0.16 * (g - N * dot(N, g)));
        vec3 L = normalize(vec3(0.65, 0.80, 0.55));
        float diff = max(dot(Nb, L), 0.0);
        float spec = pow(max(dot(Nb, normalize(L - rd)), 0.0), 28.0);
        vec3 alb = mix(vec3(0.74, 0.28, 0.18), vec3(0.96, 0.74, 0.34), clamp(0.5 + 0.5 * n, 0.0, 1.0));
        col = alb * (0.18 + 0.88 * diff) + vec3(0.55) * spec;
    }}
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}}
""",
        thinking_notes="Project the analytic 3D `psrdnoise` gradient onto the sphere tangent plane (`g - N*dot(N,g)`) to compute exact bump-mapped normals for diffuse + specular shading.",
    ))

    # 3. Erkaman/glsl-cos-palette (2)
    cp_code = _load_clean_glsl("Erkaman/glsl-cos-palette", "index.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_cos_palette_plasma",
        split="eval",
        track="glsl-image-to-shader",
        category="color_space",
        oss_repo="Erkaman/glsl-cos-palette",
        oss_file="index.glsl",
        title="IQ Cosine Palette Interference Plasma",
        spec_text="Synthesize a `#version 300 es` fragment shader generating a radial sinusoidal interference pattern `t = 0.5*sin(length(p)*9 - 1.5) + 0.5*cos(p.x*5 - p.y*4)` colored with Inigo Quilez's `cosPalette(t, vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.00,0.10,0.20))`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
{cp_code}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    float t = 0.5 * sin(length(p) * 9.0 - u_time) + 0.5 * cos(p.x * 5.0 - p.y * 4.0);
    vec3 col = cosPalette(t * 0.65 + 0.5, vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.00, 0.10, 0.20));
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
""",
        thinking_notes="Evaluate radial+planar wave interference on centered coordinates and map scalar phase through Erkaman/IQ's `cosPalette`.",
    ))
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_cos_palette_torus",
        split="eval",
        track="glsl-image-to-shader",
        category="3d_raymarch_sdf",
        oss_repo="Erkaman/glsl-cos-palette",
        oss_file="index.glsl",
        title="Iridescent Cosine-Palette Raymarched Torus",
        spec_text="Synthesize a `#version 300 es` raymarching shader for a 3D torus (R=0.58, r=0.22) whose albedo is driven by view-angle `cosPalette(1.0 - max(dot(N, V), 0.0), vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.30,0.20,0.20))`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{cp_code}
float mapTorus(vec3 p) {{ return length(vec2(length(p.xz) - 0.58, p.y)) - 0.22; }}
vec3 calcN(vec3 p) {{
    vec2 e = vec2(0.0015, -0.0015);
    return normalize(e.xyy*mapTorus(p+e.xyy)+e.yyx*mapTorus(p+e.yyx)+e.yxy*mapTorus(p+e.yxy)+e.xxx*mapTorus(p+e.xxx));
}}
void main() {{
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 ro = vec3(1.45, 1.10, 1.85);
    vec3 ww = normalize(-ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
    vec3 vv = cross(uu, ww);
    vec3 rd = normalize(uv.x * uu + uv.y * vv + 1.65 * ww);
    vec3 col = mix(vec3(0.06, 0.07, 0.14), vec3(0.14, 0.18, 0.28), clamp(uv.y + 0.5, 0.0, 1.0));
    float t = 0.0;
    for (int i = 0; i < 84; i++) {{
        float d = mapTorus(ro + rd * t);
        if (d < 0.0012) {{
            vec3 p = ro + rd * t;
            vec3 N = calcN(p);
            vec3 V = -rd;
            vec3 L = normalize(vec3(0.6, 0.85, 0.55));
            vec3 irid = cosPalette(1.0 - max(dot(N, V), 0.0), vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.30, 0.20, 0.20));
            float diff = max(dot(N, L), 0.0);
            float spec = pow(max(dot(N, normalize(L + V)), 0.0), 36.0);
            col = irid * (0.22 + 0.85 * diff) + vec3(0.7) * spec;
            break;
        }}
        if (t > 12.0) break;
        t += d;
    }}
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}}
""",
        thinking_notes="Raymarch the torus and index `cosPalette` by Fresnel angle `1 - dot(N, V)` for smooth thin-film iridescence.",
    ))

    # 4. cabbibo/glsl-curl-noise (1) — uses ashima 3D simplex noise (also in EVAL_REPOS!)
    snoise3_eval = _load_clean_glsl("ashima/webgl-noise", "src/noise3D.glsl")
    curl_eval = _load_clean_glsl("cabbibo/glsl-curl-noise", "curl.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_cabbibo_curl",
        split="eval",
        track="glsl-image-to-shader",
        category="procedural_noise",
        oss_repo="cabbibo/glsl-curl-noise",
        oss_file="curl.glsl",
        title="Cabbibo 3D Curl Noise Velocity Field",
        spec_text="Synthesize a `#version 300 es` fragment shader visualizing a 2D slice (`z = 0.35 * u_time`) of Cabbibo's divergence-free 3D `curlNoise(vec3(uv * 2.8, 0.35 * u_time))`, mapping normalized curl direction `0.5 + 0.5 * normalize(c)` modulated by speed `clamp(length(c) * 0.45, 0.25, 1.0)`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
out vec4 fragColor;
{snoise3_eval}
{curl_eval}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 c = curlNoise(vec3(uv * 2.8, u_time * 0.35));
    vec3 dir = 0.5 + 0.5 * normalize(c + vec3(1e-5));
    float spd = clamp(length(c) * 0.45, 0.25, 1.0);
    fragColor = vec4(dir * spd, 1.0);
}}
""",
        thinking_notes="Compute 3D finite-difference curl of 3-component simplex noise via `cabbibo/glsl-curl-noise`, then encode vector orientation as RGB scaled by curl magnitude.",
    ))

    # 5. Jam3/glsl-hsl2rgb (1)
    hsl_eval = _load_clean_glsl("Jam3/glsl-hsl2rgb", "index.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_jam3_hsl2rgb",
        split="eval",
        track="glsl-image-to-shader",
        category="color_space",
        oss_repo="Jam3/glsl-hsl2rgb",
        oss_file="index.glsl",
        title="Jam3 HSL Concentric Chromatic Rings",
        spec_text="Synthesize a `#version 300 es` fragment shader using `Jam3/glsl-hsl2rgb` to render concentric chromatic rings over centered `p = uv*2 - 1`: `hue = fract(atan(p.y,p.x)/(2*PI) + 0.5)`, `sat = 0.85`, `lightness = 0.25 + 0.50 * (0.5 + 0.5*cos(length(p) * 18.0))`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{hsl_eval}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    float h = fract(atan(p.y, p.x) / 6.2831853 + 0.5);
    float l = 0.25 + 0.50 * (0.5 + 0.5 * cos(r * 18.0));
    vec3 col = hsl2rgb(vec3(h, 0.85, l));
    fragColor = vec4(col, 1.0);
}}
""",
        thinking_notes="Map polar angle to HSL hue and radial cosine rings to HSL lightness, converting to RGB via `Jam3/glsl-hsl2rgb`.",
    ))

    # 6. glslify/glsl-aastep (1)
    aastep_eval = _load_clean_glsl("glslify/glsl-aastep", "index.glsl").replace("#ifdef GL_OES_standard_derivatives", "#if 1")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_aastep_target",
        split="eval",
        track="glsl-image-to-shader",
        category="2d_sdf",
        oss_repo="glslify/glsl-aastep",
        oss_file="index.glsl",
        title="Derivative Anti-Aliased Concentric Target & Grid",
        spec_text="Synthesize a `#version 300 es` fragment shader using `dFdx`/`dFdy` anti-aliased `aastep` to render crisp concentric radial bands (`sin(r*28)`) XORed with a 4x4 radial sector mask in cream `(0.95,0.92,0.84)` and cobalt `(0.14,0.30,0.62)`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
{aastep_eval}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    float ang = atan(p.y, p.x);
    float rings = aastep(0.0, sin(r * 28.0));
    float sectors = aastep(0.0, sin(ang * 6.0));
    float pat = abs(rings - sectors);
    vec3 col = mix(vec3(0.14, 0.30, 0.62), vec3(0.95, 0.92, 0.84), pat);
    col = mix(col, vec3(0.92, 0.28, 0.24), 1.0 - aastep(0.18, r));
    fragColor = vec4(col, 1.0);
}}
""",
        thinking_notes="Use screen-space derivatives `fwidth` inside `aastep` to anti-alias both radial rings and 6-sector angular wedges, XORing them around a crimson bullseye.",
    ))

    # 7. stackgl/glsl-specular-beckmann (1) & stackgl/glsl-diffuse-lambert (1)
    beck_dist = _load_clean_glsl("stackgl/glsl-specular-beckmann", "distribution.glsl")
    beck_idx = _load_clean_glsl("stackgl/glsl-specular-beckmann", "index.glsl").replace("distribution(", "beckmannDistribution(")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_stackgl_beckmann",
        split="eval",
        track="glsl-image-to-shader",
        category="lighting_brdf",
        oss_repo="stackgl/glsl-specular-beckmann",
        oss_file="index.glsl",
        title="Beckmann Microfacet Specular BRDF Sphere",
        spec_text="Synthesize a `#version 300 es` raymarching shader for a 3D sphere (r=0.70) shaded with the Beckmann microfacet specular BRDF (`roughness=0.32`), directional light `(0.62,0.80,0.58)`, emerald albedo `(0.18,0.68,0.56)`, camera `(0.0,0.55,2.05)`.",
        gold_glsl=_make_raymarch_3d_shader(
            helper_code=beck_dist + "\n" + beck_idx,
            sdf_expr="length(p) - 0.70",
            cam_pos=(0.0, 0.55, 2.05),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=(0.62, 0.80, 0.58),
            albedo=(0.18, 0.68, 0.56),
            rim_color=(0.76, 1.00, 0.90),
            bg_bot=(0.06, 0.08, 0.13),
            bg_top=(0.15, 0.20, 0.28),
            spec_expr="0.45 * beckmannSpecular(L, V, N, 0.32)",
        ),
        thinking_notes="Evaluate `beckmannDistribution` on `dot(N, H)` with roughness 0.32 for microfacet specular response on the raymarched sphere.",
    ))
    lamb_idx = _load_clean_glsl("stackgl/glsl-diffuse-lambert", "index.glsl")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_stackgl_lambert",
        split="eval",
        track="glsl-image-to-shader",
        category="lighting_brdf",
        oss_repo="stackgl/glsl-diffuse-lambert",
        oss_file="index.glsl",
        title="Lambertian Diffuse Raymarched Capsule",
        spec_text="Synthesize a `#version 300 es` raymarching shader for a 3D rounded box (`length(max(abs(p)-vec3(0.42),0.0))-0.12`) shaded with `lambertDiffuse(L, N)`, warm terracotta albedo `(0.88,0.44,0.28)`, light `(0.68,0.82,0.50)`, camera `(1.35,1.05,1.85)`.",
        gold_glsl=_make_raymarch_3d_shader(
            helper_code=lamb_idx,
            sdf_expr="length(max(abs(p) - vec3(0.42), 0.0)) - 0.12",
            cam_pos=(1.35, 1.05, 1.85),
            cam_target=(0.0, 0.0, 0.0),
            light_dir=(0.68, 0.82, 0.50),
            albedo=(0.88, 0.44, 0.28),
            rim_color=(1.00, 0.82, 0.64),
            bg_bot=(0.08, 0.08, 0.12),
            bg_top=(0.18, 0.19, 0.26),
            diff_expr="lambertDiffuse(L, N)",
            spec_expr="0.12 * pow(max(dot(N, normalize(L + V)), 0.0), 18.0)",
        ),
        thinking_notes="Raymarch the rounded box SDF from `(1.35,1.05,1.85)` and shade with `lambertDiffuse(L, N)` plus subtle fill/rim.",
    ))

    # 8. vanruesc/postprocessing (2)
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_postproc_sepia",
        split="eval",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="vanruesc/postprocessing",
        oss_file="src/effects/glsl/sepia.frag",
        title="Postprocessing Sepia Color Matrix Filter",
        spec_text="Given input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing `vanruesc/postprocessing` sepia color matrix (`R=dot(c,(0.393,0.769,0.189))`, `G=dot(c,(0.349,0.686,0.168))`, `B=dot(c,(0.272,0.534,0.131))`) blended at full intensity.",
        gold_glsl="""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
const vec3 weightsR = vec3(0.393, 0.769, 0.189);
const vec3 weightsG = vec3(0.349, 0.686, 0.168);
const vec3 weightsB = vec3(0.272, 0.534, 0.131);
void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
    vec3 color = vec3(
        dot(inputColor.rgb, weightsR),
        dot(inputColor.rgb, weightsG),
        dot(inputColor.rgb, weightsB)
    );
    outputColor = vec4(clamp(color, 0.0, 1.0), inputColor.a);
}
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    mainImage(texture(u_tex0, uv), uv, fragColor);
}
""",
        input_scene="geometric_studio",
        thinking_notes="Apply the 3x3 sepia tone dot-product matrix from `vanruesc/postprocessing/src/effects/glsl/sepia.frag` to `u_tex0`.",
    ))
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_postproc_vignette",
        split="eval",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="vanruesc/postprocessing",
        oss_file="src/effects/glsl/vignette.frag",
        title="Postprocessing Radial Vignette Filter",
        spec_text="Given input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing `vanruesc/postprocessing` vignette (`offset=0.35`, `darkness=0.75`): `color *= smoothstep(0.8, offset*0.799, distance(uv, vec2(0.5)) * (darkness + offset))`.",
        gold_glsl="""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
const float offset = 0.35;
const float darkness = 0.75;
void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
    const vec2 center = vec2(0.5);
    vec3 color = inputColor.rgb;
    float d = distance(uv, center);
    color *= smoothstep(0.8, offset * 0.799, d * (darkness + offset));
    outputColor = vec4(clamp(color, 0.0, 1.0), inputColor.a);
}
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    mainImage(texture(u_tex0, uv), uv, fragColor);
}
""",
        input_scene="color_wheel_grid",
        thinking_notes="Attenuate `u_tex0` radially from screen center using `smoothstep(0.8, offset*0.799, d*(darkness+offset))`.",
    ))

    # 9. spite/Wagner (2)
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_wagner_sobel",
        split="eval",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="spite/Wagner",
        oss_file="fragment-shaders/sobel-fs.glsl",
        title="Wagner Sobel Edge Detection Filter",
        spec_text="Given input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing Wagner's 3x3 Sobel gradient magnitude `sqrt(Gx^2 + Gy^2)` across RGB channels at 1-texel offset `1/u_resolution`.",
        gold_glsl="""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 vUv = gl_FragCoord.xy / u_resolution;
    float x = 1.0 / u_resolution.x;
    float y = 1.0 / u_resolution.y;
    vec4 horizEdge = vec4(0.0);
    horizEdge -= texture(u_tex0, vec2(vUv.x - x, vUv.y - y)) * 1.0;
    horizEdge -= texture(u_tex0, vec2(vUv.x - x, vUv.y    )) * 2.0;
    horizEdge -= texture(u_tex0, vec2(vUv.x - x, vUv.y + y)) * 1.0;
    horizEdge += texture(u_tex0, vec2(vUv.x + x, vUv.y - y)) * 1.0;
    horizEdge += texture(u_tex0, vec2(vUv.x + x, vUv.y    )) * 2.0;
    horizEdge += texture(u_tex0, vec2(vUv.x + x, vUv.y + y)) * 1.0;
    vec4 vertEdge = vec4(0.0);
    vertEdge -= texture(u_tex0, vec2(vUv.x - x, vUv.y - y)) * 1.0;
    vertEdge -= texture(u_tex0, vec2(vUv.x    , vUv.y - y)) * 2.0;
    vertEdge -= texture(u_tex0, vec2(vUv.x + x, vUv.y - y)) * 1.0;
    vertEdge += texture(u_tex0, vec2(vUv.x - x, vUv.y + y)) * 1.0;
    vertEdge += texture(u_tex0, vec2(vUv.x    , vUv.y + y)) * 2.0;
    vertEdge += texture(u_tex0, vec2(vUv.x + x, vUv.y + y)) * 1.0;
    vec3 edge = sqrt(horizEdge.rgb * horizEdge.rgb + vertEdge.rgb * vertEdge.rgb);
    fragColor = vec4(clamp(edge, 0.0, 1.0), 1.0);
}
""",
        input_scene="geometric_studio",
        thinking_notes="Convolve `u_tex0` with horizontal and vertical 3x3 Sobel kernels `[-1,-2,-1; 0,0,0; 1,2,1]` and output the per-channel gradient magnitude.",
    ))
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_wagner_pixelate",
        split="eval",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="spite/Wagner",
        oss_file="fragment-shaders/pixelate-fs.glsl",
        title="Wagner Mosaic Pixelation Filter",
        spec_text="Given input `u_tex0`, synthesize a `#version 300 es` fragment shader implementing Wagner's pixelation filter with `amount = 24.0` blocks across the image (`u = floor(uv.x * amount) / amount`, `v = floor(uv.y * amount) / amount`).",
        gold_glsl="""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 vUv = gl_FragCoord.xy / u_resolution;
    float amount = 24.0;
    float d = 1.0 / amount;
    float ar = u_resolution.x / u_resolution.y;
    float u = floor(vUv.x / d) * d;
    d = ar / amount;
    float v = floor(vUv.y / d) * d;
    fragColor = vec4(clamp(texture(u_tex0, vec2(u, v)).rgb, 0.0, 1.0), 1.0);
}
""",
        input_scene="geometric_studio",
        thinking_notes="Quantize normalized UV coordinates onto a 24x24 mosaic grid matching `spite/Wagner/fragment-shaders/pixelate-fs.glsl`.",
    ))

    # 10. BabylonJS/Babylon.js (1)
    bayer_bab = _load_clean_glsl("BabylonJS/Babylon.js", "packages/dev/core/src/Shaders/ShadersInclude/bayerDitherFunctions.fx")
    ev.append(ShaderSpec(
        task_id="w28b_t1_eval_babylon_bayer8",
        split="eval",
        track="glsl-image-to-shader",
        category="postprocess_filter",
        oss_repo="BabylonJS/Babylon.js",
        oss_file="packages/dev/core/src/Shaders/ShadersInclude/bayerDitherFunctions.fx",
        title="BabylonJS Recursive 8x8 Bayer Ordered Dithering",
        spec_text="Given input `u_tex0`, synthesize a `#version 300 es` fragment shader using BabylonJS's recursive `bayerDither8(floor(gl_FragCoord.xy))` (`0..63`) normalized by `/64.0` to threshold luminance of `u_tex0`, outputting charcoal `(0.07,0.09,0.14)` vs mint-white `(0.90,0.98,0.92)`.",
        gold_glsl=f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
{bayer_bab}
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 src = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);
    float lum = dot(src, vec3(0.2126, 0.7152, 0.0722));
    float thr = bayerDither8(floor(gl_FragCoord.xy)) / 64.0;
    vec3 col = lum > thr ? vec3(0.90, 0.98, 0.92) : vec3(0.07, 0.09, 0.14);
    fragColor = vec4(col, 1.0);
}}
""",
        input_scene="hdr_spheres",
        thinking_notes="Evaluate BabylonJS's bit-interleaved recursive `bayerDither8` threshold divided by 64 against Rec.709 luminance of `u_tex0`.",
    ))

    assert len(train) == 70, f"Expected 70 Track 1 train tasks, got {len(train)}"
    assert len(ev) == 18, f"Expected 18 Track 1 eval tasks, got {len(ev)}"
    return train, ev


# ---------------------------------------------------------------------------
# TRACK 2: `glsl-multiframe-sim-debug` (60 Train / 18 Eval)
# ---------------------------------------------------------------------------


def _grayscott_init_glsl(seed_mode: str) -> str:
    if seed_mode == "center_square":
        seed_expr = (
            "if ((abs(uv.x - 0.5) < 0.20 && abs(uv.y - 0.5) < 0.20) || "
            "length(uv - vec2(0.22, 0.25)) < 0.09 || length(uv - vec2(0.78, 0.75)) < 0.09) "
            "{ u = 0.50; v = 0.25; }"
        )
    elif seed_mode == "three_spots":
        seed_expr = (
            "if (length(uv - vec2(0.30, 0.34)) < 0.12 || length(uv - vec2(0.70, 0.36)) < 0.11 "
            "|| length(uv - vec2(0.50, 0.70)) < 0.13 || length(uv - vec2(0.25, 0.75)) < 0.08) "
            "{ u = 0.50; v = 0.25; }"
        )
    elif seed_mode == "ring":
        seed_expr = (
            "if (abs(length(uv - 0.5) - 0.28) < 0.055 || abs(length(uv - 0.5) - 0.12) < 0.035) "
            "{ u = 0.50; v = 0.25; }"
        )
    else:
        seed_expr = (
            "if ((abs(uv.x - 0.5) < 0.06 && abs(uv.y - 0.5) < 0.36) || "
            "(abs(uv.y - 0.5) < 0.06 && abs(uv.x - 0.5) < 0.36) || "
            "length(uv - vec2(0.22, 0.22)) < 0.08 || length(uv - vec2(0.78, 0.78)) < 0.08) "
            "{ u = 0.50; v = 0.25; }"
        )
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float u = 1.0;
    float v = 0.0;
    {seed_expr}
    fragColor = vec4(u, v, 0.0, 1.0);
}}
"""


def _grayscott_display_glsl(palette: str = "viridis") -> str:
    if palette == "thermal":
        ramp = "mix(vec3(0.06, 0.05, 0.14), mix(vec3(0.86, 0.24, 0.30), vec3(0.99, 0.92, 0.46), clamp((v - 0.15) * 3.5, 0.0, 1.0)), clamp(v * 3.2, 0.0, 1.0))"
    else:
        ramp = "mix(vec3(0.07, 0.10, 0.22), mix(vec3(0.16, 0.66, 0.74), vec3(0.95, 0.96, 0.62), clamp((v - 0.14) * 3.5, 0.0, 1.0)), clamp(v * 3.4, 0.0, 1.0))"
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float v = texture(u_state, uv).g;
    vec3 col = {ramp};
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""


def _grayscott_step_glsl(feed: float, kill: float, du: float = 0.2097, dv: float = 0.105, dt: float = 1.0) -> str:
    # Faithful WebGL2 port of pmneila/jsexp grayscott/index.html 5-point Laplacian Gray-Scott step
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 vUv = gl_FragCoord.xy / u_resolution;
    float step_x = 1.0 / u_resolution.x;
    float step_y = 1.0 / u_resolution.y;
    vec2 uv = texture(u_state, vUv).rg;
    vec2 uv0 = texture(u_state, vUv + vec2(-step_x, 0.0)).rg;
    vec2 uv1 = texture(u_state, vUv + vec2( step_x, 0.0)).rg;
    vec2 uv2 = texture(u_state, vUv + vec2(0.0, -step_y)).rg;
    vec2 uv3 = texture(u_state, vUv + vec2(0.0,  step_y)).rg;
    vec2 lapl = uv0 + uv1 + uv2 + uv3 - 4.0 * uv;
    float du = {du:.4f} * lapl.r - uv.r * uv.g * uv.g + {feed:.4f} * (1.0 - uv.r);
    float dv = {dv:.4f} * lapl.g + uv.r * uv.g * uv.g - ({feed:.4f} + {kill:.4f}) * uv.g;
    vec2 dst = clamp(uv + {dt:.2f} * vec2(du, dv), 0.0, 1.0);
    fragColor = vec4(dst.r, dst.g, 0.0, 1.0);
}}
"""


def _ripple_init_glsl(pattern: str) -> str:
    if pattern == "twin_drops":
        expr = "float h = exp(-dot(uv - vec2(0.35, 0.50), uv - vec2(0.35, 0.50)) * 320.0) - 0.85 * exp(-dot(uv - vec2(0.65, 0.50), uv - vec2(0.65, 0.50)) * 320.0);"
    elif pattern == "triangle_drops":
        expr = "float h = exp(-dot(uv - vec2(0.50, 0.32), uv - vec2(0.50, 0.32)) * 340.0) + exp(-dot(uv - vec2(0.34, 0.65), uv - vec2(0.34, 0.65)) * 340.0) + exp(-dot(uv - vec2(0.66, 0.65), uv - vec2(0.66, 0.65)) * 340.0);"
    elif pattern == "ring_pulse":
        expr = "float d = length(uv - 0.5) - 0.16; float h = exp(-d * d * 900.0);"
    else:
        expr = "float h = exp(-dot(uv - vec2(0.50, 0.50), uv - vec2(0.50, 0.50)) * 260.0);"
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    {expr}
    fragColor = vec4(h, 0.0, 0.0, 1.0);
}}
"""


def _wave_display_glsl(tint: str = "aqua") -> str:
    if tint == "amber":
        col_expr = "mix(vec3(0.08, 0.06, 0.16), vec3(0.96, 0.68, 0.24), clamp(0.5 + h * 1.4, 0.0, 1.0)) + vec3(0.45) * spec"
    else:
        col_expr = "mix(vec3(0.05, 0.16, 0.34), vec3(0.32, 0.88, 0.96), clamp(0.5 + h * 1.4, 0.0, 1.0)) + vec3(0.55) * spec"
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 e = 1.0 / u_resolution;
    float h = texture(u_state, uv).r;
    float hx = texture(u_state, uv + vec2(e.x, 0.0)).r - texture(u_state, uv - vec2(e.x, 0.0)).r;
    float hy = texture(u_state, uv + vec2(0.0, e.y)).r - texture(u_state, uv - vec2(0.0, e.y)).r;
    vec3 N = normalize(vec3(-hx * 6.0, -hy * 6.0, 1.0));
    float spec = pow(max(dot(N, normalize(vec3(0.5, 0.6, 0.85))), 0.0), 24.0);
    vec3 col = {col_expr};
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""


def _fluid_advect_init_glsl(pattern: str) -> str:
    if pattern == "vortex_dye":
        expr = """vec2 p = uv * 2.0 - 1.0;
    float r = length(p);
    vec2 vel = vec2(-p.y, p.x) * exp(-r * r * 1.8) * 1.4;
    float dye = smoothstep(0.28, 0.08, length(p - vec2(0.32, 0.0))) + 0.8 * smoothstep(0.24, 0.06, length(p - vec2(-0.32, 0.12)));"""
    elif pattern == "double_gyre":
        expr = """vec2 p = uv * 2.0 - 1.0;
    vec2 vel = vec2(sin(p.y * 3.14159), -sin(p.x * 3.14159)) * 0.9;
    float dye = smoothstep(0.32, 0.06, length(p - vec2(-0.30, -0.15))) + smoothstep(0.30, 0.06, length(p - vec2(0.30, 0.15)));"""
    else:
        expr = """vec2 p = uv * 2.0 - 1.0;
    vec2 vel = vec2(cos(p.y * 2.5), sin(p.x * 2.5)) * 1.05;
    float dye = step(0.0, sin(p.x * 8.0)) * smoothstep(0.65, 0.15, length(p));"""
    return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    {expr}
    fragColor = vec4(vel.x, vel.y, clamp(dye, 0.0, 1.0), 1.0);
}}
"""


def _fluid_display_glsl(mode: str = "dye") -> str:
    if mode == "pressure":
        return """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float p = texture(u_state, uv).r;
    float t = clamp(0.5 + p * 0.65, 0.0, 1.0);
    vec3 col = t < 0.5
        ? mix(vec3(0.08, 0.22, 0.62), vec3(0.92, 0.94, 0.96), t * 2.0)
        : mix(vec3(0.92, 0.94, 0.96), vec3(0.88, 0.22, 0.18), (t - 0.5) * 2.0);
    fragColor = vec4(col, 1.0);
}
"""
    return """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec4 s = texture(u_state, uv);
    float dye = clamp(s.b, 0.0, 1.0);
    float spd = clamp(length(s.rg) * 0.7, 0.0, 1.0);
    vec3 bg = mix(vec3(0.06, 0.08, 0.16), vec3(0.14, 0.28, 0.52), spd);
    vec3 col = mix(bg, mix(vec3(0.96, 0.36, 0.22), vec3(0.99, 0.90, 0.42), dye), dye);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def build_track2_specs() -> tuple[list[ShaderSpec], list[ShaderSpec]]:
    train: list[ShaderSpec] = []
    ev: list[ShaderSpec] = []

    # =========================================================================
    # TRAIN PART A: Real Multi-Frame Ping-Pong WebGL2 FBO Simulations (36)
    # =========================================================================

    # 1. pmneila/jsexp Gray-Scott Reaction-Diffusion (12)
    gs_presets = [
        ("default_lapl", 0.037, 0.060, "center_square", "viridis", 60, "lapl = uv0 + uv1 + uv2 + uv3 - 4.0 * uv;", "lapl = uv0 + uv1 + uv2 + uv3 - 2.0 * uv;", "Wrong Laplacian center weight (`-2.0 * uv` instead of `-4.0 * uv`), causing mass blow-up instead of zero-sum diffusion"),
        ("spots_sign", 0.030, 0.062, "three_spots", "thermal", 60, "float du = 0.2097 * lapl.r - uv.r * uv.g * uv.g + 0.0300 * (1.0 - uv.r);", "float du = 0.2097 * lapl.r + uv.r * uv.g * uv.g + 0.0300 * (1.0 - uv.r);", "Flipped reaction sign `+ u*v^2` instead of `- u*v^2` in chemical U update"),
        ("worms_kill", 0.054, 0.063, "cross", "viridis", 60, "float dv = 0.1050 * lapl.g + uv.r * uv.g * uv.g - (0.0540 + 0.0630) * uv.g;", "float dv = 0.1050 * lapl.g - uv.r * uv.g * uv.g - (0.0540 + 0.0630) * uv.g;", "Flipped reaction sign `- u*v^2` instead of `+ u*v^2` in chemical V growth"),
        ("mazes_texel", 0.029, 0.057, "ring", "thermal", 60, "float step_x = 1.0 / u_resolution.x;\n    float step_y = 1.0 / u_resolution.y;", "float step_x = 4.0 / u_resolution.x;\n    float step_y = 4.0 / u_resolution.y;", "4x oversized Laplacian texel stride causing aliased lattice ringing"),
        ("mitosis_swiz", 0.0367, 0.0649, "three_spots", "viridis", 60, "fragColor = vec4(dst.r, dst.g, 0.0, 1.0);", "fragColor = vec4(dst.g, dst.r, 0.0, 1.0);", "Swapped U/V output channels (`dst.g, dst.r`) on ping-pong FBO write"),
        ("solitons_dv", 0.030, 0.060, "center_square", "thermal", 60, "float dv = 0.1050 * lapl.g + uv.r * uv.g * uv.g - (0.0300 + 0.0600) * uv.g;", "float dv = 0.1050 * lapl.g + uv.r * uv.r * uv.g - (0.0300 + 0.0600) * uv.g;", "Used wrong reaction stoichiometry `u^2 * v` instead of `u * v^2` in chemical V update"),
        ("holes_feed", 0.039, 0.058, "cross", "viridis", 60, "0.0390 * (1.0 - uv.r)", "0.0390 * uv.r", "Wrong feed replenishment term `f * u` instead of `f * (1.0 - u)`"),
        ("waves_decay", 0.014, 0.045, "ring", "thermal", 60, "- (0.0140 + 0.0450) * uv.g", "- (0.0140 - 0.0450) * uv.g", "Subtracted kill rate instead of adding `(f + k)` in V removal term"),
        ("chaos_missing_n", 0.026, 0.051, "center_square", "viridis", 60, "vec2 lapl = uv0 + uv1 + uv2 + uv3 - 4.0 * uv;", "vec2 lapl = uv0 + uv1 + uv2 - 4.0 * uv;", "Omitted +Y neighbor `uv3` while keeping `-4.0 * uv`, causing rapid asymmetric chemical drain"),
        ("coral_dt", 0.0545, 0.0620, "three_spots", "thermal", 60, "vec2 dst = clamp(uv + 1.00 * vec2(du, dv), 0.0, 1.0);", "vec2 dst = clamp(uv - 1.00 * vec2(du, dv), 0.0, 1.0);", "Subtracted PDE update `- dt * vec2(du, dv)` instead of adding `+ dt * vec2(du, dv)`, running diffusion backwards"),
        ("zebra_du_zero", 0.046, 0.063, "cross", "viridis", 60, "float du = 0.2097 * lapl.r", "float du = 0.0200 * lapl.r", "Diffusion rate Du crushed to `0.0200` instead of `0.2097`, starving activator diffusion"),
        ("ripple_gs_uv_shift", 0.018, 0.051, "ring", "thermal", 60, "vec2 uv1 = texture(u_state, vUv + vec2( step_x, 0.0)).rg;", "vec2 uv1 = texture(u_state, vUv + vec2(-step_x, 0.0)).rg;", "Duplicated `-step_x` instead of `+step_x` for right neighbor sample, breaking symmetry"),
    ]
    for slug, f_val, k_val, seed_m, pal, n_steps, good_sub, bad_sub, bug_desc in gs_presets:
        gold = _grayscott_step_glsl(f_val, k_val)
        assert good_sub in gold, f"Missing target snippet in grayscott {slug}"
        buggy = gold.replace(good_sub, bad_sub, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_jsexp_gs_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="sim_reaction_diffusion",
            oss_repo="pmneila/jsexp",
            oss_file="grayscott/index.html",
            title=f"Gray-Scott Reaction-Diffusion Ping-Pong FBO Bugfix ({slug})",
            spec_text=(
                f"Repair the buggy WebGL2 `#version 300 es` Gray-Scott reaction-diffusion ping-pong step shader (`feed={f_val:.4f}`, "
                f"`kill={k_val:.4f}`, `Du=0.2097`, `Dv=0.1050`, `dt=1.00`, {n_steps} steps). The image shows the TARGET evolution strip "
                f"(`t=0 | t={n_steps//2} | t={n_steps}`) on top and the BUGGY evolution strip on the bottom."
            ),
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": _grayscott_init_glsl(seed_m),
                "display_glsl": _grayscott_display_glsl(pal),
                "num_steps": n_steps,
                "snapshot_steps": [0, n_steps // 2, n_steps],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": False,
            },
            thinking_notes=f"Comparing the TARGET vs BUGGY multi-frame evolution strips reveals {bug_desc}. Restoring the exact discrete 5-point Laplacian Gray-Scott reaction-diffusion step reproduces the target chemical dynamics across all {n_steps} frames.",
        ))

    # 2. patriciogonzalezvivo/lygia Ping-Pong Wave Ripple & Diffusion Simulations (12)
    lygia_wave_gold_tpl = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 st = gl_FragCoord.xy / u_resolution;
    vec2 px = 1.0 / u_resolution;
    vec4 cur = texture(u_state, st);
    float h = cur.r;
    float vel = cur.g;
    float avg = 0.25 * (
        texture(u_state, st + vec2( px.x, 0.0)).r +
        texture(u_state, st + vec2(-px.x, 0.0)).r +
        texture(u_state, st + vec2(0.0,  px.y)).r +
        texture(u_state, st + vec2(0.0, -px.y)).r
    );
    vel += (avg - h) * {stiff:.2f};
    vel *= {damp:.3f};
    h += vel;
    fragColor = vec4(h, vel, 0.0, 1.0);
}}
"""
    lygia_sim_cases = [
        ("ripple_sign", "simulate/ripple.glsl", "twin_drops", "aqua", 24, 1.80, 0.985, "vel += (avg - h) * 1.80;", "vel += (h - avg) * 1.80;", "Inverted wave restoring acceleration `(h - avg)` instead of `(avg - h)`, causing exponential blow-up"),
        ("ripple_damp", "simulate/ripple.glsl", "triangle_drops", "amber", 28, 1.65, 0.990, "vel *= 0.990;", "vel *= 0.600;", "Excessive velocity damping `0.600` instead of `0.990`, freezing wave propagation"),
        ("ripple_avg_w", "simulate/ripple.glsl", "ring_pulse", "aqua", 24, 1.75, 0.988, "float avg = 0.25 * (", "float avg = 0.40 * (", "Unnormalized 4-neighbor average weight `0.40` instead of `0.25`, injecting spurious energy every step"),
        ("ripple_no_vel", "simulate/ripple.glsl", "center_drop", "amber", 26, 1.80, 0.985, "h += vel;", "h += avg * 0.25;", "Replaced symplectic velocity integration `h += vel` with dissipative `avg * 0.25`"),
        ("ripple_px_stride", "simulate/ripple.glsl", "twin_drops", "amber", 24, 1.70, 0.990, "vec2 px = 1.0 / u_resolution;", "vec2 px = 3.0 / u_resolution;", "3x inflated texel step causing checkerboard ghost echoes"),
        ("ripple_ch_read", "simulate/ripple.glsl", "triangle_drops", "aqua", 24, 1.75, 0.985, "texture(u_state, st + vec2(0.0, -px.y)).r", "texture(u_state, st + vec2(0.0, -px.y)).g", "Read velocity channel `.g` instead of height `.r` on southern stencil tap"),
    ]
    for slug, rel, pat, tint, steps, stiff, damp, good_s, bad_s, bug_desc in lygia_sim_cases:
        gold = lygia_wave_gold_tpl.format(stiff=stiff, damp=damp)
        assert good_s in gold
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_lygia_sim_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="sim_wave_pde",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file=rel,
            title=f"Lygia 2D Wave Ripple FBO Bugfix ({slug})",
            spec_text=(
                f"Repair the buggy WebGL2 `#version 300 es` 2D wave-equation ping-pong step shader (stiffness={stiff:.2f}, "
                f"damping={damp:.3f}, {steps} steps, state `(height, velocity)` in `.rg`). Compare the TARGET vs BUGGY evolution strips."
            ),
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": _ripple_init_glsl(pat),
                "display_glsl": _wave_display_glsl(tint),
                "num_steps": steps,
                "snapshot_steps": [0, steps // 2, steps],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": True,
            },
            thinking_notes=f"In the wave-equation evolution strip, {bug_desc}. Fixing the discrete Laplacian + symplectic velocity update restores clean expanding wavefronts.",
        ))

    # 6 more lygia simulate/grayscott 9-point isotropic kernel tasks
    gs9_gold_tpl = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 st = gl_FragCoord.xy / u_resolution;
    vec2 px = 1.0 / u_resolution;
    vec2 ab = texture(u_state, st).rg;
    vec2 lap = -1.0 * ab
        + 0.20 * (texture(u_state, st + vec2( px.x, 0.0)).rg + texture(u_state, st + vec2(-px.x, 0.0)).rg
                + texture(u_state, st + vec2(0.0,  px.y)).rg + texture(u_state, st + vec2(0.0, -px.y)).rg)
        + 0.05 * (texture(u_state, st + vec2( px.x,  px.y)).rg + texture(u_state, st + vec2(-px.x,  px.y)).rg
                + texture(u_state, st + vec2( px.x, -px.y)).rg + texture(u_state, st + vec2(-px.x, -px.y)).rg);
    float abb = ab.x * ab.y * ab.y;
    float dA = {da:.3f} * lap.x - abb + {f:.4f} * (1.0 - ab.x);
    float dB = {db:.3f} * lap.y + abb - ({f:.4f} + {k:.4f}) * ab.y;
    vec2 next = clamp(ab + {dt:.2f} * vec2(dA, dB), 0.0, 1.0);
    fragColor = vec4(next, 0.0, 1.0);
}}
"""
    gs9_cases = [
        ("gs9_diag_weight", 0.036, 0.061, "center_square", "viridis", 0.05, 0.20, "+ 0.05 * (", "+ 0.20 * (", "Diagonal 9-point Laplacian weights set to `0.20` instead of `0.05`, violating zero-sum conservation"),
        ("gs9_center_sign", 0.034, 0.060, "ring", "thermal", 0.05, 0.20, "vec2 lap = -1.0 * ab", "vec2 lap = 1.0 * ab", "Positive `+1.0 * ab` center weight instead of `-1.0 * ab` in 9-point Laplacian"),
        ("gs9_cardinal_w", 0.040, 0.060, "three_spots", "viridis", 0.05, 0.20, "+ 0.20 * (", "+ 0.05 * (", "Cardinal weights shrunk to `0.05` instead of `0.20`, collapsing diffusion stencil"),
        ("gs9_abb_missing", 0.032, 0.059, "cross", "thermal", 0.05, 0.20, "float abb = ab.x * ab.y * ab.y;", "float abb = ab.x * ab.y;", "Used quadratic `a*b` instead of cubic autocatalytic `a*b*b` reaction term"),
        ("gs9_swap_ab_rate", 0.038, 0.061, "center_square", "thermal", 0.05, 0.20, "float dA = 0.800 * lap.x - abb + 0.0380 * (1.0 - ab.x);", "float dA = 0.800 * lap.x + abb + 0.0380 * (1.0 - ab.x);", "Flipped autocatalytic consumption sign `+ abb` instead of `- abb` in activator equation"),
        ("gs9_clamp_zero", 0.035, 0.062, "ring", "viridis", 0.05, 0.20, "float dB = 0.400 * lap.y + abb - (0.0350 + 0.0620) * ab.y;", "float dB = 0.400 * lap.y + abb - 0.0350 * ab.y;", "Omitted kill rate `k` in inhibitor decay `(f + k) * b`"),
    ]
    for slug, fv, kv, sm, pal, _, _, good_s, bad_s, bug_desc in gs9_cases:
        gold = gs9_gold_tpl.format(da=0.800, db=0.400, f=fv, k=kv, dt=1.00)
        assert good_s in gold, f"Missing snippet in {slug}"
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_lygia_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="sim_reaction_diffusion",
            oss_repo="patriciogonzalezvivo/lygia",
            oss_file="simulate/grayscott.glsl",
            title=f"Lygia 9-Point Isotropic Gray-Scott Bugfix ({slug})",
            spec_text=f"Repair the buggy WebGL2 `#version 300 es` 9-point isotropic Gray-Scott step shader (`dA=0.8`, `dB=0.4`, `f={fv:.4f}`, `k={kv:.4f}`, 48 steps).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": _grayscott_init_glsl(sm),
                "display_glsl": _grayscott_display_glsl(pal),
                "num_steps": 48,
                "snapshot_steps": [0, 24, 48],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": False,
            },
            thinking_notes=f"Inspecting the 9-point Laplacian weights and reaction terms identifies the bug: {bug_desc}.",
        ))

    # 3. PavelDoGreat/WebGL-Fluid-Simulation Ping-Pong Fluid Advection & Pressure Jacobi (12)
    pavel_advect_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec4 s = texture(u_state, uv);
    vec2 coord = uv - {dt:.3f} * s.rg;
    vec4 adv = texture(u_state, coord);
    float decay = 1.0 + {diss:.3f} * {dt:.3f};
    fragColor = vec4(adv.rg, adv.b / decay, 1.0);
}}
"""
    pavel_adv_cases = [
        ("advect_forward", "vortex_dye", 0.025, 0.25, 24, "vec2 coord = uv - 0.025 * s.rg;", "vec2 coord = uv + 0.025 * s.rg;", "Used forward Euler `+ dt * vel` instead of semi-Lagrangian backward trace `- dt * vel`"),
        ("advect_swizzle", "double_gyre", 0.028, 0.20, 24, "vec2 coord = uv - 0.028 * s.rg;", "vec2 coord = uv - 0.028 * s.gr;", "Swapped velocity components `.gr` instead of `.rg` during advection backtrace"),
        ("advect_zero_dt", "shear_stripe", 0.025, 0.30, 24, "vec2 coord = uv - 0.025 * s.rg;", "vec2 coord = uv - 0.002 * s.rg;", "Advection timestep 12.5x too small (`0.002` vs `0.025`), leaving dye nearly frozen"),
        ("advect_blow_decay", "vortex_dye", 0.025, 0.25, 24, "adv.b / decay", "adv.b * (decay * 1.08)", "Multiplied dye by `decay * 1.08` instead of dividing by `decay`, saturating the dye plume"),
        ("advect_wrong_vel_write", "double_gyre", 0.025, 0.20, 24, "fragColor = vec4(adv.rg, adv.b / decay, 1.0);", "fragColor = vec4(-adv.rg, adv.b / decay, 1.0);", "Negated advected velocity `-adv.rg` every frame, causing oscillating jitter instead of vortex swirl"),
        ("advect_overshoot_dt", "shear_stripe", 0.022, 0.20, 24, "vec2 coord = uv - 0.022 * s.rg;", "vec2 coord = uv - 0.140 * s.rg;", "6x oversized advection timestep tearing the coherent shear band apart"),
    ]
    for slug, pat, dt_v, diss_v, steps, good_s, bad_s, bug_desc in pavel_adv_cases:
        gold = pavel_advect_gold.format(dt=dt_v, diss=diss_v)
        assert good_s in gold
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_pavel_fluid_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="sim_fluid_pde",
            oss_repo="PavelDoGreat/WebGL-Fluid-Simulation",
            oss_file="script.js",
            title=f"WebGL Fluid Semi-Lagrangian Advection Bugfix ({slug})",
            spec_text=f"Repair the buggy WebGL2 `#version 300 es` semi-Lagrangian fluid advection step shader (`dt={dt_v:.3f}`, dissipation `{diss_v:.2f}`, {steps} ping-pong steps, state `(vx, vy, dye)` in `.rgb`).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": _fluid_advect_init_glsl(pat),
                "display_glsl": _fluid_display_glsl("dye"),
                "num_steps": steps,
                "snapshot_steps": [0, steps // 2, steps],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": False,
            },
            thinking_notes=f"Comparing the TARGET vs BUGGY dye transport evolution strips exposes {bug_desc}. Fixing the semi-Lagrangian backtrace and dissipation restores exact fluid advection.",
        ))

    # 6 PavelDoGreat Pressure Poisson Jacobi Relaxation Ping-Pong tasks (state.r = pressure, state.g = divergence)
    pavel_jacobi_init = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float div = {div_expr};
    fragColor = vec4(0.0, div, 0.0, 1.0);
}}
"""
    pavel_jacobi_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 tx = 1.0 / u_resolution;
    float L = texture(u_state, uv - vec2(tx.x, 0.0)).r;
    float R = texture(u_state, uv + vec2(tx.x, 0.0)).r;
    float B = texture(u_state, uv - vec2(0.0, tx.y)).r;
    float T = texture(u_state, uv + vec2(0.0, tx.y)).r;
    float div = texture(u_state, uv).g;
    float pressure = (L + R + B + T - div) * 0.25;
    fragColor = vec4(pressure, div, 0.0, 1.0);
}
"""
    pavel_jac_cases = [
        ("jacobi_div_sign", "exp(-dot(uv-vec2(0.35,0.5),uv-vec2(0.35,0.5))*180.0) - exp(-dot(uv-vec2(0.65,0.5),uv-vec2(0.65,0.5))*180.0)", "(L + R + B + T - div) * 0.25;", "(L + R + B + T + div) * 0.25;", "Inverted divergence sign `+ div` instead of `- div`, flipping high/low pressure poles"),
        ("jacobi_factor", "exp(-dot(uv-vec2(0.5,0.35),uv-vec2(0.5,0.35))*150.0) - exp(-dot(uv-vec2(0.5,0.65),uv-vec2(0.5,0.65))*150.0)", "* 0.25;", "* 0.35;", "Wrong Jacobi relaxation factor `0.35` instead of `0.25`, diverging pressure field"),
        ("jacobi_missing_T", "sin(uv.x * 6.28318 * 2.0) * sin(uv.y * 6.28318 * 2.0)", "(L + R + B + T - div)", "(L + R + B - div)", "Omitted top neighbor `T` in 4-point Poisson stencil"),
        ("jacobi_overwrite_div", "exp(-dot(uv-vec2(0.3,0.3),uv-vec2(0.3,0.3))*140.0) - exp(-dot(uv-vec2(0.7,0.7),uv-vec2(0.7,0.7))*140.0)", "fragColor = vec4(pressure, div, 0.0, 1.0);", "fragColor = vec4(pressure, 0.0, 0.0, 1.0);", "Zeroed out divergence `.g` after step 1 instead of preserving source term"),
        ("jacobi_tx_swap", "exp(-dot(uv-vec2(0.4,0.6),uv-vec2(0.4,0.6))*160.0) - exp(-dot(uv-vec2(0.6,0.4),uv-vec2(0.6,0.4))*160.0)", "vec2 tx = 1.0 / u_resolution;", "vec2 tx = 6.0 / u_resolution;", "6x oversized stencil stride creating grid-scale Poisson aliasing"),
        ("jacobi_read_div_ch", "cos(uv.x * 6.28318 * 2.0) * sin(uv.y * 6.28318 * 2.0)", "float R = texture(u_state, uv + vec2(tx.x, 0.0)).r;", "float R = texture(u_state, uv + vec2(tx.x, 0.0)).g;", "Sampled divergence `.g` instead of pressure `.r` on right neighbor"),
    ]
    for slug, div_e, good_s, bad_s, bug_desc in pavel_jac_cases:
        gold = pavel_jacobi_gold
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_pavel_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="sim_fluid_pde",
            oss_repo="PavelDoGreat/WebGL-Fluid-Simulation",
            oss_file="script.js",
            title=f"WebGL Fluid Pressure Poisson Jacobi Bugfix ({slug})",
            spec_text="Repair the buggy WebGL2 `#version 300 es` Jacobi Poisson pressure-solver ping-pong step (`pressure = (L+R+B+T - div)*0.25`, preserving `div` in `.g`, 36 iterations).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": pavel_jacobi_init.format(div_expr=div_e),
                "display_glsl": _fluid_display_glsl("pressure"),
                "num_steps": 36,
                "snapshot_steps": [0, 18, 36],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": False,
            },
            thinking_notes=f"Comparing TARGET vs BUGGY pressure relaxation fields shows {bug_desc}. Restoring the 4-neighbor Poisson Jacobi stencil converges smoothly to the true pressure solution.",
        ))

    # =========================================================================
    # TRAIN PART B: Real Single-Pass Complex Shader Bugfixes (24)
    # =========================================================================
    # 1. evanw/glfx.js filter bugfixes (6)
    glfx_cases = [
        ("swirl_sign", "src/filters/warp/swirl.js", "geometric_studio", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 coord = uv * u_resolution;
    vec2 center = 0.5 * u_resolution;
    float radius = 0.44 * u_resolution.x;
    float angle = 2.8;
    coord -= center;
    float dist = length(coord);
    if (dist < radius) {
        float percent = (radius - dist) / radius;
        float theta = percent * percent * angle;
        float s = sin(theta);
        float c = cos(theta);
        coord = vec2(dot(coord, vec2(c, -s)), dot(coord, vec2(s, c)));
    }
    coord += center;
    fragColor = vec4(clamp(texture(u_tex0, coord / u_resolution).rgb, 0.0, 1.0), 1.0);
}
""", "float theta = percent * percent * angle;", "float theta = -percent * percent * angle;", "Inverted swirl twist angle sign `-theta` rotating opposite to target"),
        ("bulge_sign", "src/filters/warp/bulgepinch.js", "color_wheel_grid", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 coord = uv * u_resolution;
    vec2 center = 0.5 * u_resolution;
    float radius = 0.45 * u_resolution.x;
    float strength = 0.65;
    coord -= center;
    float dist = length(coord);
    if (dist < radius) {
        float percent = dist / radius;
        coord *= mix(1.0, smoothstep(0.0, radius / dist, percent), strength * 0.75);
    }
    coord += center;
    fragColor = vec4(clamp(texture(u_tex0, coord / u_resolution).rgb, 0.0, 1.0), 1.0);
}
""", "float strength = 0.65;", "float strength = -0.65;", "Negated bulge strength causing a pinch distortion instead of outward bulge"),
        ("dotscreen_freq", "src/filters/fun/dotscreen.js", "geometric_studio", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
float pattern(vec2 coord) {
    float angle = 1.1;
    float scale = 0.85;
    float s = sin(angle), c = cos(angle);
    vec2 tex = coord - 0.5 * u_resolution;
    vec2 point = vec2(c * tex.x - s * tex.y, s * tex.x + c * tex.y) * scale;
    return (sin(point.x) * sin(point.y)) * 4.0;
}
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec4 color = texture(u_tex0, uv);
    float average = (color.r + color.g + color.b) / 3.0;
    fragColor = vec4(vec3(clamp(average * 10.0 - 5.0 + pattern(gl_FragCoord.xy), 0.0, 1.0)), 1.0);
}
""", "average * 10.0 - 5.0 + pattern", "average * 10.0 - 5.0 - pattern", "Subtracted halftone dot pattern instead of adding it, inverting dot phase"),
        ("hexpixel_scale", "src/filters/fun/hexagonalpixelate.js", "color_wheel_grid", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 tex = (gl_FragCoord.xy - 0.5 * u_resolution) / 14.0;
    tex.y /= 0.866025404;
    tex.x -= tex.y * 0.5;
    vec2 a;
    if (tex.x + tex.y - floor(tex.x) - floor(tex.y) < 1.0) a = vec2(floor(tex.x), floor(tex.y));
    else a = vec2(ceil(tex.x), ceil(tex.y));
    vec2 b = vec2(ceil(tex.x), floor(tex.y));
    vec2 c = vec2(floor(tex.x), ceil(tex.y));
    vec3 TEX = vec3(tex.x, tex.y, 1.0 - tex.x - tex.y);
    vec3 A = vec3(a.x, a.y, 1.0 - a.x - a.y);
    vec3 B = vec3(b.x, b.y, 1.0 - b.x - b.y);
    vec3 C = vec3(c.x, c.y, 1.0 - c.x - c.y);
    float alen = length(TEX - A);
    float blen = length(TEX - B);
    float clen = length(TEX - C);
    vec2 choice = (alen < blen) ? ((alen < clen) ? a : c) : ((blen < clen) ? b : c);
    choice.x += choice.y * 0.5;
    choice.y *= 0.866025404;
    choice *= 14.0 / u_resolution;
    fragColor = vec4(clamp(texture(u_tex0, choice + 0.5).rgb, 0.0, 1.0), 1.0);
}
""", "choice *= 14.0 / u_resolution;", "choice *= 36.0 / u_resolution;", "Mismatched inverse hex cell scale (`36.0` vs `14.0`), zooming and distorting sampled UVs"),
        ("vignette_inv", "src/filters/adjust/vignette.js", "hdr_spheres", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 color = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);
    float dist = distance(uv, vec2(0.5, 0.5));
    color *= smoothstep(0.8, 0.25 * 0.799, dist * (0.65 + 0.25));
    fragColor = vec4(color, 1.0);
}
""", "smoothstep(0.8, 0.25 * 0.799,", "smoothstep(0.25 * 0.799, 0.8,", "Reversed smoothstep edge arguments, darkening center and brightening corners"),
        ("sepia_ch_swap", "src/filters/adjust/sepia.js", "geometric_studio", """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_tex0;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 c = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);
    vec3 s = vec3(
        min(1.0, c.r * 0.393 + c.g * 0.769 + c.b * 0.189),
        min(1.0, c.r * 0.349 + c.g * 0.686 + c.b * 0.168),
        min(1.0, c.r * 0.272 + c.g * 0.534 + c.b * 0.131)
    );
    fragColor = vec4(s, 1.0);
}
""", "fragColor = vec4(s, 1.0);", "fragColor = vec4(s.bgr, 1.0);", "Swizzled sepia output `.bgr` instead of `.rgb`, producing a cold blue tint"),
    ]
    for slug, rel, scene_n, gold, good_s, bad_s, bug_desc in glfx_cases:
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_glfx_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="shader_bugfix",
            oss_repo="evanw/glfx.js",
            oss_file=rel,
            title=f"glfx.js Shader Bugfix ({slug})",
            spec_text=f"Fix the bug in this `#version 300 es` WebGL2 post-processing shader from `evanw/glfx.js` (`{rel}`) so its rendered output matches the TARGET image.",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            input_scene=scene_n,
            thinking_notes=f"Comparing TARGET vs BUGGY reveals {bug_desc}. Fixing that line restores exact pixel parity.",
        ))

    # 2. Raymarching / SDF / Lighting / Color / Blur single-pass bugfixes across Train repos (18)
    lygia_torus_h = _lygia_lib("sdf/torusSDF.glsl")
    lygia_oct_h = _lygia_lib("sdf/octahedronSDF.glsl")
    lygia_boxf_h = _lygia_lib("sdf/boxFrameSDF.glsl")
    lygia_heart_h = _lygia_lib("sdf/heartSDF.glsl")
    lygia_star_h = _lygia_lib("sdf/starSDF.glsl")
    lygia_fbm_h = _lygia_lib("generative/fbm.glsl")
    lygia_vor_h = _lygia_lib("generative/voronoi.glsl")
    smin_poly_h = _load_clean_glsl("stackgl/glsl-smooth-min", "poly.glsl")
    bp_h = _load_clean_glsl("stackgl/glsl-specular-blinn-phong", "index.glsl")
    on_h = _load_clean_glsl("stackgl/glsl-diffuse-oren-nayar", "index.glsl")
    gb9_h = _load_clean_glsl("Jam3/glsl-fast-gaussian-blur", "9.glsl")
    cs_hsb_h = _load_cesium_fn("HSBToRGB.glsl")
    cs_sat_h = _load_cesium_fn("saturation.glsl")
    d4_h = _load_clean_glsl("hughsk/glsl-dither", "4x4.glsl")
    luma_h = _load_clean_glsl("hughsk/glsl-luma", "index.glsl")
    fog_h = _load_clean_glsl("hughsk/glsl-fog", "exp2.glsl")

    single_bug_specs: list[tuple[str, str, str, str, str | None, str, str, str]] = [
        ("lygia_torus_inv_light", "patriciogonzalezvivo/lygia", "sdf/torusSDF.glsl",
         _make_raymarch_3d_shader(helper_code=lygia_torus_h, sdf_expr="torusSDF(p, vec2(0.56, 0.20))", cam_pos=(1.5, 1.1, 1.85), cam_target=(0.0, 0.0, 0.0), light_dir=(0.65, 0.85, 0.50), albedo=(0.90, 0.34, 0.24), rim_color=(1.0, 0.80, 0.45), bg_bot=(0.07, 0.09, 0.16), bg_top=(0.16, 0.22, 0.34)),
         None, "float diff = max(dot(N, L), 0.0);", "float diff = max(dot(N, -L), 0.0);", "Inverted light dot product `dot(N, -L)` lighting the underside instead of the top key-lit face"),
        ("lygia_oct_ray_step", "patriciogonzalezvivo/lygia", "sdf/octahedronSDF.glsl",
         _make_raymarch_3d_shader(helper_code=lygia_oct_h, sdf_expr="octahedronSDF(p, 0.72)", cam_pos=(1.4, 1.05, 1.80), cam_target=(0.0, 0.0, 0.0), light_dir=(0.60, 0.85, 0.55), albedo=(0.30, 0.74, 0.92), rim_color=(0.82, 0.96, 1.0), bg_bot=(0.06, 0.08, 0.15), bg_top=(0.14, 0.20, 0.32)),
         None, "t += d;", "t += d * 2.4;", "Raymarch overstepping `t += d * 2.4` slicing through the octahedron surface"),
        ("lygia_boxf_gamma", "patriciogonzalezvivo/lygia", "sdf/boxFrameSDF.glsl",
         _make_raymarch_3d_shader(helper_code=lygia_boxf_h, sdf_expr="boxFrameSDF(p, vec3(0.50), 0.085)", cam_pos=(1.6, 1.2, 1.85), cam_target=(0.0, 0.0, 0.0), light_dir=(0.65, 0.85, 0.50), albedo=(0.92, 0.68, 0.22), rim_color=(1.0, 0.92, 0.60), bg_bot=(0.07, 0.08, 0.14), bg_top=(0.18, 0.20, 0.30)),
         None, "vec3(1.0 / 2.2)", "vec3(2.2)", "Applied inverse gamma `pow(col, 2.2)` instead of `1.0 / 2.2`, crushing midtones to dark shadows"),
        ("lygia_sdf_bool_sign", "patriciogonzalezvivo/lygia", "sdf/torusSDF.glsl",
         _make_raymarch_3d_shader(helper_code=lygia_torus_h, sdf_expr="max(length(p) - 0.68, -torusSDF(p, vec2(0.56, 0.22)))", cam_pos=(1.35, 1.05, 1.85), cam_target=(0.0, 0.0, 0.0), light_dir=(0.62, 0.85, 0.55), albedo=(0.24, 0.82, 0.62), rim_color=(0.76, 1.00, 0.88), bg_bot=(0.06, 0.10, 0.14), bg_top=(0.14, 0.22, 0.28)),
         None, "max(length(p) - 0.68, -torusSDF(p, vec2(0.56, 0.22)))", "max(length(p) - 0.68, torusSDF(p, vec2(0.56, 0.22)))", "Missing minus sign in CSG subtraction `max(sphere, -torus)`, computing intersection instead of carving a groove"),
        ("lygia_uv_center", "patriciogonzalezvivo/lygia", "sdf/heartSDF.glsl",
         _make_2d_sdf_shader(helper_code=lygia_heart_h, sdf_call="heartSDF(st)", thresh=0.52, fill_a=(0.92, 0.22, 0.36), fill_b=(1.0, 0.60, 0.42), bg_a=(0.07, 0.06, 0.14), bg_b=(0.16, 0.10, 0.24), contour_col=(1.0, 0.90, 0.92)),
         None, "float mask = 1.0 - smoothstep(-0.006, 0.006, d);", "float mask = smoothstep(-0.006, 0.006, d);", "Inverted SDF interior/exterior mask `smoothstep` instead of `1.0 - smoothstep`"),
        ("lygia_star_aspect", "patriciogonzalezvivo/lygia", "sdf/starSDF.glsl",
         _make_2d_sdf_shader(helper_code=lygia_star_h, sdf_call="starSDF(st, 6, 0.14)", thresh=0.44, fill_a=(0.98, 0.78, 0.18), fill_b=(0.94, 0.36, 0.18), bg_a=(0.06, 0.09, 0.18), bg_b=(0.12, 0.20, 0.34), contour_col=(1.0, 0.95, 0.74)),
         None, "vec2 st = gl_FragCoord.xy / u_resolution;", "vec2 st = gl_FragCoord.xy / (u_resolution * vec2(1.0, 0.62));", "Distorted Y aspect ratio scaling on UV coordinates stretching the star vertically"),
        ("lygia_fbm_freq", "patriciogonzalezvivo/lygia", "generative/fbm.glsl",
         f"""{_lygia_header()}\n{lygia_fbm_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    float v = clamp(0.5 + 0.5 * fbm(uv * 4.5 + vec2(0.4, 0.2)), 0.0, 1.0);\n    vec3 col = mix(vec3(0.08, 0.14, 0.30), vec3(0.96, 0.84, 0.52), v);\n    fragColor = vec4(col, 1.0);\n}}""",
         None, "uv * 4.5", "uv * 16.0", "Overscaled fBM domain frequency (`16.0` instead of `4.5`) turning clouds into fine grain"),
        ("lygia_voronoi_inv", "patriciogonzalezvivo/lygia", "generative/voronoi.glsl",
         f"""{_lygia_header()}\n{lygia_vor_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 vo = voronoi(uv * 5.0, 0.8);\n    float v = clamp(1.0 - vo.z * 1.15, 0.0, 1.0);\n    vec3 col = mix(vec3(0.08, 0.09, 0.18), vec3(0.96, 0.56, 0.22), v);\n    fragColor = vec4(col, 1.0);\n}}""",
         None, "1.0 - vo.z * 1.15", "vo.z * 1.15", "Forgot `1.0 -` inversion on Voronoi cell distance, lighting borders instead of cell cores"),
        ("smin_hard_min", "stackgl/glsl-smooth-min", "poly.glsl",
         _make_raymarch_3d_shader(helper_code=smin_poly_h, sdf_expr="smin(length(p - vec3(-0.34, 0.0, 0.0)) - 0.42, length(p - vec3(0.34, 0.0, 0.0)) - 0.42, 0.36)", cam_pos=(0.0, 0.75, 2.15), cam_target=(0.0, 0.0, 0.0), light_dir=(0.6, 0.85, 0.55), albedo=(0.88, 0.32, 0.62), rim_color=(1.0, 0.76, 0.90), bg_bot=(0.07, 0.07, 0.14), bg_top=(0.16, 0.16, 0.28)),
         None, "smin(length(p - vec3(-0.34, 0.0, 0.0)) - 0.42, length(p - vec3(0.34, 0.0, 0.0)) - 0.42, 0.36)", "max(length(p - vec3(-0.34, 0.0, 0.0)) - 0.42, length(p - vec3(0.34, 0.0, 0.0)) - 0.42)", "Used CSG intersection `max` instead of smooth-union `smin`, clipping both spheres to a thin lens"),
        ("bp_wrong_halfvec", "stackgl/glsl-specular-blinn-phong", "index.glsl",
         _make_raymarch_3d_shader(helper_code=bp_h, sdf_expr="length(p) - 0.70", cam_pos=(0.0, 0.45, 2.05), cam_target=(0.0, 0.0, 0.0), light_dir=(0.62, 0.82, 0.58), albedo=(0.20, 0.54, 0.92), rim_color=(0.76, 0.94, 1.0), bg_bot=(0.06, 0.07, 0.14), bg_top=(0.14, 0.18, 0.30), spec_expr="blinnPhongSpecular(L, V, N, 24.0)"),
         None, "blinnPhongSpecular(L, V, N, 24.0)", "blinnPhongSpecular(-L, V, N, 24.0)", "Passed negated light `-L` to `blinnPhongSpecular`, extinguishing the specular highlight"),
        ("on_wrong_normal", "stackgl/glsl-diffuse-oren-nayar", "index.glsl",
         _make_raymarch_3d_shader(helper_code=on_h, sdf_expr="length(p) - 0.70", cam_pos=(0.0, 0.45, 2.05), cam_target=(0.0, 0.0, 0.0), light_dir=(0.68, 0.78, 0.52), albedo=(0.90, 0.58, 0.34), rim_color=(1.0, 0.86, 0.68), bg_bot=(0.08, 0.08, 0.13), bg_top=(0.18, 0.19, 0.26), diff_expr="orenNayarDiffuse(L, V, N, 0.80, 1.0)", spec_expr="0.06 * pow(max(dot(N, normalize(L + V)), 0.0), 14.0)"),
         None, "orenNayarDiffuse(L, V, N, 0.80, 1.0)", "orenNayarDiffuse(L, V, -N, 0.80, 1.0)", "Passed inverted surface normal `-N` into `orenNayarDiffuse`"),
        ("blur9_dir_bug", "Jam3/glsl-fast-gaussian-blur", "9.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\n{gb9_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    fragColor = blur9(u_tex0, uv, u_resolution, vec2(4.0, 0.0));\n}}""",
         "geometric_studio", "vec2(4.0, 0.0)", "vec2(0.0, 4.0)", "Blurred vertically `(0, 4)` instead of horizontally `(4, 0)`"),
        ("cesium_hsb_swiz", "CesiumGS/cesium", "packages/engine/Source/Shaders/Builtin/Functions/HSBToRGB.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nout vec4 fragColor;\n{cs_hsb_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    fragColor = vec4(czm_HSBToRGB(vec3(uv.x, 0.85, 0.25 + 0.75 * uv.y)), 1.0);\n}}""",
         None, "vec3(uv.x, 0.85, 0.25 + 0.75 * uv.y)", "vec3(uv.y, 0.85, 0.25 + 0.75 * uv.x)", "Transposed hue and brightness axes (`uv.y` vs `uv.x`) in `czm_HSBToRGB`"),
        ("cesium_sat_inv", "CesiumGS/cesium", "packages/engine/Source/Shaders/Builtin/Functions/saturation.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\n{cs_sat_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 c = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);\n    fragColor = vec4(clamp(czm_saturation(c, mix(0.0, 2.4, uv.x)), 0.0, 1.0), 1.0);\n}}""",
         "color_wheel_grid", "mix(0.0, 2.4, uv.x)", "mix(2.4, 0.0, uv.x)", "Reversed saturation ramp direction (`2.4 -> 0.0` instead of `0.0 -> 2.4`)"),
        ("dither4x4_scale", "hughsk/glsl-dither", "4x4.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\n{luma_h}\n{d4_h}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 src = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);\n    float d = dither4x4(gl_FragCoord.xy, luma(src));\n    fragColor = vec4(mix(vec3(0.08, 0.11, 0.18), vec3(0.96, 0.92, 0.82), d), 1.0);\n}}""",
         "hdr_spheres", "dither4x4(gl_FragCoord.xy, luma(src))", "dither4x4(gl_FragCoord.xy, 1.0 - luma(src))", "Inverted luminance `1.0 - luma(src)` before Bayer 4x4 thresholding"),
        ("fog_mix_order", "hughsk/glsl-fog", "exp2.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nout vec4 fragColor;\n{fog_h}\nfloat mapP(vec3 p) {{ vec3 q = p; q.xz = mod(p.xz + 1.1, 2.2) - 1.1; return min(length(q.xz) - 0.28, p.y + 0.65); }}\nvoid main() {{\n    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;\n    vec3 ro = vec3(1.1, 0.45, 0.0); vec3 rd = normalize(vec3(uv.x, uv.y - 0.12, 1.4));\n    vec3 fogC = vec3(0.76, 0.82, 0.90); float t = 0.0; bool hit = false;\n    for (int i = 0; i < 80; i++) {{ float d = mapP(ro + rd * t); if (d < 0.002) {{ hit = true; break; }} if (t > 16.0) break; t += d; }}\n    vec3 col = fogC;\n    if (hit) {{\n        vec3 p = ro + rd * t; vec2 e = vec2(0.002, -0.002);\n        vec3 N = normalize(e.xyy*mapP(p+e.xyy)+e.yyx*mapP(p+e.yyx)+e.yxy*mapP(p+e.yxy)+e.xxx*mapP(p+e.xxx));\n        vec3 surf = vec3(0.22, 0.28, 0.38) * (0.25 + 0.75 * max(dot(N, normalize(vec3(0.5,0.8,-0.4))), 0.0));\n        col = mix(surf, fogC, fogFactorExp2(t, 0.20));\n    }}\n    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);\n}}""",
         None, "mix(surf, fogC, fogFactorExp2(t, 0.20))", "mix(fogC, surf, fogFactorExp2(t, 0.20))", "Swapped `mix(surf, fogC, f)` arguments, putting fog on foreground pillars and dark surfaces at infinity"),
        ("threejs_reinhard_exp", "mrdoob/three.js", "src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js",
         """#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\nvoid main() {\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 c = texture(u_tex0, uv).rgb * 1.45;\n    vec3 tm = clamp(c / (vec3(1.0) + c), 0.0, 1.0);\n    fragColor = vec4(pow(tm, vec3(1.0 / 2.2)), 1.0);\n}""",
         "hdr_spheres", "c / (vec3(1.0) + c)", "c / (vec3(3.5) + c)", "Wrong Reinhard denominator constant `3.5` instead of `1.0`, severely darkening HDR output"),
        ("tonemap_aces_clamp", "dmnsgn/glsl-tone-map", "packages/glsl-tone-map/aces.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\n{_extract_tone_map_fn('aces.glsl')[0]}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 hdr = texture(u_tex0, uv).rgb * 1.30;\n    vec3 col = pow(clamp(aces(hdr), 0.0, 1.0), vec3(1.0 / 2.2));\n    fragColor = vec4(col, 1.0);\n}}""",
         "hdr_spheres", "pow(clamp(aces(hdr), 0.0, 1.0), vec3(1.0 / 2.2))", "pow(clamp(aces(hdr), 0.0, 1.0), vec3(2.2))", "Applied `pow(..., 2.2)` instead of `1.0 / 2.2` sRGB encoding after ACES tone mapping"),
    ]
    for slug, repo, rel, gold, scene_n, good_s, bad_s, bug_desc in single_bug_specs:
        assert good_s in gold, f"Missing target snippet in {slug}"
        buggy = gold.replace(good_s, bad_s, 1)
        train.append(ShaderSpec(
            task_id=f"w28b_t2_train_dbg_{slug}",
            split="train",
            track="glsl-multiframe-sim-debug",
            category="shader_bugfix",
            oss_repo=repo,
            oss_file=rel,
            title=f"GLSL Shader Bugfix: {slug}",
            spec_text=f"Inspect the TARGET vs BUGGY renders and repair the bug in this `#version 300 es` WebGL2 shader derived from `{repo}` (`{rel}`).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            input_scene=scene_n,
            thinking_notes=f"Visual comparison between TARGET and BUGGY pinpoints {bug_desc}. Fixing that defect restores exact match.",
        ))

    # =========================================================================
    # EVAL TRACK 2 (18 tasks — 100% strictly disjoint EVAL_REPOS!)
    # =========================================================================

    # PART A: 12 Real Multi-Frame Ping-Pong WebGL2 FBO Simulations (Eval)
    # 1. skeeto/webgl-game-of-life (4 tasks)
    gol_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
int getCell(vec2 offset) {
    return int(texture(u_state, (gl_FragCoord.xy + offset) / u_resolution).r + 0.5);
}
void main() {
    int sum =
        getCell(vec2(-1.0, -1.0)) +
        getCell(vec2(-1.0,  0.0)) +
        getCell(vec2(-1.0,  1.0)) +
        getCell(vec2( 0.0, -1.0)) +
        getCell(vec2( 0.0,  1.0)) +
        getCell(vec2( 1.0, -1.0)) +
        getCell(vec2( 1.0,  0.0)) +
        getCell(vec2( 1.0,  1.0));
    if (sum == 3) {
        fragColor = vec4(1.0, 1.0, 1.0, 1.0);
    } else if (sum == 2) {
        float cur = float(getCell(vec2(0.0, 0.0)));
        fragColor = vec4(cur, cur, cur, 1.0);
    } else {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    }
}
"""
    gol_display = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {
    vec2 uv = gl_FragCoord.xy / u_resolution;
    float alive = texture(u_state, uv).r;
    vec3 col = mix(vec3(0.06, 0.08, 0.14), vec3(0.26, 0.94, 0.68), alive);
    fragColor = vec4(col, 1.0);
}
"""
    gol_inits = [
        ("r_pentomino_grid", "ivec2 c = ivec2(gl_FragCoord.xy) % 16; float a = ((c.x==7&&c.y==8)||(c.x==8&&c.y==8)||(c.x==6&&c.y==7)||(c.x==7&&c.y==7)||(c.x==7&&c.y==6)) ? 1.0 : 0.0;", "getCell(vec2( 0.0,  1.0)) +", "getCell(vec2( 0.0,  0.0)) +", "Counted center cell `(0,0)` instead of north neighbor `(0,1)` in Moore neighborhood sum"),
        ("diamond_rings", "vec2 p = gl_FragCoord.xy - 0.5 * u_resolution; float d = abs(p.x) + abs(p.y); float a = (mod(floor(d), 7.0) < 2.0 && d < 54.0) ? 1.0 : 0.0;", "if (sum == 3) {", "if (sum == 4) {", "Wrong birth threshold `sum == 4` instead of Conway B3 rule `sum == 3`"),
        ("hash_soup_center", "vec2 cell = floor(gl_FragCoord.xy); float r = length(cell - 0.5 * u_resolution); float h = fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453); float a = (r < 48.0 && h > 0.55) ? 1.0 : 0.0;", "else if (sum == 2) {", "else if (sum == 1) {", "Wrong survival threshold `sum == 1` instead of Conway S2 rule `sum == 2`"),
        ("cross_bars", "ivec2 c = ivec2(gl_FragCoord.xy) - ivec2(u_resolution * 0.5); float a = ((abs(c.x) < 42 && abs(c.y) <= 3) || (abs(c.y) < 42 && abs(c.x) <= 3)) ? 1.0 : 0.0;", "getCell(vec2( 1.0, -1.0)) +\n        getCell(vec2( 1.0,  0.0)) +\n        getCell(vec2( 1.0,  1.0));", "0;", "Dropped the entire eastern column `(1,-1)`, `(1,0)`, `(1,1)` from the 8-neighbor Moore stencil"),
    ]
    for slug, init_expr, good_s, bad_s, bug_desc in gol_inits:
        buggy = gol_gold.replace(good_s, bad_s, 1)
        init_glsl = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
out vec4 fragColor;
void main() {{
    {init_expr}
    fragColor = vec4(a, a, a, 1.0);
}}
"""
        ev.append(ShaderSpec(
            task_id=f"w28b_t2_eval_skeeto_gol_{slug}",
            split="eval",
            track="glsl-multiframe-sim-debug",
            category="sim_cellular_automata",
            oss_repo="skeeto/webgl-game-of-life",
            oss_file="glsl/gol.frag",
            title=f"Conway Game of Life FBO Bugfix ({slug})",
            spec_text="Repair the buggy WebGL2 `#version 300 es` Conway's Game of Life (`B3/S23`) ping-pong cellular automaton shader (16 generations, `NEAREST` sampling).",
            gold_glsl=gol_gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": init_glsl,
                "display_glsl": gol_display,
                "num_steps": 16,
                "snapshot_steps": [0, 8, 16],
                "use_float": False,
                "use_linear": False,
                "wrap_clamp": False,
            },
            thinking_notes=f"Inspecting the Game of Life state evolution strip reveals {bug_desc}. Restoring the exact 8-neighbor Moore stencil and B3/S23 rule recovers identical generations.",
        ))

    # 2. evanw/webgl-water 2D Heightfield Wave Equation (4 tasks)
    water_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
void main() {
    vec2 coord = gl_FragCoord.xy / u_resolution;
    vec2 delta = 1.0 / u_resolution;
    vec4 info = texture(u_state, coord);
    vec2 dx = vec2(delta.x, 0.0);
    vec2 dy = vec2(0.0, delta.y);
    float average = (
        texture(u_state, coord - dx).r +
        texture(u_state, coord - dy).r +
        texture(u_state, coord + dx).r +
        texture(u_state, coord + dy).r
    ) * 0.25;
    info.g += (average - info.r) * 2.0;
    info.g *= 0.992;
    info.r += info.g;
    fragColor = info;
}
"""
    water_cases = [
        ("water_accel_sign", "twin_drops", "aqua", "info.g += (average - info.r) * 2.0;", "info.g += (info.r - average) * 2.0;", "Inverted restoring acceleration sign `(info.r - average)` blowing up water height"),
        ("water_damp", "ring_pulse", "aqua", "info.g *= 0.992;", "info.g *= 0.550;", "Overdamped water velocity (`0.550` vs `0.992`), killing outgoing ripples"),
        ("water_avg_weight", "triangle_drops", "amber", ") * 0.25;", ") * 0.42;", "Wrong 4-neighbor average coefficient `0.42` instead of `0.25`"),
        ("water_channel_bug", "twin_drops", "aqua", "info.r += info.g;", "info.r -= info.g;", "Subtracted velocity `info.r -= info.g` instead of adding `info.r += info.g`, destabilizing wave integration"),
    ]
    for slug, pat, tint, good_s, bad_s, bug_desc in water_cases:
        buggy = water_gold.replace(good_s, bad_s, 1)
        ev.append(ShaderSpec(
            task_id=f"w28b_t2_eval_evanw_water_{slug}",
            split="eval",
            track="glsl-multiframe-sim-debug",
            category="sim_wave_pde",
            oss_repo="evanw/webgl-water",
            oss_file="water.js",
            title=f"EvanW WebGL Water Heightfield Bugfix ({slug})",
            spec_text="Repair the buggy WebGL2 `#version 300 es` heightfield wave-equation ping-pong shader from `evanw/webgl-water` (`water.js`, 26 steps, `(height, velocity)` in `.rg`).",
            gold_glsl=water_gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": _ripple_init_glsl(pat),
                "display_glsl": _wave_display_glsl(tint),
                "num_steps": 26,
                "snapshot_steps": [0, 13, 26],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": True,
            },
            thinking_notes=f"Comparing the TARGET vs BUGGY water wave evolution strips identifies {bug_desc}. Restoring Evan Wallace's wave PDE step reproduces exact concentric ripples.",
        ))

    # 3. amandaghassaei/FluidSimulation Ping-Pong Fluid Kernels (4 tasks)
    amanda_adv_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
vec2 getWrappedUV(vec2 uv) {
    return fract(uv);
}
void main() {
    vec2 vUV = gl_FragCoord.xy / u_resolution;
    vec4 cur = texture(u_state, vUV);
    vec2 backUV = getWrappedUV(vUV - 0.024 * cur.rg);
    vec4 next = texture(u_state, backUV);
    fragColor = vec4(next.rg, next.b * 0.992, 1.0);
}
"""
    amanda_jac_gold = """#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform sampler2D u_state;
out vec4 fragColor;
vec2 getWrappedUV(vec2 uv) { return fract(uv); }
void main() {
    vec2 vUV = gl_FragCoord.xy / u_resolution;
    vec2 u_pxSize = 1.0 / u_resolution;
    float n = texture(u_state, getWrappedUV(vUV + vec2(0.0, u_pxSize.y))).r;
    float s = texture(u_state, getWrappedUV(vUV - vec2(0.0, u_pxSize.y))).r;
    float e = texture(u_state, getWrappedUV(vUV + vec2(u_pxSize.x, 0.0))).r;
    float w = texture(u_state, getWrappedUV(vUV - vec2(u_pxSize.x, 0.0))).r;
    float d = texture(u_state, vUV).g;
    float p = (n + s + e + w - d) / 4.0;
    fragColor = vec4(p, d, 0.0, 1.0);
}
"""
    amanda_cases = [
        ("advect_sign", "src/kernels/AdvectionShader.glsl", amanda_adv_gold, _fluid_advect_init_glsl("vortex_dye"), _fluid_display_glsl("dye"), 24, "vUV - 0.024 * cur.rg", "vUV + 0.024 * cur.rg", "Advected forward `+ 0.024 * vel` instead of semi-Lagrangian backward trace `- 0.024 * vel`"),
        ("advect_decay", "src/kernels/AdvectionShader.glsl", amanda_adv_gold, _fluid_advect_init_glsl("double_gyre"), _fluid_display_glsl("dye"), 24, "next.b * 0.992", "next.b * 0.800", "Excessive per-step dye decay `0.800` erasing tracer dye before frame 24"),
        ("jacobi_beta", "src/kernels/JacobiShader.glsl", amanda_jac_gold, pavel_jacobi_init.format(div_expr="exp(-dot(uv-vec2(0.35,0.45),uv-vec2(0.35,0.45))*170.0) - exp(-dot(uv-vec2(0.65,0.55),uv-vec2(0.65,0.55))*170.0)"), _fluid_display_glsl("pressure"), 32, "(n + s + e + w - d) / 4.0;", "(n + s + e + w - d) / 2.5;", "Wrong Jacobi denominator `u_beta = 2.5` instead of `4.0`, destabilizing Poisson relaxation"),
        ("jacobi_div_sign", "src/kernels/JacobiShader.glsl", amanda_jac_gold, pavel_jacobi_init.format(div_expr="sin(uv.x*6.28318*2.0)*cos(uv.y*6.28318*2.0)"), _fluid_display_glsl("pressure"), 32, "(n + s + e + w - d) / 4.0;", "(n + s + e + w + d) / 4.0;", "Flipped divergence term `+ d` instead of `- d` in Jacobi pressure update"),
    ]
    for slug, rel, gold, init_g, disp_g, steps, good_s, bad_s, bug_desc in amanda_cases:
        buggy = gold.replace(good_s, bad_s, 1)
        ev.append(ShaderSpec(
            task_id=f"w28b_t2_eval_amanda_fluid_{slug}",
            split="eval",
            track="glsl-multiframe-sim-debug",
            category="sim_fluid_pde",
            oss_repo="amandaghassaei/FluidSimulation",
            oss_file=rel,
            title=f"FluidSimulation Kernel Bugfix ({slug})",
            spec_text=f"Repair the buggy WebGL2 `#version 300 es` fluid simulation ping-pong kernel derived from `amandaghassaei/FluidSimulation` (`{rel}`, {steps} iterations).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            render_mode="multiframe_sim",
            sim_config={
                "init_glsl": init_g,
                "display_glsl": disp_g,
                "num_steps": steps,
                "snapshot_steps": [0, steps // 2, steps],
                "use_float": True,
                "use_linear": True,
                "wrap_clamp": False,
            },
            thinking_notes=f"Comparing TARGET vs BUGGY evolution strips reveals {bug_desc}. Fixing the PDE kernel matches the reference fluid state.",
        ))

    # PART B: 6 Single-Pass Complex Shader Bugfixes (Eval — strictly EVAL_REPOS!)
    beck_dist = _load_clean_glsl("stackgl/glsl-specular-beckmann", "distribution.glsl")
    beck_idx = _load_clean_glsl("stackgl/glsl-specular-beckmann", "index.glsl").replace("distribution(", "beckmannDistribution(")
    bayer_bab = _load_clean_glsl("BabylonJS/Babylon.js", "packages/dev/core/src/Shaders/ShadersInclude/bayerDitherFunctions.fx")
    cp_code = _load_clean_glsl("Erkaman/glsl-cos-palette", "index.glsl")

    eval_single_bugs: list[tuple[str, str, str, str, str | None, str, str, str]] = [
        ("cos_palette_dot", "Erkaman/glsl-cos-palette", "index.glsl",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nout vec4 fragColor;\n{cp_code}\nvoid main() {{\n    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;\n    vec3 ro = vec3(0.0, 0.25, 2.05); vec3 rd = normalize(vec3(uv, -1.65));\n    vec3 col = vec3(0.07, 0.08, 0.14);\n    float b = dot(ro, rd); float c = dot(ro, ro) - 0.72*0.72; float h = b*b - c;\n    if (h > 0.0) {{\n        vec3 p = ro + rd * (-b - sqrt(h)); vec3 N = normalize(p); vec3 V = -rd; vec3 L = normalize(vec3(0.6,0.8,0.5));\n        vec3 alb = cosPalette(1.0 - max(dot(N, V), 0.0), vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.00, 0.10, 0.20));\n        col = alb * (0.20 + 0.85 * max(dot(N, L), 0.0)) + vec3(0.55) * pow(max(dot(N, normalize(L + V)), 0.0), 32.0);\n    }}\n    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);\n}}""",
         None, "max(dot(N, L), 0.0)", "max(dot(N, -L), 0.0)", "Inverted light dot product `dot(N, -L)` darkening the illuminated hemisphere"),
        ("beckmann_rough", "stackgl/glsl-specular-beckmann", "index.glsl",
         _make_raymarch_3d_shader(helper_code=beck_dist + "\n" + beck_idx, sdf_expr="length(p) - 0.70", cam_pos=(0.0, 0.50, 2.05), cam_target=(0.0, 0.0, 0.0), light_dir=(0.60, 0.82, 0.55), albedo=(0.76, 0.30, 0.42), rim_color=(1.0, 0.76, 0.84), bg_bot=(0.07, 0.07, 0.13), bg_top=(0.16, 0.17, 0.28), spec_expr="0.50 * beckmannSpecular(L, V, N, 0.26)"),
         None, "beckmannSpecular(L, V, N, 0.26)", "beckmannSpecular(-L, V, N, 0.26)", "Negated light vector `-L` in `beckmannSpecular` killing specular highlight"),
        ("wagner_sobel_sign", "spite/Wagner", "fragment-shaders/sobel-fs.glsl",
         """#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\nvoid main() {\n    vec2 vUv = gl_FragCoord.xy / u_resolution;\n    float x = 1.0 / u_resolution.x; float y = 1.0 / u_resolution.y;\n    vec4 hx = -texture(u_tex0, vUv+vec2(-x,-y)) - 2.0*texture(u_tex0, vUv+vec2(-x,0.0)) - texture(u_tex0, vUv+vec2(-x,y))\n              +texture(u_tex0, vUv+vec2( x,-y)) + 2.0*texture(u_tex0, vUv+vec2( x,0.0)) + texture(u_tex0, vUv+vec2( x,y));\n    vec4 hy = -texture(u_tex0, vUv+vec2(-x,-y)) - 2.0*texture(u_tex0, vUv+vec2(0.0,-y)) - texture(u_tex0, vUv+vec2(x,-y))\n              +texture(u_tex0, vUv+vec2(-x, y)) + 2.0*texture(u_tex0, vUv+vec2(0.0, y)) + texture(u_tex0, vUv+vec2(x, y));\n    fragColor = vec4(clamp(sqrt(hx.rgb*hx.rgb + hy.rgb*hy.rgb), 0.0, 1.0), 1.0);\n}""",
         "geometric_studio", "+texture(u_tex0, vUv+vec2( x,-y)) + 2.0*texture(u_tex0, vUv+vec2( x,0.0)) + texture(u_tex0, vUv+vec2( x,y));", "+texture(u_tex0, vUv+vec2(-x,-y)) + 2.0*texture(u_tex0, vUv+vec2(-x,0.0)) + texture(u_tex0, vUv+vec2(-x,y));", "Sampled `-x` instead of `+x` on right Sobel column, cancelling horizontal edges to zero"),
        ("wagner_rgbsplit", "spite/Wagner", "fragment-shaders/rgb-split-fs.glsl",
         """#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\nvoid main() {\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec2 off = vec2(0.022, 0.008);\n    float r = texture(u_tex0, clamp(uv + off, 0.0, 1.0)).r;\n    float g = texture(u_tex0, uv).g;\n    float b = texture(u_tex0, clamp(uv - off, 0.0, 1.0)).b;\n    fragColor = vec4(r, g, b, 1.0);\n}""",
         "geometric_studio", "uv - off", "uv + off * 3.0", "Shifted blue channel in the same direction (`+3*off`) instead of opposite (`-off`)"),
        ("postproc_scanlines", "vanruesc/postprocessing", "src/effects/glsl/scanlines.frag",
         """#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\nvoid main() {\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    vec3 src = clamp(texture(u_tex0, uv).rgb, 0.0, 1.0);\n    float sl = 0.65 + 0.35 * sin(uv.y * 140.0);\n    fragColor = vec4(src * sl, 1.0);\n}""",
         "geometric_studio", "sin(uv.y * 140.0)", "sin(uv.x * 140.0)", "Modulated vertical stripes (`uv.x`) instead of horizontal CRT scanlines (`uv.y`)"),
        ("babylon_bayer_div", "BabylonJS/Babylon.js", "packages/dev/core/src/Shaders/ShadersInclude/bayerDitherFunctions.fx",
         f"""#version 300 es\nprecision highp float;\nuniform vec2 u_resolution;\nuniform sampler2D u_tex0;\nout vec4 fragColor;\n{bayer_bab}\nvoid main() {{\n    vec2 uv = gl_FragCoord.xy / u_resolution;\n    float lum = dot(clamp(texture(u_tex0, uv).rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));\n    float thr = bayerDither8(floor(gl_FragCoord.xy)) / 64.0;\n    fragColor = vec4(lum > thr ? vec3(0.95, 0.94, 0.86) : vec3(0.08, 0.10, 0.18), 1.0);\n}}""",
         "hdr_spheres", "/ 64.0;", "/ 16.0;", "Divided 8x8 Bayer value (`0..63`) by `16.0` instead of `64.0`, crushing most pixels below threshold"),
    ]
    for slug, repo, rel, gold, scene_n, good_s, bad_s, bug_desc in eval_single_bugs:
        assert good_s in gold, f"Missing target snippet in eval {slug}"
        buggy = gold.replace(good_s, bad_s, 1)
        ev.append(ShaderSpec(
            task_id=f"w28b_t2_eval_dbg_{slug}",
            split="eval",
            track="glsl-multiframe-sim-debug",
            category="shader_bugfix",
            oss_repo=repo,
            oss_file=rel,
            title=f"GLSL Shader Bugfix: {slug}",
            spec_text=f"Inspect the TARGET vs BUGGY renders and repair the bug in this `#version 300 es` WebGL2 shader derived from `{repo}` (`{rel}`).",
            gold_glsl=gold,
            buggy_glsl=buggy,
            bug_summary=bug_desc,
            input_scene=scene_n,
            thinking_notes=f"Comparing TARGET vs BUGGY reveals {bug_desc}. Fixing that expression achieves exact visual convergence.",
        ))

    assert len(train) == 60, f"Expected 60 Track 2 train tasks, got {len(train)}"
    assert len(ev) == 18, f"Expected 18 Track 2 eval tasks, got {len(ev)}"
    return train, ev


# ---------------------------------------------------------------------------
# TRACK 3: `glsl-vloop-shader-refine` (70 Train / 18 Eval)
# Real 2-to-3-turn visual + compiler-error feedback trajectories via ShaderLoopEnv
# ---------------------------------------------------------------------------


def _inject_real_glsl_compile_error(gold: str, err_kind: int) -> tuple[str, str]:
    """Produce a realistic `#version 300 es` compiler error caught by real ANGLE/SwiftShader `gl.getShaderInfoLog`."""
    kind = err_kind % 5
    if kind == 0:
        broken = gold.replace("out vec4 fragColor;", "// missing out vec4 fragColor").replace("fragColor =", "gl_FragColor =")
        if "gl_FragColor =" in broken:
            return broken, "Used WebGL1 `gl_FragColor` instead of `#version 300 es` `out vec4 fragColor;`"
    if kind == 1:
        broken = gold.replace("void main() {", "void main() {\n    float uv_scale = 2;", 1)
        if broken != gold:
            return broken, "Implicit `const int` to `highp float` conversion (`float uv_scale = 2;` instead of `2.0`)"
    if kind == 2:
        if "texture(u_tex0," in gold:
            broken = gold.replace("texture(u_tex0,", "texture2D(u_tex0,", 1)
            return broken, "Used deprecated WebGL1 `texture2D(...)` instead of `#version 300 es` `texture(...)`"
        broken = gold.replace("void main() {", "void main() {\n    vec4 bad_rgba = vec4(vec3(0.5));", 1)
        if broken != gold:
            return broken, "Constructed `vec4(vec3(0.5))` with only 3 components instead of 4"
    if kind == 3:
        broken = gold.replace("uniform vec2 u_resolution;", "uniform vec2 u_res;", 1)
        if broken != gold:
            return broken, "Declared uniform `u_res` instead of `u_resolution`, causing an undeclared identifier error in `main()`"
    broken = gold.replace("void main() {", "void main() {\n    vec3 init_bias = 0;", 1)
    return broken, "Assigned integer literal `0` to `vec3 init_bias` (illegal implicit cast in GLSL ES 3.00)"


def _make_visual_defect_variants(spec: ShaderSpec, idx: int) -> tuple[str, str, str, str]:
    """Create two progressively closer compiling visual drafts `(draft_coarse, desc_coarse, draft_mid, desc_mid)`.

    Guaranteed to compile cleanly in Chrome WebGL2, fail the verifier threshold, and converge monotonically.
    """
    gold = spec.gold_glsl
    lines = gold.rstrip().splitlines()
    # Insert a clean post-assignment color defect right before the final `}` of `void main()`
    last_brace = len(lines) - 1
    while last_brace > 0 and lines[last_brace].strip() != "}":
        last_brace -= 1

    if idx % 3 == 0:
        patch = "    fragColor = vec4(clamp(vec3(fragColor.b * 0.90 + 0.12, fragColor.r * 0.78 + 0.04, fragColor.g * 1.08 + 0.08), 0.0, 1.0), 1.0);"
        desc_mid = "RGB color channels cyclically permuted (`(b, r, g)`) with blue-green offset"
    elif idx % 3 == 1:
        patch = "    fragColor = vec4(clamp(vec3(fragColor.r * 1.18 + 0.22, fragColor.g * 0.58 + 0.04, fragColor.b * 0.36), 0.0, 1.0), 1.0);"
        desc_mid = "color palette heavily shifted warm-amber (R boosted +0.22, G/B attenuated)"
    else:
        patch = "    fragColor = vec4(clamp(vec3(fragColor.r * 0.44 + 0.04, fragColor.g * 0.86 + 0.10, fragColor.b * 1.18 + 0.18), 0.0, 1.0), 1.0);"
        desc_mid = "color palette shifted cool-cyan (R attenuated to 0.44x, G/B lifted)"

    draft_mid = "\n".join(lines[:last_brace] + [patch] + lines[last_brace:])

    # Draft coarse (2 defects: spatial UV offset/scale + the visual defect from draft_mid)
    if "gl_FragCoord.xy" in draft_mid:
        if idx % 2 == 0:
            draft_coarse = draft_mid.replace("gl_FragCoord.xy", "(gl_FragCoord.xy + vec2(44.0, -34.0))", 1)
            desc_coarse = f"spatial UV shifted by (+44px, -34px) AND {desc_mid}"
        else:
            draft_coarse = draft_mid.replace("gl_FragCoord.xy", "(gl_FragCoord.xy * 0.68 + u_resolution * 0.16)", 1)
            desc_coarse = f"spatial zoom/offset error (0.68x UV scale) AND {desc_mid}"
    else:
        draft_coarse = draft_mid
        desc_coarse = desc_mid

    return draft_coarse, desc_coarse, draft_mid, desc_mid


def build_track3_specs(
    t1_train: list[ShaderSpec],
    t1_eval: list[ShaderSpec],
) -> tuple[list[ShaderSpec], list[ShaderSpec]]:
    """Build Track 3 (`glsl-vloop-shader-refine`: 70 train / 18 eval) from real-OSS Track 1 specs.

    Mix of:
      - `compile_then_visual` (3 turns: Turn 1 real GLSL compile error -> Turn 2 real visual diff -> Turn 3 PASS)
      - `two_stage_visual`    (3 turns: Turn 1 coarse 2-defect diff -> Turn 2 mid 1-defect diff -> Turn 3 PASS)
      - `one_stage_visual`    (2 turns: Turn 1 1-defect visual diff -> Turn 2 PASS)
    """
    def _build_split(src_specs: list[ShaderSpec], split: str) -> list[ShaderSpec]:
        out: list[ShaderSpec] = []
        n = len(src_specs)
        for i, base in enumerate(src_specs):
            # Deterministic balanced mix across modes:
            # ~45% compile_then_visual, ~35% two_stage_visual, ~20% one_stage_visual
            rem = i % 20
            if rem < 9:
                vmode = "compile_then_visual"
            elif rem < 16:
                vmode = "two_stage_visual"
            else:
                vmode = "one_stage_visual"

            draft_coarse, desc_coarse, draft_mid, desc_mid = _make_visual_defect_variants(base, i)
            drafts: list[dict[str, Any]] = []
            if vmode == "compile_then_visual":
                err_glsl, err_desc = _inject_real_glsl_compile_error(draft_mid, i)
                drafts = [
                    {"stage": "compile_error", "glsl": err_glsl, "defect": err_desc},
                    {"stage": "visual_defect", "glsl": draft_mid, "defect": desc_mid},
                ]
            elif vmode == "two_stage_visual":
                drafts = [
                    {"stage": "visual_coarse", "glsl": draft_coarse, "defect": desc_coarse},
                    {"stage": "visual_mid", "glsl": draft_mid, "defect": desc_mid},
                ]
            else:
                drafts = [
                    {"stage": "visual_single", "glsl": draft_mid, "defect": desc_mid},
                ]

            out.append(ShaderSpec(
                task_id=base.task_id.replace("_t1_", "_t3_vloop_"),
                split=split,
                track="glsl-vloop-shader-refine",
                category=base.category,
                oss_repo=base.oss_repo,
                oss_file=base.oss_file,
                title=f"Visual-Loop Shader Refine: {base.title}",
                spec_text=base.spec_text,
                gold_glsl=base.gold_glsl,
                thinking_notes=base.thinking_notes,
                u_time=base.u_time,
                input_scene=base.input_scene,
                vloop_mode=vmode,
                vloop_drafts=drafts,
            ))
        assert len(out) == n
        return out

    train_v = _build_split(t1_train, "train")
    eval_v = _build_split(t1_eval, "eval")
    assert len(train_v) == 70
    assert len(eval_v) == 18
    return train_v, eval_v
