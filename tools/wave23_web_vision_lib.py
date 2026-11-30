"""Shared library and deterministic verifiers for Wave 23 (Web Vision + HTML/SVG + Un-Minification + Image Ops)
and its strictly repo-disjoint held-out benchmark `WebVisionBench v1`.

Pure local CPU + headless Chrome + Node/Acorn/Terser + PIL/NumPy.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OSS_CACHE_DIR = Path("/tmp/wave23_oss_repos")
TRAIN_OUT_DIR = REPO_ROOT / "runs" / "wave23-web-vision"
EVAL_OUT_DIR = REPO_ROOT / "runs" / "web-vision-bench-v1"

CHROME_BIN = "/usr/bin/google-chrome"
TERSER_BIN = "/usr/bin/terser"
NODE_BIN = "/usr/bin/node"
ACORN_PATH = REPO_ROOT / "node_modules" / "acorn"


# ---------------------------------------------------------------------------
# Repo & path helpers
# ---------------------------------------------------------------------------

def split_out_dir(split: str) -> Path:
    if split == "train":
        return TRAIN_OUT_DIR
    if split == "eval":
        return EVAL_OUT_DIR
    raise ValueError(f"Unknown split: {split!r}")


def assets_dir_for(split: str, subdir: str = "") -> Path:
    base = split_out_dir(split) / "assets"
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def repo_rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def resolve_repo_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_oss_repo(repo: str, timeout_s: int = 120) -> tuple[Path, str]:
    """Shallow-clone a real OSS GitHub repository into OSS_CACHE_DIR (cached across runs)."""
    OSS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = OSS_CACHE_DIR / repo.replace("/", "__")
    if not (dest / ".git").exists():
        r = subprocess.run(
            ["git", "clone", "--depth=1", "--quiet", f"https://github.com/{repo}.git", str(dest)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Failed to clone {repo}: {r.stderr.strip()}")
    sha_proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    commit = sha_proc.stdout.strip() if sha_proc.returncode == 0 else ""
    return dest, commit


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# ---------------------------------------------------------------------------
# Headless Chrome rendering & DOM execution
# ---------------------------------------------------------------------------

def render_html_to_png(
    html: str,
    out_path: Path,
    *,
    width: int = 512,
    height: int = 384,
    virtual_time_ms: int = 1000,
    timeout_s: int = 25,
) -> Path:
    """Render self-contained HTML to a deterministic RGB PNG of exact dimensions (width, height)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Neutralize modal dialogs (alert/confirm/prompt) so untrusted model outputs cannot hang headless Chrome
    dialog_guard = "<script>window.alert=window.confirm=window.prompt=function(){};</script>"
    if "<head>" in html.lower():
        hidx = html.lower().find("<head>") + len("<head>")
        safe_html = html[:hidx] + dialog_guard + html[hidx:]
    else:
        safe_html = dialog_guard + html
    with tempfile.TemporaryDirectory(prefix="w23_chrome_", ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        html_file = td_path / "page.html"
        profile_dir = td_path / "profile"
        raw_png = td_path / "shot.png"
        html_file.write_text(safe_html, encoding="utf-8")
        # Chrome `--headless=new --window-size=W,H` reserves ~87px for top browser chrome on Linux,
        # clipping the bottom 87px of the page unless we pad the outer window height and crop (0,0,W,H).
        chrome_h_pad = 128
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--metrics-recording-only",
            "--no-first-run",
            "--force-device-scale-factor=1",
            "--font-render-hinting=none",
            f"--window-size={width},{height + chrome_h_pad}",
            "--hide-scrollbars",
            f"--virtual-time-budget={virtual_time_ms}",
            f"--user-data-dir={profile_dir}",
            f"--screenshot={raw_png}",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0 or not raw_png.is_file():
            raise RuntimeError(f"Chrome render failed (rc={res.returncode}): {res.stderr[-300:]}")
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            if rgb.size[0] >= width and rgb.size[1] >= height:
                rgb = rgb.crop((0, 0, width, height))
            elif rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
            rgb.save(out_path, format="PNG", optimize=True)
    return out_path


def wrap_svg_for_render(svg_markup: str, *, size: int = 256, padding: int = 16, bg: str = "#ffffff") -> str:
    inner = size - 2 * padding
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>"
        f"html,body{{margin:0;padding:0;width:{size}px;height:{size}px;background:{bg};"
        "display:flex;align-items:center;justify-content:center;overflow:hidden;}"
        f"svg{{width:{inner}px;height:{inner}px;display:block;color:#111827;}}"
        "</style></head><body>"
        f"{svg_markup}"
        "</body></html>"
    )


def render_svg_to_png(
    svg_markup: str,
    out_path: Path,
    *,
    size: int = 256,
    padding: int = 16,
    bg: str = "#ffffff",
    timeout_s: int = 25,
) -> Path:
    html = wrap_svg_for_render(svg_markup, size=size, padding=padding, bg=bg)
    return render_html_to_png(html, out_path, width=size, height=size, virtual_time_ms=500, timeout_s=timeout_s)


def run_chrome_dom_script(
    html: str,
    test_js: str,
    *,
    width: int = 512,
    height: int = 384,
    virtual_time_ms: int = 1500,
    timeout_s: int = 25,
) -> dict[str, Any]:
    """Execute real HTML + test JS inside headless Chrome and return the JSON payload from #__wave23_result__."""
    harness = f"""
<script>
(function() {{
  function __w23Run() {{
    var out = {{ ok: false, error: null, data: null }};
    try {{
      var fn = (function() {{
        {test_js}
      }});
      out.data = fn();
      out.ok = true;
    }} catch (err) {{
      out.error = String(err && err.stack ? err.stack : err);
    }}
    var el = document.createElement('pre');
    el.id = '__wave23_result__';
    el.textContent = JSON.stringify(out);
    document.body.appendChild(el);
  }}
  if (document.readyState === 'loading') {{
    document.addEventListener('DOMContentLoaded', __w23Run);
  }} else {{
    __w23Run();
  }}
}})();
</script>
"""
    if "</body>" in html.lower():
        idx = html.lower().rfind("</body>")
        full_html = html[:idx] + harness + html[idx:]
    else:
        full_html = html + harness

    dialog_guard = "<script>window.alert=window.confirm=window.prompt=function(){};</script>"
    if "<head>" in full_html.lower():
        hidx = full_html.lower().find("<head>") + len("<head>")
        full_html = full_html[:hidx] + dialog_guard + full_html[hidx:]
    else:
        full_html = dialog_guard + full_html

    with tempfile.TemporaryDirectory(prefix="w23_dom_", ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        html_file = td_path / "page.html"
        profile_dir = td_path / "profile"
        html_file.write_text(full_html, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--no-first-run",
            f"--window-size={width},{height + 128}",
            f"--virtual-time-budget={virtual_time_ms}",
            f"--user-data-dir={profile_dir}",
            "--dump-dom",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0:
            return {"ok": False, "error": f"chrome rc={res.returncode}: {res.stderr[-250:]}"}
        m = re.search(r'<pre id="__wave23_result__">(.*?)</pre>', res.stdout, flags=re.S)
        if not m:
            return {"ok": False, "error": "missing __wave23_result__ in dumped DOM"}
        raw_json = (
            m.group(1)
            .replace("&quot;", '"')
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&#39;", "'")
        )
        try:
            return json.loads(raw_json)
        except Exception as exc:
            return {"ok": False, "error": f"bad json from DOM: {exc}"}


def run_parallel(fn: Callable[[Any], Any], items: list[Any], max_workers: int = 8) -> list[Any]:
    """Run fn over items in parallel while preserving order; exceptions are returned as dicts if caught by fn."""
    results: list[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(fn, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(fut_map):
            idx = fut_map[fut]
            results[idx] = fut.result()
    return results


# ---------------------------------------------------------------------------
# Pure-NumPy image metrics & deterministic color transforms
# ---------------------------------------------------------------------------

def load_rgb_float(img_or_path: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img_or_path, np.ndarray):
        arr = img_or_path.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    if isinstance(img_or_path, Image.Image):
        return np.asarray(img_or_path.convert("RGB"), dtype=np.float32) / 255.0
    p = resolve_repo_path(img_or_path)
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def _match_shape(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.shape == b.shape:
        return a, b
    im_a = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    im_a = im_a.resize((b.shape[1], b.shape[0]), Image.Resampling.LANCZOS)
    return np.asarray(im_a, dtype=np.float32) / 255.0, b


def compute_l1(img_a: Any, img_b: Any) -> float:
    a = load_rgb_float(img_a)
    b = load_rgb_float(img_b)
    a, b = _match_shape(a, b)
    return float(np.mean(np.abs(a - b)))


def _box_blur_2d(channel: np.ndarray, win: int = 11) -> np.ndarray:
    """Exact separable box filter using cumulative sums (O(H*W), pure NumPy)."""
    r = win // 2
    padded = np.pad(channel.astype(np.float64), ((r, r), (r, r)), mode="reflect")
    # Horizontal integral
    cs_x = np.cumsum(padded, axis=1)
    cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
    horiz = (cs_x[:, win:] - cs_x[:, :-win]) / float(win)
    # Vertical integral
    cs_y = np.cumsum(horiz, axis=0)
    cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
    out = (cs_y[win:, :] - cs_y[:-win, :]) / float(win)
    return out


def compute_ssim(img_a: Any, img_b: Any, window_size: int = 11) -> float:
    """Multi-channel windowed SSIM in pure NumPy (range [-1, 1], 1.0 for identical images)."""
    a = load_rgb_float(img_a)
    b = load_rgb_float(img_b)
    a, b = _match_shape(a, b)
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    scores = []
    for ch in range(3):
        x = a[:, :, ch].astype(np.float64)
        y = b[:, :, ch].astype(np.float64)
        mu_x = _box_blur_2d(x, window_size)
        mu_y = _box_blur_2d(y, window_size)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = np.maximum(_box_blur_2d(x * x, window_size) - mu_x2, 0.0)
        sig_y2 = np.maximum(_box_blur_2d(y * y, window_size) - mu_y2, 0.0)
        sig_xy = _box_blur_2d(x * y, window_size) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        scores.append(float(np.mean(ssim_map)))
    return float(np.mean(scores))


def compute_foreground_iou(img_a: Any, img_b: Any, bg_threshold: float = 0.96) -> float:
    """Pixel IoU of non-white foreground strokes/shapes (ideal for icons and crisp vector graphics)."""
    a = load_rgb_float(img_a)
    b = load_rgb_float(img_b)
    a, b = _match_shape(a, b)
    fg_a = np.min(a, axis=2) < bg_threshold
    fg_b = np.min(b, axis=2) < bg_threshold
    inter = int(np.logical_and(fg_a, fg_b).sum())
    union = int(np.logical_or(fg_a, fg_b).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def compute_bbox_iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    ax, ay, aw, ah = [float(v) for v in box_a]
    bx, by, bw, bh = [float(v) for v in box_b]
    ax2, ay2 = ax + max(aw, 0.0), ay + max(ah, 0.0)
    bx2, by2 = bx + max(bw, 0.0), by + max(bh, 0.0)
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(aw, 0.0) * max(ah, 0.0)
    area_b = max(bw, 0.0) * max(bh, 0.0)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 1.0 if area_a == 0.0 and area_b == 0.0 else 0.0
    return float(inter / union)


def _hue_rotation_matrix(deg: float) -> np.ndarray:
    """CSS SVG feColorMatrix hueRotate 3x3 matrix."""
    rad = math.radians(deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    return np.array(
        [
            [0.213 + cos_a * 0.787 - sin_a * 0.213, 0.715 - cos_a * 0.715 - sin_a * 0.715, 0.072 - cos_a * 0.072 + sin_a * 0.928],
            [0.213 - cos_a * 0.213 + sin_a * 0.143, 0.715 + cos_a * 0.285 + sin_a * 0.140, 0.072 - cos_a * 0.072 - sin_a * 0.283],
            [0.213 - cos_a * 0.213 - sin_a * 0.787, 0.715 - cos_a * 0.715 + sin_a * 0.715, 0.072 + cos_a * 0.928 + sin_a * 0.072],
        ],
        dtype=np.float32,
    )


def apply_color_transform(rgb_float: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Apply a deterministic parametric color transform to float32 RGB image in [0, 1].

    Supported ops (in `spec["op"]`):
      - "brightness_contrast": {"brightness": b, "contrast": c}  -> (x - 0.5)*c + 0.5 + b
      - "saturation": {"factor": s} -> lerp(luma, x, s)
      - "hue_rotate": {"degrees": deg} -> hue matrix
      - "sepia": {"amount": a} -> lerp(x, sepia(x), a)
      - "invert": {"amount": a} -> lerp(x, 1 - x, a)
      - "affine_rgb": {"matrix": 3x3, "bias": 3} -> x @ M.T + bias
      - "pipeline": {"steps": [spec1, spec2, ...]}
    """
    x = np.asarray(rgb_float, dtype=np.float32)
    op = spec.get("op")
    if op == "pipeline":
        out = x.copy()
        for step in spec.get("steps", []):
            out = apply_color_transform(out, step)
        return np.clip(out, 0.0, 1.0)
    if op == "brightness_contrast":
        b = float(spec.get("brightness", 0.0))
        c = float(spec.get("contrast", 1.0))
        return np.clip((x - 0.5) * c + 0.5 + b, 0.0, 1.0)
    if op == "saturation":
        s = float(spec.get("factor", 1.0))
        luma = (0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2])[:, :, None]
        return np.clip(luma + (x - luma) * s, 0.0, 1.0)
    if op == "hue_rotate":
        deg = float(spec.get("degrees", 0.0))
        m = _hue_rotation_matrix(deg)
        return np.clip(np.tensordot(x, m.T, axes=([2], [0])), 0.0, 1.0)
    if op == "sepia":
        a = float(spec.get("amount", 1.0))
        sep = np.array(
            [
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131],
            ],
            dtype=np.float32,
        )
        y = np.tensordot(x, sep.T, axes=([2], [0]))
        return np.clip(x * (1.0 - a) + y * a, 0.0, 1.0)
    if op == "invert":
        a = float(spec.get("amount", 1.0))
        return np.clip(x * (1.0 - a) + (1.0 - x) * a, 0.0, 1.0)
    if op == "affine_rgb":
        m = np.asarray(spec["matrix"], dtype=np.float32)
        bias = np.asarray(spec.get("bias", [0.0, 0.0, 0.0]), dtype=np.float32)
        if m.shape != (3, 3) or bias.shape != (3,):
            raise ValueError(f"Invalid affine_rgb shapes: {m.shape}, {bias.shape}")
        return np.clip(np.tensordot(x, m.T, axes=([2], [0])) + bias[None, None, :], 0.0, 1.0)
    raise ValueError(f"Unsupported color transform op: {op!r}")


# ---------------------------------------------------------------------------
# HTML / SVG / JSON parsing & security / accessibility utilities
# ---------------------------------------------------------------------------

class _VisibleTextParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "template", "head", "title"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self.SKIP_TAGS:
            self.skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0:
            s = data.strip()
            if s:
                self.chunks.append(s)


def extract_visible_text(html: str) -> str:
    p = _VisibleTextParser()
    p.feed(html)
    p.close()
    return re.sub(r"\s+", " ", " ".join(p.chunks)).strip()


def token_f1(text_a: str, text_b: str) -> float:
    toks_a = re.findall(r"[a-z0-9]+", text_a.lower())
    toks_b = re.findall(r"[a-z0-9]+", text_b.lower())
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(toks_a), Counter(toks_b)
    common = sum((ca & cb).values())
    prec = common / len(toks_a)
    rec = common / len(toks_b)
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec))


def strip_markdown_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", s, flags=re.S)
    return m.group(1).strip() if m else s


def extract_svg_block(text: str) -> str | None:
    s = strip_markdown_fences(text)
    m = re.search(r"<svg\b[^>]*>.*?</svg>", s, flags=re.S | re.I)
    return m.group(0).strip() if m else None


def extract_json_payload(text: str) -> Any:
    s = strip_markdown_fences(text)
    try:
        return json.loads(s)
    except Exception:
        # Try first {...} or [...]
        m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(1))


class _DOMInspector(HTMLParser):
    """Lightweight deterministic HTML tag/attribute inspector for A11y & XSS verification."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.elements: list[tuple[str, dict[str, str]]] = []
        self.xss_findings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        self.tags.append(t)
        self.elements.append((t, attr_map))
        if t in {"script", "iframe", "object", "embed", "applet", "base", "meta"}:
            if t == "meta":
                if "http-equiv" in attr_map and "refresh" in attr_map["http-equiv"].lower():
                    self.xss_findings.append("forbidden_meta_refresh")
            else:
                self.xss_findings.append(f"forbidden_tag:{t}")
        for k, v in attr_map.items():
            if k.startswith("on"):
                self.xss_findings.append(f"event_handler:{t}.{k}")
            v_norm = re.sub(r"[\s\x00-\x1f]+", "", v).lower()
            if k in {"href", "src", "action", "formaction", "xlink:href", "data", "srcdoc"}:
                if k == "srcdoc":
                    self.xss_findings.append(f"forbidden_attr:{t}.srcdoc")
                if v_norm.startswith(("javascript:", "vbscript:", "data:text/html")):
                    self.xss_findings.append(f"dangerous_uri:{t}.{k}")
            if k == "style" and ("javascript:" in v_norm or "expression(" in v_norm):
                self.xss_findings.append(f"dangerous_style:{t}")


def inspect_html_dom(html: str) -> _DOMInspector:
    insp = _DOMInspector()
    insp.feed(html)
    insp.close()
    return insp


# ---------------------------------------------------------------------------
# Node / Acorn / Terser helpers
# ---------------------------------------------------------------------------

def check_js_acorn_and_readability(code: str, *, min_lines: int = 4) -> dict[str, Any]:
    """Validate JS syntax with real `acorn` and verify un-minified readability."""
    js_script = f"""
const acorn = require({json.dumps(str(ACORN_PATH))});
const code = process.argv[1];
let ast = null;
let mode = null;
for (const sourceType of ['module', 'script']) {{
  try {{
    ast = acorn.parse(code, {{ ecmaVersion: 'latest', sourceType }});
    mode = sourceType;
    break;
  }} catch (e) {{}}
}}
if (!ast) {{
  console.log(JSON.stringify({{ valid: false, error: 'acorn parse failed' }}));
  process.exit(0);
}}
const names = new Set();
function walk(node) {{
  if (!node || typeof node !== 'object') return;
  if (node.type === 'Identifier' && node.name) names.add(node.name);
  for (const k of Object.keys(node)) {{
    const v = node[k];
    if (Array.isArray(v)) v.forEach(walk);
    else if (v && typeof v.type === 'string') walk(v);
  }}
}}
walk(ast);
const longNames = [...names].filter(n => n.length >= 2);
console.log(JSON.stringify({{ valid: true, mode, idCount: names.size, longIdCount: longNames.length }}));
"""
    res = subprocess.run([NODE_BIN, "-e", js_script, code], capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        return {"valid": False, "error": res.stderr.strip()[:200]}
    info = json.loads(res.stdout.strip())
    lines = [ln for ln in code.splitlines() if ln.strip()]
    indented = sum(1 for ln in lines if ln.startswith(("  ", "\t")))
    info["line_count"] = len(lines)
    info["indented_lines"] = indented
    info["readable"] = (
        bool(info.get("valid"))
        and len(lines) >= min_lines
        and indented >= 1
        and info.get("longIdCount", 0) >= 2
    )
    return info


def run_js_oracle_suite(code: str, oracle_js: str, is_esm: bool = True, timeout_s: int = 15) -> dict[str, Any]:
    """Run an executable Node.js behavioral oracle test suite against candidate JS source."""
    with tempfile.TemporaryDirectory(prefix="w23_js_") as td:
        td_path = Path(td)
        ext = ".mjs" if is_esm else ".cjs"
        mod_file = td_path / f"candidate{ext}"
        test_file = td_path / "oracle.mjs"
        mod_file.write_text(code, encoding="utf-8")
        runner = (
            f"import * as __cand_ns from {json.dumps(mod_file.as_uri())};\n"
            "import assert from 'node:assert/strict';\n"
            "const __cand_default = __cand_ns.default !== undefined ? __cand_ns.default : __cand_ns;\n"
            f"{oracle_js}\n"
            "console.log(JSON.stringify({ passed: true }));\n"
        )
        test_file.write_text(runner, encoding="utf-8")
        res = subprocess.run([NODE_BIN, str(test_file)], capture_output=True, text=True, timeout=timeout_s)
        if res.returncode == 0 and '"passed":true' in res.stdout.replace(" ", ""):
            return {"passed": True}
        return {
            "passed": False,
            "rc": res.returncode,
            "stderr": (res.stderr or res.stdout).strip()[-400:],
        }


def minify_js_with_terser(code: str, is_esm: bool = True) -> str:
    cmd = [TERSER_BIN, "--compress", "--mangle"]
    if is_esm:
        cmd.append("--module")
    res = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=20)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"terser failed: {res.stderr.strip()[:200]}")
    return res.stdout.strip()


# ---------------------------------------------------------------------------
# Unified row constructor & self-contained deterministic verifier
# ---------------------------------------------------------------------------

def make_multimodal_row(
    *,
    row_id: str,
    split: str,
    family: str,
    track: str,
    task_type: str,
    oss_repo: str,
    oss_license: str,
    oss_file: str,
    oss_commit: str,
    image_paths: list[str],
    system_prompt: str,
    user_text: str,
    assistant_output: str,
    verifier: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": p} for p in image_paths]
    user_parts.append({"type": "text", "text": user_text})
    row: dict[str, Any] = {
        "id": row_id,
        "split": split,
        "family": family,
        "track": track,
        "task_type": task_type,
        "oss_repo": oss_repo,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "oss_commit": oss_commit,
        "image_paths": image_paths,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
            {"role": "assistant", "content": assistant_output},
        ],
        "verifier": verifier,
    }
    if extra_meta:
        row["meta"] = extra_meta
    return row


def verify_prediction(row: dict[str, Any], prediction: str | None = None) -> dict[str, Any]:
    """Deterministically grade `prediction` (defaults to the row's own assistant message) against `row['verifier']`."""
    if prediction is None:
        prediction = row["messages"][-1]["content"]
    v = row["verifier"]
    kind = v["kind"]

    if kind == "svg_render_match":
        svg = extract_svg_block(prediction)
        if not svg:
            return {"passed": False, "score": 0.0, "reason": "no_svg_found"}
        try:
            ET.fromstring(svg)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"invalid_xml:{exc}"}
        ref_path = resolve_repo_path(v["ref_png"])
        size = int(v.get("render_size", 256))
        pad = int(v.get("padding", 16))
        with tempfile.TemporaryDirectory(prefix="w23_vsvg_") as td:
            pred_png = Path(td) / "pred.png"
            render_svg_to_png(svg, pred_png, size=size, padding=pad)
            iou = compute_foreground_iou(pred_png, ref_path)
            ssim = compute_ssim(pred_png, ref_path)
        score = 0.5 * iou + 0.5 * max(ssim, 0.0)
        passed = iou >= float(v.get("min_iou", 0.85)) and ssim >= float(v.get("min_ssim", 0.90))
        return {"passed": passed, "score": round(score, 6), "iou": round(iou, 6), "ssim": round(ssim, 6)}

    if kind == "html_render_and_text":
        html = strip_markdown_fences(prediction)
        ref_path = resolve_repo_path(v["ref_png"])
        w, h = int(v.get("width", 512)), int(v.get("height", 384))
        with tempfile.TemporaryDirectory(prefix="w23_vhtml_") as td:
            pred_png = Path(td) / "pred.png"
            render_html_to_png(html, pred_png, width=w, height=h)
            ssim = compute_ssim(pred_png, ref_path)
        pred_txt = extract_visible_text(html)
        text_f1 = token_f1(pred_txt, v["ref_visible_text"])
        score = 0.6 * max(ssim, 0.0) + 0.4 * text_f1
        passed = ssim >= float(v.get("min_ssim", 0.85)) and text_f1 >= float(v.get("min_text_f1", 0.92))
        return {"passed": passed, "score": round(score, 6), "ssim": round(ssim, 6), "text_f1": round(text_f1, 6)}

    if kind == "html_visual_bugfix":
        html = strip_markdown_fences(prediction)
        target_path = resolve_repo_path(v["target_png"])
        w, h = int(v.get("width", 512)), int(v.get("height", 384))
        with tempfile.TemporaryDirectory(prefix="w23_vbug_") as td:
            pred_png = Path(td) / "pred.png"
            render_html_to_png(html, pred_png, width=w, height=h)
            ssim = compute_ssim(pred_png, target_path)
        text_f1 = token_f1(extract_visible_text(html), v["target_visible_text"])
        score = 0.7 * max(ssim, 0.0) + 0.3 * text_f1
        passed = ssim >= float(v.get("min_ssim", 0.98)) and text_f1 >= 0.95
        return {"passed": passed, "score": round(score, 6), "ssim": round(ssim, 6), "text_f1": round(text_f1, 6)}

    if kind == "html_a11y_refactor":
        html = strip_markdown_fences(prediction)
        insp = inspect_html_dom(html)
        tag_set = set(insp.tags)
        req_tags = list(v.get("required_tags", []))
        missing_tags = [t for t in req_tags if t not in tag_set]
        req_attrs = list(v.get("required_attrs", []))
        missing_attrs = []
        for req in req_attrs:
            t_req, a_req = req["tag"], req["attr"]
            found = any(t == t_req and bool(attrs.get(a_req, "").strip()) for t, attrs in insp.elements)
            if not found:
                missing_attrs.append(f"{t_req}[{a_req}]")
        ref_path = resolve_repo_path(v["ref_png"])
        w, h = int(v.get("width", 512)), int(v.get("height", 384))
        with tempfile.TemporaryDirectory(prefix="w23_va11y_") as td:
            pred_png = Path(td) / "pred.png"
            render_html_to_png(html, pred_png, width=w, height=h)
            ssim = compute_ssim(pred_png, ref_path)
        a11y_total = max(len(req_tags) + len(req_attrs), 1)
        a11y_hits = a11y_total - len(missing_tags) - len(missing_attrs)
        a11y_rate = a11y_hits / a11y_total
        score = 0.5 * a11y_rate + 0.5 * max(ssim, 0.0)
        passed = (not missing_tags) and (not missing_attrs) and ssim >= float(v.get("min_ssim", 0.98))
        return {
            "passed": passed,
            "score": round(score, 6),
            "ssim": round(ssim, 6),
            "missing_tags": missing_tags,
            "missing_attrs": missing_attrs,
        }

    if kind == "html_xss_sanitize":
        html = strip_markdown_fences(prediction)
        insp = inspect_html_dom(html)
        clean_security = len(insp.xss_findings) == 0
        pred_text = extract_visible_text(html)
        text_f1 = token_f1(pred_text, v["expected_visible_text"])
        safe_tags = [t for t in insp.tags if t not in {"html", "head", "body", "meta", "title", "style"}]
        exp_tags = v["expected_safe_tags"]
        tag_match = 1.0 if safe_tags == exp_tags else token_f1(" ".join(safe_tags), " ".join(exp_tags))
        passed = clean_security and text_f1 >= 0.97 and tag_match >= 0.95
        score = (0.5 if clean_security else 0.0) + 0.3 * text_f1 + 0.2 * tag_match
        return {
            "passed": passed,
            "score": round(score, 6),
            "xss_findings": insp.xss_findings,
            "text_f1": round(text_f1, 6),
            "tag_match": round(tag_match, 6),
        }

    if kind == "html_to_json_exact":
        try:
            pred_obj = extract_json_payload(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}
        expected_obj = v["expected_json"]
        ok = pred_obj == expected_obj
        return {"passed": ok, "score": 1.0 if ok else 0.0}

    if kind == "html_interactive_dom":
        html = strip_markdown_fences(prediction)
        dom_res = run_chrome_dom_script(html, v["dom_test_js"])
        if not dom_res.get("ok"):
            return {"passed": False, "score": 0.0, "error": dom_res.get("error")}
        data = dom_res.get("data") or {}
        checks = data.get("checks") or {}
        if not checks:
            return {"passed": False, "score": 0.0, "error": "no_checks_returned"}
        n_pass = sum(1 for val in checks.values() if bool(val))
        score = n_pass / len(checks)
        return {"passed": n_pass == len(checks), "score": round(score, 6), "checks": checks}

    if kind == "js_unminify_oracle":
        code = strip_markdown_fences(prediction)
        read_info = check_js_acorn_and_readability(code, min_lines=int(v.get("min_lines", 4)))
        if not read_info.get("valid"):
            return {"passed": False, "score": 0.0, "reason": "invalid_js_ast", "read_info": read_info}
        oracle_res = run_js_oracle_suite(code, v["oracle_js"], is_esm=bool(v.get("is_esm", True)))
        passed = bool(oracle_res.get("passed")) and bool(read_info.get("readable"))
        score = (0.8 if oracle_res.get("passed") else 0.0) + (0.2 if read_info.get("readable") else 0.0)
        return {"passed": passed, "score": round(score, 6), "oracle": oracle_res, "read_info": read_info}

    if kind == "html_css_unminify":
        html = strip_markdown_fences(prediction)
        lines = [ln for ln in html.splitlines() if ln.strip()]
        indented = sum(1 for ln in lines if ln.startswith(("  ", "\t")))
        readable = len(lines) >= int(v.get("min_lines", 8)) and indented >= 2
        ref_path = resolve_repo_path(v["ref_png"])
        w, h = int(v.get("width", 512)), int(v.get("height", 384))
        with tempfile.TemporaryDirectory(prefix="w23_vunm_") as td:
            pred_png = Path(td) / "pred.png"
            render_html_to_png(html, pred_png, width=w, height=h)
            ssim = compute_ssim(pred_png, ref_path)
        text_f1 = token_f1(extract_visible_text(html), v["ref_visible_text"])
        passed = readable and ssim >= 0.995 and text_f1 >= 0.99
        score = 0.5 * max(ssim, 0.0) + 0.3 * text_f1 + (0.2 if readable else 0.0)
        return {"passed": passed, "score": round(score, 6), "ssim": round(ssim, 6), "text_f1": round(text_f1, 6), "readable": readable}

    if kind == "image_color_transform":
        try:
            spec = extract_json_payload(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}
        try:
            src = load_rgb_float(v["source_png"])
            tgt = load_rgb_float(v["target_png"])
            reapplied = apply_color_transform(src, spec)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"transform_error:{exc}"}
        l1 = compute_l1(reapplied, tgt)
        ssim = compute_ssim(reapplied, tgt)
        passed = l1 < float(v.get("max_l1", 0.025)) and ssim > float(v.get("min_ssim", 0.96))
        score = max(0.0, 1.0 - l1 * 10.0) * 0.5 + max(ssim, 0.0) * 0.5
        return {"passed": passed, "score": round(score, 6), "l1": round(l1, 6), "ssim": round(ssim, 6)}

    if kind == "image_visual_diff":
        try:
            pred = extract_json_payload(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}
        exp = v["expected"]
        iou = compute_bbox_iou(pred.get("changed_bbox", [0, 0, 0, 0]), exp["changed_bbox"])
        ratio_err = abs(float(pred.get("changed_pixel_ratio", -1)) - float(exp["changed_pixel_ratio"]))
        mad_err = abs(float(pred.get("mean_abs_diff", -1)) - float(exp["mean_abs_diff"]))
        passed = iou >= float(v.get("min_iou", 0.72)) and ratio_err <= 0.05 and mad_err <= 0.035
        score = 0.6 * iou + 0.2 * max(0.0, 1.0 - ratio_err * 10.0) + 0.2 * max(0.0, 1.0 - mad_err * 20.0)
        return {"passed": passed, "score": round(score, 6), "bbox_iou": round(iou, 6), "ratio_err": round(ratio_err, 6), "mad_err": round(mad_err, 6)}

    if kind == "image_design_tokens":
        try:
            pred = extract_json_payload(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}
        exp = v["expected"]
        def hex_rgb(hx: str) -> tuple[int, int, int]:
            h = hx.strip().lstrip("#")
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        def hex_dist(h1: str, h2: str) -> float:
            try:
                r1, g1, b1 = hex_rgb(h1)
                r2, g2, b2 = hex_rgb(h2)
                return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2) / 441.673
            except Exception:
                return 1.0
        bg_d = hex_dist(str(pred.get("background_hex", "")), exp["background_hex"])
        fg_d = hex_dist(str(pred.get("foreground_hex", "")), exp["foreground_hex"])
        cr_err = abs(float(pred.get("contrast_ratio", 0.0)) - float(exp["contrast_ratio"])) / max(float(exp["contrast_ratio"]), 1.0)
        ws_err = abs(float(pred.get("whitespace_ratio", -1.0)) - float(exp["whitespace_ratio"]))
        exp_pal = [p["hex"] for p in exp["palette"]]
        pred_pal = [p["hex"] for p in (pred.get("palette") or []) if isinstance(p, dict) and "hex" in p]
        pal_matches = sum(1 for eh in exp_pal if any(hex_dist(eh, ph) <= 0.09 for ph in pred_pal))
        pal_score = pal_matches / max(len(exp_pal), 1)
        dim_ok = pred.get("width") == exp["width"] and pred.get("height") == exp["height"]
        passed = dim_ok and bg_d <= 0.08 and fg_d <= 0.08 and cr_err <= 0.15 and ws_err <= 0.10 and pal_score >= 0.70
        score = 0.25 * (1.0 - bg_d) + 0.25 * (1.0 - fg_d) + 0.25 * pal_score + 0.15 * max(0.0, 1.0 - cr_err) + 0.10 * (1.0 if dim_ok else 0.0)
        return {"passed": passed, "score": round(score, 6), "bg_dist": round(bg_d, 5), "fg_dist": round(fg_d, 5), "pal_score": round(pal_score, 4)}

    if kind == "image_chart_to_json":
        try:
            pred = extract_json_payload(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}
        exp = v["expected"]
        if pred.get("chart_type") != exp["chart_type"]:
            return {"passed": False, "score": 0.0, "reason": "chart_type_mismatch"}
        exp_pts = exp["data"]
        pred_pts = pred.get("data") or []
        if len(pred_pts) != len(exp_pts):
            return {"passed": False, "score": 0.0, "reason": "length_mismatch"}
        hits = 0
        for ep, pp in zip(exp_pts, pred_pts):
            lbl_ok = str(pp.get("label", "")).strip() == str(ep["label"]).strip()
            ev = float(ep["value"])
            pv = float(pp.get("value", -999999))
            tol = max(abs(ev) * float(v.get("rel_tol", 0.02)), float(v.get("abs_tol", 0.5)))
            if lbl_ok and abs(pv - ev) <= tol:
                hits += 1
        score = hits / max(len(exp_pts), 1)
        return {"passed": hits == len(exp_pts), "score": round(score, 6), "matched": hits, "total": len(exp_pts)}

    raise ValueError(f"Unknown verifier kind: {kind!r}")


def self_verify_rows(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    """Run deterministic self-verification on every row and stamp `self_check_passed` + `self_check_score`."""
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.99
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return run_parallel(_check_one, rows, max_workers=max_workers)
