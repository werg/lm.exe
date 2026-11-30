"""Wave 23 Part 2A: Real OSS HTML+CSS Component Harvester & `image -> HTML/CSS` Track.

Strictly repo-disjoint split:
  Train HTML/CSS repos:
    - jgthms/bulma (MIT)
    - pure-css/pure (BSD-3-Clause)
    - oxalorg/sakura (MIT)
    - andybrewer/mvp (MIT)
  Held-out Eval HTML/CSS repos (`WebVisionBench v1`):
    - kognise/water.css (MIT)
    - jenil/chota (MIT)
    - kevquirk/simple.css (MIT)

Extracts genuine self-contained HTML+CSS component snippets from real OSS stylesheets
and docs/demos, strips external CDN links, tree-shakes only matching real OSS CSS rules,
renders deterministically offline at 512x384 PNG via headless Chrome, and verifies
round-trip visual SSIM + DOM visible text parity.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402

SYSTEM_PROMPT_IMG2HTML = (
    "You are an expert front-end engineer. Given a 512x384 screenshot of a web UI component, "
    "write clean, self-contained HTML with an inline <style> block that faithfully reproduces "
    "the layout, typography, colors, spacing, and visible text. Return only the complete HTML document."
)

# Inline 1x1 / geometric SVG placeholder for replacing broken external image URLs offline
_INLINE_IMG_SVG = (
    "data:image/svg+xml;utf8,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' width='128' height='96' viewBox='0 0 128 96'%3E"
    "%3Crect width='128' height='96' rx='6' fill='%23dbeafe'/%3E"
    "%3Ccircle cx='42' cy='34' r='12' fill='%233b82f6'/%3E"
    "%3Cpath d='M16 78 L52 46 L76 66 L94 52 L114 78 Z' fill='%2360a5fa'/%3E"
    "%3C/svg%3E"
)


# ---------------------------------------------------------------------------
# Sanitize external URLs + extract clean HTML fragments
# ---------------------------------------------------------------------------

def sanitize_offline_html_fragment(html: str) -> str:
    """Make an OSS HTML fragment 100% offline-deterministic without altering structure or text."""
    s = html
    # Strip Jekyll/Liquid blocks if any slipped through
    s = re.sub(r"\{%.*?%\}", "", s, flags=re.S)
    s = re.sub(r"\{\{.*?\}\}", "", s, flags=re.S)
    # Remove HTML comments and scripts/external links
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<script\b[^>]*>.*?</script>", "", s, flags=re.S | re.I)
    s = re.sub(r"<link\b[^>]*>", "", s, flags=re.I)
    s = re.sub(r"<iframe\b[^>]*>.*?</iframe>", "", s, flags=re.S | re.I)
    # Replace remote or relative <img src=...> with deterministic inline SVG placeholder
    def _fix_img(m: re.Match[str]) -> str:
        tag = m.group(0)
        tag = re.sub(r'\bsrc="[^"]*"', f'src="{_INLINE_IMG_SVG}"', tag, flags=re.I)
        tag = re.sub(r"\bsrc='[^']*'", f'src="{_INLINE_IMG_SVG}"', tag, flags=re.I)
        tag = re.sub(r'\bsrcset="[^"]*"', "", tag, flags=re.I)
        return tag
    s = re.sub(r"<img\b[^>]*>", _fix_img, s, flags=re.I)
    # Collapse excessive blank lines
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


class _TagClassCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: set[str] = {"html", "body", "*"}
        self.classes: set[str] = set()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.add(tag.lower())
        for k, v in attrs:
            if not v:
                continue
            kl = k.lower()
            if kl == "class":
                for c in v.split():
                    self.classes.add(c.strip())
            elif kl == "id":
                self.ids.add(v.strip())


def _parse_top_level_css_rules(css_text: str) -> list[tuple[str, str]]:
    """Parse top-level CSS selector -> declaration blocks (skipping @keyframes/@font-face/@media)."""
    css = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    rules: list[tuple[str, str]] = []
    i = 0
    n = len(css)
    while i < n:
        # Skip whitespace
        while i < n and css[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        brace = css.find("{", i)
        if brace == -1:
            break
        header = css[start:brace].strip()
        # Find matching closing brace
        depth = 0
        j = brace
        while j < n:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = css[brace + 1 : j].strip()
        i = j + 1
        if not header or not body:
            continue
        if header.startswith("@"):
            # Skip media/keyframes/font-face/import to keep output compact & deterministic
            continue
        rules.append((header, body))
    return rules


def _selector_matches(sel: str, tags: set[str], classes: set[str], ids: set[str]) -> bool:
    s = sel.strip()
    if not s:
        return False
    if s in (":root", "html", "body", "*"):
        return True
    # Reject selectors referencing unknown classes or IDs
    sel_classes = re.findall(r"\.([a-zA-Z_-][a-zA-Z0-9_-]*)", s)
    if sel_classes and not all(c in classes for c in sel_classes):
        return False
    sel_ids = re.findall(r"#([a-zA-Z_-][a-zA-Z0-9_-]*)", s)
    if sel_ids and not all(i_name in ids for i_name in sel_ids):
        return False
    # Check element tags referenced in selector (outside :pseudo, [attr], .class, #id)
    cleaned = re.sub(r"\[[^\]]*\]", "", s)
    cleaned = re.sub(r":[a-zA-Z0-9_-]+(\([^)]*\))?", "", cleaned)
    cleaned = re.sub(r"[.#][a-zA-Z0-9_-]+", "", cleaned)
    elem_tokens = re.findall(r"\b([a-z][a-z0-9]*)\b", cleaned.lower())
    if elem_tokens and not all(t in tags for t in elem_tokens):
        return False
    return bool(sel_classes or sel_ids or elem_tokens)


def treeshake_oss_css(css_text: str, fragment_html: str, max_chars: int = 3800) -> str:
    """Extract only the real OSS CSS rules (and referenced :root variables) that apply to fragment_html."""
    col = _TagClassCollector()
    col.feed(fragment_html)
    col.close()

    rules = _parse_top_level_css_rules(css_text)
    root_vars: dict[str, str] = {}
    matched_rules: list[tuple[str, str]] = []

    for header, body in rules:
        # Remove external url(...) references inside CSS
        body_clean = re.sub(r"url\([^)]*\)", "none", body)
        sels = [x.strip() for x in header.split(",") if x.strip()]
        if any(s in (":root", "html") for s in sels):
            for vm in re.finditer(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);", body_clean):
                root_vars[vm.group(1)] = vm.group(2).strip()
        kept_sels = [s for s in sels if _selector_matches(s, col.tags, col.classes, col.ids) and s != ":root"]
        if kept_sels:
            # Strip unused custom property definitions inside matched blocks to stay concise
            decls = [d.strip() for d in body_clean.split(";") if d.strip()]
            # Keep standard declarations + custom props referenced later
            if decls:
                matched_rules.append((", ".join(kept_sels), "; ".join(decls) + ";"))

    # Find CSS custom properties actually referenced via var(--foo)
    used_vars: set[str] = set()
    queue = set()
    for _, body in matched_rules:
        for m in re.finditer(r"var\((--[a-zA-Z0-9_-]+)", body):
            queue.add(m.group(1))
    while queue:
        v = queue.pop()
        if v in used_vars:
            continue
        used_vars.add(v)
        val = root_vars.get(v, "")
        for m in re.finditer(r"var\((--[a-zA-Z0-9_-]+)", val):
            if m.group(1) not in used_vars:
                queue.add(m.group(1))

    out_lines: list[str] = []
    if used_vars:
        var_decls = [f"  {k}: {root_vars[k]};" for k in sorted(used_vars) if k in root_vars]
        if var_decls:
            out_lines.append(":root {\n" + "\n".join(var_decls) + "\n}")

    total_len = sum(len(x) for x in out_lines)
    for sel, body in matched_rules:
        block = f"{sel} {{\n  {body}\n}}"
        if total_len + len(block) > max_chars:
            continue
        out_lines.append(block)
        total_len += len(block) + 1

    return "\n".join(out_lines)


def build_self_contained_html(
    body_fragment: str,
    oss_css: str,
    *,
    title: str = "Component",
    wrapper_bg: str = "#ffffff",
    wrapper_pad: str = "16px",
) -> str:
    """Wrap a real OSS HTML component + tree-shaken real OSS CSS into a crisp standalone HTML5 doc."""
    base_reset = (
        "*, *::before, *::after { box-sizing: border-box; }\n"
        f"body {{ margin: 0; padding: {wrapper_pad}; background: {wrapper_bg}; "
        "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; "
        "color: #1f2937; line-height: 1.5; }"
    )
    css_combined = base_reset + ("\n" + oss_css if oss_css.strip() else "")
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        f"  <title>{title}</title>\n"
        "  <style>\n"
        f"{css_combined}\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"{body_fragment}\n"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------
# Real OSS HTML section splitter
# ---------------------------------------------------------------------------

def _extract_balanced_blocks(html: str, tags: tuple[str, ...]) -> list[tuple[str, str]]:
    """Extract balanced top-level blocks matching any tag in `tags`."""
    results: list[tuple[str, str]] = []
    pattern = re.compile(r"<(/?)(" + "|".join(tags) + r")\b[^>]*>", flags=re.I)
    pos = 0
    while True:
        m = pattern.search(html, pos)
        if not m:
            break
        if m.group(1) == "/":
            pos = m.end()
            continue
        tag = m.group(2).lower()
        start = m.start()
        depth = 1
        cur = m.end()
        inner_pat = re.compile(rf"<(/?){tag}\b[^>]*>", flags=re.I)
        end_idx = None
        while depth > 0:
            im = inner_pat.search(html, cur)
            if not im:
                break
            if im.group(1) == "/":
                depth -= 1
            elif not im.group(0).endswith("/>"):
                depth += 1
            cur = im.end()
            if depth == 0:
                end_idx = cur
        if end_idx is not None:
            block = html[start:end_idx]
            results.append((tag, block))
            pos = end_idx
        else:
            pos = m.end()
    return results


def _slice_body(html: str) -> str:
    m = re.search(r"<body\b[^>]*>(.*)</body>", html, flags=re.S | re.I)
    return m.group(1) if m else html


def _extract_fragments_from_page(
    html_text: str,
    *,
    tags: tuple[str, ...] = ("section", "article", "header", "nav", "form", "table", "footer", "aside", "blockquote"),
    min_len: int = 160,
    max_len: int = 2400,
    max_count: int = 16,
) -> list[tuple[str, str]]:
    body = sanitize_offline_html_fragment(_slice_body(html_text))
    blocks = _extract_balanced_blocks(body, tags)
    out: list[tuple[str, str]] = []
    seen_hash: set[str] = set()
    for tag, blk in blocks:
        blk = blk.strip()
        if not (min_len <= len(blk) <= max_len):
            continue
        vtxt = lib.extract_visible_text(blk)
        if len(vtxt) < 18:
            continue
        h = lib.sha256_text(vtxt)
        if h in seen_hash:
            continue
        seen_hash.add(h)
        out.append((tag, blk))
        if len(out) >= max_count:
            break
    return out


# ---------------------------------------------------------------------------
# Harvest real OSS HTML+CSS components across Train (4 repos) & Eval (3 repos)
# ---------------------------------------------------------------------------

def _harvest_bulma(split: str) -> list[dict[str, Any]]:
    repo = "jgthms/bulma"
    repo_dir, commit = lib.ensure_oss_repo(repo)
    css_path = repo_dir / "css" / "versions" / "bulma-no-dark-mode.css"
    if not css_path.is_file():
        css_path = repo_dir / "css" / "bulma.css"
    full_css = css_path.read_text(encoding="utf-8", errors="ignore")

    candidate_files = [
        "docs/_includes/library/components/menu.html",
        "docs/_includes/library/components/card.html",
        "docs/_includes/library/components/breadcrumb.html",
        "docs/_includes/library/components/pagination.html",
        "docs/_includes/library/components/navbar.html",
        "docs/_includes/library/elements/box.html",
        "docs/_includes/library/elements/button.html",
        "docs/_includes/library/elements/title.html",
        "docs/_includes/library/elements/block.html",
        "docs/_includes/library/elements/tag.html",
        "docs/_includes/library/form/general.html",
        "docs/_includes/library/grid/columns.html",
        "docs/_includes/library/layout/footer.html",
        "docs/_includes/library/layout/level.html",
        "docs/_includes/library/layout/section.html",
        "docs/_includes/docs/examples/navbar-basic.html",
        "docs/cyp/elements/progress.html",
        "docs/cyp/form/checkbox-radio.html",
    ]
    comps: list[dict[str, Any]] = []
    for rel in candidate_files:
        fp = repo_dir / rel
        if not fp.is_file():
            continue
        frag = sanitize_offline_html_fragment(fp.read_text(encoding="utf-8", errors="ignore"))
        if len(frag) > 2600:
            # Take first balanced child div/nav/section/article/form
            sub = _extract_balanced_blocks(frag, ("div", "nav", "section", "article", "form", "footer"))
            sub = [(t, b) for t, b in sub if 180 <= len(b) <= 2200 and len(lib.extract_visible_text(b)) >= 15]
            if not sub:
                continue
            frag = sub[0][1]
        vtxt = lib.extract_visible_text(frag)
        if len(vtxt) < 15:
            continue
        shaken = treeshake_oss_css(full_css, frag, max_chars=3400)
        slug = re.sub(r"[^a-z0-9]+", "_", f"bulma_{Path(rel).stem}").strip("_")
        full_html = build_self_contained_html(frag, shaken, title=f"Bulma {Path(rel).stem}")
        comps.append(
            {
                "comp_id": slug,
                "split": split,
                "repo": repo,
                "license": "MIT",
                "commit": commit,
                "oss_file": rel,
                "css_file": css_path.relative_to(repo_dir).as_posix(),
                "body_html": frag,
                "css": shaken,
                "full_html": full_html,
                "visible_text": vtxt,
            }
        )
    return comps


def _harvest_pure(split: str) -> list[dict[str, Any]]:
    repo = "pure-css/pure"
    repo_dir, commit = lib.ensure_oss_repo(repo)
    base_css_parts = []
    for css_rel in [
        "src/base/css/base.css",
        "src/buttons/css/buttons-core.css",
        "src/buttons/css/buttons.css",
        "src/forms/css/forms.css",
        "src/grids/css/grids-core.css",
        "src/menus/css/menus-core.css",
        "src/menus/css/menus-horizontal.css",
        "src/menus/css/menus-skin.css",
        "src/tables/css/tables.css",
    ]:
        cp = repo_dir / css_rel
        if cp.is_file():
            base_css_parts.append(cp.read_text(encoding="utf-8", errors="ignore"))
    base_css = "\n".join(base_css_parts)

    sources = [
        ("site/static/layouts/pricing/index.html", "site/static/layouts/pricing/styles.css", ("div",)),
        ("site/static/layouts/blog/index.html", "site/static/layouts/blog/styles.css", ("section", "div")),
        ("site/static/layouts/email/index.html", "site/static/layouts/email/styles.css", ("div",)),
        ("site/static/layouts/marketing/index.html", "site/static/layouts/marketing/styles.css", ("div",)),
        ("src/tables/tests/manual/tables.html", None, ("table",)),
        ("src/forms/tests/manual/forms.html", None, ("form",)),
        ("src/menus/tests/manual/menus.html", None, ("div",)),
    ]
    comps: list[dict[str, Any]] = []
    for html_rel, extra_css_rel, tags in sources:
        fp = repo_dir / html_rel
        if not fp.is_file():
            continue
        extra_css = (repo_dir / extra_css_rel).read_text(encoding="utf-8", errors="ignore") if extra_css_rel and (repo_dir / extra_css_rel).is_file() else ""
        comb_css = base_css + "\n" + extra_css
        frags = _extract_fragments_from_page(
            fp.read_text(encoding="utf-8", errors="ignore"),
            tags=tags,
            min_len=160,
            max_len=2100,
            max_count=3,
        )
        for idx, (tag, frag) in enumerate(frags):
            shaken = treeshake_oss_css(comb_css, frag, max_chars=3200)
            stem = Path(html_rel).parent.name + "_" + Path(html_rel).stem
            slug = re.sub(r"[^a-z0-9]+", "_", f"pure_{stem}_{tag}_{idx}").strip("_")
            full_html = build_self_contained_html(frag, shaken, title=f"PureCSS {stem}")
            comps.append(
                {
                    "comp_id": slug,
                    "split": split,
                    "repo": repo,
                    "license": "BSD-3-Clause",
                    "commit": commit,
                    "oss_file": html_rel,
                    "css_file": extra_css_rel or "src/base/css/base.css",
                    "body_html": frag,
                    "css": shaken,
                    "full_html": full_html,
                    "visible_text": lib.extract_visible_text(frag),
                }
            )
    return comps


def _harvest_single_page_framework(
    *,
    split: str,
    repo: str,
    lic: str,
    html_rel: str,
    css_rels: list[str],
    prefix: str,
    max_frags: int = 12,
    tags: tuple[str, ...] = ("section", "article", "header", "nav", "form", "table", "footer", "blockquote", "div"),
) -> list[dict[str, Any]]:
    repo_dir, commit = lib.ensure_oss_repo(repo)
    fp = repo_dir / html_rel
    if not fp.is_file():
        return []
    html_text = fp.read_text(encoding="utf-8", errors="ignore")
    frags = _extract_fragments_from_page(html_text, tags=tags, min_len=160, max_len=2200, max_count=max_frags)
    comps: list[dict[str, Any]] = []
    for idx, (tag, frag) in enumerate(frags):
        css_rel = css_rels[idx % len(css_rels)]
        cp = repo_dir / css_rel
        css_text = cp.read_text(encoding="utf-8", errors="ignore") if cp.is_file() else ""
        # Detect dark theme background cleanly
        bg = "#1e2028" if any(k in css_rel.lower() for k in ("dark", "vader")) else "#ffffff"
        shaken = treeshake_oss_css(css_text, frag, max_chars=3200)
        slug = re.sub(r"[^a-z0-9]+", "_", f"{prefix}_{tag}_{idx}").strip("_")
        full_html = build_self_contained_html(frag, shaken, title=f"{prefix} {tag} {idx}", wrapper_bg=bg)
        comps.append(
            {
                "comp_id": slug,
                "split": split,
                "repo": repo,
                "license": lic,
                "commit": commit,
                "oss_file": html_rel,
                "css_file": css_rel,
                "body_html": frag,
                "css": shaken,
                "full_html": full_html,
                "visible_text": lib.extract_visible_text(frag),
            }
        )
    return comps


def _harvest_chota(split: str) -> list[dict[str, Any]]:
    repo = "jenil/chota"
    repo_dir, commit = lib.ensure_oss_repo(repo)
    css_path = repo_dir / "dist" / "chota.css"
    full_css = css_path.read_text(encoding="utf-8", errors="ignore")
    comps: list[dict[str, Any]] = []

    # First grab real component sections from test/components.html and test/index.html
    for rel, max_n in [("test/components.html", 8), ("test/index.html", 8)]:
        fp = repo_dir / rel
        if not fp.is_file():
            continue
        frags = _extract_fragments_from_page(
            fp.read_text(encoding="utf-8", errors="ignore"),
            tags=("section", "article", "header", "nav", "form", "table", "footer", "fieldset"),
            min_len=160,
            max_len=2100,
            max_count=max_n,
        )
        for idx, (tag, frag) in enumerate(frags):
            shaken = treeshake_oss_css(full_css, frag, max_chars=3200)
            slug = re.sub(r"[^a-z0-9]+", "_", f"chota_{Path(rel).stem}_{tag}_{idx}").strip("_")
            full_html = build_self_contained_html(frag, shaken, title=f"Chota {tag} {idx}")
            comps.append(
                {
                    "comp_id": slug,
                    "split": split,
                    "repo": repo,
                    "license": "MIT",
                    "commit": commit,
                    "oss_file": rel,
                    "css_file": "dist/chota.css",
                    "body_html": frag,
                    "css": shaken,
                    "full_html": full_html,
                    "visible_text": lib.extract_visible_text(frag),
                }
            )
    return comps


def harvest_oss_html_components() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest real OSS HTML+CSS components with strict train/eval repo disjointness."""
    train_comps: list[dict[str, Any]] = []
    train_comps.extend(_harvest_bulma("train"))
    train_comps.extend(_harvest_pure("train"))
    train_comps.extend(
        _harvest_single_page_framework(
            split="train",
            repo="oxalorg/sakura",
            lic="MIT",
            html_rel="test.html",
            css_rels=["css/sakura.css", "css/sakura-earthly.css", "css/sakura-ink.css"],
            prefix="sakura",
            max_frags=12,
            tags=("section", "article", "header", "nav", "form", "table", "footer", "blockquote", "fieldset"),
        )
    )
    train_comps.extend(
        _harvest_single_page_framework(
            split="train",
            repo="andybrewer/mvp",
            lic="MIT",
            html_rel="mvp.html",
            css_rels=["mvp.css"],
            prefix="mvp",
            max_frags=10,
            tags=("header", "section", "article", "form", "table", "footer", "aside"),
        )
    )

    eval_comps: list[dict[str, Any]] = []
    eval_comps.extend(
        _harvest_single_page_framework(
            split="eval",
            repo="kognise/water.css",
            lic="MIT",
            html_rel="docs/index.html",
            css_rels=["dist/light.css"],
            prefix="water",
            max_frags=10,
            tags=("section", "article", "header", "nav", "form", "table", "footer", "blockquote", "div"),
        )
    )
    eval_comps.extend(_harvest_chota("eval"))
    eval_comps.extend(
        _harvest_single_page_framework(
            split="eval",
            repo="kevquirk/simple.css",
            lic="MIT",
            html_rel="index.html",
            css_rels=["simple.css"],
            prefix="simplecss",
            max_frags=10,
            tags=("section", "article", "header", "nav", "form", "table", "footer", "blockquote", "figure"),
        )
    )

    # Deduplicate by comp_id
    def _dedup(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out = []
        for it in items:
            if it["comp_id"] not in seen:
                seen.add(it["comp_id"])
                out.append(it)
        return out

    return _dedup(train_comps), _dedup(eval_comps)


# ---------------------------------------------------------------------------
# Track 2A: image -> HTML/CSS
# ---------------------------------------------------------------------------

def _render_img2html_row(comp: dict[str, Any]) -> dict[str, Any] | None:
    split = comp["split"]
    out_png = lib.assets_dir_for(split, "html") / f"{comp['comp_id']}.png"
    try:
        lib.render_html_to_png(comp["full_html"], out_png, width=512, height=384)
        arr = lib.load_rgb_float(out_png)
        # Ensure render is visually non-trivial (not a blank monochrome canvas)
        std = float(np.std(arr))
        if std < 0.015:
            return None
    except Exception as exc:
        print(f"[warn] html render failed {comp['comp_id']}: {exc}", file=sys.stderr)
        return None

    rel_png = lib.repo_rel(out_png)
    user_text = (
        "Reconstruct the self-contained HTML5 document (including inline `<style>` CSS) "
        "that produces this 512x384 web component screenshot. Preserve the layout, colors, typography, "
        "and all visible text accurately."
    )
    verifier = {
        "kind": "html_render_and_text",
        "ref_png": rel_png,
        "width": 512,
        "height": 384,
        "ref_visible_text": comp["visible_text"],
        "min_ssim": 0.85,
        "min_text_f1": 0.92,
    }
    return lib.make_multimodal_row(
        row_id=f"w23_img2html_{split}_{comp['comp_id']}",
        split=split,
        family="html-vision",
        track="image-to-html",
        task_type="screenshot_to_html",
        oss_repo=comp["repo"],
        oss_license=comp["license"],
        oss_file=comp["oss_file"],
        oss_commit=comp["commit"],
        image_paths=[rel_png],
        system_prompt=SYSTEM_PROMPT_IMG2HTML,
        user_text=user_text,
        assistant_output=comp["full_html"],
        verifier=verifier,
        extra_meta={"css_file": comp["css_file"], "comp_id": comp["comp_id"]},
    )


def _balanced_take(rows: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    """Round-robin across oss_repo so every repo contributes fairly."""
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r is not None:
            by_repo.setdefault(r["oss_repo"], []).append(r)
    repos = sorted(by_repo.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < target:
        added = False
        for rp in repos:
            lst = by_repo[rp]
            if idx < len(lst):
                out.append(lst[idx])
                added = True
                if len(out) >= target:
                    break
        if not added:
            break
        idx += 1
    return out


def build_image_to_html(
    max_workers: int = 8,
    train_target: int = 36,
    eval_target: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_comps, eval_comps = harvest_oss_html_components()
    raw_train = lib.run_parallel(_render_img2html_row, train_comps, max_workers=max_workers)
    raw_eval = lib.run_parallel(_render_img2html_row, eval_comps, max_workers=max_workers)
    train_rows = _balanced_take(raw_train, train_target)
    eval_rows = _balanced_take(raw_eval, eval_target)
    train_rows = lib.self_verify_rows(train_rows, max_workers=max_workers)
    eval_rows = lib.self_verify_rows(eval_rows, max_workers=max_workers)
    return train_rows, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 23 Part 2A: image -> HTML/CSS.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train_rows, eval_rows = build_image_to_html(max_workers=args.workers)
    lib.save_jsonl(lib.TRAIN_OUT_DIR / "part2a_image_to_html.jsonl", train_rows)
    lib.save_jsonl(lib.EVAL_OUT_DIR / "part2a_image_to_html.jsonl", eval_rows)
    t_pass = sum(1 for r in train_rows if r["verifier"]["self_check_passed"])
    e_pass = sum(1 for r in eval_rows if r["verifier"]["self_check_passed"])
    print(f"[part2a image-to-html] train={len(train_rows)} (self_check={t_pass}/{len(train_rows)}), eval={len(eval_rows)} (self_check={e_pass}/{len(eval_rows)})")


if __name__ == "__main__":
    main()
