#!/usr/bin/env python3
"""Track C specs for Wave 39: Real-OSS Web DOM Security (XSS/Sanitize/URL),
WCAG Accessibility & Stateful JS UI Repair.

56 train + 12 eval = 68 rows across 17 strictly disjoint permissive OSS repos,
all verified LIVE via Node.js v22 (`node`):
  - C1 Web DOM Security (XSS / HTML Sanitization / URL / Markdown): 20 train / 4 eval
  - C2 WCAG Accessibility (Contrast, ARIA roles/states, keyboard nav, focus): 18 train / 4 eval
  - C3 Stateful JS UI / DOM Widgets & Virtual DOM: 18 train / 4 eval

Half `wave39_native_bugfix` (28 train + 6 eval = 34 rows) and half `wave39_exec_json`
(28 train + 6 eval = 34 rows).
"""

from __future__ import annotations

import json
from typing import Any

from wave39_boundary_trace_formal_web import (
    TRACK_WEB,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _run_safely(
    tasks: list[tuple[str, str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for task_id, split, fn in tasks:
        try:
            row = fn()
            if split == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})
    return train_rows, eval_rows, errors


# Shared lightweight deterministic DOM harness for running verbatim browser ARIA/UI widgets in Node.js
_MINI_DOM_JS = r"""class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  _sync() { this.el._attrs.set('class', [...this._set].join(' ')); }
  _load(val) { this._set = new Set(String(val || '').trim().split(/\s+/).filter(Boolean)); }
  add(...cs) { for (const c of cs) if (c) this._set.add(c); this._sync(); }
  remove(...cs) { for (const c of cs) this._set.delete(c); this._sync(); }
  contains(c) { return this._set.has(c); }
  toggle(c, force) {
    const on = force === undefined ? !this._set.has(c) : Boolean(force);
    if (on) this._set.add(c); else this._set.delete(c);
    this._sync();
    return on;
  }
}

class MiniEl {
  constructor(tag, doc) {
    this.nodeType = 1;
    this.tagName = String(tag).toUpperCase();
    this.nodeName = this.tagName;
    this.ownerDocument = doc;
    this._attrs = new Map();
    this.classList = new ClassList(this);
    this.childNodes = [];
    this.parentNode = null;
    this._listeners = {};
    this._text = '';
    this.style = {};
    this.dataset = {};
    this.tabIndex = 0;
  }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  get id() { return this._attrs.get('id') || ''; }
  set id(v) { this.setAttribute('id', String(v)); }
  get className() { return this._attrs.get('class') || ''; }
  set className(v) { this.setAttribute('class', String(v)); }
  get hidden() { return this._attrs.has('hidden'); }
  set hidden(v) { if (v) this._attrs.set('hidden', ''); else this._attrs.delete('hidden'); }
  get disabled() { return this._attrs.has('disabled'); }
  set disabled(v) { if (v) this._attrs.set('disabled', ''); else this._attrs.delete('disabled'); }
  get textContent() { return this._text || this.childNodes.map(c => c.textContent || '').join(''); }
  set textContent(v) { this._text = String(v); }
  get innerHTML() { return this._text; }
  set innerHTML(v) { this._text = String(v); }
  get nextElementSibling() {
    if (!this.parentNode) return null;
    const ch = this.parentNode.children;
    const i = ch.indexOf(this);
    return i >= 0 && i + 1 < ch.length ? ch[i + 1] : null;
  }
  get previousElementSibling() {
    if (!this.parentNode) return null;
    const ch = this.parentNode.children;
    const i = ch.indexOf(this);
    return i > 0 ? ch[i - 1] : null;
  }
  setAttribute(k, v) {
    const key = String(k).toLowerCase();
    const val = String(v);
    this._attrs.set(key, val);
    if (key === 'class') this.classList._load(val);
    if (key === 'tabindex') this.tabIndex = parseInt(val, 10);
    if (key.startsWith('data-')) {
      const camel = key.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = val;
    }
  }
  getAttribute(k) { const key = String(k).toLowerCase(); return this._attrs.has(key) ? this._attrs.get(key) : null; }
  hasAttribute(k) { return this._attrs.has(String(k).toLowerCase()); }
  removeAttribute(k) {
    const key = String(k).toLowerCase();
    this._attrs.delete(key);
    if (key === 'class') this.classList._load('');
  }
  appendChild(ch) {
    if (ch.parentNode) ch.parentNode.removeChild(ch);
    ch.parentNode = this;
    this.childNodes.push(ch);
    return ch;
  }
  insertBefore(ch, ref) {
    if (ch.parentNode) ch.parentNode.removeChild(ch);
    ch.parentNode = this;
    const idx = ref ? this.childNodes.indexOf(ref) : -1;
    if (idx >= 0) this.childNodes.splice(idx, 0, ch); else this.childNodes.push(ch);
    return ch;
  }
  removeChild(ch) {
    const i = this.childNodes.indexOf(ch);
    if (i >= 0) { this.childNodes.splice(i, 1); ch.parentNode = null; }
    return ch;
  }
  replaceChild(nw, old) {
    const i = this.childNodes.indexOf(old);
    if (i >= 0) {
      if (nw.parentNode) nw.parentNode.removeChild(nw);
      old.parentNode = null;
      nw.parentNode = this;
      this.childNodes[i] = nw;
    }
    return old;
  }
  contains(other) {
    let cur = other;
    while (cur) { if (cur === this) return true; cur = cur.parentNode; }
    return false;
  }
  focus() { this.ownerDocument.activeElement = this; }
  scrollIntoView() {}
  addEventListener(t, fn) { (this._listeners[t] = this._listeners[t] || []).push(fn); }
  removeEventListener(t, fn) {
    const arr = this._listeners[t];
    if (!arr) return;
    const i = arr.indexOf(fn);
    if (i >= 0) arr.splice(i, 1);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    ev.preventDefault = ev.preventDefault || (() => { ev.defaultPrevented = true; });
    ev.stopPropagation = ev.stopPropagation || (() => { ev._stopped = true; });
    for (const fn of [...(this._listeners[ev.type] || [])]) fn.call(this, ev);
    if (ev.bubbles && !ev._stopped && this.parentNode && this.parentNode.dispatchEvent) {
      this.parentNode.dispatchEvent(ev);
    }
    return !ev.defaultPrevented;
  }
  click() { this.dispatchEvent({ type: 'click', bubbles: true }); }
  matches(sel) {
    return sel.split(',').some(part => _matchSimple(this, part.trim()));
  }
  closest(sel) {
    let cur = this;
    while (cur && cur.nodeType === 1) { if (cur.matches(sel)) return cur; cur = cur.parentNode; }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (n) => {
      for (const ch of n.children) {
        if (ch.matches(sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function _matchSimple(el, s) {
  if (!s) return false;
  if (s === '*') return true;
  if (s.includes(':not([disabled])')) {
    if (el.disabled || el.hasAttribute('disabled')) return false;
    const rest = s.replace(':not([disabled])', '').trim();
    return rest ? _matchSimple(el, rest) : true;
  }
  if (s.startsWith('#')) return el.id === s.slice(1);
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  if (s.startsWith('[')) {
    const m = s.match(/^\[([^=\]^$*]+)(?:(\^?=)"?([^"\]]*)"?)?\]$/);
    if (!m) return false;
    const [, attr, op, val] = m;
    if (!op) return el.hasAttribute(attr);
    const got = el.getAttribute(attr);
    if (got === null) return false;
    return op === '^=' ? got.startsWith(val) : got === val;
  }
  if (s.includes('[')) {
    const idx = s.indexOf('[');
    return _matchSimple(el, s.slice(0, idx)) && _matchSimple(el, s.slice(idx));
  }
  return el.tagName === s.toUpperCase();
}

function createMiniDOM() {
  const doc = {
    nodeType: 9,
    readyState: 'complete',
    activeElement: null,
    _listeners: {},
    createElement(tag) { return new MiniEl(tag, doc); },
    createTextNode(txt) { return { nodeType: 3, textContent: String(txt), nodeValue: String(txt), parentNode: null }; },
    addEventListener(t, fn) { (doc._listeners[t] = doc._listeners[t] || []).push(fn); },
    removeEventListener(t, fn) {
      const a = doc._listeners[t];
      if (a) { const i = a.indexOf(fn); if (i >= 0) a.splice(i, 1); }
    },
    dispatchEvent(ev) {
      for (const fn of [...(doc._listeners[ev.type] || [])]) fn.call(doc, ev);
    },
    getElementById(id) { return doc.body.querySelector('#' + id); },
    querySelector(sel) { return doc.body.querySelector(sel); },
    querySelectorAll(sel) { return doc.body.querySelectorAll(sel); },
  };
  doc.body = new MiniEl('body', doc);
  const win = {
    document: doc,
    location: { href: 'https://example.test/', hash: '' },
    history: { state: null, replaceState(_s, _t, u) { win.location.href = String(u); } },
    addEventListener() {},
    removeEventListener() {},
    matchMedia() { return { matches: true, addEventListener() {}, removeEventListener() {} }; },
    CustomEvent: class CustomEvent {
      constructor(type, init) { this.type = type; this.bubbles = Boolean(init && init.bubbles); this.detail = init && init.detail; }
    },
  };
  return { window: win, document: doc };
}
module.exports = { createMiniDOM };
"""


# ---------------------------------------------------------------------------
# Subtrack C1: Web DOM Security (XSS / Sanitize / URL / Markdown)
# 20 train (10 bugfix + 10 exec) / 4 eval (2 bugfix + 2 exec)
# ---------------------------------------------------------------------------

def _c1_xss_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: leizongmin/js-xss (3 bugfix + 3 exec) ----
    repo_jsxss = "leizongmin/js-xss"
    parser_js = read_repo_file("C_xss", repo_jsxss, "lib/parser.js")
    util_js = read_repo_file("C_xss", repo_jsxss, "lib/util.js")

    jsxss_exec_drivers = [
        (
            "w39_c_xss_jsxss_exec_01",
            "jsxss_tag_whitelist_filter",
            """const { parseTag } = require('./parser.js');
const esc = s => s.replace(/</g, '&lt;').replace(/>/g, '&gt;');
const allow = new Set(['b', 'a', 'p']);
const html = '<p>Hello <script>alert(1)</script><b>world</b><img src=x onerror=alert(2)></p>';
const seen = [];
const out = parseTag(html, (_sp, _p, tag, raw, closing) => {
  seen.push({ tag, closing });
  return allow.has(tag) ? raw : esc(raw);
}, esc);
console.log(JSON.stringify({ seen, sanitized: out }));
""",
        ),
        (
            "w39_c_xss_jsxss_exec_02",
            "jsxss_attr_event_and_scheme_filter",
            """const { parseAttr } = require('./parser.js');
const rawAttrs = ' href="javascript:alert(1)" title="Click & Go" onclick=evil() data-id=42 ';
const kept = [];
const dropped = [];
const clean = parseAttr(rawAttrs, (name, value) => {
  if (name.startsWith('on') || /^javascript:/i.test(value.trim())) {
    dropped.push(name);
    return '';
  }
  kept.push([name, value]);
  return `${name}="${value}"`;
});
console.log(JSON.stringify({ kept, dropped, clean }));
""",
        ),
        (
            "w39_c_xss_jsxss_exec_03",
            "jsxss_unclosed_and_comments",
            """const { parseTag, parseAttr } = require('./parser.js');
const esc = s => s.replace(/</g, '&lt;').replace(/>/g, '&gt;');
const html = '<!-- cmt --><a href="https://ok.test" onmouseover="x()">Link</a><svg/onload=alert(1)>';
const tags = [];
const out = parseTag(html, (_sp, _p, tag, raw, closing) => {
  tags.push(tag);
  if (tag === 'a') {
    if (closing) return '</a>';
    const inner = raw.slice(2, -1);
    const safeAttrs = parseAttr(inner, (k, v) => k === 'href' ? `href="${v}"` : '');
    return safeAttrs ? `<a ${safeAttrs}>` : '<a>';
  }
  return '';
}, esc);
console.log(JSON.stringify({ tags, out }));
""",
        ),
    ]
    for tid, sub, drv in jsxss_exec_drivers:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_jsxss,
                oss_files=["lib/parser.js", "lib/util.js"],
                workspace_files={"parser.js": parser_js, "util.js": util_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    jsxss_bfs = [
        (
            "w39_c_xss_jsxss_bf_01",
            "  tagName = _.trim(tagName).toLowerCase();",
            "  tagName = _.trim(tagName);",
            """const assert = require('assert');
const { parseTag } = require('./parser.js');
const tags = [];
parseTag('<SCRIPT>alert(1)</SCRIPT><ImG src=x>', (_sp, _p, tag) => { tags.push(tag); return ''; }, s => s);
assert.deepStrictEqual(tags, ['script', 'script', 'img']);
console.log('WAVE39_PASS');
""",
            "jsxss_uppercase_tag_bypass",
        ),
        (
            "w39_c_xss_jsxss_bf_02",
            '  if (tagName.slice(0, 1) === "/") tagName = tagName.slice(1);',
            '  if (tagName.slice(0, 1) === "!") tagName = tagName.slice(1);',
            """const assert = require('assert');
const { parseTag } = require('./parser.js');
const tags = [];
parseTag('<div>hi</div>', (_sp, _p, tag, _h, closing) => { tags.push([tag, closing]); return ''; }, s => s);
assert.deepStrictEqual(tags, [['div', false], ['div', true]]);
console.log('WAVE39_PASS');
""",
            "jsxss_closing_tag_name_bug",
        ),
        (
            "w39_c_xss_jsxss_bf_03",
            '    name = _.trim(name);\n    name = name.replace(REGEXP_ILLEGAL_ATTR_NAME, "").toLowerCase();',
            '    name = _.trim(name);\n    name = name.replace(REGEXP_ILLEGAL_ATTR_NAME, "");',
            """const assert = require('assert');
const { parseAttr } = require('./parser.js');
const attrs = [];
parseAttr(' ONCLICK="alert(1)" HREF="https://a.test"', (k, v) => { attrs.push([k, v]); return ''; });
assert.deepStrictEqual(attrs, [['onclick', 'alert(1)'], ['href', 'https://a.test']]);
console.log('WAVE39_PASS');
""",
            "jsxss_uppercase_attr_bypass",
        ),
    ]
    for tid, old, new, drv, sub in jsxss_bfs:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_jsxss,
                oss_files=["lib/parser.js", "lib/util.js"],
                clean_workspace_files={"parser.js": parser_js, "util.js": util_js, "test.js": drv},
                bug_file="parser.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 2: component/escape-html (3 bugfix + 3 exec) ----
    repo_eh = "component/escape-html"
    eh_js = read_repo_file("C_xss", repo_eh, "index.js")
    eh_execs = [
        (
            "w39_c_xss_escheml_exec_01",
            "escape_html_script_vectors",
            ['<script>alert("xss")</script>', "a & b < c > d", "'single' & \"double\""],
        ),
        (
            "w39_c_xss_escheml_exec_02",
            "escape_html_attr_breakout",
            ['" onmouseover="alert(1)', "x' onfocus='evil()", "safe-text-123"],
        ),
        (
            "w39_c_xss_escheml_exec_03",
            "escape_html_double_entities",
            ["&lt;img src=x&gt;", "<<&&>>", "price < $5 & tax > 0"],
        ),
    ]
    for tid, sub, inputs in eh_execs:
        def _make(tid=tid, sub=sub, inputs=inputs):
            drv = f"""const escapeHtml = require('./escape_html.js');
const inputs = {json.dumps(inputs)};
const outputs = inputs.map(s => escapeHtml(s));
console.log(JSON.stringify({{ outputs, changed: outputs.filter((o, i) => o !== inputs[i]).length }}));
"""
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_eh,
                oss_files=["index.js"],
                workspace_files={"escape_html.js": eh_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description='JSON object `{"outputs": list[str], "changed": int}`.',
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    eh_bfs = [
        (
            "w39_c_xss_escheml_bf_01",
            "      case 39: // '\n        escape = '&#39;'\n        break",
            "      case 39: // '\n        escape = \"'\"\n        break",
            """const assert = require('assert');
const escapeHtml = require('./escape_html.js');
assert.strictEqual(escapeHtml("x' onmouseover='alert(1)"), "x&#39; onmouseover=&#39;alert(1)");
console.log('WAVE39_PASS');
""",
            "escape_html_single_quote_xss",
        ),
        (
            "w39_c_xss_escheml_bf_02",
            "      case 34: // \"\n        escape = '&quot;'\n        break",
            "      case 34: // \"\n        escape = '\"'\n        break",
            """const assert = require('assert');
const escapeHtml = require('./escape_html.js');
assert.strictEqual(escapeHtml('"><img src=x onerror=alert(1)>'), '&quot;&gt;&lt;img src=x onerror=alert(1)&gt;');
console.log('WAVE39_PASS');
""",
            "escape_html_double_quote_xss",
        ),
        (
            "w39_c_xss_escheml_bf_03",
            "  return lastIndex !== index\n    ? html + str.substring(lastIndex, index)\n    : html",
            "  return html",
            """const assert = require('assert');
const escapeHtml = require('./escape_html.js');
assert.strictEqual(escapeHtml('<b>hello'), '&lt;b&gt;hello');
assert.strictEqual(escapeHtml('a & b'), 'a &amp; b');
console.log('WAVE39_PASS');
""",
            "escape_html_trailing_slice_bug",
        ),
    ]
    for tid, old, new, drv, sub in eh_bfs:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_eh,
                oss_files=["index.js"],
                clean_workspace_files={"escape_html.js": eh_js, "test.js": drv},
                bug_file="escape_html.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 3: fazlulkarimweb/string-sanitizer (2 bugfix + 2 exec) ----
    repo_ss = "fazlulkarimweb/string-sanitizer"
    ss_js = read_repo_file("C_xss", repo_ss, "index.js")
    for tid, sub, drv in [
        (
            "w39_c_xss_strsan_exec_01",
            "string_sanitizer_modes",
            """const s = require('./string_sanitizer.js');
console.log(JSON.stringify({
  basic: s.sanitize('<script>user_42!</script>'),
  dash: s.sanitize.addDash('Hello <World> 2026!'),
  under: s.sanitize.addUnderscore('a/b c?d=1'),
  nums: s.sanitize.removeText('order-#9042-x'),
}));
""",
        ),
        (
            "w39_c_xss_strsan_exec_02",
            "string_sanitizer_keep_space_and_alpha",
            """const s = require('./string_sanitizer.js');
console.log(JSON.stringify({
  keepSpace: s.sanitize.keepSpace('Safe <img onerror=1> Title!'),
  fullstop: s.sanitize.addFullstop('v1 beta release!'),
  alphaOnly: s.sanitize.removeNumber('Room404_A!'),
}));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_ss,
                oss_files=["index.js"],
                workspace_files={"string_sanitizer.js": ss_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_xss_strsan_bf_01",
            "exports.sanitize = function (str) {\n  return str.replace(/[^a-zA-Z0-9]/g, '');\n};",
            "exports.sanitize = function (str) {\n  return str.replace(/[^a-zA-Z0-9<>]/g, '');\n};",
            """const assert = require('assert');
const s = require('./string_sanitizer.js');
assert.strictEqual(s.sanitize('<img src=x>abc123'), 'imgsrcxabc123');
assert.strictEqual(s.sanitize('<script>alert(1)</script>'), 'scriptalert1script');
console.log('WAVE39_PASS');
""",
            "string_sanitizer_angle_bracket_leak",
        ),
        (
            "w39_c_xss_strsan_bf_02",
            "exports.sanitize.addDash = function (str) {\n  var str2 = str.replace(/[`~!@#$%^&*()_|+\\-=?;:'\",.<>\\{\\}\\[\\]\\\\\\/]/gi, '');\n  return str2.replace(/ /g, '-');\n};",
            "exports.sanitize.addDash = function (str) {\n  var str2 = str.replace(/[`~!@#$%^&*()_|+\\-=?;:'\",.<>\\{\\}\\[\\]\\\\\\/]/gi, '');\n  return str2.replace(/ /, '-');\n};",
            """const assert = require('assert');
const s = require('./string_sanitizer.js');
assert.strictEqual(s.sanitize.addDash('one two three!'), 'one-two-three');
console.log('WAVE39_PASS');
""",
            "string_sanitizer_global_replace_bug",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_ss,
                oss_files=["index.js"],
                clean_workspace_files={"string_sanitizer.js": ss_js, "test.js": drv},
                bug_file="string_sanitizer.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 4: nzakas/cssurl (2 bugfix + 2 exec) ----
    repo_cu = "nzakas/cssurl"
    ut_js = read_repo_file("C_xss", repo_cu, "lib/url-translator.js")
    for tid, sub, drv in [
        (
            "w39_c_xss_cssurl_exec_01",
            "cssurl_relative_and_skip",
            """const URLTranslator = require('./url_translator.js');
const t = new URLTranslator();
console.log(JSON.stringify({
  rel1: t.translate('../img/logo.png', 'src/styles/app.css', 'dist/bundle.css'),
  abs: t.translate('/static/bg.svg', 'src/styles/app.css', 'dist/bundle.css'),
  https: t.translate('https://cdn.test/a.png', 'src/a.css', 'dist/b.css'),
  data: t.translate('data:image/png;base64,AAA', 'src/a.css', 'dist/b.css'),
}));
""",
        ),
        (
            "w39_c_xss_cssurl_exec_02",
            "cssurl_deep_nested_rewrite",
            """const URLTranslator = require('./url_translator.js');
const t = new URLTranslator();
console.log(JSON.stringify({
  up: t.translate('icon.png', 'a/b/c/style.css', 'a/out.css'),
  down: t.translate('icon.png', 'a/style.css', 'a/x/y/out.css'),
  sibling: t.translate('./font.woff2', 'css/main.css', 'css/min.css'),
}));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_cu,
                oss_files=["lib/url-translator.js"],
                workspace_files={"url_translator.js": ut_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_xss_cssurl_bf_01",
            "var SKIP_URLS = /^(?:data:|https?:\\/\\/|\\/)/;",
            "var SKIP_URLS = /^(?:https?:\\/\\/)/;",
            """const assert = require('assert');
const URLTranslator = require('./url_translator.js');
const t = new URLTranslator();
assert.strictEqual(t.translate('data:image/png;base64,abc', 'a/b.css', 'c/d.css'), 'data:image/png;base64,abc');
assert.strictEqual(t.translate('/assets/x.png', 'a/b.css', 'c/d.css'), '/assets/x.png');
console.log('WAVE39_PASS');
""",
            "cssurl_skip_data_and_root_bug",
        ),
        (
            "w39_c_xss_cssurl_bf_02",
            'if (!SKIP_URLS.test(url)) {',
            'if (SKIP_URLS.test(url)) {',
            """const assert = require('assert');
const URLTranslator = require('./url_translator.js');
const t = new URLTranslator();
assert.strictEqual(t.translate('img/a.png', 'src/css/main.css', 'dist/main.css'), '../src/css/img/a.png');
assert.strictEqual(t.translate('https://cdn.example/a.png', 'src/css/main.css', 'dist/main.css'), 'https://cdn.example/a.png');
console.log('WAVE39_PASS');
""",
            "cssurl_inverted_skip_condition",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_xss",
                oss_repo=repo_cu,
                oss_files=["lib/url-translator.js"],
                clean_workspace_files={"url_translator.js": ut_js, "test.js": drv},
                bug_file="url_translator.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Eval Repo 1: svbergerem/markdown-it-sanitizer (1 bugfix + 1 exec) ----
    repo_mds = "svbergerem/markdown-it-sanitizer"
    mds_js = read_repo_file("C_xss", repo_mds, "index.js")
    _md_mock = """function makeMd() {
  const rules = [];
  return {
    linkify: {
      match(s) {
        if (!s || /\\s/.test(s)) return null;
        return [{ index: 0, lastIndex: s.length, url: s }];
      },
    },
    utils: {
      escapeHtml(s) {
        return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
      },
    },
    core: { ruler: { after(_a, _n, fn) { rules.push(fn); } } },
    run(html) {
      const state = { tokens: [{ type: 'html_block', content: html, children: [] }] };
      for (const fn of rules) fn(state);
      return state.tokens[0].content;
    },
  };
}
"""
    def _mds_eval_exec():
        drv = _md_mock + """const plugin = require('./md_sanitizer.js');
const md = makeMd();
plugin(md, { removeUnknown: false, removeUnbalanced: false });
const c1 = md.run('<a href="javascript:alert(1)">bad</a>');
const c2 = md.run('<a href="https://safe.test" title="ok">good</a>');
const c3 = md.run('<script>alert(1)</script><b>bold</b>');
const c4 = md.run('<img src="https://img.test/a.png" alt="pic">');
console.log(JSON.stringify({ c1, c2, c3, c4 }));
"""
        return build_exec_row(
            task_id="w39_c_xss_eval_mdsan_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_xss",
            oss_repo=repo_mds,
            oss_files=["index.js"],
            workspace_files={"md_sanitizer.js": mds_js, "driver.js": drv},
            run_config={"entry": "driver.js"},
            schema_description='JSON object `{"c1": str, "c2": str, "c3": str, "c4": str}`.',
            subtopic="eval_markdown_xss_sanitizer",
        )
    tasks.append(("w39_c_xss_eval_mdsan_exec", "eval", _mds_eval_exec))

    def _mds_eval_bf():
        drv = _md_mock + """const assert = require('assert');
const plugin = require('./md_sanitizer.js');
const md = makeMd();
plugin(md, { removeUnknown: true, removeUnbalanced: true });
assert.strictEqual(md.run('<a href="javascript:alert(1)">x</a>'), 'x');
assert.strictEqual(md.run('<a href="https://ok.test">ok</a>'), '<a href="https://ok.test" title="" target="_blank">ok</a>');
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_xss_eval_mdsan_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_xss",
            oss_repo=repo_mds,
            oss_files=["index.js"],
            clean_workspace_files={"md_sanitizer.js": mds_js, "test.js": drv},
            bug_file="md_sanitizer.js",
            bug_old="regexpLinkProtocols = /^(?:https?:\\/\\/|ftp:\\/\\/|\\/\\/|mailto:|xmpp:)/i;",
            bug_new="regexpLinkProtocols = /^(?:https?:\\/\\/|javascript:|ftp:\\/\\/|\\/\\/|mailto:|xmpp:)/i;",
            run_config={"entry": "test.js"},
            subtopic="eval_markdown_javascript_scheme_xss",
            repair_mode="json_patch",
        )
    tasks.append(("w39_c_xss_eval_mdsan_bf", "eval", _mds_eval_bf))

    # ---- Eval Repo 2: bevacqua/insane (1 bugfix + 1 exec) ----
    repo_ins = "bevacqua/insane"
    ins_she = read_repo_file("C_xss", repo_ins, "she.js")
    ins_low = read_repo_file("C_xss", repo_ins, "lowercase.js")
    ins_tomap = read_repo_file("C_xss", repo_ins, "toMap.js")
    ins_attrs = read_repo_file("C_xss", repo_ins, "attributes.js")
    ins_elems = read_repo_file("C_xss", repo_ins, "elements.js")
    ins_san = read_repo_file("C_xss", repo_ins, "sanitizer.js").replace("require('he')", "require('./she')")
    ins_par = read_repo_file("C_xss", repo_ins, "parser.js").replace("require('he')", "require('./she')")
    ins_def = read_repo_file("C_xss", repo_ins, "defaults.js")

    def _ins_eval_exec():
        drv = """const parser = require('./parser');
const sanitizer = require('./sanitizer');
const defaults = require('./defaults');
function runSanitize(html) {
  const buf = [];
  const opts = Object.assign({}, defaults, { filter: null });
  parser(html, sanitizer(buf, opts));
  return buf.join('');
}
console.log(JSON.stringify({
  s1: runSanitize('<p onclick="alert(1)">Hello <script>evil()</script><b>world</b></p>'),
  s2: runSanitize('<a href="javascript:alert(1)">bad</a> <a href="https://good.test">ok</a>'),
  s3: runSanitize('<img src="https://cdn.test/a.png" onerror="x()" alt="img">'),
}));
"""
        return build_exec_row(
            task_id="w39_c_xss_eval_insane_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_xss",
            oss_repo=repo_ins,
            oss_files=["she.js", "lowercase.js", "toMap.js", "attributes.js", "elements.js", "defaults.js", "parser.js", "sanitizer.js"],
            workspace_files={
                "she.js": ins_she, "lowercase.js": ins_low, "toMap.js": ins_tomap,
                "attributes.js": ins_attrs, "elements.js": ins_elems, "defaults.js": ins_def,
                "parser.js": ins_par, "sanitizer.js": ins_san, "driver.js": drv,
            },
            run_config={"entry": "driver.js"},
            schema_description='JSON object `{"s1": str, "s2": str, "s3": str}`.',
            subtopic="eval_insane_html_sanitizer",
        )
    tasks.append(("w39_c_xss_eval_insane_exec", "eval", _ins_eval_exec))

    def _ins_eval_bf():
        drv = """const assert = require('assert');
const parser = require('./parser');
const sanitizer = require('./sanitizer');
const defaults = require('./defaults');
function runSanitize(html) {
  const buf = [];
  parser(html, sanitizer(buf, Object.assign({}, defaults, { filter: null })));
  return buf.join('');
}
assert.strictEqual(runSanitize('<a href="javascript:alert(1)">x</a>'), '<a>x</a>');
assert.strictEqual(runSanitize('<a href="https://safe.test">y</a>'), '<a href="https://safe.test">y</a>');
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_xss_eval_insane_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_xss",
            oss_repo=repo_ins,
            oss_files=["she.js", "lowercase.js", "toMap.js", "attributes.js", "elements.js", "defaults.js", "parser.js", "sanitizer.js"],
            clean_workspace_files={
                "she.js": ins_she, "lowercase.js": ins_low, "toMap.js": ins_tomap,
                "attributes.js": ins_attrs, "elements.js": ins_elems, "defaults.js": ins_def,
                "parser.js": ins_par, "sanitizer.js": ins_san, "test.js": drv,
            },
            bug_file="defaults.js",
            bug_old="  allowedSchemes: ['http', 'https', 'mailto'],",
            bug_new="  allowedSchemes: ['http', 'https', 'mailto', 'javascript'],",
            run_config={"entry": "test.js"},
            subtopic="eval_insane_allowed_schemes_xss",
        )
    tasks.append(("w39_c_xss_eval_insane_bf", "eval", _ins_eval_bf))

    return tasks


# ---------------------------------------------------------------------------
# Subtrack C2: WCAG Accessibility (Contrast, ARIA, Keyboard Nav, Focus)
# 18 train (9 bugfix + 9 exec) / 4 eval (2 bugfix + 2 exec)
# ---------------------------------------------------------------------------

def _c2_a11y_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: bbc/color-contrast-checker (3 bugfix + 3 exec) ----
    repo_bbc = "bbc/color-contrast-checker"
    bbc_js = read_repo_file("C_a11y", repo_bbc, "src/color-contrast-checker.js")
    for tid, sub, drv in [
        (
            "w39_c_a11y_bbc_exec_01",
            "wcag_bbc_aa_aaa_matrix",
            """const CCC = require('./ccc.js');
const c = new CCC();
const pairs = [['#FFFFFF', '#000000'], ['#767676', '#FFFFFF'], ['#999999', '#FFFFFF'], ['#0055AA', '#FFFFFF']];
const out = pairs.map(([a, b]) => ({
  aa14: c.isLevelAA(a, b, 14),
  aaa14: c.isLevelAAA(a, b, 14),
  aa24: c.isLevelAA(a, b, 24),
}));
console.log(JSON.stringify({ results: out }));
""",
        ),
        (
            "w39_c_a11y_bbc_exec_02",
            "wcag_bbc_shorthand_and_checkpairs",
            """const CCC = require('./ccc.js');
const c = new CCC();
const res = c.checkPairs([
  { colorA: '#FFF', colorB: '#111', fontSize: 14 },
  { colorA: '#EEE', colorB: '#DDD', fontSize: 18 },
  { colorA: '#000', colorB: '#777', fontSize: 24 },
]);
console.log(JSON.stringify({ checked: res }));
""",
        ),
        (
            "w39_c_a11y_bbc_exec_03",
            "wcag_bbc_custom_ratio_and_validation",
            """const CCC = require('./ccc.js');
const c = new CCC();
console.log(JSON.stringify({
  valid6: c.isValidSixDigitColorCode('#1A2B3C'),
  valid3: c.isValidThreeDigitColorCode('#abc'),
  invalid: c.isValidColorCode('#12345'),
  custom3: c.isLevelCustom('#767676', '#FFFFFF', 4.5),
  custom5: c.isLevelCustom('#767676', '#FFFFFF', 5.0),
}));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_bbc,
                oss_files=["src/color-contrast-checker.js"],
                workspace_files={"ccc.js": bbc_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    bbc_bfs = [
        (
            "w39_c_a11y_bbc_bf_01",
            "            WCAG_REQ_RATIO_AA_SM = 4.5,",
            "            WCAG_REQ_RATIO_AA_SM = 3.0,",
            """const assert = require('assert');
const CCC = require('./ccc.js');
const c = new CCC();
assert.strictEqual(c.isLevelAA('#949494', '#FFFFFF', 14), false);
assert.strictEqual(c.isLevelAA('#767676', '#FFFFFF', 14), true);
console.log('WAVE39_PASS');
""",
            "wcag_bbc_aa_threshold_bug",
        ),
        (
            "w39_c_a11y_bbc_bf_02",
            "            WCAG_REQ_RATIO_AAA_SM = 7.0,",
            "            WCAG_REQ_RATIO_AAA_SM = 4.5,",
            """const assert = require('assert');
const CCC = require('./ccc.js');
const c = new CCC();
assert.strictEqual(c.isLevelAAA('#767676', '#FFFFFF', 14), false);
assert.strictEqual(c.isLevelAAA('#595959', '#FFFFFF', 14), true);
console.log('WAVE39_PASS');
""",
            "wcag_bbc_aaa_threshold_bug",
        ),
        (
            "w39_c_a11y_bbc_bf_03",
            'return "#" + hex[1] + hex[1] + hex[2] + hex[2] + hex[3] + hex[3];',
            'return "#" + hex[1] + hex[2] + hex[3] + hex[1] + hex[2] + hex[3];',
            """const assert = require('assert');
const CCC = require('./ccc.js');
const c = new CCC();
assert.strictEqual(c.convertColorToSixDigit('#123'), '#112233');
assert.strictEqual(c.convertColorToSixDigit('#abc'), '#aabbcc');
console.log('WAVE39_PASS');
""",
            "wcag_bbc_hex3_expansion_bug",
        ),
    ]
    for tid, old, new, drv, sub in bbc_bfs:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_bbc,
                oss_files=["src/color-contrast-checker.js"],
                clean_workspace_files={"ccc.js": bbc_js, "test.js": drv},
                bug_file="ccc.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 2: scottaohara/aria-switch-control (2 bugfix + 2 exec) ----
    repo_sw = "scottaohara/aria-switch-control"
    sw_js = read_repo_file("C_a11y", repo_sw, "index.js")
    for tid, sub, drv in [
        (
            "w39_c_a11y_switch_exec_01",
            "aria_switch_click_and_keyboard",
            """const fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
vm.runInNewContext(fs.readFileSync('./aria_switch.js', 'utf8'), { window, document, Math, Object });
const btn = document.createElement('button');
btn.id = 'sw1';
document.body.appendChild(btn);
new window.ARIAswitch(btn);
const s0 = { role: btn.getAttribute('role'), checked: btn.getAttribute('aria-checked') };
btn.click();
const s1 = { checked: btn.getAttribute('aria-checked') };
btn.click();
const s2 = { checked: btn.getAttribute('aria-checked') };
console.log(JSON.stringify({ s0, s1, s2, uiHidden: btn.children[0].getAttribute('aria-hidden') }));
""",
        ),
        (
            "w39_c_a11y_switch_exec_02",
            "aria_switch_div_space_enter_disabled",
            """const fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
vm.runInNewContext(fs.readFileSync('./aria_switch.js', 'utf8'), { window, document, Math, Object });
const div = document.createElement('div');
div.id = 'sw2';
div.setAttribute('data-switch', 'on');
document.body.appendChild(div);
new window.ARIAswitch(div);
const initChecked = div.getAttribute('aria-checked');
div.dispatchEvent({ type: 'keypress', keyCode: 32 });
const afterSpace = div.getAttribute('aria-checked');
div.dispatchEvent({ type: 'keypress', keyCode: 13 });
const afterEnter = div.getAttribute('aria-checked');
div.setAttribute('aria-disabled', 'true');
div.click();
const afterDisabledClick = div.getAttribute('aria-checked');
console.log(JSON.stringify({ initChecked, afterSpace, afterEnter, afterDisabledClick }));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_sw,
                oss_files=["index.js"],
                workspace_files={"mini_dom.js": _MINI_DOM_JS, "aria_switch.js": sw_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_a11y_switch_bf_01",
            "      el.setAttribute('role', 'switch');",
            "      el.setAttribute('role', 'button');",
            """const assert = require('assert'), fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
vm.runInNewContext(fs.readFileSync('./aria_switch.js', 'utf8'), { window, document, Math, Object });
const el = document.createElement('button');
el.id = 's1';
new window.ARIAswitch(el);
assert.strictEqual(el.getAttribute('role'), 'switch');
assert.strictEqual(el.getAttribute('aria-checked'), 'false');
console.log('WAVE39_PASS');
""",
            "aria_switch_role_defect",
        ),
        (
            "w39_c_a11y_switch_bf_02",
            "          el.setAttribute('aria-checked', el.getAttribute('aria-checked') === 'true' ? 'false' : 'true');",
            "          el.setAttribute('aria-checked', 'true');",
            """const assert = require('assert'), fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
vm.runInNewContext(fs.readFileSync('./aria_switch.js', 'utf8'), { window, document, Math, Object });
const el = document.createElement('div');
el.id = 's2';
new window.ARIAswitch(el);
el.dispatchEvent({ type: 'keypress', keyCode: 32 });
assert.strictEqual(el.getAttribute('aria-checked'), 'true');
el.dispatchEvent({ type: 'keypress', keyCode: 32 });
assert.strictEqual(el.getAttribute('aria-checked'), 'false');
console.log('WAVE39_PASS');
""",
            "aria_switch_toggle_stuck_true",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_sw,
                oss_files=["index.js"],
                clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "aria_switch.js": sw_js, "test.js": drv},
                bug_file="aria_switch.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 3: scottaohara/aria_disclosure_widget (2 bugfix + 2 exec) ----
    repo_dw = "scottaohara/aria_disclosure_widget"
    dw_js = read_repo_file("C_a11y", repo_dw, "index.js")
    _dw_setup = """const fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
const ctx = { window, document, console, Math, Object };
vm.runInNewContext(fs.readFileSync('./disclosure.js', 'utf8') + '\\nwindow.ARIAdw = ARIAdw;', ctx);
"""
    for tid, sub, drv in [
        (
            "w39_c_a11y_disc_exec_01",
            "aria_disclosure_toggle_states",
            _dw_setup + """const host = document.createElement('div');
host.id = 'faq1';
host.setAttribute('data-trigger', 'Details');
const content = document.createElement('disclosure-content');
content.id = 'faq1_panel';
host.appendChild(content);
document.body.appendChild(host);
new window.ARIAdw(host);
const btn = host.querySelector('button');
const init = { expanded: btn.getAttribute('aria-expanded'), controls: btn.getAttribute('aria-controls'), hidden: content.hidden };
btn.click();
const opened = { expanded: btn.getAttribute('aria-expanded'), hidden: content.hidden };
btn.click();
const closed = { expanded: btn.getAttribute('aria-expanded'), hidden: content.hidden };
console.log(JSON.stringify({ init, opened, closed }));
""",
        ),
        (
            "w39_c_a11y_disc_exec_02",
            "aria_disclosure_initial_open_and_esc",
            _dw_setup + """const host = document.createElement('div');
host.id = 'pop1';
host.setAttribute('data-open', '');
host.setAttribute('data-popup', '');
const content = document.createElement('disclosure-content');
content.id = 'pop1_body';
host.appendChild(content);
document.body.appendChild(host);
new window.ARIAdw(host);
const btn = host.querySelector('button');
const init = { expanded: btn.getAttribute('aria-expanded'), hidden: content.hidden };
host.dispatchEvent({ type: 'keyup', keyCode: 27 });
const afterEsc = { expanded: btn.getAttribute('aria-expanded'), hidden: content.hidden };
console.log(JSON.stringify({ init, afterEsc }));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_dw,
                oss_files=["index.js"],
                workspace_files={"mini_dom.js": _MINI_DOM_JS, "disclosure.js": dw_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_a11y_disc_bf_01",
            "      trigger.setAttribute('aria-expanded', 'true');\n      content.classList.remove('is-hidden');",
            "      trigger.setAttribute('aria-expanded', 'true');\n      content.classList.add('is-hidden');",
            _dw_setup + """const assert = require('assert');
const host = document.createElement('div');
host.id = 'd1';
const content = document.createElement('disclosure-content');
content.id = 'd1_panel';
host.appendChild(content);
document.body.appendChild(host);
new window.ARIAdw(host);
const btn = host.querySelector('button');
assert.strictEqual(content.classList.contains('is-hidden'), true);
btn.click();
assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
assert.strictEqual(content.classList.contains('is-hidden'), false);
console.log('WAVE39_PASS');
""",
            "aria_disclosure_open_hidden_class_bug",
        ),
        (
            "w39_c_a11y_disc_bf_02",
            "      case 'Escape':",
            "      case 'Enter':",
            _dw_setup + """const assert = require('assert');
const host = document.createElement('div');
host.id = 'd2';
host.setAttribute('data-open', '');
host.setAttribute('data-popup', '');
const content = document.createElement('disclosure-content');
content.id = 'd2_panel';
host.appendChild(content);
document.body.appendChild(host);
new window.ARIAdw(host);
const btn = host.querySelector('button');
assert.strictEqual(btn.getAttribute('aria-expanded'), 'true');
host.dispatchEvent({ type: 'keydown', key: 'Escape' });
assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
console.log('WAVE39_PASS');
""",
            "aria_disclosure_escape_key_bug",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_dw,
                oss_files=["index.js"],
                clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "disclosure.js": dw_js, "test.js": drv},
                bug_file="disclosure.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 4: Heydon/inclusive-menu-button (2 bugfix + 2 exec) ----
    repo_imb = "Heydon/inclusive-menu-button"
    imb_js = read_repo_file("C_a11y", repo_imb, "inclusive-menu-button.js")
    _imb_setup = """const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
global.document = document;
global.window = window;
const MenuButton = require('./menu_button.js');
function buildMenu() {
  const btn = document.createElement('button');
  btn.id = 'mb';
  btn.setAttribute('data-inclusive-menu-opens', 'menu1');
  const menu = document.createElement('div');
  menu.id = 'menu1';
  const items = ['edit', 'copy', 'delete'].map(name => {
    const b = document.createElement('button');
    b.id = 'item_' + name;
    b.textContent = name;
    menu.appendChild(b);
    return b;
  });
  document.body.appendChild(btn);
  document.body.appendChild(menu);
  return { btn, menu, items };
}
"""
    for tid, sub, drv in [
        (
            "w39_c_a11y_imb_exec_01",
            "aria_menubutton_keyboard_nav",
            _imb_setup + """const { btn, menu, items } = buildMenu();
const mb = new MenuButton(btn);
const init = { expanded: btn.getAttribute('aria-expanded'), role: menu.getAttribute('role'), hidden: menu.hidden };
btn.click();
const afterOpen = { expanded: btn.getAttribute('aria-expanded'), active: document.activeElement.id };
items[0].dispatchEvent({ type: 'keydown', keyCode: 40 });
const afterDown = document.activeElement.id;
items[1].dispatchEvent({ type: 'keydown', keyCode: 27 });
const afterEsc = { expanded: btn.getAttribute('aria-expanded'), hidden: menu.hidden, active: document.activeElement.id };
console.log(JSON.stringify({ init, afterOpen, afterDown, afterEsc }));
""",
        ),
        (
            "w39_c_a11y_imb_exec_02",
            "aria_menubutton_checkable_radio",
            _imb_setup + """const { btn, menu, items } = buildMenu();
const mb = new MenuButton(btn, { checkable: 'one' });
const chosen = [];
mb.on('choose', el => chosen.push(el.id));
btn.click();
items[1].click();
const afterChoose1 = { expanded: btn.getAttribute('aria-expanded'), checks: items.map(x => x.getAttribute('aria-checked')) };
btn.click();
const reopenFocus = document.activeElement.id;
items[2].click();
const afterChoose2 = { checks: items.map(x => x.getAttribute('aria-checked')), chosen };
console.log(JSON.stringify({ afterChoose1, reopenFocus, afterChoose2 }));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_imb,
                oss_files=["inclusive-menu-button.js"],
                workspace_files={"mini_dom.js": _MINI_DOM_JS, "menu_button.js": imb_js, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_a11y_imb_bf_01",
            "        if (e.keyCode === 27) {\n          e.preventDefault()\n          this.button.focus()\n        }",
            "        if (e.keyCode === 27) {\n          e.preventDefault()\n        }",
            _imb_setup + """const assert = require('assert');
const { btn, items } = buildMenu();
new MenuButton(btn);
btn.click();
assert.strictEqual(document.activeElement.id, 'item_edit');
items[0].dispatchEvent({ type: 'keydown', keyCode: 27 });
assert.strictEqual(btn.getAttribute('aria-expanded'), 'false');
assert.strictEqual(document.activeElement.id, 'mb');
console.log('WAVE39_PASS');
""",
            "aria_menubutton_escape_focus_return",
        ),
        (
            "w39_c_a11y_imb_bf_02",
            "      Array.prototype.forEach.call(this.menuItems, function (menuItem) {\n        menuItem.removeAttribute('aria-checked');\n      })",
            "      Array.prototype.forEach.call(this.menuItems, function (menuItem) {\n        menuItem.setAttribute('aria-checked', 'true');\n      })",
            _imb_setup + """const assert = require('assert');
const { btn, items } = buildMenu();
new MenuButton(btn, { checkable: 'one' });
btn.click();
items[0].click();
btn.click();
items[2].click();
assert.strictEqual(items[0].getAttribute('aria-checked'), null);
assert.strictEqual(items[2].getAttribute('aria-checked'), 'true');
console.log('WAVE39_PASS');
""",
            "aria_menubutton_radio_exclusive_checked",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_a11y",
                oss_repo=repo_imb,
                oss_files=["inclusive-menu-button.js"],
                clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "menu_button.js": imb_js, "test.js": drv},
                bug_file="menu_button.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Eval Repo 1: siege-media/contrast-ratio (1 bugfix + 1 exec) ----
    repo_cr = "siege-media/contrast-ratio"
    cr_js = read_repo_file("C_a11y", repo_cr, "color.js")
    def _cr_eval_exec():
        drv = """const fs = require('fs'), vm = require('vm');
const self = {};
vm.runInNewContext(fs.readFileSync('./color.js', 'utf8'), { self, Math });
const Color = self.Color;
const white = new Color([255, 255, 255, 1]);
const black = new Color([0, 0, 0, 1]);
const semi = new Color([0, 0, 0, 0.5]);
const blended = semi.overlayOn(white);
console.log(JSON.stringify({
  bwRatio: Math.round(white.contrast(black).ratio * 100) / 100,
  semiOnWhiteHex: blended.toHex(false),
  semiContrast: Math.round(white.contrast(semi).ratio * 100) / 100,
  blackLum: black.luminance,
  whiteLum: white.luminance,
}));
"""
        return build_exec_row(
            task_id="w39_c_a11y_eval_contrast_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_a11y",
            oss_repo=repo_cr,
            oss_files=["color.js"],
            workspace_files={"color.js": cr_js, "driver.js": drv},
            run_config={"entry": "driver.js"},
            schema_description='JSON object `{"bwRatio": float, "semiOnWhiteHex": str, "semiContrast": float, "blackLum": float, "whiteLum": float}`.',
            subtopic="eval_wcag_alpha_contrast",
        )
    tasks.append(("w39_c_a11y_eval_contrast_exec", "eval", _cr_eval_exec))

    def _cr_eval_bf():
        drv = """const assert = require('assert'), fs = require('fs'), vm = require('vm');
const self = {};
vm.runInNewContext(fs.readFileSync('./color.js', 'utf8'), { self, Math });
const Color = self.Color;
const white = new Color([255, 255, 255, 1]);
const black = new Color([0, 0, 0, 1]);
const semi = new Color([0, 0, 0, 0.25]);
assert.strictEqual(Math.round(white.contrast(black).ratio), 21);
const b = semi.overlayOn(white);
assert.strictEqual(Math.round(b.rgba[0]), 191);
assert.strictEqual(b.alpha, 1);
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_a11y_eval_contrast_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_a11y",
            oss_repo=repo_cr,
            oss_files=["color.js"],
            clean_workspace_files={"color.js": cr_js, "test.js": drv},
            bug_file="color.js",
            bug_old="overlaid.rgba[i] = overlaid.rgba[i] * alpha + color.rgba[i] * color.rgba[3] * (1 - alpha);",
            bug_new="overlaid.rgba[i] = overlaid.rgba[i] * alpha + color.rgba[i] * alpha;",
            run_config={"entry": "test.js"},
            subtopic="eval_wcag_alpha_blend_bug",
            repair_mode="json_patch",
        )
    tasks.append(("w39_c_a11y_eval_contrast_bf", "eval", _cr_eval_bf))

    # ---- Eval Repo 2: matthiasott/a11y-accordion-tabs (1 bugfix + 1 exec) ----
    repo_at = "matthiasott/a11y-accordion-tabs"
    at_js = read_repo_file("C_a11y", repo_at, "a11y-accordion-tabs.js")
    _at_setup = """const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
global.window = window;
global.document = document;
global.self = window;
const AccordionTabs = require('./accordion_tabs.js');
function makeTabs() {
  const root = document.createElement('div');
  root.className = 'js-tabs';
  const nav = document.createElement('ul');
  root.appendChild(nav);
  const triggers = [], panels = [], accs = [], contents = [];
  for (let i = 0; i < 3; i++) {
    const a = document.createElement('a');
    a.className = 'js-tabs-trigger';
    a.id = 'tab_' + i;
    nav.appendChild(a);
    triggers.push(a);
    const p = document.createElement('section');
    p.className = 'js-tabs-panel';
    p.id = 'panel_' + i;
    const acc = document.createElement('button');
    acc.className = 'js-accordion-trigger';
    acc.id = 'acc_' + i;
    const c = document.createElement('div');
    c.className = 'content';
    p.appendChild(acc);
    p.appendChild(c);
    root.appendChild(p);
    panels.push(p); accs.push(acc); contents.push(c);
  }
  document.body.appendChild(root);
  return { root, triggers, panels, accs, contents };
}
"""
    def _at_eval_exec():
        drv = _at_setup + """const { root, triggers, panels, contents } = makeTabs();
const widget = new AccordionTabs(root, { selectedTab: 0 });
const snap = () => ({
  selected: widget.selectedTab,
  ariaSel: triggers.map(t => t.getAttribute('aria-selected')),
  tabidx: triggers.map(t => t.getAttribute('tabindex')),
  hidden: contents.map(c => c.getAttribute('aria-hidden')),
});
const s0 = snap();
triggers[0].dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
const s1 = snap();
triggers[1].dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
const s2 = snap();
triggers[2].dispatchEvent({ type: 'keydown', key: 'ArrowLeft' });
const s3 = snap();
console.log(JSON.stringify({ s0, s1, s2, s3, focused: document.activeElement.id }));
"""
        return build_exec_row(
            task_id="w39_c_a11y_eval_acctabs_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_a11y",
            oss_repo=repo_at,
            oss_files=["a11y-accordion-tabs.js"],
            workspace_files={"mini_dom.js": _MINI_DOM_JS, "accordion_tabs.js": at_js, "driver.js": drv},
            run_config={"entry": "driver.js"},
            schema_description="Exact flat JSON object emitted by `driver.js`.",
            subtopic="eval_aria_accordion_tabs_nav",
        )
    tasks.append(("w39_c_a11y_eval_acctabs_exec", "eval", _at_eval_exec))

    def _at_eval_bf():
        drv = _at_setup + """const assert = require('assert');
const { root, triggers } = makeTabs();
const widget = new AccordionTabs(root, { selectedTab: 0 });
triggers[0].dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
assert.strictEqual(widget.selectedTab, 1);
assert.strictEqual(triggers[1].getAttribute('aria-selected'), 'true');
assert.strictEqual(triggers[0].getAttribute('aria-selected'), 'false');
assert.strictEqual(triggers[0].getAttribute('tabindex'), '-1');
assert.strictEqual(document.activeElement.id, 'tab_1');
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_a11y_eval_acctabs_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_a11y",
            oss_repo=repo_at,
            oss_files=["a11y-accordion-tabs.js"],
            clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "accordion_tabs.js": at_js, "test.js": drv},
            bug_file="accordion_tabs.js",
            bug_old="    if (!this.isAccordion && e.key === 'ArrowLeft') index = Math.max(0, index - 1);\n    else if (!this.isAccordion && e.key === 'ArrowRight') index = Math.min(this.tabTriggers.length - 1, index + 1);",
            bug_new="    if (!this.isAccordion && e.key === 'ArrowLeft') index = Math.min(this.tabTriggers.length - 1, index + 1);\n    else if (!this.isAccordion && e.key === 'ArrowRight') index = Math.max(0, index - 1);",
            run_config={"entry": "test.js"},
            subtopic="eval_aria_tabs_arrow_direction_bug",
            repair_mode="json_patch",
        )
    tasks.append(("w39_c_a11y_eval_acctabs_bf", "eval", _at_eval_bf))

    return tasks


# ---------------------------------------------------------------------------
# Subtrack C3: Stateful JS UI / DOM Widgets & Virtual DOM
# 18 train (9 bugfix + 9 exec) / 4 eval (2 bugfix + 2 exec)
# ---------------------------------------------------------------------------

def _c3_ui_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: developit/undom (3 bugfix + 3 exec) ----
    repo_ud = "developit/undom"
    ud_src = read_repo_file("C_ui", repo_ud, "src/undom.js").replace("./util.js", "./util.mjs")
    ud_util = read_repo_file("C_ui", repo_ud, "src/util.js")
    for tid, sub, drv in [
        (
            "w39_c_ui_undom_exec_01",
            "undom_tree_insert_replace_remove",
            """import undom from './undom.mjs';
const doc = undom();
const ul = doc.createElement('ul');
const a = doc.createElement('li'); a.setAttribute('data-id', 'a');
const b = doc.createElement('li'); b.setAttribute('data-id', 'b');
const c = doc.createElement('li'); c.setAttribute('data-id', 'c');
const d = doc.createElement('li'); d.setAttribute('data-id', 'd');
ul.appendChild(a); ul.appendChild(c);
ul.insertBefore(b, c);
const order1 = ul.children.map(x => x.getAttribute('data-id'));
ul.replaceChild(d, b);
const order2 = ul.children.map(x => x.getAttribute('data-id'));
ul.removeChild(a);
const order3 = ul.children.map(x => x.getAttribute('data-id'));
console.log(JSON.stringify({ order1, order2, order3, first: ul.firstChild.getAttribute('data-id'), last: ul.lastChild.getAttribute('data-id') }));
""",
        ),
        (
            "w39_c_ui_undom_exec_02",
            "undom_event_bubbling_stop",
            """import undom from './undom.mjs';
const doc = undom();
const Event = doc.defaultView.Event;
const parent = doc.createElement('div');
const child = doc.createElement('button');
parent.appendChild(child);
doc.body.appendChild(parent);
const log = [];
parent.addEventListener('click', () => log.push('parent'));
child.addEventListener('click', (e) => { log.push('child'); if (e.stopIt) e.stopPropagation(); });
const e1 = new Event('click', { bubbles: true, cancelable: true });
child.dispatchEvent(e1);
const e2 = new Event('click', { bubbles: true, cancelable: true }); e2.stopIt = true;
child.dispatchEvent(e2);
console.log(JSON.stringify({ log }));
""",
        ),
        (
            "w39_c_ui_undom_exec_03",
            "undom_attrs_and_textnodes",
            """import undom from './undom.mjs';
const doc = undom();
const el = doc.createElement('section');
el.className = 'card active';
el.setAttribute('aria-live', 'polite');
const t = doc.createTextNode('init');
el.appendChild(t);
t.textContent = 'updated';
el.removeAttribute('aria-live');
console.log(JSON.stringify({
  className: el.className,
  ariaLive: el.getAttribute('aria-live') ?? null,
  text: el.firstChild.nodeValue,
  childCount: el.childNodes.length,
  elemCount: el.children.length,
}));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_ud,
                oss_files=["src/undom.js", "src/util.js"],
                workspace_files={"undom.mjs": ud_src, "util.mjs": ud_util, "driver.mjs": drv},
                run_config={"entry": "driver.mjs"},
                schema_description="Exact flat JSON object emitted by `driver.mjs`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_ui_undom_bf_01",
            "		insertBefore(child, ref) {\n			child.remove();\n			child.parentNode = this;\n			if (ref) splice(this.childNodes, ref, child, true);\n			else this.childNodes.push(child);\n			return child;\n		}",
            "		insertBefore(child, ref) {\n			child.remove();\n			child.parentNode = this;\n			this.childNodes.push(child);\n			return child;\n		}",
            """import assert from 'assert';
import undom from './undom.mjs';
const doc = undom();
const ul = doc.createElement('ul');
const a = doc.createElement('li'); a.setAttribute('id', 'a');
const b = doc.createElement('li'); b.setAttribute('id', 'b');
ul.appendChild(b);
ul.insertBefore(a, b);
assert.deepStrictEqual(ul.children.map(x => x.getAttribute('id')), ['a', 'b']);
console.log('WAVE39_PASS');
""",
            "undom_insertbefore_order_bug",
        ),
        (
            "w39_c_ui_undom_bf_02",
            "		replaceChild(child, ref) {\n			if (ref.parentNode===this) {\n				this.insertBefore(child, ref);\n				ref.remove();\n				return ref;\n			}\n		}",
            "		replaceChild(child, ref) {\n			if (ref.parentNode===this) {\n				this.insertBefore(child, ref);\n				return ref;\n			}\n		}",
            """import assert from 'assert';
import undom from './undom.mjs';
const doc = undom();
const p = doc.createElement('div');
const a = doc.createElement('span'); a.setAttribute('id', 'a');
const b = doc.createElement('span'); b.setAttribute('id', 'b');
p.appendChild(a);
p.replaceChild(b, a);
assert.deepStrictEqual(p.children.map(x => x.getAttribute('id')), ['b']);
console.log('WAVE39_PASS');
""",
            "undom_replacechild_leak_bug",
        ),
        (
            "w39_c_ui_undom_bf_03",
            "		stopPropagation() {\n			this._stop = true;\n		}",
            "		stopPropagation() {\n			this._stop = false;\n		}",
            """import assert from 'assert';
import undom from './undom.mjs';
const doc = undom();
const Event = doc.defaultView.Event;
const p = doc.createElement('div');
const c = doc.createElement('button');
p.appendChild(c);
const log = [];
p.addEventListener('click', () => log.push('p'));
c.addEventListener('click', (e) => { log.push('c'); e.stopPropagation(); });
const ev = new Event('click', { bubbles: true, cancelable: true });
c.dispatchEvent(ev);
assert.deepStrictEqual(log, ['c']);
console.log('WAVE39_PASS');
""",
            "undom_stop_propagation_bug",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_ud,
                oss_files=["src/undom.js", "src/util.js"],
                clean_workspace_files={"undom.mjs": ud_src, "util.mjs": ud_util, "test.mjs": drv},
                bug_file="undom.mjs",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.mjs"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 2: livoras/simple-virtual-dom (3 bugfix + 3 exec) ----
    repo_svd = "livoras/simple-virtual-dom"
    svd_el = read_repo_file("C_ui", repo_svd, "lib/element.js")
    svd_patch = read_repo_file("C_ui", repo_svd, "lib/patch.js")
    svd_util = read_repo_file("C_ui", repo_svd, "lib/util.js")
    _svd_dom = """const { createMiniDOM } = require('./mini_dom.js');
const { document } = createMiniDOM();
global.document = document;
const Element = require('./element.js');
const patch = require('./patch.js');
"""
    for tid, sub, drv in [
        (
            "w39_c_ui_svd_exec_01",
            "vdom_render_and_props_patch",
            _svd_dom + """const tree = new Element('div', { id: 'app', class: 'light' }, [
  new Element('h1', { class: 'title' }, ['Hello']),
  new Element('p', {}, ['Count: 0']),
]);
const dom = tree.render();
patch(dom, {
  0: [{ type: patch.PROPS, props: { class: 'dark', 'data-state': 'ready' } }],
  4: [{ type: patch.TEXT, content: 'Count: 5' }],
});
console.log(JSON.stringify({
  id: dom.getAttribute('id'),
  cls: dom.getAttribute('class'),
  state: dom.getAttribute('data-state'),
  h1: dom.children[0].childNodes[0].textContent,
  p: dom.children[1].childNodes[0].textContent,
}));
""",
        ),
        (
            "w39_c_ui_svd_exec_02",
            "vdom_replace_and_remove_prop",
            _svd_dom + """const tree = new Element('section', { role: 'region', 'aria-busy': 'true' }, [
  new Element('span', { id: 'msg' }, ['Loading']),
]);
const dom = tree.render();
patch(dom, {
  0: [{ type: patch.PROPS, props: { 'aria-busy': void 666, 'aria-live': 'polite' } }],
  1: [{ type: patch.REPLACE, node: new Element('strong', { id: 'done' }, ['Ready']) }],
});
console.log(JSON.stringify({
  busy: dom.getAttribute('aria-busy'),
  live: dom.getAttribute('aria-live'),
  childTag: dom.children[0].tagName,
  childId: dom.children[0].getAttribute('id'),
  childText: dom.children[0].childNodes[0].textContent,
}));
""",
        ),
        (
            "w39_c_ui_svd_exec_03",
            "vdom_reorder_children",
            _svd_dom + """const tree = new Element('ul', {}, [
  new Element('li', { key: 'a' }, ['A']),
  new Element('li', { key: 'b' }, ['B']),
  new Element('li', { key: 'c' }, ['C']),
]);
const dom = tree.render();
patch(dom, {
  0: [{ type: patch.REORDER, moves: [
    { type: 0, index: 1 },
    { type: 1, index: 0, item: new Element('li', { key: 'x' }, ['X']) },
  ] }],
});
console.log(JSON.stringify({ keys: dom.children.map(n => n.getAttribute('key')), count: tree.count }));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_svd,
                oss_files=["lib/element.js", "lib/patch.js", "lib/util.js"],
                workspace_files={"mini_dom.js": _MINI_DOM_JS, "element.js": svd_el, "patch.js": svd_patch, "util.js": svd_util, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_ui_svd_bf_01",
            "    if (props[key] === void 666) {\n      node.removeAttribute(key)\n    }",
            "    if (props[key] === void 666) {\n      node.setAttribute(key, '')\n    }",
            _svd_dom + """const assert = require('assert');
const dom = new Element('div', { 'aria-busy': 'true', id: 'x' }, []).render();
patch(dom, { 0: [{ type: patch.PROPS, props: { 'aria-busy': void 666 } }] });
assert.strictEqual(dom.hasAttribute('aria-busy'), false);
console.log('WAVE39_PASS');
""",
            "vdom_remove_prop_bug",
        ),
        (
            "w39_c_ui_svd_bf_02",
            "      case TEXT:\n        if (node.textContent) {\n          node.textContent = currentPatch.content\n        } else {\n          // fuck ie\n          node.nodeValue = currentPatch.content\n        }\n        break",
            "      case TEXT:\n        node.nodeValue = ''\n        break",
            _svd_dom + """const assert = require('assert');
const dom = new Element('p', {}, ['Old']).render();
patch(dom, { 1: [{ type: patch.TEXT, content: 'New' }] });
assert.strictEqual(dom.childNodes[0].textContent, 'New');
console.log('WAVE39_PASS');
""",
            "vdom_text_patch_bug",
        ),
        (
            "w39_c_ui_svd_bf_03",
            "      case REPLACE:\n        var newNode = (typeof currentPatch.node === 'string')\n          ? document.createTextNode(currentPatch.node)\n          : currentPatch.node.render()\n        node.parentNode.replaceChild(newNode, node)\n        break",
            "      case REPLACE:\n        var newNode = (typeof currentPatch.node === 'string')\n          ? document.createTextNode(currentPatch.node)\n          : currentPatch.node.render()\n        node.parentNode.appendChild(newNode)\n        break",
            _svd_dom + """const assert = require('assert');
const dom = new Element('div', {}, [new Element('span', {}, ['a'])]).render();
// Add replaceChild helper to MiniEl via prototype
dom.constructor.prototype.replaceChild = function(nw, old) {
  const i = this.childNodes.indexOf(old);
  if (i >= 0) { old.parentNode = null; nw.parentNode = this; this.childNodes[i] = nw; }
  return old;
};
patch(dom, { 1: [{ type: patch.REPLACE, node: new Element('b', {}, ['b']) }] });
assert.strictEqual(dom.children.length, 1);
assert.strictEqual(dom.children[0].tagName, 'B');
console.log('WAVE39_PASS');
""",
            "vdom_replace_node_leak_bug",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_svd,
                oss_files=["lib/element.js", "lib/patch.js", "lib/util.js"],
                clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "element.js": svd_el, "patch.js": svd_patch, "util.js": svd_util, "test.js": drv},
                bug_file="patch.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 3: choojs/nanomorph (3 bugfix + 3 exec) ----
    repo_nm = "choojs/nanomorph"
    nm_morph = read_repo_file("C_ui", repo_nm, "lib/morph.js")
    nm_events = read_repo_file("C_ui", repo_nm, "lib/events.js")
    _nm_node = """function mkNode(tag, attrs = {}, props = {}) {
  const map = new Map(Object.entries(attrs).map(([k, v]) => [k, String(v)]));
  const el = {
    nodeType: tag === '#text' ? 3 : 1,
    nodeName: tag === '#text' ? '#text' : tag.toUpperCase(),
    get attributes() { return [...map.entries()].map(([name, value]) => ({ name, value, namespaceURI: null, specified: true })); },
    hasAttribute(k) { return map.has(k); },
    hasAttributeNS(_ns, k) { return map.has(k); },
    getAttribute(k) { return map.has(k) ? map.get(k) : null; },
    setAttribute(k, v) { map.set(k, String(v)); },
    removeAttribute(k) { map.delete(k); },
    _dumpAttrs() { return Object.fromEntries([...map.entries()].sort()); },
    ...props,
  };
  return el;
}
"""
    for tid, sub, drv in [
        (
            "w39_c_ui_nano_exec_01",
            "nanomorph_attr_diff_and_cleanup",
            _nm_node + """const morph = require('./morph.js');
const oldEl = mkNode('button', { class: 'btn', 'aria-pressed': 'false', 'data-old': '1' });
const newEl = mkNode('button', { class: 'btn primary', 'aria-pressed': 'true', 'data-new': '2' });
morph(newEl, oldEl);
console.log(JSON.stringify({ attrs: oldEl._dumpAttrs() }));
""",
        ),
        (
            "w39_c_ui_nano_exec_02",
            "nanomorph_input_checked_disabled_value",
            _nm_node + """const morph = require('./morph.js');
const oldIn = mkNode('input', { type: 'checkbox', checked: 'checked' }, { checked: true, disabled: false, value: 'v1' });
const newIn = mkNode('input', { type: 'checkbox', disabled: 'disabled' }, { checked: false, disabled: true, value: 'v2' });
morph(newIn, oldIn);
console.log(JSON.stringify({ checked: oldIn.checked, disabled: oldIn.disabled, value: oldIn.value, attrs: oldIn._dumpAttrs() }));
""",
        ),
        (
            "w39_c_ui_nano_exec_03",
            "nanomorph_events_and_text_sync",
            _nm_node + """const morph = require('./morph.js');
const f1 = () => 'old';
const f2 = () => 'new';
const oldBtn = mkNode('button', {}, { onclick: f1, onmouseover: f1 });
const newBtn = mkNode('button', {}, { onclick: f2 });
morph(newBtn, oldBtn);
const oldTxt = mkNode('#text', {}, { nodeValue: 'before' });
const newTxt = mkNode('#text', {}, { nodeValue: 'after' });
morph(newTxt, oldTxt);
console.log(JSON.stringify({ clickRes: oldBtn.onclick(), hasHover: Boolean(oldBtn.onmouseover), text: oldTxt.nodeValue }));
""",
        ),
    ]:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_nm,
                oss_files=["lib/morph.js", "lib/events.js"],
                workspace_files={"morph.js": nm_morph, "events.js": nm_events, "driver.js": drv},
                run_config={"entry": "driver.js"},
                schema_description="Exact flat JSON object emitted by `driver.js`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    for tid, old, new, drv, sub in [
        (
            "w39_c_ui_nano_bf_01",
            "        if (!newNode.hasAttributeNS(null, attrName)) {\n          oldNode.removeAttribute(attrName)\n        }",
            "        if (newNode.hasAttributeNS(null, attrName)) {\n          oldNode.removeAttribute(attrName)\n        }",
            _nm_node + """const assert = require('assert');
const morph = require('./morph.js');
const oldEl = mkNode('div', { 'data-keep': '1', 'data-drop': '2' });
const newEl = mkNode('div', { 'data-keep': '1' });
morph(newEl, oldEl);
assert.deepStrictEqual(oldEl._dumpAttrs(), { 'data-keep': '1' });
console.log('WAVE39_PASS');
""",
            "nanomorph_stale_attr_removal_bug",
        ),
        (
            "w39_c_ui_nano_bf_02",
            "    } else if (oldNode[ev]) {    // if existing element has it and new one doesnt\n      oldNode[ev] = undefined    // remove it from existing element\n    }",
            "    } else if (oldNode[ev]) {\n      // forgot to clear removed event handler\n    }",
            _nm_node + """const assert = require('assert');
const morph = require('./morph.js');
const oldEl = mkNode('button', {}, { onclick: () => 1 });
const newEl = mkNode('button', {}, {});
morph(newEl, oldEl);
assert.strictEqual(oldEl.onclick, undefined);
console.log('WAVE39_PASS');
""",
            "nanomorph_stale_event_handler_leak",
        ),
        (
            "w39_c_ui_nano_bf_03",
            "  if (nodeType === TEXT_NODE || nodeType === COMMENT_NODE) {\n    if (oldNode.nodeValue !== newNode.nodeValue) {\n      oldNode.nodeValue = newNode.nodeValue\n    }\n  }",
            "  if (nodeType === COMMENT_NODE) {\n    if (oldNode.nodeValue !== newNode.nodeValue) {\n      oldNode.nodeValue = newNode.nodeValue\n    }\n  }",
            _nm_node + """const assert = require('assert');
const morph = require('./morph.js');
const oldTxt = mkNode('#text', {}, { nodeValue: 'alpha' });
const newTxt = mkNode('#text', {}, { nodeValue: 'beta' });
morph(newTxt, oldTxt);
assert.strictEqual(oldTxt.nodeValue, 'beta');
console.log('WAVE39_PASS');
""",
            "nanomorph_text_node_update_bug",
        ),
    ]:
        def _make(tid=tid, old=old, new=new, drv=drv, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_WEB,
                language="javascript",
                bucket="C_ui",
                oss_repo=repo_nm,
                oss_files=["lib/morph.js", "lib/events.js"],
                clean_workspace_files={"morph.js": nm_morph, "events.js": nm_events, "test.js": drv},
                bug_file="morph.js",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "test.js"},
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    # ---- Eval Repo 1: jenstornell/tabbis.js (1 bugfix + 1 exec) ----
    repo_tb = "jenstornell/tabbis.js"
    tb_js = read_repo_file("C_ui", repo_tb, "assets/js/src/tabbis.es6.js")
    _tb_setup = """const fs = require('fs'), vm = require('vm');
const { createMiniDOM } = require('./mini_dom.js');
const { window, document } = createMiniDOM();
const ctx = { window, document, CustomEvent: window.CustomEvent, Object, parseInt, JSON };
vm.runInNewContext(fs.readFileSync('./tabbis.js', 'utf8') + '\\nwindow.tabbis = tabbis;', ctx);
function buildTabDOM() {
  const tg = document.createElement('div'); tg.setAttribute('data-tabs', '');
  const pg = document.createElement('div'); pg.setAttribute('data-panes', '');
  const tabs = ['Overview', 'Specs', 'Reviews'].map((label, i) => {
    const b = document.createElement('button');
    b.textContent = label;
    if (i === 0) b.setAttribute('data-active', '');
    tg.appendChild(b);
    const p = document.createElement('div');
    p.textContent = 'Pane ' + label;
    pg.appendChild(p);
    return b;
  });
  document.body.appendChild(tg);
  document.body.appendChild(pg);
  return { tg, pg, tabs, panes: pg.children };
}
"""
    def _tb_eval_exec():
        drv = _tb_setup + """const { tabs, panes } = buildTabDOM();
window.tabbis({ keyboardNavigation: true, memory: false });
const snap = () => ({
  sel: tabs.map(t => t.getAttribute('aria-selected')),
  hidden: panes.map(p => p.hasAttribute('hidden')),
});
const s0 = snap();
tabs[0].dispatchEvent({ type: 'keydown', keyCode: 39 });
const s1 = snap();
tabs[2].click();
const s2 = snap();
tabs[2].dispatchEvent({ type: 'keydown', keyCode: 39 });
const s3 = snap();
console.log(JSON.stringify({ s0, s1, s2, s3, focusedId: document.activeElement.id }));
"""
        return build_exec_row(
            task_id="w39_c_ui_eval_tabbis_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_ui",
            oss_repo=repo_tb,
            oss_files=["assets/js/src/tabbis.es6.js"],
            workspace_files={"mini_dom.js": _MINI_DOM_JS, "tabbis.js": tb_js, "driver.js": drv},
            run_config={"entry": "driver.js"},
            schema_description="Exact flat JSON object emitted by `driver.js`.",
            subtopic="eval_tabbis_keyboard_wraparound",
        )
    tasks.append(("w39_c_ui_eval_tabbis_exec", "eval", _tb_eval_exec))

    def _tb_eval_bf():
        drv = _tb_setup + """const assert = require('assert');
const { tabs, panes } = buildTabDOM();
window.tabbis({ keyboardNavigation: true, memory: false });
tabs[2].click();
tabs[2].dispatchEvent({ type: 'keydown', keyCode: 39 });
assert.strictEqual(document.activeElement.id, tabs[0].id);
tabs[0].dispatchEvent({ type: 'keydown', keyCode: 13 });
assert.strictEqual(tabs[0].getAttribute('aria-selected'), 'true');
assert.strictEqual(panes[0].hasAttribute('hidden'), false);
assert.strictEqual(panes[2].hasAttribute('hidden'), true);
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_ui_eval_tabbis_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_ui",
            oss_repo=repo_tb,
            oss_files=["assets/js/src/tabbis.es6.js"],
            clean_workspace_files={"mini_dom.js": _MINI_DOM_JS, "tabbis.js": tb_js, "test.js": drv},
            bug_file="tabbis.js",
            bug_old="		if (children.length <= pos) {\n			pos = 0;\n		} else if (pos == -1) {\n			pos = children.length - 1;\n		}",
            bug_new="		if (children.length <= pos) {\n			pos = children.length - 1;\n		} else if (pos == -1) {\n			pos = 0;\n		}",
            run_config={"entry": "test.js"},
            subtopic="eval_tabbis_wraparound_pos_bug",
            repair_mode="json_patch",
        )
    tasks.append(("w39_c_ui_eval_tabbis_bf", "eval", _tb_eval_bf))

    # ---- Eval Repo 2: NV/CSSOM (1 bugfix + 1 exec) ----
    repo_cssom = "NV/CSSOM"
    media_js = read_repo_file("C_ui", repo_cssom, "lib/MediaList.js")
    def _cssom_eval_exec():
        drv = """const { MediaList } = require('./MediaList.js');
const ml = new MediaList();
ml.mediaText = 'screen, print';
ml.appendMedium('speech');
ml.appendMedium('screen');
const afterAppend = { text: ml.mediaText, len: ml.length };
ml.deleteMedium('print');
console.log(JSON.stringify({
  afterAppend,
  afterDelete: { text: ml.mediaText, len: ml.length },
}));
"""
        return build_exec_row(
            task_id="w39_c_ui_eval_cssom_exec",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_ui",
            oss_repo=repo_cssom,
            oss_files=["lib/MediaList.js"],
            workspace_files={"MediaList.js": media_js, "driver.js": drv},
            run_config={"entry": "driver.js"},
            schema_description='JSON object `{"afterAppend": {"len": int, "text": str}, "afterDelete": {"len": int, "text": str}}`.',
            subtopic="eval_cssom_medialist",
        )
    tasks.append(("w39_c_ui_eval_cssom_exec", "eval", _cssom_eval_exec))

    def _cssom_eval_bf():
        drv = """const assert = require('assert');
const { MediaList } = require('./MediaList.js');
const ml = new MediaList();
ml.appendMedium('screen');
ml.appendMedium('print');
ml.appendMedium('screen');
assert.strictEqual(ml.length, 2);
assert.strictEqual(ml.mediaText, 'screen, print');
ml.deleteMedium('screen');
assert.strictEqual(ml.length, 1);
assert.strictEqual(ml.mediaText, 'print');
console.log('WAVE39_PASS');
"""
        return build_bugfix_row(
            task_id="w39_c_ui_eval_cssom_bf",
            split="eval",
            track=TRACK_WEB,
            language="javascript",
            bucket="C_ui",
            oss_repo=repo_cssom,
            oss_files=["lib/MediaList.js"],
            clean_workspace_files={"MediaList.js": media_js, "test.js": drv},
            bug_file="MediaList.js",
            bug_old="		if (Array.prototype.indexOf.call(this, medium) === -1) {",
            bug_new="		if (Array.prototype.indexOf.call(this, medium) !== -1) {",
            run_config={"entry": "test.js"},
            subtopic="eval_cssom_medialist_dedup_bug",
        )
    tasks.append(("w39_c_ui_eval_cssom_bf", "eval", _cssom_eval_bf))

    return tasks


def build_track_c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    tasks: list[tuple[str, str, Any]] = []
    tasks.extend(_c1_xss_tasks())
    tasks.extend(_c2_a11y_tasks())
    tasks.extend(_c3_ui_tasks())
    return _run_safely(tasks)
