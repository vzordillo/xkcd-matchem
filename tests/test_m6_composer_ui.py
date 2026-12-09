# Copyright 2026 xkcd-matchem contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Milestone 6 tests for Character Studio, WYSIWYG Composer, Help & Docs."""

from __future__ import annotations

import ast
import inspect
import json
import pathlib
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import matplotlib
from matplotlib import pyplot as plt
import pytest

import xkcd_matchem as xm
from xkcd_matchem.render import interactive


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _find_node_binary() -> str | None:
    """Locates the Node.js runtime binary for headless Studio execution."""
    found = shutil.which("node")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(cand).is_file():
            return cand
    return None


def _extract_script(html_doc: str) -> str:
    """Extracts the inline ``<script>`` body from Studio HTML."""
    start = html_doc.index("<script>") + len("<script>")
    end = html_doc.index("</script>", start)
    return html_doc[start:end]


def _assert_valid_xm_snippet(code: str) -> list[str]:
    """Asserts <=80 cols, AST validity, and real ``xm.*`` call signatures."""
    lines = code.splitlines()
    assert lines, "Python snippet must not be empty"
    for lineno, line in enumerate(lines, start=1):
        assert len(line) <= 80, (
            f"Line {lineno} exceeds 80 cols ({len(line)}): {line!r}"
        )
    tree = ast.parse(code)
    called: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "xm"
        ):
            attr = node.func.attr
            assert hasattr(xm, attr), f"xm has no public attribute {attr!r}"
            sig = inspect.signature(getattr(xm, attr))
            pos_vals = [object() for _ in node.args]
            kw_vals = {
                kw.arg: object() for kw in node.keywords if kw.arg is not None
            }
            sig.bind(*pos_vals, **kw_vals)
            called.append(attr)
    assert called, f"No xm.* calls found in:\n{code}"
    return called


def _build_m6_node_dom_harness() -> str:
    """Builds a lightweight Node DOM harness supporting M1–M6 Studio trees."""
    return r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");

class FakeClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  _sync() {
    const raw = (this.el.className || "").split(/\s+/).filter(Boolean);
    this.set = new Set(raw);
  }
  add(...cls) {
    this._sync();
    cls.forEach((c) => this.set.add(c));
    this.el.className = [...this.set].join(" ");
  }
  remove(...cls) {
    this._sync();
    cls.forEach((c) => this.set.delete(c));
    this.el.className = [...this.set].join(" ");
  }
  toggle(c, force) {
    this._sync();
    const on = force !== undefined ? Boolean(force) : !this.set.has(c);
    if (on) this.set.add(c); else this.set.delete(c);
    this.el.className = [...this.set].join(" ");
    return on;
  }
  contains(c) { this._sync(); return this.set.has(c); }
}

const byId = new Map();

class FakeElement {
  constructor(tag, id = "") {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.className = "";
    this.style = {};
    this.dataset = {};
    this.attributes = {};
    this.listeners = {};
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.open = true;
    this.selectedIndex = 0;
    this.width = 960;
    this.height = 600;
    this._rectW = 960;
    this._rectH = 600;
    this.classList = new FakeClassList(this);
  }
  set textContent(v) {
    this._text = String(v ?? "");
    this.children = [];
  }
  get textContent() {
    const sub = this.children.map((c) => c.textContent).join("");
    return (this._text || "") + sub;
  }
  set innerHTML(v) {
    if (v === "") {
      const clearIds = (n) => {
        for (const ch of n.children) {
          if (ch.id && byId.get(ch.id) === ch) byId.delete(ch.id);
          clearIds(ch);
        }
      };
      clearIds(this);
      this.children = [];
    }
    this._innerHTML = v;
  }
  get innerHTML() { return this._innerHTML || ""; }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === "id") {
      this.id = String(v);
      byId.set(this.id, this);
    }
    if (k === "class") this.className = String(v);
    if (k === "type") this.type = String(v);
    if (k === "value") this.value = String(v);
    if (k === "open") this.open = true;
    if (k.startsWith("data-")) {
      const camel = k.slice(5).replace(
        /-([a-z])/g,
        (_, ch) => ch.toUpperCase()
      );
      this.dataset[camel] = String(v);
    }
  }
  getAttribute(k) {
    return Object.prototype.hasOwnProperty.call(this.attributes, k)
      ? this.attributes[k]
      : null;
  }
  appendChild(ch) {
    ch.parentNode = this;
    this.children.push(ch);
    if (ch.id) byId.set(ch.id, ch);
    const regDesc = (n) => {
      for (const c of n.children) {
        if (c.id) byId.set(c.id, c);
        regDesc(c);
      }
    };
    regDesc(ch);
    if (this.tagName === "SELECT" && ch.tagName === "OPTION" && !this.value) {
      this.value = ch.value || ch.getAttribute("value") || "";
    }
    return ch;
  }
  contains(target) {
    if (target === this) return true;
    return this.children.some((c) => c.contains && c.contains(target));
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.preventDefault = ev.preventDefault || (() => {});
    ev.stopPropagation = ev.stopPropagation || (() => {});
    ev.stopImmediatePropagation = ev.stopImmediatePropagation || (() => {});
    for (const fn of (this.listeners[ev.type] || [])) fn(ev);
  }
  click() {
    if (this.disabled) return;
    if (this.tagName === "INPUT" && this.type === "checkbox") {
      this.checked = !this.checked;
      this.dispatchEvent({ type: "change", target: this });
      return;
    }
    if (this.tagName === "INPUT" && this.type === "radio") {
      this.checked = true;
      this.dispatchEvent({ type: "change", target: this });
      return;
    }
    this.dispatchEvent({ type: "click", target: this });
  }
  focus() { document.activeElement = this; }
  setPointerCapture() {}
  getBoundingClientRect() {
    return {
      width: this._rectW,
      height: this._rectH,
      top: 0,
      left: 0,
      right: this._rectW,
      bottom: this._rectH,
    };
  }
  getContext() { return fakeCtx; }
  toDataURL() { return "data:image/png;base64,AA=="; }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  querySelectorAll(sel) {
    const all = [];
    const walk = (node) => {
      for (const ch of node.children) { all.push(ch); walk(ch); }
    };
    walk(this);
    return all.filter((el) => matchesSingle(el, sel));
  }
}

const fakeCtx = new Proxy({}, {
  get(t, prop) {
    if (prop === "getContext" || prop === "then") return undefined;
    if (prop === "createRadialGradient" || prop === "createLinearGradient") {
      return () => ({ addColorStop() {} });
    }
    if (prop === "measureText") {
      return (txt) => ({ width: String(txt || "").length * 7 });
    }
    if (!(prop in t)) t[prop] = () => {};
    return t[prop];
  },
  set(t, prop, val) { t[prop] = val; return true; }
});

const rootDocEl = new FakeElement("html");
const bodyEl = new FakeElement("body");
rootDocEl.appendChild(bodyEl);

function matchesSingle(el, sel) {
  sel = sel.trim();
  if (sel === "button") return el.tagName === "BUTTON";
  if (sel === "option") return el.tagName === "OPTION";
  if (sel === "style") return el.tagName === "STYLE";
  if (sel === "label") return el.tagName === "LABEL";
  if (sel === "tr") return el.tagName === "TR";
  if (sel === "input,select,textarea") {
    return ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName);
  }
  if (sel.startsWith("#")) return el.id === sel.slice(1);
  if (sel.startsWith("[data-bg]")) return el.dataset.bg !== undefined;
  if (sel.startsWith(".")) {
    const cls = sel.slice(1).split("[")[0];
    const hasCls = (el.className || "").split(/\s+/).includes(cls);
    if (!hasCls) return false;
    if (sel.includes("[data-view]")) return el.dataset.view !== undefined;
    return true;
  }
  return false;
}

const tagRx =
  /<(div|span|button|canvas|input|select|textarea|label|style)\b([^>]*)>/gi;
let m;
let viewGroupEl = null;
let isoChipsEl = null;
let wsRailEl = null;
let charStageEl = null;
let compStageEl = null;
while ((m = tagRx.exec(html)) !== null) {
  const el = new FakeElement(m[1]);
  const attrRx = /([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g;
  let am;
  while ((am = attrRx.exec(m[2])) !== null) {
    const k = am[1];
    const v = am[2] !== undefined ? am[2] : "";
    if (k === "checked") el.checked = true;
    else if (k === "disabled") el.disabled = true;
    else if (k === "type") el.type = v;
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v);
  }
  bodyEl.appendChild(el);
  if (el.id === "xm-view-buttons") viewGroupEl = el;
  if (el.id === "xm-iso-chips") isoChipsEl = el;
  if (el.id === "xm-workspace-rail") wsRailEl = el;
  if (el.id === "xm-char-canvas-wrap") charStageEl = el;
  if (el.id === "xm-composer-wrap") compStageEl = el;
  if (el.dataset.view !== undefined && viewGroupEl) viewGroupEl.appendChild(el);
  if (el.dataset.isoShade !== undefined && isoChipsEl) {
    isoChipsEl.appendChild(el);
  }
  if (el.dataset.workspace !== undefined && wsRailEl) {
    wsRailEl.appendChild(el);
  }
  if (el.id === "xm-char-canvas" && charStageEl) charStageEl.appendChild(el);
  if (el.id === "xm-composer-canvas" && compStageEl) {
    compStageEl.appendChild(el);
  }
}

const fontStyleMatch = html.match(
  /<style id="xm-font-style">([\s\S]*?)<\/style>/i
);
if (fontStyleMatch && byId.get("xm-font-style")) {
  byId.get("xm-font-style").textContent = fontStyleMatch[1];
}

let lastBlobText = "";
global.window = {
  innerWidth: 1366,
  innerHeight: 840,
  devicePixelRatio: 1,
  listeners: {},
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  },
  dispatchEvent(ev) {
    ev.preventDefault = ev.preventDefault || (() => {});
    ev.stopImmediatePropagation = ev.stopImmediatePropagation || (() => {});
    for (const fn of (this.listeners[ev.type] || [])) fn(ev);
  },
  matchMedia: () => ({ matches: false }),
  requestAnimationFrame: (cb) => { cb(); return 1; },
  cancelAnimationFrame: () => {},
};
global.window.self = global.window;
global.window.top = global.window;
global.requestAnimationFrame = global.window.requestAnimationFrame;
global.cancelAnimationFrame = global.window.cancelAnimationFrame;
global.navigator = {
  maxTouchPoints: 0,
  clipboard: { writeText: async () => {} },
};
global.ResizeObserver = class { observe() {} disconnect() {} };
global.MutationObserver = class { observe() {} disconnect() {} };
global.Image = class {
  constructor() { this.naturalWidth = 320; this.naturalHeight = 200; }
  set src(v) {
    this._src = v;
    this.complete = true;
    if (this.onload) this.onload();
  }
};
global.Blob = class {
  constructor(parts) {
    this.parts = parts;
    lastBlobText = parts.join("");
  }
};
global.URL = { createObjectURL: () => "blob:xm-m6-export" };

global.document = {
  documentElement: rootDocEl,
  body: bodyEl,
  activeElement: bodyEl,
  listeners: {},
  getElementById(id) { return byId.get(id) || null; },
  createElement(tag) { return new FakeElement(tag); },
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  },
  querySelectorAll(sel) {
    if (sel.includes(" ")) {
      const [pSel, cSel] = sel.split(/\s+/, 2);
      const p = byId.get(pSel.replace(/^#/, ""));
      return p ? p.querySelectorAll(cSel) : [];
    }
    return bodyEl.querySelectorAll(sel);
  },
};
"""


def test_m6_template_bundling_aria_mobile_css_and_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks M6 template bundling, ARIA attributes, mobile CSS, & Tutorial."""
    assert "templates/studio_composer_engine.js" in (
        interactive._EDITOR_JS_ASSETS
    )
    assert "templates/studio_composer_ui.js" in interactive._EDITOR_JS_ASSETS

    html_doc = interactive.build_interactive_html(
        "aspirin.xyz",
        samples=interactive.build_playground_scenes(),
    )
    single_html = interactive.build_interactive_html("aspirin.xyz")
    assert len(single_html.encode("utf-8")) < int(1.6 * 1024 * 1024)
    assert "xkcd Script" not in single_html
    assert html_doc.lower().count("</script>") == 1

    for token in (
        'id="xm-help-toggle"',
        'aria-controls="xm-help-modal"',
        'id="xm-help-modal" role="dialog" aria-modal="true"',
        'id="xm-ws-tab-character" role="tab" aria-selected="false"',
        'id="xm-ws-tab-composer" role="tab" aria-selected="false"',
        'id="xm-char-canvas"',
        'id="xm-composer-canvas"',
        'role="application"',
        'aria-label="WYSIWYG Figure and Comic Composition Canvas"',
        'id="xm-comp-mode-canvas"',
        'id="xm-comp-mode-stack"',
        'id="xm-comp-stack-editor"',
        'id="xm-comp-raster-input"',
        "renderStructureToSubCanvas",
        "renderStructureToSubSVG",
        "XMStudioCharacterUI",
        "XMStudioComposerUI",
        ".xm-help-modal",
        "min-height: 44px;",
        "min-width: 44px;",
    ):
        assert token in html_doc, f"Missing M6 token: {token}"

    # Verify studio_composer_engine.js is bundled when present
    orig_reader = interactive._read_optional_template

    def fake_with_engine(rel_path: str) -> str:
        if rel_path == "templates/studio_composer_engine.js":
            return "window.__XM_M6_ENGINE_SENTINEL__ = 42;"
        return orig_reader(rel_path)

    monkeypatch.setattr(
        interactive, "_read_optional_template", fake_with_engine
    )
    with_eng_html = interactive.build_interactive_html("nacl.cif")
    assert "__XM_M6_ENGINE_SENTINEL__" in with_eng_html

    def fake_with_full_engine(rel_path: str) -> str:
        if rel_path == "templates/studio_composer_engine.js":
            return (
                "window.XMComposerEngine = {"
                "ComposerSessionJS: function(){},"
                "renderCompositionCanvasJS: function(){},"
                "exportCompositionSVGJS: function(){return '<svg/>';}"
                "};"
            )
        return orig_reader(rel_path)

    monkeypatch.setattr(
        interactive, "_read_optional_template", fake_with_full_engine
    )
    dedup_html = interactive.build_interactive_html("aspirin.xyz")
    assert len(dedup_html.encode("utf-8")) < (
        len(single_html.encode("utf-8")) - 28_000
    )

    # Docs: _toc.yml, playground.md, and Tutorial 16 MyST compliance
    toc_yml = (REPO_ROOT / "book" / "_toc.yml").read_text(encoding="utf-8")
    assert "tutorials/16_storytelling_comics_and_studio_composition" in toc_yml

    playground_md = (REPO_ROOT / "book" / "playground.md").read_text(
        encoding="utf-8"
    )
    for pg_tok in (
        "Character & Props",
        "Figure & Comic Composer",
        "7-Joint FK Sliders",
        "Panel & Card Stack Editor",
        "[Imported Raster — Locked Aspect]",
    ):
        assert pg_tok in playground_md

    tut16_path = (
        REPO_ROOT
        / "book"
        / "tutorials"
        / "16_storytelling_comics_and_studio_composition.md"
    )
    assert tut16_path.is_file()
    tut16 = tut16_path.read_text(encoding="utf-8")
    assert "> [!" not in tut16, "Tutorial 16 must use MyST ::: admonitions"
    assert ":::{tip}" in tut16
    assert ":::{note}" in tut16
    for tut_tok in (
        "create_vertical_explainer",
        "create_storyboard",
        "plot_comic_strip",
        "ScrollCard",
        "5. Character & Props",
        "6. Figure & Comic Composer",
        ".xkcdmc.json",
        "xm.load_project",
        "xm.project_to_python",
    ):
        assert tut_tok in tut16

    py_blocks = re.findall(r"```python\n(.*?)```", tut16, flags=re.S)
    assert len(py_blocks) >= 4
    for blk in py_blocks:
        for line in blk.splitlines():
            assert len(line) <= 80, f"Tutorial 16 line > 80 cols: {line!r}"
        ast.parse(blk)


def test_headless_workspace5_character_studio_fk_icons_presets_and_exports(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies WS5 17 chars, 29 poses, FK sliders, 21 props, 18 icons & SVG."""
    matplotlib.use("Agg")
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m6_ws5.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m6_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const WS = global.window.XMStudioWorkspacesUI;
const CH = global.window.XMStudioCharacterUI;
const CP = global.window.XMStudioComposerUI;

document.getElementById("xm-ws-tab-character").click();
const activeWs5 = WS.getActiveWorkspace();

const auditLabels = (containerId, prefix) => {
  const pane = document.getElementById(containerId);
  const bad = [];
  const labels = pane.querySelectorAll("label");
  for (const c of pane.querySelectorAll("input,select,textarea")) {
    const hasAria = Boolean(c.getAttribute("aria-label"));
    const hasFor = labels.some((l) => l.getAttribute("for") === c.id);
    if (!c.id || (!hasAria && !hasFor)) {
      bad.push(`${prefix}:${c.id || c.tagName}`);
    }
  }
  return bad;
};

const charCount = document.getElementById("xm-char-select")
  .querySelectorAll("option").length;
const poseCount = document.getElementById("xm-char-pose")
  .querySelectorAll("option").length;
const exprCount = document.getElementById("xm-char-expression")
  .querySelectorAll("option").length;
const hairCount = document.getElementById("xm-char-hair")
  .querySelectorAll("option").length - 1;
const accCount = document.getElementById("xm-char-accessory")
  .querySelectorAll("option").length - 1;
const clothCount = document.getElementById("xm-char-clothing")
  .querySelectorAll("option").length - 1;
const lPropCount = document.getElementById("xm-char-left-prop")
  .querySelectorAll("option").length - 1;
const rPropCount = document.getElementById("xm-char-right-prop")
  .querySelectorAll("option").length - 1;
const unlabeledRig = auditLabels("xm-ws-inspector-character", "rig");

// Select scientist, pose, props, and tweak 7-joint FK sliders
const charSel = document.getElementById("xm-char-select");
charSel.value = "spectroscopist";
charSel.dispatchEvent({ type: "change", target: charSel });

const fkTorso = document.getElementById("xm-fk-torso-lean");
fkTorso.value = "14";
fkTorso.dispatchEvent({ type: "input", target: fkTorso });
const fkRElbow = document.getElementById("xm-fk-r-elbow");
fkRElbow.value = "42";
fkRElbow.dispatchEvent({ type: "input", target: fkRElbow });
const fkPyWithJoints = CH.buildCharacterPythonSnippet();

// Save reusable character preset, then Reset Pose and recall preset!
const pNameInp = document.getElementById("xm-char-preset-name");
pNameInp.value = "Tilted Beamline Lead";
pNameInp.dispatchEvent({ type: "input", target: pNameInp });
document.getElementById("xm-char-save-preset").click();
const savedPresetId = CH.getState().activePresetId;

document.getElementById("xm-char-reset-pose").click();
const pyAfterReset = CH.buildCharacterPythonSnippet();
document.getElementById(`xm-char-preset-chip-${savedPresetId}`).click();
const pyAfterPresetRecall = CH.buildCharacterPythonSnippet();

// Keyboard 'F' flip facing on #xm-char-canvas
const charCanvas = document.getElementById("xm-char-canvas");
const facingBefore = CH.getState().spec.facing;
charCanvas.dispatchEvent({ type: "keydown", key: "F" });
const facingAfter = CH.getState().spec.facing;

const charSvgClassic = CH.exportActiveCharacterSVG();
B.setThemeState({ preset: "dark_chalk", precise: true });
CH.refreshWorkspace5();
const charSvgDark = CH.exportActiveCharacterSVG();

// Switch to 18-Icon Preview mode, audit labels, SVG & Python
document.getElementById("xm-char-mode-icons").click();
const iconCount = document.getElementById("xm-char-icon-select")
  .querySelectorAll("option").length;
const unlabeledIcons = auditLabels("xm-ws-inspector-character", "icons");
document.getElementById("xm-char-icon-chip-xrd").click();
const iconSvg = CH.exportActiveCharacterSVG();
const iconPy = CH.buildCharacterPythonSnippet();

// Switch back to Character Rig & click "Insert into Composer ->"
document.getElementById("xm-char-mode-rig").click();
const nodesBeforeInsert = CP.getSession().getNodes().length;
document.getElementById("xm-char-act-insert").click();
const wsAfterInsert = WS.getActiveWorkspace();
const nodesAfterInsert = CP.getSession().getNodes().length;

process.stdout.write(JSON.stringify({
  activeWs5,
  charCount,
  poseCount,
  exprCount,
  hairCount,
  accCount,
  clothCount,
  lPropCount,
  rPropCount,
  iconCount,
  unlabeledRig,
  unlabeledIcons,
  fkPyWithJoints,
  pyAfterReset,
  pyAfterPresetRecall,
  facingBefore,
  facingAfter,
  charSvgClassic,
  charSvgDark,
  iconSvg,
  iconPy,
  nodesBeforeInsert,
  wsAfterInsert,
  nodesAfterInsert,
}));
"""
    )
    drv_path = tmp_path / "run_m6_ws5.js"
    drv_path.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(drv_path), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["activeWs5"] == "character"
    assert out["charCount"] == 17
    assert out["poseCount"] == 29
    assert out["exprCount"] == 10
    assert out["hairCount"] == 8
    assert out["accCount"] == 8
    assert out["clothCount"] == 6
    assert out["lPropCount"] == 21
    assert out["rPropCount"] == 21
    assert out["iconCount"] == 18
    assert out["unlabeledRig"] == []
    assert out["unlabeledIcons"] == []

    assert "joints={" in out["fkPyWithJoints"]
    assert '"torso_lean_deg": 14' in out["fkPyWithJoints"]
    assert "joints={" not in out["pyAfterReset"]
    assert '"torso_lean_deg": 14' in out["pyAfterPresetRecall"]
    assert out["facingBefore"] != out["facingAfter"]

    for svg_txt in (
        out["charSvgClassic"],
        out["charSvgDark"],
        out["iconSvg"],
    ):
        root_el = ET.fromstring(svg_txt)  # noqa: S314
        assert root_el.tag.endswith("svg")
        assert "@font-face" in svg_txt
        assert "Patrick Hand" in svg_txt

    _assert_valid_xm_snippet(out["fkPyWithJoints"])
    _assert_valid_xm_snippet(out["iconPy"])
    exec(compile(out["fkPyWithJoints"], "<char_fk_py>", "exec"), {})  # noqa: S102
    exec(compile(out["iconPy"], "<icon_py>", "exec"), {})  # noqa: S102
    plt.close("all")

    assert out["wsAfterInsert"] == "composer"
    assert out["nodesAfterInsert"] == out["nodesBeforeInsert"] + 1


def test_headless_workspace6_composer_templates_tools_mobile_and_project_sync(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies WS6 7 templates, 9 tools, shortcuts, mobile stack, & .xkcdmc."""
    matplotlib.use("Agg")
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m6_ws6.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m6_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const ED = global.window.XMStudioEditorUI;
const WS = global.window.XMStudioWorkspacesUI;
const CP = global.window.XMStudioComposerUI;

// 1. Edit 3D Silicon crystal in M3 & verify live 3D sub-canvas / sub-SVG bridge
const siIdx = B.getSamples().findIndex(
  (s) => s.source_sample === "si_diamond.cif"
);
B.selectSampleByIndex(siIdx);
ED.runSessionOp("substitute_sites", { targets: [0], new_symbol: "Ge" });
const subStats = B.renderStructureToSubCanvas(
  document.getElementById("xm-canvas").getContext("2d"),
  { x: 10, y: 10, width: 200, height: 150 },
  { pxPerAngstrom: 14.5 }
);
const subSvgFrag = B.renderStructureToSubSVG(
  { x: 10, y: 10, width: 200, height: 150 },
  { pxPerAngstrom: 14.5 }
);

// 2. Cycle all 7 Composer templates (including variable/frameless Comic Strip)
WS.setActiveWorkspace("composer");
const templateReports = [];
for (const tpl of CP.getTemplates()) {
  const tSel = document.getElementById("xm-comp-template");
  tSel.value = tpl.id;
  tSel.dispatchEvent({ type: "change", target: tSel });
  if (tpl.id === "comic_strip_3p") {
    const rInp = document.getElementById("xm-comp-comic-ratios");
    rInp.value = "1.0, 1.3, 0.9";
    rInp.dispatchEvent({ type: "change", target: rInp });
  }
  templateReports.push({
    id: tpl.id,
    nodeCount: CP.getSession().getNodes().length,
    svg: CP.exportActiveBoardSVG(),
    py: CP.buildActiveComposerPython(),
  });
}

// 3. Reset to Graphical Abstract & invoke all 9 Insert toolbar operations
CP.applyTemplate("graphical_abstract");
const nStart = CP.getSession().getNodes().length;
for (const btnId of [
  "xm-comp-add-3d",
  "xm-comp-add-2d",
  "xm-comp-add-char",
  "xm-comp-add-eq",
  "xm-comp-add-arrow",
  "xm-comp-add-scroll",
  "xm-comp-add-icon",
  "xm-comp-add-colorbar",
]) {
  document.getElementById(btnId).click();
}
CP.importRasterDataUri(
  "tem_inset.png",
  "data:image/png;base64,AA==",
  640,
  480
);
const nAfterInserts = CP.getSession().getNodes().length;
const inspectorBadgeTxt =
  document.getElementById("xm-ws-inspector-composer").textContent;

// 4. Keyboard shortcuts: Arrow 1mm, Shift+Arrow 5mm, Ctrl+D, Ctrl+G, Undo/Redo
const compCanvas = document.getElementById("xm-composer-canvas");
const leadId = CP.getSession().getSelectedIds()[0];
const x0 = CP.getSession().getNode(leadId).x_mm;
const y0 = CP.getSession().getNode(leadId).y_mm;
compCanvas.dispatchEvent({ type: "keydown", key: "ArrowRight" });
const dxArrow = CP.getSession().getNode(leadId).x_mm - x0;
compCanvas.dispatchEvent({
  type: "keydown", key: "ArrowDown", shiftKey: true,
});
const dyShiftArrow = CP.getSession().getNode(leadId).y_mm - y0;

compCanvas.dispatchEvent({ type: "keydown", key: "d", ctrlKey: true });
const nAfterDup = CP.getSession().getNodes().length;
compCanvas.dispatchEvent({ type: "keydown", key: "z", ctrlKey: true });
const nAfterUndo = CP.getSession().getNodes().length;
compCanvas.dispatchEvent({
  type: "keydown", key: "z", ctrlKey: true, shiftKey: true,
});
const nAfterRedo = CP.getSession().getNodes().length;
compCanvas.dispatchEvent({ type: "keydown", key: "]" });
const cycledId = CP.getSession().getSelectedIds()[0];
compCanvas.dispatchEvent({ type: "keydown", key: "Delete" });
const nAfterDel = CP.getSession().getNodes().length;

// Group & Align first 2 panels + unlock physical scale -> gui_only_transforms
const sciPanels = CP.getSession().getNodes()
  .filter((n) => n.kind === "scientific_panel");
CP.getSession().selectNodes([sciPanels[0].node_id, sciPanels[1].node_id]);
compCanvas.dispatchEvent({ type: "keydown", key: "g", ctrlKey: true });
const groupedId = CP.getSession().getNode(sciPanels[0].node_id).group_id;
document.getElementById("xm-align-top").click();
const alignedTopMatch = (
  CP.getSession().getNode(sciPanels[0].node_id).y_mm ===
  CP.getSession().getNode(sciPanels[1].node_id).y_mm
);

CP.getSession().selectNodes([sciPanels[0].node_id]);
CP.refreshWorkspace6();
document.getElementById("xm-insp-phys-scale").click();
const physWarnShown = Boolean(
  document.getElementById("xm-insp-gui-scale-warn")
);
const pyWithGuiWarn = CP.buildActiveComposerPython();

// 5. Mobile 320x568 + DPR=4 memory cap (<= 4096) & Panel/Card Stack Editor
global.window.innerWidth = 320;
global.window.innerHeight = 568;
global.window.devicePixelRatio = 4;
const wrapEl = document.getElementById("xm-composer-wrap");
wrapEl._rectW = 2000;
wrapEl._rectH = 1800;
CP.refreshWorkspace6();
const cappedBackW = compCanvas.width;
const cappedBackH = compCanvas.height;

document.getElementById("xm-comp-mode-stack").click();
const stackCardsCount = document.getElementById("xm-comp-stack-editor")
  .querySelectorAll(".xm-stack-card").length;
const unlabeled6 = [];
for (const cid of ["xm-ws-inspector-composer", "xm-comp-stack-editor"]) {
  const box = document.getElementById(cid);
  const lbls = box.querySelectorAll("label");
  for (const c of box.querySelectorAll("input,select,textarea")) {
    const hasAria = Boolean(c.getAttribute("aria-label"));
    const hasFor = lbls.some((l) => l.getAttribute("for") === c.id);
    if (!c.id || (!hasAria && !hasFor)) unlabeled6.push(`${cid}:${c.id}`);
  }
}
document.getElementById("xm-stack-item-0-down").click();
document.getElementById("xm-comp-mode-canvas").click();

// 6. Workspace 4 .xkcdmc.json Save/Open Round-Trip + XMComposerEngine Hook
const savedProj = WS.buildProjectObject();
const savedJson = JSON.stringify(savedProj);
CP.applyTemplate("talk_slide_16x9");
WS.openProjectFromJSON(savedJson);
const restoredTpl = CP.getSession().template;
const restoredNodeCount = CP.getSession().getNodes().length;

let engineHookCalls = 0;
global.window.XMComposerEngine = {
  exportCompositionSVGJS(sess, opts) {
    engineHookCalls += 1;
    const sub = opts.renderStructurePanelSVG({
      x: 0, y: 0, width: 120, height: 90,
    });
    return `<svg xmlns="http://www.w3.org/2000/svg">${sub}</svg>`;
  },
};
const hookedSvg = CP.exportActiveBoardSVG();

process.stdout.write(JSON.stringify({
  subFormula: subStats.formula,
  subPxPerA: subStats.pxPerA,
  subSvgFrag,
  templateReports,
  nStart,
  nAfterInserts,
  inspectorBadgeTxt,
  dxArrow,
  dyShiftArrow,
  nAfterDup,
  nAfterUndo,
  nAfterRedo,
  cycledChanged: cycledId !== leadId,
  nAfterDel,
  groupedId: Boolean(groupedId),
  alignedTopMatch,
  physWarnShown,
  pyWithGuiWarn,
  cappedBackW,
  cappedBackH,
  stackCardsCount,
  unlabeled6,
  savedProj,
  restoredTpl,
  restoredNodeCount,
  engineHookCalls,
  hookedSvg,
}));
"""
    )
    drv_path = tmp_path / "run_m6_ws6.js"
    drv_path.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(drv_path), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert "Ge" in out["subFormula"]
    assert out["subPxPerA"] == pytest.approx(14.5)
    ET.fromstring(  # noqa: S314
        f'<svg xmlns="http://www.w3.org/2000/svg">{out["subSvgFrag"]}</svg>'
    )

    assert len(out["templateReports"]) == 7
    for rep in out["templateReports"]:
        assert rep["nodeCount"] >= 4, rep["id"]
        root_svg = ET.fromstring(rep["svg"])  # noqa: S314
        assert root_svg.tag.endswith("svg")
        assert "@font-face" in rep["svg"]
        _assert_valid_xm_snippet(rep["py"])
        exec(compile(rep["py"], f"<{rep['id']}_py>", "exec"), {})  # noqa: S102
        plt.close("all")

    assert out["nAfterInserts"] == out["nStart"] + 9
    assert "[Imported Raster — Locked Aspect]" in out["inspectorBadgeTxt"]
    assert out["dxArrow"] == pytest.approx(1.0)
    assert out["dyShiftArrow"] == pytest.approx(5.0)
    assert out["nAfterDup"] == out["nAfterInserts"] + 1
    assert out["nAfterUndo"] == out["nAfterInserts"]
    assert out["nAfterRedo"] == out["nAfterInserts"] + 1
    assert out["cycledChanged"] is True
    assert out["nAfterDel"] == out["nAfterInserts"]
    assert out["groupedId"] is True
    assert out["alignedTopMatch"] is True
    assert out["physWarnShown"] is True
    assert "# NOTE [GUI-ONLY OPERATION]:" in out["pyWithGuiWarn"]
    _assert_valid_xm_snippet(out["pyWithGuiWarn"])

    assert out["cappedBackW"] <= 4096
    assert out["cappedBackH"] <= 4096
    assert out["stackCardsCount"] == out["nAfterDel"]
    assert out["unlabeled6"] == []

    assert out["restoredTpl"] == "graphical_abstract"
    assert out["restoredNodeCount"] == out["nAfterDel"]
    assert len(out["savedProj"]["raster_imports"]) >= 1
    assert len(out["savedProj"]["gui_only_transforms"]) >= 2

    # Round-trip saved Composer .xkcdmc.json into Python xm.load_project!
    proj_path = tmp_path / "composer_board.xkcdmc.json"
    proj_path.write_text(
        json.dumps(out["savedProj"], indent=2), encoding="utf-8"
    )
    loaded_proj = xm.load_project(proj_path)
    with pytest.warns(xm.ProjectReproducibilityWarning):
        proj_py = xm.project_to_python(loaded_proj)
    _assert_valid_xm_snippet(proj_py)

    assert out["engineHookCalls"] == 1
    ET.fromstring(out["hookedSvg"])  # noqa: S314


def test_headless_integrated_help_drawer_escape_and_focus_return(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies #xm-help-toggle modal open, tabs, Escape close & focus."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m6_help.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m6_node_dom_harness()
        + "\n"
        + script
        + r"""
const CP = global.window.XMStudioComposerUI;
const helpBtn = document.getElementById("xm-help-toggle");
const modal = document.getElementById("xm-help-modal");

helpBtn.focus();
helpBtn.click();
const openAfterClick = CP.isHelpOpen();
const expandedAttr = helpBtn.getAttribute("aria-expanded");
const hiddenAttrOpen = modal.getAttribute("aria-hidden");
const wsGuideTxt = modal.textContent;

document.getElementById("xm-help-tab-science").click();
const sciConventionsTxt = modal.textContent;

document.getElementById("xm-help-tab-shortcuts").click();
const shortcutRows = document.getElementById("xm-help-shortcuts-table")
  .querySelectorAll("tr").length;

global.window.dispatchEvent({ type: "keydown", key: "Escape" });
const openAfterEsc = CP.isHelpOpen();
const hiddenAttrClosed = modal.getAttribute("aria-hidden");
const focusReturned = document.activeElement === helpBtn;

process.stdout.write(JSON.stringify({
  openAfterClick,
  expandedAttr,
  hiddenAttrOpen,
  wsGuideTxt,
  sciConventionsTxt,
  shortcutRows,
  openAfterEsc,
  hiddenAttrClosed,
  focusReturned,
}));
"""
    )
    drv_path = tmp_path / "run_m6_help.js"
    drv_path.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(drv_path), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["openAfterClick"] is True
    assert out["expandedAttr"] == "true"
    assert out["hiddenAttrOpen"] == "false"
    assert "6. Figure & Comic Composer" in out["wsGuideTxt"]
    assert "Patrick Hand" in out["sciConventionsTxt"]
    assert "XM_COMMERCIAL_SAFE=1" in out["sciConventionsTxt"]
    assert "validateStructureJS" in out["sciConventionsTxt"]
    assert out["shortcutRows"] >= 10
    assert out["openAfterEsc"] is False
    assert out["hiddenAttrClosed"] == "true"
    assert out["focusReturned"] is True


def test_browser_xkcdmc_all_7_templates_presets_m3_ops_and_python_exec(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies WS5 preset + M3 ops + all 7 WS6 templates round-trip & exec."""
    matplotlib.use("Agg")
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m6_all7.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m6_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const ED = global.window.XMStudioEditorUI;
const WS = global.window.XMStudioWorkspacesUI;
const CH = global.window.XMStudioCharacterUI;
const CP = global.window.XMStudioComposerUI;

// 1. Edit M3 structure (2 operations)
const siIdx = B.getSamples().findIndex(
  (s) => s.source_sample === "si_diamond.cif"
);
B.selectSampleByIndex(siIdx);
ED.runSessionOp("substitute_sites", { targets: [0], new_symbol: "Ge" });
ED.runSessionOp("substitute_sites", { targets: [1], new_symbol: "Sn" });

// 2. Configure & save custom Character Preset in WS5, then Insert into Composer
WS.setActiveWorkspace("character");
const pInp = document.getElementById("xm-char-preset-name");
pInp.value = "Doped Si Presenter";
pInp.dispatchEvent({ type: "input", target: pInp });
const savedPresetId = CH.saveCurrentCharacterPreset();
const presetsBefore = CH.getState().presets.length;
document.getElementById("xm-char-act-insert").click();

// 3. Export .xkcdmc.json for all 7 templates (+ rich composition on last)
const projects = {};
for (const tpl of CP.getTemplates()) {
  CP.applyTemplate(tpl.id);
  if (tpl.id === "lab_workflow") {
    document.getElementById("xm-comp-add-3d").click();
    document.getElementById("xm-comp-add-2d").click();
    document.getElementById("xm-comp-add-eq").click();
    document.getElementById("xm-comp-add-scroll").click();
  }
  projects[tpl.id] = WS.buildProjectObject();
}

// 4. Wipe presets, switch template, reset M3 ops, then reload lab_workflow JSON
CH.getState().presets.splice(1);
CP.applyTemplate("graphical_abstract");
ED.getSession().reset();
const opsAfterReset = (ED.getSession().history || []).length;

WS.openProjectFromJSON(JSON.stringify(projects.lab_workflow));
const opsRestored = (ED.getSession().history || []).length;
const presetsRestored = CH.getState().presets.some(
  (p) => p.id === savedPresetId && p.name === "Doped Si Presenter"
);
const tplRestored = CP.getSession().template;

process.stdout.write(JSON.stringify({
  presetsBefore,
  opsAfterReset,
  opsRestored,
  presetsRestored,
  tplRestored,
  projects,
}));
"""
    )
    drv_path = tmp_path / "run_m6_all7.js"
    drv_path.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(drv_path), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["opsAfterReset"] == 0
    assert out["opsRestored"] == 2
    assert out["presetsRestored"] is True
    assert out["tplRestored"] == "lab_workflow"

    for tpl_id, proj_dict in out["projects"].items():
        p_path = tmp_path / f"{tpl_id}.xkcdmc.json"
        p_path.write_text(json.dumps(proj_dict, indent=2), encoding="utf-8")
        proj = xm.load_project(p_path)
        py_code = xm.project_to_python(proj)
        assert "xm_explainer" not in py_code
        _assert_valid_xm_snippet(py_code)
        exec(compile(py_code, f"<{tpl_id}_xkcdmc>", "exec"), {})  # noqa: S102
        plt.close("all")
