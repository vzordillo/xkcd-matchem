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
"""Milestone 5 tests for Multi-Workspace Studio Shell, 2D Plots, & Projects."""

from __future__ import annotations

import ast
import inspect
import json
import pathlib
import re
import shutil
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.data import scattering
from xkcd_matchem.render import _interactive_payload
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


def _extract_payload(html_doc: str) -> dict[str, Any]:
    """Extracts and parses the embedded JSON ``PAYLOAD`` from Studio HTML."""
    marker = "const PAYLOAD = "
    start = html_doc.index(marker) + len(marker)
    end = html_doc.index(";\n  const ELEM_TABLE", start)
    return json.loads(html_doc[start:end])  # type: ignore[no-any-return]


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


def _build_m5_node_dom_harness() -> str:
    """Builds a lightweight Node DOM harness supporting M1/M3/M5 UI trees."""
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
    this.selectedIndex = 0;
    this.width = 960;
    this.height = 600;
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
    if (this.id === "xm-traj-sparkline" || this.id === "xm-traj-spark-wrap") {
      return {
        width: 800, height: 100, top: 0, left: 0, right: 800, bottom: 100,
      };
    }
    return {
      width: 960, height: 600, top: 0, left: 0, right: 960, bottom: 600,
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
    if (prop === "createRadialGradient") {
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
  if (el.dataset.view !== undefined && viewGroupEl) viewGroupEl.appendChild(el);
  if (el.dataset.isoShade !== undefined && isoChipsEl) {
    isoChipsEl.appendChild(el);
  }
  if (el.dataset.workspace !== undefined && wsRailEl) {
    wsRailEl.appendChild(el);
  }
}

// Populate #xm-font-style textContent from actual <style id="xm-font-style">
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
global.Blob = class {
  constructor(parts) {
    this.parts = parts;
    lastBlobText = parts.join("");
  }
};
global.URL = { createObjectURL: () => "blob:xm-m5-export" };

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


def test_cromer_mann_payload_accuracy_bundling_and_optional_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies 9-param Cromer-Mann payload, bundle size, & fallback safety."""
    cm = _interactive_payload.build_cromer_mann_payload()
    assert set(cm) == set(scattering.CROMER_MANN_TABLE)
    assert len(cm) == 102

    compact_json = json.dumps(cm, separators=(",", ":"))
    assert 5_000 <= len(compact_json.encode("utf-8")) <= 10_500

    s_grid = np.array([0.0, 0.18, 0.45, 0.85, 1.15], dtype=np.float64)
    s2 = np.square(s_grid)
    for sym, coeffs in cm.items():
        assert len(coeffs) == 9
        a_vec = np.asarray(coeffs[:4], dtype=np.float64)
        b_vec = np.asarray(coeffs[4:8], dtype=np.float64)
        c_val = float(coeffs[8])
        approx = c_val + np.sum(a_vec * np.exp(-b_vec * s2[:, None]), axis=-1)
        exact = scattering.atomic_form_factor(sym, s_grid)
        assert float(np.max(np.abs(approx - exact))) < 2e-4, sym

    html_doc = interactive.build_interactive_html("aspirin.xyz")
    assert len(html_doc.encode("utf-8")) < int(1.6 * 1024 * 1024)
    assert html_doc.lower().count("</script>") == 1
    for placeholder in (
        "__XM_TITLE__",
        "__XM_FONT_CSS__",
        "__XM_FONT_FAMILY__",
        "__XM_EDITOR_CSS__",
        "__XM_PAYLOAD__",
        "__XM_EDITOR_JS__",
    ):
        assert placeholder not in html_doc
    assert "window.XM_CROMER_MANN = PAYLOAD.cromer_mann" in html_doc
    assert "window.XM_FONT_CSS = embeddedFontCss" in html_doc

    payload = _extract_payload(html_doc)
    assert payload["cromer_mann"]["Na"] == cm["Na"]
    assert payload["cromer_mann"]["Si"] == cm["Si"]
    assert payload["cromer_mann"]["Lr"] == cm["Lr"]

    # Graceful fallback when optional M3/M4/M5 JS/CSS templates are absent
    orig_reader = interactive._read_optional_template

    def fake_missing(rel_path: str) -> str:
        if rel_path == "templates/viewer.html":
            return orig_reader(rel_path)
        return ""

    monkeypatch.setattr(interactive, "_read_optional_template", fake_missing)
    minimal_html = interactive.build_interactive_html("nacl.cif")
    assert "<!DOCTYPE html>" in minimal_html
    assert minimal_html.lower().count("</script>") == 1


def test_m5_dom_aria_wcag_mobile_css_and_playground_docs() -> None:
    """Checks workspace tablist ARIA, mobile >=60% stage rules, & docs."""
    html_doc = interactive.build_interactive_html(
        "si_diamond.cif",
        samples=interactive.build_playground_scenes(),
    )

    for token in (
        'id="xm-workspace-rail" role="tablist" aria-label="Studio Workspaces"',
        'id="xm-ws-tab-structure" role="tab" aria-selected="true"',
        'id="xm-ws-tab-plots2d" role="tab" aria-selected="false"',
        'id="xm-ws-tab-trajectory" role="tab" aria-selected="false"',
        'id="xm-ws-tab-project" role="tab" aria-selected="false"',
        'id="xm-btn-live-xrd"',
        'id="xm-plot2d-canvas"',
        'role="img"',
        'id="xm-traj-sparkline"',
        'role="slider"',
        'id="xm-ws-stage-project"',
        'id="xm-ws-inspector-plots2d"',
        'id="xm-ws-inspector-trajectory"',
        'id="xm-ws-inspector-project"',
        "XMStudioWorkspacesUI",
        ".xm-ws-tab",
        "min-height: 44px;",
        "min-width: 44px;",
    ):
        assert token in html_doc, f"Missing expected M5 token: {token}"

    # Verify every static <input>, <select>, and <textarea> is labeled
    control_tags = re.findall(
        r"<(?:input|select|textarea)\b[^>]*>", html_doc, flags=re.IGNORECASE
    )
    for tag in control_tags:
        id_match = re.search(r'\bid="([^"]+)"', tag)
        assert id_match is not None, f"Control missing id: {tag}"
        cid = id_match.group(1)
        has_aria = 'aria-label="' in tag
        has_for = f'for="{cid}"' in html_doc
        is_checkbox = 'type="checkbox"' in tag
        assert has_aria or has_for or is_checkbox, (
            f"Unlabeled static control #{cid}: {tag}"
        )

    playground_md = (REPO_ROOT / "book" / "playground.md").read_text(
        encoding="utf-8"
    )
    for doc_token in (
        "3D Structure & Defects",
        "2D Plots & Spectra",
        "Trajectories & Animations",
        "Project (.xkcdmc.json)",
        "Live Powder XRD ->",
        'schema_version = "1.0"',
        "100% Offline Browser Studio",
        "Optional Local Python",
        "Patrick Hand",
        "SIL Open Font License 1.1",
        "gui_only_transforms",
        "xm.load_project",
        "xm.project_to_python",
    ):
        assert doc_token in playground_md, (
            f"Missing in book/playground.md: {doc_token}"
        )

    py_blocks = re.findall(r"```python\n(.*?)```", playground_md, flags=re.S)
    assert py_blocks
    for block in py_blocks:
        for line in block.splitlines():
            assert len(line) <= 80, f"playground.md line > 80 cols: {line!r}"
        ast.parse(block)


def test_headless_4_workspaces_10_plot_families_xrd_and_2d_uploads(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies Workspace 2 across all 10 plot families, live XRD, & uploads."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m5_studio.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m5_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const ED = global.window.XMStudioEditorUI;
const WS = global.window.XMStudioWorkspacesUI;

// 1. Default load is Workspace 1 ("structure"); non-periodic cube hides XRD btn
const initialWs = WS.getActiveWorkspace();
const xrdHiddenOnCube =
  document.getElementById("xm-btn-live-xrd").style.display === "none";
const hasFontCss = global.window.XM_FONT_CSS.includes("@font-face");
const cmCount = Object.keys(global.window.XM_CROMER_MANN || {}).length;

// Keyboard roving ArrowRight / ArrowLeft on #xm-workspace-rail
document.getElementById("xm-ws-tab-structure")
  .dispatchEvent({ type: "keydown", key: "ArrowRight" });
const wsAfterArrowRight = WS.getActiveWorkspace();
document.getElementById("xm-ws-tab-plots2d")
  .dispatchEvent({ type: "keydown", key: "ArrowLeft" });
const wsAfterArrowLeft = WS.getActiveWorkspace();

// 2. Select periodic NaCl -> Live Powder XRD button becomes visible
const samples = B.getSamples();
const naclIdx = samples.findIndex((s) => s.source_sample === "nacl.cif");
B.selectSampleByIndex(naclIdx);
const xrdShownOnNaCl =
  document.getElementById("xm-btn-live-xrd").style.display !== "none";

// Click "Live Powder XRD ->" and inspect Cu Ka vs Mo Ka & M3 K-doping shift
document.getElementById("xm-btn-live-xrd").click();
const wsAfterLiveXrd = WS.getActiveWorkspace();
const cuSpec = WS.buildActivePlot2DSpec();
const cuMaxPeak2Theta = cuSpec.sticks.slice()
  .sort((a, b) => b.y - a.y)[0].x;

const xrdSrcSel = document.getElementById("xm-plot2d-xrd-source");
xrdSrcSel.value = "MoKa";
xrdSrcSel.dispatchEvent({ type: "change", target: xrdSrcSel });
const moSpec = WS.buildActivePlot2DSpec();
const moMaxPeak2Theta = moSpec.sticks.slice()
  .sort((a, b) => b.y - a.y)[0].x;

// Reset back to Cu Ka, then lattice-expand NaCl in M3 -> Bragg 2theta shifts
xrdSrcSel.value = "CuKa";
xrdSrcSel.dispatchEvent({ type: "change", target: xrdSrcSel });
WS.setActiveWorkspace("structure");
ED.runSessionOp("apply_strain", { strain: [0.06, 0.06, 0.06, 0, 0, 0] });
document.getElementById("xm-btn-live-xrd").click();
const strainedSpec = WS.buildActivePlot2DSpec();
const strainedPeak2Theta = strainedSpec.sticks.slice()
  .sort((a, b) => b.y - a.y)[0].x;
ED.getSession().reset();

// 3. Cycle all 10 plot families (& sub-modes), auditing labels, ARIA, SVG, & Py
const unlabeled2D = [];
const familyReports = [];
const checkInspectorLabels = (tagPrefix) => {
  const pane = document.getElementById("xm-ws-inspector-plots2d");
  const ctrls = pane.querySelectorAll("input,select,textarea");
  const labels = pane.querySelectorAll("label");
  for (const c of ctrls) {
    if (!c.id) {
      unlabeled2D.push(`${tagPrefix}:missing-id:${c.tagName}`);
      continue;
    }
    const hasAria = Boolean(c.getAttribute("aria-label"));
    const hasFor = labels.some((l) => l.getAttribute("for") === c.id);
    if (!hasAria && !hasFor) unlabeled2D.push(`${tagPrefix}:unlabeled:${c.id}`);
  }
};

const variants = [
  ["xrd", null, null],
  ["spectrum", null, null],
  ["nmr", null, null],
  ["xps", null, null],
  ["bands_dos", null, null],
  ["cohp_phonons", "xm-plot2d-cohp-mode", "cohp"],
  ["cohp_phonons", "xm-plot2d-cohp-mode", "phonons"],
  ["electrochem", "xm-plot2d-echem-mode", "cv"],
  ["electrochem", "xm-plot2d-echem-mode", "tafel"],
  ["electrochem", "xm-plot2d-echem-mode", "battery"],
  ["electrochem", "xm-plot2d-echem-mode", "dqdv"],
  ["thermo", "xm-plot2d-thermo-mode", "eos"],
  ["thermo", "xm-plot2d-thermo-mode", "hull_2d"],
  ["thermo", "xm-plot2d-thermo-mode", "volcano"],
  ["thermo", "xm-plot2d-thermo-mode", "defect_formation"],
  ["reaction", null, null],
  ["parity", null, null],
];

for (const [famId, subSelId, subVal] of variants) {
  const famSel = document.getElementById("xm-plot2d-family");
  famSel.value = famId;
  famSel.dispatchEvent({ type: "change", target: famSel });
  if (subSelId && subVal) {
    const sEl = document.getElementById(subSelId);
    sEl.value = subVal;
    sEl.dispatchEvent({ type: "change", target: sEl });
  }
  checkInspectorLabels(`${famId}:${subVal || "default"}`);
  const canvas2d = document.getElementById("xm-plot2d-canvas");
  canvas2d.dispatchEvent({ type: "keydown", key: "ArrowRight" });
  const aria = canvas2d.getAttribute("aria-label") || "";
  const sciNote = document.getElementById("xm-plot2d-sci-note").textContent;
  const svg = WS.exportActivePlot2DSVG();
  const py = document.getElementById("xm-py-preview").value;
  familyReports.push({
    key: `${famId}:${subVal || "default"}`,
    ariaLen: aria.length,
    sciNoteLen: sciNote.length,
    svg,
    py,
  });
}

// Dark theme + Precise mode SVG check
B.setThemeState({ preset: "blueprint", precise: true });
WS.refreshWorkspace2();
const blueprintPreciseSvg = WS.exportActivePlot2DSVG();
const blueprintPrecisePy = WS.buildPlot2DPythonSnippet();

// 4. Local 2D dataset parsers (.csv, .json, .xvg, band.yaml, DOSCAR)
const parsedCsv = WS.parse2DDatasetText(
  "custom_ir.csv",
  "wavenumber,absorbance\n1000,0.2\n1500,0.9\n2000,0.3\n"
);
const parsedJson = WS.parse2DDatasetText(
  "custom.json",
  JSON.stringify({ x: [1, 2, 3], y: [4, 9, 16], title: "JSON Curve" })
);
const parsedXvg = WS.parse2DDatasetText(
  "gyrate.xvg",
  '@ xaxis label "Time (ps)"\n@ yaxis label "Rg (nm)"\n0.0 1.42\n5.0 1.39\n'
);
const parsedYaml = WS.parse2DDatasetText(
  "band.yaml",
  "phonon:\n- distance: 0.0\n  band:\n  - frequency: 0.0\n" +
  "- distance: 0.5\n  band:\n  - frequency: 8.4\n"
);
const parsedDoscar = WS.parse2DDatasetText(
  "DOSCAR",
  "1 1 0 0\n10.0 1.0 1.0 1.0 0.5\n300.0\nCAR\nSi\n" +
  "10.0 -10.0 3 5.250 1.0\n4.250 1.80 1.80\n5.250 0.00 1.80\n6.250 2.10 3.90\n"
);

process.stdout.write(JSON.stringify({
  initialWs,
  xrdHiddenOnCube,
  hasFontCss,
  cmCount,
  wsAfterArrowRight,
  wsAfterArrowLeft,
  xrdShownOnNaCl,
  wsAfterLiveXrd,
  cuMaxPeak2Theta,
  moMaxPeak2Theta,
  strainedPeak2Theta,
  unlabeled2D,
  familyCount: WS.getPlotFamilies().length,
  familyReports,
  blueprintPreciseSvg,
  blueprintPrecisePy,
  parsedCounts: [
    parsedCsv.x.length,
    parsedJson.x.length,
    parsedXvg.x.length,
    parsedYaml.x.length,
    parsedDoscar.x.length,
  ],
  doscarShiftedZero: parsedDoscar.x[1],
}));
"""
    )
    driver_file = tmp_path / "run_m5_ws2.js"
    driver_file.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["initialWs"] == "structure"
    assert out["xrdHiddenOnCube"] is True
    assert out["hasFontCss"] is True
    assert out["cmCount"] == 102
    assert out["wsAfterArrowRight"] == "plots2d"
    assert out["wsAfterArrowLeft"] == "structure"
    assert out["xrdShownOnNaCl"] is True
    assert out["wsAfterLiveXrd"] == "plots2d"

    # NaCl (200) reflection: Cu Ka ~31.7 deg; Mo Ka compresses to ~14.4 deg;
    # +6% tensile lattice expansion shifts Cu Ka peak to lower 2theta (~29.9).
    assert 31.0 <= out["cuMaxPeak2Theta"] <= 32.5
    assert 13.8 <= out["moMaxPeak2Theta"] <= 15.2
    assert out["strainedPeak2Theta"] < out["cuMaxPeak2Theta"] - 1.0

    assert out["unlabeled2D"] == []
    assert out["familyCount"] == 10
    assert len(out["familyReports"]) == 17

    for rep in out["familyReports"]:
        assert rep["ariaLen"] >= 40, rep["key"]
        assert rep["sciNoteLen"] >= 60, rep["key"]
        root_svg = ET.fromstring(rep["svg"])  # noqa: S314
        assert root_svg.tag.endswith("svg")
        assert "@font-face" in rep["svg"]
        assert "Patrick Hand" in rep["svg"]
        _assert_valid_xm_snippet(rep["py"])

    ET.fromstring(out["blueprintPreciseSvg"])  # noqa: S314
    assert 'data-preset="blueprint"' in out["blueprintPreciseSvg"]
    assert "precise=True" in out["blueprintPrecisePy"]
    _assert_valid_xm_snippet(out["blueprintPrecisePy"])

    assert out["parsedCounts"] == [3, 3, 2, 2, 3]
    assert out["doscarShiftedZero"] == pytest.approx(0.0)


def test_headless_workspace3_sparkline_2d_to_3d_seeking_and_codegen(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies Workspace 3 2D-to-3D sparkline seeking, orbit, & codegen."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m5_ws3.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m5_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const WS = global.window.XMStudioWorkspacesUI;

// Start on static NaCl crystal -> switch to Workspace 3
const naclIdx = B.getSamples().findIndex((s) => s.source_sample === "nacl.cif");
B.selectSampleByIndex(naclIdx);
WS.setActiveWorkspace("trajectory");
const staticBannerShown = Boolean(
  document.getElementById("xm-ws3-static-banner")
);
const azBeforeOrbit = B.getState().azimuth;
WS.seekTrajectoryOrOrbitFrame(6); // 6 / 24 = +90 deg turntable seek
const azAfterOrbitSeek = B.getState().azimuth;
const orbitPy = document.getElementById("xm-py-preview").value;

// Click 1-click "SN2 Reaction Path ->" button
document.getElementById("xm-ws3-load-sn2").click();
const metrics = WS.computeTrajectoryMetrics();

// Click & drag on #xm-traj-sparkline to seek 3D viewport to TS frame #4 (idx 4)
// Sparkline layout: cssW=800, padL=48, padR=16 => pw=736; midpoint x = 48 + 368
const spark = document.getElementById("xm-traj-sparkline");
spark.dispatchEvent({
  type: "pointerdown", pointerId: 1, clientX: 48 + 368, clientY: 50,
});
const frameAtMidClick = B.getState().frameIdx;
const posAtMid = B.getBaseData().positions[0].slice();

// Drag pointer right to product frame #8 (x = 48 + 736 = 784)
spark.dispatchEvent({
  type: "pointermove", pointerId: 1, clientX: 784, clientY: 50,
});
spark.dispatchEvent({ type: "pointerup", pointerId: 1 });
const frameAtEndDrag = B.getState().frameIdx;
const posAtEnd = B.getBaseData().positions[0].slice();

// Keyboard Home / ArrowRight on sparkline
spark.dispatchEvent({ type: "keydown", key: "Home" });
const frameAfterHome = B.getState().frameIdx;
spark.dispatchEvent({ type: "keydown", key: "ArrowRight" });
const frameAfterRight = B.getState().frameIdx;

// Enable Ping-Pong Bounce & check RMSD / Distance metrics + Python codegen
document.getElementById("xm-ws3-pingpong").click();
const metricSel = document.getElementById("xm-ws3-metric");
metricSel.value = "rmsd";
metricSel.dispatchEvent({ type: "change", target: metricSel });
metricSel.value = "distance";
metricSel.dispatchEvent({ type: "change", target: metricSel });
const trajPy = document.getElementById("xm-py-preview").value;

// Audit Workspace 3 dynamic controls for accessible labels
const unlabeled3 = [];
const pane3 = document.getElementById("xm-ws-inspector-trajectory");
const labels3 = pane3.querySelectorAll("label");
for (const c of pane3.querySelectorAll("input,select,textarea")) {
  const hasAria = Boolean(c.getAttribute("aria-label"));
  const hasFor = labels3.some((l) => l.getAttribute("for") === c.id);
  if (!c.id || (!hasAria && !hasFor)) unlabeled3.push(c.id || c.tagName);
}

process.stdout.write(JSON.stringify({
  staticBannerShown,
  azBeforeOrbit,
  azAfterOrbitSeek,
  orbitPy,
  nFrames: metrics.nFrames,
  hasEnergies: metrics.hasEnergies,
  frameAtMidClick,
  frameAtEndDrag,
  posMoved3D: Math.hypot(
    posAtEnd[0] - posAtMid[0],
    posAtEnd[1] - posAtMid[1],
    posAtEnd[2] - posAtMid[2]
  ) > 0.05,
  frameAfterHome,
  frameAfterRight,
  trajPy,
  unlabeled3,
}));
"""
    )
    driver_file = tmp_path / "run_m5_ws3.js"
    driver_file.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["staticBannerShown"] is True
    assert out["azAfterOrbitSeek"] != pytest.approx(out["azBeforeOrbit"])
    orbit_calls = _assert_valid_xm_snippet(out["orbitPy"])
    assert "animate_orbit" in orbit_calls

    assert out["nFrames"] == 9
    assert out["hasEnergies"] is True
    assert out["frameAtMidClick"] == 4
    assert out["frameAtEndDrag"] == 8
    assert out["posMoved3D"] is True
    assert out["frameAfterHome"] == 0
    assert out["frameAfterRight"] == 1
    assert out["unlabeled3"] == []

    traj_calls = _assert_valid_xm_snippet(out["trajPy"])
    assert "animate_trajectory" in traj_calls
    assert "plot_neb" in traj_calls
    assert "ping_pong=True" in out["trajPy"]


def test_headless_workspace4_xkcdmc_json_roundtrip_and_xmplots2d_bridge(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies .xkcdmc.json round-trip (<1e-12 A + M3 ops) & XMPlots2D hook."""
    matplotlib.use("Agg")
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m5_ws4.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m5_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const ED = global.window.XMStudioEditorUI;
const WS = global.window.XMStudioWorkspacesUI;

// 1. Pick Si Diamond, apply 2 M3 edits (substitute Ge + create vacancy)
const siIdx = B.getSamples().findIndex(
  (s) => s.source_sample === "si_diamond.cif"
);
B.selectSampleByIndex(siIdx);
ED.runSessionOp("substitute_sites", { targets: [0], new_symbol: "Ge" });
ED.runSessionOp("create_vacancy", { site_id: 1 });
const editedPositions = B.getBaseData().positions.map((r) => r.slice());
const editedSymbols = B.getBaseData().symbols.slice();
B.setCamera({ azimuth: -64.5, elevation: 33.0, zoom: 1.25 });
B.setThemeState({ preset: "dark_chalk", precise: true });

// 2. Pin 2 plots from Workspace 2 into the project
WS.setActiveWorkspace("plots2d");
document.getElementById("xm-plot2d-add-project").click();
const famSel = document.getElementById("xm-plot2d-family");
famSel.value = "thermo";
famSel.dispatchEvent({ type: "change", target: famSel });
document.getElementById("xm-plot2d-add-project").click();

// 3. Inspect Workspace 4 Project & Reproducibility dashboard
WS.setActiveWorkspace("project");
const titleInp = document.getElementById("xm-proj-title");
titleInp.value = "Doped Silicon & EOS Study";
titleInp.dispatchEvent({ type: "change", target: titleInp });

const fontPolicyTxt =
  document.getElementById("xm-proj-font-policy").textContent;
const reproCleanTxt =
  document.getElementById("xm-proj-repro-audit").textContent;
const capTableRows = document.getElementById("xm-proj-cap-table")
  .querySelectorAll("tr").length;

const structManifestTxt =
  document.getElementById("xm-proj-structures-card").textContent;
const savedProj = WS.buildProjectObject();
const savedJson = JSON.stringify(savedProj);
const cleanProjectPy = WS.buildFullProjectPythonScript(savedProj);

// Audit Workspace 4 dynamic inputs for accessible labels
const unlabeled4 = [];
for (const containerId of ["xm-ws-stage-project", "xm-ws-inspector-project"]) {
  const box = document.getElementById(containerId);
  const lbls = box.querySelectorAll("label");
  for (const c of box.querySelectorAll("input,select,textarea")) {
    const hasAria = Boolean(c.getAttribute("aria-label"));
    const hasFor = lbls.some((l) => l.getAttribute("for") === c.id);
    if (!c.id || (!hasAria && !hasFor)) unlabeled4.push(c.id || c.tagName);
  }
}

// 4. Switch away to Aspirin + classic theme, then restore .xkcdmc.json!
const aspIdx = B.getSamples().findIndex(
  (s) => s.source_sample === "aspirin.xyz"
);
B.selectSampleByIndex(aspIdx);
B.setThemeState({ preset: "classic", precise: false });
WS.openProjectFromJSON(savedJson);

const restoredPositions = B.getBaseData().positions.map((r) => r.slice());
const restoredSymbols = B.getBaseData().symbols.slice();
const restoredOpsCount = (
  ED.getSession().history || ED.getSession().operations || []
).length;
const restoredPreset = B.getState().preset;
const restoredPrecise = B.getState().precise;
const restoredAzimuth = B.getState().azimuth;
const restoredSavedPlots = WS.getState().project.savedPlots.length;

// Test unsupported major schema_version >= 2.0 rejection
let rejectedV2 = false;
try {
  WS.openProjectFromObject({ schema_version: "2.0", structures: {} });
} catch (_) {
  rejectedV2 = true;
}

// Test gui_only_transforms + raster_imports provenance warning comments
const warnedProj = JSON.parse(savedJson);
warnedProj.gui_only_transforms = [{
  target_id: "scene_plot_2d_1",
  operation: "manual_pixel_crop",
  reason: "Viewport CSS crop has no Matplotlib parameter",
  params: { crop_px: [10, 10, 300, 200] },
}];
warnedProj.raster_imports = [{
  asset_id: "tem_micrograph",
  name: "tem.png",
  mime_type: "image/png",
  width_px: 512,
  height_px: 512,
  locked_aspect: true,
  data_uri_or_path: "tem.png",
}];
WS.openProjectFromObject(warnedProj);
WS.setActiveWorkspace("project");
const reproWarnTxt =
  document.getElementById("xm-proj-repro-audit").textContent;
const warnedProjectPy = WS.buildFullProjectPythonScript(warnedProj);

// 5. Verify delegation to window.XMPlots2D when Wave-2 module is present
let delegatedXrdCalls = 0;
global.window.XMPlots2D = {
  computeXRDJS(st, opts) {
    delegatedXrdCalls += 1;
    return {
      twoTheta: [20.0, 28.44, 47.30],
      intensity: [0.0, 100.0, 55.0],
      peaks: [{ twoTheta: 28.44, intensity: 100.0, hkl: [1, 1, 1] }],
    };
  },
};
const delegatedRes = WS.computeXRDUnified(B.getBaseData(), {
  wavelength: 1.5406,
});

process.stdout.write(JSON.stringify({
  fontPolicyTxt,
  reproCleanTxt,
  capTableRows,
  structManifestTxt,
  savedProj,
  cleanProjectPy,
  unlabeled4,
  editedPositions,
  restoredPositions,
  editedSymbols,
  restoredSymbols,
  restoredOpsCount,
  restoredPreset,
  restoredPrecise,
  restoredAzimuth,
  restoredSavedPlots,
  rejectedV2,
  reproWarnTxt,
  warnedProjectPy,
  delegatedXrdCalls,
  delegatedPeak: delegatedRes.peaks[0].label,
}));
"""
    )
    driver_file = tmp_path / "run_m5_ws4.js"
    driver_file.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert "Patrick Hand" in out["fontPolicyTxt"]
    assert "SIL Open Font License 1.1" in out["fontPolicyTxt"]
    assert "0 GUI-only non-API transforms" in out["reproCleanTxt"]
    assert out["capTableRows"] >= 6
    assert "2 M3 edit ops" in out["structManifestTxt"]
    assert out["unlabeled4"] == []

    proj = out["savedProj"]
    assert proj["schema_version"] == "1.0"
    assert proj["metadata"]["title"] == "Doped Silicon & EOS Study"
    assert proj["metadata"]["commercial_safe"] is True
    assert proj["theme"]["preset"] == "dark_chalk"
    assert proj["theme"]["precise_mode"] is True
    assert len(proj["structures"]) == 1
    assert len(proj["datasets"]) == 2
    assert any(
        s["kind"] == "structure_3d" and s["plot_type"] == "crystal"
        for s in proj["scenes"]
    )
    assert sum(1 for s in proj["scenes"] if s["kind"] == "plot_2d") == 2

    # Verify < 1e-12 A coordinate parity + M3 undo history restoration!
    pos_err = float(
        np.max(
            np.abs(
                np.asarray(out["editedPositions"], dtype=np.float64)
                - np.asarray(out["restoredPositions"], dtype=np.float64)
            )
        )
    )
    assert pos_err < 1e-12
    assert out["restoredSymbols"] == out["editedSymbols"]
    assert out["restoredOpsCount"] == 2
    assert out["restoredPreset"] == "dark_chalk"
    assert out["restoredPrecise"] is True
    assert out["restoredAzimuth"] == pytest.approx(-64.5)
    assert out["restoredSavedPlots"] == 2
    assert out["rejectedV2"] is True

    assert "1 gui_only_transforms" in out["reproWarnTxt"]
    assert "# NOTE [GUI-ONLY OPERATION]:" in out["warnedProjectPy"]
    assert "manual_pixel_crop" in out["warnedProjectPy"]
    assert "tem.png" in out["warnedProjectPy"]

    _assert_valid_xm_snippet(out["cleanProjectPy"])
    _assert_valid_xm_snippet(out["warnedProjectPy"])

    # Execute generated full-project Python script end-to-end in Matplotlib!
    ns: dict[str, Any] = {}
    exec(compile(out["cleanProjectPy"], "<project_py>", "exec"), ns)  # noqa: S102
    assert "atoms" in ns
    assert "ax_3d" in ns
    assert "ax" in ns
    exec_pos_err = float(
        np.max(
            np.abs(
                ns["atoms"].positions
                - np.asarray(out["editedPositions"], dtype=np.float64)
            )
        )
    )
    assert exec_pos_err < 1e-12
    plt.close("all")

    assert out["delegatedXrdCalls"] == 1
    assert out["delegatedPeak"] == "(111)"


def test_browser_xkcdmc_json_to_python_load_project_all_17_variants(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies Browser .xkcdmc.json -> xm.load_project -> project_to_python."""
    matplotlib.use("Agg")
    for sym in (
        "GuiOnlyTransform",
        "ProjectMetadata",
        "ProjectReproducibilityWarning",
        "ProjectScene",
        "ProjectTheme",
        "RasterImportAsset",
        "StudioProject",
        "load_project",
        "project_to_python",
        "save_project",
    ):
        assert hasattr(xm, sym), f"Missing xm.{sym}"
        assert hasattr(xm.io, sym), f"Missing xm.io.{sym}"

    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m5_e2e.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))
    driver_js = (
        _build_m5_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const ED = global.window.XMStudioEditorUI;
const WS = global.window.XMStudioWorkspacesUI;

const siIdx = B.getSamples().findIndex(
  (s) => s.source_sample === "si_diamond.cif"
);
B.selectSampleByIndex(siIdx);
ED.runSessionOp("substitute_sites", { targets: [0], new_symbol: "Ge" });
ED.runSessionOp("create_vacancy", { site_id: 1 });
const editedPos = B.getBaseData().positions.map((r) => r.slice());

WS.setActiveWorkspace("plots2d");
const variants = [
  ["xrd", null, null],
  ["spectrum", null, null],
  ["nmr", null, null],
  ["xps", null, null],
  ["bands_dos", null, null],
  ["cohp_phonons", "xm-plot2d-cohp-mode", "cohp"],
  ["cohp_phonons", "xm-plot2d-cohp-mode", "phonons"],
  ["electrochem", "xm-plot2d-echem-mode", "cv"],
  ["electrochem", "xm-plot2d-echem-mode", "tafel"],
  ["electrochem", "xm-plot2d-echem-mode", "battery"],
  ["electrochem", "xm-plot2d-echem-mode", "dqdv"],
  ["thermo", "xm-plot2d-thermo-mode", "eos"],
  ["thermo", "xm-plot2d-thermo-mode", "hull_2d"],
  ["thermo", "xm-plot2d-thermo-mode", "volcano"],
  ["thermo", "xm-plot2d-thermo-mode", "defect_formation"],
  ["reaction", null, null],
  ["parity", null, null],
];
for (const [famId, subSelId, subVal] of variants) {
  const famSel = document.getElementById("xm-plot2d-family");
  famSel.value = famId;
  famSel.dispatchEvent({ type: "change", target: famSel });
  if (subSelId && subVal) {
    const sEl = document.getElementById(subSelId);
    sEl.value = subVal;
    sEl.dispatchEvent({ type: "change", target: sEl });
  }
  document.getElementById("xm-plot2d-add-project").click();
}
const proj = WS.buildProjectObject();
proj.gui_only_transforms.push({
  target_id: "plot_xrd_1",
  operation: "manual_canvas_pan",
  reason: "GUI pan offset has no Matplotlib parameter",
  params: { dx_px: 12 },
});
process.stdout.write(JSON.stringify({ proj, editedPos }));
"""
    )
    drv_path = tmp_path / "run_e2e.js"
    drv_path.write_text(driver_js, encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(drv_path), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    proj_file = tmp_path / "browser_all17.xkcdmc.json"
    proj_file.write_text(
        json.dumps(out["proj"], indent=2), encoding="utf-8"
    )

    loaded = xm.load_project(proj_file)
    assert isinstance(loaded, xm.StudioProject)
    with pytest.warns(xm.ProjectReproducibilityWarning):
        py_code = xm.project_to_python(loaded)
    assert "# NOTE [GUI-ONLY OPERATION]:" in py_code
    _assert_valid_xm_snippet(py_code)

    ns: dict[str, Any] = {}
    exec(compile(py_code, "<browser_all17_py>", "exec"), ns)  # noqa: S102
    assert len(ns["scenes"]) == 18
    st_atoms = next(iter(ns["structures"].values()))
    pos_err = float(
        np.max(
            np.abs(
                st_atoms.positions
                - np.asarray(out["editedPos"], dtype=np.float64)
            )
        )
    )
    assert pos_err < 1e-12
    plt.close("all")
