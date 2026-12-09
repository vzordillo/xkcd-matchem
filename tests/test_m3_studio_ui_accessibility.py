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
"""Milestone 3 tests for Structure & Defect Studio UI, ARIA, & 3D picking."""

from __future__ import annotations

import ast
import json
import pathlib
import shutil
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.core import structure
from xkcd_matchem.render import interactive


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _find_node_binary() -> str | None:
    found = shutil.which("node")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(cand).is_file():
            return cand
    return None


def _extract_payload(html_doc: str) -> dict[str, Any]:
    marker = "const PAYLOAD = "
    start = html_doc.index(marker) + len(marker)
    end = html_doc.index(";\n  const ELEM_TABLE", start)
    return json.loads(html_doc[start:end])  # type: ignore[no-any-return]


def _extract_script(html_doc: str) -> str:
    start = html_doc.index("<script>") + len("<script>")
    end = html_doc.index("</script>", start)
    return html_doc[start:end]


def _build_m3_node_dom_harness() -> str:
    """Builds a lightweight Node DOM harness supporting M3 Studio UI trees."""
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
    this.textContent = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.selectedIndex = 0;
    this.width = 960;
    this.height = 640;
    this.classList = new FakeClassList(this);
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
  if (el.dataset.view !== undefined && viewGroupEl) viewGroupEl.appendChild(el);
  if (el.dataset.isoShade !== undefined && isoChipsEl) {
    isoChipsEl.appendChild(el);
  }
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
global.URL = { createObjectURL: () => "blob:xm-export" };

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


def test_m3_template_assembly_payload_and_editor_field_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies 118-element payload, disordered fields, & optional bundling."""
    disordered = structure.AtomsData(
        symbols=["Fe", "O"],
        positions=np.array([[0.0, 0.0, 0.0], [2.1, 2.1, 2.1]]),
        cell=np.eye(3) * 4.2,
        pbc=(True, True, True),
        site_ids=np.array([10, 25], dtype=np.int64),
        selective_dynamics=np.array([[True, False, True], [True, True, True]]),
        metadata={"site_species": [{"Fe": 0.5, "Mn": 0.5}, {"O": 1.0}]},
        occupancies=np.array([1.0, 1.0]),
    )
    ser = interactive.serialize_structure(disordered)
    assert ser["site_ids"] == [10, 25]
    assert ser["selective_dynamics"] == [
        [True, False, True],
        [True, True, True],
    ]
    assert ser["site_species"] == [{"Fe": 0.5, "Mn": 0.5}, {"O": 1.0}]

    html_doc = interactive.build_interactive_html(disordered)
    assert "__XM_EDITOR_CSS__" not in html_doc
    assert "__XM_EDITOR_JS__" not in html_doc
    assert html_doc.lower().count("</script>") == 1

    payload = _extract_payload(html_doc)
    assert "spacegroups_table" in payload
    ptable = payload["periodic_table"]
    assert len(ptable) == 118
    assert [el["z"] for el in ptable] == list(range(1, 119))
    coords = {(el["row"], el["col"]) for el in ptable}
    assert len(coords) == 118

    # Graceful fallback when optional template assets are missing
    orig_reader = interactive._read_optional_template

    def fake_missing(rel_path: str) -> str:
        if rel_path == "templates/viewer.html":
            return orig_reader(rel_path)
        return ""

    monkeypatch.setattr(interactive, "_read_optional_template", fake_missing)
    minimal_html = interactive.build_interactive_html("si_diamond.cif")
    assert "<!DOCTYPE html>" in minimal_html
    assert minimal_html.lower().count("</script>") == 1


def test_m3_dom_aria_contracts_wcag_targets_and_playground_docs() -> None:
    """Checks static ARIA roles, >=44px CSS touch rules, and playground.md."""
    html_doc = interactive.build_interactive_html(
        "si_diamond.cif",
        samples=interactive.build_playground_scenes(),
    )

    for token in (
        'id="xm-editor-toolbar"',
        'role="tablist" aria-label="Studio Workspace Mode"',
        'id="xm-mode-explore" role="tab" aria-selected="true"',
        'id="xm-mode-edit" role="tab" aria-selected="false"',
        'id="xm-btn-undo"',
        'id="xm-btn-redo"',
        'id="xm-btn-reset-pristine"',
        'id="xm-btn-split-diff" aria-pressed="false"',
        'id="xm-btn-multiselect" aria-pressed="false"',
        'id="xm-btn-box-select" aria-pressed="false"',
        'id="xm-btn-clear-sel"',
        'id="xm-editor-pane" role="tabpanel"',
        'id="xm-explore-pane" role="tabpanel"',
        'id="xm-ptable-modal" role="dialog" aria-modal="true"',
        'id="xm-split-diff-badge" role="status" aria-live="polite"',
        'id="xm-rep-mode-badge"',
        "window.XMStudioBridge = studioBridge",
        "window.XMStudioEditorUI = editorAPI",
        ".xm-pt-cell",
        "min-width: 44px;",
        "min-height: 44px;",
    ):
        assert token in html_doc, f"Missing expected M3 token: {token}"

    playground_md = (REPO_ROOT / "book" / "playground.md").read_text(
        encoding="utf-8"
    )
    for doc_token in (
        "Open Full-Screen Interactive Studio",
        'class="xm-studio-iframe"',
        "Build & Edit Structure",
        "Atoms & Sites",
        "Cell & Slab",
        "Doping & Defects",
        "Validate & Export",
        "118-Element",
        "Split Diff",
        "ExportFidelityReport",
        "xm.relax_structure",
    ):
        assert doc_token in playground_md, (
            f"Missing in playground.md: {doc_token}"
        )


def test_m3_headless_3d_picking_ghost_lineage_ptable_tabs_and_exports(
    tmp_path: pathlib.Path,
) -> None:
    """Executes M3 Studio UI end-to-end in Node across all 4 editing tabs."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_html = tmp_path / "m3_studio.html"
    interactive.export_interactive_html(
        studio_html, include_bundled_samples=True
    )
    script = _extract_script(studio_html.read_text(encoding="utf-8"))

    driver_js = (
        _build_m3_node_dom_harness()
        + "\n"
        + script
        + r"""
const B = global.window.XMStudioBridge;
const UI = global.window.XMStudioEditorUI;
const canvas = document.getElementById("xm-canvas");

// 0. Default Scene #1 (water_homo.cube) & multi-frame sn2_neb.xyz frame 4
document.getElementById("xm-mode-edit").click();
UI.selectSites([0]);
UI.runSessionOp("substitute_sites", { targets: [0], new_symbol: "S" });
const cubeEditedPos = B.getBaseData().positions.map((r) => r.slice());
const cubeEditedPy = document.getElementById("xm-py-preview").value;

const samples = B.getSamples();
const nebIdx = samples.findIndex((s) => s.source_sample === "sn2_neb.xyz");
const sampleSel = document.getElementById("xm-sample-select");
sampleSel.value = String(nebIdx);
sampleSel.dispatchEvent({ type: "change", target: sampleSel });
const trajSlider = document.getElementById("xm-traj-slider");
trajSlider.value = "4";
trajSlider.dispatchEvent({ type: "input", target: trajSlider });
UI.runSessionOp("substitute_sites", { targets: [0], new_symbol: "Br" });
const nebEditedPos = B.getBaseData().positions.map((r) => r.slice());
const nebEditedPy = document.getElementById("xm-py-preview").value;

// Verify 2H-MoS2 has 6 Mo-S bonds (0 spurious Mo-Mo self-image spikes)
const mos2Idx = samples.findIndex((s) => s.source_sample === "mos2_2h.poscar");
sampleSel.value = String(mos2Idx);
sampleSel.dispatchEvent({ type: "change", target: sampleSel });
const mos2BondCount = B.getBaseData().bonds.length;

// Select Rock-Salt NaCl (8 canonical sites + 19 periodic boundary ghosts)
const naclIdx = samples.findIndex((s) => s.source_sample === "nacl.cif");
sampleSel.value = String(naclIdx);
sampleSel.dispatchEvent({ type: "change", target: sampleSel });

// Audit dynamic form controls across all 4 tabs for id + aria-label / label-for
const unlabeledControls = [];
for (const tabId of ["sites", "cell", "defects", "export"]) {
  UI.setActiveTab(tabId);
  const panel = document.getElementById(`xm-ed-panel-${tabId}`);
  const ctrls = panel.querySelectorAll("input,select,textarea");
  for (const c of ctrls) {
    if (!c.id) {
      unlabeledControls.push(`${tabId}:missing-id:${c.tagName}`);
      continue;
    }
    const hasAria = Boolean(c.getAttribute("aria-label"));
    const hasFor = bodyEl.children.some(
      (n) => n.getAttribute && n.getAttribute("for") === c.id
    ) || panel.querySelectorAll(".xm-ed-field").some(
      (n) => n.getAttribute("for") === c.id
    ) || panel.querySelectorAll(".xm-ed-radio-label").some(
      (n) => n.getAttribute("for") === c.id
    ) || panel.querySelectorAll(".xm-ed-check-inline").some(
      (n) => n.getAttribute("for") === c.id
    );
    if (!hasAria && !hasFor) {
      unlabeledControls.push(`${tabId}:unlabeled:${c.id}`);
    }
  }
}

UI.setActiveTab("sites");

// 1. Click periodic boundary ghost (<5px travel) -> canonical site
const proj = B.getProjection();
let ghostRenderIdx = -1;
for (let k = 0; k < proj.nAtoms; k++) {
  if (proj.siteMeta[k] && proj.siteMeta[k].isBoundaryGhost) {
    ghostRenderIdx = k;
    break;
  }
}
const gx = proj.screenX[ghostRenderIdx];
const gy = proj.screenY[ghostRenderIdx];
canvas.dispatchEvent({
  type: "pointerdown", pointerId: 1, clientX: gx, clientY: gy,
  pointerType: "mouse",
});
canvas.dispatchEvent({
  type: "pointerup", pointerId: 1, clientX: gx + 1, clientY: gy + 1,
  pointerType: "mouse",
});
const ghostStatus = document.getElementById("xm-status").textContent;
const ghostSelAfterTap = UI.getSelectedSiteIds();
const ghostHighlightObj = UI.getUIState().ghostHighlight;

// 2. Touchscreen Multi-Select + 2/3/4-site live geometric measurements
UI.selectSites([0, 1]);
const meas2 = UI.computeSelectionMeasurement();
UI.selectSites([0, 1, 2]);
const meas3 = UI.computeSelectionMeasurement();
UI.selectSites([0, 1, 2, 3]);
const meas4 = UI.computeSelectionMeasurement();

// 3. Keyboard: ] cycle, Delete vacancy, Ctrl+Z undo, Ctrl+Shift+Z redo
window.dispatchEvent({ type: "keydown", key: "]" });
const selAfterBracket = UI.getSelectedSiteIds();
window.dispatchEvent({ type: "keydown", key: "Delete" });
const countAfterDelete = B.getBaseData().symbols.length;
window.dispatchEvent({ type: "keydown", key: "z", ctrlKey: true });
const countAfterUndo = B.getBaseData().symbols.length;
window.dispatchEvent({
  type: "keydown", key: "Z", ctrlKey: true, shiftKey: true,
});
const countAfterRedo = B.getBaseData().symbols.length;
document.getElementById("xm-btn-reset-pristine").click();
const countAfterReset = B.getBaseData().symbols.length;

// 4. 118-Element Periodic Table modal, search, Escape focus return & pick
UI.selectSites([0]);
UI.setActiveTab("sites");
const subTrigger = document.getElementById("xm-ed-btn-substitute");
subTrigger.focus();
subTrigger.click();
const modalOpen1 = UI.getUIState().ptableOpen;
const ptableCellCount = document.getElementById("xm-ptable-modal")
  .querySelectorAll(".xm-pt-cell").length;
window.dispatchEvent({ type: "keydown", key: "Escape" });
const modalClosedEsc = !UI.getUIState().ptableOpen;
const focusReturned = document.activeElement === subTrigger;

subTrigger.click();
document.getElementById("xm-pt-el-K").click();
const sym0AfterPtable = B.getBaseData().symbols[0];
document.getElementById("xm-btn-reset-pristine").click();

// 5. Tab 2: Preserve Cartesian vs Fractional cell edit + (sqrt3 x sqrt3)R30
UI.setActiveTab("cell");
const posBeforeCartScale = B.getBaseData().positions[1].slice();
document.getElementById("xm-ed-scale-cart").click();
const cellAInp = document.getElementById("xm-ed-cell-a");
cellAInp.value = "7.50";
document.getElementById("xm-ed-apply-cellpar").click();
const posAfterCartScale = B.getBaseData().positions[1].slice();
const cartPreserved = Math.hypot(
  posAfterCartScale[0] - posBeforeCartScale[0],
  posAfterCartScale[1] - posBeforeCartScale[1],
  posAfterCartScale[2] - posBeforeCartScale[2]
) < 1e-12;
document.getElementById("xm-btn-reset-pristine").click();
UI.setActiveTab("cell");
document.getElementById("xm-ed-sc-rt3").click();
document.getElementById("xm-ed-build-supercell").click();
const countAfterRt3 = B.getBaseData().symbols.length;

// 6. Tab 3: Seeded sublattice alloy doping + Voronoi interstitials
UI.setActiveTab("defects");
document.getElementById("xm-ed-apply-doping").click();
const dopingRep = UI.getLastDopingReport();
document.getElementById("xm-ed-find-voids").click();
const nVoids = UI.getUIState().interstitialCandidates.length;
document.getElementById("xm-ed-insert-interstitial").click();
const countAfterInterstitial = B.getBaseData().symbols.length;

// Toggle Selective dynamics Tx=false on site 0 to test Python JSON parity
UI.runSessionOp("set_selective_dynamics", {
  site_ids: [0],
  mask: [false, true, true],
});

// Export clean atomistic session JSON & Python code BEFORE schematic mode
const atomisticSessionJson = UI.exportStructureString("session", false);
const editedPySnippet = document.getElementById("xm-py-preview").value;

// Switch to Schematic mode & apply Volterra dislocation -> block DFT
document.getElementById("xm-ed-rep-schematic").click();
document.getElementById("xm-ed-btn-dislocation").click();
const repBadgeTxt = document.getElementById("xm-rep-mode-badge").textContent;
UI.setActiveTab("export");
const valRep = UI.getLastValidationReport();
const poscarFidBlocked = valRep.representationMode === "schematic" &&
  !UI.exportStructureString("session", false).includes("__invalid__");
let poscarExportThrew = false;
try {
  UI.exportStructureString("poscar", false);
} catch (_) {
  poscarExportThrew = true;
}
const cifExportText = UI.exportStructureString("cif", false);
const relaxPyText = UI.buildRelaxationSnippetText();

// 7. Synchronized Pristine vs. Modified Split View & SVG parity
UI.selectSites([0, 1, 2, 3]);
document.getElementById("xm-btn-split-diff").click();
const diffBadgeEl = document.getElementById("xm-split-diff-badge");
const splitDiffDesktop = diffBadgeEl.textContent;
const splitSvgText = B.exportSVGString();
const fidReportTxt =
  document.getElementById("xm-ed-fidelity-report").textContent;
global.window.innerWidth = 375;
B.requestRender();
const splitActiveMobile = B.getSplitDiffState().enabled;

// 8. Round-trip import of exported .session.json & in-memory CIF upload codegen
UI.importFileText("restored.session.json", atomisticSessionJson);
const countAfterSessionImport = B.getBaseData().symbols.length;
const restoredPos = B.getBaseData().positions.map((r) => r.slice());
const restoredCell = B.getBaseData().cell.map((r) => r.slice());
const cleanCifFromRestored = UI.exportStructureString("cif", false);
UI.importFileText("browser_custom_upload.cif", cleanCifFromRestored);
UI.selectSites([0]);
window.dispatchEvent({ type: "keydown", key: "Delete" });
const uploadedEditedPos = B.getBaseData().positions.map((r) => r.slice());
const uploadedEditedCell = B.getBaseData().cell.map((r) => r.slice());
const uploadedPySnippet = document.getElementById("xm-py-preview").value;

process.stdout.write(JSON.stringify({
  unlabeledControls,
  ghostRenderIdx,
  ghostStatus,
  ghostSelCount: ghostSelAfterTap.length,
  ghostHasHighlight: Boolean(ghostHighlightObj),
  meas2Kind: meas2 && meas2.kind,
  meas2Val: meas2 && meas2.value,
  meas3Kind: meas3 && meas3.kind,
  meas3Val: meas3 && meas3.value,
  meas4Kind: meas4 && meas4.kind,
  selAfterBracketLen: selAfterBracket.length,
  countAfterDelete,
  countAfterUndo,
  countAfterRedo,
  countAfterReset,
  modalOpen1,
  ptableCellCount,
  modalClosedEsc,
  focusReturned,
  sym0AfterPtable,
  cartPreserved,
  countAfterRt3,
  dopingHasDenom: Boolean(
    dopingRep && (
      dopingRep.concentration_denominator ||
      dopingRep.concentrationDenominator
    )
  ),
  nVoids,
  countAfterInterstitial,
  countAfterSessionImport,
  restoredPos,
  restoredCell,
  uploadedEditedPos,
  uploadedEditedCell,
  uploadedPySnippet,
  atomisticSessionJson,
  editedPySnippet,
  repBadgeTxt,
  poscarFidBlocked,
  poscarExportThrew,
  hasCifLoop: cifExportText.includes("_atom_site_fract_x"),
  relaxPyText,
  cubeEditedPos,
  cubeEditedPy,
  nebEditedPos,
  nebEditedPy,
  mos2BondCount,
  splitSvgText,
  fidReportTxt,
  splitDiffDesktop,
  splitActiveMobile,
}));
"""
    )
    driver_file = tmp_path / "run_m3_ui_test.js"
    driver_file.write_text(driver_js, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(studio_html)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["unlabeledControls"] == []
    assert out["ghostRenderIdx"] >= 0
    assert "Resolved periodic image -> canonical site #" in out["ghostStatus"]
    assert out["ghostSelCount"] == 1
    assert out["ghostHasHighlight"] is True

    assert out["meas2Kind"] == "distance"
    assert out["meas2Val"] > 2.0
    assert out["meas3Kind"] == "angle"
    assert 0.0 < out["meas3Val"] <= 180.0
    assert out["meas4Kind"] == "dihedral"

    assert out["selAfterBracketLen"] == 1
    assert out["countAfterDelete"] == 7
    assert out["countAfterUndo"] == 8
    assert out["countAfterRedo"] == 7
    assert out["countAfterReset"] == 8

    assert out["modalOpen1"] is True
    assert out["ptableCellCount"] == 118
    assert out["modalClosedEsc"] is True
    assert out["focusReturned"] is True
    assert out["sym0AfterPtable"] == "K"
    assert out["cartPreserved"] is True

    assert out["countAfterRt3"] == 24
    assert out["dopingHasDenom"] is True
    assert out["nVoids"] >= 1
    assert out["countAfterInterstitial"] == 25
    assert out["countAfterSessionImport"] == 25

    assert "Schematic" in out["repBadgeTxt"]
    assert out["poscarFidBlocked"] is True
    assert out["poscarExportThrew"] is True
    assert out["hasCifLoop"] is True
    assert "ΔN=" in out["splitDiffDesktop"]
    assert out["splitActiveMobile"] is True
    assert out["mos2BondCount"] == 12  # 2 Mo x 6 Mo-S bonds = 12 (0 Mo-Mo!)

    # Verify Split-Diff SVG export is valid XML with both panes & selection tags
    ET.fromstring(out["splitSvgText"])  # noqa: S314
    assert "PRISTINE" in out["splitSvgText"]
    assert "MODIFIED" in out["splitSvgText"]
    assert "#059669" in out["splitSvgText"] or "#34D399" in out["splitSvgText"]
    assert ">4</text>" in out["splitSvgText"]

    # Verify blocked schematic report does not duplicate blockReason sentence
    assert out["fidReportTxt"].count("Schematic") == 1

    # Verify exported Session JSON (incl. set_selective_dynamics) replays in Py!
    py_session = xm.StructureSession.from_json(out["atomisticSessionJson"])
    assert len(py_session.current_atoms) == 25
    assert py_session.current_atoms.selective_dynamics is not None
    assert list(py_session.current_atoms.selective_dynamics[0]) == [
        False,
        True,
        True,
    ]
    ast.parse(py_session.to_python_code())

    # Verify cube Scene #1 & trajectory frame #4 Copy Python execute < 1e-12 A!
    for py_key, pos_key in (
        ("cubeEditedPy", "cubeEditedPos"),
        ("nebEditedPy", "nebEditedPos"),
    ):
        c_lines = out[py_key].splitlines()
        c_cut = next(
            i for i, ln in enumerate(c_lines) if ln.startswith("cam = ")
        )
        c_ns: dict[str, Any] = {}
        exec("\n".join(c_lines[:c_cut]), c_ns, c_ns)  # noqa: S102
        np.testing.assert_allclose(
            c_ns["atoms"].positions,
            np.asarray(out[pos_key], dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        )

    # Verify generated Python snippets execute with < 1e-12 A parity!
    for snippet_key, pos_key, cell_key in (
        ("editedPySnippet", "restoredPos", "restoredCell"),
        ("uploadedPySnippet", "uploadedEditedPos", "uploadedEditedCell"),
    ):
        snippet = out[snippet_key]
        for line in snippet.splitlines():
            assert len(line) <= 80, f"{snippet_key} line > 80 cols: {line!r}"
        ast.parse(snippet)
        # Strip final xm.plot_* figure call so test runs without opening figures
        exec_lines = snippet.splitlines()
        cut_idx = next(
            i for i, ln in enumerate(exec_lines) if ln.startswith("cam = ")
        )
        ns: dict[str, Any] = {}
        exec("\n".join(exec_lines[:cut_idx]), ns, ns)  # noqa: S102
        exec_atoms = ns["atoms"]
        assert isinstance(exec_atoms, structure.AtomsData)
        np.testing.assert_allclose(
            exec_atoms.positions,
            np.asarray(out[pos_key], dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        )
        assert exec_atoms.cell is not None
        np.testing.assert_allclose(
            exec_atoms.cell,
            np.asarray(out[cell_key], dtype=np.float64),
            atol=1e-12,
            rtol=0.0,
        )
    bad_call = 'xm.load("browser_custom_upload.cif")'
    assert bad_call not in out["uploadedPySnippet"]
    assert "xm.AtomsData(" in out["uploadedPySnippet"]
    ast.parse("import xkcd_matchem as xm\n" + out["relaxPyText"])
    assert "xm.relax_structure(" in out["relaxPyText"]
    for line in out["relaxPyText"].splitlines():
        assert len(line) <= 80, f"Relaxation line > 80 cols: {line!r}"
