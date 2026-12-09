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
"""Milestone 1 tests for 3D Studio parity, mobile bottom-sheet UX, & WCAG AA."""

from __future__ import annotations

import ast
import importlib.resources
import inspect
import json
import pathlib
import re
import shutil
import subprocess
from typing import Any

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.core import structure
from xkcd_matchem.render import interactive


def _find_node_binary() -> str | None:
    """Locates the Node.js runtime binary for client-side JS verification."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(candidate).is_file():
            return candidate
    return None


def _extract_viewer_script(html_doc: str) -> str:
    """Extracts the inline ``<script>`` body from rendered Studio HTML."""
    start = html_doc.index("<script>") + len("<script>")
    end = html_doc.index("</script>", start)
    return html_doc[start:end]


def _build_minimal_dom_harness_js() -> str:
    """Builds a zero-dependency Node DOM harness to execute ``viewer.html``."""
    return r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");

class FakeClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  _sync() {
    const raw = (this.el.className || "").split(/\s+/).filter(Boolean);
    for (const c of raw) this.set.add(c);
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

class FakeElement {
  constructor(tag, id = "") {
    this.tagName = tag.toUpperCase();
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
    this.selectedIndex = 0;
    this.width = 800;
    this.height = 600;
    this.classList = new FakeClassList(this);
  }
  set innerHTML(v) {
    if (v === "") this.children = [];
    this._innerHTML = v;
  }
  get innerHTML() { return this._innerHTML || ""; }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === "id") { this.id = String(v); byId.set(this.id, this); }
    if (k === "class") this.className = String(v);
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
  appendChild(ch) { ch.parentNode = this; this.children.push(ch); return ch; }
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
    for (const fn of (this.listeners[ev.type] || [])) fn(ev);
  }
  click() {
    if (this.tagName === "INPUT" && this.type === "checkbox") {
      this.checked = !this.checked;
      this.dispatchEvent({ type: "change", target: this });
      return;
    }
    this.dispatchEvent({ type: "click", target: this });
  }
  focus() { document.activeElement = this; }
  setPointerCapture() {}
  getBoundingClientRect() {
    return {
      width: 800, height: 520, top: 0, left: 0, right: 800, bottom: 520,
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
    if (!(prop in t)) t[prop] = () => {};
    return t[prop];
  },
  set(t, prop, val) { t[prop] = val; return true; }
});

const byId = new Map();
const rootDocEl = new FakeElement("html");
const bodyEl = new FakeElement("body");
rootDocEl.appendChild(bodyEl);

function matchesSingle(el, sel) {
  sel = sel.trim();
  if (sel === "button") return el.tagName === "BUTTON";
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

// Parse static elements with id / data-* attributes from HTML template
const tagRx =
  /<(div|span|button|canvas|input|select|textarea|label)\b([^>]*)>/gi;
let m;
let viewGroupEl = null;
let isoChipsEl = null;
while ((m = tagRx.exec(html)) !== null) {
  const tag = m[1];
  const attrs = m[2];
  const el = new FakeElement(tag);
  const attrRx = /([a-zA-Z0-9_:-]+)(?:="([^"]*)")?/g;
  let am;
  while ((am = attrRx.exec(attrs)) !== null) {
    const k = am[1];
    const v = am[2] !== undefined ? am[2] : "";
    if (k === "checked") el.checked = true;
    else if (k === "type") el.type = v;
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v);
  }
  bodyEl.appendChild(el);
  if (el.id === "xm-view-buttons") viewGroupEl = el;
  if (el.id === "xm-iso-chips") isoChipsEl = el;
  if (el.dataset.view !== undefined && viewGroupEl) {
    viewGroupEl.appendChild(el);
  }
  if (el.dataset.isoShade !== undefined && isoChipsEl) {
    isoChipsEl.appendChild(el);
  }
}

global.window = {
  innerWidth: 1280,
  innerHeight: 800,
  devicePixelRatio: 1,
  listeners: {},
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  },
  dispatchEvent(ev) {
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
global.Blob = class { constructor(parts) { this.parts = parts; } };
global.URL = { createObjectURL: () => "blob:xm" };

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


def test_alanine_dipeptide_intact_biomolecule_and_conect_bonds() -> None:
    """Verifies Scene #9 preserves 11 CONECT bonds without dummy CRYST1."""
    matplotlib.use("Agg")
    scene = interactive.serialize_structure("alaninedipeptide.pdb")
    assert scene["cell"] is None
    assert scene["pbc"] == [False, False, False]
    assert scene["show_cell"] is False
    assert scene["boundary_atoms"] is False
    assert len(scene["symbols"]) == 12
    assert len(scene["bonds"]) == 11
    assert all(b[3] == [0, 0, 0] for b in scene["bonds"])
    double_bonds = [b for b in scene["bonds"] if b[2] >= 1.9]
    assert len(double_bonds) == 2

    lineup = interactive.build_playground_scenes()
    ala_scenes = [
        s for s in lineup if s.get("source_sample") == "alaninedipeptide.pdb"
    ]
    assert len(ala_scenes) == 1
    assert ala_scenes[0]["cell"] is None
    assert ala_scenes[0]["pbc"] == [False, False, False]
    assert len(ala_scenes[0]["bonds"]) == 11

    snippet = interactive.generate_python_snippet(ala_scenes[0])
    assert "xm.plot_molecule(" in snippet
    assert "xm.plot_crystal(" not in snippet

    ax = interactive.view_structure(
        "alaninedipeptide.pdb", backend="matplotlib"
    )
    assert isinstance(ax, matplotlib.axes.Axes)
    assert len(ax.patches) >= 12
    plt.close("all")

    # RCSB placeholder 1x1x1 CRYST1 box is also normalized to aperiodic.
    rcsb_dummy = structure.AtomsData(
        symbols=["C", "O"],
        positions=np.array([[0.0, 0.0, 0.0], [1.22, 0.0, 0.0]]),
        cell=np.eye(3, dtype=np.float64),
        pbc=(True, True, True),
        bonds=[structure.Bond(0, 1, order=2.0)],
    )
    rcsb_scene = interactive.serialize_structure(rcsb_dummy)
    assert rcsb_scene["cell"] is None
    assert rcsb_scene["pbc"] == [False, False, False]

    # Real periodic crystals & unwrapped MD boxes retain periodic cells.
    for periodic_sample in (
        "nacl.cif",
        "si_diamond.cif",
        "tio2_slab.poscar",
        "mos2_2h.poscar",
        "cu_md.lammpstrj",
        "water_to_ice.xyz",
    ):
        p_scene = interactive.serialize_structure(periodic_sample)
        assert p_scene["cell"] is not None
        assert p_scene["pbc"] == [True, True, True]


def test_js_center_in_cell_sub_femtometer_parity_across_samples() -> None:
    """Verifies JS centerInCellJS matches Python center_in_cell < 1e-12 A."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    html_doc = interactive.build_interactive_html("si_diamond.cif")
    script = _extract_viewer_script(html_doc)
    start = script.index("function dot3(")
    end = script.index("function isDarkBg(")
    geom_js = script[start:end]

    periodic_samples = (
        "tio2_slab.poscar",
        "mos2_2h.poscar",
        "si_diamond.cif",
        "nacl.cif",
        "cu_md.lammpstrj",
        "water_to_ice.xyz",
    )
    cases: list[dict[str, Any]] = []
    for name in periodic_samples:
        loaded = xm.load(name)
        atoms_obj = loaded[0] if hasattr(loaded, "frames") else loaded
        assert isinstance(atoms_obj, structure.AtomsData)
        assert atoms_obj.cell is not None
        centered = atoms_obj.center_in_cell()
        serialized = interactive.serialize_structure(atoms_obj)
        cases.append(
            {
                "name": name,
                "positions": serialized["positions"],
                "cell": serialized["cell"],
                "pbc": serialized["pbc"],
                "expected": centered.positions.tolist(),
            }
        )

    # Also test a triclinic 2D-periodic slab (pbc=[True, True, False]).
    triclinic = structure.AtomsData(
        symbols=["Pt", "Pt", "O"],
        positions=np.array(
            [
                [0.05, -0.10, 4.20],
                [1.45, 1.30, 4.25],
                [1.40, 1.25, 6.10],
            ],
            dtype=np.float64,
        ),
        cell=np.array(
            [
                [2.80, 0.0, 0.0],
                [1.40, 2.4248711305964283, 0.0],
                [0.20, 0.15, 16.0],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, False),
    )
    tri_ser = interactive.serialize_structure(triclinic)
    cases.append(
        {
            "name": "triclinic_2d_slab",
            "positions": tri_ser["positions"],
            "cell": tri_ser["cell"],
            "pbc": tri_ser["pbc"],
            "expected": triclinic.center_in_cell().positions.tolist(),
        }
    )

    runner = (
        f"{geom_js}\n"
        "const cases = JSON.parse(process.argv[1]);\n"
        "const out = cases.map((c) => ({\n"
        "  name: c.name,\n"
        "  got: centerInCellJS(c.positions, c.cell, c.pbc),\n"
        "}));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, "-e", runner, json.dumps(cases)],
        check=True,
        capture_output=True,
        text=True,
    )
    results = json.loads(proc.stdout)
    for case, res in zip(cases, results, strict=True):
        got = np.asarray(res["got"], dtype=np.float64)
        expected = np.asarray(case["expected"], dtype=np.float64)
        max_err = float(np.max(np.abs(got - expected)))
        assert max_err < 1e-12, (
            f"{case['name']} centerInCellJS max error {max_err:.3e} >= 1e-12 A"
        )


def test_js_stoichiometry_polyhedra_tiling_vectors_and_pdb_upload(
    tmp_path: pathlib.Path,
) -> None:
    """Executes viewer.html in Node to verify Hill formula, tiling, & upload."""
    node_bin = _find_node_binary()
    if node_bin is None:
        pytest.skip("Node.js runtime not available")

    studio_file = tmp_path / "studio_bundle.html"
    exported = interactive.export_interactive_html(
        studio_file, include_bundled_samples=True
    )
    assert exported == studio_file

    pdb_text = (
        importlib.resources.files("xkcd_matchem.data")
        .joinpath("samples/alaninedipeptide.pdb")
        .read_text(encoding="utf-8")
    )
    script = _extract_viewer_script(studio_file.read_text(encoding="utf-8"))
    # Expose internal helpers at the end of the IIFE for white-box assertions.
    hooked_script = script.replace(
        "  // Auto-collapse sidebar on narrow viewports",
        "  global.__XM_TEST__ = {\n"
        "    samples, state, buildActiveSceneData, selectSampleByIndex,\n"
        "    parseUploadedFile, applySampleState, exportSVGString,\n"
        "    buildPythonSnippet,\n"
        "  };\n"
        "  // Auto-collapse sidebar on narrow viewports",
    )

    driver = (
        _build_minimal_dom_harness_js()
        + "\n"
        + hooked_script
        + r"""
const T = global.__XM_TEST__;
const pdbRaw = process.argv[3];

// 1. NaCl (Scene index 6): canonical Na4Cl4 with 8 sites + 19 boundary ghosts
const naclIdx = T.samples.findIndex((s) => s.source_sample === "nacl.cif");
T.selectSampleByIndex(naclIdx);
const naclScene = T.buildActiveSceneData();
const naclMeta = document.getElementById("xm-struct-meta").textContent;

// 2. TiO2: 4 polyhedra at 1x1x1 -> 16 tiled polyhedra at 2x2x1
const tio2Idx = T.samples.findIndex(
  (s) => s.source_sample === "tio2_slab.poscar"
);
T.selectSampleByIndex(tio2Idx);
const tio2Meta1 = document.getElementById("xm-struct-meta").textContent;
const nPoly1 = T.buildActiveSceneData().polyhedra.length;
const naInput = document.getElementById("xm-na");
const nbInput = document.getElementById("xm-nb");
naInput.value = "2";
naInput.dispatchEvent({ type: "change", target: naInput });
nbInput.value = "2";
nbInput.dispatchEvent({ type: "change", target: nbInput });
const tio2Scene221 = T.buildActiveSceneData();
const nPoly221 = tio2Scene221.polyhedra.length;
const tio2Svg = T.exportSVGString();

// 3. Alanine dipeptide (Scene #9) & client-side PDB upload with CONECT
const alaIdx = T.samples.findIndex(
  (s) => s.source_sample === "alaninedipeptide.pdb"
);
T.selectSampleByIndex(alaIdx);
const alaMeta = document.getElementById("xm-struct-meta").textContent;
const alaScene = T.buildActiveSceneData();
const uploadedAla = T.parseUploadedFile("alaninedipeptide.pdb", pdbRaw);

// 4. Periodic crystal with vectors + Boundary=on + 2x1x1 supercell
const vecSample = JSON.parse(JSON.stringify(T.samples[naclIdx]));
vecSample.vectors = vecSample.symbols.map(
  (_, i) => [0, 0, i % 2 === 0 ? 1.2 : -1.2]
);
T.applySampleState(vecSample, false);
naInput.value = "2";
naInput.dispatchEvent({ type: "change", target: naInput });
const vecScene = T.buildActiveSceneData();
const nonZeroVecs = (vecScene.vectors || []).filter(
  (v) => Math.hypot(v[0], v[1], v[2]) > 1e-6
).length;

// 5. Keyboard orbit & zoom + Precise toggle + postMessage theme sync
const canvasEl = document.getElementById("xm-canvas");
const az0 = T.state.azimuth;
const el0 = T.state.elevation;
const zm0 = T.state.zoom;
canvasEl.dispatchEvent({ type: "keydown", key: "ArrowRight" });
canvasEl.dispatchEvent({ type: "keydown", key: "ArrowUp" });
canvasEl.dispatchEvent({ type: "keydown", key: "+" });
const kbChanged = (
  T.state.azimuth !== az0 &&
  T.state.elevation !== el0 &&
  T.state.zoom > zm0
);

T.selectSampleByIndex(alaIdx);
const preciseBox = document.getElementById("xm-precise");
preciseBox.checked = true;
preciseBox.dispatchEvent({ type: "change", target: preciseBox });
const preciseSnippet = document.getElementById("xm-py-preview").value;

window.dispatchEvent({
  type: "message",
  data: { type: "xm-theme", theme: "dark" },
});
const uiThemeAfterMsg = document.documentElement.dataset.uiTheme;

process.stdout.write(JSON.stringify({
  naclFormula: naclScene.formula,
  naclCanonical: naclScene.nCanonicalSites,
  naclGhosts: naclScene.nBoundaryGhosts,
  naclDrawn: naclScene.symbols.length,
  naclMeta,
  tio2Meta1,
  nPoly1,
  nPoly221,
  tio2Formula221: tio2Scene221.formula,
  tio2SvgPolygons: (tio2Svg.match(/<polygon /g) || []).length,
  alaMeta,
  alaBonds: alaScene.bonds.length,
  alaCell: alaScene.cell,
  uploadedAlaCell: uploadedAla.cell,
  uploadedAlaPbc: uploadedAla.pbc,
  uploadedAlaBonds: uploadedAla.bonds.length,
  uploadedAlaDoubleBonds: uploadedAla.bonds.filter((b) => b[2] >= 1.9).length,
  vecDrawn: vecScene.symbols.length,
  vecCanonical: vecScene.nCanonicalSites,
  nonZeroVecs,
  kbChanged,
  preciseWiggle: T.state.wiggle,
  preciseSnippet,
  uiThemeAfterMsg,
}));
"""
    )
    driver_path = tmp_path / "run_viewer_harness.js"
    driver_path.write_text(driver, encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_path), str(studio_file), pdb_text],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["naclFormula"] == "Na4Cl4"
    assert out["naclCanonical"] == 8
    assert out["naclGhosts"] == 19
    assert out["naclDrawn"] == 27
    assert out["naclMeta"] == "Na4Cl4 | 8 sites (+19 boundary) | Periodic"
    assert "Cl13Na14" not in out["naclMeta"]

    assert out["tio2Meta1"].startswith("Ti4O8 | 12 sites | Periodic")
    assert out["nPoly1"] >= 2
    assert out["nPoly221"] == out["nPoly1"] * 4
    assert out["tio2Formula221"] == "Ti16O32"
    assert out["tio2SvgPolygons"] >= out["nPoly221"] * 6

    assert out["alaMeta"] == "C6H2N2O2 | 12 atoms | Molecule"
    assert out["alaCell"] is None
    assert out["alaBonds"] == 11
    assert out["uploadedAlaCell"] is None
    assert out["uploadedAlaPbc"] == [False, False, False]
    assert out["uploadedAlaBonds"] == 11
    assert out["uploadedAlaDoubleBonds"] == 2

    assert out["vecCanonical"] == 16
    assert out["vecDrawn"] > 16
    assert out["nonZeroVecs"] == 16

    assert out["kbChanged"] is True
    assert out["preciseWiggle"] == 0
    assert "precise=True" in out["preciseSnippet"]
    assert out["uiThemeAfterMsg"] == "dark"

    # Exact 1:1 snippet parity between JS Precise mode and Python generator!
    ala_py_precise = interactive.generate_python_snippet(
        interactive.build_playground_scenes()[8],
        precise=True,
    )
    assert out["preciseSnippet"] == ala_py_precise


def test_precise_mode_blueprint_hex_responsive_repr_and_export_overload(
    tmp_path: pathlib.Path,
) -> None:
    """Checks blueprint #163A5F, clamp() repr, Precise codegen, & 1-arg HTML."""
    view = interactive.view_structure("aspirin.xyz", backend="html")
    assert isinstance(view, interactive.InteractiveView)
    repr_html = view._repr_html_()
    assert "height:clamp(460px, 72vh, 680px);" in repr_html
    assert "#102A43" not in view.html_str
    assert 'blueprint: { bg: "#163A5F"' in view.html_str

    code_precise = interactive.generate_python_snippet(
        "aspirin.xyz", precise=True
    )
    code_zero_wiggle = interactive.generate_python_snippet(
        "aspirin.xyz", wiggle=0.0
    )
    assert code_precise == code_zero_wiggle
    assert 'with xm.xkcd_style("classic", precise=True):' in code_precise
    for line in code_precise.splitlines():
        assert len(line) <= 80
    ast.parse(code_precise)

    if "precise" in inspect.signature(xm.xkcd_style).parameters:
        matplotlib.use("Agg")
        ns: dict[str, Any] = {}
        exec(compile(code_precise, "<precise>", "exec"), ns)  # noqa: S102
        assert "ax" in ns
        plt.close("all")

    out_one_arg = tmp_path / "one_arg_studio.html"
    res = interactive.export_interactive_html(
        out_one_arg, include_bundled_samples=True
    )
    assert res == out_one_arg
    assert out_one_arg.is_file()

    with pytest.raises(TypeError, match="output_path"):
        interactive.export_interactive_html(out_one_arg)


def test_mobile_bottom_sheet_iframe_touch_guard_and_wcag22_aa_contracts() -> (
    None
):
    """Audits viewer.html ARIA labels, >=24/44px CSS targets, & bottom sheet."""
    html_doc = interactive.build_interactive_html(
        "water_homo.cube",
        samples=interactive.build_playground_scenes(),
    )

    # 1. Accessible 3D canvas & live status region
    assert 'id="xm-canvas"' in html_doc
    assert 'tabindex="0"' in html_doc
    assert 'role="application"' in html_doc
    assert (
        'aria-label="Interactive 3D scientific structure canvas. '
        'Use arrow keys to orbit, plus or minus to zoom, R to reset."'
        in html_doc
    )
    assert (
        'id="xm-status" role="status" aria-live="polite"' in html_doc
    )

    # 2. Explicit labels on previously unlabeled controls
    for required_fragment in (
        'id="xm-traj-slider"',
        'aria-label="Trajectory frame"',
        'id="xm-traj-fps" aria-label="Trajectory playback speed"',
        'for="xm-py-preview"',
        'id="xm-py-preview" aria-label="Reproducible Python snippet"',
        'for="xm-bg-color"',
        'id="xm-iso-pos-color" value="#0072b2" '
        'aria-label="Positive isosurface lobe color"',
        'id="xm-iso-neg-color" value="#d55e00" '
        'aria-label="Negative isosurface lobe color"',
        'id="xm-precise"',
        'id="xm-views-toggle"',
        'id="xm-sheet-handle"',
        'id="xm-sheet-snap"',
        'id="xm-touch-guard"',
        'id="xm-touch-release"',
    ):
        assert required_fragment in html_doc, f"Missing {required_fragment}"

    # 3. Every <input>, <select>, and <textarea> has an id & label/aria-label
    control_tags = re.findall(
        r"<(?:input|select|textarea)\b[^>]*>", html_doc, flags=re.IGNORECASE
    )
    assert len(control_tags) >= 24
    for tag in control_tags:
        id_match = re.search(r'\bid="([^"]+)"', tag)
        assert id_match is not None, f"Control missing id: {tag}"
        cid = id_match.group(1)
        has_aria = 'aria-label="' in tag
        has_for = f'for="{cid}"' in html_doc
        # Checkboxes inside <label><input .../> Text</label> are wrapped-labeled
        is_checkbox = 'type="checkbox"' in tag
        assert has_aria or has_for or is_checkbox, (
            f"Control #{cid} lacks explicit <label for> or aria-label: {tag}"
        )

    # 4. Mobile bottom-sheet (42vh / 78vh), single-line scrollers, dvh, & WCAG
    for css_token in (
        "height: 100dvh;",
        "height: 42vh;",
        "height: 42dvh;",
        "height: 78vh;",
        "height: 78dvh;",
        "env(safe-area-inset-bottom, 0px)",
        "scrollbar-width: none;",
        "min-height: 44px;",
        "min-width: 44px;",
        "min-width: 24px;",
        "min-height: 24px;",
        "pan-y pinch-zoom",
        "prefers-reduced-motion: reduce",
        ':root[data-ui-theme="dark"]',
    ):
        assert css_token in html_doc, f"Missing CSS/UX token {css_token!r}"

    # Ensure old 22px undersized swatch color input rule is gone.
    assert "width: 22px;" not in html_doc
    assert "height: 22px;" not in html_doc
