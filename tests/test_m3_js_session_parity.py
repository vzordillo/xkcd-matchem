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
"""Milestone 3 StructureSessionJS undo/redo, 24 ops, and <1e-12 A parity."""

from __future__ import annotations

import ast
import json
import pathlib
import shutil
import subprocess
from typing import Any

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_JS_SESSION_PATH = (
    _REPO_ROOT
    / "src"
    / "xkcd_matchem"
    / "data"
    / "templates"
    / "studio_editor_session.js"
)


def _require_node() -> str:
    """Locates the Node.js binary for executing StructureSessionJS tests."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(candidate).is_file():
            return candidate
    pytest.skip("Node.js runtime not available")
    raise AssertionError("unreachable")


def _run_node_script(
    tmp_path: pathlib.Path,
    script_body: str,
    payload: dict[str, Any],
    name: str = "driver.js",
) -> dict[str, Any]:
    """Runs a Node script against studio_editor_session.js and parses JSON."""
    node_bin = _require_node()
    driver_file = tmp_path / name
    payload_file = tmp_path / f"{name}.json"
    payload_file.write_text(json.dumps(payload), encoding="utf-8")
    full_js = (
        f"const fs = require('fs');\n"
        f"const XME = require({json.dumps(str(_JS_SESSION_PATH))});\n"
        f"const INP = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
        f"{script_body}\n"
    )
    driver_file.write_text(full_js, encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(payload_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    res: dict[str, Any] = json.loads(proc.stdout)
    return res


def _assert_pep8_and_exec(
    code: str,
    var_name: str = "atoms",
    tmp_path: pathlib.Path | None = None,
) -> xm.AtomsData:
    """Checks <=80-col PEP-8 compliance, optional ruff E/W/F, and executes."""
    lines = code.splitlines()
    assert lines, "Generated Python code is empty"
    for idx, line in enumerate(lines, start=1):
        assert len(line) <= 80, (
            f"Line {idx} exceeds 80 cols ({len(line)}): {line}"
        )
    ast.parse(code)
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        cand = pathlib.Path("/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff")
        if cand.is_file():
            ruff_bin = str(cand)
    if ruff_bin is not None and tmp_path is not None:
        snippet_file = tmp_path / f"gen_{var_name}.py"
        snippet_file.write_text(code, encoding="utf-8")
        subprocess.run(  # noqa: S603
            [
                ruff_bin,
                "check",
                "--select",
                "E,W,F",
                "--no-cache",
                str(snippet_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102
    out = ns[var_name]
    assert isinstance(out, xm.AtomsData)
    return out


def _assert_js_python_parity(
    js_dict: dict[str, Any],
    js_json: str,
    js_code: str,
    *,
    var_name: str = "atoms",
    tol: float = 1e-12,
    tmp_path: pathlib.Path | None = None,
) -> tuple[xm.AtomsData, xm.StructureSession, xm.AtomsData]:
    """Verifies <1e-12 A coordinate & cell parity for JSON and codegen."""
    js_atoms = xm.atoms_from_dict(js_dict)
    py_session = xm.StructureSession.from_json(js_json)
    py_from_json = py_session.current_atoms
    py_from_code = _assert_pep8_and_exec(
        js_code, var_name=var_name, tmp_path=tmp_path
    )

    for label, cand in (("from_json", py_from_json), ("codegen", py_from_code)):
        assert cand.symbols == js_atoms.symbols, (
            f"{label} symbols mismatch: {cand.symbols} != {js_atoms.symbols}"
        )
        assert cand.pbc == js_atoms.pbc, (
            f"{label} pbc mismatch: {cand.pbc} != {js_atoms.pbc}"
        )
        assert cand.site_ids is not None
        assert js_atoms.site_ids is not None
        assert np.array_equal(cand.site_ids, js_atoms.site_ids), (
            f"{label} site_ids mismatch: {cand.site_ids} != {js_atoms.site_ids}"
        )
        if len(js_atoms) > 0:
            pos_err = float(np.max(np.abs(cand.positions - js_atoms.positions)))
            assert pos_err < tol, (
                f"{label} position error {pos_err:.3e} A >= {tol:.1e} A"
            )
        if js_atoms.cell is not None:
            assert cand.cell is not None
            cell_err = float(np.max(np.abs(cand.cell - js_atoms.cell)))
            assert cell_err < tol, (
                f"{label} cell error {cell_err:.3e} A >= {tol:.1e} A"
            )
        else:
            assert cand.cell is None
    return js_atoms, py_session, py_from_code


def test_js_session_crystal_supercell_doping_defects_undo_redo_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies multi-step JS crystal workflow, undo/redo, JSON & codegen."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    si_scene = xm.atoms_to_dict(si)
    # Attach mock viewer bonds/polyhedra to verify automatic cache invalidation
    si_scene["bonds"] = [[0, 1, 1.0, [0, 0, 0]]]
    si_scene["polyhedra"] = [
        {"center_symbol": "Si", "vertices": [[0.0, 0.0, 0.0]], "faces": [[0]]}
    ]

    mos2 = xm.AtomsData.from_cell_parameters(
        symbols=["Mo", "S", "S"],
        frac_positions=np.array(
            [
                [1.0 / 3.0, 2.0 / 3.0, 0.25],
                [2.0 / 3.0, 1.0 / 3.0, 0.125],
                [2.0 / 3.0, 1.0 / 3.0, 0.375],
            ]
        ),
        a=3.16,
        b=3.16,
        c=12.29,
        alpha=90.0,
        beta=90.0,
        gamma=120.0,
    )

    js_driver = """
const sess = new XME.StructureSessionJS(INP.si);
if (sess.canUndo() || sess.canRedo()) throw new Error("Expected clean init");
const pristineBefore = sess.pristine;
pristineBefore.positions[0][0] = 999.0; // Mutating returned copy must not leak!

sess.findPrimitiveCell({ symprec: 1e-3 });
const bondsCleared = sess.current.bonds.length === 0 &&
  (!sess.current.polyhedra || sess.current.polyhedra.length === 0);

sess.makeSupercell({ matrix: [[2, 0, 0], [0, 2, 0], [0, 0, 1]] });
const dopeRep = sess.dopeSublattice({
  target_symbol: "Si",
  dopant_symbol: "Ge",
  fraction: 0.25,
  seed: 7,
});
const vacId = sess.current.site_ids[0];
sess.createVacancy({ site_id: vacId });
sess.createInterstitial({ symbol: "Li", position: "voronoi", rank: 0 });
sess.applyStrain({
  strain: [0.01, -0.005, 0.02, 0.0, 0.0, 0.01],
  mode: "engineering",
});
sess.transformSites({
  site_ids: [sess.current.site_ids[2]],
  translation: [0.04, -0.03, 0.02],
  rotation_deg: 8.0,
  axis: [0.0, 0.0, 1.0],
  pivot: "com",
});
sess.wrapPositions();
sess.centerInCell({ axes: [0, 1] });

const fullCur = XME.atomsToDictJS(sess.current);
const fullJson = sess.toJSON();
const fullCodeInline = sess.toPythonCode({ var_name: "edited_si" });
const fullCodeSource = sess.toPythonCode({
  var_name: "si_src",
  source_expr: 'xm.load("si_diamond.cif")',
});
const diff = sess.diffSummary();
const valRep = sess.validate();

// Undo 2 steps, serialize JSON with active redoStack, round-trip in JS too
sess.undo();
sess.undo();
const undoJson = sess.toJSON();
const undoCur = XME.atomsToDictJS(sess.current);
const jsRestored = XME.StructureSessionJS.fromJSON(undoJson);
const canRedoRestored =
  jsRestored.canRedo() && jsRestored.redoStack.length === 2;
jsRestored.redo();
jsRestored.redo();
const afterRedoCur = XME.atomsToDictJS(jsRestored.current);

// Reset restores untouched pristine (proving immutability vs 999.0 mutation)
sess.reset();
const afterResetPos0 = sess.current.positions[0][0];

// (sqrt(3) x sqrt(3))R30 non-diagonal HNF supercell on 2H-MoS2 + antisite
const sMos2 = new XME.StructureSessionJS(INP.mos2);
sMos2.makeSupercell({ matrix: [[1, 1, 0], [-1, 2, 0], [0, 0, 1]] });
sMos2.substituteSites({ targets: [1, 2], new_symbol: "Se" });
sMos2.createAntisite({ site_id: 0, new_symbol: "W" });

console.log(JSON.stringify({
  bondsCleared,
  afterResetPos0,
  dopeRep,
  diff,
  valDisclaimer: valRep.disclaimer,
  fullCur,
  fullJson,
  fullCodeInline,
  fullCodeSource,
  undoJson,
  undoCur,
  canRedoRestored,
  afterRedoCur,
  mos2Cur: XME.atomsToDictJS(sMos2.current),
  mos2Json: sMos2.toJSON(),
  mos2Code: sMos2.toPythonCode(),
}));
"""
    out = _run_node_script(
        tmp_path,
        js_driver,
        {"si": si_scene, "mos2": xm.atoms_to_dict(mos2)},
        name="crystal_workflow.js",
    )

    assert out["bondsCleared"] is True
    assert abs(float(out["afterResetPos0"]) - float(si.positions[0, 0])) < 1e-14
    assert out["canRedoRestored"] is True
    assert "thermodynamic" in out["valDisclaimer"].lower()

    dope_rep = out["dopeRep"]
    assert dope_rep["target_symbol"] == "Si"
    assert dope_rep["dopant_symbol"] == "Ge"
    assert dope_rep["substituted_count"] == 2
    assert dope_rep["sublattice_size"] == 8
    assert dope_rep["concentration_denominator"] == "2/8"
    assert abs(float(dope_rep["achieved_fraction"]) - 0.25) < 1e-12

    diff = out["diff"]
    assert diff["pristineAtomCount"] == 8
    assert diff["currentAtomCount"] == 8
    assert diff["deltaAtomCount"] == 0
    assert diff["stoichiometryDelta"]["Ge"] == 2
    assert diff["stoichiometryDelta"]["Li"] == 1
    assert len(diff["addedSiteIds"]) >= 1

    full_atoms, _, _ = _assert_js_python_parity(
        out["fullCur"],
        out["fullJson"],
        out["fullCodeInline"],
        var_name="edited_si",
        tmp_path=tmp_path,
    )
    src_exec = _assert_pep8_and_exec(
        out["fullCodeSource"], var_name="si_src", tmp_path=tmp_path
    )
    src_err = float(np.max(np.abs(src_exec.positions - full_atoms.positions)))
    assert src_err < 1e-12

    # Verify Python StructureSession.from_json preserves JS redo_operations
    py_undo_sess = xm.StructureSession.from_json(out["undoJson"])
    assert py_undo_sess.can_undo
    assert py_undo_sess.can_redo
    assert len(py_undo_sess.redo_stack) == 2
    js_undo_atoms = xm.atoms_from_dict(out["undoCur"])
    undo_diff = py_undo_sess.current_atoms.positions - js_undo_atoms.positions
    assert float(np.max(np.abs(undo_diff))) < 1e-12
    py_undo_sess.redo()
    py_undo_sess.redo()
    js_redo_atoms = xm.atoms_from_dict(out["afterRedoCur"])
    redo_diff = py_undo_sess.current_atoms.positions - js_redo_atoms.positions
    assert float(np.max(np.abs(redo_diff))) < 1e-12

    # Verify (sqrt(3) x sqrt(3))R30 MoS2 non-diagonal supercell parity
    mos2_atoms, _, _ = _assert_js_python_parity(
        out["mos2Cur"],
        out["mos2Json"],
        out["mos2Code"],
        tmp_path=tmp_path,
    )
    assert len(mos2_atoms) == 9
    assert abs(mos2_atoms.volume() - 3.0 * mos2.volume()) < 1e-10


def test_js_disorder_set_cell_modes_and_point_defect_complex_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies disorder realization, set_cell modes, and defect complexes."""
    disordered = xm.AtomsData.from_cell_parameters(
        symbols=["Fe", "O"],
        frac_positions=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        a=4.2,
        b=4.2,
        c=4.2,
        metadata={"site_species": [{"Fe": 0.5, "Mn": 0.25}, {"O": 1.0}]},
    )

    js_driver = """
// 1. set_cell scale_atoms=true (fractional) vs scale_atoms=false (Cartesian)
const base = new XME.StructureSessionJS(INP.box);
const origFrac = XME.atomsToDictJS(base.current).positions.map(
  (p) => [p[0] / 4.0, p[1] / 4.0, p[2] / 4.0]
);
base.setCellParameters({
  a: 5.0, b: 6.0, c: 7.0, alpha: 90.0, beta: 90.0, gamma: 90.0,
  scale_atoms: true,
});
const afterScalePos = base.current.positions.map((r) => r.slice());
base.setCell({
  cell: [[8.0, 0.2, 0.0], [0.0, 8.5, 0.0], [0.0, 0.0, 9.0]],
  scale_atoms: false,
});
const afterNoScalePos = base.current.positions.map((r) => r.slice());

// 2. Disorder realization + antisite swap + multi-step defect complex
const sDis = new XME.StructureSessionJS(INP.dis);
const disRep = sDis.realizeDisorderedSupercell({
  supercell: [2, 2, 1], seed: 3,
});
sDis.setCellParameters({
  a: 8.6, b: 8.5, c: 4.3, alpha: 90.0, beta: 92.0, gamma: 90.0,
  scale_atoms: true,
});
const curIds = sDis.current.site_ids;
sDis.createAntisite({ site_id: curIds[0], swap_site_id: curIds[1] });
sDis.createDefectComplex({
  steps: [
    { kind: "vacancy", site_id: curIds[2] },
    { kind: "antisite", site_id: curIds[3], new_symbol: "Co" },
    { kind: "interstitial", symbol: "Li", position: "voronoi", rank: 0 },
  ],
});

console.log(JSON.stringify({
  origFrac,
  afterScalePos,
  afterNoScalePos,
  cellCur: XME.atomsToDictJS(base.current),
  cellJson: base.toJSON(),
  cellCode: base.toPythonCode(),
  disRep,
  disCur: XME.atomsToDictJS(sDis.current),
  disJson: sDis.toJSON(),
  disCode: sDis.toPythonCode(),
}));
"""
    box = xm.AtomsData.from_cell_parameters(
        symbols=["Si", "C"],
        frac_positions=np.array([[0.25, 0.50, 0.75], [0.10, 0.20, 0.30]]),
        a=4.0,
        b=4.0,
        c=4.0,
    )
    out = _run_node_script(
        tmp_path,
        js_driver,
        {"box": xm.atoms_to_dict(box), "dis": xm.atoms_to_dict(disordered)},
        name="disorder_and_cell.js",
    )

    # Confirm scale_atoms=true scaled fractional coords onto (5, 6, 7),
    # and scale_atoms=false preserved exact Cartesian coords to 0.0 A!
    orig_f = np.asarray(out["origFrac"], dtype=np.float64)
    scaled_p = np.asarray(out["afterScalePos"], dtype=np.float64)
    noscale_p = np.asarray(out["afterNoScalePos"], dtype=np.float64)
    expected_scaled = orig_f * np.array([5.0, 6.0, 7.0])[None, :]
    assert float(np.max(np.abs(scaled_p - expected_scaled))) < 1e-14
    assert float(np.max(np.abs(noscale_p - scaled_p))) == 0.0

    _assert_js_python_parity(
        out["cellCur"], out["cellJson"], out["cellCode"], tmp_path=tmp_path
    )

    dis_rep = out["disRep"]
    assert dis_rep["supercell_sites"] == 8
    assert dis_rep["vacancies_created"] == 1
    assert dis_rep["achieved_counts"] == {"Fe": 2, "Mn": 1, "O": 4}
    assert dis_rep["max_composition_error"] == 0.0
    assert len(dis_rep["notes"]) >= 1

    _assert_js_python_parity(
        out["disCur"], out["disJson"], out["disCode"], tmp_path=tmp_path
    )


def test_js_slabs_planar_defects_dislocations_voronoi_and_site_ops_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies (111) slabs, terminations, Voronoi voids, and dislocations."""
    matplotlib.use("Agg")
    cu_conv = xm.AtomsData.from_cell_parameters(
        symbols=["Cu", "Cu", "Cu", "Cu"],
        frac_positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ]
        ),
        a=3.615,
        b=3.615,
        c=3.615,
    )
    cu_prim = xm.find_primitive_cell(cu_conv)
    si = xm.load("si_diamond.cif")
    nacl = xm.load("nacl.cif")
    assert isinstance(si, xm.AtomsData)
    assert isinstance(nacl, xm.AtomsData)

    js_driver = """
// 1. Voronoi interstitial classifier on FCC Cu & (111) terminations on NaCl
const voidsCu = XME.findInterstitialSitesJS(INP.cu_conv, { max_sites: 8 });
const termsNacl = XME.enumerateSlabTerminationsJS(INP.nacl, [1, 1, 1]);

// 2. Si (111) slab + atom manipulation (duplicate, add, set_positions, remove)
const sSlab = new XME.StructureSessionJS(INP.si);
sSlab.buildSlab({ hkl: [1, 1, 1], layers: 4, vacuum: 12.0, center: true });
sSlab.duplicateSite({
  site_id: 0, offset: [0.15, 0.15, 1.4], fractional: false,
});
sSlab.addAtom({
  symbol: "H",
  position: [0.25, 0.25, 0.86],
  fractional: true,
  label: "H_top",
  occupancy: 1.0,
  selective_dynamics: [true, true, false],
});
const hSid = sSlab.current.site_ids[sSlab.current.site_ids.length - 1];
sSlab.setPositions({
  site_ids: [hSid],
  positions: [[0.25, 0.25, 0.87]],
  fractional: true,
});
sSlab.removeSites({ site_ids: [1] });

// 3. FCC Cu (111) stacking fault + Green-Lagrange strain + edge dislocation
const sFault = new XME.StructureSessionJS(INP.cu_prim);
sFault.createStackingFault({
  hkl: [1, 1, 1],
  fault_shift: [1.0 / 3.0, 1.0 / 3.0],
  layers: 6,
  vacuum: 12.0,
  mode: "schematic",
});
sFault.applyStrain({
  strain: [0.015, -0.01, 0.005, 0.0, 0.0, 0.01],
  mode: "lagrangian",
});
sFault.applyDislocationField({
  burgers_vector: [1.25, 0.0, 0.0],
  line_direction: [0.0, 0.0, 1.0],
  kind: "edge",
  poisson_ratio: 0.33,
  mode: "atomistic",
});

// 4. Mirror twin boundary + Volterra screw dislocation
const sTwin = new XME.StructureSessionJS(INP.cu_prim);
sTwin.buildMirrorTwinBoundary({
  hkl: [1, 1, 1],
  layers_per_grain: 4,
  merge_tol: 0.5,
  mode: "atomistic",
});
sTwin.applyDislocationField({
  burgers_vector: [0.0, 0.0, 1.1],
  line_direction: [0.0, 0.0, 1.0],
  kind: "screw",
  poisson_ratio: 0.30,
  mode: "schematic",
});

// 5. Standardize + Niggli + Coherent interface with epitaxial mismatch report
const topAg = XME.buildSlabJS(INP.ag_prim, {
  hkl: [1, 0, 0], layers: 2, vacuum: 8.0,
});
const sIface = new XME.StructureSessionJS(INP.cu_conv);
sIface.standardizeCell({ to_primitive: true });
sIface.niggliReduce({ eps: 1e-5 });
sIface.buildSlab({ hkl: [1, 0, 0], layers: 2, vacuum: 8.0 });
sIface.buildCoherentInterface({
  top_slab: topAg,
  interface_gap: 2.3,
  vacuum: 10.0,
  strain_top: true,
  mode: "atomistic",
});
const ifaceRep = sIface.lastReport;

// 6. Selective dynamics + visualization + opt-in relaxation Python snippet
const sSel = new XME.StructureSessionJS(INP.cu_prim);
sSel.makeSupercell({ matrix: [2, 2, 1] });
sSel.setSelectiveDynamics({ site_ids: [0, 1], mask: [false, false, false] });
const selCode = sSel.toPythonCode();
const plotCode = sSlab.toPythonCode({
  includePlot: true,
  plot: {
    camera: { azimuth: -115.0, elevation: 22.0 },
    preset: "dark_chalk",
    precise: true,
  },
});
const relaxSnippet = XME.buildRelaxationPythonSnippetJS({
  includeImports: true,
  calculator: "emt",
  optimizer: "BFGS",
  fmax: 0.04,
  steps: 150,
  fix_site_ids: [0, 1],
  relax_cell: false,
});
const combinedRelaxCode = sSlab.toPythonCode({
  includeRelaxation: true,
  relaxation: { calculator: "mace", optimizer: "FIRE", fmax: 0.05 },
});

// 7. Verify delegation when globalThis.XMCrystIO is loaded
let delegatedCalls = 0;
globalThis.XMCrystIO = {
  niggliReduceJS(st) { delegatedCalls += 1; return st; },
  findPrimitiveCellJS(st) { delegatedCalls += 1; return st; },
  standardizeCellJS(st) { delegatedCalls += 1; return st; },
  validateStructureJS(st) {
    delegatedCalls += 1;
    return { delegated: true, formula: st.formula };
  },
};
const sDel = new XME.StructureSessionJS(INP.cu_prim);
sDel.niggliReduce();
sDel.findPrimitiveCell();
sDel.standardizeCell();
const delVal = sDel.validate();
delete globalThis.XMCrystIO;

console.log(JSON.stringify({
  voidGeoms: voidsCu.map((v) => v.geometry),
  voidRadii: voidsCu.map((v) => v.void_radius),
  termsPolar: termsNacl.map((t) => t.is_polar_layer),
  slab: [
    XME.atomsToDictJS(sSlab.current), sSlab.toJSON(), sSlab.toPythonCode(),
  ],
  fault: [
    XME.atomsToDictJS(sFault.current), sFault.toJSON(), sFault.toPythonCode(),
  ],
  twin: [
    XME.atomsToDictJS(sTwin.current), sTwin.toJSON(), sTwin.toPythonCode(),
  ],
  iface: [
    XME.atomsToDictJS(sIface.current), sIface.toJSON(), sIface.toPythonCode(),
  ],
  ifaceRep,
  selCur: XME.atomsToDictJS(sSel.current),
  selCode,
  plotCode,
  relaxSnippet,
  combinedRelaxCode,
  delegatedCalls,
  delVal,
}));
"""
    ag_conv = xm.AtomsData.from_cell_parameters(
        symbols=["Ag", "Ag", "Ag", "Ag"],
        frac_positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ]
        ),
        a=4.085,
        b=4.085,
        c=4.085,
    )
    ag_prim = xm.find_primitive_cell(ag_conv)

    out = _run_node_script(
        tmp_path,
        js_driver,
        {
            "cu_conv": xm.atoms_to_dict(cu_conv),
            "cu_prim": xm.atoms_to_dict(cu_prim),
            "ag_prim": xm.atoms_to_dict(ag_prim),
            "si": xm.atoms_to_dict(si),
            "nacl": xm.atoms_to_dict(nacl),
        },
        name="planar_defects_and_slabs.js",
    )

    assert out["voidGeoms"] == ["octahedral"] * 4 + ["tetrahedral"] * 4
    py_voids = xm.find_interstitial_sites(cu_conv, max_sites=8)
    assert np.allclose(
        out["voidRadii"], [v.void_radius for v in py_voids], atol=1e-9
    )
    assert out["termsPolar"] == [True, True]

    for key in ("slab", "fault", "twin", "iface"):
        cur_dict, json_str, py_code = out[key]
        _assert_js_python_parity(
            cur_dict, json_str, py_code, tmp_path=tmp_path
        )

    iface_rep = out["ifaceRep"]
    assert abs(float(iface_rep["exx"])) > 0.05
    assert len(iface_rep["warnings"]) >= 1

    # Selective dynamics Python codegen parity
    sel_exec = _assert_pep8_and_exec(out["selCode"], tmp_path=tmp_path)
    sel_js = xm.atoms_from_dict(out["selCur"])
    assert sel_exec.selective_dynamics is not None
    assert sel_js.selective_dynamics is not None
    assert np.array_equal(
        sel_exec.selective_dynamics, sel_js.selective_dynamics
    )

    # Visualization Python codegen executes cleanly in Matplotlib Agg
    plot_exec = _assert_pep8_and_exec(out["plotCode"], tmp_path=tmp_path)
    plt.close("all")
    assert len(plot_exec) == len(xm.atoms_from_dict(out["slab"][0]))

    # Relaxation snippet & combined relaxation code obey <=80 cols & AST/ruff
    for r_idx, r_code in enumerate(
        (out["relaxSnippet"], out["combinedRelaxCode"])
    ):
        for lno, line in enumerate(r_code.splitlines(), start=1):
            assert len(line) <= 80, f"Relax line {lno} > 80 cols: {line}"
        ast.parse(r_code)
        assert "unrelaxed" in r_code.lower()
        assert "xm.relax_structure(" in r_code
        ruff_bin = shutil.which("ruff") or (
            "/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff"
        )
        if pathlib.Path(ruff_bin).is_file():
            rf = tmp_path / f"relax_check_{r_idx}.py"
            rf.write_text(r_code, encoding="utf-8")
            subprocess.run(  # noqa: S603
                [ruff_bin, "check", "--select", "E,W,F", "--no-cache", str(rf)],
                check=True,
                capture_output=True,
                text=True,
            )

    # XMCrystIO delegation contract verified
    assert out["delegatedCalls"] == 4
    assert out["delVal"]["delegated"] is True
