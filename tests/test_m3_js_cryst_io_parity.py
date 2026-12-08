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
"""Milestone 3 Node-vs-Python parity suite for XMCrystIO & payload helpers."""

from __future__ import annotations

import json
import math
import pathlib
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest

from xkcd_matchem.core import _editor_codegen
from xkcd_matchem.core import defects
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import symmetry
from xkcd_matchem.data import spacegroups
from xkcd_matchem.io import fidelity
from xkcd_matchem.io import loader
from xkcd_matchem.io.native import cif
from xkcd_matchem.io.native import vasp
from xkcd_matchem.io.native import xyz
from xkcd_matchem.render import _interactive_payload


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_JS_MODULE_PATH = (
    _REPO_ROOT
    / "src"
    / "xkcd_matchem"
    / "data"
    / "templates"
    / "studio_crystallography_io.js"
)
_SAMPLES_DIR = _REPO_ROOT / "src" / "xkcd_matchem" / "data" / "samples"
_NODE_BIN = shutil.which("node")

pytestmark = pytest.mark.skipif(
    _NODE_BIN is None,
    reason="Node.js runtime not available on PATH.",
)

_EXPECTED_DISCLAIMER = (
    "Geometric validation checks interatomic distances and lattice sanity "
    "only; it does not establish thermodynamic stability, electronic "
    "convergence, or force relaxation."
)


def _run_node_json(script_body: str, payload: Any = None) -> Any:
    """Executes ``script_body`` in Node with ``io`` & ``input`` bound."""
    assert _NODE_BIN is not None
    wrapper = (
        f"const io = require({json.dumps(str(_JS_MODULE_PATH))});\n"
        "const fs = require('fs');\n"
        "const rawIn = fs.readFileSync(0, 'utf8');\n"
        "const input = rawIn ? JSON.parse(rawIn) : null;\n"
        "const out = (function() {\n"
        f"{script_body}\n"
        "})();\n"
        "process.stdout.write(JSON.stringify(out === undefined ? null : out));"
    )
    stdin_text = "" if payload is None else json.dumps(payload)
    proc = subprocess.run(  # noqa: S603
        [_NODE_BIN, "-e", wrapper],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node execution failed (exit {proc.returncode}):\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def _atoms_to_js_struct(
    atoms: structure.AtomsData,
    name: str | None = None,
) -> dict[str, Any]:
    """Serializes ``AtomsData`` into the shared JS structure dict shape."""
    base = _editor_codegen.atoms_to_dict(atoms)
    editor_fields = _interactive_payload.serialize_editor_fields(atoms)
    return {
        "name": name or atoms.formula() or "structure",
        "symbols": base["symbols"],
        "positions": base["positions"],
        "cell": base["cell"],
        "pbc": base["pbc"],
        "bonds": [
            [b["i"], b["j"], b["order"], b["shift"]] for b in base["bonds"]
        ],
        **editor_fields,
    }


def test_interactive_payload_spacegroups_periodic_table_and_editor_fields(
    ) -> None:
    sg_payload = _interactive_payload.build_spacegroup_payload()
    compact_json = json.dumps(sg_payload, separators=(",", ":"))
    standard_json = json.dumps(sg_payload)
    assert len(compact_json.encode("utf-8")) < 22 * 1024
    assert len(standard_json.encode("utf-8")) < 22 * 1024
    assert len(sg_payload["specs"]) == 230
    assert len(sg_payload["origin1"]) == 24
    assert sg_payload["hm_to_it"]["fm-3m"] == 225
    assert sg_payload["hm_to_it"]["p21/n"] == 14
    assert sg_payload["hm_to_it"]["r-3mh"] == 166

    pt_payload = _interactive_payload.build_periodic_table_payload()
    assert len(pt_payload) == 118
    seen_cells: set[tuple[int, int]] = set()
    for expected_z, entry in enumerate(pt_payload, start=1):
        assert set(entry) == {
            "z",
            "symbol",
            "name",
            "row",
            "col",
            "category",
            "mass",
            "cov",
            "vdw",
            "en",
        }
        assert entry["z"] == expected_z
        assert 1 <= entry["row"] <= 9
        assert 1 <= entry["col"] <= 18
        grid_pos = (entry["row"], entry["col"])
        assert grid_pos not in seen_cells
        seen_cells.add(grid_pos)
        if 57 <= expected_z <= 71:
            assert entry["row"] == 8
            assert entry["category"] == "lanthanide"
        elif 89 <= expected_z <= 103:
            assert entry["row"] == 9
            assert entry["category"] == "actinide"

    assert pt_payload[0]["symbol"] == "H"
    assert pt_payload[2]["category"] == "alkali_metal"
    assert pt_payload[3]["category"] == "alkaline_earth"
    assert pt_payload[117]["symbol"] == "Og"
    assert pt_payload[117]["category"] == "noble_gas"

    exact_val = math.pi / 7.0
    atoms = fidelity.build_atoms_data(
        symbols=["Fe", "O"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [exact_val, 2.0 / 3.0, 1.0 / 7.0]],
            dtype=np.float64,
        ),
        cell=np.diag([4.2, 4.2, 12.5]),
        pbc=(True, True, False),
        site_ids=np.array([7, 19], dtype=np.int64),
        occupancies=np.array([1.0, 0.85], dtype=np.float64),
        site_species=[{"Fe": 0.6, "Mn": 0.4}, {"O": 0.85}],
        selective_dynamics=np.array([[True, True, False], [False, True, True]]),
        atom_labels=["M_sub", "O_surf"],
        charges=np.array([exact_val, -exact_val], dtype=np.float64),
        magnetic_moments=np.array([[0.0, 0.0, 3.7], [0.0, 0.0, -0.1]]),
        velocities=np.array([[1.0 / 9.0, 0.0, 0.0], [0.0, -1.0 / 9.0, 0.0]]),
        forces=np.array([[0.0, 0.0, exact_val], [0.0, 0.0, -exact_val]]),
        energies={"total": -19.12345678901234, "vdw": -0.3333333333333333},
        metadata={
            "representation_mode": "atomistic",
            "space_group": "Fm-3m",
            "defect_info": {"kind": "vacancy", "site_id": 2},
            "hkl": [1, 1, 0],
            "vacuum": 12.5,
        },
    )
    ed = _interactive_payload.serialize_editor_fields(atoms)
    assert ed["site_ids"] == [7, 19]
    assert ed["site_species"] == [{"Fe": 0.6, "Mn": 0.4}, {"O": 0.85}]
    assert ed["selective_dynamics"] == [
        [True, True, False],
        [False, True, True],
    ]
    assert ed["atom_labels"] == ["M_sub", "O_surf"]
    assert abs(ed["charges"][0] - exact_val) < 1e-15
    assert abs(ed["forces"][0][2] - exact_val) < 1e-15
    assert abs(ed["velocities"][0][0] - (1.0 / 9.0)) < 1e-15
    assert abs(ed["energies"]["total"] - (-19.12345678901234)) < 1e-14
    assert ed["metadata"]["representation_mode"] == "atomistic"
    assert ed["metadata"]["space_group"] == "Fm-3m"
    assert ed["metadata"]["defect_info"] == {"kind": "vacancy", "site_id": 2}
    assert ed["metadata"]["hkl"] == [1, 1, 0]
    assert ed["metadata"]["vacuum"] == 12.5


def test_all_230_space_groups_and_24_origin_choices_node_parity() -> None:
    sg_payload = _interactive_payload.build_spacegroup_payload()
    js_res = _run_node_json(
        """
        const out = { o2: {}, o1: {}, aliases: {} };
        for (let n = 1; n <= 230; n++) {
          const ops = io.expandSpaceGroupOpsJS(n, null, input.sg);
          out.o2[String(n)] = ops.map((op) => [op.rot, op.trans]);
        }
        for (const n of input.twoOrigin) {
          const ops1 = io.expandSpaceGroupOpsJS(n, 1, input.sg);
          out.o1[String(n)] = ops1.map((op) => [op.rot, op.trans]);
        }
        for (const sym of input.aliases) {
          const opsA = io.expandSpaceGroupOpsJS(sym, null, input.sg);
          out.aliases[sym] = opsA.length;
        }
        return out;
        """,
        {
            "sg": sg_payload,
            "twoOrigin": sorted(spacegroups.TWO_ORIGIN_GROUPS),
            "aliases": [
                "P 21/n",
                "P b n m",
                "C m c a",
                "F 4/m -3 2/m",
                "R -3 m :H",
                "Fd-3m:1",
                "Fd-3m:2",
            ],
        },
    )

    for sg_num in range(1, 231):
        py_ops = spacegroups.space_group_operations(sg_num)
        js_ops = js_res["o2"][str(sg_num)]
        assert len(js_ops) == len(py_ops)
        py_sigs = {spacegroups._op_signature(r, t) for r, t in py_ops}
        js_sigs = {
            spacegroups._op_signature(
                np.asarray(r_js, dtype=np.float64),
                np.asarray(t_js, dtype=np.float64),
            )
            for r_js, t_js in js_ops
        }
        assert js_sigs == py_sigs

    for sg_num in sorted(spacegroups.TWO_ORIGIN_GROUPS):
        py_o1 = spacegroups.space_group_operations(sg_num, origin_choice=1)
        js_o1 = js_res["o1"][str(sg_num)]
        assert len(js_o1) == len(py_o1)
        py_sigs1 = {spacegroups._op_signature(r, t) for r, t in py_o1}
        js_sigs1 = {
            spacegroups._op_signature(
                np.asarray(r_js, dtype=np.float64),
                np.asarray(t_js, dtype=np.float64),
            )
            for r_js, t_js in js_o1
        }
        assert js_sigs1 == py_sigs1

    assert js_res["aliases"]["P 21/n"] == 4
    assert js_res["aliases"]["P b n m"] == 8
    assert js_res["aliases"]["C m c a"] == 16
    assert js_res["aliases"]["F 4/m -3 2/m"] == 192
    assert js_res["aliases"]["R -3 m :H"] == 36
    assert js_res["aliases"]["Fd-3m:1"] == 192
    assert js_res["aliases"]["Fd-3m:2"] == 192


@pytest.mark.parametrize("gamma_deg", [45.0, 135.0])
def test_linear_algebra_lll_mic_and_skewed_triclinic_validation_parity(
    gamma_deg: float,
) -> None:
    py_cell = geometry.cell_vectors_from_parameters(
        5.2, 5.4, 6.1, 74.0, 106.0, gamma_deg
    )
    u_shear = np.array([[1, 2, 3], [0, 1, 2], [0, 0, 1]], dtype=np.float64)
    sheared_cell = u_shear @ py_cell

    # Place two Cu atoms near opposite oblique faces so naive mod-1 misses clash
    frac_pts = np.array(
        [
            [0.01, 0.01, 0.01],
            [0.98, 0.99, 0.99],
            [0.45, 0.52, 0.48],
        ],
        dtype=np.float64,
    )
    crys = structure.AtomsData.from_fractional(
        symbols=["Cu", "Cu", "O"],
        frac_positions=frac_pts,
        cell=sheared_cell,
    )
    ref_crys = structure.AtomsData.from_fractional(
        symbols=["Cu", "O"],
        frac_positions=frac_pts[1:],
        cell=sheared_cell,
    )
    py_rep = defects.validate_structure(crys, reference=ref_crys)
    assert not py_rep.is_geometrically_valid
    assert len(py_rep.clashing_pairs) >= 1

    test_drs = [
        [4.9, -3.7, 2.2],
        [-11.3, 8.4, -5.1],
        (crys.positions[1] - crys.positions[0]).tolist(),
    ]
    py_mics = geometry.minimum_image_vector(
        np.asarray(test_drs, dtype=np.float64),
        sheared_cell,
        (True, True, True),
    )
    py_ws_diam = 2.0 * geometry.max_min_image_radius(
        sheared_cell, (True, True, True)
    )

    js_res = _run_node_json(
        """
        const cell = io.cellparToCell(input.cellpar);
        const parRt = io.cellToCellpar(cell);
        const inv = io.inv3x3(input.sheared);
        const det = io.det3x3(input.sheared);
        const lll = io.lllReduceJS(input.sheared);
        const mics = input.drs.map(
          (dr) => io.minimumImageVectorJS(input.sheared, [true, true, true], dr)
        );
        const ws = io.wignerSeitzDiameterJS(input.sheared, [true, true, true]);
        const val = io.validateStructureJS(
          input.struct,
          { reference: input.refStruct }
        );
        return { cell, parRt, inv, det, lll, mics, ws, val };
        """,
        {
            "cellpar": [5.2, 5.4, 6.1, 74.0, 106.0, gamma_deg],
            "sheared": sheared_cell.tolist(),
            "drs": test_drs,
            "struct": _atoms_to_js_struct(crys),
            "refStruct": _atoms_to_js_struct(ref_crys),
        },
    )

    assert np.allclose(js_res["cell"], py_cell, atol=1e-13)
    assert np.allclose(
        js_res["parRt"], [5.2, 5.4, 6.1, 74.0, 106.0, gamma_deg], atol=1e-12
    )
    assert js_res["det"] == pytest.approx(float(np.linalg.det(sheared_cell)))
    assert np.allclose(
        np.asarray(js_res["inv"]) @ sheared_cell, np.eye(3), atol=1e-12
    )
    assert abs(float(np.linalg.det(js_res["lll"]))) == pytest.approx(
        abs(float(np.linalg.det(sheared_cell))), rel=1e-12
    )
    assert np.allclose(js_res["mics"], py_mics, atol=1e-12)
    assert js_res["ws"] == pytest.approx(py_ws_diam, abs=1e-12)

    val = js_res["val"]
    assert val["isGeometricallyValid"] == py_rep.is_geometrically_valid
    assert val["atomCount"] == py_rep.atom_count
    assert val["formula"] == py_rep.formula
    assert val["volume"] == pytest.approx(py_rep.volume or 0.0, rel=1e-12)
    assert val["minDistance"] == pytest.approx(
        py_rep.min_distance or 0.0, abs=1e-12
    )
    assert len(val["clashingPairs"]) == len(py_rep.clashing_pairs)
    for js_pair, py_pair in zip(
        val["clashingPairs"], py_rep.clashing_pairs, strict=True
    ):
        assert js_pair[0] == py_pair[0]
        assert js_pair[1] == py_pair[1]
        assert js_pair[2] == pytest.approx(py_pair[2], abs=1e-12)
    assert val["wignerSeitzDiameter"] == pytest.approx(
        py_rep.wigner_seitz_diameter or 0.0, abs=1e-12
    )
    assert val["periodicImageWarning"] == py_rep.periodic_image_warning
    assert val["stoichiometryDelta"] == py_rep.stoichiometry_delta
    assert val["disclaimer"] == _EXPECTED_DISCLAIMER


def test_disordered_cif_and_skewed_cif_roundtrip_parity(
    tmp_path: pathlib.Path,
) -> None:
    disordered_cif = (
        "data_Fe05Mn05O\n"
        "_publ_section_title\n"
        ";\n"
        "Disordered rocksalt Fe0.5Mn0.5O multiline block\n"
        ";\n"
        "_cell_length_a 4.2800(3)\n"
        "_cell_length_b 4.2800(3)\n"
        "_cell_length_c 4.2800(3)\n"
        "_cell_angle_alpha 90.0\n"
        "_cell_angle_beta 90.0\n"
        "_cell_angle_gamma 90.0\n"
        "_space_group_name_H-M_alt 'F m -3 m'\n"
        "_space_group_IT_number 225\n"
        "loop_\n"
        "  _atom_site_label\n"
        "  _atom_site_type_symbol\n"
        "  _atom_site_fract_x\n"
        "  _atom_site_fract_y\n"
        "  _atom_site_fract_z\n"
        "  _atom_site_occupancy\n"
        "  Mn1 Mn2+ 0.0 0.0 0.0 0.50(1)\n"
        "  Fe1 Fe2+ 0.0 0.0 0.0 0.50(1)\n"
        "  O1  O2-  0.5 0.5 0.5 1.0\n"
    )
    cif_path = tmp_path / "femn_o.cif"
    cif_path.write_text(disordered_cif, encoding="utf-8")
    py_atoms = cif.read_cif(cif_path)
    assert len(py_atoms) == 8

    skew_cif = (
        "data_skew\n"
        "_cell_length_a 5.0\n_cell_length_b 5.0\n_cell_length_c 6.0\n"
        "_cell_angle_alpha 75.0\n_cell_angle_beta 105.0\n"
        "_cell_angle_gamma 135.0\n"
        "loop_\n  _space_group_symop_operation_xyz\n"
        "  'x, y, z'\n  '-x, -y, -z'\n"
        "loop_\n  _atom_site_label\n  _atom_site_type_symbol\n"
        "  _atom_site_fract_x\n  _atom_site_fract_y\n  _atom_site_fract_z\n"
        "  Cu1 Cu 0.9996 0.0004 0.0000\n"
        "  O1  O  0.2500 0.3500 0.1500\n"
    )
    skew_path = tmp_path / "skew.cif"
    skew_path.write_text(skew_cif, encoding="utf-8")
    py_skew = cif.read_cif(skew_path)

    si_cif_text = (_SAMPLES_DIR / "si_diamond.cif").read_text(encoding="utf-8")
    py_si = loader.load("si_diamond.cif")
    assert isinstance(py_si, structure.AtomsData)

    js_res = _run_node_json(
        """
        const parsed = io.parseStructureTextJS(
          "femn_o.cif", input.disorderedCif, { spacegroups_table: input.sg }
        );
        const val = io.validateStructureJS(parsed);
        const written = io.writeCIFJS(parsed);
        const reread = io.parseCIFJS(written);
        const skew = io.parseCIFJS(input.skewCif);
        const si = io.parseCIFJS(input.siCif);
        return { parsed, val, written, reread, skew, si };
        """,
        {
            "disorderedCif": disordered_cif,
            "skewCif": skew_cif,
            "siCif": si_cif_text,
            "sg": _interactive_payload.build_spacegroup_payload(),
        },
    )

    js_parsed = js_res["parsed"]
    assert js_parsed["symbols"] == py_atoms.symbols
    assert np.allclose(js_parsed["positions"], py_atoms.positions, atol=1e-10)
    assert js_parsed["site_species"] == py_atoms.site_species
    assert js_res["val"]["hasPartialOccupancy"] is True
    assert js_res["val"]["isGeometricallyValid"] is True
    assert js_res["val"]["minDistance"] == pytest.approx(2.14, abs=1e-4)

    js_reread = js_res["reread"]
    assert js_reread["symbols"] == py_atoms.symbols
    assert np.allclose(js_reread["positions"], py_atoms.positions, atol=1e-6)
    assert js_reread["site_species"] == py_atoms.site_species

    # Cross-language check: Python cif.read_cif reads JS writeCIFJS output
    js_out_path = tmp_path / "from_js.cif"
    js_out_path.write_text(js_res["written"], encoding="utf-8")
    py_from_js = cif.read_cif(js_out_path)
    assert py_from_js.symbols == py_atoms.symbols
    assert np.allclose(py_from_js.positions, py_atoms.positions, atol=1e-6)
    assert py_from_js.site_species == py_atoms.site_species

    assert js_res["skew"]["symbols"] == py_skew.symbols
    assert np.allclose(
        js_res["skew"]["positions"], py_skew.positions, atol=1e-9
    )
    assert js_res["si"]["symbols"] == py_si.symbols
    assert np.allclose(js_res["si"]["positions"], py_si.positions, atol=1e-9)


def test_poscar_vasp4_vasp5_selective_extxyz_and_pdb_parity(
    tmp_path: pathlib.Path,
) -> None:
    # 1. VASP 5 Selective dynamics + species grouping permutation
    vasp5_atoms = fidelity.build_atoms_data(
        symbols=["Fe", "O", "Fe", "O"],
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [2.0, 2.0, 0.0],
            ],
            dtype=np.float64,
        ),
        cell=np.diag([4.0, 4.0, 10.0]),
        pbc=(True, True, True),
        selective_dynamics=np.array(
            [
                [True, True, False],
                [False, False, False],
                [True, False, True],
                [True, True, True],
            ]
        ),
        site_ids=np.array([10, 20, 30, 40], dtype=np.int64),
    )

    # 2. VASP 4 with 3-component vector scale & Cartesian coordinates
    vasp4_text = (
        "Ti O\n"
        "2.0 2.0 3.0\n"
        "1.0 0.0 0.0\n"
        "0.0 1.0 0.0\n"
        "0.0 0.0 1.0\n"
        "1 1\n"
        "Selective dynamics\n"
        "Cartesian\n"
        "0.0 0.0 0.0 T T F\n"
        "0.5 0.5 0.5 F F T\n"
    )
    vasp4_path = tmp_path / "POSCAR_v4"
    vasp4_path.write_text(vasp4_text, encoding="utf-8")
    py_vasp4 = vasp.read_poscar(vasp4_path)

    # 3. Full-property extXYZ
    ext_atoms = fidelity.build_atoms_data(
        symbols=["Pt", "C", "O"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.85], [0.0, 0.0, 3.00]],
            dtype=np.float64,
        ),
        cell=np.array(
            [[2.8, 0.0, 0.0], [1.4, 2.42487, 0.0], [0.0, 0.0, 15.0]],
            dtype=np.float64,
        ),
        pbc=(True, True, False),
        forces=np.array(
            [[0.01, -0.02, 0.0], [0.0, 0.0, 0.15], [-0.01, 0.02, -0.15]],
            dtype=np.float64,
        ),
        velocities=np.array(
            [[0.001, 0.0, 0.0], [0.0, 0.002, 0.0], [0.0, 0.0, -0.003]],
            dtype=np.float64,
        ),
        charges=np.array([-0.12, 0.28, -0.16], dtype=np.float64),
        magnetic_moments=np.array(
            [[0.0, 0.0, 0.6], [0.0, 0.0, 0.0], [0.0, 0.0, -0.1]],
            dtype=np.float64,
        ),
        occupancies=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        site_ids=np.array([4, 9, 15], dtype=np.int64),
        selective_dynamics=np.array(
            [[False, False, False], [True, True, False], [True, True, True]]
        ),
        atom_labels=["Pt_surf", "C ads", "O_tip"],
        energies={"total": -18.654321, "dispersion": -0.4125},
    )

    neb_xyz_text = (_SAMPLES_DIR / "sn2_neb.xyz").read_text(encoding="utf-8")
    ala_pdb_text = (_SAMPLES_DIR / "alaninedipeptide.pdb").read_text(
        encoding="utf-8"
    )
    py_ala = loader.load("alaninedipeptide.pdb")
    assert isinstance(py_ala, structure.AtomsData)

    occ_pdb_text = (
        "CRYST1   25.000   25.000   25.000  90.00  90.00  90.00 P 1"
        "           1\n"
        "HETATM    1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00"
        "           C\n"
        "HETATM    2  O1  LIG A   1       1.210   0.000   0.000  0.65  0.00"
        "           O\n"
        "CONECT    1    2    2\n"
        "CONECT    2    1    1\n"
        "END\n"
    )
    cube_text = (_SAMPLES_DIR / "water_homo.cube").read_text(encoding="utf-8")
    sdf_text = (_SAMPLES_DIR / "benzene.sdf").read_text(encoding="utf-8")

    js_res = _run_node_json(
        """
        const posText = io.writePOSCARJS(input.vasp5);
        const posRt = io.parseStructureTextJS("POSCAR", posText);
        const v4 = io.parsePOSCARJS(input.vasp4Text);
        const extText = io.exportStructureTextJS(input.extAtoms, "extxyz");
        const extRt = io.parseStructureTextJS("slab.extxyz", extText);
        const neb = io.parseXYZJS(input.nebText);
        const ala = io.parsePDBJS("alaninedipeptide.pdb", input.alaText);
        const occPdb = io.parseStructureTextJS("lig.pdb", input.occPdbText);
        const cube = io.parseStructureTextJS("water_homo.cube", input.cubeText);
        const sdf = io.parseStructureTextJS("benzene.sdf", input.sdfText);
        return {
          posText,
          posRt,
          v4,
          extText,
          extRt,
          nebCount: neb.frames.length,
          ala,
          occPdb,
          cube,
          sdf,
        };
        """,
        {
            "vasp5": _atoms_to_js_struct(vasp5_atoms),
            "vasp4Text": vasp4_text,
            "extAtoms": _atoms_to_js_struct(ext_atoms),
            "nebText": neb_xyz_text,
            "alaText": ala_pdb_text,
            "occPdbText": occ_pdb_text,
            "cubeText": cube_text,
            "sdfText": sdf_text,
        },
    )

    # Check JS-written POSCAR parsed by Python read_poscar & JS parsePOSCARJS
    pos_out = tmp_path / "POSCAR_js"
    pos_out.write_text(js_res["posText"], encoding="utf-8")
    py_pos_rt = vasp.read_poscar(pos_out)
    assert py_pos_rt.symbols == ["Fe", "Fe", "O", "O"]
    assert js_res["posRt"]["symbols"] == ["Fe", "Fe", "O", "O"]
    assert np.allclose(
        js_res["posRt"]["positions"], py_pos_rt.positions, atol=1e-10
    )
    assert js_res["posRt"]["selective_dynamics"] == [
        [True, True, False],
        [True, False, True],
        [False, False, False],
        [True, True, True],
    ]

    assert js_res["v4"]["symbols"] == py_vasp4.symbols
    assert np.allclose(js_res["v4"]["cell"], py_vasp4.cell, atol=1e-12)
    assert np.allclose(
        js_res["v4"]["positions"], py_vasp4.positions, atol=1e-12
    )
    assert js_res["v4"]["selective_dynamics"] == [
        [True, True, False],
        [False, False, True],
    ]

    # Check JS-written extXYZ parsed by Python xyz.read_xyz & JS parseXYZJS
    ext_out = tmp_path / "slab_js.extxyz"
    ext_out.write_text(js_res["extText"], encoding="utf-8")
    py_ext_rt = xyz.read_xyz(ext_out)
    ext_rt = js_res["extRt"]
    assert ext_rt["symbols"] == ext_atoms.symbols == py_ext_rt.symbols
    assert ext_rt["pbc"] == [True, True, False]
    assert np.allclose(ext_rt["cell"], ext_atoms.cell, atol=1e-10)
    assert np.allclose(ext_rt["positions"], ext_atoms.positions, atol=1e-9)
    assert np.allclose(ext_rt["forces"], ext_atoms.forces, atol=1e-9)
    assert np.allclose(ext_rt["velocities"], ext_atoms.velocities, atol=1e-9)
    assert np.allclose(ext_rt["charges"], ext_atoms.charges, atol=1e-9)
    assert np.allclose(
        ext_rt["magnetic_moments"], ext_atoms.magnetic_moments, atol=1e-9
    )
    assert ext_rt["site_ids"] == [4, 9, 15]
    assert ext_rt["selective_dynamics"] == [
        [False, False, False],
        [True, True, False],
        [True, True, True],
    ]
    assert ext_rt["atom_labels"] == ["Pt_surf", "C ads", "O_tip"]
    assert ext_rt["energies"]["total"] == pytest.approx(-18.654321)
    assert ext_rt["energies"]["dispersion"] == pytest.approx(-0.4125)

    assert js_res["nebCount"] == 9
    ala = js_res["ala"]
    assert ala["cell"] is None
    assert ala["pbc"] == [False, False, False]
    assert ala["symbols"] == py_ala.symbols
    assert np.allclose(ala["positions"], py_ala.positions, atol=1e-12)
    assert len(ala["bonds"]) == len(py_ala.bonds)
    assert any(b[2] == 2.0 for b in ala["bonds"])

    occ_pdb = js_res["occPdb"]
    assert occ_pdb["cell"] is None
    assert occ_pdb["occupancies"] == pytest.approx([1.0, 0.65])
    assert occ_pdb["bonds"][0][2] == pytest.approx(2.0)
    assert js_res["cube"]["symbols"] == ["O", "H", "H"]
    assert len(js_res["sdf"]["symbols"]) == 12


def test_symmetry_orbits_niggli_primitive_and_standardize_parity() -> None:
    nacl = loader.load("nacl.cif")
    si = loader.load("si_diamond.cif")
    assert isinstance(nacl, structure.AtomsData)
    assert isinstance(si, structure.AtomsData)

    wurtzite = structure.AtomsData.from_cell_parameters(
        symbols=["Zn", "Zn", "O", "O"],
        frac_positions=np.array(
            [
                [1.0 / 3.0, 2.0 / 3.0, 0.0],
                [2.0 / 3.0, 1.0 / 3.0, 0.5],
                [1.0 / 3.0, 2.0 / 3.0, 0.382],
                [2.0 / 3.0, 1.0 / 3.0, 0.882],
            ]
        ),
        a=3.25,
        b=3.25,
        c=5.21,
        gamma=120.0,
    )
    rutile = structure.AtomsData.from_cell_parameters(
        symbols=["Ti", "Ti", "O", "O", "O", "O"],
        frac_positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.305, 0.305, 0.0],
                [0.695, 0.695, 0.0],
                [0.805, 0.195, 0.5],
                [0.195, 0.805, 0.5],
            ]
        ),
        a=4.594,
        b=4.594,
        c=2.959,
    )
    monoclinic_p21c = structure.AtomsData.from_fractional(
        symbols=["Si"] * 4 + ["O"] * 4,
        frac_positions=np.vstack(
            [
                np.mod(r @ np.array([0.13, 0.21, 0.34]) + t, 1.0)
                for r, t in spacegroups.space_group_operations(14)
            ]
            + [
                np.mod(r @ np.array([0.29, 0.43, 0.17]) + t, 1.0)
                for r, t in spacegroups.space_group_operations(14)
            ]
        ),
        cell=geometry.cell_vectors_from_parameters(
            5.4, 6.5, 7.6, 90.0, 108.0, 90.0
        ),
    )

    cases = {
        "nacl": nacl,
        "si": si,
        "wurtzite": wurtzite,
        "rutile": rutile,
        "p21c": monoclinic_p21c,
    }
    py_sym = {k: symmetry.analyze_symmetry(v) for k, v in cases.items()}

    u_shear = np.array([[1, 2, 3], [0, 1, 2], [0, 0, 1]], dtype=np.float64)
    si_prim_py = symmetry.find_primitive_cell(si)
    assert si_prim_py.cell is not None
    skew_si = si_prim_py.copy()
    skew_si.cell = u_shear @ si_prim_py.cell
    skew_si = skew_si.wrap_positions()
    py_niggli = symmetry.niggli_reduce(skew_si)
    assert py_niggli.cell is not None
    py_si_std = symmetry.standardize_cell(si_prim_py, to_primitive=False)

    asym_tric = structure.AtomsData.from_fractional(
        symbols=["Cu", "O"],
        frac_positions=np.array([[0.0, 0.0, 0.0], [0.23, 0.41, 0.67]]),
        cell=u_shear
        @ geometry.cell_vectors_from_parameters(
            4.1, 5.3, 6.7, 79.0, 84.0, 72.0
        ),
    )
    py_asym_niggli = symmetry.niggli_reduce(asym_tric)
    assert py_asym_niggli.cell is not None

    js_res = _run_node_json(
        """
        const sym = {};
        for (const [k, st] of Object.entries(input.cases)) {
          sym[k] = io.analyzeSymmetryJS(st, 1e-3, input.sg);
        }
        const siPrim = io.findPrimitiveCellJS(input.cases.si, 1e-3);
        const siPrimSym = io.analyzeSymmetryJS(siPrim, 1e-3, input.sg);
        const siStd = io.standardizeCellJS(
          siPrim, { toPrimitive: false, symprec: 1e-3 }
        );
        const naclSuperPrim = io.findPrimitiveCellJS(input.naclSuper, 1e-3);
        const skewRed = io.niggliReduceJS(input.skewSi);
        const asymRed = io.niggliReduceJS(input.asymTric);
        return {
          sym,
          siPrim,
          siPrimSym,
          siStd,
          naclSuperPrim,
          skewRed,
          asymRed,
        };
        """,
        {
            "cases": {k: _atoms_to_js_struct(v) for k, v in cases.items()},
            "naclSuper": _atoms_to_js_struct(nacl.repeat((2, 2, 2))),
            "skewSi": _atoms_to_js_struct(skew_si),
            "asymTric": _atoms_to_js_struct(asym_tric),
            "sg": _interactive_payload.build_spacegroup_payload(),
        },
    )

    for key, py_ds in py_sym.items():
        js_ds = js_res["sym"][key]
        assert js_ds["spaceGroupNumber"] == py_ds.space_group_number
        assert js_ds["spaceGroupSymbol"] == py_ds.space_group_symbol
        assert js_ds["crystalSystem"] == py_ds.crystal_system
        assert js_ds["pointGroup"] == py_ds.point_group
        assert js_ds["centering"] == py_ds.centering
        assert len(js_ds["rotations"]) == len(py_ds.rotations)
        assert js_ds["equivalentAtoms"] == py_ds.equivalent_atoms.tolist()
        assert js_ds["siteMultiplicities"] == py_ds.site_multiplicities.tolist()
        assert js_ds["wyckoffMultiplicities"] == py_ds.wyckoff_multiplicities

    assert len(js_res["siPrim"]["symbols"]) == 2
    assert np.allclose(js_res["siPrim"]["cell"], si_prim_py.cell, atol=1e-10)
    assert js_res["siPrimSym"]["spaceGroupNumber"] == 227
    assert len(js_res["siStd"]["symbols"]) == 8
    assert np.allclose(js_res["siStd"]["cell"], py_si_std.cell, atol=1e-6)
    assert len(js_res["naclSuperPrim"]["symbols"]) == 2

    js_skew_cell = np.asarray(js_res["skewRed"]["cell"], dtype=np.float64)
    assert np.allclose(
        js_skew_cell @ js_skew_cell.T,
        py_niggli.cell @ py_niggli.cell.T,
        atol=1e-10,
    )
    assert np.allclose(
        js_res["asymRed"]["cell"], py_asym_niggli.cell, atol=1e-10
    )


def test_assess_export_fidelity_schematic_disorder_blocks_and_loss_parity(
    ) -> None:
    schematic = structure.AtomsData(
        symbols=["Si", "Si"],
        positions=np.array([[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]]),
        cell=np.diag([5.43, 5.43, 5.43]),
        pbc=(True, True, True),
        metadata={"representation_mode": "schematic"},
    )
    disordered = fidelity.build_atoms_data(
        symbols=["Fe", "O", "Fe", "O"],
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [2.1, 0.0, 0.0],
                [0.0, 2.1, 0.0],
                [2.1, 2.1, 0.0],
            ]
        ),
        cell=np.diag([4.2, 4.2, 12.0]),
        pbc=(True, True, False),
        charges=np.array([1.5, -1.5, 1.5, -1.5]),
        forces=np.array([[0.0, 0.0, 0.1]] * 4),
        site_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        occupancies=np.array([1.0, 0.85, 1.0, 1.0]),
        site_species=[
            {"Fe": 0.5, "Mn": 0.5},
            {"O": 0.85},
            {"Fe": 1.0},
            {"O": 1.0},
        ],
    )

    py_cif_rep = fidelity.assess_export_fidelity(disordered, "cif")
    py_pos_allow = fidelity.assess_export_fidelity(
        disordered, "poscar", allow_disorder=True
    )
    py_schem_allow = fidelity.assess_export_fidelity(
        schematic, "extxyz", allow_disorder=True
    )

    js_res = _run_node_json(
        """
        const schemBlocks = {};
        const disBlocks = {};
        for (const fmt of ["poscar", "xyz", "extxyz"]) {
          schemBlocks[fmt] = io.assessExportFidelityJS(input.schematic, fmt);
          disBlocks[fmt] = io.assessExportFidelityJS(input.disordered, fmt);
        }
        let threwOnBlocked = false;
        try {
          io.exportStructureTextJS(input.disordered, "poscar");
        } catch (err) {
          const rx = /partial occupancies|site_species/i;
          threwOnBlocked = rx.test(String(err));
        }
        const cifRep = io.assessExportFidelityJS(input.disordered, "cif");
        const posAllow = io.assessExportFidelityJS(
          input.disordered, "poscar", { allowDisorder: true }
        );
        const schemAllow = io.assessExportFidelityJS(
          input.schematic, "extxyz", { allowDisorder: true }
        );
        return {
          schemBlocks,
          disBlocks,
          threwOnBlocked,
          cifRep,
          posAllow,
          schemAllow,
        };
        """,
        {
            "schematic": _atoms_to_js_struct(schematic),
            "disordered": _atoms_to_js_struct(disordered),
        },
    )

    assert js_res["threwOnBlocked"] is True
    for fmt in ("poscar", "xyz", "extxyz"):
        s_rep = js_res["schemBlocks"][fmt]
        assert s_rep["canExport"] is False
        assert s_rep["isSchematic"] is True
        assert "schematic" in s_rep["blockReason"].lower()

        d_rep = js_res["disBlocks"][fmt]
        assert d_rep["canExport"] is False
        assert d_rep["hasUnresolvedDisorder"] is True
        assert "realize_disordered_supercell" in d_rep["blockReason"]

    cif_rep = js_res["cifRep"]
    assert cif_rep["canExport"] is True
    assert cif_rep["blockReason"] is None
    assert cif_rep["preservedFields"] == list(py_cif_rep.preserved_fields)
    assert cif_rep["droppedFields"] == list(py_cif_rep.dropped_fields)
    assert "site_species" in cif_rep["preservedFields"]

    pos_allow = js_res["posAllow"]
    assert pos_allow["canExport"] is True
    assert pos_allow["reorderedSites"] is True
    assert pos_allow["sitePermutation"] == list(
        py_pos_allow.site_permutation or ()
    )
    assert pos_allow["preservedFields"] == list(py_pos_allow.preserved_fields)
    assert pos_allow["droppedFields"] == list(py_pos_allow.dropped_fields)

    schem_allow = js_res["schemAllow"]
    assert schem_allow["canExport"] is True
    assert schem_allow["droppedFields"] == list(py_schem_allow.dropped_fields)


def test_measurements_aperiodic_json_and_payload_null_branches() -> None:
    bare = structure.AtomsData(
        symbols=["H", "O", "O", "H"],
        positions=np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.4, 0.0, 0.0],
                [1.4, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
    )
    ed_bare = _interactive_payload.serialize_editor_fields(bare)
    assert ed_bare["site_ids"] == [0, 1, 2, 3]
    assert ed_bare["occupancies"] is None
    assert ed_bare["site_species"] is None
    assert ed_bare["selective_dynamics"] is None
    assert ed_bare["atom_labels"] is None
    assert ed_bare["charges"] is None
    assert ed_bare["magnetic_moments"] is None
    assert ed_bare["velocities"] is None
    assert ed_bare["forces"] is None
    assert ed_bare["energies"] == {}

    js_struct = _atoms_to_js_struct(bare, name="H2O2")
    session_json = json.dumps({"schema_version": "1.0", "current": js_struct})
    nacl_cif = (_SAMPLES_DIR / "nacl.cif").read_text(encoding="utf-8")

    js_res = _run_node_json(
        """
        const d12 = io.measureDistanceJS(input.mol, 1, 2);
        const ang012 = io.measureAngleJS(input.mol, 0, 1, 2);
        const dih = io.measureDihedralJS(input.mol, 0, 1, 2, 3);
        const aperSym = io.analyzeSymmetryJS(input.mol);
        const fromSession = io.parseStructureTextJS(
          "h2o2.session.json", input.sessionJson
        );
        const naclCamel = io.parseStructureTextJS("nacl.cif", input.naclCif, {
          spacegroupsTable: input.sg,
          periodicTable: input.pt,
        });
        return { d12, ang012, dih, aperSym, fromSession, naclCamel };
        """,
        {
            "mol": js_struct,
            "sessionJson": session_json,
            "naclCif": nacl_cif,
            "sg": _interactive_payload.build_spacegroup_payload(),
            "pt": _interactive_payload.build_periodic_table_payload(),
        },
    )

    assert js_res["d12"] == pytest.approx(1.4, abs=1e-12)
    assert js_res["ang012"] == pytest.approx(90.0, abs=1e-12)
    assert abs(js_res["dih"]) == pytest.approx(90.0, abs=1e-12)
    assert js_res["aperSym"]["crystalSystem"] == "aperiodic"
    assert js_res["aperSym"]["equivalentAtoms"] == [0, 1, 2, 3]
    assert js_res["fromSession"]["symbols"] == ["H", "O", "O", "H"]
    assert len(js_res["naclCamel"]["symbols"]) == 8

