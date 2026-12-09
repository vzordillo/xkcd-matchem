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
"""Tests StructureSession undo/redo, JSON round-trip, and <1e-12 A codegen."""

from __future__ import annotations

from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm


def _exec_session_code(code: str, var_name: str = "atoms") -> xm.AtomsData:
    """Verifies <=80-col PEP-8 compliance and executes generated code."""
    for idx, line in enumerate(code.splitlines(), start=1):
        assert len(line) <= 80, (
            f"Line {idx} exceeds 80 cols ({len(line)}): {line}"
        )
    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102  # pylint: disable=exec-used
    out = ns[var_name]
    assert isinstance(out, xm.AtomsData)
    return out


def _assert_atoms_parity(
    actual: xm.AtomsData,
    expected: xm.AtomsData,
    tol: float = 1e-12,
) -> None:
    """Asserts <1e-12 A coordinate, cell, symbol, PBC, and site_id parity."""
    assert actual.symbols == expected.symbols
    assert actual.pbc == expected.pbc
    assert actual.site_ids is not None
    assert expected.site_ids is not None
    assert np.array_equal(actual.site_ids, expected.site_ids)
    if len(expected) > 0:
        pos_err = float(np.max(np.abs(actual.positions - expected.positions)))
        assert pos_err < tol, f"Position drift {pos_err:.3e} A >= {tol:.1e} A"
    if expected.cell is not None:
        assert actual.cell is not None
        cell_err = float(np.max(np.abs(actual.cell - expected.cell)))
        assert cell_err < tol, f"Cell drift {cell_err:.3e} A >= {tol:.1e} A"
    else:
        assert actual.cell is None


def test_session_undo_redo_diff_json_and_codegen_parity() -> None:
    """Multi-step crystal workflow round-trips JSON and <1e-12 A Python code."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    session = xm.StructureSession(si)
    assert not session.can_undo
    assert not session.can_redo

    # 1. Primitive cell -> general 3x3 supercell -> doping -> defects -> strain
    session.find_primitive_cell(symprec=1e-3)
    assert len(session.current_atoms) == 2

    session.make_supercell([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    assert len(session.current_atoms) == 8

    _, dope_rep = session.dope_sublattice("Si", "Ge", 0.25, seed=7)
    assert dope_rep.substituted_count == 2
    assert session.last_report == dope_rep

    sids = session.current_atoms.site_ids
    assert sids is not None
    vac_id = int(sids[0])
    session.create_vacancy(vac_id)
    session.create_interstitial("Li", position="voronoi", rank=0)
    session.apply_strain(
        [0.01, -0.005, 0.02, 0.0, 0.0, 0.01], mode="engineering"
    )
    session.transform_sites(
        site_ids=[int(sids[2])],
        translation=[0.04, -0.03, 0.02],
        rotation_deg=8.0,
        axis=[0.0, 0.0, 1.0],
        pivot="com",
    )
    session.wrap_positions()
    session.center_in_cell(axes=(0, 1))

    diff = session.diff_summary()
    assert diff.pristine_atom_count == 8
    assert diff.current_atom_count == 8
    assert diff["operation_count"] == 9
    assert "Ge" in diff.stoichiometry_delta
    assert "Li" in diff.stoichiometry_delta
    assert len(diff.added_site_ids) >= 1

    val_rep = session.validate()
    assert val_rep.stoichiometry_delta == diff.stoichiometry_delta
    assert "thermodynamic" in val_rep.disclaimer.lower()

    # Undo 2 steps, verify redo stack, serialize JSON WITH active redo stack!
    snap_before_undo = session.current_atoms
    session.undo()
    session.undo()
    assert session.can_undo
    assert session.can_redo
    assert len(session.redo_stack) == 2

    json_str = session.to_json(indent=2)
    restored = xm.StructureSession.from_json(json_str)
    assert len(restored.history) == len(session.history)
    assert len(restored.redo_stack) == 2
    _assert_atoms_parity(restored.current_atoms, session.current_atoms)

    # Redo both steps on restored session -> exact parity with snap_before_undo
    restored.redo()
    restored.redo()
    assert not restored.can_redo
    _assert_atoms_parity(restored.current_atoms, snap_before_undo)

    # Generated Python code (both standalone literal & source_expr) < 1e-12 A!
    code_full = restored.to_python_code(var_name="edited_si")
    assert "import numpy as np" in code_full
    exec_full = _exec_session_code(code_full, var_name="edited_si")
    _assert_atoms_parity(exec_full, restored.current_atoms, tol=1e-12)

    code_src = restored.to_python_code(
        var_name="si_mod",
        source_expr='xm.load("si_diamond.cif")',
    )
    assert "import numpy as np" not in code_src
    exec_src = _exec_session_code(code_src, var_name="si_mod")
    _assert_atoms_parity(exec_src, restored.current_atoms, tol=1e-12)

    # Branching history after undo clears redo_stack; reset restores pristine.
    restored.undo()
    assert restored.can_redo
    restored.niggli_reduce()
    assert not restored.can_redo
    code_niggli = restored.to_python_code()
    _assert_atoms_parity(
        _exec_session_code(code_niggli), restored.current_atoms, tol=1e-12
    )
    restored.reset()
    _assert_atoms_parity(restored.current_atoms, si, tol=1e-14)


def test_session_molecular_slab_planar_defects_and_disorder_codegen() -> None:
    """Covers add/remove/set_positions, slabs, interfaces, twins & disorder."""
    # 1. Molecular editing with bonds, charges, magmoms, selective dynamics
    mol = xm.AtomsData(
        symbols=["O", "H", "H"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
        ),
        bonds=[xm.Bond(0, 1, 1.0), xm.Bond(0, 2, 1.0)],
        charges=np.array([-0.8, 0.4, 0.4]),
        magnetic_moments=np.array([0.0, 0.1, -0.1]),
        atom_labels=["O1", "H1", "H2"],
        metadata={"note": "A" * 95},
    )
    msess = xm.StructureSession(mol)
    msess.add_atom(
        "F",
        [0.0, 0.0, 1.85],
        charge=-0.2,
        magnetic_moment=[0.0, 0.0, 0.5],
        label="F_ad",
        selective_dynamics=[True, True, False],
    )
    msess.set_positions([[0.0, 0.0, 1.92]], site_ids=[3])
    msess.remove_sites(1)
    assert len(msess.current_atoms) == 3
    assert len(msess.current_atoms.bonds) == 1
    mcode = msess.to_python_code(var_name="water_f")
    _assert_atoms_parity(
        _exec_session_code(mcode, "water_f"), msess.current_atoms, tol=1e-12
    )

    # 2. Disordered crystal -> realize supercell -> set_cell -> antisite
    dis = xm.AtomsData.from_cell_parameters(
        symbols=["Fe", "O"],
        frac_positions=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        a=4.2,
        b=4.2,
        c=4.2,
        metadata={"site_species": [{"Fe": 0.5, "Mn": 0.5}, {"O": 1.0}]},
    )
    # Also verify disordered XRD structure-factor evaluation runs cleanly
    xrd_spec = xm.compute_xrd(dis, two_theta_range=(20.0, 70.0))
    assert len(xrd_spec.peaks) > 0

    dsess = xm.StructureSession(dis)
    _, dis_rep = dsess.realize_disordered_supercell((2, 2, 1), seed=3)
    assert dis_rep.achieved_counts == {"Fe": 2, "Mn": 2, "O": 4}
    dsess.set_cell(np.diag([8.5, 8.5, 4.25]), scale_atoms=True)
    dsess.create_antisite(0, swap_site_id=1)
    dsess.create_defect_complex(
        [
            {"kind": "vacancy", "site_id": 2},
            {"kind": "antisite", "site_id": 3, "symbol": "Co"},
        ]
    )
    dcode = dsess.to_python_code()
    _assert_atoms_parity(_exec_session_code(dcode), dsess.current_atoms)

    # 3. Slabs, coherent interface, stacking fault, twin & dislocation
    nacl = xm.load("nacl.cif")
    assert isinstance(nacl, xm.AtomsData)
    csess = xm.StructureSession(nacl)
    csess.standardize_cell(to_primitive=False)
    top_slab = xm.build_slab(nacl, (1, 0, 0), layers=2, vacuum=8.0)
    csess.build_slab((1, 0, 0), layers=2, vacuum=8.0)
    csess.build_coherent_interface(top_slab, interface_gap=2.4, vacuum=10.0)
    ccode = csess.to_python_code()
    _assert_atoms_parity(_exec_session_code(ccode), csess.current_atoms)

    # Stacking fault, mirror twin, dislocation, and JS-override doping replay
    sf_sess = xm.StructureSession(nacl)
    sf_sess.create_stacking_fault(
        (1, 1, 1), (0.25, 0.25), layers=4, mode="schematic"
    )
    _assert_atoms_parity(
        _exec_session_code(sf_sess.to_python_code()), sf_sess.current_atoms
    )

    tw_sess = xm.StructureSession(nacl)
    tw_sess.build_mirror_twin_boundary((1, 1, 1), layers_per_grain=3)
    tw_sess.apply_dislocation_field(
        [0.0, 0.0, 1.2], kind="screw", mode="schematic"
    )
    # Inject a custom JS-chosen doping op whose site_ids differ from seed=0
    tw_cur_nacl_ids = [
        int(sid)
        for sid, sym in zip(
            tw_sess.current_atoms.site_ids,  # type: ignore[arg-type]
            tw_sess.current_atoms.symbols,
            strict=True,
        )
        if sym == "Na"
    ]
    custom_ids = [tw_cur_nacl_ids[-1]]
    tw_sess.apply_operation(
        xm.EditOperation(
            op="dope_sublattice",
            params={
                "target_symbol": "Na",
                "dopant_symbol": "K",
                "fraction": 1.0 / max(1, len(tw_cur_nacl_ids)),
                "seed": 0,
                "substituted_site_ids": custom_ids,
            },
        )
    )
    tw_code = tw_sess.to_python_code()
    _assert_atoms_parity(_exec_session_code(tw_code), tw_sess.current_atoms)


def test_session_error_paths_and_root_m2_exports() -> None:
    """Validates error guards and top-level Milestone 2 symbol resolution."""
    h2 = xm.AtomsData(
        symbols=["H", "H"],
        positions=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
    )
    sess = xm.StructureSession(h2)
    with pytest.raises(xm.StructureError):
        sess.undo()
    with pytest.raises(xm.StructureError):
        sess.redo()
    with pytest.raises(xm.StructureError):
        xm.add_atom(h2, "O", [0.1, 0.2, 0.3], fractional=True)
    with pytest.raises(xm.StructureError):
        xm.add_atom(h2, "O", [0.1, 0.2, 0.3], site_id=0)
    with pytest.raises(xm.StructureError):
        xm.remove_sites(h2, [])
    with pytest.raises(xm.StructureError):
        xm.set_positions(h2, [[0.0, 0.0, 0.0]], fractional=True)
    with pytest.raises(xm.StructureError):
        xm.set_positions(h2, [[0.0, 0.0, 0.0]], site_ids=[0], indices=[0])
    with pytest.raises(xm.StructureError):
        sess.to_python_code(var_name="123-bad")
    with pytest.raises(xm.ParseError):
        xm.StructureSession.from_json("{bad json")
    with pytest.raises(xm.StructureError):
        xm.StructureSession.from_dict({"schema_version": "9.9"})

    # Every top-level __all__ export (207 original + 49 M2 = 256) must resolve
    assert len(xm.__all__) >= 256
    for sym in xm.__all__:
        assert hasattr(xm, sym), f"Top-level export xm.{sym} failed to load"


def test_fcc_interstitial_void_dedup_and_slab_side_view_clearance() -> None:
    """Verifies FCC octahedral+tetrahedral voids and slab legend clearance."""
    cu = xm.AtomsData.from_cell_parameters(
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
    voids = xm.find_interstitial_sites(cu, max_sites=8)
    assert len(voids) == 8
    geoms = [v.geometry for v in voids]
    assert geoms[:4] == ["octahedral"] * 4
    assert geoms[4:] == ["tetrahedral"] * 4

    si_slab = xm.build_slab(xm.load("si_diamond.cif"), (1, 1, 1), layers=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plt.subplots(figsize=(4.2, 4.6))
        xm.plot_slab(si_slab, ax=ax, view="side", vacuum_callout=True)
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        b_txt = next(t for t in ax.texts if t.get_text() == "b")
        leg_txt = next(t for t in ax.texts if t.get_text() == "Si")
        assert (
            b_txt.get_window_extent(renderer).y0
            > leg_txt.get_window_extent(renderer).y1
        )
        plt.close(fig)
    limit_warns = [w for w in caught if "limits" in str(w.message)]
    assert not limit_warns
