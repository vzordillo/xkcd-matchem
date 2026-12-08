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

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from xkcd_matchem.core import builders
from xkcd_matchem.core import defects
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import relax
from xkcd_matchem.core import structure


def _fcc_cu(a_lat: float = 3.60) -> structure.AtomsData:
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    return structure.AtomsData.from_cell_parameters(
        symbols=["Cu", "Cu", "Cu", "Cu"],
        frac_positions=frac,
        a=a_lat,
        b=a_lat,
        c=a_lat,
    )


def _rocksalt_nacl(a_lat: float = 5.64) -> structure.AtomsData:
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    return structure.AtomsData.from_cell_parameters(
        symbols=["Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl"],
        frac_positions=frac,
        a=a_lat,
        b=a_lat,
        c=a_lat,
    )


def _hexagonal_sheet(
    a_lat: float = 2.46,
    c_lat: float = 10.0,
) -> structure.AtomsData:
    frac = np.array(
        [
            [0.0, 0.0, 0.5],
            [1.0 / 3.0, 2.0 / 3.0, 0.5],
        ],
        dtype=np.float64,
    )
    return structure.AtomsData.from_cell_parameters(
        symbols=["C", "C"],
        frac_positions=frac,
        a=a_lat,
        b=a_lat,
        c=c_lat,
        alpha=90.0,
        beta=90.0,
        gamma=120.0,
        pbc=(True, True, True),
    )


def test_set_cell_fractional_and_cartesian_invariance() -> None:
    base = structure.AtomsData.from_cell_parameters(
        symbols=["Si", "C"],
        frac_positions=np.array([[0.125, 0.375, 0.625], [0.71, 0.19, 0.44]]),
        a=4.2,
        b=4.5,
        c=5.1,
        alpha=82.0,
        beta=97.0,
        gamma=112.0,
    )
    orig_frac = base.fractional_positions()
    orig_cart = base.positions.copy()

    new_params = (5.0, 5.4, 6.2, 78.0, 101.0, 118.0)
    scaled = builders.set_cell(base, new_params, scale_atoms=True)
    assert float(np.max(np.abs(scaled.fractional_positions() - orig_frac))) < (
        1e-14
    )

    fixed_cart = builders.set_cell(
        base, (6.0, 6.0, 7.0), scale_atoms=False
    )
    assert float(np.max(np.abs(fixed_cart.positions - orig_cart))) < 1e-14

    mol = structure.AtomsData(
        symbols=["O", "H"],
        positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]]),
        bonds=[structure.Bond(i=0, j=1)],
    )
    boxed = builders.set_cell(
        mol, np.diag([10.0, 10.0, 10.0]), scale_atoms=False
    )
    assert boxed.cell is not None
    assert len(boxed.bonds) == 1
    with pytest.raises(exceptions.StructureError):
        builders.set_cell(mol, (10.0, 10.0, 10.0), scale_atoms=True)
    with pytest.raises(exceptions.StructureError):
        builders.set_cell(base, np.zeros((3, 3)))


def test_make_supercell_sqrt3_r30_and_property_propagation() -> None:
    hex_cell = _hexagonal_sheet(a_lat=2.46, c_lat=10.0)
    hex_cell.charges = np.array([0.15, -0.15])
    hex_cell.magnetic_moments = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    hex_cell.occupancies = np.array([1.0, 0.9])
    hex_cell.atom_labels = ["C_A", "C_B"]
    hex_cell.bonds = [structure.Bond(i=0, j=1, shift=(0, 0, 0))]
    hex_cell.metadata["selective_dynamics"] = [
        [True, True, False],
        [False, False, False],
    ]
    hex_cell.metadata["site_species"] = [{"C": 1.0}, {"C": 0.9}]

    # (sqrt(3) x sqrt(3))R30 supercell on 120-deg hexagonal basis: det = 3
    p_sqrt3 = [[2, 1, 0], [1, 2, 0], [0, 0, 1]]
    sc = builders.make_supercell(hex_cell, p_sqrt3)
    assert len(sc) == 3 * len(hex_cell)
    assert sc.volume() == pytest.approx(3.0 * hex_cell.volume(), rel=1e-13)
    assert sc.cell is not None
    len_a = float(np.linalg.norm(sc.cell[0]))
    len_b = float(np.linalg.norm(sc.cell[1]))
    assert len_a == pytest.approx(math.sqrt(3.0) * 2.46, rel=1e-12)
    assert len_b == pytest.approx(math.sqrt(3.0) * 2.46, rel=1e-12)

    sids = builders.get_site_ids(sc)
    assert np.array_equal(sids, np.arange(6, dtype=np.int64))
    assert len(sc.metadata["parent_site_ids"]) == 6
    assert len(sc.metadata["supercell_ijk"]) == 6
    assert sc.metadata["supercell_matrix"] == p_sqrt3
    assert sc.charges is not None
    assert len(sc.charges) == 6
    assert sc.magnetic_moments is not None
    assert sc.magnetic_moments.shape == (6, 3)
    assert sc.atom_labels is not None
    assert len(sc.atom_labels) == 6
    sd_sc = builders.get_selective_dynamics(sc)
    assert sd_sc is not None
    assert sd_sc.shape == (6, 3)
    sp_sc = builders.get_site_species(sc)
    assert sp_sc is not None
    assert len(sp_sc) == 6
    assert len(sc.bonds) == 3

    report = defects.validate_structure(sc)
    assert report.is_geometrically_valid
    assert report.duplicate_pairs == ()

    # Left-handed det = -3 matrix flips to right-handed det = +3 cleanly
    sc_neg = builders.make_supercell(
        hex_cell, [[1, 2, 0], [2, 1, 0], [0, 0, 1]]
    )
    assert len(sc_neg) == 6
    assert sc_neg.volume() == pytest.approx(3.0 * hex_cell.volume(), rel=1e-13)

    # Diagonal tuple and scalar forms
    sc_diag = builders.make_supercell(_fcc_cu(), (2, 1, 1))
    assert len(sc_diag) == 8

    with pytest.raises(exceptions.StructureError):
        builders.make_supercell(hex_cell, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    with pytest.raises(exceptions.StructureError):
        builders.make_supercell(hex_cell, [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]])


@pytest.mark.parametrize("hkl", [(1, 0, 0), (1, 1, 0), (1, 1, 1)])
def test_build_slab_orientations_and_vacuum(
    hkl: tuple[int, int, int],
) -> None:
    cu = _fcc_cu(3.60)
    slab = builders.build_slab(
        cu,
        hkl,
        layers=4,
        vacuum=12.0,
        min_inplane_length=5.0,
        orthogonalize=(hkl == (1, 1, 1)),
        center=True,
    )
    assert slab.cell is not None
    assert slab.pbc == (True, True, False)
    assert abs(float(slab.cell[0, 1])) < 1e-12
    assert abs(float(slab.cell[0, 2])) < 1e-12
    assert abs(float(slab.cell[1, 2])) < 1e-12
    assert float(slab.cell[0, 0]) >= 5.0 - 1e-9
    assert float(np.linalg.norm(slab.cell[1])) >= 5.0 - 1e-9
    if hkl == (1, 1, 1):
        cos_ab = float(np.dot(slab.cell[0], slab.cell[1])) / (
            float(np.linalg.norm(slab.cell[0]) * np.linalg.norm(slab.cell[1]))
        )
        assert abs(cos_ab) < 1e-10
    assert slab.metadata["hkl"] == hkl
    assert slab.metadata["layers"] == 4
    assert slab.metadata["vacuum"] == pytest.approx(12.0)
    assert slab.metadata["polar_surface_warning"] is False

    rep = defects.validate_structure(slab)
    assert rep.is_geometrically_valid
    assert rep.min_distance == pytest.approx(3.60 / math.sqrt(2.0), rel=1e-6)


def test_enumerate_slab_terminations_and_tasker_polarity() -> None:
    nacl = _rocksalt_nacl(5.64)
    terms_100 = builders.enumerate_slab_terminations(nacl, (1, 0, 0))
    assert len(terms_100) >= 1
    assert all(not t.is_polar_layer for t in terms_100)
    slab_100 = builders.build_slab(nacl, (1, 0, 0), layers=4, vacuum=10.0)
    assert slab_100.metadata["polar_surface_warning"] is False

    terms_111 = builders.enumerate_slab_terminations(nacl, (1, 1, 1))
    assert len(terms_111) == 2
    assert all(t.is_polar_layer for t in terms_111)
    assert {t.layer_symbols for t in terms_111} == {("Na",), ("Cl",)}

    slab_t0 = builders.build_slab(
        nacl, (1, 1, 1), layers=4, vacuum=10.0, shift=terms_111[0].shift
    )
    slab_t1 = builders.build_slab(
        nacl, (1, 1, 1), layers=4, vacuum=10.0, shift=terms_111[1].shift
    )
    assert slab_t0.metadata["polar_surface_warning"] is True
    assert slab_t1.metadata["polar_surface_warning"] is True
    bot_t0 = slab_t0.symbols[int(np.argmin(slab_t0.positions[:, 2]))]
    bot_t1 = slab_t1.symbols[int(np.argmin(slab_t1.positions[:, 2]))]
    assert {bot_t0, bot_t1} == {"Na", "Cl"}


def test_apply_strain_transform_and_substitute_sites() -> None:
    cu = _fcc_cu(3.60)
    voigt = (0.02, -0.01, 0.03, 0.01, 0.0, 0.02)
    s_eng = builders.apply_strain(cu, voigt, mode="engineering")
    assert float(
        np.max(np.abs(s_eng.fractional_positions() - cu.fractional_positions()))
    ) < 1e-14

    s_lag = builders.apply_strain(cu, voigt, mode="lagrangian")
    assert s_lag.cell is not None
    assert cu.cell is not None
    f_rec = (np.linalg.inv(cu.cell) @ s_lag.cell).T
    e_rec = 0.5 * (f_rec.T @ f_rec - np.eye(3))
    assert e_rec[0, 0] == pytest.approx(0.02, abs=1e-13)
    assert 2.0 * e_rec[0, 1] == pytest.approx(0.02, abs=1e-13)
    assert 2.0 * e_rec[1, 2] == pytest.approx(0.01, abs=1e-13)

    moved = builders.transform_sites(
        cu,
        site_ids=[0, 1],
        translation=(0.25, -0.1, 0.0),
        rotation_deg=90.0,
        axis=(0.0, 0.0, 1.0),
        pivot="centroid",
    )
    d_before = float(np.linalg.norm(cu.positions[1] - cu.positions[0]))
    d_after = float(np.linalg.norm(moved.positions[1] - moved.positions[0]))
    assert d_after == pytest.approx(d_before, abs=1e-13)
    assert np.array_equal(moved.positions[2:], cu.positions[2:])

    sub1 = builders.substitute_sites(cu, [1, 3], "Au")
    assert sub1.symbols == ["Cu", "Au", "Cu", "Au"]
    sub2 = builders.substitute_sites(sub1, {"Cu": "Ag", 3: "Pt"})
    assert sub2.symbols == ["Ag", "Au", "Ag", "Pt"]
    sub3 = builders.substitute_sites(sub2, "Ag", "Pd")
    assert sub3.symbols == ["Pd", "Au", "Pd", "Pt"]


def test_seeded_doping_and_disorder_supercell_realization() -> None:
    nacl_sc = builders.make_supercell(_rocksalt_nacl(), (2, 1, 1))
    doped_a, rep_a = builders.dope_sublattice(
        nacl_sc, "Na", "K", 0.25, seed=123
    )
    doped_b, _ = builders.dope_sublattice(nacl_sc, "Na", "K", 0.25, seed=123)
    assert rep_a.sublattice_size == 8
    assert rep_a.substituted_count == 2
    assert rep_a.achieved_fraction == pytest.approx(0.25)
    assert rep_a.recommended_supercell_factor is None
    assert doped_a.symbols == doped_b.symbols

    _, rep_incomm = builders.dope_sublattice(
        _fcc_cu(), "Cu", "Ni", 0.10, seed=7
    )
    assert rep_incomm.achieved_fraction == 0.0
    assert rep_incomm.recommended_supercell_factor == 5

    # Disordered Rocksalt (Fe0.5Mn0.5)O0.75 with partial-occupancy vacancies
    disordered = _rocksalt_nacl(4.30)
    disordered.symbols = ["Fe"] * 4 + ["O"] * 4
    disordered.occupancies = np.array([1.0] * 4 + [0.75] * 4)
    disordered.metadata["site_species"] = [
        {"Fe": 0.5, "Mn": 0.5} for _ in range(4)
    ] + [{"O": 0.75} for _ in range(4)]
    assert builders.has_partial_occupancy(disordered) is True

    realized, dis_rep = builders.realize_disordered_supercell(
        disordered, supercell=(2, 2, 2), seed=42
    )
    assert dis_rep.supercell_factor == 8
    assert dis_rep.initial_site_count == 64
    assert dis_rep.removed_vacancy_count == 8
    assert dis_rep.final_atom_count == 56
    assert dis_rep.achieved_counts == {"Fe": 16, "Mn": 16, "O": 24}
    assert dis_rep.denominator_error == pytest.approx(0.0, abs=1e-12)
    assert builders.has_partial_occupancy(realized) is False
    assert "site_species" not in realized.metadata
    assert realized.occupancies is not None
    assert np.allclose(realized.occupancies, 1.0)


@pytest.mark.parametrize("gamma_deg", [45.0, 135.0])
def test_validate_structure_skewed_triclinic_mic_clashes(
    gamma_deg: float,
) -> None:
    # Construct skewed cell where naive fractional wrap misses short diagonal
    cell = structure.AtomsData.from_cell_parameters(
        symbols=["Si"],
        frac_positions=np.array([[0.0, 0.0, 0.0]]),
        a=10.0,
        b=10.0,
        c=10.0,
        alpha=80.0,
        beta=85.0,
        gamma=gamma_deg,
    ).cell
    assert cell is not None
    # Short diagonal vector d = a + b (for 135 deg) or a - b (for 45 deg)
    short_lat = cell[0] + cell[1] if gamma_deg > 90.0 else cell[0] - cell[1]
    # Place second atom 0.60 A from the periodic image at short_lat, but in
    # [0, 1)^3 fractional coords so naive fractional diff looks large!
    r_clash = short_lat + np.array([0.55, 0.0, 0.0], dtype=np.float64)
    f_clash = np.mod(r_clash @ np.linalg.inv(cell), 1.0)
    skewed = structure.AtomsData.from_fractional(
        symbols=["Si", "Si"],
        frac_positions=np.vstack(
            [[0.02, 0.98, 0.0], f_clash + [0.02, -0.02, 0.0]]
        ),
        cell=cell,
    )
    rep = defects.validate_structure(skewed)
    assert rep.is_geometrically_valid is False
    assert len(rep.clashing_pairs) == 1
    assert rep.min_distance == pytest.approx(0.55, abs=1e-6)
    assert "thermodynamic" in rep.disclaimer.lower()

    # Exact duplicate across skewed periodic boundary (< 1e-3 A)
    f_dup = np.mod(
        (short_lat + np.array([1e-4, 0.0, 0.0])) @ np.linalg.inv(cell), 1.0
    )
    dup_atoms = structure.AtomsData.from_fractional(
        symbols=["Si", "Si"],
        frac_positions=np.vstack([[0.0, 0.0, 0.0], f_dup]),
        cell=cell,
    )
    dup_rep = defects.validate_structure(dup_atoms)
    assert dup_rep.is_geometrically_valid is False
    assert len(dup_rep.duplicate_pairs) == 1


def test_voronoi_interstitials_and_point_defect_complex() -> None:
    cu = _fcc_cu(3.60)
    cands = defects.find_interstitial_sites(cu, max_sites=12)
    oct_sites = [c for c in cands if c.geometry == "octahedral"]
    tet_sites = [c for c in cands if c.geometry == "tetrahedral"]
    assert len(oct_sites) == 4
    assert len(tet_sites) == 8
    assert oct_sites[0].coordination_number == 6
    assert oct_sites[0].nearest_distance == pytest.approx(1.80, abs=1e-6)
    assert tet_sites[0].coordination_number == 4
    assert tet_sites[0].nearest_distance == pytest.approx(
        0.90 * math.sqrt(3.0), abs=1e-6
    )

    # Compose complex defect on 2x2x2 Rocksalt using persistent site_ids
    host = builders.make_supercell(_rocksalt_nacl(5.64), (2, 1, 1))
    complex_atoms = defects.create_defect_complex(
        host,
        steps=[
            {"kind": "vacancy", "site_id": 1},
            {"kind": "vacancy", "site_id": 4},
            {"kind": "antisite", "site_id": 2, "swap_site_id": 6},
            {"kind": "interstitial", "symbol": "Li", "position": "voronoi"},
        ],
    )
    sids = builders.get_site_ids(complex_atoms).tolist()
    assert 1 not in sids
    assert 4 not in sids
    assert max(sids) == 16
    assert len(complex_atoms) == 16 - 2 + 1

    val_rep = defects.validate_structure(complex_atoms, reference=host)
    assert val_rep.stoichiometry_delta == {"Cl": -1, "Li": 1, "Na": -1}
    assert val_rep.periodic_image_warning is True


def test_planar_and_extended_defects() -> None:
    cu = _fcc_cu(3.60)
    sf_atom = defects.create_stacking_fault(
        cu, (1, 1, 1), (1.0 / 3.0, 1.0 / 3.0), layers=6, mode="atomistic"
    )
    sf_schem = defects.create_stacking_fault(
        cu, (1, 1, 1), (1.0 / 3.0, 1.0 / 3.0), layers=6, mode="schematic"
    )
    assert sf_atom.metadata["representation_mode"] == "atomistic"
    assert sf_schem.metadata["representation_mode"] == "schematic"
    assert any(
        "schematic" in w.lower()
        for w in defects.validate_structure(sf_schem).warnings
    )

    bot = builders.build_slab(_fcc_cu(3.60), (1, 0, 0), layers=3, vacuum=8.0)
    top_mis = builders.build_slab(
        _fcc_cu(3.95), (1, 0, 0), layers=3, vacuum=8.0
    )
    with pytest.warns(UserWarning, match="mismatch"):
        iface = defects.build_coherent_interface(
            bot, top_mis, interface_gap=2.2, strain_top=True, mode="schematic"
        )
    exx, eyy, exy = iface.metadata["epitaxial_mismatch"]
    assert exx == pytest.approx((3.60 - 3.95) / 3.95, rel=1e-6)
    assert eyy == pytest.approx((3.60 - 3.95) / 3.95, rel=1e-6)
    assert abs(exy) < 1e-12
    assert iface.atom_labels is not None

    twin = defects.build_mirror_twin_boundary(
        cu, (1, 1, 1), layers_per_grain=4, merge_tol=0.5
    )
    twin_rep = defects.validate_structure(twin)
    assert twin_rep.duplicate_pairs == ()
    assert twin.metadata["defect_info"]["merged_twin_sites"] >= 1

    pillar = builders.make_supercell(cu, (3, 3, 2))
    screw = defects.apply_dislocation_field(
        pillar,
        burgers_vector=(0.0, 0.0, 2.55),
        line_direction=(0.0, 0.0, 1.0),
        kind="screw",
    )
    assert screw.pbc == (False, False, True)
    assert len(screw.metadata.get("defect_warnings", [])) >= 1
    assert np.all(np.isfinite(screw.positions))

    edge = defects.apply_dislocation_field(
        pillar,
        burgers_vector=(2.55, 0.0, 0.0),
        line_direction=(0.0, 0.0, 1.0),
        kind="edge",
        poisson_ratio=0.32,
        mode="schematic",
    )
    assert edge.pbc == (False, False, True)
    assert np.all(np.isfinite(edge.positions))


def test_relax_structure_emt_constraints_and_missing_ase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compressed = _fcc_cu(3.48)
    with pytest.raises(ValueError, match="explicit non-None calculator"):
        relax.relax_structure(compressed, calculator=None)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setitem(sys.modules, "ase", None)
        with pytest.raises(exceptions.OptionalDependencyError, match="ase"):
            relax.relax_structure(compressed, calculator="dummy")

    emt = pytest.importorskip("ase.calculators.emt")
    cu_sc = builders.make_supercell(_fcc_cu(3.62), (2, 2, 2))
    vac = defects.create_vacancy(cu_sc, site_id=0)
    perturbed = builders.transform_sites(
        vac, site_ids=[1], translation=(0.14, -0.08, 0.05)
    )
    frozen_pos_before = perturbed.positions[
        builders.resolve_site_index(perturbed, 5)
    ].copy()

    relaxed, rep = relax.relax_structure(
        perturbed,
        calculator=emt.EMT(),
        optimizer="BFGS",
        fmax=0.05,
        steps=80,
        fix_site_ids=[5],
        relax_cell=False,
    )
    assert rep.converged is True
    assert rep.calculator_name == "EMT"
    assert rep.final_energy_ev < rep.initial_energy_ev
    assert rep.max_force_ev_a <= 0.05 + 1e-8
    assert rep.rmsd_a > 1e-3
    assert rep.fixed_site_ids == (5,)
    assert np.array_equal(
        builders.get_site_ids(relaxed), builders.get_site_ids(perturbed)
    )
    assert relaxed.forces is not None
    frozen_pos_after = relaxed.positions[
        builders.resolve_site_index(relaxed, 5)
    ]
    assert float(np.max(np.abs(frozen_pos_after - frozen_pos_before))) < 1e-14

    rel_cell_atoms, cell_rep = relax.relax_structure(
        compressed,
        calculator=emt.EMT(),
        optimizer="FIRE",
        fmax=0.05,
        steps=100,
        relax_cell=True,
    )
    assert cell_rep.relax_cell is True
    assert cell_rep.final_energy_ev < cell_rep.initial_energy_ev
    assert rel_cell_atoms.volume() > compressed.volume()


def test_builders_edge_cases_and_lineage_compatibility() -> None:
    cu = _fcc_cu(3.60)
    # Scalar supercell and (0, 0, -1) orientation + uncentered slab
    sc_scalar = builders.make_supercell(cu, 2)
    assert len(sc_scalar) == 32

    slab_neg = builders.build_slab(
        cu, (0, 0, -1), layers=2, vacuum=8.0, center=False
    )
    assert float(np.min(slab_neg.positions[:, 2])) == pytest.approx(
        0.0, abs=1e-12
    )

    # Empty cell slab & supercell handling
    empty = structure.AtomsData(
        symbols=[],
        positions=np.zeros((0, 3), dtype=np.float64),
        cell=np.diag([4.0, 4.0, 4.0]),
        pbc=(True, True, True),
    )
    assert len(builders.make_supercell(empty, (2, 1, 1))) == 0
    empty_slab = builders.build_slab(empty, (1, 0, 0), layers=2, vacuum=6.0)
    assert len(empty_slab) == 0
    assert empty_slab.pbc == (True, True, False)

    # Charge-driven polar slab diagnostic
    charged = _fcc_cu(3.60)
    charged.charges = np.array([1.0, 1.0, -1.0, -1.0])
    charged_slab = builders.build_slab(charged, (1, 0, 0), layers=3, vacuum=8.0)
    assert charged_slab.metadata["polar_surface_warning"] is True

    # transform_sites with indices, COM/origin/vector pivots, and errors
    t_com = builders.transform_sites(
        cu, indices=[0, 1], rotation_deg=45.0, pivot="com"
    )
    t_orig = builders.transform_sites(
        t_com, rotation_deg=30.0, pivot="origin"
    )
    t_vec = builders.transform_sites(
        t_orig, rotation_deg=15.0, pivot=(1.0, 1.0, 1.0)
    )
    assert len(t_vec) == 4

    with pytest.raises(exceptions.StructureError):
        builders.transform_sites(cu, site_ids=[0], indices=[0])
    with pytest.raises(exceptions.StructureError):
        builders.transform_sites(cu, rotation_deg=10.0, pivot="invalid_pivot")
    with pytest.raises(exceptions.StructureError):
        builders.apply_strain(cu, np.eye(3) * -2.0, mode="lagrangian")
    with pytest.raises(exceptions.StructureError):
        builders.apply_strain(cu, np.zeros((3, 3)), mode="unknown")

    # Doping 0% and 100%, single-int substitute_sites, ordered realization
    d0, r0 = builders.dope_sublattice(cu, "Cu", "Au", 0.0)
    assert r0.substituted_count == 0
    assert d0.symbols == ["Cu"] * 4
    d1, r1 = builders.dope_sublattice(cu, "Cu", "Au", 1.0)
    assert r1.substituted_count == 4
    assert d1.symbols == ["Au"] * 4
    s_one = builders.substitute_sites(cu, 2, "Ag", by_index=True)
    assert s_one.symbols[2] == "Ag"

    ord_sc, ord_rep = builders.realize_disordered_supercell(cu, (1, 1, 1))
    assert ord_rep.final_atom_count == 4
    assert ord_rep.denominator_error == 0.0

    # Carbon-containing crystal slab Hill formula & simulated m2-structure-sym
    hex_ch = structure.AtomsData.from_cell_parameters(
        symbols=["C", "H"],
        frac_positions=np.array([[0.0, 0.0, 0.2], [0.33, 0.67, 0.8]]),
        a=2.5,
        b=2.5,
        c=6.0,
        gamma=120.0,
    )
    for attr_k, attr_v in (
        ("site_ids", np.array([10, 20], dtype=np.int64)),
        (
            "selective_dynamics",
            np.array([[True, True, False], [False, False, True]], dtype=bool),
        ),
        ("has_partial_occupancy", False),
    ):
        setattr(hex_ch, attr_k, attr_v)
    assert builders.get_site_ids(hex_ch).tolist() == [10, 20]
    assert builders.get_selective_dynamics(hex_ch) is not None
    assert builders.has_partial_occupancy(hex_ch) is False
    terms_ch = builders.enumerate_slab_terminations(hex_ch, (0, 0, 1))
    assert len(terms_ch) == 2

    # Additional validation guards in builders & defects
    for bad_fn in (
        lambda: builders.set_cell(cu, [1.0, 2.0]),
        lambda: builders.make_supercell(cu, True),
        lambda: builders.build_slab(cu, (0, 0, 0)),
        lambda: builders.build_slab(cu, (1, 0, 0), layers=0),
        lambda: builders.build_slab(cu, (1, 0, 0), vacuum=-1.0),
        lambda: builders.enumerate_slab_terminations(cu, (1, 0, 0), tol=-0.1),
        lambda: builders.apply_strain(cu, [1.0, 2.0]),
        lambda: builders.substitute_sites(cu, {"Cu": "Ag"}, "Au"),
        lambda: builders.substitute_sites(cu, "Cu"),
        lambda: builders.dope_sublattice(cu, "Fe", "Ni", 0.2),
        lambda: builders.dope_sublattice(cu, "Cu", "Ni", 1.5),
        lambda: builders.resolve_site_index(cu, True),
        lambda: builders.resolve_site_index(cu, 99, by_index=True),
        lambda: builders.resolve_site_index(cu, 99, by_index=False),
        lambda: defects.validate_structure(cu, clash_scale=-1.0),
        lambda: defects.validate_structure(cu, min_self_image_distance=0.0),
        lambda: defects.create_stacking_fault(
            cu, (1, 1, 1), (0.1, 0.2), mode="bad"
        ),
        lambda: defects.create_defect_complex(cu, []),
        lambda: defects.create_defect_complex(cu, [{"kind": "bogus"}]),
        lambda: defects.create_interstitial(cu, "H", "unknown_mode"),
        lambda: defects.create_interstitial(cu, "H", "octahedral", rank=99),
    ):
        with pytest.raises(exceptions.StructureError):
            bad_fn()


def test_defects_aperiodic_slab_voids_and_error_guards() -> None:
    # Sparse cell triggering fallback min-distance & 1-atom periodic cell
    sparse = structure.AtomsData.from_cell_parameters(
        symbols=["Ar", "Ar"],
        frac_positions=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        a=16.0,
        b=16.0,
        c=16.0,
    )
    rep_sparse = defects.validate_structure(sparse)
    assert rep_sparse.min_distance == pytest.approx(
        8.0 * math.sqrt(3.0), rel=1e-6
    )

    one_atom = structure.AtomsData.from_cell_parameters(
        symbols=["Cu"],
        frac_positions=np.array([[0.0, 0.0, 0.0]]),
        a=3.0,
        b=3.0,
        c=3.0,
    )
    rep_one = defects.validate_structure(one_atom)
    assert rep_one.min_distance == pytest.approx(3.0, rel=1e-6)

    # Single antisite substitution, octahedral/Cartesian interstitials
    nacl = _rocksalt_nacl(5.64)
    anti = defects.create_antisite(nacl, 0, "Cl")
    assert anti.symbols[0] == "Cl"
    with pytest.raises(exceptions.StructureError):
        defects.create_antisite(nacl, 0, "Cl", swap_site_id=4)
    with pytest.raises(exceptions.StructureError):
        defects.create_antisite(nacl, 2, swap_site_id=2)

    cu = _fcc_cu(3.60)
    cands = defects.find_interstitial_sites(cu, max_sites=2)
    assert cands[0].local_geometry == "octahedral"
    inter_oct = defects.create_interstitial(cu, "C", "octahedral", rank=0)
    assert len(inter_oct) == 5
    inter_cart = defects.create_interstitial(
        cu, "H", (0.9, 0.9, 0.9), fractional=False
    )
    assert len(inter_cart) == 5

    # Interstitial void search on 2D slab and aperiodic 8-atom cube cluster
    slab = builders.build_slab(cu, (1, 0, 0), layers=3, vacuum=10.0)
    slab_voids = defects.find_interstitial_sites(slab, max_sites=3)
    assert len(slab_voids) >= 1

    cube_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [0.0, 2.8, 0.0],
            [0.0, 0.0, 2.8],
            [2.8, 2.8, 0.0],
            [2.8, 0.0, 2.8],
            [0.0, 2.8, 2.8],
            [2.8, 2.8, 2.8],
        ],
        dtype=np.float64,
    )
    cluster = structure.AtomsData(symbols=["Cu"] * 8, positions=cube_pts)
    cl_voids = defects.find_interstitial_sites(cluster, max_sites=2)
    assert len(cl_voids) >= 1
    assert cl_voids[0].fractional_position is None

    # Non-xy slab orientation in coherent interface + schematic mirror twin
    tilted_slab = builders.transform_sites(
        slab, rotation_deg=20.0, axis=(0.0, 0.0, 1.0)
    )
    assert tilted_slab.cell is not None
    rot_z = np.array(
        [
            [math.cos(0.3), -math.sin(0.3), 0.0],
            [math.sin(0.3), math.cos(0.3), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tilted_slab = builders.set_cell(
        tilted_slab, tilted_slab.cell @ rot_z.T, scale_atoms=False
    )
    iface_unstrained = defects.build_coherent_interface(
        tilted_slab, slab, strain_top=False, mode="atomistic"
    )
    assert len(iface_unstrained) == 2 * len(slab)

    twin_schem = defects.build_mirror_twin_boundary(
        cu, (1, 0, 0), layers_per_grain=3, mode="schematic"
    )
    assert twin_schem.atom_labels is not None

    # Mixed dislocation with explicit core_point on an atom site
    mixed = defects.apply_dislocation_field(
        builders.make_supercell(cu, (2, 2, 2)),
        burgers_vector=(1.5, 0.0, 1.5),
        line_direction=(0.0, 0.0, 1.0),
        core_point=(0.0, 0.0, 0.0),
        kind="mixed",
    )
    assert np.all(np.isfinite(mixed.positions))
    with pytest.raises(exceptions.StructureError):
        defects.apply_dislocation_field(
            cu, (1.0, 0.0, 0.0), line_direction=(0.0, 0.0, 1.0), kind="screw"
        )


def test_relax_selective_dynamics_and_validation_errors() -> None:
    emt = pytest.importorskip("ase.calculators.emt")
    cu = builders.make_supercell(_fcc_cu(3.62), (2, 1, 1))
    cu.charges = np.zeros(len(cu), dtype=np.float64)
    cu.magnetic_moments = np.zeros(len(cu), dtype=np.float64)
    sd = np.ones((len(cu), 3), dtype=bool)
    sd[0] = [False, False, False]  # FixAtoms
    sd[1] = [False, False, True]  # FixedLine
    sd[2] = [True, True, False]  # FixedPlane
    cu.metadata["selective_dynamics"] = sd.tolist()
    perturbed = builders.transform_sites(
        cu, site_ids=[1, 2, 3], translation=(0.08, 0.06, 0.07)
    )
    calc = emt.EMT()
    calc.version = "custom-1.0"
    relaxed, rep = relax.relax_structure(
        perturbed, calculator=calc, optimizer="LBFGS", fmax=1e-6, steps=1
    )
    assert rep.calculator_version == "custom-1.0"
    assert 0 in rep.fixed_site_ids
    assert rep.converged is False
    assert any("did not converge" in w for w in rep.warnings)
    assert any("selective_dynamics" in w for w in rep.warnings)
    # Site 1 only allowed along z (x, y frozen); Site 2 z frozen
    assert relaxed.positions[1, 0] == pytest.approx(
        perturbed.positions[1, 0], abs=1e-12
    )
    assert relaxed.positions[2, 2] == pytest.approx(
        perturbed.positions[2, 2], abs=1e-12
    )

    with pytest.raises(ValueError, match="fmax"):
        relax.relax_structure(cu, calculator=calc, fmax=-0.1)
    with pytest.raises(ValueError, match="steps"):
        relax.relax_structure(cu, calculator=calc, steps=-1)
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        relax.relax_structure(cu, calculator=calc, optimizer="ADAM")

    disordered = _fcc_cu(3.60)
    disordered.occupancies = np.array([0.5, 1.0, 1.0, 1.0])
    with pytest.raises(exceptions.StructureError, match="partial occupancies"):
        relax.relax_structure(disordered, calculator=calc)

    mol = structure.AtomsData(
        symbols=["Cu", "Cu"],
        positions=np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]),
    )
    with pytest.raises(exceptions.StructureError, match="relax_cell"):
        relax.relax_structure(mol, calculator=calc, relax_cell=True)
