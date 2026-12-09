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
"""Tests for M2 AtomsData lineage, all 230 space groups, and pure-NumPy sym."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.core import symmetry
from xkcd_matchem.data import spacegroups
from xkcd_matchem.io import loader


_SYSTEM_CELLS: dict[str, np.ndarray] = {
    "triclinic": geometry.cell_vectors_from_parameters(
        5.1, 6.2, 7.3, 81.0, 74.0, 68.0
    ),
    "monoclinic": geometry.cell_vectors_from_parameters(
        5.4, 6.5, 7.6, 90.0, 108.0, 90.0
    ),
    "orthorhombic": geometry.cell_vectors_from_parameters(
        5.2, 6.4, 7.8, 90.0, 90.0, 90.0
    ),
    "tetragonal": geometry.cell_vectors_from_parameters(
        5.3, 5.3, 7.9, 90.0, 90.0, 90.0
    ),
    "trigonal": geometry.cell_vectors_from_parameters(
        5.4, 5.4, 8.2, 90.0, 90.0, 120.0
    ),
    "hexagonal": geometry.cell_vectors_from_parameters(
        5.4, 5.4, 8.5, 90.0, 90.0, 120.0
    ),
    "cubic": geometry.cell_vectors_from_parameters(
        8.4, 8.4, 8.4, 90.0, 90.0, 90.0
    ),
}


def test_atoms_data_field_count_site_ids_and_selective_dynamics() -> None:
    fields = [f.name for f in dataclasses.fields(structure.AtomsData)]
    assert fields == [
        "symbols",
        "positions",
        "cell",
        "pbc",
        "bonds",
        "charges",
        "velocities",
        "forces",
        "energies",
        "atom_labels",
        "metadata",
        "occupancies",
        "magnetic_moments",
        "site_ids",
        "selective_dynamics",
    ]
    assert len(fields) == 15

    cell = np.diag([4.0, 4.0, 4.0])
    atoms = structure.AtomsData(
        symbols=["Fe", "O"],
        positions=[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
        cell=cell,
        pbc=(True, True, True),
        site_ids=np.array([10, 25], dtype=np.int64),
        selective_dynamics=np.array(
            [[True, True, False], [False, False, False]]
        ),
    )
    assert len(vars(atoms)) == 15
    assert atoms.site_ids is not None
    assert atoms.site_ids.dtype == np.int64
    assert atoms.site_ids.tolist() == [10, 25]
    assert atoms.metadata["site_ids"] == [10, 25]
    assert atoms.selective_dynamics is not None
    assert atoms.selective_dynamics.dtype == np.bool_
    assert atoms.metadata["selective_dynamics"] == [
        [True, True, False],
        [False, False, False],
    ]

    # Restoration from metadata when fields are omitted
    restored = structure.AtomsData(
        symbols=["Fe", "O"],
        positions=[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
        metadata={
            "site_ids": [7, 9],
            "selective_dynamics": [[1, 0, 1], [0, 1, 0]],
        },
    )
    assert restored.site_ids is not None
    assert restored.site_ids.tolist() == [7, 9]
    assert restored.selective_dynamics is not None
    assert restored.selective_dynamics.tolist() == [
        [True, False, True],
        [False, True, False],
    ]

    # Validation errors for invalid site_ids and selective_dynamics
    for bad_sids in (
        [-1, 2],
        [3, 3],
        [True, False],
        [1.5, 2.0],
        [0, 1, 2],
    ):
        with pytest.raises(exceptions.StructureError):
            structure.AtomsData(
                symbols=["Fe", "O"],
                positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                site_ids=bad_sids,  # type: ignore[arg-type]
            )
    with pytest.raises(exceptions.StructureError):
        structure.AtomsData(
            symbols=["Fe", "O"],
            positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            selective_dynamics=np.ones((2, 2), dtype=bool),
        )


def test_atoms_data_site_species_partial_occ_with_cell_and_lineage() -> None:
    cell = np.diag([5.0, 5.0, 5.0])
    atoms = structure.AtomsData(
        symbols=["Mn", "O"],
        positions=[[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]],
        cell=cell,
        pbc=(True, True, True),
        site_ids=np.array([3, 8], dtype=np.int64),
        selective_dynamics=np.array([[True, True, True], [False, False, True]]),
    )
    assert not atoms.has_partial_occupancy
    assert atoms.site_species is None

    # Equal-weight tie breaks deterministically to alphabetical ("Fe" < "Mn")
    atoms.site_species = [{"mn": 0.5, "fe": 0.5}, {"o": 0.9}]
    assert len(vars(atoms)) == 15
    assert atoms.symbols == ["Fe", "O"]
    assert atoms.occupancies is not None
    assert np.allclose(atoms.occupancies, [1.0, 0.9])
    assert atoms.has_partial_occupancy
    assert atoms.formula(use_occupancies=True) == "Fe0.5Mn0.5O0.9"

    # with_cell: fractional vs Cartesian preservation
    frac_before = atoms.fractional_positions()
    cart_before = atoms.positions.copy()
    scaled = atoms.with_cell([6.0, 6.0, 6.0], scale_atoms=True)
    assert np.allclose(
        scaled.fractional_positions(), frac_before, atol=1e-14, rtol=0.0
    )
    unscaled = atoms.with_cell(
        (6.0, 7.0, 8.0, 90.0, 90.0, 120.0), scale_atoms=False
    )
    assert np.allclose(unscaled.positions, cart_before, atol=1e-14, rtol=0.0)
    assert unscaled.site_ids is not None
    assert unscaled.site_ids.tolist() == [3, 8]
    assert unscaled.site_species == [{"Fe": 0.5, "Mn": 0.5}, {"O": 0.9}]

    # Preservation across copy, wrap_positions, center_in_cell
    for derived in (
        atoms.copy(),
        atoms.wrap_positions(),
        atoms.center_in_cell(),
    ):
        assert derived.site_ids is not None
        assert derived.site_ids.tolist() == [3, 8]
        assert derived.selective_dynamics is not None
        assert np.array_equal(
            derived.selective_dynamics, atoms.selective_dynamics
        )
        assert derived.site_species == [{"Fe": 0.5, "Mn": 0.5}, {"O": 0.9}]

    # repeat((2, 1, 2)) monotonic site_ids + parent_site_ids + supercell_ijk
    sup = atoms.repeat((2, 1, 2))
    assert len(sup) == 8
    assert sup.site_ids is not None
    assert sup.site_ids.tolist() == list(range(8))
    assert sup.metadata["parent_site_ids"] == [3, 8] * 4
    assert len(sup.metadata["supercell_ijk"]) == 8
    assert sup.metadata["supercell_ijk"][0] == (0, 0, 0)
    assert sup.metadata["supercell_ijk"][-1] == (1, 0, 1)
    assert sup.selective_dynamics is not None
    assert sup.selective_dynamics.shape == (8, 3)
    assert sup.site_species is not None
    assert len(sup.site_species) == 8

    # with_boundary_atoms() canonical_site_ids on every atom & boundary ghost
    closed = atoms.with_boundary_atoms()
    assert len(closed) == 9  # corner (0,0,0) -> 8 images + body center -> 1
    assert closed.site_ids is not None
    assert closed.site_ids.tolist() == list(range(9))
    canon_ids = closed.metadata["canonical_site_ids"]
    assert len(canon_ids) == 9
    assert canon_ids.count(3) == 8
    assert canon_ids.count(8) == 1
    assert closed.site_species is not None
    assert len(closed.site_species) == 9

    # Clearing site_species and validation error checks
    atoms.site_species = [{"Fe": 1.0}, {"O": 1.0}]
    assert not atoms.has_partial_occupancy
    atoms.site_species = None
    assert atoms.site_species is None
    for bad_sp in (
        [{"Fe": 1.0}],
        [{}, {"O": 1.0}],
        [{"Fe": 0.0}, {"O": 1.0}],
        [{"Fe": 0.7, "Mn": 0.5}, {"O": 1.0}],
    ):
        with pytest.raises(exceptions.StructureError):
            atoms.site_species = bad_sp


def test_all_230_space_groups_closure_axioms_and_24_origin_choices() -> None:
    assert len(spacegroups.SPACE_GROUP_SPECS) == 230
    assert len(spacegroups.TWO_ORIGIN_GROUPS) == 24
    assert len(spacegroups.ORIGIN_1_SPECS) == 24

    inv_rot = -np.eye(3, dtype=np.float64)
    zero_t = np.zeros(3, dtype=np.float64)

    for sg_num in range(1, 231):
        info = spacegroups.get_space_group_info(sg_num)
        info_by_hm = spacegroups.get_space_group_info(info.hm_symbol)
        assert info == info_by_hm
        assert info.number == sg_num
        assert info.symbol == info.hm_symbol
        assert info["number"] == sg_num
        assert info["symbol"] == info.hm_symbol

        ops = spacegroups.space_group_operations(sg_num)
        assert len(ops) == info.order

        sigs = {spacegroups._op_signature(r, t) for r, t in ops}
        assert len(sigs) == info.order
        ident_sig = spacegroups._op_signature(np.eye(3), zero_t)
        assert ident_sig in sigs

        for r_mat, t_vec in ops:
            assert np.allclose(r_mat, np.round(r_mat), atol=1e-12)
            det = int(round(float(np.linalg.det(r_mat))))
            assert det in (-1, 1)
            r_prop = np.round(r_mat).astype(np.int64) * det
            orders = [
                k
                for k in range(1, 7)
                if np.array_equal(
                    np.linalg.matrix_power(r_prop, k), np.eye(3, dtype=np.int64)
                )
            ]
            assert orders
            assert orders[0] in (1, 2, 3, 4, 6)
            # Exact group inverse exists in closed table
            r_inv = np.linalg.inv(r_mat)
            t_inv = np.mod(-r_inv @ t_vec, 1.0)
            assert spacegroups._op_signature(r_inv, t_inv) in sigs

        # Verify generator composition closure against full set
        for r_g, t_g in ops[: min(6, len(ops))]:
            for r_h, t_h in ops[:: max(1, len(ops) // 8)]:
                assert (
                    spacegroups._op_signature(r_g @ r_h, r_g @ t_h + t_g)
                    in sigs
                )

    # All 24 two-origin groups: Origin Choice 1 vs Origin Choice 2
    inv_origin_sig = spacegroups._op_signature(inv_rot, zero_t)
    for sg_num in sorted(spacegroups.TWO_ORIGIN_GROUPS):
        info = spacegroups.get_space_group_info(sg_num)
        assert info.has_two_origins
        ops_o2 = spacegroups.space_group_operations(sg_num, origin_choice=2)
        ops_o1 = spacegroups.space_group_operations(sg_num, origin_choice=1)
        ops_s1 = spacegroups.space_group_operations(f"{info.hm_symbol}:1")
        assert len(ops_o2) == info.order
        assert len(ops_o1) == info.order
        assert len(ops_s1) == info.order
        sigs_o2 = {spacegroups._op_signature(r, t) for r, t in ops_o2}
        sigs_o1 = {spacegroups._op_signature(r, t) for r, t in ops_o1}
        assert inv_origin_sig in sigs_o2
        assert inv_origin_sig not in sigs_o1
        cands = spacegroups.lookup_spacegroup_candidates(sg_number=sg_num)
        assert len(cands) == 2

    # Aliases and invalid queries
    assert spacegroups.get_space_group_info("P 21/n").number == 14
    assert spacegroups.get_space_group_info("P b n m").number == 62
    assert spacegroups.get_space_group_info("C m c a").number == 64
    assert spacegroups.get_space_group_info("F 4/m -3 2/m").number == 225
    assert spacegroups.get_space_group_info("R -3 m :H").number == 166
    with pytest.raises(exceptions.StructureError):
        spacegroups.get_space_group_info(0)
    with pytest.raises(exceptions.StructureError):
        spacegroups.get_space_group_info(231)
    with pytest.raises(exceptions.StructureError):
        spacegroups.get_space_group_info("UnknownGroup")
    with pytest.raises(exceptions.StructureError):
        spacegroups.space_group_operations(225, origin_choice=2)
    with pytest.raises(exceptions.StructureError):
        spacegroups.space_group_operations(227, origin_choice=3)


def test_canonical_crystal_prototypes_symmetry_and_orbits() -> None:
    # 1. Rocksalt NaCl (Fm-3m, #225)
    nacl = loader.load("nacl.cif")
    assert isinstance(nacl, structure.AtomsData)
    ds_nacl = symmetry.analyze_symmetry(nacl)
    assert ds_nacl.space_group_number == 225
    assert ds_nacl.space_group_symbol == "Fm-3m"
    assert ds_nacl.crystal_system == "cubic"
    assert ds_nacl.point_group == "m-3m"
    assert ds_nacl.centering == "F"
    assert ds_nacl.rotations.shape == (192, 3, 3)
    assert ds_nacl.translations.shape == (192, 3)
    assert len(set(ds_nacl.equivalent_atoms.tolist())) == 2
    assert set(ds_nacl.site_multiplicities.tolist()) == {4}
    assert set(ds_nacl.wyckoff_multiplicities) == {"4a", "4b"}

    # 2. Diamond Si (Fd-3m, #227, Origin Choice 1 in bundled CIF)
    si = loader.load("si_diamond.cif")
    assert isinstance(si, structure.AtomsData)
    ds_si = symmetry.analyze_symmetry(si)
    assert ds_si.space_group_number == 227
    assert ds_si.space_group_symbol == "Fd-3m"
    assert ds_si.crystal_system == "cubic"
    assert ds_si.point_group == "m-3m"
    assert ds_si.centering == "F"
    assert len(ds_si.rotations) == 192
    assert ds_si.equivalent_atoms.tolist() == [0] * 8
    assert ds_si.site_multiplicities.tolist() == [8] * 8
    assert ds_si.wyckoff_multiplicities == ["8a"] * 8

    # 3. Wurtzite ZnO (P63mc, #186)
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
    ds_wz = symmetry.analyze_symmetry(wurtzite)
    assert ds_wz.space_group_number == 186
    assert ds_wz.space_group_symbol == "P63mc"
    assert ds_wz.crystal_system == "hexagonal"
    assert ds_wz.point_group == "6mm"
    assert ds_wz.centering == "P"
    assert len(ds_wz.rotations) == 12
    assert ds_wz.equivalent_atoms.tolist() == [0, 0, 2, 2]
    assert ds_wz.wyckoff_multiplicities == ["2a", "2a", "2b", "2b"]

    # 4. Cubic Perovskite SrTiO3 (Pm-3m, #221)
    srtio3 = structure.AtomsData.from_cell_parameters(
        symbols=["Sr", "Ti", "O", "O", "O"],
        frac_positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ]
        ),
        a=3.905,
        b=3.905,
        c=3.905,
    )
    ds_pv = symmetry.analyze_symmetry(srtio3)
    assert ds_pv.space_group_number == 221
    assert ds_pv.space_group_symbol == "Pm-3m"
    assert ds_pv.crystal_system == "cubic"
    assert ds_pv.point_group == "m-3m"
    assert ds_pv.centering == "P"
    assert len(ds_pv.rotations) == 48
    assert ds_pv.site_multiplicities.tolist() == [1, 1, 3, 3, 3]
    assert ds_pv.wyckoff_multiplicities == ["1a", "1b", "3c", "3c", "3c"]

    # 5. Rutile TiO2 (P42/mnm, #136)
    u_rut = 0.305
    rutile = structure.AtomsData.from_cell_parameters(
        symbols=["Ti", "Ti", "O", "O", "O", "O"],
        frac_positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [u_rut, u_rut, 0.0],
                [1.0 - u_rut, 1.0 - u_rut, 0.0],
                [0.5 + u_rut, 0.5 - u_rut, 0.5],
                [0.5 - u_rut, 0.5 + u_rut, 0.5],
            ]
        ),
        a=4.594,
        b=4.594,
        c=2.959,
    )
    ds_rut = symmetry.analyze_symmetry(rutile)
    assert ds_rut.space_group_number == 136
    assert ds_rut.space_group_symbol == "P42/mnm"
    assert ds_rut.crystal_system == "tetragonal"
    assert ds_rut.point_group == "4/mmm"
    assert ds_rut.centering == "P"
    assert len(ds_rut.rotations) == 16
    assert ds_rut.site_multiplicities.tolist() == [2, 2, 4, 4, 4, 4]
    assert ds_rut.wyckoff_multiplicities == [
        "2a",
        "2a",
        "4b",
        "4b",
        "4b",
        "4b",
    ]


@pytest.mark.parametrize(
    "sg_num",
    [
        1,
        2,
        4,
        14,
        15,
        19,
        33,
        62,
        70,
        88,
        122,
        139,
        141,
        148,
        166,
        167,
        194,
        205,
        213,
        230,
    ],
)
def test_symmetry_recovery_across_seven_crystal_systems(sg_num: int) -> None:
    info = spacegroups.get_space_group_info(sg_num)
    cell = _SYSTEM_CELLS[info.crystal_system]
    ops = spacegroups.space_group_operations(sg_num)
    seeds = [
        ("Si", np.array([0.0713, 0.1937, 0.3179])),
        ("O", np.array([0.2311, 0.4129, 0.1493])),
    ]
    shift = np.array([0.11, 0.23, 0.37])
    syms: list[str] = []
    fracs: list[np.ndarray] = []
    for sym, seed in seeds:
        for r_m, t_v in ops:
            syms.append(sym)
            fracs.append(np.mod(r_m @ seed + t_v + shift, 1.0))
    crys = structure.AtomsData.from_fractional(
        symbols=syms,
        frac_positions=np.vstack(fracs),
        cell=cell,
    )
    ds = symmetry.analyze_symmetry(crys)
    assert ds.space_group_number == sg_num
    assert ds.space_group_symbol == info.hm_symbol
    assert ds.crystal_system == info.crystal_system
    assert ds.point_group == info.point_group
    assert ds.centering == info.centering


def test_niggli_reduction_primitive_cell_and_standardization() -> None:
    # 1. 8-atom conventional FCC Si & NaCl -> 2-atom primitive cells
    si_conv = loader.load("si_diamond.cif")
    assert isinstance(si_conv, structure.AtomsData)
    si_prim = symmetry.find_primitive_cell(si_conv)
    assert len(si_prim) == 2
    assert si_prim.volume() == pytest.approx(si_conv.volume() / 4.0, rel=1e-6)
    assert si_prim.cell is not None
    lengths = np.linalg.norm(si_prim.cell, axis=1)
    assert np.allclose(lengths, 5.4309 / math.sqrt(2.0), atol=1e-4)

    # Symmetry of 2-atom primitive Si still detects Fd-3m (#227) & centering F!
    ds_prim_si = symmetry.analyze_symmetry(si_prim)
    assert ds_prim_si.space_group_number == 227
    assert ds_prim_si.space_group_symbol == "Fd-3m"
    assert ds_prim_si.centering == "F"
    assert len(ds_prim_si.rotations) == 48

    # Round-trip standardize_cell(to_primitive=False) recovers 8-atom cubic Si!
    si_std = symmetry.standardize_cell(si_prim, to_primitive=False)
    assert len(si_std) == 8
    assert si_std.volume() == pytest.approx(si_conv.volume(), rel=1e-5)
    assert si_std.cell is not None
    assert np.allclose(
        si_std.cell, np.diag([5.4309, 5.4309, 5.4309]), atol=1e-3
    )
    assert symmetry.analyze_symmetry(si_std).space_group_number == 227

    si_std_prim = symmetry.standardize_cell(si_conv, to_primitive=True)
    assert len(si_std_prim) == 2

    nacl_conv = loader.load("nacl.cif")
    assert isinstance(nacl_conv, structure.AtomsData)
    nacl_prim = symmetry.find_primitive_cell(nacl_conv)
    assert len(nacl_prim) == 2
    assert nacl_prim.formula() == "ClNa"
    assert nacl_prim.volume() == pytest.approx(
        nacl_conv.volume() / 4.0, rel=1e-6
    )

    # 2x2x2 supercell (64 atoms) reduces back to 2-atom primitive cell
    nacl_super = nacl_conv.repeat((2, 2, 2))
    assert len(nacl_super) == 64
    nacl_from_super = symmetry.find_primitive_cell(nacl_super)
    assert len(nacl_from_super) == 2

    # 2. Severely skewed unimodular shear cell -> Krivy-Gruber Niggli reduction
    u_shear = np.array([[1, 2, 3], [0, 1, 2], [0, 0, 1]], dtype=np.float64)
    assert abs(float(np.linalg.det(u_shear))) == pytest.approx(1.0)
    assert nacl_prim.cell is not None
    skew_cell = u_shear @ nacl_prim.cell
    skew_nacl = nacl_prim.copy()
    skew_nacl.cell = skew_cell
    skew_nacl = skew_nacl.wrap_positions()

    red_nacl = symmetry.niggli_reduce(skew_nacl)
    assert red_nacl.cell is not None
    assert red_nacl.volume() == pytest.approx(nacl_prim.volume(), rel=1e-8)
    gram = red_nacl.cell @ red_nacl.cell.T
    a_m, b_m, c_m = gram[0, 0], gram[1, 1], gram[2, 2]
    assert a_m <= b_m + 1e-6 <= c_m + 2e-6
    assert abs(2.0 * gram[1, 2]) <= b_m + 1e-5
    assert abs(2.0 * gram[0, 2]) <= a_m + 1e-5
    assert abs(2.0 * gram[0, 1]) <= a_m + 1e-5
    assert symmetry.analyze_symmetry(skew_nacl).space_group_number == 225

    # 3. Fast O(N) symmetry analysis on N = 512 supercell
    big_si = si_conv.repeat((4, 4, 4))
    assert len(big_si) == 512
    ds_big = symmetry.analyze_symmetry(big_si)
    assert ds_big.space_group_number == 227
    assert ds_big.equivalent_atoms.tolist() == [0] * 512

    # Error handling for missing cell / non-positive tolerance
    mol = structure.AtomsData(symbols=["H"], positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(exceptions.StructureError):
        symmetry.analyze_symmetry(mol)
    with pytest.raises(exceptions.StructureError):
        symmetry.niggli_reduce(si_conv, eps=0.0)


@pytest.mark.parametrize("sg_num", [15, 63, 71, 141, 167])
def test_centered_primitive_roundtrips_across_non_cubic_systems(
    sg_num: int,
) -> None:
    info = spacegroups.get_space_group_info(sg_num)
    cell = _SYSTEM_CELLS[info.crystal_system]
    ops = spacegroups.space_group_operations(sg_num)
    seeds = [
        ("Ti", np.array([0.0713, 0.1937, 0.3179])),
        ("O", np.array([0.2311, 0.4129, 0.1493])),
    ]
    syms: list[str] = []
    fracs: list[np.ndarray] = []
    for sym, seed in seeds:
        for r_m, t_v in ops:
            syms.append(sym)
            fracs.append(np.mod(r_m @ seed + t_v, 1.0))
    conv = structure.AtomsData.from_fractional(
        symbols=syms, frac_positions=np.vstack(fracs), cell=cell
    )
    prim = symmetry.find_primitive_cell(conv)
    assert len(prim) < len(conv)
    ds_prim = symmetry.analyze_symmetry(prim)
    assert ds_prim.space_group_number == sg_num
    assert ds_prim.centering == info.centering
    std_conv = symmetry.standardize_cell(prim, to_primitive=False)
    assert len(std_conv) == len(conv)
    assert symmetry.analyze_symmetry(std_conv).space_group_number == sg_num


def test_empty_cells_lineage_and_spacegroup_edge_branches() -> None:
    empty = structure.AtomsData(
        symbols=[],
        positions=np.zeros((0, 3)),
        cell=np.diag([4.0, 4.0, 4.0]),
        pbc=(True, True, True),
        site_ids=np.zeros((0,), dtype=np.int64),
        selective_dynamics=np.zeros((0, 3), dtype=bool),
    )
    ds_empty = symmetry.analyze_symmetry(empty)
    assert ds_empty.space_group_number == 221
    assert len(ds_empty.equivalent_atoms) == 0
    assert len(symmetry.find_primitive_cell(empty)) == 0
    assert len(symmetry.standardize_cell(empty, to_primitive=False)) == 0
    assert len(symmetry.standardize_cell(empty, to_primitive=True)) == 0

    mol = structure.AtomsData(
        symbols=["C"],
        positions=[[1.0, 2.0, 3.0]],
        cell=np.diag([5.0, 5.0, 5.0]),
        pbc=(False, False, False),
        metadata={"site_ids": [0, 1, 2], "selective_dynamics": None},
    )
    assert mol.site_ids is not None
    assert mol.site_ids.tolist() == [0]
    rep1 = mol.repeat((1, 1, 1))
    assert rep1.metadata["parent_site_ids"] == [0]
    bnd_mol = mol.with_boundary_atoms()
    assert bnd_mol.metadata["canonical_site_ids"] == [0]
    no_cell = mol.with_cell(None, scale_atoms=False)
    assert no_cell.cell is None
    with pytest.raises(exceptions.StructureError):
        mol.with_cell(None, scale_atoms=True)
    with pytest.raises(exceptions.StructureError):
        mol.with_cell([-1.0, 2.0, 3.0])
    with pytest.raises(exceptions.StructureError):
        mol.with_cell([1.0, 2.0])

    info_str = spacegroups.get_space_group_info("227:1")
    assert info_str.number == 227
    with pytest.raises(KeyError):
        _ = info_str["nonexistent_field"]
    with pytest.raises(exceptions.StructureError):
        spacegroups.get_space_group_info(True)
    with pytest.raises(exceptions.StructureError):
        spacegroups.space_group_operations(227, origin_choice=True)
    assert spacegroups.parse_symop_string("x,y") is None
    assert spacegroups.parse_symop_string("x+1/0,y,z") is None
    ops_o1 = spacegroups.lookup_spacegroup_symops(sg_name="Fd-3m:1")
    assert ops_o1 is not None
    assert len(ops_o1) == 192
    assert len(spacegroups.lookup_spacegroup_candidates(sg_name="Fd-3m:1")) == 1
    assert spacegroups.lookup_spacegroup_candidates(sg_name="Unknown") == []

