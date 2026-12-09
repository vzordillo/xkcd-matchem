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
"""Milestone 2 tests for full-fidelity I/O, disorder CIFs, and adapters."""

from __future__ import annotations

import dataclasses
import pathlib
import sys
import types
from typing import Any
import warnings

import numpy as np
import pytest

from xkcd_matchem import io as xm_io
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.io import fidelity
from xkcd_matchem.io import loader
from xkcd_matchem.io.adapters import ase_adapter
from xkcd_matchem.io.adapters import pymatgen_adapter
from xkcd_matchem.io.native import cif
from xkcd_matchem.io.native import vasp
from xkcd_matchem.io.native import xyz


def _min_pairwise_mic_distance(atoms: structure.AtomsData) -> float:
    """Computes shortest interatomic MIC distance across all distinct sites."""
    n_sites = len(atoms)
    if n_sites <= 1:
        return float("inf")
    diffs = atoms.positions[:, None, :] - atoms.positions[None, :, :]
    if atoms.cell is not None and any(atoms.pbc):
        mic = geometry.minimum_image_vector(
            diffs.reshape(-1, 3), atoms.cell, atoms.pbc
        )
        dists = np.linalg.norm(mic, axis=1).reshape(n_sites, n_sites)
    else:
        dists = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dists, float("inf"))
    return float(np.min(dists))


def test_disordered_cif_fe_mn_o_merges_cooccupied_sites_and_roundtrips(
    tmp_path: pathlib.Path,
) -> None:
    cif_text = (
        "data_Fe05Mn05O\n"
        "_cell_length_a 4.2800\n"
        "_cell_length_b 4.2800\n"
        "_cell_length_c 4.2800\n"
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
        "  Fe1 Fe 0.0 0.0 0.0 0.5\n"
        "  Mn1 Mn 0.0 0.0 0.0 0.5\n"
        "  O1  O  0.5 0.5 0.5 1.0\n"
    )
    in_cif = tmp_path / "femn_o.cif"
    in_cif.write_text(cif_text, encoding="utf-8")

    atoms = cif.read_cif(in_cif)
    assert len(atoms) == 8
    assert _min_pairwise_mic_distance(atoms) == pytest.approx(2.14, abs=1e-4)
    assert atoms.symbols.count("Fe") == 4
    assert atoms.symbols.count("O") == 4
    assert atoms.occupancies is not None
    assert np.allclose(atoms.occupancies, np.ones(8))

    site_sp = fidelity.get_site_species(atoms)
    assert site_sp is not None
    assert len(site_sp) == 8
    cation_maps = [sp for sp in site_sp if "Fe" in sp]
    anion_maps = [sp for sp in site_sp if "O" in sp]
    assert len(cation_maps) == 4
    assert len(anion_maps) == 4
    for sp_map in cation_maps:
        assert sp_map == {
            "Fe": pytest.approx(0.5),
            "Mn": pytest.approx(0.5),
        }

    # Lossless write_cif -> read_cif round-trip (and save_structure dispatch)
    out_cif = tmp_path / "roundtrip_femn_o.cif"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep = xm_io.save_structure(atoms, out_cif)
    assert caught == []
    assert rep.target_format == "cif"
    assert rep.has_unresolved_disorder is True
    assert "site_species" in rep.preserved_fields
    assert "occupancies" in rep.preserved_fields
    assert rep.dropped_fields == ()

    reread = cif.read_cif(out_cif)
    assert len(reread) == 8
    assert _min_pairwise_mic_distance(reread) == pytest.approx(2.14, abs=1e-4)
    assert reread.symbols == atoms.symbols
    assert np.allclose(reread.positions, atoms.positions, atol=1e-6)
    assert reread.atom_labels == atoms.atom_labels
    reread_sp = fidelity.get_site_species(reread)
    assert reread_sp == site_sp


def test_cif_over_occupancy_rejected_and_ordered_omits_site_species(
    tmp_path: pathlib.Path,
) -> None:
    bad_cif = tmp_path / "over_occ.cif"
    bad_cif.write_text(
        "data_bad\n"
        "_cell_length_a 4.0\n_cell_length_b 4.0\n_cell_length_c 4.0\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "_atom_site_occupancy\n"
        "Fe1 Fe 0.0 0.0 0.0 0.65\n"
        "Mn1 Mn 0.0 0.0 0.0 0.50\n",
        encoding="utf-8",
    )
    with pytest.raises(exceptions.ParseError, match="exceeds 1.0"):
        cif.read_cif(bad_cif)

    nacl = loader.load("nacl.cif")
    assert "site_species" not in nacl.metadata
    out_nacl = tmp_path / "nacl_out.cif"
    loader.save(nacl, out_nacl)
    nacl_rt = cif.read_cif(out_nacl)
    assert "site_species" not in nacl_rt.metadata
    assert len(nacl_rt) == 8
    assert np.allclose(nacl_rt.positions, nacl.positions, atol=1e-6)

    # Aperiodic molecule write_cif synthetic bounding box round-trip
    mol = structure.AtomsData(
        symbols=["O", "H", "H"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
        ),
    )
    mol_cif = tmp_path / "water_box.cif"
    xm_io.write_cif(mol, mol_cif)
    mol_rt = cif.read_cif(mol_cif)
    assert mol_rt.symbols == ["O", "H", "H"]
    assert np.allclose(mol_rt.positions, mol.positions, atol=1e-6)


@pytest.mark.parametrize("gamma_deg", [45.0, 135.0])
def test_skewed_triclinic_cif_lll_mic_deduplication(
    tmp_path: pathlib.Path,
    gamma_deg: float,
) -> None:
    # Construct a highly skewed cell where inversion '-x, -y, -z' maps a near-
    # boundary corner site (0.9994, 0.0005, 0.0) across an oblique diagonal to
    # (0.0006, 0.9995, 0.0) within < 0.01 A of (0, 0, 0), while a genuine
    # interior site at (0.25, 0.35, 0.15) generates an inversion partner.
    skew_cif = tmp_path / f"skew_{int(gamma_deg)}.cif"
    skew_cif.write_text(
        f"data_skew\n"
        f"_cell_length_a 5.0\n"
        f"_cell_length_b 5.0\n"
        f"_cell_length_c 6.0\n"
        f"_cell_angle_alpha 75.0\n"
        f"_cell_angle_beta 105.0\n"
        f"_cell_angle_gamma {gamma_deg}\n"
        "loop_\n"
        "  _space_group_symop_operation_xyz\n"
        "  'x, y, z'\n"
        "  '-x, -y, -z'\n"
        "loop_\n"
        "  _atom_site_label\n"
        "  _atom_site_type_symbol\n"
        "  _atom_site_fract_x\n"
        "  _atom_site_fract_y\n"
        "  _atom_site_fract_z\n"
        "  Cu1 Cu 0.9996 0.0004 0.0000\n"
        "  O1  O  0.2500 0.3500 0.1500\n",
        encoding="utf-8",
    )
    parsed = cif.read_cif(skew_cif)
    # Cu1 at origin is inversion-invariant -> 1 Cu site; O1 -> 2 O sites.
    assert len(parsed) == 3
    assert parsed.symbols.count("Cu") == 1
    assert parsed.symbols.count("O") == 2
    assert _min_pairwise_mic_distance(parsed) > 1.0


def test_poscar_selective_dynamics_and_permutation_fidelity(
    tmp_path: pathlib.Path,
) -> None:
    sel_in = np.array(
        [
            [True, True, False],
            [False, False, False],
            [True, False, True],
            [True, True, True],
        ],
        dtype=bool,
    )
    atoms = fidelity.build_atoms_data(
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
        selective_dynamics=sel_in,
        site_ids=np.array([10, 20, 30, 40], dtype=np.int64),
    )

    pos_path = tmp_path / "POSCAR"
    with warnings.catch_warnings(record=True) as low_level_warns:
        warnings.simplefilter("always")
        rep = vasp.write_poscar(atoms, pos_path)
    assert low_level_warns == []
    assert rep.reordered_sites is True
    assert rep.site_permutation == (0, 2, 1, 3)
    assert "selective_dynamics" in rep.preserved_fields
    assert "site_ids" in rep.dropped_fields

    raw_text = pos_path.read_text(encoding="utf-8")
    assert "Selective dynamics" in raw_text

    reread = vasp.read_poscar(pos_path)
    assert reread.symbols == ["Fe", "Fe", "O", "O"]
    sel_out = fidelity.get_selective_dynamics(reread)
    assert sel_out is not None
    expected_sel = sel_in[list(rep.site_permutation)]
    assert np.array_equal(sel_out, expected_sel)
    assert np.allclose(
        reread.positions, atoms.positions[list(rep.site_permutation)]
    )

    with pytest.warns(xm_io.ExportWarning, match="permuting atom indices"):
        vasp.write_poscar(atoms, pos_path, warn_on_loss=True)

    # Malformed Selective dynamics POSCAR raises ParseError
    bad_pos = tmp_path / "BAD.poscar"
    bad_pos.write_text(
        "Bad\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe\n1\n"
        "Selective dynamics\nDirect\n0.0 0.0 0.0 T X F\n",
        encoding="utf-8",
    )
    with pytest.raises(exceptions.ParseError, match="Selective dynamics"):
        vasp.read_poscar(bad_pos)


def test_extxyz_full_property_lossless_roundtrip_and_aliases(
    tmp_path: pathlib.Path,
) -> None:
    sel = np.array(
        [[False, False, False], [True, True, False], [True, True, True]],
        dtype=bool,
    )
    atoms = fidelity.build_atoms_data(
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
        selective_dynamics=sel,
        atom_labels=["Pt_surf", "C ads", "O_tip"],
        energies={"total": -18.654321, "dispersion": -0.4125},
    )

    ext_path = tmp_path / "slab_adsorbate.extxyz"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep = xm_io.save_structure(atoms, ext_path)
    assert caught == []
    assert rep.dropped_fields == ()
    for expected_field in (
        "cell",
        "pbc",
        "charges",
        "velocities",
        "forces",
        "energies",
        "atom_labels",
        "occupancies",
        "magnetic_moments",
        "selective_dynamics",
        "site_ids",
    ):
        assert expected_field in rep.preserved_fields

    rt = xyz.read_xyz(ext_path)
    assert rt.symbols == atoms.symbols
    assert rt.pbc == (True, True, False)
    assert rt.cell is not None
    assert atoms.cell is not None
    assert np.allclose(rt.cell, atoms.cell, atol=1e-10)
    assert np.allclose(rt.positions, atoms.positions, atol=1e-9)
    assert rt.forces is not None
    assert np.allclose(rt.forces, atoms.forces)
    assert rt.velocities is not None
    assert np.allclose(rt.velocities, atoms.velocities)
    assert rt.charges is not None
    assert np.allclose(rt.charges, atoms.charges)
    assert rt.magnetic_moments is not None
    assert np.allclose(rt.magnetic_moments, atoms.magnetic_moments)
    assert rt.occupancies is not None
    assert np.allclose(rt.occupancies, atoms.occupancies)
    assert np.array_equal(fidelity.get_site_ids(rt), np.array([4, 9, 15]))
    assert np.array_equal(fidelity.get_selective_dynamics(rt), sel)
    assert rt.atom_labels == ["Pt_surf", "C ads", "O_tip"]
    assert rt.energies["total"] == pytest.approx(-18.654321)
    assert rt.energies["dispersion"] == pytest.approx(-0.4125)

    # Test external extXYZ column aliases (force, velo, initial_charges,
    # scalar magmom:R:1, integer move_mask:I:3, and atomic number Z:I:1)
    alias_xyz = tmp_path / "aliases.extxyz"
    alias_xyz.write_text(
        "2\n"
        'Lattice="5 0 0 0 5 0 0 0 12" pbc="T T F" energy=-9.5 '
        "Properties=Z:I:1:pos:R:3:force:R:3:velo:R:3:"
        "initial_charges:R:1:magmom:R:1:move_mask:I:3:extra_tag:I:1\n"
        "26 0.0 0.0 0.0  0.1 0.2 0.3  0.01 0.02 0.03  0.5  2.2  0 0 0  99\n"
        "8  1.5 1.5 1.0 -0.1 -0.2 -0.3 0.0 0.0 0.0   -0.5 -0.1  1 1 0  42\n",
        encoding="utf-8",
    )
    aliased = xyz.read_xyz(alias_xyz)
    assert aliased.symbols == ["Fe", "O"]
    assert aliased.pbc == (True, True, False)
    assert aliased.charges is not None
    assert np.allclose(aliased.charges, [0.5, -0.5])
    assert aliased.magnetic_moments is not None
    assert aliased.magnetic_moments.shape == (2,)
    assert np.allclose(aliased.magnetic_moments, [2.2, -0.1])
    assert np.array_equal(
        fidelity.get_selective_dynamics(aliased),
        np.array([[False, False, False], [True, True, False]], dtype=bool),
    )


def test_ase_adapter_lossless_roundtrip_with_fixatoms_and_cartesian() -> None:
    pytest.importorskip("ase")
    sel = np.array(
        [
            [False, False, False],
            [True, True, False],
            [True, True, True],
        ],
        dtype=bool,
    )
    site_sp = [
        {"Fe": 0.7, "Ni": 0.3},
        {"Fe": 0.7, "Ni": 0.3},
        {"O": 1.0},
    ]
    atoms = fidelity.build_atoms_data(
        symbols=["Fe", "Fe", "O"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [1.05, 1.05, 1.5]],
            dtype=np.float64,
        ),
        cell=np.diag([4.2, 4.2, 14.0]),
        pbc=(True, True, False),
        charges=np.array([0.8, 0.8, -1.6], dtype=np.float64),
        magnetic_moments=np.array([2.5, 2.3, 0.1], dtype=np.float64),
        velocities=np.array(
            [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, -0.01]],
            dtype=np.float64,
        ),
        forces=np.array(
            [[0.1, -0.1, 0.0], [-0.1, 0.1, 0.05], [0.0, 0.0, -0.05]],
            dtype=np.float64,
        ),
        energies={"total": -24.75, "xc": -6.25},
        occupancies=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        site_ids=np.array([100, 105, 210], dtype=np.int64),
        selective_dynamics=sel,
        atom_labels=["sub_0", "sub_1", "ads_O"],
        site_species=site_sp,
    )

    ase_obj = ase_adapter.to_ase(atoms)
    constraint_names = {c.__class__.__name__ for c in ase_obj.constraints}
    assert "FixAtoms" in constraint_names
    assert "FixCartesian" in constraint_names

    rt = ase_adapter.from_ase(ase_obj)
    assert rt.symbols == atoms.symbols
    assert rt.pbc == (True, True, False)
    assert rt.cell is not None
    assert atoms.cell is not None
    assert np.allclose(rt.cell, atoms.cell)
    assert np.allclose(rt.positions, atoms.positions)
    assert rt.charges is not None
    assert np.allclose(rt.charges, atoms.charges)
    assert rt.magnetic_moments is not None
    assert np.allclose(rt.magnetic_moments, atoms.magnetic_moments)
    assert rt.velocities is not None
    assert np.allclose(rt.velocities, atoms.velocities, atol=1e-10)
    assert rt.forces is not None
    assert np.allclose(rt.forces, atoms.forces)
    assert rt.energies == pytest.approx({"total": -24.75, "xc": -6.25})
    assert rt.occupancies is not None
    assert np.allclose(rt.occupancies, atoms.occupancies)
    assert np.array_equal(
        fidelity.get_site_ids(rt), np.array([100, 105, 210])
    )
    assert np.array_equal(fidelity.get_selective_dynamics(rt), sel)
    assert rt.atom_labels == ["sub_0", "sub_1", "ads_O"]
    assert fidelity.get_site_species(rt) == site_sp


def _install_mock_pymatgen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installs a duck-typed pymatgen.core.structure module for testing."""

    class _MockLattice:
        def __init__(
            self,
            matrix: Any,
            pbc: tuple[bool, bool, bool] = (True, True, True),
        ) -> None:
            self.matrix = np.asarray(matrix, dtype=np.float64)
            self.pbc = (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))

    @dataclasses.dataclass(frozen=True)
    class _MockElement:
        symbol: str

    class _MockSite:
        def __init__(
            self,
            sp: Any,
            coords: np.ndarray,
            props: dict[str, Any],
        ) -> None:
            self.coords = coords
            self.properties = props
            if isinstance(sp, dict):
                self.species = {
                    _MockElement(symbol=k): float(v) for k, v in sp.items()
                }
                if len(sp) == 1 and abs(next(iter(sp.values())) - 1.0) <= 1e-6:
                    only_sym = next(iter(sp))
                    self.specie = _MockElement(symbol=only_sym)
            else:
                self.species = {_MockElement(symbol=str(sp)): 1.0}
                self.specie = _MockElement(symbol=str(sp))

    class _MockStructure:
        def __init__(
            self,
            lattice: _MockLattice,
            species: list[Any],
            coords: Any,
            coords_are_cartesian: bool = False,
            site_properties: dict[str, list[Any]] | None = None,
        ) -> None:
            assert coords_are_cartesian is True
            self.lattice = lattice
            self.cart_coords = np.asarray(coords, dtype=np.float64)
            self.site_properties = dict(site_properties or {})
            self._sites = [
                _MockSite(
                    sp,
                    self.cart_coords[i],
                    {k: v[i] for k, v in self.site_properties.items()},
                )
                for i, sp in enumerate(species)
            ]

        def __iter__(self) -> Any:
            return iter(self._sites)

    class _MockMolecule:
        def __init__(
            self,
            species: list[Any],
            coords: Any,
            site_properties: dict[str, list[Any]] | None = None,
        ) -> None:
            self.cart_coords = np.asarray(coords, dtype=np.float64)
            self.site_properties = dict(site_properties or {})
            self._sites = [
                _MockSite(
                    sp,
                    self.cart_coords[i],
                    {k: v[i] for k, v in self.site_properties.items()},
                )
                for i, sp in enumerate(species)
            ]

        def __iter__(self) -> Any:
            return iter(self._sites)

    pmg_root = types.ModuleType("pymatgen")
    pmg_core = types.ModuleType("pymatgen.core")
    pmg_struct = types.ModuleType("pymatgen.core.structure")
    pmg_struct.Lattice = _MockLattice  # type: ignore[attr-defined]
    pmg_struct.Structure = _MockStructure  # type: ignore[attr-defined]
    pmg_struct.Molecule = _MockMolecule  # type: ignore[attr-defined]
    pmg_core.structure = pmg_struct  # type: ignore[attr-defined]
    pmg_root.core = pmg_core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymatgen", pmg_root)
    monkeypatch.setitem(sys.modules, "pymatgen.core", pmg_core)
    monkeypatch.setitem(sys.modules, "pymatgen.core.structure", pmg_struct)


def test_pymatgen_adapter_disorder_partial_pbc_and_site_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_mock_pymatgen(monkeypatch)
    sel = np.array([[True, True, False], [False, False, False]], dtype=bool)
    site_sp = [{"Fe": 0.6, "Mn": 0.4}, {"O": 0.9}]
    slab = fidelity.build_atoms_data(
        symbols=["Fe", "O"],
        positions=np.array([[0.0, 0.0, 0.0], [1.5, 1.5, 2.0]], dtype=float),
        cell=np.diag([3.0, 3.0, 15.0]),
        pbc=(True, True, False),
        charges=np.array([1.8, -1.8], dtype=np.float64),
        magnetic_moments=np.array([[0.0, 0.0, 3.8], [0.0, 0.0, 0.0]]),
        velocities=np.array([[0.1, 0.0, 0.0], [0.0, -0.1, 0.0]]),
        forces=np.array([[0.0, 0.0, 0.2], [0.0, 0.0, -0.2]]),
        occupancies=np.array([1.0, 0.9], dtype=np.float64),
        site_ids=np.array([5, 12], dtype=np.int64),
        selective_dynamics=sel,
        atom_labels=["M_site", "O_vac"],
        site_species=site_sp,
    )

    pmg_slab = pymatgen_adapter.to_pymatgen(slab)
    assert pmg_slab.lattice.pbc == (True, True, False)
    rt = pymatgen_adapter.from_pymatgen(pmg_slab)
    assert rt.pbc == (True, True, False)
    assert rt.symbols == ["Fe", "O"]
    assert rt.occupancies is not None
    assert np.allclose(rt.occupancies, [1.0, 0.9])
    assert fidelity.get_site_species(rt) == [
        {"Fe": pytest.approx(0.6), "Mn": pytest.approx(0.4)},
        {"O": pytest.approx(0.9)},
    ]
    assert rt.charges is not None
    assert np.allclose(rt.charges, [1.8, -1.8])
    assert rt.magnetic_moments is not None
    assert np.allclose(rt.magnetic_moments, slab.magnetic_moments)
    assert rt.velocities is not None
    assert np.allclose(rt.velocities, slab.velocities)
    assert rt.forces is not None
    assert np.allclose(rt.forces, slab.forces)
    assert np.array_equal(fidelity.get_site_ids(rt), np.array([5, 12]))
    assert np.array_equal(fidelity.get_selective_dynamics(rt), sel)
    assert rt.atom_labels == ["M_site", "O_vac"]

    # Molecule round-trip
    mol = fidelity.build_atoms_data(
        symbols=["C", "O"],
        positions=np.array([[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]]),
        charges=np.array([0.1, -0.1]),
    )
    pmg_mol = pymatgen_adapter.to_pymatgen(mol)
    mol_rt = pymatgen_adapter.from_pymatgen(pmg_mol)
    assert mol_rt.cell is None
    assert mol_rt.pbc == (False, False, False)
    assert mol_rt.charges is not None
    assert np.allclose(mol_rt.charges, [0.1, -0.1])


def test_export_fidelity_guards_schematic_disorder_and_warnings(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Schematic representation block on DFT/MD formats
    schematic = structure.AtomsData(
        symbols=["Si", "Si"],
        positions=np.array([[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]]),
        cell=np.diag([5.43, 5.43, 5.43]),
        pbc=(True, True, True),
        metadata={"representation_mode": "schematic"},
    )
    for blocked_fmt in ("poscar", "vasp", "xyz", "extxyz"):
        with pytest.raises(exceptions.StructureError, match="schematic"):
            xm_io.assess_export_fidelity(schematic, blocked_fmt)

    with pytest.warns(xm_io.ExportWarning, match="Schematic"):
        rep_override = xm_io.save_structure(
            schematic,
            tmp_path / "schematic.extxyz",
            allow_disorder=True,
        )
    assert "representation_mode" in rep_override.dropped_fields

    # 2. Disordered / partial-occupancy block on POSCAR, XYZ, extXYZ
    disordered = fidelity.build_atoms_data(
        symbols=["Fe", "O"],
        positions=np.array([[0.0, 0.0, 0.0], [2.1, 2.1, 2.1]]),
        cell=np.diag([4.2, 4.2, 4.2]),
        pbc=(True, True, True),
        occupancies=np.array([1.0, 0.85]),
        site_species=[{"Fe": 0.5, "Mn": 0.5}, {"O": 0.85}],
    )
    for blocked_fmt in ("poscar", "vasp", "xyz", "extxyz"):
        with pytest.raises(
            exceptions.StructureError, match="realize_disordered_supercell"
        ):
            xm_io.assess_export_fidelity(disordered, blocked_fmt)

    with pytest.warns(xm_io.ExportWarning, match="occupancies"):
        rep_pos = xm_io.save_structure(
            disordered,
            tmp_path / "POSCAR_collapsed",
            allow_disorder=True,
        )
    assert "occupancies" in rep_pos.dropped_fields
    assert "site_species" in rep_pos.dropped_fields

    # 3. Metadata-loss warning diagnostics (2D slab PBC, bonds, charges, forces)
    slab_rich = structure.AtomsData(
        symbols=["Au", "S"],
        positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.3]]),
        cell=np.diag([2.9, 2.9, 14.0]),
        pbc=(True, True, False),
        bonds=[structure.Bond(i=0, j=1, order=1.0)],
        charges=np.array([0.15, -0.15]),
        forces=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]]),
    )
    with pytest.warns(xm_io.ExportWarning) as recorded:
        rep_slab_pos = xm_io.save_structure(slab_rich, tmp_path / " slab.vasp")
    assert len(recorded) == 1
    assert set(rep_slab_pos.dropped_fields) >= {
        "pbc",
        "bonds",
        "charges",
        "forces",
    }

    # warn_on_loss=False suppresses ExportWarning while still returning report
    with warnings.catch_warnings(record=True) as silent:
        warnings.simplefilter("always")
        rep_xyz = xm_io.save_structure(
            slab_rich, tmp_path / "plain.xyz", warn_on_loss=False
        )
    assert silent == []
    assert "cell" in rep_xyz.dropped_fields
    assert "pbc" in rep_xyz.dropped_fields


def test_additional_fidelity_and_writer_edge_cases(
    tmp_path: pathlib.Path,
) -> None:
    mol = structure.AtomsData(
        symbols=["H", "F"],
        positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]]),
        magnetic_moments=np.array([0.0, 0.1]),
        metadata={"representation_mode": "schematic"},
    )
    # Scalar 1D magnetic moments in extXYZ + comment kwarg
    scalar_ext = tmp_path / "hf_scalar.extxyz"
    xyz.write_xyz(mol, scalar_ext, comment="HF scalar magmom")
    hf_rt = xyz.read_xyz(scalar_ext)
    assert hf_rt.magnetic_moments is not None
    assert hf_rt.magnetic_moments.shape == (2,)
    assert np.allclose(hf_rt.magnetic_moments, [0.0, 0.1])

    # Schematic CIF export is permitted with warning
    with pytest.warns(xm_io.ExportWarning, match="Schematic"):
        cif_rep = xm_io.save_structure(mol, tmp_path / "hf_schem.cif")
    assert "representation_mode" in cif_rep.dropped_fields
    assert "magnetic_moments" in cif_rep.dropped_fields

    # Unsupported format / adapter target errors
    with pytest.raises(exceptions.UnsupportedFormatError):
        xm_io.assess_export_fidelity(mol, "unknown_fmt")
    with pytest.raises(exceptions.UnsupportedFormatError):
        xm_io.save_structure(mol, tmp_path / "out.unknown")
    with pytest.raises(exceptions.UnsupportedFormatError):
        xm_io.save_structure(mol, tmp_path / "out.cif", fmt="ase")

    # POSCAR without cell raises StructureError
    rep_no_cell = xm_io.assess_export_fidelity(
        structure.AtomsData(
            symbols=["H"],
            positions=np.array([[0.0, 0.0, 0.0]]),
        ),
        "poscar",
    )
    assert any("unit cell" in msg for msg in rep_no_cell.warnings)
    with (
        pytest.warns(xm_io.ExportWarning, match="unit cell"),
        pytest.raises(exceptions.StructureError, match="unit cell"),
    ):
        xm_io.save_structure(
            structure.AtomsData(
                symbols=["H"],
                positions=np.array([[0.0, 0.0, 0.0]]),
            ),
            tmp_path / "POSCAR",
        )

