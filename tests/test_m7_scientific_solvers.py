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
"""Milestone 7 analytical verification tests for core solvers, 14-BZ & PDOS."""

from __future__ import annotations

import math
import pathlib

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

from xkcd_matchem.core import _solvers_relocated as relocated
from xkcd_matchem.core import brillouin
from xkcd_matchem.core import electrochem_thermo as echem_thermo
from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import kinetics
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements
from xkcd_matchem.io.native import vasp
from xkcd_matchem.plots import _spectroscopy_nmr_core as nmr_plots
from xkcd_matchem.plots import _spectroscopy_xps as xps_plots
from xkcd_matchem.plots import crystalfield as cf_plots
from xkcd_matchem.plots import thermo as thermo_plots


matplotlib.use("Agg")


def _all_14_bravais_cases() -> list[tuple[str, str, np.ndarray]]:
    """Constructs primitive cells spanning all 14 Bravais types & variants."""
    t_fcc = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    t_bcc = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)
    t_orcc = np.array([[0.5, -0.5, 0], [0.5, 0.5, 0], [0, 0, 1]], dtype=float)
    t_mclc = np.array([[0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]], dtype=float)
    a_orcf3 = 1.0 / math.sqrt(1.0 / 25.0 + 1.0 / 36.0)
    a_mclc2 = 5.0 * math.sin(math.radians(75.0))
    return [
        ("CUB", "CUB", np.eye(3) * 4.0),
        ("FCC", "FCC", t_fcc @ (np.eye(3) * 5.4)),
        ("BCC", "BCC", t_bcc @ (np.eye(3) * 3.1)),
        ("TET", "TET", np.diag([4.0, 4.0, 6.2])),
        ("BCT", "BCT1", t_bcc @ np.diag([4.6, 4.6, 3.2])),
        ("BCT", "BCT2", t_bcc @ np.diag([3.4, 3.4, 5.8])),
        ("ORC", "ORC", np.diag([3.2, 4.5, 6.1])),
        ("ORCF", "ORCF1", t_fcc @ np.diag([2.9, 6.0, 8.0])),
        ("ORCF", "ORCF2", t_fcc @ np.diag([4.5, 5.2, 6.0])),
        ("ORCF", "ORCF3", t_fcc @ np.diag([a_orcf3, 5.0, 6.0])),
        ("ORCI", "ORCI", t_bcc @ np.diag([3.4, 4.8, 6.5])),
        ("ORCC", "ORCC", t_orcc @ np.diag([3.5, 5.1, 6.4])),
        (
            "HEX",
            "HEX",
            geometry.cell_vectors_from_parameters(
                3.2, 3.2, 5.5, 90.0, 90.0, 120.0
            ),
        ),
        (
            "RHL",
            "RHL1",
            geometry.cell_vectors_from_parameters(
                4.5, 4.5, 4.5, 52.0, 52.0, 52.0
            ),
        ),
        (
            "RHL",
            "RHL2",
            geometry.cell_vectors_from_parameters(
                4.5, 4.5, 4.5, 104.0, 104.0, 104.0
            ),
        ),
        (
            "MCL",
            "MCL",
            geometry.cell_vectors_from_parameters(
                4.2, 5.0, 6.3, 90.0, 108.0, 90.0
            ),
        ),
        (
            "MCLC",
            "MCLC1",
            t_mclc
            @ geometry.cell_vectors_from_parameters(
                3.2, 5.4, 6.5, 76.0, 90.0, 90.0
            ),
        ),
        (
            "MCLC",
            "MCLC2",
            t_mclc
            @ geometry.cell_vectors_from_parameters(
                a_mclc2, 5.0, 6.2, 75.0, 90.0, 90.0
            ),
        ),
        (
            "MCLC",
            "MCLC3",
            t_mclc
            @ geometry.cell_vectors_from_parameters(
                6.0, 3.8, 5.5, 78.0, 90.0, 90.0
            ),
        ),
        (
            "MCLC",
            "MCLC5",
            t_mclc
            @ geometry.cell_vectors_from_parameters(
                4.9, 5.0, 5.2, 75.0, 90.0, 90.0
            ),
        ),
        (
            "TRI",
            "TRI1a",
            geometry.cell_vectors_from_parameters(
                3.8, 4.6, 5.7, 76.0, 81.0, 72.0
            ),
        ),
        (
            "TRI",
            "TRI1b",
            geometry.cell_vectors_from_parameters(
                3.8, 4.6, 5.7, 103.0, 98.0, 107.0
            ),
        ),
    ]


@pytest.mark.parametrize(
    ("exp_bravais", "exp_variant", "prim_cell"),
    _all_14_bravais_cases(),
)
def test_all_14_bravais_lattices_bz_containment_and_invariance(
    exp_bravais: str,
    exp_variant: str,
    prim_cell: np.ndarray,
) -> None:
    q_rot, _ = np.linalg.qr(
        np.array([[0.7, -0.5, 0.3], [0.4, 0.8, -0.2], [-0.3, 0.2, 0.9]])
    )
    u_mod = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 0.0]])
    for cell_in in (prim_cell, (u_mod @ prim_cell) @ q_rot):
        bz = brillouin.compute_brillouin_zone(cell_in)
        assert bz.bravais_lattice == exp_bravais
        assert bz.bravais_variant == exp_variant
        assert bz.volume_error_rel < 1e-10
        assert "G" in bz.high_symmetry_points
        assert len(bz.default_path) >= 4
        assert all(lbl in bz.high_symmetry_points for lbl in bz.default_path)
        for lbl, k_vec in bz.high_symmetry_points.items():
            max_over = max(
                float(abs(np.dot(k_vec, f.normal)) - f.distance)
                for f in bz.facets
            )
            assert max_over <= 1e-6, (
                f"{exp_variant} point {lbl} lies outside first BZ "
                f"(excess={max_over:.3e})"
            )


def test_conventional_centered_atoms_reduce_to_14_bravais() -> None:
    # Body-centered tetragonal conventional cell (2 atoms) -> BCT1
    bct_atoms = structure.AtomsData.from_fractional(
        symbols=["In", "In"],
        frac_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        cell=np.diag([4.6, 4.6, 3.3]),
    )
    bz_bct = brillouin.compute_brillouin_zone(bct_atoms)
    assert bz_bct.bravais_lattice == "BCT"
    assert bz_bct.bravais_variant == "BCT1"

    # A-centered orthorhombic conventional cell (2 atoms) -> ORCC
    orcc_atoms = structure.AtomsData.from_fractional(
        symbols=["Ga", "Ga"],
        frac_positions=[[0.0, 0.0, 0.0], [0.0, 0.5, 0.5]],
        cell=np.diag([6.4, 3.6, 5.1]),
    )
    bz_orcc = brillouin.compute_brillouin_zone(orcc_atoms)
    assert bz_orcc.bravais_lattice == "ORCC"

    # Obverse rhombohedral on hexagonal axes (3 atoms) -> RHL1
    hex_cell = geometry.cell_vectors_from_parameters(
        4.2, 4.2, 11.4, 90.0, 90.0, 120.0
    )
    rhl_atoms = structure.AtomsData.from_fractional(
        symbols=["Bi", "Bi", "Bi"],
        frac_positions=[
            [0.0, 0.0, 0.0],
            [2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0],
        ],
        cell=hex_cell,
    )
    bz_rhl = brillouin.compute_brillouin_zone(rhl_atoms)
    assert bz_rhl.bravais_lattice == "RHL"
    assert bz_rhl.bravais_variant == "RHL1"


def test_vasp_doscar_pdos_nonspin_lm_and_spin_polarized(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Non-spin-polarized 2-atom lm-resolved (1+9 = 10 cols) + sibling POSCAR
    poscar = tmp_path / "POSCAR"
    poscar.write_text(
        "TiO\n1.0\n4.0 0.0 0.0\n0.0 4.0 0.0\n0.0 0.0 4.0\n"
        "Ti O\n1 1\nDirect\n0.0 0.0 0.0\n0.5 0.5 0.5\n",
        encoding="utf-8",
    )
    e_vals = [-2.0, 0.0, 2.0]
    ti_lm = [
        [0.10, 0.05, 0.05, 0.05, 0.20, 0.20, 0.20, 0.20, 0.20],
        [0.05, 0.02, 0.02, 0.02, 0.40, 0.40, 0.40, 0.40, 0.40],
        [0.08, 0.03, 0.03, 0.03, 0.60, 0.60, 0.60, 0.60, 0.60],
    ]
    o_lm = [
        [0.20, 0.50, 0.50, 0.50, 0.01, 0.01, 0.01, 0.01, 0.01],
        [0.10, 0.30, 0.30, 0.30, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.05, 0.10, 0.10, 0.10, 0.02, 0.02, 0.02, 0.02, 0.02],
    ]
    tot_dos = [sum(ti_lm[i]) + sum(o_lm[i]) for i in range(3)]
    lines = [
        "   2   2   1   0",
        "  0.160E+02  0.400E-09  0.400E-09  0.400E-09  0.500E-15",
        "  1.000E-04",
        "  CAR",
        " TiO lm PDOS",
        "    5.000   -5.000    3    0.250    1.000",
    ]
    for e_i, t_i in zip(e_vals, tot_dos, strict=True):
        lines.append(f" {e_i:8.3f} {t_i:10.4f} {t_i:10.4f}")
    for atom_lm in (ti_lm, o_lm):
        lines.append("    5.000   -5.000    3    0.250    1.000")
        for e_i, row in zip(e_vals, atom_lm, strict=True):
            cols = " ".join(f"{v:7.4f}" for v in row)
            lines.append(f" {e_i:8.3f} {cols}")

    doscar_path = tmp_path / "DOSCAR"
    doscar_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dos = vasp.read_doscar(doscar_path)
    assert set(dos.projected_dos) >= {
        "s",
        "p",
        "d",
        "site_1",
        "site_2",
        "Ti",
        "O",
    }
    np.testing.assert_allclose(
        dos.projected_dos["s"]
        + dos.projected_dos["p"]
        + dos.projected_dos["d"],
        dos.total_dos,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        dos.projected_dos["Ti"], dos.projected_dos["site_1"]
    )
    np.testing.assert_allclose(
        dos.projected_dos["O"], dos.projected_dos["site_2"]
    )

    # 2. Spin-polarized f-electron 32-col (1 + 32 = 33 cols) + 6-col layouts
    sp_dir = tmp_path / "spin_f"
    sp_dir.mkdir()
    sp_lines = [
        "   1   1   1   0",
        " 0 0 0 0 0",
        " 1e-4",
        " CAR",
        " Ce f-shell",
        "   4.000  -4.000   2   0.100   1.000",
        " -1.000  3.200  1.600  1.000  0.500",
        "  1.000  1.600  0.800  2.000  1.000",
        "   4.000  -4.000   2   0.100   1.000",
    ]
    row0_32 = " ".join(["0.200 0.100"] * 16)
    row1_32 = " ".join(["0.100 0.050"] * 16)
    sp_lines.append(f" -1.000 {row0_32}")
    sp_lines.append(f"  1.000 {row1_32}")
    sp_file = sp_dir / "DOSCAR"
    sp_file.write_text("\n".join(sp_lines) + "\n", encoding="utf-8")
    sp_dos = vasp.read_doscar(sp_file, symbols=["Ce"])
    assert sp_dos.spin_down_dos is not None
    assert "f" in sp_dos.projected_dos
    assert "f_down" in sp_dos.projected_dos
    np.testing.assert_allclose(sp_dos.projected_dos["f"], [1.4, 0.7])
    np.testing.assert_allclose(sp_dos.projected_dos["f_down"], [0.7, 0.35])
    np.testing.assert_allclose(
        sp_dos.projected_dos["s"]
        + sp_dos.projected_dos["p"]
        + sp_dos.projected_dos["d"]
        + sp_dos.projected_dos["f"],
        sp_dos.total_dos,
    )

    # 3. _limits atom ceiling enforcement
    monkeypatch.setenv("XM_MAX_ATOMS", "1")
    with pytest.raises(exceptions.ParseError, match="XM_MAX_ATOMS"):
        vasp.read_doscar(doscar_path)


def test_pourbaix_nernst_slope_and_zn_cu_fe_predominance() -> None:
    # Zn-H2O system at 298.15 K and 10^-6 M dissolved ion concentration
    zn_species = [
        echem_thermo.PourbaixSpecies("Zn(s)", delta_g0_ev=0.0),
        echem_thermo.PourbaixSpecies.from_kj_mol(
            "Zn2+(aq)",
            delta_g0_kj_mol=-147.26,
            n_electrons=2,
            n_protons=0,
            concentration=1e-6,
            phase="aqueous",
        ),
        echem_thermo.PourbaixSpecies.from_kj_mol(
            "ZnO(s)",
            delta_g0_kj_mol=-320.50 - (-237.14),
            n_electrons=2,
            n_protons=2,
            phase="solid",
        ),
        echem_thermo.PourbaixSpecies.from_kj_mol(
            "ZnO2^2-(aq)",
            delta_g0_kj_mol=-384.20 - 2.0 * (-237.14),
            n_electrons=2,
            n_protons=4,
            concentration=1e-6,
            phase="aqueous",
        ),
    ]
    res = echem_thermo.compute_pourbaix_diagram(
        zn_species, ph_range=(0.0, 14.0), u_range=(-1.6, 1.6)
    )
    expected_slope = (
        -elements.CODATA2022.boltzmann_ev_k * 298.15 * math.log(10.0)
    )
    assert res.nernst_slope_v_per_ph == pytest.approx(expected_slope, rel=1e-12)
    assert res.nernst_slope_v_per_ph == pytest.approx(-0.05915935, abs=1e-7)
    assert res.water_o2_line[1][0] == pytest.approx(1.229, abs=1e-9)

    region_names = {name for name, _ in res.regions}
    assert region_names == {"Zn(s)", "Zn2+(aq)", "ZnO(s)", "ZnO2^2-(aq)"}
    assert len(res.boundary_segments) >= 4

    # Verify compatibility directly with thermo.plot_pourbaix
    ax = thermo_plots.plot_pourbaix(
        res.regions, ph_range=(0.0, 14.0), potential_range=(-1.6, 1.6)
    )
    plt.close(ax.figure)

    # Fe2+/Fe3+ horizontal redox boundary at E^0 = +0.771 V (pH-independent)
    fe_res = echem_thermo.compute_pourbaix_diagram(
        [
            {"name": "Fe(s)", "delta_g0_ev": 0.0, "n_e": 0, "n_h": 0},
            {
                "name": "Fe2+",
                "delta_g0_ev": -0.948,
                "n_e": 2,
                "n_h": 0,
                "concentration": 1.0,
            },
            {
                "name": "Fe3+",
                "delta_g0_ev": -0.948 + 0.771,
                "n_e": 3,
                "n_h": 0,
                "concentration": 1.0,
            },
            {
                "name": "1/2 Fe2O3(s)",
                "delta_g0_ev": -0.165,
                "n_e": 3,
                "n_h": 3,
            },
        ],
        ph_range=(0.0, 14.0),
        u_range=(-1.2, 1.6),
    )
    fe_names = {nm for nm, _ in fe_res.regions}
    assert {"Fe(s)", "Fe2+", "Fe3+", "1/2 Fe2O3(s)"} <= fe_names

    # Cu-H2O check
    cu_res = echem_thermo.compute_pourbaix_diagram(
        [
            {"name": "Cu(s)", "delta_g0_ev": 0.0, "n_e": 0, "n_h": 0},
            {
                "name": "Cu2+(aq)",
                "delta_g0_ev": 0.679,
                "n_e": 2,
                "n_h": 0,
                "phase": "aqueous",
            },
            {"name": "1/2 Cu2O(s)", "delta_g0_ev": 0.471, "n_e": 1, "n_h": 1},
            {"name": "CuO(s)", "delta_g0_ev": 1.116, "n_e": 2, "n_h": 2},
        ],
        default_ion_conc=1e-6,
    )
    assert {nm for nm, _ in cu_res.regions} == {
        "Cu(s)",
        "Cu2+(aq)",
        "1/2 Cu2O(s)",
        "CuO(s)",
    }


def test_randles_eis_analytical_semicircle_warburg_and_nls_recovery() -> None:
    r_s_true = 18.5
    r_ct_true = 140.0
    c_dl_true = 2.5e-5
    f_apex = 1.0 / (2.0 * math.pi * r_ct_true * c_dl_true)
    freqs = np.geomspace(1e-2, 1e6, 121)

    z_ideal = echem_thermo.compute_randles_eis(
        freqs, r_s_true, r_ct_true, c_dl_true
    )
    # High-freq limit -> R_s; Low-freq limit -> R_s + R_ct; diameter == R_ct
    assert float(np.real(z_ideal[-1])) == pytest.approx(r_s_true, rel=1e-4)
    assert float(np.real(z_ideal[0])) == pytest.approx(
        r_s_true + r_ct_true, rel=1e-4
    )
    diameter = float(np.max(np.real(z_ideal)) - np.min(np.real(z_ideal)))
    assert diameter == pytest.approx(r_ct_true, rel=1e-4)

    z_at_apex = echem_thermo.compute_randles_eis(
        [f_apex], r_s_true, r_ct_true, c_dl_true
    )[0]
    assert float(np.real(z_at_apex)) == pytest.approx(
        r_s_true + 0.5 * r_ct_true, rel=1e-12
    )
    assert float(-np.imag(z_at_apex)) == pytest.approx(
        0.5 * r_ct_true, rel=1e-12
    )

    fit_ideal = echem_thermo.fit_randles_eis(freqs, z_ideal)
    assert fit_ideal.r_s == pytest.approx(r_s_true, rel=1e-6)
    assert fit_ideal.r_ct == pytest.approx(r_ct_true, rel=1e-6)
    assert fit_ideal.c_dl == pytest.approx(c_dl_true, rel=1e-6)
    assert fit_ideal.r_squared > 0.999999

    # CPE + Warburg 45-degree low-frequency tail & full 5-parameter recovery
    z_warburg_low = echem_thermo.compute_randles_eis(
        [1e-4, 2e-4],
        r_s_true,
        r_ct_true,
        c_dl_true,
        cpe_alpha=0.86,
        sigma_warburg=35.0,
    )
    d_re = float(np.real(z_warburg_low[0]) - np.real(z_warburg_low[1]))
    d_neg_im = float(
        (-np.imag(z_warburg_low[0])) - (-np.imag(z_warburg_low[1]))
    )
    assert d_neg_im / d_re == pytest.approx(1.0, rel=5e-4)

    z_cw = echem_thermo.compute_randles_eis(
        freqs,
        r_s_true,
        r_ct_true,
        c_dl_true,
        cpe_alpha=0.86,
        sigma_warburg=35.0,
    )

    fit_cw = echem_thermo.fit_randles_eis(
        freqs, z_cw, fit_cpe=True, fit_warburg=True
    )
    assert fit_cw.r_s == pytest.approx(r_s_true, rel=1e-4)
    assert fit_cw.r_ct == pytest.approx(r_ct_true, rel=1e-4)
    assert fit_cw.c_dl == pytest.approx(c_dl_true, rel=1e-4)
    assert fit_cw.cpe_alpha == pytest.approx(0.86, rel=1e-4)
    assert fit_cw.sigma_warburg == pytest.approx(35.0, rel=1e-4)


def test_phonon_thermodynamics_dulong_petit_zpe_and_imaginary_warning() -> None:
    # 2-atom unit cell -> 6 positive modes in THz
    freqs_thz = np.array([3.0, 4.5, 6.0, 8.5, 11.0, 14.0], dtype=np.float64)
    temps = np.array([0.0, 2.0, 100.0, 300.0, 50000.0], dtype=np.float64)
    res = echem_thermo.compute_phonon_thermodynamics(freqs_thz, temps)

    h_ev_thz = elements.CODATA2022.thz_to_mev * 1e-3
    r_gas = (
        elements.CODATA2022.boltzmann_ev_k
        * elements.CODATA2022.ev_to_kj_mol
        * 1000.0
    )
    expected_zpe = 0.5 * float(np.sum(freqs_thz)) * h_ev_thz
    assert res.zpe_ev == pytest.approx(expected_zpe, rel=1e-13)
    assert res.n_imaginary_modes == 0

    # T = 0 K & T -> 0 quantum limit
    assert res.cv_j_mol_k[0] == 0.0
    assert res.entropy_j_mol_k[0] == 0.0
    assert res.free_energy_ev[0] == pytest.approx(expected_zpe, rel=1e-13)
    assert res.internal_energy_ev[0] == pytest.approx(expected_zpe, rel=1e-13)
    assert res.cv_j_mol_k[1] < 1e-12

    # High-T Dulong-Petit limit: C_V -> 3 * N_atoms * R = 6 * R
    assert res.dulong_petit_j_mol_k == pytest.approx(6.0 * r_gas, rel=1e-13)
    assert res.cv_j_mol_k[-1] == pytest.approx(6.0 * r_gas, rel=1e-4)

    # Exact Helmholtz identity F(T) == U(T) - T * S(T)
    s_ev_k = res.entropy_j_mol_k / (
        elements.CODATA2022.ev_to_kj_mol * 1000.0
    )
    np.testing.assert_allclose(
        res.free_energy_ev,
        res.internal_energy_ev - temps * s_ev_k,
        rtol=1e-12,
        atol=1e-14,
    )

    # PhononBandStructure with imaginary soft mode (< -1e-3 THz) warns cleanly
    pbs = electronic.PhononBandStructure(
        q_distances=[0.0, 1.0],
        frequencies=[[-0.45, 5.0, 8.0], [2.0, 5.5, 8.5]],
    )
    with pytest.warns(UserWarning, match="imaginary phonon mode"):
        res_im = echem_thermo.compute_phonon_thermodynamics(pbs, [300.0])
    assert res_im.n_imaginary_modes == 1
    assert res_im.n_modes_per_cell == pytest.approx(2.5)


def test_arrhenius_and_eyring_exact_recovery_and_student_t_bands() -> None:
    temps = np.linspace(300.0, 600.0, 9)
    ea_true_ev = 0.72
    ln_a_true = 28.4
    k_arr = np.exp(
        ln_a_true - ea_true_ev / (elements.CODATA2022.boltzmann_ev_k * temps)
    )
    arr_res = kinetics.fit_arrhenius(temps, k_arr)
    assert arr_res.ea_ev == pytest.approx(ea_true_ev, rel=1e-12)
    assert arr_res.ea_kj_mol == pytest.approx(
        ea_true_ev * elements.CODATA2022.ev_to_kj_mol, rel=1e-12
    )
    assert arr_res.ln_a == pytest.approx(ln_a_true, rel=1e-12)
    assert arr_res.r_squared == pytest.approx(1.0, abs=1e-14)

    # Noisy Arrhenius verify hyperbolic Student-t CI band waist at mean(1/T)
    rng = np.random.default_rng(7)
    k_noisy = k_arr * np.exp(rng.normal(0.0, 0.04, size=temps.shape))
    arr_noisy = kinetics.fit_arrhenius(temps, k_noisy, confidence=0.95)
    widths = arr_noisy.ci_high - arr_noisy.ci_low
    assert np.all(widths > 0.0)
    mid_idx = int(
        np.argmin(np.abs(arr_noisy.inv_t_grid - np.mean(1.0 / temps)))
    )
    assert widths[mid_idx] < widths[0]
    assert widths[mid_idx] < widths[-1]

    # Exact Eyring TST recovery
    dh_true_kj = 68.5
    ds_true_j = -42.0
    r_gas = (
        elements.CODATA2022.boltzmann_ev_k
        * elements.CODATA2022.ev_to_kj_mol
        * 1000.0
    )
    kb_over_h = elements.CODATA2022.boltzmann_ev_k / (
        elements.CODATA2022.thz_to_mev * 1e-15
    )
    k_eyr = (
        kb_over_h
        * temps
        * np.exp(ds_true_j / r_gas)
        * np.exp(-(dh_true_kj * 1000.0) / (r_gas * temps))
    )
    eyr_res = kinetics.fit_eyring(temps, k_eyr, ref_temp_k=298.15)
    assert eyr_res.delta_h_kj_mol == pytest.approx(dh_true_kj, rel=1e-12)
    assert eyr_res.delta_s_j_mol_k == pytest.approx(ds_true_j, rel=1e-12)
    assert eyr_res.delta_g_ref_kj_mol == pytest.approx(
        dh_true_kj - 298.15 * ds_true_j / 1000.0, rel=1e-12
    )
    assert eyr_res.r_squared == pytest.approx(1.0, abs=1e-14)


def test_bateman_sequential_and_reversible_stiff_kinetics_ode() -> None:
    # Analytical Bateman chain: A --k1--> B --k2--> C
    a0 = 1.6
    k1 = 0.85
    k2 = 0.30
    ode_res = kinetics.solve_kinetics_ode(
        species_names=("A", "B", "C"),
        reactions=[
            {"reactants": {"A": 1}, "products": {"B": 1}, "k": k1},
            {"reactants": {"B": 1}, "products": {"C": 1}, "k": k2},
        ],
        initial_conc={"A": a0},
        t_span=(0.0, 12.0),
        n_points=240,
    )
    t = ode_res.times
    a_exact = a0 * np.exp(-k1 * t)
    b_exact = a0 * (k1 / (k2 - k1)) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    c_exact = a0 - a_exact - b_exact
    assert float(np.max(np.abs(ode_res.species_profiles["A"] - a_exact))) < 1e-7
    assert float(np.max(np.abs(ode_res.species_profiles["B"] - b_exact))) < 1e-7
    assert float(np.max(np.abs(ode_res.species_profiles["C"] - c_exact))) < 1e-7

    # Reversible stiff dimerization 2 A <-> A2 via Radau + analytical Jacobian
    kf, kr = 50.0, 10.0
    stiff_res = kinetics.solve_kinetics_ode(
        species_names=["A", "A2"],
        reactions=[
            {"reactants": {"A": 2}, "products": {"A2": 1}, "k": kf, "k_rev": kr}
        ],
        initial_conc=[1.0, 0.0],
        t_span=(0.0, 5.0),
        n_points=80,
        method="Radau",
    )
    a_eq = float(stiff_res.species_profiles["A"][-1])
    a2_eq = float(stiff_res.species_profiles["A2"][-1])
    assert a_eq + 2.0 * a2_eq == pytest.approx(1.0, abs=1e-9)
    assert a2_eq / (a_eq * a_eq) == pytest.approx(kf / kr, rel=1e-6)


def test_relocated_core_solvers_parity_and_validation() -> None:
    be = np.linspace(292.0, 282.0, 120)
    inten = 80.0 + 400.0 * np.exp(-0.5 * ((be - 285.0) / 0.6) ** 2) + (
        30.0 * (be > 285.0)
    )
    np.testing.assert_allclose(
        relocated.compute_shirley_background(be, inten),
        xps_plots.compute_shirley_background(be, inten),
        rtol=1e-13,
        atol=1e-13,
    )
    for mult, j_val in (
        ("s", None),
        ("q", 7.1),
        ("dd", (8.2, 2.4)),
        ("m", 6.5),
    ):
        p1, w1 = relocated.expand_nmr_multiplet(3.5, 2.0, mult, j_val, 400.0)
        p2, w2 = nmr_plots.expand_nmr_multiplet(3.5, 2.0, mult, j_val, 400.0)
        np.testing.assert_allclose(p1, p2)
        np.testing.assert_allclose(w1, w2)

    for geom in ("octahedral", "tetrahedral", "square_planar", "d3h"):
        lv1 = relocated.crystal_field_levels(geom, delta=2.4)
        lv2 = cf_plots.crystal_field_levels(geom, delta=2.4)
        assert lv1 == lv2
        assert sum(deg * eng for _, eng, deg in lv1) == pytest.approx(
            0.0, abs=1e-12
        )
        for sp_state in ("high", "low"):
            assert relocated.fill_crystal_field_orbitals(
                lv1, 6, sp_state
            ) == cf_plots.fill_crystal_field_orbitals(lv2, 6, sp_state)


def test_solver_input_validation_errors() -> None:
    with pytest.raises(exceptions.StructureError):
        echem_thermo.PourbaixSpecies("", 0.0)
    with pytest.raises(exceptions.StructureError):
        echem_thermo.PourbaixSpecies("Zn2+", 0.0, concentration=-1.0)
    with pytest.raises(exceptions.StructureError):
        echem_thermo.compute_pourbaix_diagram([])
    with pytest.raises(exceptions.StructureError):
        echem_thermo.compute_randles_eis([-1.0, 10.0], 10.0, 50.0, 1e-5)
    with pytest.raises(exceptions.StructureError):
        echem_thermo.fit_randles_eis([1.0, 10.0], [10.0 + 0j, 5.0 + 0j])
    with pytest.raises(exceptions.StructureError):
        echem_thermo.compute_phonon_thermodynamics([0.0, 0.0], [300.0])
    with pytest.raises(exceptions.StructureError):
        kinetics.fit_arrhenius([300.0, 300.0], [1.0, 2.0])
    with pytest.raises(exceptions.StructureError):
        kinetics.fit_eyring([300.0, 400.0], [1.0, 2.0], transmission_coeff=0.0)
    with pytest.raises(exceptions.StructureError):
        kinetics.solve_kinetics_ode(["A"], [], {"A": 1.0}, (0.0, 1.0))
    with pytest.raises(exceptions.StructureError):
        relocated.compute_shirley_background([1.0], [1.0])
    with pytest.raises(exceptions.StructureError):
        relocated.expand_nmr_multiplet(1.0, -1.0)
    with pytest.raises(exceptions.StructureError):
        relocated.crystal_field_levels("octahedral", delta=-1.0)
    with pytest.raises(exceptions.StructureError):
        relocated.fill_crystal_field_orbitals([("e", 0.0, 2)], 3, "invalid")


def test_additional_solver_branches_and_vasp_layouts(
    tmp_path: pathlib.Path,
) -> None:
    # Relocated NMR/CF/Shirley branches
    p_q, w_q = relocated.expand_nmr_multiplet(2.1, 1.0, "quint", 6.8)
    assert len(p_q) == 5
    assert float(np.sum(w_q)) == pytest.approx(1.0)
    p_m, _ = relocated.expand_nmr_multiplet(1.8, 1.0, "m", [7.0, 3.5])
    assert len(p_m) == 4
    p_d3, _ = relocated.expand_nmr_multiplet(4.0, 1.0, "ddd", [8.0])
    assert len(p_d3) >= 4
    custom_lv = relocated.crystal_field_levels(
        levels=[("a1", -0.5, 1), ("e", 0.25, 2)]
    )
    assert len(custom_lv) == 2
    flat_bg = relocated.compute_shirley_background(
        [1.0, 2.0, 3.0], [5.0, 5.0, 5.0]
    )
    np.testing.assert_allclose(flat_bg, [5.0, 5.0, 5.0])
    with pytest.raises(exceptions.StructureError):
        relocated.crystal_field_levels("unknown_geom")
    with pytest.raises(exceptions.StructureError):
        relocated.crystal_field_levels(levels=[])
    with pytest.raises(exceptions.StructureError):
        relocated.expand_nmr_multiplet(1.0, 1.0, "xyz_bad")

    # Electrochem/Thermo additional branches (g0_ev, dominated parallel state,
    # pure R_s EIS, weighted phonon mapping)
    pb_dom = echem_thermo.compute_pourbaix_diagram(
        [
            {"name": "M(s)", "g0_ev": 0.0, "n_e": 0, "n_h": 0},
            {"name": "M_meta(s)", "g0_ev": 0.4, "n_e": 0, "n_h": 0},
        ]
    )
    assert [nm for nm, _ in pb_dom.regions] == ["M(s)"]
    z_res = echem_thermo.compute_randles_eis([10.0, 100.0], 12.0, 0.0, 1e-5)
    np.testing.assert_allclose(z_res, [12.0 + 0j, 12.0 + 0j])
    ph_w = echem_thermo.compute_phonon_thermodynamics(
        {"frequencies": [[4.0, 6.0], [5.0, 7.0]], "weights": [1.0, 3.0]},
        [200.0, 400.0],
    )
    assert ph_w.n_modes_per_cell == pytest.approx(2.0)

    # Kinetics 2-point exact OLS & validation branches
    arr2 = kinetics.fit_arrhenius([300.0, 500.0], [1.0, 25.0])
    assert arr2.ea_ev_err == 0.0
    np.testing.assert_allclose(arr2.ci_low, arr2.ln_k_fit)
    with pytest.raises(exceptions.StructureError):
        kinetics.fit_arrhenius([300.0, 400.0], [1.0, 2.0], confidence=1.2)
    with pytest.raises(exceptions.StructureError):
        kinetics.solve_kinetics_ode(
            ["A", "B"],
            [{"reactants": {"A": 1}, "products": {"B": 1}, "k": 1.0}],
            {"A": 1.0},
            (0.0, 1.0),
            method="INVALID",
        )
    with pytest.raises(exceptions.StructureError):
        kinetics.solve_kinetics_ode(
            ["A"],
            [{"reactants": {"Z": 1}, "products": {"A": 1}, "k": 1.0}],
            {"A": 1.0},
            (0.0, 1.0),
        )
    with pytest.raises(exceptions.StructureError):
        kinetics.solve_kinetics_ode(
            ["A"],
            [{"reactants": {"A": 1}, "products": {"A": 1}, "k": 1.0}],
            [-1.0],
            (0.0, 1.0),
        )

    # VASP DOSCAR 3-col (1+3), 4-col (1+4), and truncated PDOS error
    d3 = tmp_path / "DOSCAR_3"
    d3.write_text(
        " 1 1 1 0\n 0 0 0 0 0\n 1e-4\n CAR\n Si\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 1.0 1.0\n 1.0 2.0 3.0\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 0.2 0.3 0.5\n 1.0 0.5 0.5 1.0\n",
        encoding="utf-8",
    )
    dos3 = vasp.read_doscar(d3)
    np.testing.assert_allclose(dos3.projected_dos["d"], [0.5, 1.0])

    d4 = tmp_path / "DOSCAR_4"
    d4.write_text(
        " 1 1 1 0\n 0 0 0 0 0\n 1e-4\n CAR\n Ce\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 1.0 1.0\n 1.0 2.0 3.0\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 0.1 0.2 0.3 0.4\n 1.0 0.2 0.4 0.6 0.8\n",
        encoding="utf-8",
    )
    dos4 = vasp.read_doscar(d4)
    np.testing.assert_allclose(dos4.projected_dos["f"], [0.4, 0.8])

    d_trunc = tmp_path / "DOSCAR_TRUNC"
    d_trunc.write_text(
        " 2 2 1 0\n 0 0 0 0 0\n 1e-4\n CAR\n Si\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 1.0 1.0\n 1.0 2.0 3.0\n"
        " 2.0 -2.0 2 0.0 1.0\n -1.0 0.2 0.3 0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(exceptions.ParseError, match="Incomplete VASP DOSCAR"):
        vasp.read_doscar(d_trunc)

