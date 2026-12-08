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
"""Tests for M7 thermo, EIS, 2D-slab RDF, MSD, kinetics, & KDE parity plots."""

from __future__ import annotations

import dataclasses
import math
import types

from matplotlib import collections as mcollections
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np
import pytest

from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.data import elements
from xkcd_matchem.plots import charts
from xkcd_matchem.plots import electrochem
from xkcd_matchem.plots import kinetics
from xkcd_matchem.plots import thermo
from xkcd_matchem.plots import trajectory as traj_plots
from xkcd_matchem.style import layout
from xkcd_matchem.style import theme


def _collect_axes_texts(ax: plt.Axes) -> str:
    """Concatenates all visible annotation/text strings on ``ax``."""
    return "\n".join(t.get_text() for t in ax.texts if t.get_visible())


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_quantitative_nernstian_plot_pourbaix_and_layout(preset: str) -> None:
    species = [
        {"name": "Zn", "delta_g0_ev": 0.0, "n_electrons": 0, "n_protons": 0},
        {
            "name": "Zn2+",
            "delta_g0_kj_mol": -147.06,
            "n_electrons": 2,
            "n_protons": 0,
            "phase": "aqueous",
        },
        {
            "name": "ZnO",
            "delta_g0_ev": -0.864,
            "n_electrons": 2,
            "n_protons": 2,
            "phase": "solid",
        },
    ]
    ax = thermo.plot_pourbaix(
        species=species,
        ph_range=(0.0, 14.0),
        potential_range=(-1.4, 1.4),
        ion_concentration=1e-6,
        temperature_k=298.15,
        preset=preset,
        title="Zn-H2O Pourbaix",
    )
    fig = ax.figure
    try:
        polys = [p for p in ax.patches if isinstance(p, patches.Polygon)]
        assert len(polys) == 3
        txt_blob = _collect_axes_texts(ax)
        for sp_lbl in ("Zn", "Zn2+", "ZnO"):
            assert sp_lbl in txt_blob

        h2_lines = [
            ln for ln in ax.lines if ln.get_label() == "H2/H+"
        ]
        assert len(h2_lines) == 1
        xdata = np.asarray(h2_lines[0].get_xdata(), dtype=np.float64)
        ydata = np.asarray(h2_lines[0].get_ydata(), dtype=np.float64)
        slope = float((ydata[-1] - ydata[0]) / (xdata[-1] - xdata[0]))
        expected_slope = -(
            elements.CODATA2022.boltzmann_ev_k * 298.15 * math.log(10.0)
        )
        assert slope == pytest.approx(expected_slope, rel=1e-5)

        rep = layout.audit_figure_layout(fig)
        assert rep.passed, f"Pourbaix layout failed on {preset}: {rep}"
    finally:
        plt.close(fig)


def test_pourbaix_validation_and_core_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(exceptions.StructureError):
        thermo.plot_pourbaix()

    @dataclasses.dataclass(frozen=True)
    class _FakeSp:
        name: str
        delta_g0_ev: float
        n_electrons: int = 0
        n_protons: int = 0
        concentration: float = 1.0
        phase: str = "solid"

    sp_objs = [
        _FakeSp("Cu", 0.0, 0, 0),
        _FakeSp("Cu2+", 0.679, 2, 0, phase="aqueous"),
        _FakeSp("CuO", 0.840, 2, 2, phase="solid"),
    ]
    ax_fb = thermo.plot_pourbaix(species=sp_objs, preset=None)
    plt.close(ax_fb.figure)

    fake_mod = types.ModuleType("xkcd_matchem.core.electrochem_thermo")
    called: list[bool] = []

    def _fake_compute(species_in, **kwargs):
        called.append(True)
        return types.SimpleNamespace(
            regions=[
                ("Cu", [(0.0, -1.2), (14.0, -1.2), (14.0, 0.1), (0.0, 0.1)]),
                ("Cu2+", [(0.0, 0.1), (7.0, 0.1), (7.0, 2.0), (0.0, 2.0)]),
                ("CuO", [(7.0, 0.1), (14.0, 0.1), (14.0, 2.0), (7.0, 2.0)]),
            ]
        )

    fake_mod.compute_pourbaix_diagram = _fake_compute  # type: ignore[attr-defined]
    monkeypatch.setitem(
        __import__("sys").modules,
        "xkcd_matchem.core.electrochem_thermo",
        fake_mod,
    )
    ax_del = thermo.plot_pourbaix(species=sp_objs)
    try:
        assert called
        assert "CuO" in _collect_axes_texts(ax_del)
    finally:
        plt.close(ax_del.figure)


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_plot_phonon_thermo_dulong_petit_and_zpe(preset: str) -> None:
    freqs_thz = np.array([3.0, 5.0, 8.0], dtype=np.float64)
    fig, ax = thermo.plot_phonon_thermo(
        freqs_thz,
        temp_range=(5.0, 1400.0),
        n_points=140,
        show_dulong_petit=True,
        preset=preset,
        title="Harmonic Phonon Thermo",
    )
    try:
        r_gas = (
            elements.CODATA2022.boltzmann_ev_k
            * elements.CODATA2022.ev_to_kj_mol
            * 1000.0
        )
        dp_expected = 3.0 * r_gas
        cv_lines = [ln for ln in ax.lines if ln.get_label() == "$C_V(T)$"]
        assert len(cv_lines) == 1
        cv_data = np.asarray(cv_lines[0].get_ydata(), dtype=np.float64)
        assert float(cv_data[0]) < 0.05
        assert float(cv_data[-1]) == pytest.approx(dp_expected, rel=1.5e-2)

        dp_lines = [
            ln for ln in ax.lines if "Dulong-Petit" in str(ln.get_label())
        ]
        assert len(dp_lines) == 1
        sketch_params = dp_lines[0].get_sketch_params()
        assert sketch_params is not None
        assert sketch_params[0] == 0.0

        h_ev_thz = elements.CODATA2022.thz_to_mev * 1e-3
        expected_zpe_ev = 0.5 * float(np.sum(freqs_thz * h_ev_thz))
        assert f"{expected_zpe_ev:.3f} eV" in _collect_axes_texts(ax)

        rep = layout.audit_figure_layout(fig)
        assert rep.passed, f"Phonon thermo layout failed on {preset}: {rep}"
    finally:
        plt.close(fig)


def test_plot_phonon_thermo_bandstructure_and_imaginary_warning() -> None:
    q_dist = np.linspace(0.0, 1.0, 8)
    freqs = np.tile(np.array([0.0, 2.5, 4.2, 6.0, 7.5, -0.45]), (8, 1))
    ph_bs = electronic.PhononBandStructure(
        q_distances=q_dist, frequencies=freqs
    )
    with pytest.warns(UserWarning, match="imaginary"):
        fig, ax = thermo.plot_phonon_thermo(
            ph_bs,
            quantities=("cv", "s", "f"),
            energy_unit="eV",
            preset="classic",
        )
    try:
        assert "Imag modes" in _collect_axes_texts(ax)
        rep_ph = layout.audit_figure_layout(fig)
        assert rep_ph.passed, f"Twin-axis phonon layout failed: {rep_ph}"
    finally:
        plt.close(fig)

    fig_f, ax_f = thermo.plot_phonon_thermo(
        [4.0, 6.0, 8.0], quantities=("f",), energy_unit="kJ/mol"
    )
    plt.close(fig_f)


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_plot_eis_nyquist_bode_randles_recovery(preset: str) -> None:
    freqs = np.geomspace(0.1, 1.0e5, 45)
    r_s_true = 15.0
    r_ct_true = 120.0
    c_dl_true = 2.5e-5
    omega = 2.0 * np.pi * freqs
    z_comp = r_s_true + 1.0 / (1j * omega * c_dl_true + 1.0 / r_ct_true)

    fig_n, ax_n = electrochem.plot_eis(
        z_complex=z_comp,
        freq_hz=freqs,
        mode="nyquist",
        fit_randles=True,
        decade_tags=True,
        preset=preset,
        title="Randles Nyquist",
    )
    try:
        assert ax_n.get_aspect() in (1.0, "equal")
        txt_n = _collect_axes_texts(ax_n)
        assert "15.00" in txt_n
        assert "120.00" in txt_n
        assert "25.00" in txt_n
        assert "1 Hz" in txt_n or "10 Hz" in txt_n

        ink_hex = theme.get_preset(preset).ink_color.lower()
        for t_artist in ax_n.texts:
            assert str(t_artist.get_color()).lower() == ink_hex

        fit_lines = [
            ln for ln in ax_n.lines if ln.get_label() == "Randles Fit"
        ]
        scatters = [
            c
            for c in ax_n.collections
            if isinstance(c, mcollections.PathCollection)
        ]
        assert fit_lines
        assert scatters
        assert fit_lines[0].get_zorder() < scatters[0].get_zorder()

        rep_n = layout.audit_figure_layout(fig_n)
        assert rep_n.passed, f"Nyquist layout failed on {preset}: {rep_n}"
    finally:
        plt.close(fig_n)

    fig_b, (ax_nyq, ax_bode) = electrochem.plot_eis(
        np.real(z_comp),
        -np.imag(z_comp),
        freq_hz=freqs,
        mode="both",
        fit_randles=True,
        preset=preset,
    )
    try:
        assert ax_nyq.get_aspect() in (1.0, "equal")
        rep_b = layout.audit_figure_layout(fig_b)
        assert rep_b.passed, f"EIS both layout failed on {preset}: {rep_b}"
    finally:
        plt.close(fig_b)


def test_plot_eis_bode_only_circle_fallback_and_errors() -> None:
    freqs = np.geomspace(1.0, 1.0e4, 25)
    z_comp = 10.0 + 50.0 / (1.0 + 1j * 2.0 * np.pi * freqs * 50.0 * 1e-5)
    fig_b, ax_b = electrochem.plot_eis(
        z_complex=z_comp, freq_hz=freqs, mode="bode", fit_randles=True
    )
    plt.close(fig_b)

    fig_nf, _ = electrochem.plot_eis(
        np.real(z_comp), -np.imag(z_comp), mode="nyquist", fit_randles=True
    )
    plt.close(fig_nf)

    with pytest.raises(exceptions.StructureError):
        electrochem.plot_eis(np.real(z_comp), -np.imag(z_comp), mode="bode")
    with pytest.raises(exceptions.StructureError):
        electrochem.plot_eis(z_complex=z_comp, freq_hz=freqs, mode="unknown")


def test_2d_slab_and_1d_chain_compute_rdf_vacuum_invariance() -> None:
    rng = np.random.default_rng(42)
    frames_vac30: list[structure.AtomsData] = []
    frames_vac90: list[structure.AtomsData] = []
    for _ in range(18):
        xy = rng.uniform(0.0, 14.0, size=(80, 2))
        z_slab = rng.uniform(2.0, 8.0, size=(80, 1))
        pos = np.hstack([xy, z_slab])
        frames_vac30.append(
            structure.AtomsData(
                symbols=["Ar"] * 80,
                positions=pos,
                cell=np.diag([14.0, 14.0, 30.0]),
                pbc=(True, True, False),
            )
        )
        frames_vac90.append(
            structure.AtomsData(
                symbols=["Ar"] * 80,
                positions=pos.copy(),
                cell=np.diag([14.0, 14.0, 90.0]),
                pbc=(True, True, False),
            )
        )

    r_30, g_30 = trajectory.Trajectory(frames_vac30).compute_rdf(
        ("Ar", "Ar"), r_max=5.5, n_bins=22
    )
    r_90, g_90 = trajectory.Trajectory(frames_vac90).compute_rdf(
        ("Ar", "Ar"), r_max=5.5, n_bins=22
    )
    np.testing.assert_allclose(r_30, r_90)
    np.testing.assert_allclose(g_30, g_90, rtol=1e-12)
    tail_mean = float(np.mean(g_30[r_30 > 2.0]))
    assert tail_mean == pytest.approx(1.0, rel=0.08)

    # Pure 2D planar monolayer (z == 0).
    planar_frames = [
        structure.AtomsData(
            symbols=["C"] * 60,
            positions=np.column_stack(
                [rng.uniform(0.0, 15.0, (60, 2)), np.zeros(60)]
            ),
            cell=np.diag([15.0, 15.0, 25.0]),
            pbc=(True, True, False),
        )
        for _ in range(12)
    ]
    r_2d, g_2d = trajectory.Trajectory(planar_frames).compute_rdf(
        ("C", "C"), r_max=5.0, n_bins=16
    )
    assert float(np.mean(g_2d[r_2d > 1.5])) == pytest.approx(1.0, rel=0.10)

    # 1D periodic chain.
    chain = structure.AtomsData(
        symbols=["H"] * 20,
        positions=np.column_stack(
            [np.linspace(0.0, 19.0, 20), np.zeros(20), np.zeros(20)]
        ),
        cell=np.diag([20.0, 15.0, 15.0]),
        pbc=(True, False, False),
    )
    _, g_1d = trajectory.Trajectory([chain]).compute_rdf(
        ("H", "H"), r_max=4.5, n_bins=18
    )
    assert float(np.max(g_1d)) > 1.0


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_3d_random_walk_plot_msd_einstein_d_and_timeseries(
    preset: str,
) -> None:
    d_target = 0.25  # A^2 / ps -> 2.50e-5 cm^2 / s
    dt_ps = 0.20
    n_steps = 45
    step_len = math.sqrt(6.0 * d_target * dt_ps)
    basis_6 = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)
    n_groups = 90
    n_walkers = n_groups * 6
    pos = np.zeros((n_walkers, 3), dtype=np.float64)
    frames: list[structure.AtomsData] = [
        structure.AtomsData(symbols=["Li"] * n_walkers, positions=pos.copy())
    ]
    for _ in range(1, n_steps):
        steps = np.empty((n_walkers, 3), dtype=np.float64)
        for g_i in range(n_groups):
            perm = rng.permutation(6)
            steps[6 * g_i : 6 * (g_i + 1)] = step_len * basis_6[perm]
        pos = pos + steps
        frames.append(
            structure.AtomsData(
                symbols=["Li"] * n_walkers, positions=pos.copy()
            )
        )

    rw_traj = trajectory.Trajectory(
        frames=frames,
        times=np.arange(n_steps, dtype=np.float64) * dt_ps * 1000.0,
        metadata={"time_unit": "fs"},
    )
    fig, ax = traj_plots.plot_msd(
        rw_traj,
        species="Li",
        fit_window=(1.0, 8.5),
        dimensionality=3,
        preset=preset,
        title="3D Li Random-Walk MSD",
    )
    try:
        txt = _collect_axes_texts(ax)
        assert "0.25" in txt or "0.24" in txt or "0.26" in txt
        assert "e-05" in txt
        rep = layout.audit_figure_layout(fig)
        assert rep.passed, f"MSD layout failed on {preset}: {rep}"
    finally:
        plt.close(fig)

    ax_ts = traj_plots.plot_md_timeseries(
        rw_traj, metric="msd", preset=preset
    )
    try:
        assert "MSD" in ax_ts.get_ylabel()
    finally:
        plt.close(ax_ts.figure)


def test_plot_msd_subdiffusive_warning_and_tetrahedral_timeseries() -> None:
    times_ps = np.linspace(0.0, 10.0, 30)
    frames = [
        structure.AtomsData(
            symbols=["Na", "Na"],
            positions=np.array(
                [[t_v**0.15, 0.0, 0.0], [-t_v**0.15, 0.0, 0.0]],
                dtype=np.float64,
            ),
        )
        for t_v in times_ps
    ]
    caged_traj = trajectory.Trajectory(
        frames=frames,
        times=times_ps,
        metadata={"time_unit": "ps"},
    )
    with pytest.warns(UserWarning, match="alpha"):
        fig, ax = traj_plots.plot_msd(caged_traj, preset="classic")
    try:
        assert "Warn:" in _collect_axes_texts(ax)
    finally:
        plt.close(fig)

    # Canonical INTERNAL_UNITS["time"] == "fs" when time_unit is omitted.
    fs_traj = trajectory.Trajectory(
        frames=frames,
        times=times_ps * 1000.0,
    )
    with pytest.warns(UserWarning, match="alpha"):
        fig_fs, _ = traj_plots.plot_msd(fs_traj, fit_window=(1.0, 9.0))
    plt.close(fig_fs)

    # Diamond-like 8-atom Si cell for tetrahedral_order time series.
    a0 = 5.43
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    si_cell = np.eye(3) * a0
    si_frame = structure.AtomsData(
        symbols=["Si"] * 8,
        positions=frac @ si_cell,
        cell=si_cell,
        pbc=(True, True, True),
    )
    si_traj = trajectory.Trajectory(frames=[si_frame, si_frame])
    ax_q = traj_plots.plot_md_timeseries(si_traj, metric="tetrahedral_order")
    try:
        y_q = np.asarray(ax_q.lines[0].get_ydata(), dtype=np.float64)
        np.testing.assert_allclose(y_q, 1.0, atol=1e-6)
    finally:
        plt.close(ax_q.figure)


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_plot_arrhenius_eyring_and_kinetics_ode_bateman(preset: str) -> None:
    temps = np.linspace(300.0, 600.0, 9)
    kb_ev = elements.CODATA2022.boltzmann_ev_k
    ea_true_ev = 0.620
    ln_a_true = 22.40
    rates_arr = np.exp(ln_a_true - ea_true_ev / (kb_ev * temps))

    fig_a, ax_a = kinetics.plot_arrhenius(
        temps,
        rates_arr,
        confidence=0.95,
        energy_unit="eV",
        preset=preset,
        title="Arrhenius Plot",
    )
    try:
        txt_a = _collect_axes_texts(ax_a)
        assert "0.620 eV" in txt_a
        assert "22.40" in txt_a
        polys = [
            c
            for c in ax_a.collections
            if isinstance(c, mcollections.PolyCollection)
        ]
        scats = [
            c
            for c in ax_a.collections
            if isinstance(c, mcollections.PathCollection)
        ]
        assert polys
        assert scats
        assert polys[0].get_zorder() < scats[0].get_zorder()
        rep_a = layout.audit_figure_layout(fig_a)
        assert rep_a.passed, f"Arrhenius layout failed on {preset}: {rep_a}"
    finally:
        plt.close(fig_a)

    # Eyring TST exact parameter recovery.
    h_ev_s = elements.CODATA2022.thz_to_mev * 1e-15
    r_gas = kb_ev * elements.CODATA2022.ev_to_kj_mol * 1000.0
    dh_true_kj = 54.00
    ds_true_j_k = -38.5
    rates_eyr = (
        (kb_ev * temps / h_ev_s)
        * np.exp(ds_true_j_k / r_gas)
        * np.exp(-(dh_true_kj * 1000.0) / (r_gas * temps))
    )
    fig_e, ax_e = kinetics.plot_eyring(
        temps,
        rates_eyr,
        confidence=0.95,
        preset=preset,
        title="Eyring TST Plot",
    )
    try:
        txt_e = _collect_axes_texts(ax_e)
        assert "54.00 kJ/mol" in txt_e
        assert "-38.5" in txt_e
        rep_e = layout.audit_figure_layout(fig_e)
        assert rep_e.passed, f"Eyring layout failed on {preset}: {rep_e}"
    finally:
        plt.close(fig_e)

    # Bateman consecutive A -> B -> C exact ODE verification.
    k1, k2 = 0.80, 0.30
    fig_o, ax_o = kinetics.plot_kinetics_ode(
        ["A", "B", "C"],
        [
            {"reactants": {"A": 1}, "products": {"B": 1}, "k": k1},
            {"reactants": {"B": 1}, "products": {"C": 1}, "k": k2},
        ],
        {"A": 1.0, "B": 0.0, "C": 0.0},
        (0.0, 10.0),
        annotate_max_intermediate=True,
        preset=preset,
        title="Consecutive Kinetics",
    )
    try:
        b_lines = [ln for ln in ax_o.lines if ln.get_label() == "[B]"]
        assert len(b_lines) == 1
        t_num = np.asarray(b_lines[0].get_xdata(), dtype=np.float64)
        b_num = np.asarray(b_lines[0].get_ydata(), dtype=np.float64)
        b_exact = (k1 / (k2 - k1)) * (
            np.exp(-k1 * t_num) - np.exp(-k2 * t_num)
        )
        np.testing.assert_allclose(b_num, b_exact, atol=1e-6)
        assert "[B]" in _collect_axes_texts(ax_o)
        rep_o = layout.audit_figure_layout(fig_o)
        assert rep_o.passed, f"Kinetics ODE layout failed on {preset}: {rep_o}"
    finally:
        plt.close(fig_o)


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_plot_parity_dense_kde_uncertainty_and_residual_inset(
    preset: str,
) -> None:
    rng = np.random.default_rng(7)
    y_true = rng.normal(loc=1.5, scale=0.8, size=620)
    y_std = np.full(620, 0.12, dtype=np.float64)
    y_pred = y_true + rng.normal(loc=0.0, scale=0.11, size=620)

    ax = charts.plot_parity(
        y_true,
        y_pred,
        unit="eV",
        density="auto",
        y_std=y_std,
        residual_inset=True,
        colorbar=True,
        preset=preset,
        title="Dense MLIP Parity",
    )
    fig = ax.figure
    try:
        assert len(fig.axes) >= 2  # main ax + colorbar
        assert len(ax.child_axes) == 1  # residual histogram inset
        polys = [
            c
            for c in ax.collections
            if isinstance(c, mcollections.PolyCollection)
        ]
        scats = [
            c
            for c in ax.collections
            if isinstance(c, mcollections.PathCollection)
        ]
        assert polys
        assert scats
        assert max(p.get_zorder() for p in polys) < scats[0].get_zorder()

        rep = layout.audit_figure_layout(fig)
        assert rep.passed, f"KDE Parity layout failed on {preset}: {rep}"
    finally:
        plt.close(fig)


def test_plot_parity_hexbin_collinear_kde_and_validation() -> None:
    xs = np.linspace(0.0, 2.0, 40)
    ax_col = charts.plot_parity(xs, xs, density="kde")
    plt.close(ax_col.figure)

    ax_hex = charts.plot_parity(
        xs, xs + 0.05 * np.sin(xs), density="hexbin", residual_inset=True
    )
    plt.close(ax_hex.figure)

    with pytest.raises(exceptions.StructureError):
        charts.plot_parity([1.0, 2.0], [1.0, 2.0], y_std=[-0.1, 0.2])
    with pytest.raises(exceptions.StructureError):
        charts.plot_parity([1.0, 2.0], [1.0, 2.0], density="bogus")
