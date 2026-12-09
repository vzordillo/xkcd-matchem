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
"""Milestone 7 tests for reaction, catalytic, MO, phonon, Rietveld, and Tauc."""

from __future__ import annotations

import matplotlib
from matplotlib import artist as martist
from matplotlib import colors as mcolors
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np
import pytest

from xkcd_matchem.core import electronic as elec_core
from xkcd_matchem.core import exceptions
from xkcd_matchem.io import loader
from xkcd_matchem.plots import _spectroscopy_peaks as spec_peaks
from xkcd_matchem.plots import electronic as elec_plots
from xkcd_matchem.plots import reactions
from xkcd_matchem.plots import spectroscopy as spec_plots
from xkcd_matchem.style import layout
from xkcd_matchem.style import theme


matplotlib.use("Agg")


def _is_unsketched(art: martist.Artist) -> bool:
    """Returns True when an artist has zero path-sketch wiggle amplitude."""
    sk = art.get_sketch_params()
    return sk is None or float(sk[0]) == 0.0


def test_multi_pathway_reaction_profile_and_ddg_annotation() -> None:
    preset_obj = theme.get_preset("classic")
    ink_hex = mcolors.to_hex(preset_obj.ink_color).lower()
    ax = reactions.plot_reaction_profile(
        [0.0, 1.15, -0.45],
        ["Reactants", "TS", "Products"],
        pathway_label="Uncatalyzed",
        additional_pathways=[
            {
                "energies": [0.0, 0.50, -0.45],
                "label": "Catalyzed",
                "labels": ["Reactants", "TS-cat", "Products"],
                "linestyle": "--",
            }
        ],
        preset="classic",
        title="Catalytic Barrier Lowering",
    )
    try:
        texts = [t.get_text() for t in ax.texts]
        assert any("Ea = 1.15 eV" in t for t in texts)
        ddg_artists = [
            t for t in ax.texts if "\\Delta\\Delta G^\\ddagger" in t.get_text()
        ]
        assert len(ddg_artists) == 1
        assert "-0.65 eV" in ddg_artists[0].get_text()
        assert mcolors.to_hex(ddg_artists[0].get_color()).lower() == ink_hex
        patch = ddg_artists[0].get_bbox_patch()
        assert patch is not None
        assert _is_unsketched(patch)
        leg = ax.get_legend()
        assert leg is not None
        leg_lbls = [t.get_text() for t in leg.get_texts()]
        assert leg_lbls == ["Uncatalyzed", "Catalyzed"]
    finally:
        plt.close(ax.figure)

    # Different state count pathway mapped onto shared reaction coordinate.
    ax_multi = reactions.plot_reaction_profile(
        [0.0, 1.30, -0.40],
        ["R", "TS", "P"],
        additional_pathways=[
            {"energies": [0.0, 0.45, -0.10, 0.55, -0.40], "label": "Stepwise"}
        ],
    )
    try:
        assert any(
            "-0.65 eV" in t.get_text() for t in ax_multi.texts
        )
    finally:
        plt.close(ax_multi.figure)

    with pytest.raises(exceptions.StructureError):
        reactions.plot_reaction_profile(
            [0.0, 0.8, -0.2], additional_pathways=[{"label": "MissingE"}]
        )


def test_catalytic_cycle_isotropic_geometry_and_transfers() -> None:
    steps = [
        "Pd(0)L2",
        {"label": "LPd(Ar)(Br)", "delta_g": -0.42},
        {
            "label": "LPd(Ar)(R)",
            "delta_g": -0.18,
            "step_label": "Transmetal.",
        },
        {"label": "Pd(0)L2(Ar-R)", "delta_g": -0.65},
    ]
    transfers = [
        {"step": 0, "in": "Ar-Br", "out": None},
        {"step": 1, "in": "R-B(OH)2", "out": "Br-B(OH)2"},
        {"step": 3, "in": None, "out": "Ar-R"},
    ]
    sw = theme.stroke_weights("classic")
    ink_hex = mcolors.to_hex(theme.get_preset("classic").ink_color).lower()

    # Embed inside an intentionally wide rectangular subplot to verify isotropic
    # circular pixel geometry.
    fig_rect, ax_rect = plt.subplots(figsize=(9.6, 4.2))
    fig, ax = reactions.plot_catalytic_cycle(
        steps,
        title="Suzuki-Miyaura Cycle",
        catalyst_center_label="Pd(0)/Pd(II)",
        transfers=transfers,
        radius=1.25,
        ax=ax_rect,
        preset="classic",
    )
    try:
        assert fig is fig_rect
        assert ax is ax_rect
        fig.canvas.draw()
        p0 = ax.transData.transform((0.0, 0.0))
        px = ax.transData.transform((1.25, 0.0))
        py = ax.transData.transform((0.0, 1.25))
        rx_px = float(np.hypot(px[0] - p0[0], px[1] - p0[1]))
        ry_px = float(np.hypot(py[0] - p0[0], py[1] - p0[1]))
        assert abs(rx_px / ry_px - 1.0) < 1e-3

        lws = {round(float(ln.get_linewidth()), 2) for ln in ax.lines}
        assert sw.primary in lws
        assert sw.overlay in lws

        rendered = " | ".join(t.get_text() for t in ax.texts)
        for token in (
            "Pd(0)L2",
            "LPd(Ar)(Br)",
            "Ar-Br",
            "Ar-R",
            "Pd(0)/Pd(II)",
            "-0.42 eV",
        ):
            assert token in rendered
        for txt in ax.texts:
            if txt.get_text().strip():
                assert mcolors.to_hex(txt.get_color()).lower() == ink_hex
                bp = txt.get_bbox_patch()
                assert bp is not None
                assert _is_unsketched(bp)
    finally:
        plt.close(fig)

    with pytest.raises(exceptions.StructureError):
        reactions.plot_catalytic_cycle(["OnlyOne"])
    with pytest.raises(exceptions.StructureError):
        reactions.plot_catalytic_cycle(["A", "B"], radius=-1.0)
    with pytest.raises(exceptions.StructureError):
        reactions.plot_catalytic_cycle(
            ["A", "B"], transfers=[{"step": 5, "in": "X"}]
        )


def test_mo_diagram_three_column_fragments_and_spin_split() -> None:
    frag_a = elec_core.MolecularOrbitals(
        energies=np.array([-13.6, -5.2]),
        occupations=np.array([1.0, 0.0]),
        labels=["1s_A", "2s_A"],
    )
    frag_b = elec_core.MolecularOrbitals(
        energies=np.array([-13.6, -4.8]),
        occupations=np.array([1.0, 0.0]),
        labels=["1s_B", "2s_B"],
    )
    complex_ab = elec_core.MolecularOrbitals(
        energies=np.array([-16.4, -10.2, -7.0, -2.5]),
        occupations=np.array([2.0, 0.0, 0.0, 0.0]),
        labels=["sigma", "sigma*", "2sigma", "2sigma*"],
    )
    sw = theme.stroke_weights("classic")
    ax_fmo = elec_plots.plot_mo_diagram(
        complex_ab,
        window=(-18.5, 0.5),
        left_fragment=frag_a,
        right_fragment=frag_b,
        fragment_labels=("H (A)", "H2 (AB)", "H (B)"),
        correlations="auto",
        preset="classic",
        title="Fragment Orbital Interaction",
    )
    try:
        xtick_lbls = [t.get_text() for t in ax_fmo.get_xticklabels()]
        assert xtick_lbls == ["H (A)", "H2 (AB)", "H (B)"]
        corr_lines = [
            ln
            for ln in ax_fmo.lines
            if ln.get_linestyle() == "--"
            and round(float(ln.get_linewidth()), 2) == sw.guide
        ]
        assert len(corr_lines) >= 4
        assert all(_is_unsketched(ln) for ln in corr_lines)
        all_txt = " | ".join(t.get_text() for t in ax_fmo.texts)
        assert "HOMO" in all_txt
        assert "LUMO" in all_txt
        assert "Gap" in all_txt
    finally:
        plt.close(ax_fmo.figure)

    # Explicit correlation tuple list.
    ax_exp = elec_plots.plot_mo_diagram(
        complex_ab,
        window=(-18.5, 0.5),
        left_fragment=frag_a,
        right_fragment=frag_b,
        correlations=[("left", 0, 0), ("right", 0, 1)],
    )
    try:
        exp_lines = [
            ln for ln in ax_exp.lines if ln.get_linestyle() == "--"
        ]
        assert len(exp_lines) == 2
    finally:
        plt.close(ax_exp.figure)

    # Unrestricted spin-polarized alpha/beta MO ladder.
    spin_mo = elec_core.MolecularOrbitals(
        energies=np.array([-14.2, -11.0, -4.5, -13.4, -9.6, -3.2]),
        occupations=np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
        spin=["alpha", "alpha", "alpha", "beta", "beta", "beta"],
    )
    ax_sp = elec_plots.plot_mo_diagram(
        spin_mo,
        window=(-16.5, 0.5),
        split_spin="auto",
        preset="dark_chalk",
        title="Unrestricted Radical MO",
    )
    try:
        sp_txt = " | ".join(t.get_text() for t in ax_sp.texts)
        assert r"$\alpha$" in sp_txt
        assert r"$\beta$" in sp_txt
        assert "α HOMO" in sp_txt
        assert "β HOMO" in sp_txt
        assert "Gap" in sp_txt
    finally:
        plt.close(ax_sp.figure)

    with pytest.raises(exceptions.StructureError):
        elec_plots.plot_mo_diagram(
            complex_ab,
            left_fragment=frag_a,
            correlations=[("right", 0, 0)],
        )
    with pytest.raises(exceptions.StructureError):
        elec_plots.plot_mo_diagram(complex_ab, split_spin="invalid_mode")


def test_phonon_bands_dos_auto_gaussian_and_soft_modes() -> None:
    q_dist = np.linspace(0.0, 3.0, 90)
    freqs = np.column_stack(
        [
            -1.2 * np.sin(np.pi * q_dist / 3.0),
            3.5 * np.abs(np.sin(0.5 * np.pi * q_dist)),
            7.2 + 1.1 * np.cos(np.pi * q_dist / 1.5),
        ]
    )
    pbs = elec_core.PhononBandStructure(
        q_distances=q_dist,
        frequencies=freqs,
        q_labels=["G", "X", "M", "G"],
        q_ticks=[0.0, 1.0, 2.0, 3.0],
    )
    fig, (ax_b, ax_d) = elec_plots.plot_phonon_bands_dos(
        pbs,
        sigma=0.22,
        freq_range=(-2.5, 9.8),
        preset="classic",
        title="Soft-Mode Phonon Dispersion + PhDOS",
    )
    try:
        assert ax_b.get_ylim() == pytest.approx((-2.5, 9.8))
        assert ax_d.get_ylim() == pytest.approx((-2.5, 9.8))
        # PhDOS integral equals number of phonon branches (3 modes).
        phdos_line = ax_d.lines[0]
        g_vals = np.asarray(phdos_line.get_xdata(), dtype=np.float64)
        f_grid = np.asarray(phdos_line.get_ydata(), dtype=np.float64)
        integral = float(np.trapezoid(g_vals, f_grid))
        assert integral == pytest.approx(3.0, rel=1e-2)

        # High-symmetry dividers and omega=0 guides are un-sketched straight.
        straight_b = [ln for ln in ax_b.lines if _is_unsketched(ln)]
        assert len(straight_b) >= 5
        straight_d = [ln for ln in ax_d.lines if _is_unsketched(ln)]
        assert len(straight_d) >= 1
    finally:
        plt.close(fig)

    # Sample file + cm^-1 unit + explicit PhDOS arrays.
    si_pbs = loader.load("si_phonon_bands.yaml")
    assert isinstance(si_pbs, elec_core.PhononBandStructure)
    f_cm = np.linspace(0.0, 560.0, 160)
    g_cm = np.exp(-0.5 * ((f_cm - 510.0) / 18.0) ** 2)
    fig_cm, (ax_b2, ax_d2) = elec_plots.plot_phonon_bands_dos(
        si_pbs,
        dos_frequencies=f_cm,
        dos_values=g_cm,
        unit="cm^-1",
        freq_range=(0.0, 560.0),
    )
    try:
        assert "cm" in ax_b2.get_ylabel()
        assert "cm" in ax_d2.get_xlabel()
    finally:
        plt.close(fig_cm)


def test_plot_rietveld_two_panel_refinement_and_residuals() -> None:
    tt = np.linspace(20.0, 75.0, 320)
    peaks_a = [25.3, 37.8, 48.0, 55.1]
    peaks_r = [27.4, 36.1, 54.3, 69.0]
    y_calc = np.full_like(tt, 45.0)
    for pos, amp in zip(peaks_a, [920.0, 310.0, 410.0, 240.0], strict=True):
        y_calc += amp / (1.0 + ((tt - pos) / 0.28) ** 2)
    for pos, amp in zip(peaks_r, [380.0, 190.0, 260.0, 140.0], strict=True):
        y_calc += amp / (1.0 + ((tt - pos) / 0.30) ** 2)
    rng = np.random.default_rng(42)
    y_obs = y_calc + rng.normal(0.0, 12.0, size=tt.size)

    sw = theme.stroke_weights("classic")
    fig, (ax_top, ax_diff) = spec_plots.plot_rietveld(
        tt,
        y_obs,
        y_calc,
        bragg_ticks={"Anatase": peaks_a, "Rutile": peaks_r},
        r_wp=3.84,
        chi2=1.21,
        wavelength=1.5406,
        preset="classic",
        title="Two-Phase TiO2 Rietveld Refinement",
    )
    try:
        top_txt = " | ".join(t.get_text() for t in ax_top.texts)
        assert "R_wp = 3.84%" in top_txt
        assert "1.21" in top_txt
        assert "Anatase" in top_txt
        assert "Rutile" in top_txt
        calc_lines = [
            ln
            for ln in ax_top.lines
            if ln.get_label() == r"$I_{\mathrm{calc}}$"
        ]
        assert len(calc_lines) == 1
        assert float(calc_lines[0].get_linewidth()) == pytest.approx(
            sw.overlay
        )
        # Residual matches y_obs - y_calc and zero guide is un-sketched.
        straight_diff = [ln for ln in ax_diff.lines if _is_unsketched(ln)]
        assert len(straight_diff) >= 1
        res_curves = [ln for ln in ax_diff.lines if not _is_unsketched(ln)]
        assert len(res_curves) == 1
        assert np.allclose(res_curves[0].get_ydata(), y_obs - y_calc)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("transition", "exp_n"),
    [
        ("direct", 2.0),
        ("indirect", 0.5),
        ("direct_forbidden", 2.0 / 3.0),
        ("indirect_forbidden", 1.0 / 3.0),
    ],
)
def test_plot_tauc_analytical_band_gap_recovery(
    transition: str,
    exp_n: float,
) -> None:
    eg_true = 2.40
    hv = np.linspace(1.60, 3.60, 220)
    # Analytical Tauc absorption: (alpha * hv)^n = 16 * max(hv - Eg, 0).
    tauc_y = 16.0 * np.maximum(hv - eg_true, 0.0)
    absorption = (tauc_y ** (1.0 / exp_n)) / hv

    fit = spec_peaks.fit_tauc_onset(hv, absorption, transition=transition)
    assert fit.eg_ev == pytest.approx(eg_true, abs=1e-6)
    assert fit.eg_err_ev == pytest.approx(0.0, abs=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)

    fig, ax = spec_plots.plot_tauc(
        hv,
        absorption,
        transition=transition,
        preset="classic",
        title=f"Tauc ({transition})",
    )
    try:
        ann_texts = [t.get_text() for t in ax.texts]
        assert any("2.40 \u00b1 0.00 eV" in t for t in ann_texts)
        tan_lines = [
            ln for ln in ax.lines if ln.get_label() == "Linear Onset Fit"
        ]
        assert len(tan_lines) == 1
        assert _is_unsketched(tan_lines[0])
        assert float(tan_lines[0].get_xdata()[0]) == pytest.approx(
            eg_true, abs=1e-5
        )
        assert float(tan_lines[0].get_ydata()[0]) == pytest.approx(0.0)
    finally:
        plt.close(fig)


def test_plot_tauc_urbach_saturation_and_explicit_window() -> None:
    eg_true = 2.40
    hv = np.linspace(1.70, 3.80, 240)
    # Realistic optical edge: weak Urbach tail + linear Tauc + band saturation.
    linear_part = 14.0 * np.maximum(hv - eg_true, 0.0)
    sat_damp = 1.0 / (1.0 + 0.45 * np.maximum(hv - 2.95, 0.0) ** 2)
    urbach = 0.06 * np.exp(-np.abs(hv - eg_true) / 0.08)
    y_tauc = linear_part * sat_damp + urbach * (hv < eg_true)
    alpha = np.sqrt(np.maximum(y_tauc, 0.0)) / hv

    fig, ax = spec_plots.plot_tauc(
        hv,
        alpha,
        transition="direct",
        fit_window=(2.45, 2.88),
        preset="dark_chalk",
    )
    try:
        assert any("2.40 \u00b1" in t.get_text() for t in ax.texts)
    finally:
        plt.close(fig)

    with pytest.raises(exceptions.StructureError):
        spec_plots.plot_tauc(hv, alpha, transition="bogus_mode")


def _build_m7_audit_figures(preset: str) -> dict[str, mfigure.Figure]:
    """Builds all 6 Milestone 7 plot figures under ``preset`` for auditing."""
    figs: dict[str, mfigure.Figure] = {}

    figs["multi_reaction"] = reactions.plot_reaction_profile(
        [0.0, 1.18, -0.42],
        ["R", "TS", "P"],
        pathway_label="Uncatalyzed",
        additional_pathways=[
            {"energies": [0.0, 0.52, -0.42], "label": "Catalyzed"}
        ],
        preset=preset,
        title="Multi-Pathway Profile",
    ).figure

    figs["catalytic_cycle"], _ = reactions.plot_catalytic_cycle(
        [
            "Pd(0)L2",
            {"label": "LPd(Ar)(X)", "delta_g": -0.38},
            {"label": "LPd(Ar)(R)", "delta_g": -0.21},
            {"label": "Pd(0)L2(Ar-R)", "delta_g": -0.54},
        ],
        catalyst_center_label="Pd Cycle",
        transfers=[
            {"step": 0, "in": "Ar-X", "out": None},
            {"step": 1, "in": "R-M", "out": "M-X"},
            {"step": 3, "in": None, "out": "Ar-R"},
        ],
        preset=preset,
        title="Catalytic Cycle",
    )

    frag_l = elec_core.MolecularOrbitals(
        energies=np.array([-13.0, -6.5]),
        occupations=np.array([2.0, 0.0]),
    )
    frag_r = elec_core.MolecularOrbitals(
        energies=np.array([-12.4, -5.8]),
        occupations=np.array([2.0, 0.0]),
    )
    comp_m = elec_core.MolecularOrbitals(
        energies=np.array([-15.2, -10.1, -8.0, -3.4]),
        occupations=np.array([2.0, 2.0, 0.0, 0.0]),
    )
    figs["mo_fragments"] = elec_plots.plot_mo_diagram(
        comp_m,
        window=(-17.5, -1.0),
        left_fragment=frag_l,
        right_fragment=frag_r,
        correlations="auto",
        preset=preset,
        title="3-Column MO Diagram",
    ).figure

    figs["phonon_bands_dos"], _ = elec_plots.plot_phonon_bands_dos(
        "si_phonon_bands.yaml",
        sigma=0.25,
        preset=preset,
        title="Si Phonon Dispersion & PhDOS",
    )

    tt = np.linspace(22.0, 72.0, 220)
    y_c = 40.0 + 750.0 / (1.0 + ((tt - 28.44) / 0.30) ** 2) + 420.0 / (
        1.0 + ((tt - 47.30) / 0.32) ** 2
    )
    y_o = y_c + 8.0 * np.sin(0.6 * tt)
    figs["rietveld"], _ = spec_plots.plot_rietveld(
        tt,
        y_o,
        y_c,
        bragg_ticks={"Si": [28.44, 47.30, 56.12]},
        r_wp=2.95,
        chi2=1.14,
        preset=preset,
        title="Si Rietveld Fit",
    )

    hv = np.linspace(1.6, 3.5, 180)
    al = np.sqrt(15.0 * np.maximum(hv - 2.40, 0.0)) / hv
    figs["tauc"], _ = spec_plots.plot_tauc(
        hv, al, transition="direct", preset=preset, title="Direct Tauc Plot"
    )
    return figs


@pytest.mark.parametrize("preset", ["classic", "dark_chalk", "blueprint"])
def test_m7_chem_elec_rxn_layout_audit_across_themes(preset: str) -> None:
    figures = _build_m7_audit_figures(preset)
    try:
        for name, fig in figures.items():
            report = layout.audit_figure_layout(fig)
            assert not report.text_overlaps, (
                f"{name} [{preset}] overlaps: {report.text_overlaps}"
            )
            assert not report.clipped_texts, (
                f"{name} [{preset}] clipped: {report.clipped_texts}"
            )
            assert not report.low_contrast_texts, (
                f"{name} [{preset}] low contrast: {report.low_contrast_texts}"
            )
            assert report.border_leak_ratio <= 0.01, (
                f"{name} [{preset}] border leak: {report.border_leak_ratio}"
            )
            assert report.ink_ratio >= 0.005
            assert report.passed
    finally:
        for fig in figures.values():
            plt.close(fig)
