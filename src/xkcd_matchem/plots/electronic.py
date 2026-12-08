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
"""Electronic structure visualizations (bands, DOS, MOs, phonons, slices)."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import numpy as np

from xkcd_matchem.core import electronic as elec_core
from xkcd_matchem.core import exceptions
from xkcd_matchem.io import loader
from xkcd_matchem.plots import _electronic_bands_dos as elec_bd
from xkcd_matchem.plots import _electronic_cohp_phonons as elec_cp
from xkcd_matchem.plots import _electronic_iso as elec_iso
from xkcd_matchem.plots import _electronic_mo as elec_mo
from xkcd_matchem.plots import _materials_ternary as mat_tern
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


__all__ = [
    "plot_bands",
    "plot_bands_dos",
    "plot_cohp",
    "plot_dos",
    "plot_isosurface",
    "plot_mo_diagram",
    "plot_phonon_bands",
    "plot_phonon_bands_dos",
    "plot_volumetric_slice",
]

# Public plotting API re-exports from private sibling modules.
plot_bands = elec_bd.plot_bands
plot_bands_dos = elec_bd.plot_bands_dos
plot_cohp = elec_cp.plot_cohp
plot_dos = elec_bd.plot_dos
plot_isosurface = elec_iso.plot_isosurface
plot_phonon_bands = elec_cp.plot_phonon_bands
plot_volumetric_slice = elec_iso.plot_volumetric_slice

# Backwards-compatible internal symbol re-exports.
_split_kpath_breaks = elec_bd.split_kpath_breaks
_format_k_labels = elec_bd.format_k_labels
_resolve_fatband_weights = elec_bd.resolve_fatband_weights
_draw_band_curves = elec_bd.draw_band_curves
_dos_window_limits = elec_bd.dos_window_limits
_draw_dos_curves = elec_bd.draw_dos_curves
_configure_dos_axes = elec_bd.configure_dos_axes

_draw_mo_group = elec_mo.draw_mo_group
_draw_cohp_series = elec_cp.draw_cohp_series
_configure_cohp_axes = elec_cp.configure_cohp_axes
_resolve_cohp_inputs = elec_cp.resolve_cohp_inputs

_draw_slice_atoms = elec_iso.draw_slice_atoms
_coerce_volumetric_grid = elec_iso.coerce_volumetric_grid
_expand_isosurface_limits = elec_iso.expand_isosurface_limits
_extract_isosurface_meshes = elec_iso.extract_isosurface_meshes
_draw_iso_art_batches = elec_iso.draw_iso_art_batches


def _mo_theme_bundle(
    palette: str | Sequence[str],
    preset: str | theme.ThemePreset,
) -> tuple[tuple[str, str, str, str, str], theme.StrokeHierarchy]:
    """Resolves theme-adapted MO colors and stroke weights."""
    series = palettes.get_palette(palette)
    p_obj = theme.get_preset(preset)
    ink_col, bg_col = p_obj.ink_color, p_obj.axes_facecolor
    occ_col = mat_tern.theme_series_color(
        series[5 % len(series)], bg_col, ink_col
    )
    vir_col = mat_tern.theme_series_color(
        series[6 % len(series)], bg_col, ink_col
    )
    return (
        (occ_col, vir_col, ink_col, bg_col, mat_tern.theme_muted_guide(bg_col)),
        theme.stroke_weights(preset),
    )


def plot_mo_diagram(
    mo: elec_core.MolecularOrbitals,
    ax: maxes.Axes | None = None,
    window: tuple[float, float] = (-20.0, 6.0),
    degeneracy_tol: float = 0.08,
    palette: str | Sequence[str] = "okabe_ito",
    preset: str | theme.ThemePreset = "classic",
    title: str | None = None,
    *,
    left_fragment: elec_core.MolecularOrbitals | None = None,
    right_fragment: elec_core.MolecularOrbitals | None = None,
    fragment_labels: tuple[str, str, str] = (
        "Fragment A",
        "Complex AB",
        "Fragment B",
    ),
    correlations: Sequence[tuple[str, int, int]] | str | None = None,
    split_spin: bool | str = "auto",
) -> maxes.Axes:
    r"""Draws 1-column, spin-split, or 3-column fragment MO diagrams.

    Renders discrete Kohn-Sham or Hartree-Fock orbital eigenvalues
    :math:`\varepsilon_i` (in eV) grouped into degenerate multiplets within
    ``degeneracy_tol``, highlighting the frontier HOMO-LUMO gap
    :math:`\Delta E_{\mathrm{HL}} = \varepsilon_{\mathrm{LUMO}} -
    \varepsilon_{\mathrm{HOMO}}`. When ``left_fragment`` and/or
    ``right_fragment`` are supplied, constructs a 3-column Perturbational /
    Fragment Molecular Orbital (FMO) interaction diagram connecting fragment
    levels to bonding and antibonding complex orbitals via straight dashed
    ``sw.guide`` correlation lines (Hoffmann, *Acc. Chem. Res.* **4**, 1-9
    (1971); Albright, Burdett & Whangbo, *Orbital Interactions in Chemistry*,
    2nd ed., Wiley (2013)). When ``orbitals.spin`` resolves unrestricted
    :math:`\alpha` (``"up"``/``"alpha"``) and :math:`\beta`
    (``"down"``/``"beta"``) channels (or ``split_spin=True``), renders distinct
    :math:`\alpha` (:math:`\uparrow`) and :math:`\beta` (:math:`\downarrow`)
    sub-ladders.

    Assumptions & Validity:
      Orbital energies in all fragment and complex ``MolecularOrbitals`` must
      share a common vacuum or internal energy zero in eV. Note that
      single-particle Kohn-Sham/HF HOMO-LUMO gaps neglect excitonic and
      self-energy corrections.

    Args:
      mo: Primary (or central complex) ``MolecularOrbitals`` dataset.
      ax: Optional target Matplotlib ``Axes``.
      window: Vertical ``(emin, emax)`` display range in eV.
      degeneracy_tol: Energy tolerance in eV for horizontal multiplet grouping.
      palette: Series palette name or color sequence.
      preset: Visual theme preset name or ``ThemePreset``.
      title: Optional diagram heading.
      left_fragment: Optional left-column ``MolecularOrbitals`` (Fragment A).
      right_fragment: Optional right-column ``MolecularOrbitals`` (Fragment B).
      fragment_labels: ``(left, center, right)`` x-axis column labels.
      correlations: Optional ``"auto"``, ``None``, or explicit sequence of
        ``("left" | "right", frag_idx, complex_idx)`` correlation tuples.
      split_spin: ``"auto"`` (split when ``spin`` has both up/down channels),
        ``True``, or ``False``.

    Returns:
      Styled Matplotlib ``Axes`` containing the MO diagram.
    """
    colors, sw = _mo_theme_bundle(palette, preset)
    has_frags = left_fragment is not None or right_fragment is not None

    if not has_frags and not elec_mo.resolve_spin_split(mo, split_spin):
        arrow_half = 0.036 * max(float(window[1] - window[0]), 1.0)
        with theme.xkcd_style(preset=preset):
            if ax is None:
                _, ax = plt.subplots(figsize=(4.4, 5.2))
            else:
                theme.style_existing_axes(ax, preset=preset)
            mask = (mo.energies >= window[0]) & (mo.energies <= window[1])
            homo_idx, lumo_idx = mo.homo_index, mo.lumo_index
            for grp in elec_mo.group_degenerate_indices(
                mo.energies, list(np.where(mask)[0]), degeneracy_tol
            ):
                elec_mo.draw_mo_group(
                    ax, mo, grp, homo_idx, lumo_idx, colors[:3], arrow_half
                )
            gap = mo.homo_lumo_gap()
            if (
                gap is not None
                and homo_idx is not None
                and lumo_idx is not None
            ):
                e_h = float(mo.energies[homo_idx])
                e_l = float(mo.energies[lumo_idx])
                ax.annotate(
                    "",
                    xy=(-0.48, e_l),
                    xytext=(-0.48, e_h),
                    arrowprops={
                        "arrowstyle": "<->",
                        "color": colors[2],
                        "lw": sw.leader,
                    },
                )
                ax.text(
                    -0.52,
                    0.5 * (e_h + e_l),
                    f"Gap\n{gap:.2f} eV",
                    ha="right",
                    va="center",
                    fontsize=9.2,
                    color=colors[2],
                )
            z_ln = ax.axhline(
                0.0, color=colors[4], linestyle=":", lw=sw.guide
            )
            z_ln.set_sketch_params(0.0, 0.0, 0.0)
            ax.set_xlim(-0.92, 1.32)
            ax.set_ylim(window)
            ax.set_xticks([])
            ax.set_ylabel("Orbital Energy (eV)")
            theme.apply_xkcd_spines(ax, preset=preset)
            if title:
                ax.set_title(title, color=colors[2])
        return ax

    with theme.xkcd_style(preset=preset):
        if ax is None:
            _, ax = plt.subplots(
                figsize=(8.6, 5.6) if has_frags else (5.8, 5.4)
            )
        theme.style_existing_axes(ax, preset=preset)
        elec_mo.render_extended_mo_axes(
            ax,
            mo,
            window,
            degeneracy_tol,
            left_fragment,
            right_fragment,
            fragment_labels,
            correlations,
            split_spin,
            colors,
            sw,
        )
        z_line = ax.axhline(0.0, color=colors[4], linestyle=":", lw=sw.guide)
        z_line.set_sketch_params(0.0, 0.0, 0.0)
        ax.set_ylim(window)
        ax.set_ylabel("Orbital Energy (eV)")
        theme.apply_xkcd_spines(ax, preset=preset)
        if title:
            ax.set_title(title, color=colors[2])
        layout.avoid_text_overlaps(ax, clamp_to_axes=True)
    return ax


def _render_phonon_dos_panel(
    ax_d: maxes.Axes,
    f_grid: np.ndarray,
    g_vals: np.ndarray,
    freqs: np.ndarray,
    y_lims: tuple[float, float],
    unit: str,
    highlight_imaginary: bool,
    palette: str | Sequence[str],
    resolved_preset: str | theme.ThemePreset,
) -> None:
    """Draws the right-hand vertical PhDOS panel of plot_phonon_bands_dos."""
    series = palettes.get_palette(palette)
    p_obj = theme.get_preset(resolved_preset)
    ink_col, bg_col = p_obj.ink_color, p_obj.axes_facecolor
    sw = theme.stroke_weights(resolved_preset)
    mode_col = mat_tern.theme_series_color(
        series[5 % len(series)], bg_col, ink_col
    )
    fill_col = mat_tern.theme_series_color(
        series[2 % len(series)], bg_col, ink_col
    )
    imag_col = mat_tern.theme_series_color("#D55E00", bg_col, ink_col)

    theme.style_existing_axes(ax_d, preset=resolved_preset)
    ax_d.plot(g_vals, f_grid, color=mode_col, lw=sw.primary, label="PhDOS")
    patterns.shade_between(
        ax_d, f_grid, 0.0, g_vals, color=fill_col, shade=None, alpha=0.30,
        vertical=True,
    )
    if highlight_imaginary and bool(np.any(freqs < -1e-2)):
        im_mask = f_grid <= 0.0
        if bool(np.any(im_mask)):
            ax_d.plot(
                np.where(im_mask, g_vals, np.nan), f_grid, color=imag_col,
                lw=sw.frame, zorder=4.0,
            )
            patterns.shade_between(
                ax_d, f_grid[im_mask], 0.0, g_vals[im_mask], color=imag_col,
                shade=None, alpha=0.32, vertical=True,
            )
    z_ln = ax_d.axhline(
        0.0, color=mat_tern.theme_muted_guide(bg_col), linestyle="--",
        lw=sw.guide,
    )
    z_ln.set_sketch_params(0.0, 0.0, 0.0)
    vis = (f_grid >= min(y_lims)) & (f_grid <= max(y_lims))
    g_hi = (
        float(np.max(g_vals[vis])) if np.any(vis) else float(np.max(g_vals))
    )
    ax_d.set_xlim(0.0, max(g_hi, 1e-6) * 1.14)
    ax_d.set_ylim(y_lims)
    disp_u = (
        "$\\mathrm{cm}^{-1}$"
        if unit.strip().lower() in ("cm-1", "cm^-1")
        else unit
    )
    ax_d.set_xlabel(f"PhDOS (1/{disp_u})")
    ax_d.set_ylabel("")
    ax_d.tick_params(labelleft=False)
    theme.apply_xkcd_spines(ax_d, preset=resolved_preset)


def plot_phonon_bands_dos(
    bands: elec_core.PhononBandStructure | str | pathlib.Path,
    *,
    dos_frequencies: Sequence[float] | np.ndarray | None = None,
    dos_values: Sequence[float] | np.ndarray | None = None,
    sigma: float = 0.20,
    freq_range: tuple[float, float] | None = None,
    unit: str = "THz",
    highlight_imaginary: bool = True,
    palette: str | Sequence[str] = "okabe_ito",
    figsize: tuple[float, float] = (9.0, 5.2),
    preset: str | theme.ThemePreset | None = None,
    title: str | None = None,
) -> tuple[mfigure.Figure, tuple[maxes.Axes, maxes.Axes]]:
    r"""Plots coupled 2-panel phonon dispersion and phonon density of states.

    Pairs reciprocal-space phonon dispersion :math:`\omega_{\mathbf{q}\nu}`
    with a synchronized vertical Phonon Density of States (PhDOS) sharing the
    frequency axis (``"THz"``, ``"cm-1"``/``"cm^-1"``, or ``"meV"``). When
    ``dos_values`` is omitted, evaluates the Gaussian-broadened PhDOS directly
    from the branch frequencies (Maradudin et al., *Theory of Lattice Dynamics
    in the Harmonic Approximation*, 2nd ed., Academic Press (1971); Togo &
    Tanaka, *Scr. Mater.* **108**, 1-5 (2015)):

    .. math::

        g(\omega) = \frac{1}{N_{\mathbf{q}}} \sum_{\mathbf{q},\nu}
        \frac{1}{\sqrt{2\pi}\,\sigma}
        \exp\!\left(-\frac{(\omega - \omega_{\mathbf{q}\nu})^2}
        {2\sigma^2}\right),

    normalized to :math:`\int g(\omega)\,d\omega = 3 N_{\mathrm{atoms}}` modes
    per cell. Dynamic instabilities (imaginary branches stored by convention as
    :math:`\omega < 0`) are highlighted in vermilion across both panels.

    Assumptions & Validity:
      Assumes harmonic interatomic force constants. Auto-computed PhDOS from a
      1D high-symmetry :math:`\mathbf{q}`-path approximates full Brillouin-zone
      spectral weight; supply uniform-mesh ``dos_frequencies`` and
      ``dos_values`` for quantitative thermodynamic integration.

    Args:
      bands: ``PhononBandStructure`` or Phonopy ``band.yaml`` path/sample.
      dos_frequencies: Optional 1D frequency grid in ``unit``.
      dos_values: Optional precomputed 1D PhDOS array matching
        ``dos_frequencies``.
      sigma: Gaussian smearing standard deviation in ``unit`` (``> 0``).
      freq_range: Optional shared ``(f_min, f_max)`` frequency window.
      unit: Frequency unit (``"THz"``, ``"cm-1"``/``"cm^-1"``, or ``"meV"``).
      highlight_imaginary: Highlight soft/imaginary (:math:`\omega < 0`) modes.
      palette: Series palette name or hex sequence.
      figsize: Two-panel figure dimensions ``(width, height)`` in inches.
      preset: Optional theme preset name or ``ThemePreset``.
      title: Optional figure super-title.

    Returns:
      Tuple ``(fig, (ax_bands, ax_dos))``.
    """
    pbs = (
        bands
        if isinstance(bands, elec_core.PhononBandStructure)
        else loader.load(bands)
    )
    if not isinstance(pbs, elec_core.PhononBandStructure):
        raise exceptions.StructureError(
            f"Expected PhononBandStructure, got {type(pbs).__name__}."
        )
    resolved_preset: str | theme.ThemePreset = theme.get_preset(preset)
    freqs = pbs.frequencies_in(unit)
    f_grid, g_vals = elec_cp.resolve_phonon_dos_arrays(
        freqs, dos_frequencies, dos_values, sigma, freq_range
    )
    y_lims = (
        freq_range
        if freq_range is not None
        else (float(np.min(f_grid)), float(np.max(f_grid)))
    )
    ink_col = theme.get_preset(resolved_preset).ink_color

    with theme.xkcd_style(preset=resolved_preset):
        fig, (ax_b, ax_d) = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [2.2, 1.0], "wspace": 0.08},
            sharey=True,
        )
        fig.subplots_adjust(bottom=0.16, left=0.10)
        plot_phonon_bands(
            pbs,
            ax=ax_b,
            unit=unit,
            ylim=y_lims,
            highlight_imaginary=highlight_imaginary,
            palette=palette,
            preset=resolved_preset,
        )
        _render_phonon_dos_panel(
            ax_d,
            f_grid,
            g_vals,
            freqs,
            y_lims,
            unit,
            highlight_imaginary,
            palette,
            resolved_preset,
        )
        if title:
            fig.suptitle(title, y=0.98, color=ink_col)
    return fig, (ax_b, ax_d)


elec_mo.plot_mo_diagram = plot_mo_diagram  # type: ignore[attr-defined]
elec_cp.plot_phonon_bands_dos = (  # type: ignore[attr-defined]
    plot_phonon_bands_dos
)
