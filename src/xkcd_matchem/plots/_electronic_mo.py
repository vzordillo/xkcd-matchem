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
"""Molecular orbital energy-level, fragment interaction, and spin ladders."""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib import axes as maxes
import numpy as np

from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.style import theme


_ALPHA_TOKENS = frozenset({"up", "alpha", "a", "1", "+1", "↑"})
_BETA_TOKENS = frozenset({"down", "beta", "b", "-1", "↓"})


def group_degenerate_indices(
    energies: np.ndarray,
    indices: Sequence[int],
    degeneracy_tol: float,
) -> list[list[int]]:
    """Clusters visible orbital indices into degenerate multiplets."""
    groups: list[list[int]] = []
    for idx in sorted(indices, key=lambda k: float(energies[k])):
        if (
            groups
            and abs(float(energies[idx] - energies[groups[-1][0]]))
            <= degeneracy_tol
        ):
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
    return groups


def draw_mo_group(
    ax: maxes.Axes,
    mo: electronic.MolecularOrbitals,
    grp: list[int],
    homo_idx: int | None,
    lumo_idx: int | None,
    colors: tuple[str, str, str],
    arrow_half: float = 0.45,
) -> None:
    """Draws one degenerate energy multiplet on the classic 1-column ladder."""
    occ_col, vir_col, ink_col = colors
    n_deg = len(grp)
    span = 0.55 if n_deg == 1 else 0.78
    xs = np.linspace(-span * 0.5, span * 0.5, n_deg + 1)
    for pos_k, idx in enumerate(grp):
        energy = float(mo.energies[idx])
        occ = float(mo.occupations[idx])
        x0 = float(xs[pos_k]) + 0.04
        x1 = float(xs[pos_k + 1]) - 0.04
        col = occ_col if occ > 0.5 else vir_col
        ax.plot([x0, x1], [energy, energy], color=col, lw=2.5)
        cx = 0.5 * (x0 + x1)
        if occ > 0.5:
            ax.annotate(
                "",
                xy=(cx - 0.03, energy + arrow_half),
                xytext=(cx - 0.03, energy - arrow_half),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.15},
            )
        if occ > 1.5:
            ax.annotate(
                "",
                xy=(cx + 0.03, energy - arrow_half),
                xytext=(cx + 0.03, energy + arrow_half),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.15},
            )
    if homo_idx is not None and homo_idx in grp:
        e_h = float(mo.energies[homo_idx])
        ax.text(
            0.46,
            e_h,
            f"HOMO ({e_h:.2f} eV)",
            va="center",
            fontsize=9.2,
            color=ink_col,
        )
    elif lumo_idx is not None and lumo_idx in grp:
        e_l = float(mo.energies[lumo_idx])
        ax.text(
            0.46,
            e_l,
            f"LUMO ({e_l:.2f} eV)",
            va="center",
            fontsize=9.2,
            color=ink_col,
        )


def _classify_spin_channels(
    mo: electronic.MolecularOrbitals,
) -> tuple[list[int], list[int]]:
    """Partitions orbital indices into ``(alpha_indices, beta_indices)``."""
    if len(mo.spin) != len(mo.energies):
        return [], []
    alpha_idx: list[int] = []
    beta_idx: list[int] = []
    for idx, raw_sp in enumerate(mo.spin):
        tok = str(raw_sp).strip().lower()
        if tok in _ALPHA_TOKENS:
            alpha_idx.append(idx)
        elif tok in _BETA_TOKENS:
            beta_idx.append(idx)
    return alpha_idx, beta_idx


def resolve_spin_split(
    mo: electronic.MolecularOrbitals,
    split_spin: bool | str,
) -> bool:
    """Determines whether ``mo`` should render separate alpha/beta ladders."""
    if isinstance(split_spin, bool):
        return split_spin
    key = str(split_spin).strip().lower()
    if key == "auto":
        a_idx, b_idx = _classify_spin_channels(mo)
        return bool(a_idx and b_idx)
    if key in ("true", "yes", "1"):
        return True
    if key in ("false", "no", "0", "off"):
        return False
    raise exceptions.StructureError(
        f"Unsupported split_spin value {split_spin!r}; use True, False, or "
        "'auto'."
    )


def _subset_frontier(
    mo: electronic.MolecularOrbitals,
    subset: Sequence[int],
    occ_override: np.ndarray | None = None,
) -> tuple[int | None, int | None, float | None]:
    """Finds ``(homo_idx, lumo_idx, gap_ev)`` within an orbital subset."""
    occs = mo.occupations if occ_override is None else occ_override
    occ_cands = [i for i in subset if float(occs[i]) > 0.5]
    vir_cands = [i for i in subset if float(occs[i]) <= 0.5]
    hi = (
        max(occ_cands, key=lambda k: float(mo.energies[k]))
        if occ_cands
        else None
    )
    lo = (
        min(vir_cands, key=lambda k: float(mo.energies[k]))
        if vir_cands
        else None
    )
    gap = (
        float(mo.energies[lo] - mo.energies[hi])
        if (hi is not None and lo is not None)
        else None
    )
    return hi, lo, gap


def _draw_positioned_ladder(
    ax: maxes.Axes,
    mo: electronic.MolecularOrbitals,
    subset: Sequence[int],
    window: tuple[float, float],
    degeneracy_tol: float,
    geom: tuple[float, float, float],
    spin_mode: str,
    colors: tuple[str, str],
    occ_override: np.ndarray | None = None,
) -> dict[int, tuple[float, float]]:
    """Draws rungs centered at ``geom[0]`` and returns ``{idx: (x0, x1)}``."""
    occs = mo.occupations if occ_override is None else occ_override
    arrow_half = 0.033 * max(float(window[1] - window[0]), 1.0)
    vis = [
        i
        for i in subset
        if window[0] <= float(mo.energies[i]) <= window[1]
    ]
    bounds: dict[int, tuple[float, float]] = {}

    for grp in group_degenerate_indices(mo.energies, vis, degeneracy_tol):
        span = geom[1] if len(grp) == 1 else geom[2]
        xs = np.linspace(
            geom[0] - 0.5 * span, geom[0] + 0.5 * span, len(grp) + 1
        )
        g_ext = (float(xs[0]) + 0.03, float(xs[-1]) - 0.03)
        for pos_k, idx in enumerate(grp):
            energy, occ = float(mo.energies[idx]), float(occs[idx])
            col = colors[0] if occ > 0.5 else colors[1]
            ax.plot(
                [float(xs[pos_k]) + 0.03, float(xs[pos_k + 1]) - 0.03],
                [energy, energy],
                color=col,
                lw=2.3,
                zorder=3.2,
            )
            bounds[idx] = g_ext
            cx = 0.5 * float(xs[pos_k] + xs[pos_k + 1])
            ap = {"arrowstyle": "->", "color": col, "lw": 1.1}
            if spin_mode == "alpha" and occ > 0.5:
                ax.annotate(
                    "", xy=(cx, energy + arrow_half),
                    xytext=(cx, energy - arrow_half), arrowprops=ap,
                )
            elif spin_mode == "beta" and occ > 0.5:
                ax.annotate(
                    "", xy=(cx, energy - arrow_half),
                    xytext=(cx, energy + arrow_half), arrowprops=ap,
                )
            elif spin_mode == "paired":
                if occ > 0.5:
                    ax.annotate(
                        "", xy=(cx - 0.025, energy + arrow_half),
                        xytext=(cx - 0.025, energy - arrow_half),
                        arrowprops=ap,
                    )
                if occ > 1.5:
                    ax.annotate(
                        "", xy=(cx + 0.025, energy - arrow_half),
                        xytext=(cx + 0.025, energy + arrow_half),
                        arrowprops=ap,
                    )
    return bounds


def _render_column(
    ax: maxes.Axes,
    mo: electronic.MolecularOrbitals,
    x_center: float,
    col_width: float,
    window: tuple[float, float],
    degeneracy_tol: float,
    should_split: bool,
    colors: tuple[str, str, str, str],
) -> dict[int, tuple[float, float]]:
    """Renders a single or spin-split column and returns orbital x-extents."""
    occ_col, vir_col, ink_col, bg_col = colors
    n_orb = len(mo.energies)
    if not should_split:
        return _draw_positioned_ladder(
            ax,
            mo,
            range(n_orb),
            window,
            degeneracy_tol,
            (x_center, 0.72 * col_width, 0.96 * col_width),
            "paired",
            (occ_col, vir_col),
        )

    a_idx, b_idx = _classify_spin_channels(mo)
    a_occ: np.ndarray | None = None
    b_occ: np.ndarray | None = None
    if not (a_idx and b_idx):
        a_idx = list(range(n_orb))
        b_idx = list(range(n_orb))
        a_occ = np.clip(mo.occupations, 0.0, 1.0)
        b_occ = np.clip(mo.occupations - 1.0, 0.0, 1.0)

    dx, sub_s, sub_m = 0.28 * col_width, 0.36 * col_width, 0.48 * col_width
    bounds_a = _draw_positioned_ladder(
        ax, mo, a_idx, window, degeneracy_tol, (x_center - dx, sub_s, sub_m),
        "alpha", (occ_col, vir_col), occ_override=a_occ,
    )
    bounds_b = _draw_positioned_ladder(
        ax, mo, b_idx, window, degeneracy_tol, (x_center + dx, sub_s, sub_m),
        "beta", (occ_col, vir_col), occ_override=b_occ,
    )
    y_hdr = window[1] - 0.045 * max(float(window[1] - window[0]), 1.0)
    for x_h, lbl_h in (
        (x_center - dx, r"$\alpha$ ($\uparrow$)"),
        (x_center + dx, r"$\beta$ ($\downarrow$)"),
    ):
        theme.place_halo_text(
            ax, x_h, y_hdr, lbl_h, color=ink_col, bg_color=bg_col,
            fontsize=8.3, pad=0.07,
        )
    merged: dict[int, tuple[float, float]] = {}
    for idx in range(n_orb):
        xs_cand: list[float] = []
        if idx in bounds_a:
            xs_cand.extend(bounds_a[idx])
        if idx in bounds_b:
            xs_cand.extend(bounds_b[idx])
        if xs_cand:
            merged[idx] = (min(xs_cand), max(xs_cand))
    return merged


def _infer_auto_correlations(
    mo_mid: electronic.MolecularOrbitals,
    left_frag: electronic.MolecularOrbitals | None,
    right_frag: electronic.MolecularOrbitals | None,
    window: tuple[float, float],
    degeneracy_tol: float,
) -> list[tuple[str, int, int]]:
    """Infers bonding/antibonding energy-window orbital correlation pairs."""
    mid_vis = [
        i
        for i in range(len(mo_mid.energies))
        if window[0] <= float(mo_mid.energies[i]) <= window[1]
    ]
    if not mid_vis:
        return []
    mid_groups = group_degenerate_indices(
        mo_mid.energies, mid_vis, degeneracy_tol
    )
    mid_reps = [grp[0] for grp in mid_groups]
    max_de = max(6.0, 0.48 * float(window[1] - window[0]))
    pairs: list[tuple[str, int, int]] = []

    for side, frag in (("left", left_frag), ("right", right_frag)):
        if frag is None:
            continue
        f_vis = [
            i
            for i in range(len(frag.energies))
            if window[0] <= float(frag.energies[i]) <= window[1]
        ]
        f_groups = group_degenerate_indices(
            frag.energies, f_vis, degeneracy_tol
        )
        for grp in f_groups:
            f_idx = grp[0]
            ef = float(frag.energies[f_idx])
            lows = [
                j
                for j in mid_reps
                if float(mo_mid.energies[j]) <= ef + 0.15
                and abs(float(mo_mid.energies[j]) - ef) <= max_de
            ]
            highs = [
                j
                for j in mid_reps
                if float(mo_mid.energies[j]) >= ef - 0.15
                and abs(float(mo_mid.energies[j]) - ef) <= max_de
            ]
            chosen: list[int] = []
            if lows:
                chosen.append(
                    min((abs(float(mo_mid.energies[j]) - ef), j) for j in lows)[
                        1
                    ]
                )
            if highs:
                c_hi = min(
                    (abs(float(mo_mid.energies[j]) - ef), j) for j in highs
                )[1]
                if c_hi not in chosen:
                    chosen.append(c_hi)
            for c_idx in chosen:
                pairs.append((side, f_idx, c_idx))
    return pairs


def _resolve_correlations(
    mo_mid: electronic.MolecularOrbitals,
    left_frag: electronic.MolecularOrbitals | None,
    right_frag: electronic.MolecularOrbitals | None,
    correlations: Sequence[tuple[str, int, int]] | str | None,
    window: tuple[float, float],
    degeneracy_tol: float,
) -> list[tuple[str, int, int]]:
    """Validates explicit correlation tuples or runs automatic inference."""
    if correlations is None:
        return _infer_auto_correlations(
            mo_mid, left_frag, right_frag, window, degeneracy_tol
        )
    if isinstance(correlations, str):
        key = correlations.strip().lower()
        if key == "auto":
            return _infer_auto_correlations(
                mo_mid, left_frag, right_frag, window, degeneracy_tol
            )
        if key in ("none", "off", "false"):
            return []
        raise exceptions.StructureError(
            f"Unsupported correlations mode {correlations!r}; use 'auto', "
            "None, or a sequence of (side, frag_idx, complex_idx) tuples."
        )
    validated: list[tuple[str, int, int]] = []
    n_mid = len(mo_mid.energies)
    for item in correlations:
        if len(item) != 3:
            raise exceptions.StructureError(
                f"Correlation entry {item!r} must be (side, frag_i, comp_j)."
            )
        raw_side, f_i, c_j = str(item[0]).strip().lower(), int(item[1]), int(
            item[2]
        )
        side = (
            "left"
            if raw_side in ("left", "a", "fragment_a")
            else "right"
            if raw_side in ("right", "b", "fragment_b")
            else ""
        )
        frag_obj = left_frag if side == "left" else right_frag
        if not side or frag_obj is None:
            raise exceptions.StructureError(
                f"Correlation side {item[0]!r} has no corresponding fragment."
            )
        if not (0 <= f_i < len(frag_obj.energies) and 0 <= c_j < n_mid):
            raise exceptions.StructureError(
                f"Correlation indices ({f_i}, {c_j}) out of orbital range."
            )
        validated.append((side, f_i, c_j))
    return validated


def _annotate_frontier_ink(
    ax: maxes.Axes,
    mo: electronic.MolecularOrbitals,
    x_anchor: float,
    x_gap: float,
    ha: str,
    ink_col: str,
    bg_col: str,
    sw: theme.StrokeHierarchy,
    *,
    subset: Sequence[int] | None = None,
    prefix: str = "",
) -> None:
    """Places ink-first HOMO, LUMO, and Gap annotations with paper halos."""
    idxs = list(range(len(mo.energies))) if subset is None else list(subset)
    hi, lo, gap = _subset_frontier(mo, idxs)
    tag = f"{prefix} " if prefix else ""
    if hi is not None:
        e_h = float(mo.energies[hi])
        theme.place_halo_text(
            ax, x_anchor, e_h, f"{tag}HOMO ({e_h:.2f} eV)", color=ink_col,
            bg_color=bg_col, fontsize=8.5, ha=ha, pad=0.08, zorder=6.3,
        )
    if lo is not None:
        e_l = float(mo.energies[lo])
        theme.place_halo_text(
            ax, x_anchor, e_l, f"{tag}LUMO ({e_l:.2f} eV)", color=ink_col,
            bg_color=bg_col, fontsize=8.5, ha=ha, pad=0.08, zorder=6.3,
        )
    if gap is not None and hi is not None and lo is not None:
        e_h, e_l = float(mo.energies[hi]), float(mo.energies[lo])
        ax.annotate(
            "", xy=(x_gap, e_l), xytext=(x_gap, e_h),
            arrowprops={"arrowstyle": "<->", "color": ink_col, "lw": sw.leader},
        )
        theme.place_halo_text(
            ax, x_gap, 0.5 * (e_h + e_l), f"{tag}Gap\n{gap:.2f} eV",
            color=ink_col, bg_color=bg_col, fontsize=8.5, pad=0.10, alpha=0.92,
            zorder=6.5,
        )


def render_extended_mo_axes(
    ax: maxes.Axes,
    mo: electronic.MolecularOrbitals,
    window: tuple[float, float],
    degeneracy_tol: float,
    left_fragment: electronic.MolecularOrbitals | None,
    right_fragment: electronic.MolecularOrbitals | None,
    fragment_labels: tuple[str, str, str],
    correlations: Sequence[tuple[str, int, int]] | str | None,
    split_spin: bool | str,
    colors: tuple[str, str, str, str, str],
    sw: theme.StrokeHierarchy,
) -> None:
    """Renders spin-split 1-column or 3-column fragment MO interaction axes."""
    cols_4 = colors[:4]
    if left_fragment is None and right_fragment is None:
        _render_column(ax, mo, 0.0, 1.85, window, degeneracy_tol, True, cols_4)
        div = ax.axvline(
            0.0, color=colors[4], linestyle=":", lw=sw.guide, alpha=0.55
        )
        div.set_sketch_params(0.0, 0.0, 0.0)
        a_idx, b_idx = _classify_spin_channels(mo)
        if a_idx and b_idx:
            _annotate_frontier_ink(
                ax, mo, -0.96, -0.14, "right", colors[2], colors[3], sw,
                subset=a_idx, prefix="α",
            )
            _annotate_frontier_ink(
                ax, mo, 0.96, 0.14, "left", colors[2], colors[3], sw,
                subset=b_idx, prefix="β",
            )
        else:
            _annotate_frontier_ink(
                ax, mo, 0.96, 0.0, "left", colors[2], colors[3], sw
            )
        ax.set_xlim(-2.05, 2.05)
        ax.set_xticks([-0.52, 0.52])
        ax.set_xticklabels([r"$\alpha$ Spin", r"$\beta$ Spin"])
        return

    mid_b = _render_column(
        ax, mo, 0.0, 0.86, window, degeneracy_tol,
        resolve_spin_split(mo, split_spin), cols_4,
    )
    left_b = (
        _render_column(
            ax, left_fragment, -2.35, 0.82, window, degeneracy_tol,
            resolve_spin_split(left_fragment, split_spin), cols_4,
        )
        if left_fragment is not None
        else {}
    )
    right_b = (
        _render_column(
            ax, right_fragment, 2.35, 0.82, window, degeneracy_tol,
            resolve_spin_split(right_fragment, split_spin), cols_4,
        )
        if right_fragment is not None
        else {}
    )
    for side, f_i, c_j in _resolve_correlations(
        mo, left_fragment, right_fragment, correlations, window, degeneracy_tol
    ):
        if c_j not in mid_b:
            continue
        if side == "left" and left_fragment is not None and f_i in left_b:
            seg = (
                [left_b[f_i][1] + 0.04, mid_b[c_j][0] - 0.04],
                [float(left_fragment.energies[f_i]), float(mo.energies[c_j])],
            )
        elif side == "right" and right_fragment is not None and f_i in right_b:
            seg = (
                [right_b[f_i][0] - 0.04, mid_b[c_j][1] + 0.04],
                [float(right_fragment.energies[f_i]), float(mo.energies[c_j])],
            )
        else:
            continue
        c_ln = ax.plot(
            seg[0], seg[1], color=colors[4], linestyle="--", lw=sw.guide,
            alpha=0.82, zorder=1.8,
        )[0]
        c_ln.set_sketch_params(0.0, 0.0, 0.0)

    _annotate_frontier_ink(ax, mo, 0.56, 0.0, "left", colors[2], colors[3], sw)
    ax.set_xticks(
        ([-2.35] if left_fragment is not None else [])
        + [0.0]
        + ([2.35] if right_fragment is not None else [])
    )
    ax.set_xticklabels(
        ([fragment_labels[0]] if left_fragment is not None else [])
        + [fragment_labels[1]]
        + ([fragment_labels[2]] if right_fragment is not None else [])
    )
    ax.set_xlim(
        -3.15 if left_fragment is not None else -1.35,
        3.15 if right_fragment is not None else 1.85,
    )
