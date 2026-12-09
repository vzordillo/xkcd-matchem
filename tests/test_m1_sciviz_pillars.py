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
"""Milestone 1 regression tests for Six-Pillar 2D/3D renderers & dark themes."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import time

import matplotlib
from matplotlib import colors as mcolors
from matplotlib import patches
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.layout import canvas
from xkcd_matchem.layout import export
from xkcd_matchem.plots import _electronic_iso as elec_iso
from xkcd_matchem.plots import animations
from xkcd_matchem.plots import charts
from xkcd_matchem.plots import crystalfield
from xkcd_matchem.plots import reactions
from xkcd_matchem.plots import structure as struct_plots
from xkcd_matchem.plots import thermo
from xkcd_matchem.render import callouts
from xkcd_matchem.render import primitives
from xkcd_matchem.render import structure2d
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


def _is_unsketched(patch: patches.Patch | None) -> bool:
    """Returns True when a Matplotlib patch has zero or disabled sketch."""
    if patch is None:
        return False
    sk = patch.get_sketch_params()
    return sk is None or float(sk[0]) == 0.0


def test_primitives_wcag_delegation_triads_and_cell_guide() -> None:
    """Verifies primitives WCAG delegation, foreshortened triads, and guides."""
    matplotlib.use("Agg")
    expected_txt = theme.best_contrast_text("#F0E442")
    assert primitives.contrast_text_color("#F0E442") == expected_txt
    assert primitives.contrast_text_color("#181C24") == "#FFFFFF"
    assert primitives.is_dark_color("#181C24") is True
    assert primitives.is_dark_color("#FCFBF7") is False

    lifted = primitives.ensure_readable_text_color("#0072B2", "#163A5F")
    assert theme.wcag_contrast_ratio(lifted, "#163A5F") >= 4.5

    # Viewing straight along +x foreshortens the 'a' crystal axis to length ~0:
    # must draw a clean circular bullseye marker + all 3 labels without lines.
    cell = np.diag([5.0, 5.0, 5.0])
    cam_along_a = xm.Camera(azimuth=-90.0, elevation=0.0)
    with xm.xkcd_style("classic"):
        fig, ax = plt.subplots(figsize=(4.0, 4.0))
        ax.set_xlim(-5.0, 5.0)
        ax.set_ylim(-5.0, 5.0)
        primitives.draw_crystal_axes(ax, cell, cam_along_a)
        assert {t.get_text() for t in ax.texts if t.get_text()} == {
            "a",
            "b",
            "c",
        }
        assert any(isinstance(p, patches.Circle) for p in ax.patches)
        assert len(ax.lines) == 0
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(4.0, 4.0))
        primitives.draw_origin_tripod(ax2, cell, cam_along_a)
        assert {t.get_text() for t in ax2.texts if t.get_text()} == {
            "a",
            "b",
            "c",
        }
        assert len(ax2.lines) == 0
        plt.close(fig2)

    # Back-edge unit-cell guide color adapts across classic, dark, blueprint.
    for preset_name in ("classic", "dark_chalk", "blueprint"):
        with xm.xkcd_style(preset_name):
            fig_b, ax_b = plt.subplots(figsize=(4.0, 4.0))
            primitives.draw_unit_cell_box(
                ax_b,
                cell,
                xm.Camera(azimuth=-60.0, elevation=20.0),
                draw_front=False,
                preset=preset_name,
            )
            back_cols = {
                mcolors.to_hex(ln.get_color()).lower() for ln in ax_b.lines
            }
            assert theme.guide_color(preset_name).lower() in back_cols
            assert "#777777" not in back_cols
            plt.close(fig_b)


def test_structure2d_polar_condensation_and_explicit_h_ink() -> None:
    """Verifies condensed polar OH/NH2/SH labels and ink-colored explicit H."""
    matplotlib.use("Agg")
    aspirin = xm.load("aspirin.xyz")
    with xm.xkcd_style("classic"):
        ax_polar = structure2d.render_structure_2d(
            aspirin, show_hydrogens="polar"
        )
        texts_polar = [t.get_text() for t in ax_polar.texts]
        assert "OH" in texts_polar
        assert "H" not in texts_polar
        # Verify zero tiny 2-pixel stray bond stubs exist.
        for ln in ax_polar.lines:
            xd = np.asarray(ln.get_xdata(), dtype=np.float64)
            yd = np.asarray(ln.get_ydata(), dtype=np.float64)
            seg_len = float(np.hypot(xd[-1] - xd[0], yd[-1] - yd[0]))
            assert seg_len > 0.15
        plt.close(ax_polar.figure)

    # Multi-heteroatom NH2 and SH condensation + explicit "all" ink H color.
    cysteamine = xm.AtomsData(
        symbols=["N", "C", "C", "S", "H", "H", "H"],
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.46, 0.0, 0.0],
                [2.20, 1.30, 0.0],
                [3.98, 1.30, 0.0],
                [-0.52, 0.86, 0.10],
                [-0.52, -0.86, -0.10],
                [4.45, 2.55, 0.15],
            ],
            dtype=np.float64,
        ),
    )
    with xm.xkcd_style("classic"):
        ax_cys = structure2d.render_structure_2d(
            cysteamine, show_hydrogens="polar"
        )
        cys_labels = {t.get_text() for t in ax_cys.texts}
        assert "NH2" in cys_labels
        assert "SH" in cys_labels
        plt.close(ax_cys.figure)

        ax_all = structure2d.render_structure_2d(
            cysteamine, show_hydrogens="all"
        )
        h_artists = [t for t in ax_all.texts if t.get_text() == "H"]
        assert len(h_artists) == 3
        for h_txt in h_artists:
            assert (
                mcolors.to_hex(h_txt.get_color()).lower()
                == palettes.INK.lower()
            )
        plt.close(ax_all.figure)


def test_front_cell_edge_clipping_protects_spheres_and_labels() -> None:
    """Verifies front cell borders clip over Si0/Si5 while keeping 12 lines."""
    matplotlib.use("Agg")
    cam = xm.Camera(azimuth=-65.0, elevation=18.0)
    with xm.xkcd_style("classic"):
        ax = xm.plot_crystal(
            "si_diamond.cif",
            camera=cam,
            boundary_atoms=False,
            show_bonds=False,
            show_labels="index",
        )
        assert len(ax.lines) == 12
        # Locate Si0 and Si5 atom circles and verify no solid front cell edge
        # draws interior line points inside their sphere radii.
        label_centers = {
            t.get_text(): np.array(t.get_position(), dtype=np.float64)
            for t in ax.texts
            if t.get_text() in ("Si0", "Si5")
        }
        assert set(label_centers) == {"Si0", "Si5"}
        front_lines = [ln for ln in ax.lines if ln.get_linestyle() == "-"]
        assert len(front_lines) == 9
        for ln in front_lines:
            pts = np.column_stack([ln.get_xdata(), ln.get_ydata()])
            finite_mask = np.all(np.isfinite(pts), axis=1)
            pts_f = pts[finite_mask]
            for tag, ctr in label_centers.items():
                # Check all finite sub-segments between NaNs.
                idx_valid = np.flatnonzero(finite_mask)
                for pos in range(len(idx_valid) - 1):
                    i0, i1 = int(idx_valid[pos]), int(idx_valid[pos + 1])
                    if i1 != i0 + 1:
                        continue
                    ts = np.linspace(0.0, 1.0, 25)[:, None]
                    seg_pts = pts[i0] + ts * (pts[i1] - pts[i0])
                    min_d = float(
                        np.min(np.linalg.norm(seg_pts - ctr[None, :], axis=1))
                    )
                    assert min_d >= 0.30, f"Front cell edge sliced {tag}"
            assert pts_f.ndim == 2
        plt.close(ax.figure)


def test_isosurface_depth_partitioning_volumetric_slice_and_dedup() -> None:
    """Verifies 3D atom/lobe depth partitioning, slice zero-skip, and dedup."""
    matplotlib.use("Agg")
    t0 = time.perf_counter()
    ax_iso = xm.plot_isosurface("water_homo.cube", shade="crosshatch")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5

    atom_circles = [
        p
        for p in ax_iso.patches
        if isinstance(p, patches.Circle) and p.get_edgecolor()[3] > 0.0
    ]
    zorders = [float(p.get_zorder()) for p in atom_circles]
    # Foreground atoms sit above front lobe silhouettes (z >= 45), while
    # occluded back atoms sit behind front wash/strokes (z < 10) w/ muted alpha.
    assert any(z >= 45.0 for z in zorders)
    back_atoms = [p for p in atom_circles if float(p.get_zorder()) < 10.0]
    assert back_atoms
    assert all(
        mcolors.to_hex(p.get_edgecolor()).lower() != palettes.INK.lower()
        for p in back_atoms
    )
    plt.close(ax_iso.figure)

    # Volumetric slice skips 0.0 so vacuum dead-band is transparent (alpha == 0)
    # and upsamples coarse grids smoothly.
    cube = xm.load("water_homo.cube")
    ax_sl = xm.plot_volumetric_slice(cube, axis="z")
    cs = ax_sl.collections[0]
    face_rgba = np.asarray(cs.get_facecolor(), dtype=np.float64)
    assert bool(np.any(np.isclose(face_rgba[:, 3], 0.0, atol=1e-9)))
    plt.close(ax_sl.figure)

    # Deduplicated helpers removed from plots/animations.py & plots/thermo.py.
    for removed in (
        "_extract_iso_meshes",
        "_draw_iso_batches",
        "_coerce_volumetric_grid",
        "_trim_slab_vacuum",
        "_coerce_atoms",
    ):
        assert not hasattr(animations, removed)
    assert not hasattr(thermo, "_birch_murnaghan")
    assert not hasattr(thermo, "_fit_birch_murnaghan")
    assert callable(elec_iso.extract_isosurface_meshes)
    assert callable(struct_plots.coerce_atoms)


def test_canvas_badges_legend_unsketch_and_callouts(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies WCAG dark-theme badges/containers, legends, and callouts."""
    matplotlib.use("Agg")
    for preset_name in ("dark_chalk", "talk_dark"):
        board = canvas.Board(160.0, 100.0, preset=preset_name, subtitle="Sub")
        cont = board.add_container(
            8.0, 22.0, 140.0, 70.0, title="Dark Group", solid_header=True
        )
        assert theme.is_dark_background(cont.facecolor)
        badge = board.add_badge(120.0, 14.0, "Highlight", facecolor="#F0E442")
        assert (
            theme.wcag_contrast_ratio(badge.textcolor, badge.facecolor) >= 4.5
        )
        plt.close(board.figure)

    # Export un-sketches legend frames.
    with xm.xkcd_style("classic"):
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot([0.0, 1.0], [0.0, 1.0], label="trace")
        leg = ax.legend(frameon=True)
        export.save_figure(fig, tmp_path / "leg_check.png", dpi=80)
        assert _is_unsketched(leg.get_frame())
        plt.close(fig)

    # Callouts: curved arrow halo, box legend ink/unsketch, and defect scale.
    si_small = xm.load("si_diamond.cif")
    si_super = si_small.repeat((3, 3, 3))
    with xm.xkcd_style("dark_chalk"):
        fig_c, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 3.5))
        callouts.draw_curved_arrow(
            ax_a, (0.0, 0.0), (1.0, 1.0), label="k_1", preset="dark_chalk"
        )
        lbl_txt = [t for t in ax_a.texts if t.get_text() == "k_1"][0]
        assert _is_unsketched(lbl_txt.get_bbox_patch())

        callouts.draw_element_legend(
            ax_a, ["Si", "O"], style="box", preset="dark_chalk"
        )
        leg_box = ax_a.get_legend()
        assert leg_box is not None
        assert _is_unsketched(leg_box.get_frame())
        assert (
            mcolors.to_hex(leg_box.get_texts()[0].get_color()).lower()
            == palettes.DARK_CHALK.lower()
        )

        callouts.draw_defect_site(
            ax_a, si_small, (0.0, 0.0, 0.0), kind="dopant", label=""
        )
        callouts.draw_defect_site(
            ax_b, si_super, (0.0, 0.0, 0.0), kind="dopant", label=""
        )
        r_small = [
            p.radius for p in ax_a.patches if isinstance(p, patches.Circle)
        ][0]
        r_super = [
            p.radius for p in ax_b.patches if isinstance(p, patches.Circle)
        ][0]
        assert r_super > 1.8 * r_small
        plt.close(fig_c)


def test_dark_titles_blueprint_pourbaix_slab_ternary_and_gallery_cli() -> None:
    """Verifies blueprint Pourbaix WCAG lines, slab callout, & gallery CLI."""
    matplotlib.use("Agg")
    ax_pb = thermo.plot_pourbaix(
        [("TiO2", [(0.0, -0.8), (14.0, -0.8), (14.0, 1.4), (0.0, 1.4)])],
        background_grid="blueprint",
        preset="blueprint",
        title="Blueprint Pourbaix",
    )
    water_lines = [
        ln
        for ln in ax_pb.lines
        if ln.get_label() in ("H2/H+", "O2/H2O")
    ]
    assert len(water_lines) == 2
    for ln in water_lines:
        assert (
            theme.wcag_contrast_ratio(ln.get_color(), patterns.BLUEPRINT_BG)
            >= 4.5
        )
    assert (
        mcolors.to_hex(ax_pb.title.get_color()).lower()
        == patterns.BLUEPRINT_INK.lower()
    )
    plt.close(ax_pb.figure)

    # Dark-theme explicit title ink colors across thermo, reactions, CF, charts.
    dark_ink = palettes.DARK_CHALK.lower()
    axes_list = [
        thermo.plot_phase_diagram_2d(
            [0.0, 0.5, 1.0], [0.0, -0.4, 0.0], preset="dark_chalk", title="Hull"
        ),
        reactions.plot_reaction_profile(
            [0.0, 0.5, -0.2], ["R", "TS", "P"], preset="dark_chalk", title="Rxn"
        ),
        crystalfield.plot_crystal_field(
            d_electrons=6, preset="dark_chalk", title="CF"
        ),
        charts.plot_parity(
            [0.0, 1.0, 2.0], [0.1, 0.9, 2.1], preset="dark_chalk", title="ML"
        ),
    ]
    for ax_item in axes_list:
        assert mcolors.to_hex(ax_item.title.get_color()).lower() == dark_ink
        plt.close(ax_item.figure)

    # Slab side view omits redundant inner 'vacuum' label when callout is shown.
    ax_slab = xm.plot_slab("tio2_slab.poscar", view="side", vacuum_callout=True)
    slab_texts = [t.get_text() for t in ax_slab.texts]
    assert any("Vacuum ~" in s for s in slab_texts)
    assert "vacuum" not in slab_texts
    plt.close(ax_slab.figure)

    # Ternary labels have un-sketched halos and stay clear of tie-line segments.
    ax_tern = xm.plot_ternary_phase_diagram(
        [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.67, 0.0, 0.33),
            (0.0, 0.4, 0.6),
            (0.25, 0.25, 0.50),
            (0.50, 0.10, 0.40),
            (0.15, 0.35, 0.50),
        ],
        [0.0, 0.0, 0.0, -0.62, -0.85, -0.78, -0.71, -0.52],
        corners=("Li", "Fe", "O"),
        labels=["", "", "", "Li2O", "Fe2O3", "LiFeO2", "Li5FeO4", "meta"],
    )
    phase_txts = [
        t
        for t in ax_tern.texts
        if t.get_text() in ("Li2O", "Fe2O3", "LiFeO2", "Li5FeO4", "meta")
    ]
    assert len(phase_txts) == 5
    for pt_txt in phase_txts:
        assert _is_unsketched(pt_txt.get_bbox_patch())
    plt.close(ax_tern.figure)

    # Gallery script CLI defaults to Patrick Hand (--xkcd-script False) and
    # aligns Si bands VBM to 0.00 eV with G, X, W, L high-symmetry ticks.
    gallery_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "scripts"
        / "generate_gallery.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_gallery_test", gallery_path
    )
    assert spec is not None
    assert spec.loader is not None
    gal_mod = importlib.util.module_from_spec(spec)
    sys.modules["generate_gallery_test"] = gal_mod
    spec.loader.exec_module(gal_mod)
    parsed_default = gal_mod._parse_cli_args([])
    assert parsed_default.xkcd_script is False
    parsed_opt = gal_mod._parse_cli_args(["--xkcd-script"])
    assert parsed_opt.xkcd_script is True
    bands_si, _ = gal_mod._load_aligned_si_bands_dos()
    assert bands_si.k_labels == ["G", "X", "W", "L"]
    assert bands_si.k_ticks == [0.0, 0.60, 0.90, 1.20]
    vbm_rel = (
        float(np.max(bands_si.eigenvalues[:, :, :4])) - bands_si.fermi_energy
    )
    assert vbm_rel == pytest.approx(0.0, abs=1e-9)
