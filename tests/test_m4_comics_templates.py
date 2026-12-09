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
"""Milestone 4 tests for theme-adaptive icons, comic rigs, and templates."""

from __future__ import annotations

import importlib
import math
import pathlib
import sys
import types
from typing import Any

import matplotlib
from matplotlib import colors as mcolors
from matplotlib import lines as mlines
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib import text as mtext
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem._exceptions import StyleError
from xkcd_matchem.style import layout
from xkcd_matchem.style import theme


matplotlib.use("Agg")

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _segments_intersect(
    a0: tuple[float, float],
    a1: tuple[float, float],
    b0: tuple[float, float],
    b1: tuple[float, float],
) -> bool:
    """Returns True if closed 2D line segments ``a0-a1`` and ``b0-b1`` cross."""

    def _ccw(
        p1: tuple[float, float],
        p2: tuple[float, float],
        p3: tuple[float, float],
    ) -> float:
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (
            p3[0] - p1[0]
        )

    d1 = _ccw(a0, a1, b0)
    d2 = _ccw(a0, a1, b1)
    d3 = _ccw(b0, b1, a0)
    d4 = _ccw(b0, b1, a1)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


@pytest.mark.parametrize(
    "preset_name",
    ["classic", "dark_chalk", "blueprint", "talk_dark"],
)
def test_icon_sheet_theme_adaptive_wcag_audit(preset_name: str) -> None:
    """All 16 icons and element badges pass WCAG and layout audit."""
    ax = xm.plot_icon_sheet(
        elements_to_show=("H", "C", "O", "Si", "Fe", "Au"),
        ncols=6,
        preset=preset_name,
        title=f"Icons ({preset_name})",
    )
    fig = ax.figure
    assert fig is not None
    try:
        fig.canvas.draw()  # type: ignore[union-attr]
        report = layout.audit_figure_layout(fig)  # type: ignore[arg-type]
        assert report.passed, (
            f"Icon sheet failed audit on {preset_name}: "
            f"overlaps={report.text_overlaps}, "
            f"low_contrast={report.low_contrast_texts}, "
            f"leak={report.border_leak_ratio}"
        )
        p_bg = theme.get_preset(preset_name).axes_facecolor
        if theme.is_dark_background(p_bg):
            fig_i, ax_i = plt.subplots(figsize=(6.0, 4.0))
            try:
                ax_i.set_xlim(0.0, 4.0)
                ax_i.set_ylim(0.0, 4.0)
                for idx, icon_id in enumerate(xm.list_icons()[:16]):
                    r_i, c_i = divmod(idx, 4)
                    xm.draw_icon(
                        ax_i,
                        icon_id,
                        xy=(c_i + 0.5, r_i + 0.5),
                        size=0.35,
                        preset=preset_name,
                    )
                for patch in ax_i.patches:
                    rgba = patch.get_facecolor()
                    edge = patch.get_edgecolor()
                    if (
                        patch.get_fill()
                        and patch.get_visible()
                        and float(rgba[3]) >= 0.8
                        and float(edge[3]) > 0.0
                    ):
                        fc_hex = mcolors.to_hex(rgba).lower()
                        assert fc_hex not in {"#ffffff", "#f5f5f5"}
            finally:
                plt.close(fig_i)
    finally:
        plt.close(fig)  # type: ignore[arg-type]


def test_icons_follow_four_tier_stroke_hierarchy() -> None:
    """Icon line weights scale with ``theme.stroke_weights(preset)``."""
    xm.register_preset(
        "m4_thick_test",
        base="classic",
        linewidth=3.2,
    )
    sw_classic = theme.stroke_weights("classic")
    sw_thick = theme.stroke_weights("m4_thick_test")

    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(6.0, 3.0))
    try:
        for ax, preset in ((ax_c, "classic"), (ax_t, "m4_thick_test")):
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            xm.draw_icon(ax, "flask", xy=(0.3, 0.5), size=0.35, preset=preset)
            xm.draw_icon(ax, "dft", xy=(0.7, 0.5), size=0.35, preset=preset)
        max_lw_c = max(ln.get_linewidth() for ln in ax_c.lines)
        max_lw_t = max(ln.get_linewidth() for ln in ax_t.lines)
        assert max_lw_c == pytest.approx(sw_classic.frame, rel=0.05)
        assert max_lw_t == pytest.approx(sw_thick.frame, rel=0.05)
        assert max_lw_t > max_lw_c * 1.4
    finally:
        plt.close(fig)


def test_icons_catalog_extension_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extra icons from ``character_rig.load_storytelling_catalog`` render."""
    fake_rig = types.ModuleType("xkcd_matchem.render.character_rig")
    fake_catalog: dict[str, Any] = {
        "icons": {
            "synchrotron_ring": {
                "primitives": [
                    {
                        "kind": "circle",
                        "cx": 0.0,
                        "cy": 0.0,
                        "r": 0.72,
                        "color_role": "ink",
                        "fill_role": "surface",
                        "stroke_tier": "primary",
                    },
                    {
                        "kind": "ellipse",
                        "cx": 0.0,
                        "cy": 0.0,
                        "rx": 0.48,
                        "ry": 0.24,
                        "angle_deg": 25.0,
                        "color_role": "accent",
                        "stroke_tier": "overlay",
                    },
                    {
                        "kind": "arc",
                        "cx": 0.0,
                        "cy": 0.0,
                        "rx": 0.85,
                        "ry": 0.85,
                        "theta1": 20.0,
                        "theta2": 110.0,
                        "color_role": "guide",
                        "stroke_tier": "guide",
                    },
                    {
                        "kind": "polyline",
                        "points": [[-0.5, 0.0], [0.5, 0.0]],
                        "closed": False,
                        "color_role": "ink",
                        "stroke_tier": "leader",
                    },
                    {
                        "kind": "text",
                        "x": 0.0,
                        "y": 0.0,
                        "text": "SR",
                        "size_scale": 0.24,
                        "color_role": "contrast_text",
                    },
                ]
            }
        }
    }
    fake_rig.load_storytelling_catalog = lambda: fake_catalog  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "xkcd_matchem.render.character_rig", fake_rig
    )

    assert "synchrotron_ring" in xm.list_icons()
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    try:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        xm.draw_icon(
            ax,
            "synchrotron_ring",
            xy=(0.5, 0.5),
            size=0.5,
            preset="dark_chalk",
        )
        fig.canvas.draw()
        assert any(t.get_text() == "SR" for t in ax.texts)
    finally:
        plt.close(fig)


def test_small_element_badge_scales_text_without_overflow() -> None:
    """Small ``draw_element_badge`` scales internal text and never overflows."""
    fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=150)
    try:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal")
        xm.draw_element_badge(
            ax, "Au", xy=(0.22, 0.50), size=0.14, show_mass=True
        )
        n_patches_small = len(ax.patches)
        n_texts_small = len(ax.texts)
        xm.draw_element_badge(
            ax, "Au", xy=(0.72, 0.50), size=0.42, show_mass=True
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]

        small_box = ax.patches[0].get_window_extent(renderer)
        large_box = ax.patches[n_patches_small].get_window_extent(renderer)
        small_texts = ax.texts[:n_texts_small]
        large_texts = ax.texts[n_texts_small:]

        assert len(small_texts) == 3
        for t_small, t_large in zip(small_texts, large_texts, strict=True):
            assert t_small.get_fontsize() < t_large.get_fontsize() * 0.5
            tb = t_small.get_window_extent(renderer)
            assert tb.width <= small_box.width * 0.98
            assert tb.height <= small_box.height * 0.95
            assert tb.x0 >= small_box.x0 - 1.0
            assert tb.x1 <= small_box.x1 + 1.0
        assert large_box.width > small_box.width * 2.4
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "figsize",
    [(3.0, 12.0), (6.0, 6.0), (15.0, 3.0)],
)
def test_stick_scientist_head_circularity_across_aspect_ratios(
    figsize: tuple[float, float],
) -> None:
    """Head circle keeps ``|w_px / h_px - 1| < 0.01`` pre/post tight_layout."""
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    try:
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        xm.draw_stick_scientist(
            ax,
            xy=(0.45, 0.12),
            size=0.45,
            character="ponytail",
            pose="point",
            prop="pointer",
            speech="Isotropic head!",
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        head = ax.patches[0]
        ext_before = head.get_window_extent(renderer)
        assert abs(ext_before.width / ext_before.height - 1.0) < 0.01

        fig.tight_layout()
        fig.canvas.draw()
        ext_after = head.get_window_extent(renderer)
        assert abs(ext_after.width / ext_after.height - 1.0) < 0.01
    finally:
        plt.close(fig)


def test_stick_scientist_backward_compat_and_m4_kwargs() -> None:
    """Legacy kwargs, M4 modular kwargs, and validation errors all behave."""
    all_characters = (
        "cueball",
        "ponytail",
        "megan",
        "beret",
        "goggles",
        "researcher",
        "professor",
        "grad_student",
        "lab_scientist",
        "computationalist",
        "theorist",
        "engineer",
        "technician",
        "reviewer",
        "presenter",
        "audience_member",
        "spectroscopist",
        "experimentalist",
        "safety_lead",
    )
    fig, ax = plt.subplots(figsize=(10.0, 4.0), dpi=120)
    try:
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 4.0)
        for idx, char_id in enumerate(all_characters):
            artists = xm.draw_stick_scientist(
                ax,
                xy=((idx + 0.5) / len(all_characters), 0.10),
                character=char_id,
                scale=0.32,
                pose="stand" if idx % 2 == 0 else "think",
                expression="eureka" if idx == 0 else "neutral",
                flip=(idx % 3 == 1),
            )
            assert artists

        custom = xm.draw_stick_scientist(
            ax,
            xy=(5.0, 0.5),
            size=0.35,
            character="researcher",
            pose="hold_both",
            hair="curly_crown",
            accessory="round_glasses",
            clothing="lab_coat",
            left_prop="clipboard",
            right_prop="coffee_mug",
            expression="curious",
            joints={"head_tilt_deg": 4.0, "right_arm": (48.0, 92.0)},
            rotation_deg=5.0,
            coords="data",
            speech="Data coords!",
            bubble_kind="thought",
            preset="classic",
        )
        assert any(isinstance(a, mtext.Text) for a in custom)
        fig.canvas.draw()

        for kind in ("speech", "thought", "narration"):
            xm.draw_speech_bubble(
                ax,
                f"Box {kind}",
                xy=(0.5, 0.8),
                tail_xy=(0.4, 0.6),
                kind=kind,
            )
        fig.canvas.draw()
        for txt in ax.texts:
            bp = txt.get_bbox_patch()
            if bp is not None and txt.get_text().startswith("Box "):
                sk = bp.get_sketch_params()
                assert sk is not None
                assert sk[0] == 0.0

        with pytest.raises(StyleError):
            xm.draw_stick_scientist(ax, (0.5, 0.1), character="not_a_char")
        with pytest.raises(StyleError):
            xm.draw_stick_scientist(ax, (0.5, 0.1), pose="backflip_900")
        with pytest.raises(StyleError):
            xm.draw_stick_scientist(ax, (0.5, 0.1), facing="upwards")
        with pytest.raises(StyleError):
            xm.draw_stick_scientist(ax, (0.5, 0.1), prop="lightsaber")
        with pytest.raises(StyleError):
            xm.draw_stick_scientist(
                ax, (0.5, 0.1), speech="Hi", bubble_kind="megaphone"
            )
        with pytest.raises(TypeError):
            xm.draw_stick_scientist(
                ax,
                (0.5, 0.1),
                unknown_kwarg=123,  # type: ignore[call-arg]
            )
    finally:
        plt.close(fig)


def test_stick_scientist_grip_angle_chin_think_and_contour_leader() -> None:
    """Pointer is angled +28 deg, think clears neck, and leader fits."""
    fig, (ax_p, ax_t, ax_b) = plt.subplots(1, 3, figsize=(12.0, 4.0), dpi=130)
    try:
        for ax in (ax_p, ax_t, ax_b):
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)

        artists_p = xm.draw_stick_scientist(
            ax_p,
            xy=(0.30, 0.10),
            size=0.48,
            character="cueball",
            pose="point",
            prop="pointer",
            speech="Check peak!",
        )
        artists_t = xm.draw_stick_scientist(
            ax_t,
            xy=(0.50, 0.10),
            size=0.48,
            character="cueball",
            pose="think",
        )
        artists_b = xm.draw_stick_scientist(
            ax_b,
            xy=(0.50, 0.10),
            size=0.48,
            character="beret",
            pose="shrug",
            speech="Hi!",
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]

        # 1. Non-collinear +28 deg pointer angle relative to front forearm.
        p_lines = [a for a in artists_p if isinstance(a, mlines.Line2D)]
        arm_3pts = [
            ln.get_transform().transform(np.column_stack(ln.get_data()))
            for ln in p_lines
            if len(ln.get_xdata()) == 3
        ]
        # Right/pointing arm is the 3-vertex limb extending farthest right.
        arm_px = max(arm_3pts, key=lambda pts: float(pts[-1, 0]))
        forearm_vec = arm_px[2] - arm_px[1]
        hand_px = arm_px[2]
        seg_2pts = [
            ln.get_transform().transform(np.column_stack(ln.get_data()))
            for ln in p_lines[:-1]
            if len(ln.get_xdata()) == 2
        ]
        # Pointer shaft is longest 2-pt prop segment extending right of hand.
        shaft_px = max(
            (pts for pts in seg_2pts if float(pts[1, 0]) > float(hand_px[0])),
            key=lambda pts: float(np.linalg.norm(pts[1] - pts[0])),
        )
        ptr_vec = shaft_px[1] - shaft_px[0]
        ang_arm = math.degrees(math.atan2(forearm_vec[1], forearm_vec[0]))
        ang_ptr = math.degrees(math.atan2(ptr_vec[1], ptr_vec[0]))
        diff_deg = abs(((ang_ptr - ang_arm + 180.0) % 360.0) - 180.0)
        assert 15.0 <= diff_deg <= 45.0

        # 2. Chin-level think hand sits above neck/collarbone!
        t_lines = [a for a in artists_t if isinstance(a, mlines.Line2D)]
        torso_px = t_lines[0].get_transform().transform(
            np.column_stack(t_lines[0].get_data())
        )
        neck_y_px = float(np.max(torso_px[:, 1]))
        think_arms = [
            ln.get_transform().transform(np.column_stack(ln.get_data()))
            for ln in t_lines
            if len(ln.get_xdata()) == 3
        ]
        think_hand_y_px = max(float(np.max(pts[:, 1])) for pts in think_arms)
        assert think_hand_y_px > neck_y_px

        # 3. Contour-aware speech leaders on pointer & beret stay crisp & clear.
        for ax_chk, art_list in ((ax_p, artists_p), (ax_b, artists_b)):
            head_ext = ax_chk.patches[0].get_window_extent(renderer)
            leader = [
                a for a in art_list if isinstance(a, mlines.Line2D)
            ][-1]
            l_px = leader.get_transform().transform(
                np.column_stack(leader.get_data())
            )
            seg_len = float(np.linalg.norm(l_px[1] - l_px[0]))
            assert seg_len >= 4.0
            # Leader target stays outside the head interior disk.
            h_cx = 0.5 * (head_ext.x0 + head_ext.x1)
            h_cy = 0.5 * (head_ext.y0 + head_ext.y1)
            h_r = 0.5 * head_ext.width
            tip_dist = float(np.hypot(l_px[1, 0] - h_cx, l_px[1, 1] - h_cy))
            assert tip_dist >= h_r * 0.96
    finally:
        plt.close(fig)


def test_stick_scientist_delegates_to_character_rig_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``draw_stick_scientist`` delegates to ``character_rig`` post-merge."""
    calls: list[dict[str, Any]] = []
    fake_rig = types.ModuleType("xkcd_matchem.render.character_rig")

    def _fake_render(
        ax: Any,
        spec: Any,
        *,
        xy: tuple[float, float] = (0.5, 0.1),
        size: float = 0.34,
        preset: Any = None,
        speech: str | None = None,
        **_kwargs: Any,
    ) -> list[Any]:
        calls.append({"xy": xy, "size": size, "spec": spec, "preset": preset})
        circ = patches.Ellipse((0.5, 0.8), 0.1, 0.1, transform=ax.transAxes)
        ax.add_patch(circ)
        artists: list[Any] = [circ]
        if speech:
            artists.append(ax.text(0.5, 0.9, speech, transform=ax.transAxes))
        return artists

    fake_rig.CharacterSpec = lambda **kw: kw  # type: ignore[attr-defined]
    fake_rig.render_character_mpl = _fake_render  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "xkcd_matchem.render.character_rig", fake_rig
    )

    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    try:
        out = xm.draw_stick_scientist(
            ax,
            (0.4, 0.15),
            character="spectroscopist",
            size=0.36,
            pose="point",
            prop="pointer",
            expression="eureka",
            speech="Delegated!",
        )
        assert len(calls) == 1
        assert calls[0]["spec"]["character"] == "spectroscopist"
        assert len(out) == 2
    finally:
        plt.close(fig)


def test_comic_strip_variable_ratios_frameless_numbers_and_narration() -> None:
    """Variable col/row ratios, frameless panels, numbers, and narration."""
    strip = xm.plot_comic_strip(
        [
            xm.ComicPanel(title="Setup"),
            xm.ComicPanel(title="Discovery"),
            xm.ComicPanel(title="Beat Punchline", framed=False),
        ],
        ncols=3,
        panel_size=(4.0, 3.8),
        col_ratios=(1.0, 1.75, 0.85),
        number_panels=True,
        narration_bars=("Meanwhile on the cluster...", None, "Silence."),
        title="Variable-Width Research Strip",
    )
    try:
        strip.figure.canvas.draw()
        w0 = strip.axes[0].bbox.width
        w1 = strip.axes[1].bbox.width
        w2 = strip.axes[2].bbox.width
        assert (w1 / w0) == pytest.approx(1.75, rel=0.06)
        assert (w2 / w0) == pytest.approx(0.85, rel=0.06)

        assert all(sp.get_visible() for sp in strip.axes[0].spines.values())
        assert not any(sp.get_visible() for sp in strip.axes[2].spines.values())

        strip.set_panel_framed(1, False)
        assert not any(sp.get_visible() for sp in strip.axes[1].spines.values())

        nar_txt = strip.add_narration(1, " Phonon job finished! ")
        assert isinstance(nar_txt, mtext.Text)
        sk_bar = strip.axes[1].patches[-1].get_sketch_params()
        assert sk_bar is not None
        assert sk_bar[0] == 0.0

        strip.figure.canvas.draw()
        report = layout.audit_figure_layout(strip.figure)
        assert report.passed, f"ComicStrip failed audit: {report}"
    finally:
        plt.close(strip.figure)

    strip_2d = xm.plot_comic_strip(
        4,
        ncols=2,
        col_ratios=(1.0, 1.5),
        row_ratios=(1.0, 1.4),
        frameless_panels=(3,),
    )
    try:
        strip_2d.figure.canvas.draw()
        h_top = strip_2d.axes[0].bbox.height
        h_bot = strip_2d.axes[2].bbox.height
        assert (h_bot / h_top) == pytest.approx(1.4, rel=0.06)
        assert not any(
            sp.get_visible() for sp in strip_2d.axes[3].spines.values()
        )
    finally:
        plt.close(strip_2d.figure)


def test_mechanism_comic_unified_angstrom_scale_invariance() -> None:
    """All ``create_mechanism_comic`` panels share 1:1 physical px/A scale."""
    neb = xm.load_trajectory("sn2_neb.xyz")
    cam = xm.Camera(azimuth=-115.0, elevation=20.0, perspective=0.0)
    mc = xm.create_mechanism_comic(
        structures=(neb[0], neb[len(neb) // 2], neb[-1]),
        camera=cam,
        characters=("researcher", "ponytail", "lab_scientist"),
        title="Unified Angstrom SN2 Mechanism",
    )
    try:
        mc.figure.canvas.draw()
        assert mc.unified_angstrom_span is not None
        px_per_a: list[float] = []
        ch_bond_px: list[float] = []
        for idx, (ax, frame) in enumerate(
            zip(
                mc.inset_axes,
                (neb[0], neb[len(neb) // 2], neb[-1]),
                strict=True,
            )
        ):
            p0 = ax.transData.transform((0.0, 0.0))
            p1 = ax.transData.transform((1.0, 0.0))
            scale_x = float(abs(p1[0] - p0[0]))
            px_per_a.append(scale_x)

            # C-H bond on methyl group stays ~1.08-1.09 A across SN2 images;
            # verify physical Angstrom-to-pixel ratio matches 2D projection!
            piv = np.mean(frame.positions, axis=0)
            xy_2d, _ = xm.core.geometry.project_points(
                frame.positions, cam, center=piv
            )
            c_idx = frame.symbols.index("C")
            h_idx = frame.symbols.index("H")
            d_proj_a = float(np.linalg.norm(xy_2d[h_idx] - xy_2d[c_idx]))
            p_c = ax.transData.transform(tuple(xy_2d[c_idx]))
            p_h = ax.transData.transform(tuple(xy_2d[h_idx]))
            d_px = float(np.linalg.norm(p_h - p_c))
            assert d_px == pytest.approx(d_proj_a * scale_x, rel=1e-5), (
                f"Panel {idx} projected pixel distance mismatch"
            )
            ch_bond_px.append(d_px / max(d_proj_a, 1e-6))

        assert px_per_a[0] == pytest.approx(px_per_a[1], rel=1e-6)
        assert px_per_a[1] == pytest.approx(px_per_a[2], rel=1e-6)
        assert ch_bond_px[0] == pytest.approx(ch_bond_px[2], rel=1e-6)

        report = layout.audit_figure_layout(mc.figure)
        assert report.passed, f"MechanismComic failed audit: {report}"
    finally:
        plt.close(mc.figure)

    # Also verify imperative render_structure_3d on wildly different molecules
    # (water vs aspirin) auto-unifies to 1:1 px/A on draw!
    mc_imp = xm.create_mechanism_comic()
    try:
        xm.render_structure_3d(
            xm.load("h2o_gaussian.log"),
            ax=mc_imp.inset_axes[0],
            show_cell=False,
        )
        xm.plot_neb(neb, ax=mc_imp.inset_axes[1])
        xm.render_structure_3d(
            xm.load("aspirin.xyz"),
            ax=mc_imp.inset_axes[2],
            show_cell=False,
        )
        mc_imp.figure.canvas.draw()
        s0 = abs(
            mc_imp.inset_axes[0].transData.transform((1.0, 0.0))[0]
            - mc_imp.inset_axes[0].transData.transform((0.0, 0.0))[0]
        )
        s2 = abs(
            mc_imp.inset_axes[2].transData.transform((1.0, 0.0))[0]
            - mc_imp.inset_axes[2].transData.transform((0.0, 0.0))[0]
        )
        assert float(s0) == pytest.approx(float(s2), rel=1e-6)
    finally:
        plt.close(mc_imp.figure)


@pytest.mark.parametrize("preset_name", ["talk_16x9", "talk_dark"])
def test_talk_slide_presenter_leader_clears_pointer_ray(
    preset_name: str,
) -> None:
    """Presenter speech leader in ``create_talk_slide`` clears pointer."""
    slide = xm.create_talk_slide(
        title="Band Alignment & Defect Pinning",
        subtitle="HSE06 charged-defect transition levels",
        takeaway="V_Si (+2/0) pins p-type Fermi energy",
        preset=preset_name,
        character="ponytail",
        speech="Look at V_Si (+2/0)!",
    )
    try:
        slide.figure.canvas.draw()
        assert slide.presenter_ax is not None
        p_lines = list(slide.presenter_ax.lines)
        assert len(p_lines) >= 7
        leader = p_lines[-1]
        l_px = leader.get_transform().transform(
            np.column_stack(leader.get_data())
        )
        l_seg = (
            (float(l_px[0, 0]), float(l_px[0, 1])),
            (float(l_px[1, 0]), float(l_px[1, 1])),
        )
        for prop_ln in p_lines[5:-1]:
            if len(prop_ln.get_xdata()) == 2:
                pts = prop_ln.get_transform().transform(
                    np.column_stack(prop_ln.get_data())
                )
                p_seg = (
                    (float(pts[0, 0]), float(pts[0, 1])),
                    (float(pts[1, 0]), float(pts[1, 1])),
                )
                assert not _segments_intersect(
                    l_seg[0], l_seg[1], p_seg[0], p_seg[1]
                )
        report = layout.audit_figure_layout(slide.figure)
        assert report.passed, (
            f"TalkSlide failed audit on {preset_name}: {report}"
        )
    finally:
        plt.close(slide.figure)


def test_notice_provenance_and_character_atlas_generator(
    tmp_path: pathlib.Path,
) -> None:
    """``NOTICE`` documents Apache-2.0 procedural artwork & atlas renders."""
    notice_txt = (_REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Apache License, Version 2.0" in notice_txt
    assert "100% original" in notice_txt
    assert "procedural vector coordinates" in notice_txt
    for key in (
        "cueball",
        "ponytail",
        "researcher",
        "computationalist",
        "spectroscopist",
        "safety_lead",
    ):
        assert key in notice_txt

    sys.path.insert(0, str(_REPO_ROOT))
    gen_gal = importlib.import_module("scripts.generate_gallery")

    out_png = gen_gal.generate_character_atlas(tmp_path)
    assert out_png.exists()
    assert out_png.stat().st_size > 20_000
