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
"""Unit and visual-integrity tests for Milestone 4 character rig and catalog."""

from __future__ import annotations

import math
import pathlib
import xml.etree.ElementTree as ET

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

from xkcd_matchem.core import exceptions
from xkcd_matchem.render import _character_draw
from xkcd_matchem.render import character_rig as cr
from xkcd_matchem.style import layout
from xkcd_matchem.style import theme


matplotlib.use("Agg")


def test_storytelling_catalog_schema_and_completeness() -> None:
    catalog = cr.load_storytelling_catalog()
    assert catalog is cr.load_storytelling_catalog()
    assert catalog["schema_version"] == "1.0"
    assert catalog["license"] == "Apache-2.0"

    skel = catalog["skeleton"]
    assert skel["ground_y"] == 0.0
    assert skel["top_y"] == 1.0
    assert skel["head_center"] == [0.0, 0.88]
    assert skel["head_radius"] == 0.12
    assert skel["neck"] == [0.0, 0.76]
    assert skel["hip"] == [0.0, 0.38]
    assert (skel["upper_arm"], skel["lower_arm"]) == (0.17, 0.16)
    assert (skel["upper_leg"], skel["lower_leg"]) == (0.20, 0.19)

    expected_chars = {
        "cueball", "ponytail", "megan", "beret", "goggles",
        "researcher", "professor", "grad_student", "lab_scientist",
        "computationalist", "engineer", "technician", "reviewer",
        "presenter", "audience_member", "spectroscopist", "safety_lead",
    }
    assert set(cr.list_characters()) == expected_chars
    assert len(catalog["hairstyles"]) == 8
    assert len(catalog["accessories"]) == 8
    assert len(catalog["clothing"]) == 6
    assert len(cr.list_poses()) == 29
    assert len(cr.list_expressions()) == 10
    assert len(cr.list_props()) >= 20
    assert len(catalog["icons"]) >= 16


@pytest.mark.parametrize(
    "figsize",
    [(3.0, 12.0), (6.0, 6.0), (15.0, 3.0)],
)
@pytest.mark.parametrize("character", ["cueball", "beret"])
def test_circular_head_aspect_ratio_before_and_after_tight_layout(
    figsize: tuple[float, float],
    character: str,
) -> None:
    with theme.xkcd_style("classic"):
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(-5.0, 25.0)
        ax.set_ylim(-100.0, 400.0)
        rendered_ax = cr.render_character_mpl(
            ax, xy=(0.35, 0.25), size=0.34, coords="axes",
            character=character, pose="point", prop="pointer",
        )
        rendered_dt = cr.render_character_mpl(
            ax, xy=(10.0, 50.0), height_pt=64.0, coords="data",
            character=character, pose="think",
        )

        fig.canvas.draw()
        for item in (rendered_ax, rendered_dt):
            bb_before = item.head_patch.get_window_extent()
            ratio_before = float(bb_before.width) / float(bb_before.height)
            assert abs(ratio_before - 1.0) < 0.01

        fig.tight_layout()
        fig.canvas.draw()
        for item in (rendered_ax, rendered_dt):
            bb_after = item.head_patch.get_window_extent()
            ratio_after = float(bb_after.width) / float(bb_after.height)
            assert abs(ratio_after - 1.0) < 0.01
        plt.close(fig)


def test_rasterized_head_pixel_circularity_across_extreme_aspects() -> None:
    for figsize in ((3.0, 12.0), (6.0, 6.0), (15.0, 3.0)):
        with theme.xkcd_style("classic"):
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_axis_off()
            rendered = cr.render_character_mpl(
                ax, xy=(0.5, 0.3), size=0.38, character="cueball", pose="stand"
            )
            for art in rendered.artists:
                if art is not rendered.head_patch:
                    art.set_visible(False)
            fig.tight_layout()
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())[..., :3]  # type: ignore[attr-defined]
            ys, xs = np.where(np.min(rgba, axis=-1) < 180)
            w_px = float(xs.max() - xs.min() + 1)
            h_px = float(ys.max() - ys.min() + 1)
            assert abs(w_px / h_px - 1.0) < 0.01
            plt.close(fig)


def test_all_17_characters_and_scientific_role_aliases() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for idx, char_name in enumerate(cr.list_characters()):
        rig = cr.solve_character_kinematics(character=char_name, pose="stand")
        assert rig.head_center == (0.0, 0.88)
        assert rig.head_radius == pytest.approx(0.12)
        assert rig.hip == (0.0, 0.38)
        assert rig.neck == (0.0, 0.76)
        assert rig.bounding_points.shape[1] == 2
        cr.render_character_mpl(
            ax, rig, xy=((idx + 0.5) / 18.0, 0.15), size=0.25
        )
    plt.close(fig)

    rig_comp = cr.solve_character_kinematics(character="computationalist")
    rig_theo = cr.solve_character_kinematics(character="theorist")
    assert rig_comp.primitives == rig_theo.primitives

    rig_spec = cr.solve_character_kinematics(character="spectroscopist")
    rig_exp = cr.solve_character_kinematics(character="experimentalist")
    assert rig_spec.primitives == rig_exp.primitives


def test_all_poses_connected_limbs_chin_think_and_pointer_grip() -> None:
    for pose_name in (*cr.list_poses(), "celebrate"):
        rig = cr.solve_character_kinematics(character="megan", pose=pose_name)
        assert math.dist(rig.hip, rig.neck) == pytest.approx(0.38, abs=1e-4)
        assert math.dist(rig.neck, rig.head_center) == pytest.approx(
            0.12, abs=1e-4
        )
        assert math.dist(rig.shoulder, rig.left_elbow) == pytest.approx(
            0.17, abs=1e-4
        )
        assert math.dist(rig.left_elbow, rig.left_hand) == pytest.approx(
            0.16, abs=1e-4
        )
        assert math.dist(rig.shoulder, rig.right_elbow) == pytest.approx(
            0.17, abs=1e-4
        )
        assert math.dist(rig.right_elbow, rig.right_hand) == pytest.approx(
            0.16, abs=1e-4
        )
        assert math.dist(rig.hip, rig.left_knee) == pytest.approx(
            0.20, abs=1e-4
        )
        assert math.dist(rig.left_knee, rig.left_foot) == pytest.approx(
            0.19, abs=1e-4
        )
        assert math.dist(rig.hip, rig.right_knee) == pytest.approx(
            0.20, abs=1e-4
        )
        assert math.dist(rig.right_knee, rig.right_foot) == pytest.approx(
            0.19, abs=1e-4
        )

    think_rig = cr.solve_character_kinematics(
        character="ponytail", pose="think"
    )
    assert math.dist(think_rig.right_hand, (0.09, 0.78)) < 0.005
    assert think_rig.right_elbow[0] > 0.12

    for prop_name in ("pointer", "laser_pointer"):
        for facing in ("right", "left"):
            p_rig = cr.solve_character_kinematics(
                character="presenter", pose="point",
                prop=prop_name, facing=facing,
            )
            f_ang = float(p_rig.joint_angles["right_forearm_ccw_deg"])
            p_ang = float(p_rig.joint_angles["right_prop_ccw_deg"])
            diff = abs(((p_ang - f_ang + 180.0) % 360.0) - 180.0)
            assert diff == pytest.approx(28.0, abs=0.05)


def test_custom_joint_overrides_and_mirror_flip() -> None:
    rig_r = cr.solve_character_kinematics(
        character="researcher",
        pose="stand",
        joints={"right_shoulder_deg": 90.0, "right_elbow_deg": 0.0},
    )
    assert rig_r.right_hand[0] == pytest.approx(0.33, abs=1e-4)
    rig_l = cr.solve_character_kinematics(
        character="researcher",
        pose="stand",
        facing="left",
        joints={"right_arm": (90.0, 0.0)},
    )
    assert rig_l.right_hand[0] == pytest.approx(-0.33, abs=1e-4)


def test_all_expressions_and_pillar6_blank_neutral_head() -> None:
    neutral_rig = cr.solve_character_kinematics(
        character="cueball", expression="neutral"
    )
    emote_prims = [
        p for p in neutral_rig.primitives if p.get("layer") == "emote"
    ]
    assert emote_prims == []

    for expr in cr.list_expressions():
        if expr == "neutral":
            continue
        rig = cr.solve_character_kinematics(
            character="cueball", expression=expr
        )
        expr_prims = [p for p in rig.primitives if p.get("layer") == "emote"]
        assert len(expr_prims) >= 1

    slumped = cr.solve_character_kinematics(
        character="grad_student", pose="stand", expression="exhausted"
    )
    assert slumped.head_center[0] > 0.04
    emote_alias = cr.solve_character_kinematics(
        character="megan", emote="idea"
    )
    assert emote_alias.metadata["canonical_expression"] == "eureka"


def test_all_scientific_props_and_dual_hand_props() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for idx, prop_name in enumerate(cr.list_props()):
        rig = cr.solve_character_kinematics(
            character="lab_scientist", pose="hold_one", prop=prop_name
        )
        prop_prims = [
            p for p in rig.primitives if p.get("layer") in ("prop", "stage")
        ]
        assert len(prop_prims) >= 2
        cr.render_character_mpl(
            ax, rig, xy=((idx + 0.5) / 22.0, 0.20), size=0.26
        )
    dual = cr.solve_character_kinematics(
        character="safety_lead",
        pose="hold_both",
        left_prop="flask",
        right_prop="clipboard",
    )
    assert any(p.get("layer") == "prop_back" for p in dual.primitives)
    assert any(p.get("layer") == "prop" for p in dual.primitives)
    plt.close(fig)


@pytest.mark.parametrize(
    ("spec_kw", "bubble_kind", "speech_offset"),
    [
        ({"character": "beret", "pose": "shrug"}, "line", None),
        (
            {"character": "presenter", "pose": "point", "prop": "pointer"},
            "line",
            None,
        ),
        (
            {
                "character": "researcher",
                "pose": "point_up",
                "prop": "laser_pointer",
                "expression": "eureka",
            },
            "speech",
            None,
        ),
        ({"character": "ponytail", "pose": "think"}, "thought", None),
        (
            {"character": "cueball", "pose": "stand"},
            "line",
            (0.01, 0.24),
        ),
    ],
)
def test_contour_aware_speech_leader_non_intersection(
    spec_kw: dict[str, str],
    bubble_kind: str,
    speech_offset: tuple[float, float] | None,
) -> None:
    with theme.xkcd_style("classic"):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        rendered = cr.render_character_mpl(
            ax,
            xy=(0.45, 0.16),
            size=0.36,
            speech="Check phonon stability!",
            bubble_kind=bubble_kind,
            speech_offset=speech_offset,
            **spec_kw,
        )
        callout = rendered.speech_callout
        assert callout is not None
        assert callout.leader_segment_local is not None
        p_start, p_end = callout.leader_segment_local
        leader_len_h = math.dist(p_start, p_end)
        assert 0.18 <= leader_len_h <= 0.40

        obs_segs = rendered.rig.metadata["obstacle_segments"]
        obs_polys = rendered.rig.metadata["obstacle_polygons"]
        assert not _character_draw.segment_hits_obstacles(
            p_start, p_end, obs_segs, obs_polys, pad=0.008
        )
        plt.close(fig)


def test_narration_callout_and_top_edge_speech_routing() -> None:
    with theme.xkcd_style("classic"):
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        theme.prepare_figure_canvas(ax, "classic")
        r_narr = cr.render_character_mpl(
            ax, xy=(0.25, 0.15), size=0.30, character="professor",
            speech="Meanwhile in the lab...", bubble_kind="narration",
        )
        assert r_narr.speech_callout is not None
        assert r_narr.speech_callout.leader_artist is None

        r_top = cr.render_character_mpl(
            ax, xy=(0.72, 0.56), size=0.34, character="megan",
            speech="Side-routed near top!",
        )
        assert r_top.speech_callout is not None
        rep = layout.audit_figure_layout(fig)
        assert rep.passed, f"Layout audit failed: {rep}"
        plt.close(fig)


@pytest.mark.parametrize("preset", ["dark_chalk", "blueprint", "talk_dark"])
def test_dark_theme_wcag_contrast_layout_audit(preset: str) -> None:
    with theme.xkcd_style(preset):
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        theme.prepare_figure_canvas(ax, preset)
        ax.set_axis_off()
        cr.render_character_mpl(
            ax, xy=(0.20, 0.14), size=0.38, preset=preset,
            character="lab_scientist", pose="operate_lab", prop="flask",
            speech="Titration clean!",
        )
        cr.render_character_mpl(
            ax, xy=(0.55, 0.14), size=0.38, preset=preset,
            character="computationalist", pose="computer", prop="laptop",
            expression="eureka", speech="Converged!",
        )
        cr.render_character_mpl(
            ax, xy=(0.84, 0.14), size=0.38, preset=preset,
            character="beret", pose="shrug", facing="left",
            speech="Ship it!", bubble_kind="speech",
        )
        report = layout.audit_figure_layout(fig)
        assert report.passed, f"Dark theme {preset} failed audit: {report}"
        plt.close(fig)


def test_export_character_svg_xml_validity(tmp_path: pathlib.Path) -> None:
    for preset in ("classic", "dark_chalk", "blueprint"):
        spec = cr.CharacterSpec(
            character="spectroscopist",
            pose="point",
            expression="curious",
            prop="pointer",
            left_prop="clipboard",
        )
        out_file = tmp_path / f"char_{preset}.svg"
        svg_str = cr.export_character_svg(
            spec, path=out_file, preset=preset, speech="Peak at 1720 cm^-1!"
        )
        assert out_file.exists()
        root = ET.fromstring(svg_str)  # noqa: S314
        assert root.tag.endswith("svg")
        tags = {el.tag.split("}")[-1] for el in root.iter()}
        assert {"rect", "circle", "polyline", "polygon", "line", "text"} <= tags


@pytest.mark.parametrize("preset", ["classic", "dark_chalk"])
def test_plot_character_atlas_renders_and_passes_audit(preset: str) -> None:
    fig = cr.plot_character_atlas(preset=preset)
    assert len(fig.axes) == 4
    report = layout.audit_figure_layout(fig)
    assert report.passed, f"Atlas ({preset}) failed layout audit: {report}"
    plt.close(fig)


def test_invalid_inputs_raise_style_error() -> None:
    with pytest.raises(exceptions.StyleError):
        cr.solve_character_kinematics(character="unknown_hero")
    with pytest.raises(exceptions.StyleError):
        cr.solve_character_kinematics(pose="backflip")
    with pytest.raises(exceptions.StyleError):
        cr.solve_character_kinematics(expression="laser_eyes")
    with pytest.raises(exceptions.StyleError):
        cr.solve_character_kinematics(prop="lightsaber")
    with pytest.raises(exceptions.StyleError):
        cr.solve_character_kinematics(facing="upward")

    fig, ax = plt.subplots()
    with pytest.raises(exceptions.StyleError):
        cr.render_character_mpl(ax, coords="figure")
    with pytest.raises(exceptions.StyleError):
        cr.render_character_mpl(ax, speech="Hi", bubble_kind="shout")
    plt.close(fig)
