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
"""Milestone 6 tests for wrapped ScrollCard, explainers & storyboards."""

from __future__ import annotations

import ast
import pathlib
import shutil
import subprocess
from typing import Any
import warnings

import matplotlib
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import matplotlib.text as mtext
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.io import project as proj_mod
from xkcd_matchem.layout import explainer
from xkcd_matchem.layout import scroll
from xkcd_matchem.layout import templates
from xkcd_matchem.style import layout as style_layout
from xkcd_matchem.style import theme


matplotlib.use("Agg")


def _find_ruff_binary() -> str:
    """Locates ruff binary in PATH or workspace virtualenv."""
    found = shutil.which("ruff")
    if found is not None:
        return found
    venv_ruff = pathlib.Path(
        "/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff"
    )
    assert venv_ruff.is_file(), "ruff binary required for E,W,F verification"
    return str(venv_ruff)


def _verify_pep8_ruff_and_exec(
    code: str,
    tmp_path: pathlib.Path,
    name: str,
) -> dict[str, Any]:
    """Asserts <=80-col lines, AST validity, ruff E,W,F=0, and executes code."""
    lines = code.splitlines()
    assert lines, "Generated Python script is empty"
    for idx, line in enumerate(lines, start=1):
        assert len(line) <= 80, (
            f"Line {idx} exceeds 80 cols ({len(line)}): {line!r}"
        )
    ast.parse(code)

    script_path = tmp_path / name
    script_path.write_text(code, encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [
            _find_ruff_binary(),
            "check",
            "--select",
            "E,W,F",
            "--line-length",
            "80",
            "--no-cache",
            str(script_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"ruff E,W,F failed on {name}:\n{proc.stdout}\n{proc.stderr}\n{code}"
    )

    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102  # pylint: disable=exec-used
    return ns


@pytest.mark.parametrize(
    "preset_name", ["classic", "dark_chalk", "talk_dark", "blueprint"]
)
def test_scroll_card_auto_wrap_and_dark_theme_wcag_audit(
    preset_name: str,
) -> None:
    """Wrapped ScrollCard lines fit card bounds & pass >=4.5:1 WCAG audit."""
    long_note = (
        "Apply LLL lattice reduction before computing minimum-image defect "
        r"distances so triclinic cells satisfy $\Delta d \le 10^{-12}$ A."
    )
    fig, card = scroll.plot_scroll_card(
        title="Crystallographic Checklist",
        subtitle="Nonorthogonal periodic boundary sanity",
        background_grid="ruled",
        margin_line=True,
        preset=preset_name,
    )
    try:
        card.write_checklist(
            [
                (long_note, True),
                {
                    "label": "Brillouin Mesh",
                    "detail": (
                        "Converge Monkhorst-Pack k-point density until total "
                        r"energy drift satisfies $\Delta E \ge 0$ within 1 meV"
                    ),
                    "checked": False,
                },
            ]
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        ax_bb = card.axes.get_window_extent(renderer)

        # Two long checklist entries wrap onto >4 text artists (+2 prefixes)
        assert len(card.axes.texts) >= 6
        rendered_strs = [t.get_text() for t in card.axes.texts]
        assert "[x]" in rendered_strs
        assert "[ ]" in rendered_strs
        for t_art in card.axes.texts:
            tb = mtext.Text.get_window_extent(t_art, renderer=renderer)
            assert tb.x1 <= ax_bb.x1 + 4.0, (
                f"Overflowing text {t_art.get_text()!r} on {preset_name}"
            )
            assert "$" not in t_art.get_text() or (
                t_art.get_text().count("$") % 2 == 0
            )

        report = style_layout.audit_figure_layout(fig, min_contrast=4.5)
        assert not report.low_contrast_texts, report.low_contrast_texts
        assert not report.clipped_texts, report.clipped_texts
        assert report.border_leak_ratio <= 0.01, report.border_leak_ratio
        assert report.passed, (
            f"ScrollCard audit failed on {preset_name}: {report}"
        )
    finally:
        plt.close(fig)


def test_scroll_card_write_line_wrapping_and_board_dark_adaptation() -> None:
    """write_line & write_lines wrap dynamically and adapt on dark Boards."""
    board = xm.Board(
        width_mm=210.0,
        height_mm=130.0,
        title="Dark Vellum Scroll Board",
        preset="dark_chalk",
    )
    try:
        sc = board.add_scroll_card(
            12.0,
            24.0,
            88.0,
            96.0,
            orientation="portrait",
            title="Synthesis Notes",
            background_grid="ruled",
        )
        assert theme.is_dark_background(sc.parchment_color)
        budget = sc.max_chars_for(fontsize=10.5, has_bullet=True)
        assert 12 <= budget <= 42

        sc.write_line(
            0,
            "Calcination ramp must hold at 850 C under flowing dry oxygen "
            "for six hours before slow furnace cooling.",
            prefix="*",
            auto_wrap=True,
        )
        assert len(sc.axes.texts) >= 3

        sc_right = board.add_scroll_card(
            110.0,
            24.0,
            88.0,
            96.0,
            orientation="landscape",
            title="Explicit Limit",
            background_grid="dotgrid",
        )
        sc_right.write_lines(
            ["Short entry one", "Longer entry that wraps at eighteen chars"],
            bullet="number",
            auto_wrap=True,
            max_chars=18,
        )
        assert len(sc_right.axes.texts) >= 5

        rep = style_layout.audit_figure_layout(board.figure, min_contrast=4.5)
        assert not rep.low_contrast_texts
        assert not rep.clipped_texts
    finally:
        plt.close(board.figure)


@pytest.mark.parametrize(
    "backdrop_kind",
    ["clean", "lab_bench", "whiteboard_room", "hpc_cluster", "lecture_hall"],
)
def test_scene_backdrops_obey_guide_stroke_hierarchy(
    backdrop_kind: str,
) -> None:
    """Scene backdrops use sw.guide strokes at background zorder < 1.2."""
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    try:
        sw = theme.stroke_weights("blueprint")
        artists = explainer.draw_scene_backdrop(
            ax, backdrop_kind, preset="blueprint"
        )
        if backdrop_kind == "clean":
            assert artists == []
        else:
            assert len(artists) >= 4
            for art in artists:
                assert float(art.get_zorder()) < 1.2
                if hasattr(art, "get_linewidth"):
                    lw = float(art.get_linewidth())
                    if lw > 0.0:
                        assert lw == pytest.approx(sw.guide, rel=0.05)

        with pytest.raises(xm.StyleError):
            explainer.draw_scene_backdrop(ax, "spaceship_bridge")
    finally:
        plt.close(fig)


@pytest.mark.parametrize("preset_name", ["classic", "dark_chalk", "blueprint"])
def test_vertical_explainer_steps_scroll_equations_and_audit(
    preset_name: str,
) -> None:
    """create_vertical_explainer renders steps, equations, plots & dialogue."""
    si = xm.load("si_diamond.cif")

    def _mini_eos(ax: plt.Axes) -> None:
        vols = np.linspace(18.5, 22.5, 9)
        engs = -10.8 + 0.14 * (vols - 20.4) ** 2
        xm.plot_eos(vols, engs, preset=preset_name, ax=ax)

    steps: list[explainer.ExplainerStep | dict[str, Any]] = [
        explainer.ExplainerStep(
            title="Equilibrium Diamond Lattice",
            badge="Structure",
            body=[
                "Silicon crystallizes in space group Fd-3m (#227).",
                "Each site forms four tetrahedral sp3 covalent bonds.",
            ],
            equation=r"V_0 = \frac{a_0^3}{4}",
            atoms=si,
        ),
        {
            "title": "Birch-Murnaghan Equation of State",
            "badge": "Thermodynamics",
            "body": (
                "Isotropic volume compression determines bulk modulus $B_0$ "
                r"and pressure derivative $B_0'$ where $\Delta E \ge 0$."
            ),
            "equation": r"B_0 = V_0 \frac{\partial^2 E}{\partial V^2}",
            "plot_callback": _mini_eos,
            "backdrop": "hpc_cluster",
            "characters": [
                {
                    "character": "computationalist",
                    "pose": "point",
                    "speech": "Minimum sits at 20.4 A^3!",
                },
                {
                    "character": "theorist",
                    "pose": "think",
                    "speech": "Matches experiment!",
                },
            ],
            "scroll_card": True,
        },
    ]

    fig = explainer.create_vertical_explainer(
        steps,
        title="Silicon Equation of State Explainer",
        subtitle="Stepwise DFT volume-energy workflow",
        preset=preset_name,
        width_in=8.6,
        step_height_in=3.3,
        number_steps=True,
    )
    try:
        rep = style_layout.audit_figure_layout(fig, min_contrast=4.5)
        assert not rep.low_contrast_texts, rep.low_contrast_texts
        assert not rep.clipped_texts, rep.clipped_texts
        assert rep.border_leak_ratio <= 0.01
    finally:
        plt.close(fig)

    with pytest.raises(xm.StyleError):
        explainer.create_vertical_explainer([], title="Empty")
    with pytest.raises(xm.StyleError):
        explainer.create_vertical_explainer(steps, title="   ")
    with pytest.raises(xm.StyleError):
        explainer.create_vertical_explainer(steps, title="Bad", width_in=-2.0)


def test_storyboard_multi_character_frameless_and_unified_scale() -> None:
    """create_storyboard enforces 1:1 px/A across unequal panel width ratios."""
    water = xm.load("h2o_gaussian.log")
    aspirin = xm.load("aspirin.xyz")

    panels = [
        {
            "label": "(a)",
            "title": "Small Molecule (Water)",
            "narration": "Panel 1: compact 3-atom reactant",
            "caption": "H2O at unified physical scale",
            "backdrop": "lab_bench",
            "atoms": water,
            "characters": [
                {
                    "character": "experimentalist",
                    "pose": "point",
                    "prop": "flask",
                    "speech": "Tiny 0.96 A O-H bonds!",
                },
                {
                    "character": "spectroscopist",
                    "pose": "stand",
                    "speech": "Same scale next door!",
                },
            ],
        },
        {
            "label": "(b)",
            "title": "Larger Molecule (Aspirin)",
            "narration": "Panel 2: wider 1.45x column ratio",
            "caption": "C9H8O4 at identical px/A",
            "backdrop": "whiteboard_room",
            "atoms": aspirin,
            "framed": False,
            "characters": [
                {
                    "character": "theorist",
                    "pose": "cheer",
                    "speech": "Frameless punchline beat!",
                }
            ],
        },
    ]

    fig = explainer.create_storyboard(
        panels,
        rows=1,
        cols=2,
        col_ratios=(1.0, 1.45),
        title="Unified Physical-Angstrom Storyboard",
        preset="classic",
        number_panels=True,
        unify_physical_scale=True,
    )
    try:
        fig.canvas.draw()
        p_axes = fig.storyboard_panel_axes  # type: ignore[attr-defined]
        s_axes = fig.storyboard_structure_axes  # type: ignore[attr-defined]
        assert len(p_axes) == 2
        assert len(s_axes) == 2

        # Panel 0 is framed; Panel 1 is frameless beat panel
        assert all(sp.get_visible() for sp in p_axes[0].spines.values())
        assert not any(sp.get_visible() for sp in p_axes[1].spines.values())
        assert (p_axes[1].bbox.width / p_axes[0].bbox.width) == pytest.approx(
            1.45, rel=0.06
        )

        # Verify 1 Angstrom equals identical display pixels in both panels!
        px_per_a_0 = abs(
            s_axes[0].transData.transform((1.0, 0.0))[0]
            - s_axes[0].transData.transform((0.0, 0.0))[0]
        )
        px_per_a_1 = abs(
            s_axes[1].transData.transform((1.0, 0.0))[0]
            - s_axes[1].transData.transform((0.0, 0.0))[0]
        )
        assert float(px_per_a_0) == pytest.approx(float(px_per_a_1), rel=1e-5)

        rep = style_layout.audit_figure_layout(fig, min_contrast=4.5)
        assert not rep.low_contrast_texts
        assert not rep.clipped_texts
    finally:
        plt.close(fig)


@pytest.mark.parametrize("preset_name", ["classic", "dark_chalk", "blueprint"])
def test_turnkey_storytelling_templates_and_reexports(preset_name: str) -> None:
    """Turnkey workflow templates resolve on templates.* and pass WCAG audit."""
    assert templates.ExplainerStep is explainer.ExplainerStep
    assert templates.draw_scene_backdrop is explainer.draw_scene_backdrop
    assert (
        templates.create_vertical_explainer
        is explainer.create_vertical_explainer
    )
    assert templates.create_storyboard is explainer.create_storyboard

    for builder in (
        templates.create_concept_explainer,
        templates.create_computational_workflow_comic,
        templates.create_lab_workflow_storyboard,
    ):
        fig = builder(preset=preset_name)
        try:
            assert isinstance(fig, mfigure.Figure)
            rep = style_layout.audit_figure_layout(fig, min_contrast=4.5)
            assert not rep.low_contrast_texts, rep.low_contrast_texts
            assert not rep.clipped_texts, rep.clipped_texts
            assert rep.border_leak_ratio <= 0.01
        finally:
            plt.close(fig)


def test_project_to_python_board_composition_codegen(
    tmp_path: pathlib.Path,
) -> None:
    """Board WYSIWYG composition emits <=80-col ruff-clean runnable Python."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    sess = xm.StructureSession(si)
    sess.dope_sublattice("Si", "Ge", 0.25, seed=7)

    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(
            title="Silicon-Germanium Graphical Abstract"
        ),
        theme=proj_mod.ProjectTheme(preset="dark_chalk", background="dotgrid"),
    )
    proj.add_structure_session("sige", sess)
    proj.add_dataset(
        "sige_eos",
        "eos",
        {
            "volumes": [19.2, 20.0, 20.8, 21.6, 22.4],
            "energies": [-10.42, -10.71, -10.83, -10.74, -10.51],
        },
    )
    proj.add_scene(
        "sc_struct",
        kind="structure_3d",
        title="Doped SiGe Cell",
        source_id="sige",
        plot_type="crystal",
    )
    proj.add_scene(
        "sc_eos",
        kind="plot_2d",
        title="EOS Fit",
        source_id="sige_eos",
        plot_type="eos",
    )

    proj.composition = {
        "template": "graphical_abstract",
        "title": "SiGe Alloy Lattice & Compressibility",
        "subtitle": "Reproducible M6 Composer Export",
        "width_mm": 260.0,
        "height_mm": 150.0,
        "panels": [
            {
                "panel_id": "p_left",
                "x_mm": 10.0,
                "y_mm": 26.0,
                "w_mm": 80.0,
                "h_mm": 112.0,
                "label": "(a)",
                "title": "Atomistic Supercell",
                "framed": True,
                "backdrop": "lab_bench",
                "scene_id": "sc_struct",
                "characters": [
                    {
                        "character": "experimentalist",
                        "xy": [0.18, 0.08],
                        "size": 0.24,
                        "pose": "point",
                        "speech": "25% Ge doped!",
                    }
                ],
            },
            {
                "panel_id": "p_mid",
                "x_mm": 96.0,
                "y_mm": 26.0,
                "w_mm": 82.0,
                "h_mm": 112.0,
                "label": "(b)",
                "title": "Birch-Murnaghan Curve",
                "framed": False,
                "scene_id": "sc_eos",
            },
        ],
        "characters": [
            {
                "character": "theorist",
                "x_mm": 186.0,
                "y_mm": 92.0,
                "w_mm": 28.0,
                "h_mm": 44.0,
                "pose": "think",
                "facing": "left",
                "speech": "Bulk modulus checks out!",
            }
        ],
        "annotations": [
            {
                "subkind": "scroll_card",
                "node_id": "note_1",
                "x_mm": 184.0,
                "y_mm": 26.0,
                "w_mm": 64.0,
                "h_mm": 62.0,
                "title": "Protocol",
                "checklist": [
                    (r"Forces $\Delta F \le 0.01$ eV/A", True),
                    ("Archive .xkcdmc.json", True),
                ],
            },
            {
                "subkind": "equation",
                "panel_id": "p_mid",
                "xy": [0.52, 0.84],
                "equation": r"\Delta E(V) \ge 0",
            },
            {
                "subkind": "callout",
                "panel_id": "p_mid",
                "text": "V0 minimum",
                "xy": [0.50, 0.25],
                "tail_xy": [0.72, 0.55],
            },
            {
                "subkind": "arrow",
                "x_mm": 90.0,
                "y_mm": 78.0,
                "w_mm": 8.0,
                "h_mm": 8.0,
                "text": "DFT",
            },
            {
                "subkind": "icon_prop",
                "panel_id": "p_left",
                "icon": "dft",
                "xy": [0.85, 0.84],
                "size": 0.14,
            },
            {
                "subkind": "colorbar",
                "node_id": "cb_strain",
                "x_mm": 249.0,
                "y_mm": 32.0,
                "w_mm": 5.0,
                "h_mm": 52.0,
                "vmin": -2.0,
                "vmax": 2.0,
                "cmap": "coolwarm",
                "label": "Strain (%)",
            },
        ],
    }

    code = proj_mod.project_to_python(proj)
    assert "xm.Board(" in code
    assert "add_scroll_card(" in code
    assert "write_checklist(" in code
    assert "xm.draw_stick_scientist(" in code
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "m6_board_comp.py")
        comp_board = ns["scenes"]["composition"]
        assert isinstance(comp_board, xm.Board)
        assert len(comp_board.cards) == 1
        assert len(comp_board.scroll_cards) == 1
        pos_err = float(
            np.max(
                np.abs(
                    ns["structures"]["sige"].positions
                    - sess.current_atoms.positions
                )
            )
        )
        assert pos_err < 1e-12
    finally:
        plt.close("all")


def test_project_to_python_explainer_storyboard_comic_and_warnings(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies vertical_explainer, storyboard, comic_strip & GUI warnings."""
    neb = xm.load_trajectory("sn2_neb.xyz")
    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="SN2 Multi-Template Export"),
        theme=proj_mod.ProjectTheme(preset="blueprint"),
    )
    proj.add_structure_session("reactant", neb[0])
    proj.add_structure_session("product", neb[-1])
    proj.add_dataset(
        "neb_e", "neb", {"energies": [0.0, 0.35, 0.74, 0.22, -0.28]}
    )
    proj.add_scene(
        "sc_r", kind="structure_3d", source_id="reactant", plot_type="molecule"
    )
    proj.add_scene(
        "sc_p", kind="structure_3d", source_id="product", plot_type="molecule"
    )
    proj.add_scene(
        "sc_bar", kind="plot_2d", source_id="neb_e", plot_type="neb"
    )

    # 1. Vertical Explainer composition
    proj.composition = {
        "template": "vertical_explainer",
        "title": "SN2 Substitution Explainer",
        "subtitle": "Backside attack & Walden inversion",
        "width_mm": 215.9,
        "height_mm": 170.0,
        "explainer_steps": [
            {
                "step_id": "st1",
                "title": "Reactant Approach",
                "badge": "Init",
                "body": "Nucleophile approaches opposite the leaving group.",
                "scene_id": "sc_r",
            },
            {
                "step_id": "st2",
                "title": "Minimum-Energy Barrier",
                "badge": "NEB",
                "body": (
                    r"Saddle point reaches $\Delta E^\ddagger \le 0.75$ eV."
                ),
                "equation": r"k(T) \propto \exp(-\Delta E^\ddagger / k_B T)",
                "backdrop": "whiteboard_room",
                "scene_id": "sc_bar",
                "characters": [
                    {
                        "character": "theorist",
                        "pose": "point",
                        "speech": "Concerted inversion!",
                    }
                ],
            },
        ],
    }
    code_exp = proj_mod.project_to_python(proj)
    assert "create_vertical_explainer(" in code_exp
    try:
        ns_e = _verify_pep8_ruff_and_exec(code_exp, tmp_path, "m6_exp_comp.py")
        assert isinstance(ns_e["scenes"]["composition"], mfigure.Figure)
    finally:
        plt.close("all")

    # 2. Mechanism Storyboard composition (via unified `nodes` scene graph!)
    proj.composition = {
        "template": "mechanism_storyboard",
        "title": "Unified-Angstrom SN2 Storyboard",
        "rows": 1,
        "cols": 2,
        "col_ratios": [1.0, 1.2],
        "unify_physical_scale": True,
        "nodes": [
            {
                "node_id": "n_p1",
                "kind": "scientific_panel",
                "z_index": 1,
                "label": "(a)",
                "title": "Reactant",
                "backdrop": "lab_bench",
                "scene_id": "sc_r",
                "framed": True,
            },
            {
                "node_id": "n_p2",
                "kind": "scientific_panel",
                "z_index": 2,
                "label": "(b)",
                "title": "Product",
                "scene_id": "sc_p",
                "framed": False,
                "preserve_physical_scale": False,
            },
            {
                "node_id": "n_c1",
                "kind": "character",
                "z_index": 3,
                "panel_id": "n_p1",
                "character": "spectroscopist",
                "pose": "point",
                "speech": "Before inversion!",
            },
            {
                "node_id": "n_r1",
                "kind": "raster_import",
                "z_index": 4,
                "asset_id": "sem_inset_png",
                "name": "sem_micrograph.png",
                "natural_w": 512,
                "natural_h": 384,
            },
        ],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code_sb = proj_mod.project_to_python(proj, emit_warnings=True)
    repro_warns = [
        w
        for w in caught
        if issubclass(w.category, proj_mod.ProjectReproducibilityWarning)
    ]
    assert len(repro_warns) == 2
    assert "# NOTE [GUI-ONLY OPERATION]:" in code_sb
    assert "visual_stretch" in code_sb
    assert "sem_inset_png" in code_sb
    assert "create_storyboard(" in code_sb
    try:
        ns_sb = _verify_pep8_ruff_and_exec(code_sb, tmp_path, "m6_sb_comp.py")
        assert isinstance(ns_sb["scenes"]["composition"], mfigure.Figure)
    finally:
        plt.close("all")

    # 3. 3-Panel ComicStrip composition
    proj.composition = {
        "template": "comic_strip_3p",
        "title": "SN2 Lab Comic",
        "cols": 3,
        "col_ratios": [1.0, 1.3, 0.9],
        "number_panels": True,
        "panels": [
            {"panel_id": "cp1", "title": "Reactants", "scene_id": "sc_r"},
            {
                "panel_id": "cp2",
                "title": "Barrier",
                "backdrop": "hpc_cluster",
                "scene_id": "sc_bar",
            },
            {
                "panel_id": "cp3",
                "title": "Done!",
                "framed": False,
                "characters": [
                    {
                        "character": "goggles",
                        "pose": "cheer",
                        "speech": "100% yield!",
                    }
                ],
            },
        ],
        "annotations": [
            {
                "panel_id": "cp1",
                "subkind": "line",
                "text": "Nucleophile incoming!",
                "xy": [0.55, 0.82],
                "tail_xy": [0.48, 0.58],
            }
        ],
    }
    code_cs = proj_mod.project_to_python(proj, emit_warnings=False)
    assert "xm.plot_comic_strip(" in code_cs
    try:
        ns_cs = _verify_pep8_ruff_and_exec(code_cs, tmp_path, "m6_cs_comp.py")
        assert isinstance(ns_cs["scenes"]["composition"], xm.ComicStrip)
    finally:
        plt.close("all")


def test_project_to_python_js_composer_dual_nodes_and_aliases(
    tmp_path: pathlib.Path,
) -> None:
    """Dual panels/characters/annotations + JS composer nodes deduplicate."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="JS Composer Roundtrip"),
        theme=proj_mod.ProjectTheme(preset="talk_16x9"),
    )
    proj.add_structure_session("si_cell", xm.StructureSession(si))
    proj.add_scene(
        "sc_si",
        kind="structure_3d",
        title="Si Unit Cell",
        source_id="si_cell",
        plot_type="plot_crystal",
    )

    panel_node = {
        "node_id": "panel_1",
        "panel_id": "panel_1",
        "kind": "scientific_panel",
        "x_mm": 10.0,
        "y_mm": 24.0,
        "w_mm": 120.0,
        "h_mm": 100.0,
        "scene_id": "sc_si",
        "framed": True,
        "panel_label": "(a)",
        "title": "1. Diamond Cubic Silicon",
    }
    char_node = {
        "node_id": "char_1",
        "kind": "character",
        "x_mm": 186.0,
        "y_mm": 102.0,
        "w_mm": 28.0,
        "h_mm": 36.0,
        "character": "ponytail",
        "pose": "point",
        "facing": "left",
        "left_prop": "pointer",
        "speech": "Zero duplicate characters!",
        "bubble_kind": "line",
        "target_panel_id": "",
    }
    eq_node = {
        "node_id": "ann_eq_1",
        "kind": "annotation",
        "subkind": "equation",
        "x_mm": 150.0,
        "y_mm": 40.0,
        "w_mm": 80.0,
        "h_mm": 18.0,
        "latex": r"\Delta G_{H^*} \le 0.05\;\mathrm{eV}",
        "font_size_pt": 12.0,
    }
    cbar_node = {
        "node_id": "ann_cb_1",
        "kind": "annotation",
        "subkind": "colorbar",
        "x_mm": 150.0,
        "y_mm": 68.0,
        "w_mm": 72.0,
        "h_mm": 14.0,
        "colormap": "coolwarm",
        "vmin": -1.0,
        "vmax": 1.0,
        "label": "Charge (e)",
        "orientation": "horizontal",
    }
    arrow_node = {
        "node_id": "ann_ar_1",
        "kind": "annotation",
        "subkind": "arrow",
        "start_mm": [132.0, 60.0],
        "end_mm": [148.0, 50.0],
        "label": "+E_a",
    }
    proj.composition = {
        "template": "talk_slide_16x9",
        "title": "16:9 Slide From Studio Composer",
        "width_mm": 254.0,
        "height_mm": 143.0,
        "template_config": {"unify_physical_scale": True},
        "panels": [panel_node],
        "characters": [char_node],
        "annotations": [eq_node, cbar_node, arrow_node],
        "nodes": [panel_node, char_node, eq_node, cbar_node, arrow_node],
    }

    code = proj_mod.project_to_python(proj, emit_warnings=False)
    assert code.count("xm.draw_stick_scientist(") == 1
    assert code.count("ScalarMappable(") == 1
    assert r"\leq" in code
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "m6_js_dual.py")
        assert isinstance(ns["scenes"]["composition"], xm.Board)
    finally:
        plt.close("all")
