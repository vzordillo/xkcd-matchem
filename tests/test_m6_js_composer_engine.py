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
"""Milestone 6 Node & Python tests for WYSIWYG XMComposerEngine."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
from typing import Any
from xml.etree import ElementTree as ET

import matplotlib
from matplotlib import figure as mfigure
from matplotlib import pyplot as plt
import pytest

import xkcd_matchem as xm
from xkcd_matchem.render import _interactive_payload


matplotlib.use("Agg")

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _REPO_ROOT / "src" / "xkcd_matchem" / "data" / "templates"
_JS_COMPOSER_PATH = _TEMPLATES_DIR / "studio_composer_engine.js"
_JS_CHAR_RIG_PATH = _TEMPLATES_DIR / "studio_character_rig.js"
_JS_PLOTS_PATH = _TEMPLATES_DIR / "studio_plots_2d.js"

_MOCK_CANVAS_JS = """
function createMockCanvas(w, h) {
  const ops = [];
  const ctx = {
    canvas: null,
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    globalAlpha: 1,
    font: '12px sans-serif',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    save() { ops.push({ op: 'save' }); },
    restore() { ops.push({ op: 'restore' }); },
    setTransform(a, b, c, d, e, f) {
      ops.push({ op: 'setTransform', args: [a, b, c, d, e, f] });
    },
    translate(x, y) { ops.push({ op: 'translate', x, y }); },
    rotate(rad) { ops.push({ op: 'rotate', rad }); },
    scale(sx, sy) { ops.push({ op: 'scale', sx, sy }); },
    beginPath() { ops.push({ op: 'beginPath' }); },
    closePath() { ops.push({ op: 'closePath' }); },
    moveTo(x, y) { ops.push({ op: 'moveTo', x, y }); },
    lineTo(x, y) { ops.push({ op: 'lineTo', x, y }); },
    quadraticCurveTo(cx, cy, x, y) {
      ops.push({ op: 'quadTo', cx, cy, x, y });
    },
    arc(x, y, r) { ops.push({ op: 'arc', x, y, r }); },
    ellipse(x, y, rx, ry) { ops.push({ op: 'ellipse', x, y, rx, ry }); },
    rect(x, y, rw, rh) { ops.push({ op: 'rect', x, y, rw, rh }); },
    clip() { ops.push({ op: 'clip' }); },
    fill() { ops.push({ op: 'fill', style: this.fillStyle }); },
    stroke() {
      ops.push({
        op: 'stroke',
        style: this.strokeStyle,
        lw: this.lineWidth,
      });
    },
    fillRect(x, y, rw, rh) {
      ops.push({ op: 'fillRect', x, y, rw, rh, style: this.fillStyle });
    },
    strokeRect(x, y, rw, rh) {
      ops.push({
        op: 'strokeRect',
        x,
        y,
        rw,
        rh,
        style: this.strokeStyle,
      });
    },
    setLineDash(arr) { ops.push({ op: 'dash', arr }); },
    fillText(txt, x, y) {
      ops.push({
        op: 'fillText',
        txt: String(txt),
        x,
        y,
        style: this.fillStyle,
      });
    },
    strokeText(txt, x, y) {
      ops.push({ op: 'strokeText', txt: String(txt), x, y });
    },
    measureText(txt) { return { width: String(txt).length * 6.5 }; },
    drawImage() { ops.push({ op: 'drawImage' }); },
  };
  const canvas = {
    width: w || 800,
    height: h || 500,
    clientWidth: w || 800,
    clientHeight: h || 500,
    attrs: {},
    ops,
    ctx,
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getContext(kind) { return kind === '2d' ? ctx : null; },
  };
  ctx.canvas = canvas;
  return canvas;
}
"""


def _require_node() -> str:
    """Locates the Node.js binary for executing studio_composer_engine.js."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(candidate).is_file():
            return candidate
    pytest.skip("Node.js runtime not available")
    raise AssertionError("unreachable")


def _find_ruff_bin() -> str:
    """Locates the ruff binary for verifying generated Python scripts."""
    venv_ruff = pathlib.Path(sys.executable).parent / "ruff"
    if venv_ruff.is_file():
        return str(venv_ruff)
    desktop_ruff = pathlib.Path(
        "/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff"
    )
    if desktop_ruff.is_file():
        return str(desktop_ruff)
    found = shutil.which("ruff")
    if found:
        return found
    pytest.skip("ruff binary not available")
    raise AssertionError("unreachable")


def _run_node_composer(
    tmp_path: pathlib.Path,
    script_body: str,
    payload: dict[str, Any] | None = None,
    name: str = "composer_driver.js",
) -> dict[str, Any]:
    """Executes a Node test script against studio_composer_engine.js."""
    node_bin = _require_node()
    driver_file = tmp_path / name
    payload_file = tmp_path / f"{name}.json"
    payload_file.write_text(json.dumps(payload or {}), encoding="utf-8")
    full_js = (
        "const fs = require('fs');\n"
        f"require({json.dumps(str(_JS_CHAR_RIG_PATH))});\n"
        f"require({json.dumps(str(_JS_PLOTS_PATH))});\n"
        f"const XMC = require({json.dumps(str(_JS_COMPOSER_PATH))});\n"
        "const INP = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
        f"{_MOCK_CANVAS_JS}\n"
        f"{script_body}\n"
    )
    driver_file.write_text(full_js, encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(payload_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    res: dict[str, Any] = json.loads(proc.stdout)
    return res


def _assert_ruff_and_col80_clean(
    tmp_path: pathlib.Path, code: str, tag: str
) -> None:
    """Verifies generated Python code is <= 80 cols and passes ruff E,W,F."""
    lines = code.splitlines()
    assert lines, f"Empty code generated for {tag}"
    for idx, line in enumerate(lines, start=1):
        assert len(line) <= 80, (
            f"{tag} line {idx} exceeds 80 columns ({len(line)}): {line!r}"
        )
    py_file = tmp_path / f"gen_{tag}.py"
    py_file.write_text(code, encoding="utf-8")
    ruff_bin = _find_ruff_bin()
    proc = subprocess.run(  # noqa: S603
        [
            ruff_bin,
            "check",
            "--select",
            "E,W,F",
            "--line-length",
            "80",
            "--no-cache",
            str(py_file),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"ruff failed on {tag}:\n{proc.stdout}\n{proc.stderr}\nCode:\n{code}"
    )


def _install_wave1_story_shims_if_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provides Wave-1 isolation fallback only until Wave-2 merges explainer."""
    if not hasattr(xm, "create_vertical_explainer"):

        def _shim_explainer(
            steps: Any,
            *,
            title: str = "",
            subtitle: str | None = None,
            preset: str = "classic",
            number_steps: bool = True,
        ) -> mfigure.Figure:
            del subtitle, number_steps
            board = xm.Board(
                width_mm=170.0,
                height_mm=max(90.0, 75.0 * len(list(steps))),
                title=title,
                preset=preset,
            )
            return board.figure

        monkeypatch.setattr(
            xm, "create_vertical_explainer", _shim_explainer, raising=False
        )

    if not hasattr(xm, "create_storyboard"):

        def _shim_storyboard(
            panels: Any,
            *,
            rows: int = 1,
            cols: int = 3,
            title: str | None = None,
            preset: str = "classic",
            unify_physical_scale: bool = True,
        ) -> mfigure.Figure:
            del rows, unify_physical_scale
            strip = xm.plot_comic_strip(
                max(1, len(list(panels))),
                ncols=max(1, cols),
                preset=preset,
                title=title,
            )
            return strip.figure

        monkeypatch.setattr(
            xm, "create_storyboard", _shim_storyboard, raising=False
        )


def test_exports_and_compact_bundled_js_safety(
    tmp_path: pathlib.Path,
) -> None:
    """XMComposerEngine works identically raw and after compact_bundled_js."""
    for name, src_path in (
        ("char_rig.min.js", _JS_CHAR_RIG_PATH),
        ("plots_2d.min.js", _JS_PLOTS_PATH),
        ("composer.min.js", _JS_COMPOSER_PATH),
    ):
        compacted = _interactive_payload.compact_bundled_js(
            src_path.read_text(encoding="utf-8")
        )
        (tmp_path / name).write_text(compacted, encoding="utf-8")

    node_bin = _require_node()
    driver = tmp_path / "verify_compact.js"
    driver.write_text(
        f"require({json.dumps(str(tmp_path / 'char_rig.min.js'))});\n"
        f"require({json.dumps(str(tmp_path / 'plots_2d.min.js'))});\n"
        f"require({json.dumps(str(tmp_path / 'composer.min.js'))});\n"
        "const api = globalThis.XMComposerEngine;\n"
        "const sess = api.createComposerSessionJS({\n"
        "  template: 'graphical_abstract',\n"
        "});\n"
        "const svg = api.exportCompositionSVGJS(sess);\n"
        "process.stdout.write(JSON.stringify({\n"
        "  keys: Object.keys(api),\n"
        "  tmplCount: api.getComposerTemplatesJS().length,\n"
        "  svgOk: svg.startsWith('<svg') && svg.endsWith('</svg>'),\n"
        "}));\n",
        encoding="utf-8",
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["tmplCount"] == 7
    assert out["svgOk"] is True
    for expected in (
        "ComposerSessionJS",
        "createComposerSessionJS",
        "renderCompositionCanvasJS",
        "exportCompositionSVGJS",
        "toProjectCompositionJS",
        "fromProjectCompositionJS",
        "compositionToPythonJS",
        "parseMathLatexJS",
        "layoutMathEquationJS",
    ):
        assert expected in out["keys"]


def test_all_seven_templates_and_comic_frameless_ratios(
    tmp_path: pathlib.Path,
) -> None:
    """All 7 templates initialize with exact mm dimensions and options."""
    res = _run_node_composer(
        tmp_path,
        """
        const expected = {
          graphical_abstract: [160, 90],
          talk_slide_16x9: [254, 143],
          conference_poster: [297, 210],
          comic_strip_3p: [240, 88],
          vertical_explainer: [170, 260],
          mechanism_storyboard: [220, 150],
          lab_workflow: [240, 135],
        };
        const summary = {};
        for (const id of Object.keys(expected)) {
          const s = new XMC.ComposerSessionJS({ template: id });
          summary[id] = {
            w: s.width_mm,
            h: s.height_mm,
            grid: s.grid_mm,
            snap: s.snap_enabled,
            nodeCount: s.getNodes().length,
          };
        }
        const comic = new XMC.ComposerSessionJS({
          template: 'comic_strip_3p',
          rows: 1,
          cols: 3,
          col_ratios: [0.8, 1.0, 1.4],
          frameless_punchline: true,
        });
        const cPanels = comic
          .getNodes()
          .filter((n) => n.kind === 'scientific_panel');
        process.stdout.write(JSON.stringify({
          expected,
          summary,
          comicWidths: cPanels.map((p) => p.w_mm),
          comicFramed: cPanels.map((p) => p.framed),
        }));
        """,
    )
    for tid, (w_exp, h_exp) in res["expected"].items():
        got = res["summary"][tid]
        assert got["w"] == w_exp
        assert got["h"] == h_exp
        assert got["grid"] == 5
        assert got["snap"] is True
        assert got["nodeCount"] >= 3

    widths = res["comicWidths"]
    assert len(widths) == 3
    assert widths[0] < widths[1] < widths[2]
    assert res["comicFramed"] == [True, True, False]


def test_wysiwyg_commands_guides_groups_locks_zorder_and_undo_redo(
    tmp_path: pathlib.Path,
) -> None:
    """Multi-select, move/snap, resize, rotate, group, lock & undo/redo."""
    res = _run_node_composer(
        tmp_path,
        """
        const s = new XMC.ComposerSessionJS({
          template: 'custom',
          width_mm: 200,
          height_mm: 140,
          empty: true,
        });
        const p1 = s.addNode({
          node_id: 'n1',
          kind: 'scientific_panel',
          scene_kind: 'plot_2d',
          x_mm: 10,
          y_mm: 15,
          w_mm: 40,
          h_mm: 30,
        });
        const p2 = s.addNode({
          node_id: 'n2',
          kind: 'character',
          character: 'megan',
          pose: 'point',
          x_mm: 70,
          y_mm: 25,
          w_mm: 24,
          h_mm: 36,
        });
        const p3 = s.addNode({
          node_id: 'n3',
          kind: 'annotation',
          subkind: 'scroll_card',
          title: 'Notes',
          x_mm: 130,
          y_mm: 40,
          w_mm: 50,
          h_mm: 40,
        });

        // Hit-testing & marquee selection
        const hit2 = s.hitTestNodeMM(80, 40);
        const marqueeIds = s.marqueeSelectMM({
          x_mm: 5,
          y_mm: 10,
          w_mm: 95,
          h_mm: 60,
        });

        // Resize handle hit-testing on single selected node
        s.selectNodes(['n1']);
        const seHit = s.hitTestResizeHandleMM(50, 45, 2.5);
        const rotHit = s.hitTestResizeHandleMM(30, 9, 2.5);

        // Smart guides: move n2 near n1 top y=15 & board center x=100
        const moveRes = s.moveNodes(['n2'], 18.8, -9.2, {
          smartGuides: true,
          tolerance_mm: 2.0,
        });
        const n2AfterSnap = Object.assign({}, s.getNode('n2'));

        // Resize, rotate & duplicate
        s.resizeNode('n1', { handle: 'se', dx_mm: 12, dy_mm: 8 });
        const n1Resized = [s.getNode('n1').w_mm, s.getNode('n1').h_mm];
        s.rotateNode('n2', 25);
        const rotHitTest = s.hitTestNodeMM(
          s.getNode('n2').x_mm + 12,
          s.getNode('n2').y_mm + 18
        );
        const dups = s.duplicateNodes(['n2']);

        // Group / ungroup: selecting one member selects whole group
        const gid = s.groupNodes(['n1', 'n3']);
        const groupSel = s.selectNodes(['n1']);
        s.ungroupNodes(gid);
        const postUngroupSel = s.selectNodes(['n1']);

        // Lock & visibility guards
        s.setLocked(['n1'], true);
        const lockedXBefore = s.getNode('n1').x_mm;
        s.moveNodes(['n1'], 30, 30);
        const lockedXAfter = s.getNode('n1').x_mm;
        s.setLocked(['n1'], false);

        s.setVisible(['n3'], false);
        const hiddenHit = s.hitTestNodeMM(145, 55);
        s.setVisible(['n3'], true);

        // Z-order layer reordering
        s.reorderLayer(['n1'], 'front');
        const frontTopId = s.getNodes()[s.getNodes().length - 1].node_id;
        s.reorderLayer(['n1'], 'back');
        const backBotId = s.getNodes()[0].node_id;

        // Align & distribute across 3 nodes
        const allThree = ['n1', 'n2', 'n3'];
        s.alignNodes(allThree, 'top');
        const alignedTops = allThree.map((id) => s.getNode(id).y_mm);
        s.distributeNodes(allThree, 'horizontal');
        const centersX = allThree
          .map((id) => s.getNode(id).x_mm + 0.5 * s.getNode(id).w_mm)
          .sort((a, b) => a - b);

        // Component preset save & recall
        const savedPreset = s.saveComponentPreset('Custom Megan', 'n2');
        const insertedFromPreset = s.insertComponentPreset(
          savedPreset.preset_id,
          { x_mm: 40, y_mm: 90 }
        );

        // Full O(1) undo() walk back to initial empty board, then full redo()!
        const finalCount = s.getNodes().length;
        let undoSteps = 0;
        while (s.canUndo()) {
          s.undo();
          undoSteps += 1;
        }
        const countAtStart = s.getNodes().length;
        let redoSteps = 0;
        while (s.canRedo()) {
          s.redo();
          redoSteps += 1;
        }
        const countAfterRedo = s.getNodes().length;

        // Delete unlocked nodes
        s.deleteNodes([dups[0].node_id, insertedFromPreset.node_id]);

        process.stdout.write(JSON.stringify({
          p1Id: p1.node_id,
          p2Id: p2.node_id,
          p3Id: p3.node_id,
          hit2Id: hit2 && hit2.node_id,
          marqueeIds,
          seHandle: seHit && seHit.handle,
          rotHandle: rotHit && rotHit.handle,
          guidesCount: moveRes.guides.length,
          n2AfterSnap,
          n1Resized,
          rotHitId: rotHitTest && rotHitTest.node_id,
          dupCount: dups.length,
          groupSel,
          postUngroupSel,
          lockedUnchanged: lockedXBefore === lockedXAfter,
          hiddenHitNull: hiddenHit === null,
          frontTopId,
          backBotId,
          alignedTops,
          spacingDiff: Math.abs(
            centersX[1] - centersX[0] - (centersX[2] - centersX[1])
          ),
          insertedChar: insertedFromPreset.character,
          undoSteps,
          redoSteps,
          countAtStart,
          finalCount,
          countAfterRedo,
          afterDeleteCount: s.getNodes().length,
        }));
        """,
    )
    assert res["hit2Id"] == "n2"
    assert set(res["marqueeIds"]) == {"n1", "n2"}
    assert res["seHandle"] == "se"
    assert res["rotHandle"] == "rotate"
    assert res["guidesCount"] >= 2
    assert res["n2AfterSnap"]["y_mm"] == pytest.approx(15.0)
    assert res["n2AfterSnap"]["x_mm"] + 12.0 == pytest.approx(100.0)
    assert res["n1Resized"] == [52.0, 38.0]
    assert res["rotHitId"] == "n2"
    assert res["dupCount"] == 1
    assert set(res["groupSel"]) == {"n1", "n3"}
    assert res["postUngroupSel"] == ["n1"]
    assert res["lockedUnchanged"] is True
    assert res["hiddenHitNull"] is True
    assert res["frontTopId"] == "n1"
    assert res["backBotId"] == "n1"
    assert len(set(res["alignedTops"])) == 1
    assert res["spacingDiff"] < 1e-6
    assert res["insertedChar"] == "megan"
    assert res["countAtStart"] == 0
    assert res["undoSteps"] == res["redoSteps"] > 10
    assert res["countAfterRedo"] == res["finalCount"] == 5
    assert res["afterDeleteCount"] == 3


def test_unified_physical_angstrom_scale_and_gui_only_provenance(
    tmp_path: pathlib.Path,
) -> None:
    """Mechanism panels share pxPerAngstrom; visual stretch & rasters flag."""
    res = _run_node_composer(
        tmp_path,
        """
        const s = new XMC.ComposerSessionJS({
          template: 'mechanism_storyboard',
        });
        const canvas = createMockCanvas(880, 600);
        const bridgedScales = {};
        const render1 = XMC.renderCompositionCanvasJS(canvas, s, {
          renderStructurePanelCanvas(_ctx, node, _vp, bridgeInfo) {
            bridgedScales[node.node_id] = bridgeInfo.pxPerAngstrom;
          },
        });

        const rScale = render1.panelMetrics.mech_panel_reactant.pxPerAngstrom;
        const tsScale = render1.panelMetrics.mech_panel_ts.pxPerAngstrom;
        const pScale = render1.panelMetrics.mech_panel_product.pxPerAngstrom;
        const soloTs = render1.panelMetrics.mech_panel_ts.soloPxPerA;
        const initialGuiTransforms = s.gui_only_transforms.length;

        // Explicitly override physical scale on TS -> logs gui_only_transforms
        s.resizeNode(
          'mech_panel_ts',
          { w_mm: 62, h_mm: 40 },
          { allowVisualStretch: true }
        );
        const stretchTransforms = s.gui_only_transforms.slice();

        // Undo restores preserve_physical_scale=true and clears transform
        s.undo();
        const afterUndoTransforms = s.gui_only_transforms.length;

        // Add raster_import -> locked aspect enforced + separate provenance
        let unlockedThrew = false;
        try {
          s.addNode({
            kind: 'raster_import',
            natural_w: 400,
            natural_h: 200,
            locked_aspect: false,
          });
        } catch (_err) {
          unlockedThrew = true;
        }

        const rast = s.addNode({
          node_id: 'tem_img',
          kind: 'raster_import',
          name: 'HRTEM Micrograph',
          asset_id: 'asset_hrtem',
          natural_w: 400,
          natural_h: 200,
          w_mm: 50,
          data_uri: 'data:image/png;base64,iVBORw0KGgo=',
        });
        const initialRasterH = rast.h_mm;
        s.resizeNode('tem_img', { w_mm: 80, h_mm: 99 });
        const resizedNode = s.getNode('tem_img');
        const resizedRaster = [resizedNode.w_mm, resizedNode.h_mm];
        const proj = XMC.toProjectCompositionJS(s);

        process.stdout.write(JSON.stringify({
          rScale,
          tsScale,
          pScale,
          soloTs,
          bridgedScales,
          initialGuiTransforms,
          stretchTransforms,
          afterUndoTransforms,
          unlockedThrew,
          initialRasterH,
          resizedRaster,
          rasterCount: proj.raster_imports.length,
          guiTransformOps: proj.gui_only_transforms.map((g) => g.operation),
          rasterInScenes: proj.scenes.some((sc) =>
            sc.scene_id.includes('tem_img')
          ),
        }));
        """,
    )
    # Without unification, compact TS complex auto-zooms larger than reactant
    assert res["soloTs"] > res["rScale"]
    # With unified physical-Angstrom scale, 1 Å is identical across all 3 panels
    assert res["rScale"] == pytest.approx(res["tsScale"], abs=1e-12)
    assert res["rScale"] == pytest.approx(res["pScale"], abs=1e-12)
    assert res["bridgedScales"]["mech_panel_ts"] == pytest.approx(
        res["rScale"], abs=1e-12
    )
    assert res["initialGuiTransforms"] == 0
    assert len(res["stretchTransforms"]) == 1
    assert res["stretchTransforms"][0]["operation"] == "disable_physical_scale"
    assert res["afterUndoTransforms"] == 0
    assert res["unlockedThrew"] is True
    assert res["initialRasterH"] == pytest.approx(25.0)
    assert res["resizedRaster"] == [80.0, 40.0]
    assert res["rasterCount"] == 1
    assert "raster_import" in res["guiTransformOps"]
    assert res["rasterInScenes"] is False


def test_math_equation_parser_peer_speech_anticollision_and_svg_validity(
    tmp_path: pathlib.Path,
) -> None:
    """Math parser, peer speech anti-collision, DPR cap & XML-valid SVGs."""
    res = _run_node_composer(
        tmp_path,
        """
        const eqStr = [
          '\\\\Delta G^\\\\ddagger = -\\\\frac{\\\\hbar^2}{2\\\\mu}',
          '\\\\nabla^2\\\\psi + \\\\sqrt{\\\\alpha_i^2}',
          '\\\\rightleftharpoons \\\\Omega \\\\pm \\\\approx \\\\le \\\\ge',
        ].join(' ');
        const eq = XMC.layoutMathEquationJS(eqStr, 14, 120, 40);

        const s = new XMC.ComposerSessionJS({
          template: 'custom',
          title: 'Multi-Character & Annotation Synthesis <Test & Check>',
          width_mm: 200,
          height_mm: 130,
          background_style: 'blueprint',
          empty: true,
        });

        // Two characters standing very close with colliding speech offsets
        s.addNode({
          node_id: 'c_left',
          kind: 'character',
          character: 'megan',
          pose: 'point',
          x_mm: 48,
          y_mm: 55,
          w_mm: 26,
          h_mm: 42,
          speech: 'Look at this overlapping band crossing near E < E_F!',
          speech_offset: [0.22, 0.28],
        });
        s.addNode({
          node_id: 'c_right',
          kind: 'character',
          character: 'cueball',
          pose: 'think',
          facing: 'left',
          x_mm: 60,
          y_mm: 55,
          w_mm: 26,
          h_mm: 42,
          speech: 'Spin-orbit coupling opens a topological gap!',
          speech_offset: [-0.22, 0.28],
        });
        s.addNode({
          node_id: 'eq_1',
          kind: 'annotation',
          subkind: 'equation',
          x_mm: 12,
          y_mm: 18,
          w_mm: 82,
          h_mm: 20,
          latex: 'k(T) = \\\\frac{k_B T}{h} e^{-\\\\Delta G^\\\\ddagger / R T}',
          boxed: true,
        });
        s.addNode({
          node_id: 'cbar_1',
          kind: 'annotation',
          subkind: 'colorbar',
          x_mm: 112,
          y_mm: 18,
          w_mm: 74,
          h_mm: 18,
          colormap: 'viridis',
          vmin: -2.0,
          vmax: 2.0,
          label: 'Potential',
          units: 'V',
        });
        s.addNode({
          node_id: 'sc_1',
          kind: 'annotation',
          subkind: 'scroll_card',
          x_mm: 114,
          y_mm: 46,
          w_mm: 74,
          h_mm: 72,
          title: 'Wrapped Notes',
          items: [
            [
              'This long explanatory sentence automatically wraps cleanly',
              'onto multiple ruled scroll baselines without overflowing.',
            ].join(' '),
          ],
        });
        s.addNode({
          node_id: 'arr_1',
          kind: 'annotation',
          subkind: 'callout',
          x_mm: 20,
          y_mm: 42,
          w_mm: 24,
          h_mm: 14,
          start_mm: [20, 46],
          end_mm: [44, 52],
          curvature: 0.35,
          label: 'SOC & Gap',
        });

        s.selectNodes(['eq_1']);
        const previewCanvas = createMockCanvas(800, 520);
        const cleanCanvas = createMockCanvas(800, 520);
        const hugeMobileCanvas = createMockCanvas(3200, 2400);
        const prevLayout = XMC.renderCompositionCanvasJS(previewCanvas, s, {
          showGrid: true,
        });
        const cleanLayout = XMC.renderCompositionCanvasJS(cleanCanvas, s, {
          exportClean: true,
        });
        XMC.renderCompositionCanvasJS(hugeMobileCanvas, s, { dpr: 3.0 });

        const svgs = {};
        for (const preset of ['classic', 'dark_chalk', 'blueprint']) {
          svgs[preset] = XMC.exportCompositionSVGJS(s, { preset });
        }
        for (const tmpl of Object.keys(XMC.COMPOSER_TEMPLATES)) {
          const ts = new XMC.ComposerSessionJS({ template: tmpl });
          svgs[`tmpl_${tmpl}`] = XMC.exportCompositionSVGJS(ts, {
            preset: 'classic',
          });
        }

        process.stdout.write(JSON.stringify({
          eqTextJoined: eq.texts.map((t) => t.text).join(''),
          eqBarCount: eq.lines.length,
          prevOps: previewCanvas.ops.length,
          cleanOps: cleanCanvas.ops.length,
          prevOverlay: prevLayout.overlayDrawn,
          cleanOverlay: cleanLayout.overlayDrawn,
          cappedBacking: [hugeMobileCanvas.width, hugeMobileCanvas.height],
          svgs,
        }));
        """,
    )
    joined_math = res["eqTextJoined"]
    expected_syms = (
        "Δ", "‡", "ℏ", "μ", "∇", "ψ", "α", "⇌", "Ω", "±", "≈", "≤", "≥"
    )
    for sym in expected_syms:
        assert sym in joined_math
    assert res["eqBarCount"] >= 1

    # Interactive preview draws grid + selection handles; exportClean omits them
    assert res["prevOverlay"] is True
    assert res["cleanOverlay"] is False
    assert res["prevOps"] > res["cleanOps"]
    assert res["cappedBacking"][0] <= 4096
    assert res["cappedBacking"][1] <= 4096

    # Validate every exported SVG via ElementTree and check peer separation
    for key, svg_str in res["svgs"].items():
        root_el = ET.fromstring(svg_str)  # noqa: S314
        assert root_el.tag.endswith("svg"), f"Invalid root tag for {key}"
        assert "@font-face" in svg_str
        assert "Patrick Hand" in svg_str

    # Check zero intersection between the two peer speech callout <rect> boxes
    classic_root = ET.fromstring(res["svgs"]["classic"])  # noqa: S314
    speech_rects: list[tuple[float, float, float, float]] = []
    for g_el in classic_root.iter():
        if g_el.attrib.get("class") == "xm-speech-callout":
            for child in g_el:
                if child.tag.endswith("rect"):
                    speech_rects.append(
                        (
                            float(child.attrib["x"]),
                            float(child.attrib["y"]),
                            float(child.attrib["width"]),
                            float(child.attrib["height"]),
                        )
                    )
                    break
    assert len(speech_rects) == 2
    ax, ay, aw, ah = speech_rects[0]
    bx, by, bw, bh = speech_rects[1]
    overlaps = ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by
    assert overlaps is False

    # Check ScrollCard wrapped single long sentence into multiple <text> lines
    scroll_lines = [
        el
        for el in classic_root.iter()
        if el.attrib.get("class") == "xm-scroll-line"
    ]
    assert len(scroll_lines) >= 2


def test_project_roundtrip_and_python_codegen_exec_and_ruff(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project round-trips StudioProject; codegen passes ruff & exec."""
    _install_wave1_story_shims_if_needed(monkeypatch)

    res = _run_node_composer(
        tmp_path,
        """
        const templates = [
          'graphical_abstract',
          'talk_slide_16x9',
          'conference_poster',
          'comic_strip_3p',
          'vertical_explainer',
          'mechanism_storyboard',
          'lab_workflow',
        ];
        const pyScripts = {};
        const projects = {};
        for (const tmpl of templates) {
          const ratios =
            tmpl === 'comic_strip_3p' ? [0.9, 1.0, 1.25] : undefined;
          const s = new XMC.ComposerSessionJS({
            template: tmpl,
            frameless_punchline: tmpl === 'comic_strip_3p',
            col_ratios: ratios,
          });
          if (tmpl === 'conference_poster') {
            s.addNode({
              node_id: 'poster_logo_raster',
              kind: 'raster_import',
              name: 'Institute Crest',
              asset_id: 'crest_png',
              natural_w: 200,
              natural_h: 200,
              w_mm: 22,
              x_mm: 266,
              y_mm: 4,
            });
            s.updateNode('panel_poster_a', { preserve_physical_scale: false });
            s.saveComponentPreset('Saved Beret Author', 'char_poster_author');
          }
          const proj = XMC.toProjectCompositionJS(s);
          const restored = XMC.fromProjectCompositionJS(JSON.stringify(proj));
          projects[tmpl] = {
            proj,
            restoredNodeCount: restored.getNodes().length,
            origNodeCount: s.getNodes().length,
            restoredPresets: restored.listComponentPresets().map((p) => p.name),
            restoredW: restored.width_mm,
            restoredH: restored.height_mm,
          };
          pyScripts[tmpl] = XMC.compositionToPythonJS(s);
        }
        process.stdout.write(JSON.stringify({ projects, pyScripts }));
        """,
    )

    for tmpl, info in res["projects"].items():
        assert info["restoredNodeCount"] == info["origNodeCount"]
        assert info["restoredW"] == info["proj"]["composition"]["width_mm"]
        assert info["restoredH"] == info["proj"]["composition"]["height_mm"]

        # Validate Python StudioProject schema compatibility & disk round-trip
        py_proj = xm.StudioProject.from_dict(info["proj"])
        proj_path = tmp_path / f"{tmpl}.xkcdmc.json"
        xm.save_project(py_proj, proj_path)
        reloaded = xm.load_project(proj_path)
        assert reloaded.composition["template"] == tmpl
        assert reloaded.composition["width_mm"] == pytest.approx(
            info["restoredW"]
        )
        if tmpl == "conference_poster":
            assert "Saved Beret Author" in info["restoredPresets"]
            assert len(reloaded.raster_imports) == 1
            assert len(reloaded.gui_only_transforms) >= 2
            with pytest.warns(xm.ProjectReproducibilityWarning):
                py_from_io = xm.project_to_python(reloaded)
            assert "NOTE [GUI-ONLY OPERATION]:" in py_from_io

    # Verify every generated script passes <= 80-col + ruff E,W,F + live exec()
    for tmpl, script in res["pyScripts"].items():
        _assert_ruff_and_col80_clean(tmp_path, script, tmpl)
        if tmpl == "conference_poster":
            assert "# NOTE [GUI-ONLY OPERATION]:" in script
            assert "# NOTE [GUI-ONLY RASTER IMPORT]:" in script
        ns: dict[str, Any] = {}
        try:
            exec(compile(script, f"<composer_{tmpl}>", "exec"), ns)  # noqa: S102
            if tmpl in (
                "graphical_abstract",
                "talk_slide_16x9",
                "conference_poster",
            ):
                assert isinstance(ns.get("board"), xm.Board)
            elif tmpl == "comic_strip_3p":
                assert isinstance(ns.get("strip"), xm.ComicStrip)
            else:
                assert isinstance(ns.get("fig"), mfigure.Figure)
        finally:
            plt.close("all")


def test_python_authored_project_import_and_transactions(
    tmp_path: pathlib.Path,
) -> None:
    """Reconstructs Python-authored StudioProject and collapses drag txns."""
    nacl = xm.load_sample("nacl.cif")
    assert isinstance(nacl, xm.AtomsData)
    py_proj = xm.StudioProject(
        metadata=xm.ProjectMetadata(title="Python-Authored Board"),
        theme=xm.ProjectTheme(preset="talk_dark", precise_mode=True),
    )
    py_proj.add_structure_session("nacl", nacl)
    py_proj.add_scene(
        "sc_nacl",
        kind="structure_3d",
        title="NaCl Cell",
        source_id="nacl",
        plot_type="plot_crystal",
    )
    py_proj.add_raster_import(
        xm.RasterImportAsset(
            asset_id="ext_sem",
            name="SEM.png",
            width_px=300,
            height_px=200,
            locked_aspect=True,
        )
    )
    py_proj.composition = {
        "template": "talk_slide_16x9",
        "width_mm": 254.0,
        "height_mm": 143.0,
        "panels": [
            {
                "panel_id": "p_1",
                "scene_id": "sc_nacl",
                "x_mm": 12.0,
                "y_mm": 20.0,
                "w_mm": 90.0,
                "h_mm": 80.0,
                "label": "(a)",
            }
        ],
        "characters": [
            {
                "character": "beret",
                "pose": "cheer",
                "xy": [0.75, 0.25],
                "speech": "Imported from Python!",
            }
        ],
        "annotations": [
            {
                "subkind": "icon_prop",
                "icon_name": "flask",
                "x_mm": 120.0,
                "y_mm": 30.0,
                "w_mm": 20.0,
                "h_mm": 20.0,
            },
            {
                "subkind": "legend",
                "x_mm": 150.0,
                "y_mm": 30.0,
                "w_mm": 45.0,
                "h_mm": 22.0,
                "entries": [{"label": "NaCl", "color": "#56B4E9"}],
            },
            {
                "subkind": "text",
                "text": "Verified Badge",
                "badge": True,
                "x_mm": 150.0,
                "y_mm": 60.0,
                "w_mm": 40.0,
                "h_mm": 12.0,
            },
        ],
    }

    res = _run_node_composer(
        tmp_path,
        """
        const s = XMC.fromProjectCompositionJS(INP.project_json);
        const startCount = s.getNodes().length;

        // Multi-step drag inside transaction collapses into 1 undo step
        s.beginTransaction();
        s.moveNodes(['p_1'], 2, 0, { snap: false, smartGuides: false });
        s.moveNodes(['p_1'], 3, 0, { snap: false, smartGuides: false });
        s.moveNodes(['p_1'], 5, 0, { snap: false, smartGuides: false });
        s.commitTransaction();
        const xAfterTx = s.getNode('p_1').x_mm;
        s.undo();
        const xAfterSingleUndo = s.getNode('p_1').x_mm;

        // Cycle selection, forward/backward layer step & vertical distribute
        const cyc1 = s.cycleSelection(1);
        const cyc2 = s.cycleSelection(1);
        s.reorderLayer(['p_1'], 'forward');
        const idxFwd = s.getNodes().findIndex((n) => n.node_id === 'p_1');
        s.reorderLayer(['p_1'], 'backward');
        const idxBack = s.getNodes().findIndex((n) => n.node_id === 'p_1');

        const anns = s
          .getNodes()
          .filter((n) => n.kind === 'annotation')
          .map((n) => n.node_id);
        s.alignNodes(anns, 'center');
        s.distributeNodes(anns, 'vertical');

        const svg = XMC.exportCompositionSVGJS(s);
        process.stdout.write(JSON.stringify({
          startCount,
          preset: s.preset,
          precise: s.precise_mode,
          xAfterTx,
          xAfterSingleUndo,
          cycledDistinct: cyc1.node_id !== cyc2.node_id,
          idxFwd,
          idxBack,
          svg,
        }));
        """,
        payload={"project_json": py_proj.to_json()},
    )
    assert res["startCount"] == 6
    assert res["preset"] == "talk_dark"
    assert res["precise"] is True
    assert res["xAfterTx"] == pytest.approx(22.0)
    assert res["xAfterSingleUndo"] == pytest.approx(12.0)
    assert res["cycledDistinct"] is True
    assert res["idxFwd"] == 1
    assert res["idxBack"] == 0
    root_el = ET.fromstring(res["svg"])  # noqa: S314
    assert root_el.attrib["data-preset"] == "talk_dark"

