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
"""Milestone 4 studio_character_rig.js FK/Canvas/SVG & Character Atlas tests."""

from __future__ import annotations

import ast
import dataclasses
import json
import pathlib
import re
import shutil
import subprocess
from typing import Any
from xml.etree import ElementTree as ET

from matplotlib import pyplot as plt
import pytest

import xkcd_matchem as xm
from xkcd_matchem.style import theme


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_BOOK_DIR = _REPO_ROOT / "book"
_JS_RIG_PATH = (
    _REPO_ROOT
    / "src"
    / "xkcd_matchem"
    / "data"
    / "templates"
    / "studio_character_rig.js"
)
_CATALOG_JSON_PATH = (
    _REPO_ROOT / "src" / "xkcd_matchem" / "data" / "storytelling_catalog.json"
)

ALL_17_CHARACTERS: tuple[str, ...] = (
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
    "engineer",
    "technician",
    "reviewer",
    "presenter",
    "audience_member",
    "spectroscopist",
    "safety_lead",
)

ROLE_ALIASES: tuple[str, ...] = ("theorist", "experimentalist")

REQUIRED_20_PROPS: tuple[str, ...] = (
    "pointer",
    "laser_pointer",
    "flask",
    "beaker",
    "test_tube",
    "pipette",
    "sample_vial",
    "microscope",
    "molecular_model",
    "crystal_sample",
    "laptop",
    "monitor",
    "paper",
    "notebook",
    "clipboard",
    "whiteboard",
    "presentation_screen",
    "server_rack",
    "coffee_mug",
    "chalk",
    "magnifying_glass",
)

REQUIRED_16_PLUS_ICONS: tuple[str, ...] = (
    "flask",
    "beaker",
    "atom",
    "molecule",
    "benzene",
    "crystal",
    "graphene",
    "battery",
    "catalyst",
    "magnet",
    "photon",
    "xrd",
    "thermometer",
    "flame",
    "dft",
    "neural_net",
    "pipette",
    "microscope",
)


def _require_node() -> str:
    """Locates the Node.js binary for executing studio_character_rig.js."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(candidate).is_file():
            return candidate
    pytest.skip("Node.js runtime not available")
    raise AssertionError("unreachable")


def _run_node_rig(
    tmp_path: pathlib.Path,
    script_body: str,
    payload: dict[str, Any] | None = None,
    name: str = "rig_driver.js",
) -> dict[str, Any]:
    """Executes a Node test script against studio_character_rig.js."""
    node_bin = _require_node()
    driver_file = tmp_path / name
    payload_file = tmp_path / f"{name}.json"
    payload_file.write_text(json.dumps(payload or {}), encoding="utf-8")
    full_js = (
        f"const fs = require('fs');\n"
        f"const XMR = require({json.dumps(str(_JS_RIG_PATH))});\n"
        f"const INP = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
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


def test_js_rig_exports_window_catalog_injection_and_schema(
    tmp_path: pathlib.Path,
) -> None:
    """XMCharacterRig exposes full API and honors window catalog injection."""
    script = """
    const cat = XMR.getCatalogJS();
    globalThis.XM_STORYTELLING_CATALOG = Object.assign({}, cat, {
      schema_version: '1.0-injected'
    });
    const injected = XMR.getCatalogJS();
    delete globalThis.XM_STORYTELLING_CATALOG;
    const out = {
      hasGlobal: Boolean(globalThis.XMCharacterRig === XMR),
      injectedVersion: injected.schema_version,
      characters: Object.keys(cat.characters),
      hairstyles: Object.keys(cat.hairstyles),
      accessories: Object.keys(cat.accessories),
      clothing: Object.keys(cat.clothing),
      poses: Object.keys(cat.poses),
      expressions: Object.keys(cat.expressions),
      props: Object.keys(cat.props),
      icons: Object.keys(cat.icons),
    };
    process.stdout.write(JSON.stringify(out));
    """
    res = _run_node_rig(tmp_path, script)
    assert res["hasGlobal"] is True
    assert res["injectedVersion"] == "1.0-injected"
    assert set(ALL_17_CHARACTERS).issubset(set(res["characters"]))
    assert len(res["hairstyles"]) >= 8
    assert len(res["accessories"]) >= 8
    assert len(res["clothing"]) >= 6
    assert len(res["poses"]) >= 22
    assert len(res["expressions"]) >= 10
    assert set(REQUIRED_20_PROPS).issubset(set(res["props"]))
    assert set(REQUIRED_16_PLUS_ICONS).issubset(set(res["icons"]))


def test_js_fk_kinematics_limb_lengths_mirror_and_prop_grip(
    tmp_path: pathlib.Path,
) -> None:
    """FK solver preserves segment lengths, facing mirror, and +28 deg grip."""
    script = """
    const cat = XMR.getCatalogJS();
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const allIds = [...INP.chars, ...INP.aliases];
    const poseIds = Object.keys(cat.poses);
    let maxLenErr = 0;

    for (const cid of allIds) {
      const rig = XMR.solveCharacterKinematicsJS({
        character: cid,
        pose: 'stand',
        expression: 'neutral',
      });
      maxLenErr = Math.max(
        maxLenErr,
        Math.abs(dist(rig.hip, rig.neck) - 0.38),
        Math.abs(dist(rig.neck, rig.headCenter) - 0.12),
        Math.abs(dist(rig.shoulder, rig.leftElbow) - 0.17),
        Math.abs(dist(rig.leftElbow, rig.leftHand) - 0.16),
        Math.abs(dist(rig.shoulder, rig.rightElbow) - 0.17),
        Math.abs(dist(rig.rightElbow, rig.rightHand) - 0.16),
        Math.abs(dist(rig.hip, rig.leftKnee) - 0.20),
        Math.abs(dist(rig.leftKnee, rig.leftFoot) - 0.19),
        Math.abs(dist(rig.hip, rig.rightKnee) - 0.20),
        Math.abs(dist(rig.rightKnee, rig.rightFoot) - 0.19)
      );
    }

    for (const pid of poseIds) {
      const rRight = XMR.solveCharacterKinematicsJS({
        character: 'ponytail',
        pose: pid,
        facing: 'right',
        prop: 'pointer',
      });
      const rLeft = XMR.solveCharacterKinematicsJS({
        character: 'ponytail',
        pose: pid,
        facing: 'left',
        prop: 'pointer',
      });
      maxLenErr = Math.max(
        maxLenErr,
        Math.abs(rRight.rightHand[0] + rLeft.rightHand[0]),
        Math.abs(rRight.rightHand[1] - rLeft.rightHand[1]),
        Math.abs(rRight.headCenter[0] + rLeft.headCenter[0]),
        Math.abs(dist(rRight.shoulder, rRight.rightElbow) - 0.17),
        Math.abs(dist(rRight.rightElbow, rRight.rightHand) - 0.16)
      );
    }

    const thinkRig = XMR.solveCharacterKinematicsJS({ pose: 'think' });
    const ptrRig = XMR.solveCharacterKinematicsJS({
      character: 'megan',
      pose: 'point',
      prop: 'pointer',
    });
    const propInfo = ptrRig.props.right;
    const gripDelta = Math.abs(
      propInfo.worldAngleDeg - propInfo.forearmAngleDeg
    );

    const allPropsChecked = [];
    for (const propName of INP.props) {
      const pr = XMR.solveCharacterKinematicsJS({
        character: 'researcher',
        pose: 'hold_both',
        left_prop: propName,
        right_prop: propName,
      });
      allPropsChecked.push(
        Boolean(pr.props.left && pr.props.right && pr.boundingBox.width > 0.2)
      );
    }

    process.stdout.write(JSON.stringify({
      maxLenErr,
      thinkHand: thinkRig.rightHand,
      thinkNeck: thinkRig.neck,
      gripOffsetDeg: propInfo.gripOffsetDeg,
      gripDelta,
      bbox: ptrRig.boundingBox,
      allPropsOk: allPropsChecked.every(Boolean),
    }));
    """
    res = _run_node_rig(
        tmp_path,
        script,
        {
            "chars": list(ALL_17_CHARACTERS),
            "aliases": list(ROLE_ALIASES),
            "props": list(REQUIRED_20_PROPS),
        },
    )
    assert res["maxLenErr"] < 1e-12
    # Think hand sits cleanly at chin (~0.09, 0.78), well clear of neck x=0
    assert 0.06 <= res["thinkHand"][0] <= 0.13
    assert 0.75 <= res["thinkHand"][1] <= 0.82
    # Pointer prop mounts at +28 deg grip offset (never collinear 0 deg!)
    assert res["gripOffsetDeg"] == pytest.approx(28.0)
    assert res["gripDelta"] == pytest.approx(28.0, abs=1e-6)
    assert res["bbox"]["maxX"] > 0.45
    assert res["allPropsOk"] is True


def test_js_contour_aware_speech_routing_avoids_head_beret_and_pointer(
    tmp_path: pathlib.Path,
) -> None:
    """Speech router emits 0.18H-0.40H ticks clearing beret and pointer."""
    script = """
    const segIntersect = (a, b, c, d) => {
      const orient = (p, q, r) =>
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
      const o1 = orient(a, b, c);
      const o2 = orient(a, b, d);
      const o3 = orient(c, d, a);
      const o4 = orient(c, d, b);
      return o1 * o2 < -1e-9 && o3 * o4 < -1e-9;
    };
    const ptSegDist = (p, a, b) => {
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const l2 = dx * dx + dy * dy;
      if (l2 <= 1e-12) return Math.hypot(p[0] - a[0], p[1] - a[1]);
      const num = (p[0] - a[0]) * dx + (p[1] - a[1]) * dy;
      const t = Math.max(0, Math.min(1, num / l2));
      return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
    };

    const cases = [
      {
        character: 'beret',
        pose: 'stand',
        prop: null,
        facing: 'right',
      },
      {
        character: 'beret',
        pose: 'point_up',
        prop: 'pointer',
        facing: 'right',
      },
      {
        character: 'beret',
        pose: 'point',
        prop: 'laser_pointer',
        facing: 'left',
      },
      {
        character: 'presenter',
        pose: 'present',
        prop: 'pointer',
        expression: 'eureka',
      },
      {
        character: 'safety_lead',
        pose: 'cheer',
        prop: 'clipboard',
        expression: 'excited',
      },
    ];

    const reports = [];
    for (const spec of cases) {
      const rig = XMR.solveCharacterKinematicsJS(spec);
      const lineCallout = XMR.routeSpeechCalloutJS(rig, {
        text: 'Transition state barrier drops by 0.42 eV!',
        kind: 'line',
      });
      const len = lineCallout.leader.length;
      const a = lineCallout.leader.start;
      const b = lineCallout.leader.end;
      const headClear = ptSegDist(rig.headCenter, a, b) - rig.headRadius;

      let hitsObstacle = false;
      for (const prim of [...rig.headwearPrimitives, ...rig.propPrimitives]) {
        if (prim.kind === 'polyline' && Array.isArray(prim.points)) {
          for (let i = 0; i + 1 < prim.points.length; i += 1) {
            if (segIntersect(a, b, prim.points[i], prim.points[i + 1])) {
              hitsObstacle = true;
            }
          }
        }
      }
      reports.push({
        len,
        headClear,
        hitsObstacle,
        unsketched: lineCallout.unsketchedFrame,
      });
    }

    const baseRig = XMR.solveCharacterKinematicsJS({ character: 'cueball' });
    const speechBox = XMR.routeSpeechCalloutJS(baseRig, {
      text: 'Boxed!',
      kind: 'speech',
    });
    const thoughtBox = XMR.routeSpeechCalloutJS(baseRig, {
      text: 'Hmm...',
      kind: 'thought',
    });
    const narrBox = XMR.routeSpeechCalloutJS(baseRig, {
      text: 'Meanwhile in reciprocal space...',
      kind: 'narration',
    });

    process.stdout.write(JSON.stringify({
      reports,
      thoughtDots: thoughtBox.thoughtBubbles.length,
      speechKind: speechBox.kind,
      narrHasLeader: narrBox.leader !== null,
    }));
    """
    res = _run_node_rig(tmp_path, script)
    for rep in res["reports"]:
        assert 0.18 <= rep["len"] <= 0.40
        assert rep["headClear"] >= 0.02
        assert rep["hitsObstacle"] is False
        assert rep["unsketched"] is True
    assert res["thoughtDots"] == 2
    assert res["speechKind"] == "speech"
    assert res["narrHasLeader"] is False


def test_js_canvas_and_standalone_svg_across_all_9_presets(
    tmp_path: pathlib.Path,
) -> None:
    """Canvas 2D & standalone XML-valid SVG honor all 9 presets & precise."""
    presets = [
        "classic",
        "notebook",
        "poster",
        "minimal",
        "dark_chalk",
        "blueprint",
        "talk_16x9",
        "talk_dark",
        "graphical_abstract",
    ]
    expected_sw = {
        name: dataclasses.asdict(theme.stroke_weights(name))
        if hasattr(theme.stroke_weights(name), "__dataclass_fields__")
        else {}
        for name in presets
    }
    script = """
    function makeMockCtx() {
      const ops = [];
      return {
        ops,
        save() { ops.push(['save']); },
        restore() { ops.push(['restore']); },
        beginPath() { ops.push(['beginPath']); },
        closePath() { ops.push(['closePath']); },
        moveTo(x, y) { ops.push(['moveTo', x, y]); },
        lineTo(x, y) { ops.push(['lineTo', x, y]); },
        quadraticCurveTo(cx, cy, x, y) { ops.push(['quad', cx, cy, x, y]); },
        arc(x, y, r) { ops.push(['arc', x, y, r]); },
        ellipse(x, y, rx, ry, rot) {
          ops.push(['ellipse', x, y, rx, ry, rot]);
        },
        fill() { ops.push(['fill', this.fillStyle]); },
        stroke() { ops.push(['stroke', this.strokeStyle, this.lineWidth]); },
        fillText(t, x, y) {
          ops.push(['text', t, x, y, this.fillStyle, this.font]);
        },
        setLineDash(d) { ops.push(['dash', d.length]); },
      };
    }

    const rig = XMR.solveCharacterKinematicsJS({
      character: 'spectroscopist',
      pose: 'operate_lab',
      expression: 'eureka',
      left_prop: 'flask',
      right_prop: 'pipette',
    });

    const ctxSketch = makeMockCtx();
    XMR.renderCharacterCanvasJS(
      ctxSketch,
      rig,
      { x: 160, y: 240, heightPx: 150, speech: 'E_g = 1.82 eV & clean!' },
      { preset: 'classic', precise: false }
    );

    const ctxPrecise = makeMockCtx();
    XMR.renderCharacterCanvasJS(
      ctxPrecise,
      rig,
      { x: 160, y: 240, heightPx: 150, speech: 'E_g = 1.82 eV & clean!' },
      { preset: 'classic', precise: true }
    );

    const arcOpsPrecise = ctxPrecise.ops.filter((o) => o[0] === 'arc');
    const lineToSketch = ctxSketch.ops.filter((o) => o[0] === 'lineTo').length;
    const lineToPrecise = ctxPrecise.ops.filter(
      (o) => o[0] === 'lineTo'
    ).length;

    let iconDrawCount = 0;
    for (const ic of INP.icons) {
      const icCtx = makeMockCtx();
      XMR.renderIconCanvasJS(
        icCtx,
        ic,
        { x: 48, y: 48, sizePx: 60 },
        { preset: 'dark_chalk', precise: false }
      );
      if (icCtx.ops.length > 5) iconDrawCount += 1;
    }

    const svgs = {};
    const swByPreset = {};
    const contrastByPreset = {};
    for (const pName of INP.presets) {
      const tCtx = XMR.resolveThemeContextJS({ preset: pName });
      swByPreset[pName] = tCtx.sw;
      contrastByPreset[pName] = XMR.wcagContrastRatioJS(tCtx.ink, tCtx.bg);
      svgs[pName] = XMR.exportStandaloneCharacterSVGJS(
        {
          character: 'beret',
          pose: 'point',
          expression: 'curious',
          prop: 'pointer',
          speech: 'ΔG < 0 & k_B T > "ħω"?',
        },
        null,
        { preset: pName, precise: pName === 'minimal' }
      );
    }

    process.stdout.write(JSON.stringify({
      sketchMoreSegments: lineToSketch > lineToPrecise,
      preciseHeadRadiusPx: Math.max(...arcOpsPrecise.map((o) => o[3])),
      iconDrawCount,
      svgs,
      swByPreset,
      contrastByPreset,
    }));
    """
    res = _run_node_rig(
        tmp_path,
        script,
        {"presets": presets, "icons": list(REQUIRED_16_PLUS_ICONS)},
    )
    assert res["sketchMoreSegments"] is True
    # Head radius is isotropically 0.12 * 150 = 18.0 px regardless of canvas
    assert res["preciseHeadRadiusPx"] == pytest.approx(18.0)
    assert res["iconDrawCount"] == len(REQUIRED_16_PLUS_ICONS)

    for p_name in presets:
        assert res["contrastByPreset"][p_name] >= 4.5
        if expected_sw[p_name]:
            assert res["swByPreset"][p_name] == expected_sw[p_name]
        svg_str = res["svgs"][p_name]
        root_el = ET.fromstring(svg_str)  # noqa: S314
        assert root_el.tag.endswith("svg")
        assert "Patrick Hand" in svg_str
        assert f'data-preset="{p_name}"' in svg_str


def test_python_vs_js_fk_joint_parity_sub_1e9(
    tmp_path: pathlib.Path,
) -> None:
    """Python and JS FK solvers match joint coordinates to < 1e-9."""
    poses = xm.list_poses()
    exprs = xm.list_expressions()
    cases: list[dict[str, Any]] = []
    for idx, cid in enumerate((*ALL_17_CHARACTERS, *ROLE_ALIASES)):
        cases.append(
            {
                "character": cid,
                "pose": poses[idx % len(poses)],
                "expression": exprs[idx % len(exprs)],
                "facing": "left" if idx % 2 else "right",
                "flip": idx % 5 == 0,
                "prop": REQUIRED_20_PROPS[idx % len(REQUIRED_20_PROPS)],
            }
        )
    for pose_id in (*poses, "celebrate"):
        cases.append(
            {
                "character": "ponytail",
                "pose": pose_id,
                "expression": "curious" if pose_id == "think" else "neutral",
                "facing": "right",
                "prop": "pointer",
            }
        )
    cases.append(
        {
            "character": "spectroscopist",
            "pose": "operate_lab",
            "expression": "exhausted",
            "facing": "left",
            "left_prop": "flask",
            "right_prop": "pipette",
            "joints": {
                "torso_lean_deg": 7.5,
                "head_tilt_deg": -3.25,
                "right_shoulder_deg": 64.0,
                "right_elbow_deg": 28.5,
                "left_leg": [-22.0, 14.0],
            },
        }
    )

    py_joints_list = [
        xm.solve_character_kinematics(**spec).joints for spec in cases
    ]
    script = """
    const out = INP.cases.map(
      (spec) => XMR.solveCharacterKinematicsJS(spec).joints
    );
    process.stdout.write(JSON.stringify({ joints: out }));
    """
    js_res = _run_node_rig(tmp_path, script, {"cases": cases})["joints"]
    max_diff = 0.0
    for py_j, js_j in zip(py_joints_list, js_res, strict=True):
        for key, py_xy in py_j.items():
            js_xy = js_j[key]
            err = max(
                abs(float(py_xy[0]) - float(js_xy[0])),
                abs(float(py_xy[1]) - float(js_xy[1])),
            )
            max_diff = max(max_diff, err)
            assert err < 1e-9, (
                f"Joint {key} parity error {err}: {py_xy} vs {js_xy}"
            )
    assert max_diff < 1e-12


def test_js_character_to_python_snippet_pep8_and_exec(
    tmp_path: pathlib.Path,
) -> None:
    """Python codegen helper emits <=80-col PEP-8 draw_stick_scientist code."""
    script = """
    const classicCode = XMR.characterToPythonSnippetJS(
      {
        character: 'megan',
        xy: [0.42, 0.14],
        size: 0.36,
        pose: 'point',
        facing: 'left',
        prop: 'pointer',
        speech:
          'Long mechanistic explanation showing how outward-normal clearance ' +
          'and +28 degree pointer grip prevent overlapping ink strokes!',
      },
      { preset: 'dark_chalk', precise: true }
    );
    const extendedCode = XMR.characterToPythonSnippetJS(
      {
        character: 'spectroscopist',
        xy: [0.55, 0.12],
        pose: 'operate_lab',
        expression: 'eureka',
        hair: 'top_bun',
        accessory: 'safety_goggles',
        clothing: 'lab_coat',
        left_prop: 'flask',
        right_prop: 'pipette',
        joints: {
          torso_lean_deg: 3.5,
          head_tilt_deg: 6.0,
          right_arm: [64.0, 28.0],
        },
        speech: 'Two-handed titration & custom FK joints!',
      },
      { preset: 'blueprint' }
    );
    process.stdout.write(JSON.stringify({ classicCode, extendedCode }));
    """
    res = _run_node_rig(tmp_path, script)
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        cand = pathlib.Path("/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff")
        if cand.is_file():
            ruff_bin = str(cand)

    for idx, code in enumerate((res["classicCode"], res["extendedCode"])):
        assert "xm.draw_stick_scientist(" in code
        lines = code.splitlines()
        assert lines
        for lineno, line in enumerate(lines, start=1):
            assert len(line) <= 80, (
                f"Snippet {idx} line {lineno} > 80 cols ({len(line)}): {line}"
            )
        ast.parse(code)
        if ruff_bin is not None:
            py_file = tmp_path / f"snippet_{idx}.py"
            py_file.write_text(code + "\n", encoding="utf-8")
            subprocess.run(  # noqa: S603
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
                check=True,
                capture_output=True,
                text=True,
            )

    # Execute classic snippet directly in Matplotlib
    ns: dict[str, Any] = {}
    exec(res["classicCode"], ns)  # noqa: S102
    assert "fig" in ns
    plt.close(ns["fig"])


def test_real_storytelling_catalog_integration_when_present(
    tmp_path: pathlib.Path,
) -> None:
    """Consumes storytelling_catalog.json 1:1 once merged on disk."""
    if not _CATALOG_JSON_PATH.is_file():
        return
    catalog_data = json.loads(_CATALOG_JSON_PATH.read_text(encoding="utf-8"))
    script = """
    const cat = INP.catalog;
    const charIds = Object.keys(cat.characters);
    const poseIds = Object.keys(cat.poses);
    let solvedCount = 0;
    for (const cid of charIds) {
      const rig = XMR.solveCharacterKinematicsJS(
        { character: cid, pose: poseIds[0] },
        cat
      );
      if (rig.primitives.length >= 5 && rig.boundingPoints.length >= 16) {
        solvedCount += 1;
      }
    }
    const svg = XMR.exportStandaloneCharacterSVGJS(
      { character: charIds[0], pose: poseIds[0], speech: 'Merged catalog!' },
      cat,
      { preset: 'classic' }
    );
    process.stdout.write(JSON.stringify({
      expected: charIds.length,
      solvedCount,
      svg,
    }));
    """
    res = _run_node_rig(tmp_path, script, {"catalog": catalog_data})
    assert res["solvedCount"] == res["expected"]
    ET.fromstring(res["svg"])  # noqa: S314


def test_character_atlas_docs_toc_gallery_and_mobile_tables() -> None:
    """Character atlas docs, _toc.yml, gallery.md & API pages meet M4 UX."""
    toc_text = (_BOOK_DIR / "_toc.yml").read_text(encoding="utf-8")
    gal_idx = toc_text.index("- file: gallery")
    atlas_idx = toc_text.index("- file: character_atlas")
    play_idx = toc_text.index("- file: playground")
    assert gal_idx < atlas_idx < play_idx

    atlas_path = _BOOK_DIR / "character_atlas.md"
    assert atlas_path.is_file()
    atlas_text = atlas_path.read_text(encoding="utf-8")

    # Zero Markdown image duplicates into _images/; lazy HTML <img> required
    for md_name in ("character_atlas.md", "gallery.md"):
        content = (_BOOK_DIR / md_name).read_text(encoding="utf-8")
        md_imgs = re.findall(r"!\[[^\]]*\]\(_static/gallery/[^)]+\)", content)
        assert not md_imgs, f"{md_name} must not use Markdown gallery images"
        img_tags = re.findall(
            r"<img\b[^>]*src=\"_static/gallery/[^\"]+\"[^>]*>",
            content,
        )
        assert img_tags
        for tag in img_tags:
            assert 'loading="lazy"' in tag
            assert 'decoding="async"' in tag
            assert 'alt="' in tag

    assert "_static/gallery/character_atlas.png" in atlas_text
    assert "_static/gallery/xkcd_comics_and_stickmen.png" in atlas_text
    gallery_text = (_BOOK_DIR / "gallery.md").read_text(encoding="utf-8")
    assert "_static/gallery/character_atlas.png" in gallery_text
    assert "character_atlas.md" in gallery_text

    # Verify all 17 character IDs, aliases, 20+ props, and 16+ icons documented
    for cid in (*ALL_17_CHARACTERS, *ROLE_ALIASES):
        assert f"`{cid}`" in atlas_text, f"Missing character {cid} in atlas"
    for pid in REQUIRED_20_PROPS:
        assert f"`{pid}`" in atlas_text, f"Missing prop {pid} in atlas"
    for iid in REQUIRED_16_PLUS_ICONS:
        assert f"`{iid}`" in atlas_text, f"Missing icon {iid} in atlas"

    # Provenance & licensing disclosures
    assert "Apache License 2.0" in atlas_text
    assert "Patrick Hand" in atlas_text
    assert "SIL Open Font License 1.1" in atlas_text
    assert "XM_COMMERCIAL_SAFE=1" in atlas_text

    # All Python examples in character_atlas.md must obey <= 80 cols & AST-parse
    py_blocks = re.findall(r"```python\n(.*?)```", atlas_text, re.S)
    assert len(py_blocks) >= 3
    for blk in py_blocks:
        ast.parse(blk)
        for line in blk.splitlines():
            assert len(line) <= 80, f"Code block line > 80 cols: {line}"

    # Mobile 320px table safety: no unbroken code token > 34 chars in table rows
    for line in atlas_text.splitlines():
        if line.lstrip().startswith("|"):
            for code_tok in re.findall(r"`([^`]+)`", line):
                if " " not in code_tok and "(" not in code_tok:
                    assert len(code_tok) <= 34, (
                        f"Unbreakable table token for 320px phones: {code_tok}"
                    )

    # API reference pages cover M4 Python & JS rig symbols
    api_render = (_BOOK_DIR / "reference" / "api_render.md").read_text(
        encoding="utf-8"
    )
    api_layout = (_BOOK_DIR / "reference" / "api_layout.md").read_text(
        encoding="utf-8"
    )
    for sym in (
        "CharacterSpec",
        "solve_character_kinematics",
        "export_character_svg",
        "plot_character_atlas",
        "XMCharacterRig",
        "solveCharacterKinematicsJS",
        "characterToPythonSnippetJS",
    ):
        assert sym in api_render
    for sym in (
        "draw_stick_scientist",
        "ComicStrip",
        "create_mechanism_comic",
        "col_ratios",
    ):
        assert sym in api_layout
