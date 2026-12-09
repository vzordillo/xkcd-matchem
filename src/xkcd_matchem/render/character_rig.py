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
"""Declarative JSON vector character/prop catalog, 7-joint FK rig & renderer."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import html
import json
import math
import pathlib
from typing import Any

from matplotlib import axes as maxes
from matplotlib import figure as mfigure
from matplotlib import patches as mpatches
import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.render import _character_draw
from xkcd_matchem.style import theme


IsotropicCharacterTransform = _character_draw.IsotropicCharacterTransform
_CATALOG_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "data" / "storytelling_catalog.json"
)
_PATRICK_HAND_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "data" / "fonts" / "PatrickHand-Regular.ttf"
)


@functools.lru_cache(maxsize=1)
def _patrick_hand_font_face_css() -> str:
    """Returns cached ``@font-face`` CSS embedding ``Patrick Hand`` TTF."""
    if not _PATRICK_HAND_PATH.is_file():
        return ""
    b64 = base64.b64encode(_PATRICK_HAND_PATH.read_bytes()).decode("ascii")
    return (
        "@font-face {"
        " font-family: 'Patrick Hand';"
        " font-style: normal; font-weight: 400;"
        f" src: url('data:font/ttf;base64,{b64}') format('truetype');"
        " }"
    )


@functools.lru_cache(maxsize=1)
def load_storytelling_catalog() -> dict[str, Any]:
    """Loads and caches ``data/storytelling_catalog.json`` (schema v1.0)."""
    loaded: dict[str, Any] = json.loads(_CATALOG_PATH.read_text("utf-8"))
    return loaded


def list_characters() -> tuple[str, ...]:
    """Returns canonical character archetype and scientific role identifiers."""
    return tuple(load_storytelling_catalog()["characters"].keys())


def list_poses() -> tuple[str, ...]:
    """Returns canonical 7-joint forward-kinematics pose names."""
    return tuple(load_storytelling_catalog()["poses"].keys())


def list_expressions() -> tuple[str, ...]:
    """Returns canonical character expression and exterior emote names."""
    return tuple(load_storytelling_catalog()["expressions"].keys())


def list_props() -> tuple[str, ...]:
    """Returns canonical handheld and stage scientific prop identifiers."""
    return tuple(load_storytelling_catalog()["props"].keys())


@dataclasses.dataclass(frozen=True)
class CharacterSpec:
    """Declarative specification for an articulated stick-scientist instance."""

    character: str = "cueball"
    pose: str = "stand"
    expression: str = "neutral"
    emote: str | None = None
    facing: str = "right"
    flip: bool = False
    hair: str | None = None
    accessory: str | None = None
    clothing: str | None = None
    prop: str | None = None
    left_prop: str | None = None
    right_prop: str | None = None
    joints: Mapping[str, Any] | None = None
    proportions: Mapping[str, float] | None = None
    accent_color: str | None = None


@dataclasses.dataclass(frozen=True)
class SolvedCharacterRig:
    """Solved 2D joint coordinates, transformed primitives, and contours."""

    spec: CharacterSpec
    hip: tuple[float, float]
    neck: tuple[float, float]
    head_center: tuple[float, float]
    left_elbow: tuple[float, float]
    left_hand: tuple[float, float]
    right_elbow: tuple[float, float]
    right_hand: tuple[float, float]
    left_knee: tuple[float, float]
    left_foot: tuple[float, float]
    right_knee: tuple[float, float]
    right_foot: tuple[float, float]
    primitives: tuple[dict[str, Any], ...]
    bounding_points: np.ndarray
    metadata: dict[str, Any]

    @property
    def shoulder(self) -> tuple[float, float]:
        """Returns 2D shoulder attachment point ``(x, y)`` along the torso."""
        val: tuple[float, float] = self.metadata["shoulder"]
        return val

    @property
    def head_radius(self) -> float:
        """Returns circular head radius in normalized figure-height units."""
        return float(self.metadata["head_radius"])

    @property
    def facing_sign(self) -> float:
        """Returns ``+1.0`` when facing right, ``-1.0`` when facing left."""
        return float(self.metadata["facing_sign"])

    @property
    def joints(self) -> dict[str, tuple[float, float]]:
        """Returns dictionary of all solved 2D skeleton joint coordinates."""
        return {
            "hip": self.hip, "shoulder": self.shoulder, "neck": self.neck,
            "head_center": self.head_center, "left_elbow": self.left_elbow,
            "left_hand": self.left_hand, "right_elbow": self.right_elbow,
            "right_hand": self.right_hand, "left_knee": self.left_knee,
            "left_foot": self.left_foot, "right_knee": self.right_knee,
            "right_foot": self.right_foot,
        }

    @property
    def joint_angles(self) -> dict[str, Any]:
        """Returns resolved FK limb and prop attachment angles in degrees."""
        angles: dict[str, Any] = self.metadata["joint_angles"]
        return angles

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Returns ``(xmin, ymin, xmax, ymax)`` of ``bounding_points``."""
        bounds: tuple[float, float, float, float] = self.metadata["bbox"]
        return bounds


@dataclasses.dataclass
class RoutedSpeechCalloutMPL:
    """Matplotlib artists and local geometry for a contour-routed callout."""

    kind: str
    text_artist: Any
    leader_artist: Any | None
    frame_artists: tuple[Any, ...]
    box_bounds_local: tuple[float, float, float, float]
    leader_segment_local: tuple[tuple[float, float], tuple[float, float]] | None


@dataclasses.dataclass
class RenderedCharacterMPL:
    """Result handle returned by ``render_character_mpl``."""

    rig: SolvedCharacterRig
    transform: IsotropicCharacterTransform
    head_patch: mpatches.Ellipse
    artists: tuple[Any, ...]
    speech_callout: RoutedSpeechCalloutMPL | None = None


def _resolve_spec_config(
    spec: CharacterSpec, catalog: Mapping[str, Any]
) -> dict[str, Any]:
    als = catalog["aliases"]

    def _rk(raw: str, sec: str, label: str) -> str:
        clean = raw.strip().lower()
        key = als.get(sec, {}).get(clean, clean)
        if key not in catalog[sec]:
            avail = ", ".join(sorted(catalog[sec].keys()))
            raise exceptions.StyleError(
                f"Unsupported {label} {raw!r}. Available: {avail}"
            )
        return str(key)

    ck = _rk(spec.character, "characters", "character")
    cent = catalog["characters"][ck]
    eraw = (
        spec.emote
        if (spec.expression.strip().lower() == "neutral" and spec.emote)
        else spec.expression
    )
    fraw = spec.facing.strip().lower()
    if fraw not in ("right", "left"):
        raise exceptions.StyleError(
            f"Unsupported facing {spec.facing!r}. Use 'right' or 'left'."
        )
    pr_raw = spec.right_prop if spec.right_prop is not None else spec.prop
    pr_k = _rk(pr_raw, "props", "prop") if pr_raw is not None else None
    pl_k = (
        _rk(spec.left_prop, "props", "prop")
        if spec.left_prop is not None else None
    )
    psc = {**cent.get("proportions", {}), **(spec.proportions or {})}
    p_acc = catalog["props"][pr_k].get("default_accent") if pr_k else None
    return {
        "char": ck, "pose": _rk(spec.pose, "poses", "pose"),
        "expr": _rk(eraw, "expressions", "expression"),
        "sign": -1.0 if (fraw == "left") ^ bool(spec.flip) else 1.0,
        "hair": _rk(spec.hair or cent["hair"], "hairstyles", "hairstyle"),
        "acc": _rk(
            spec.accessory or cent["accessory"], "accessories", "accessory"
        ),
        "cloth": _rk(
            spec.clothing or cent["clothing"], "clothing", "clothing"
        ),
        "prop_r": pr_k, "prop_l": pl_k,
        "t_scale": float(psc.get("torso_scale", 1.0)),
        "l_scale": float(psc.get("limb_scale", 1.0)),
        "h_scale": float(psc.get("head_scale", 1.0)),
        "accent": spec.accent_color
        or str(p_acc or cent.get("default_accent", "#0072B2")),
    }


def _resolve_joint_angles(
    base_pose: Mapping[str, Any], expr_entry: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    torso = float(base_pose["torso_lean_deg"]) + float(
        expr_entry.get("torso_lean_delta_deg", 0.0)
    )
    head = float(base_pose["head_tilt_deg"]) + float(
        expr_entry.get("head_tilt_delta_deg", 0.0)
    )
    limbs = {
        k: [float(base_pose[k][0]), float(base_pose[k][1])]
        for k in ("left_arm", "right_arm", "left_leg", "right_leg")
    }
    if overrides:
        torso = float(overrides.get("torso_lean_deg", torso))
        head = float(overrides.get("head_tilt_deg", head))
        for k, arr in limbs.items():
            if k in overrides:
                arr[0], arr[1] = float(overrides[k][0]), float(overrides[k][1])
        for s_key, k_limb, idx in (
            ("left_shoulder_deg", "left_arm", 0),
            ("left_elbow_deg", "left_arm", 1),
            ("right_shoulder_deg", "right_arm", 0),
            ("right_elbow_deg", "right_arm", 1),
            ("left_hip_deg", "left_leg", 0),
            ("left_knee_deg", "left_leg", 1),
            ("right_hip_deg", "right_leg", 0),
            ("right_knee_deg", "right_leg", 1),
        ):
            if s_key in overrides:
                limbs[k_limb][idx] = float(overrides[s_key])
    return {
        "torso_lean_deg": torso, "head_tilt_deg": head,
        "left_arm": (limbs["left_arm"][0], limbs["left_arm"][1]),
        "right_arm": (limbs["right_arm"][0], limbs["right_arm"][1]),
        "left_leg": (limbs["left_leg"][0], limbs["left_leg"][1]),
        "right_leg": (limbs["right_leg"][0], limbs["right_leg"][1]),
    }


def _rot_pt(
    x: float, y: float, origin: tuple[float, float],
    ccw_deg: float, scale: float, sign: float,
) -> tuple[float, float]:
    rad = math.radians(ccw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ux = origin[0] + (x * scale) * ca - (y * scale) * sa
    uy = origin[1] + (x * scale) * sa + (y * scale) * ca
    return (round(ux * sign, 6), round(uy, 6))


def _transform_primitive(
    prim: Mapping[str, Any], origin_u: tuple[float, float],
    ccw_deg: float, scale: float, sign: float, layer: str,
) -> dict[str, Any]:
    out = {**prim, "layer": layer}
    kind = str(prim["kind"])
    if kind in ("circle", "ellipse", "arc"):
        out["cx"], out["cy"] = _rot_pt(
            float(prim["cx"]), float(prim["cy"]), origin_u, ccw_deg, scale, sign
        )
        if kind == "circle":
            out["r"] = round(float(prim["r"]) * scale, 6)
        else:
            out["rx"] = round(float(prim["rx"]) * scale, 6)
            out["ry"] = round(float(prim["ry"]) * scale, 6)
            if kind == "ellipse":
                ang = float(prim.get("angle_deg", 0.0)) + ccw_deg
                out["angle_deg"] = round(-ang if sign < 0.0 else ang, 4)
            else:
                t1 = float(prim["theta1"]) + ccw_deg
                t2 = float(prim["theta2"]) + ccw_deg
                if sign < 0.0:
                    t1, t2 = 180.0 - t2, 180.0 - t1
                out["theta1"], out["theta2"] = round(t1, 4), round(t2, 4)
                out["angle_deg"] = 0.0
    elif kind == "polyline":
        gcx = prim.get("glyph_cx")
        out["points"] = [
            list(
                _rot_pt(
                    2.0 * float(gcx) - float(p[0])
                    if (gcx is not None and sign < 0.0)
                    else float(p[0]),
                    float(p[1]),
                    origin_u,
                    ccw_deg,
                    scale,
                    sign,
                )
            )
            for p in prim["points"]
        ]
    elif kind == "text":
        out["x"], out["y"] = _rot_pt(
            float(prim["x"]), float(prim["y"]), origin_u, ccw_deg, scale, sign
        )
        out["size_scale"] = round(
            float(prim.get("size_scale", 0.14)) * scale, 4
        )
    return out


def _sample_primitive_geometry(
    prim: Mapping[str, Any],
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float, float, float]],
    np.ndarray | None,
]:
    kind = str(prim["kind"])
    filled = prim.get("fill_role", "none") not in ("none", None)
    if kind in ("circle", "ellipse", "arc"):
        rx = float(prim["r"]) if kind == "circle" else float(prim["rx"])
        ry = rx if kind == "circle" else float(prim["ry"])
        arad = math.radians(float(prim.get("angle_deg", 0.0)))
        is_arc = kind == "arc"
        ths = np.linspace(
            math.radians(float(prim["theta1"])) if is_arc else 0.0,
            math.radians(float(prim["theta2"])) if is_arc else 2.0 * math.pi,
            16 if is_arc else 24, endpoint=is_arc,
        )
        lx, ly = rx * np.cos(ths), ry * np.sin(ths)
        xs = float(prim["cx"]) + lx * math.cos(arad) - ly * math.sin(arad)
        ys = float(prim["cy"]) + lx * math.sin(arad) + ly * math.cos(arad)
        pts = [(float(xs[i]), float(ys[i])) for i in range(len(ths))]
        lim = len(pts) - 1 if is_arc else len(pts)
        segs = [
            (pts[k][0], pts[k][1], pts[(k + 1) % len(pts)][0],
             pts[(k + 1) % len(pts)][1])
            for k in range(lim)
        ]
        poly = (
            np.column_stack([xs, ys])
            if (not is_arc and filled and rx >= 0.012) else None
        )
        return pts, segs, poly
    if kind == "polyline":
        raw = [(float(p[0]), float(p[1])) for p in prim["points"]]
        closed = bool(prim.get("closed", False))
        pts, segs = [], []
        for k in range(len(raw) if closed else max(0, len(raw) - 1)):
            p0, p1 = raw[k], raw[(k + 1) % len(raw)]
            segs.append((p0[0], p0[1], p1[0], p1[1]))
            d_s = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            st = max(2, int(math.ceil(d_s / 0.04)))
            pts.extend(
                (p0[0] + (i / st) * (p1[0] - p0[0]),
                 p0[1] + (i / st) * (p1[1] - p0[1]))
                for i in range(st + 1)
            )
        has_poly = closed and filled and len(raw) >= 3
        poly = np.asarray(raw, dtype=np.float64) if has_poly else None
        return pts, segs, poly
    tx, ty = float(prim["x"]), float(prim["y"])
    hs = 0.5 * float(prim.get("size_scale", 0.14))
    return [(tx - hs, ty - hs), (tx + hs, ty + hs)], [], None


def _solve_unmirrored_skeleton(
    skel: Mapping[str, Any], cfg: Mapping[str, Any], angles: Mapping[str, Any]
) -> dict[str, Any]:
    hip = (float(skel["hip"][0]), float(skel["hip"][1]))
    t_len = float(skel["torso_length"]) * float(cfg["t_scale"])
    sh_r = float(skel["shoulder_torso_ratio"])
    head_r = float(skel["head_radius"]) * float(cfg["h_scale"])
    l_sc = float(cfg["l_scale"])
    t_rad = math.radians(float(angles["torso_lean_deg"]))
    ut_x, ut_y = math.sin(t_rad), math.cos(t_rad)
    neck = (hip[0] + t_len * ut_x, hip[1] + t_len * ut_y)
    sh = (hip[0] + t_len * sh_r * ut_x, hip[1] + t_len * sh_r * ut_y)
    h_deg = float(angles["torso_lean_deg"]) + float(angles["head_tilt_deg"])
    hc = (
        neck[0] + head_r * math.sin(math.radians(h_deg)),
        neck[1] + head_r * math.cos(math.radians(h_deg)),
    )

    def _end(
        orig: tuple[float, float], ln: float, deg: float
    ) -> tuple[float, float]:
        r = math.radians(deg)
        return (orig[0] + ln * math.sin(r), orig[1] - ln * math.cos(r))

    ls, le = angles["left_arm"]
    rs, re = angles["right_arm"]
    lh, lk = angles["left_leg"]
    rh, rk = angles["right_leg"]
    l_el = _end(sh, float(skel["upper_arm"]) * l_sc, ls)
    r_el = _end(sh, float(skel["upper_arm"]) * l_sc, rs)
    l_kn = _end(hip, float(skel["upper_leg"]) * l_sc, lh)
    r_kn = _end(hip, float(skel["upper_leg"]) * l_sc, rh)
    return {
        "hip": hip, "shoulder": sh, "neck": neck, "head_center": hc,
        "head_r": head_r, "head_deg": h_deg, "l_el": l_el,
        "l_ha": _end(l_el, float(skel["lower_arm"]) * l_sc, ls + le),
        "r_el": r_el,
        "r_ha": _end(r_el, float(skel["lower_arm"]) * l_sc, rs + re),
        "l_kn": l_kn,
        "l_ft": _end(l_kn, float(skel["lower_leg"]) * l_sc, lh + lk),
        "r_kn": r_kn,
        "r_ft": _end(r_kn, float(skel["lower_leg"]) * l_sc, rh + rk),
    }


def _build_rig_primitives(
    catalog: Mapping[str, Any], cfg: Mapping[str, Any],
    j_u: Mapping[str, Any], angles: dict[str, Any],
) -> list[dict[str, Any]]:
    sign = float(cfg["sign"])
    prims: list[dict[str, Any]] = []

    def _limb(pts_u: Sequence[tuple[float, float]], layer: str) -> None:
        pts_m = [[round(p[0] * sign, 6), round(p[1], 6)] for p in pts_u]
        prims.append({
            "kind": "polyline", "points": pts_m, "closed": False,
            "color_role": "ink", "fill_role": "none",
            "stroke_tier": "primary", "layer": layer,
        })

    _limb((j_u["hip"], j_u["neck"]), "torso")
    _limb((j_u["hip"], j_u["l_kn"], j_u["l_ft"]), "leg")
    _limb((j_u["hip"], j_u["r_kn"], j_u["r_ft"]), "leg")

    cloth = catalog["clothing"][cfg["cloth"]]
    if cloth.get("attach") == "torso":
        prims.extend(
            _transform_primitive(
                cp, j_u["hip"], -angles["torso_lean_deg"],
                cfg["t_scale"], sign, "clothing",
            )
            for cp in cloth["primitives"]
        )
    _limb((j_u["shoulder"], j_u["l_el"], j_u["l_ha"]), "arm_back")
    _limb((j_u["shoulder"], j_u["r_el"], j_u["r_ha"]), "arm")
    if cloth.get("attach") == "hands":
        hpairs = ((j_u["l_ha"], j_u["l_el"]), (j_u["r_ha"], j_u["r_el"]))
        for ha_u, el_u in hpairs:
            fc = math.degrees(math.atan2(ha_u[1] - el_u[1], ha_u[0] - el_u[0]))
            prims.extend(
                _transform_primitive(
                    gp, ha_u, fc, cfg["l_scale"], sign, "clothing"
                )
                for gp in cloth["primitives"]
            )

    for side, p_key, ha_u, el_u, lyr in (
        ("left", cfg["prop_l"], j_u["l_ha"], j_u["l_el"], "prop_back"),
        ("right", cfg["prop_r"], j_u["r_ha"], j_u["r_el"], "prop"),
    ):
        if p_key is None:
            continue
        pe = catalog["props"][p_key]
        fc = math.degrees(math.atan2(ha_u[1] - el_u[1], ha_u[0] - el_u[0]))
        grip = float(pe.get("grip_offset_deg", 0.0))
        if pe.get("anchor") == "stage":
            so = pe.get("stage_origin", [0.46, 0.50])
            orig, rot_c, elyr = (float(so[0]), float(so[1])), 0.0, "stage"
        elif pe.get("align") == "forearm":
            orig, elyr = ha_u, lyr
            l_out = side == "left" and ha_u[0] < el_u[0]
            rot_c = fc - grip if l_out else fc + grip
        else:
            orig, rot_c, elyr = ha_u, (-grip if side == "left" else grip), lyr
        angles[f"{side}_forearm_ccw_deg"] = round(
            180.0 - fc if sign < 0 else fc, 4
        )
        angles[f"{side}_prop_ccw_deg"] = round(
            180.0 - rot_c if sign < 0 else rot_c, 4
        )
        angles[f"{side}_prop_grip_offset_deg"] = grip
        prims.extend(
            _transform_primitive(pp, orig, rot_c, cfg["l_scale"], sign, elyr)
            for pp in pe["primitives"]
        )

    hc_u = j_u["head_center"]
    prims.append({
        "kind": "circle", "cx": round(hc_u[0] * sign, 6),
        "cy": round(hc_u[1], 6), "r": round(j_u["head_r"], 6),
        "color_role": "ink", "fill_role": "bg",
        "stroke_tier": "primary", "layer": "head",
    })
    for sec, ikey, ltag in (
        ("hairstyles", cfg["hair"], "hair"),
        ("accessories", cfg["acc"], "accessory"),
        ("expressions", cfg["expr"], "emote"),
    ):
        prims.extend(
            _transform_primitive(
                hp, hc_u, -j_u["head_deg"], cfg["h_scale"], sign, ltag
            )
            for hp in catalog[sec][ikey]["primitives"]
        )
    return prims


def solve_character_kinematics(
    spec: CharacterSpec | None = None, **kwargs: Any
) -> SolvedCharacterRig:
    """Solves 7-joint 2D forward kinematics, attachments, and tight contours."""
    eff = (
        CharacterSpec(**kwargs) if spec is None
        else (dataclasses.replace(spec, **kwargs) if kwargs else spec)
    )
    cat = load_storytelling_catalog()
    cfg = _resolve_spec_config(eff, cat)
    angles = _resolve_joint_angles(
        cat["poses"][cfg["pose"]], cat["expressions"][cfg["expr"]], eff.joints
    )
    j_u = _solve_unmirrored_skeleton(cat["skeleton"], cfg, angles)
    prims = _build_rig_primitives(cat, cfg, j_u, angles)

    all_pts, head_pts = [], []
    obs_segs: list[tuple[float, float, float, float]] = []
    obs_polys: list[np.ndarray] = []
    for pr in prims:
        pts, segs, poly = _sample_primitive_geometry(pr)
        all_pts.extend(pts)
        if pr.get("layer") in ("head", "hair", "accessory", "emote"):
            head_pts.extend(pts)
        obs_segs.extend(segs)
        if poly is not None:
            obs_polys.append(poly)

    b_arr = np.asarray(all_pts, dtype=np.float64)
    sign = float(cfg["sign"])

    def _m(key: str) -> tuple[float, float]:
        pt = j_u[key]
        mx = float(pt[0]) * sign
        my = float(pt[1])
        return (0.0 if mx == 0.0 else mx, 0.0 if my == 0.0 else my)

    meta: dict[str, Any] = {
        "shoulder": _m("shoulder"),
        "head_radius": float(j_u["head_r"]),
        "facing_sign": sign, "canonical_character": cfg["char"],
        "canonical_pose": cfg["pose"], "canonical_expression": cfg["expr"],
        "default_accent": cfg["accent"], "joint_angles": angles,
        "head_contour_points": np.asarray(head_pts, dtype=np.float64),
        "obstacle_segments": np.asarray(obs_segs, dtype=np.float64),
        "obstacle_polygons": tuple(obs_polys),
        "bbox": (
            float(np.min(b_arr[:, 0])), float(np.min(b_arr[:, 1])),
            float(np.max(b_arr[:, 0])), float(np.max(b_arr[:, 1])),
        ),
    }
    return SolvedCharacterRig(
        spec=eff, hip=_m("hip"), neck=_m("neck"),
        head_center=_m("head_center"), left_elbow=_m("l_el"),
        left_hand=_m("l_ha"), right_elbow=_m("r_el"), right_hand=_m("r_ha"),
        left_knee=_m("l_kn"), left_foot=_m("l_ft"), right_knee=_m("r_kn"),
        right_foot=_m("r_ft"), primitives=tuple(prims),
        bounding_points=b_arr, metadata=meta,
    )


def route_character_speech_mpl(
    ax: maxes.Axes, rig_or_rendered: SolvedCharacterRig | RenderedCharacterMPL,
    text: str, *, transform: IsotropicCharacterTransform | None = None,
    xy: tuple[float, float] = (0.20, 0.12), size: float = 0.34,
    height_pt: float | None = None, coords: str = "axes",
    rotation_deg: float = 0.0, kind: str = "line",
    speech_xy: tuple[float, float] | None = None,
    speech_offset: tuple[float, float] | None = None,
    preset: str | theme.ThemePreset | None = None, color: str | None = None,
    facecolor: str | None = None, fontsize: float = 9.5,
    clearance: float = 0.036, zorder: float = 20.0,
    precise: bool | None = None,
) -> RoutedSpeechCalloutMPL:
    """Routes a contour-aware speech, thought, or narration callout."""
    if isinstance(rig_or_rendered, RenderedCharacterMPL):
        rig = rig_or_rendered.rig
        eff_tr = rig_or_rendered.transform if transform is None else transform
    else:
        rig = rig_or_rendered
        eff_tr = transform or IsotropicCharacterTransform(
            ax, xy, size=size, height_pt=height_pt,
            coords=coords, rotation_deg=rotation_deg,
        )
    style = _character_draw.resolve_rig_style(
        ax, preset, color,
        str(rig.metadata.get("default_accent", "#0072B2")), precise,
    )
    res = _character_draw.route_and_draw_speech_mpl(
        ax, rig, eff_tr, text, kind=kind, speech_xy=speech_xy,
        speech_offset=speech_offset, style=style, facecolor=facecolor,
        fontsize=fontsize, clearance=clearance, zorder=zorder,
    )
    callout = RoutedSpeechCalloutMPL(
        kind.strip().lower(), res[0], res[1], res[2], res[3], res[4]
    )
    if isinstance(rig_or_rendered, RenderedCharacterMPL):
        rig_or_rendered.speech_callout = callout
    return callout


def render_character_mpl(
    ax: maxes.Axes, spec: CharacterSpec | SolvedCharacterRig | None = None,
    xy: tuple[float, float] = (0.20, 0.12), *, size: float = 0.34,
    scale: float | None = None, height_pt: float | None = None,
    coords: str = "axes", rotation_deg: float = 0.0,
    preset: str | theme.ThemePreset | None = None, color: str | None = None,
    speech: str | None = None, speech_xy: tuple[float, float] | None = None,
    speech_offset: tuple[float, float] | None = None,
    bubble_kind: str = "line", fontsize: float = 9.5, zorder: float = 18.0,
    precise: bool | None = None, **spec_kwargs: Any,
) -> RenderedCharacterMPL:
    """Renders an isotropically scaled circular-head scientist onto ``ax``."""
    rig = (
        spec if isinstance(spec, SolvedCharacterRig)
        else solve_character_kinematics(spec, **spec_kwargs)
    )
    trans = IsotropicCharacterTransform(
        ax, xy, size=float(size if scale is None else scale),
        height_pt=height_pt, coords=coords, rotation_deg=rotation_deg,
    )
    style = _character_draw.resolve_rig_style(
        ax, preset, color,
        str(rig.metadata.get("default_accent", "#0072B2")), precise,
    )
    head_p, artists = _character_draw.draw_rig_primitives_mpl(
        ax, rig.primitives, trans, style, zorder=zorder
    )
    out = RenderedCharacterMPL(rig, trans, head_p, artists)
    if speech:
        out.speech_callout = route_character_speech_mpl(
            ax, out, speech, kind=bubble_kind, speech_xy=speech_xy,
            speech_offset=speech_offset, preset=preset, color=color,
            fontsize=fontsize, zorder=zorder + 2.0, precise=precise,
        )
    return out


def _svg_arc_poly_tag(
    prim: Mapping[str, Any], style: _character_draw.ResolvedRigStyle,
    edge: str, fill: str, lw: float, op: str, stk: str,
    origin_scale: tuple[float, float, float],
) -> str:
    vx0, vy1, sc = origin_scale
    if str(prim["kind"]) == "arc":
        cx, cy = float(prim["cx"]), float(prim["cy"])
        rx, ry = float(prim["rx"]), float(prim["ry"])
        ths = np.linspace(
            math.radians(float(prim["theta1"])),
            math.radians(float(prim["theta2"])), 19,
        )
        pts_a = " ".join(
            f"{round((cx + rx * float(np.cos(th)) - vx0) * sc, 2)},"
            f"{round((vy1 - (cy + ry * float(np.sin(th)))) * sc, 2)}"
            for th in ths
        )
        scol = style.ink if edge == "none" else edge
        return (
            f'  <polyline points="{pts_a}" fill="none" stroke="{scol}" '
            f'stroke-width="{lw}" stroke-linecap="round"{op}/>'
        )
    pts_s = " ".join(
        f"{round((float(p[0]) - vx0) * sc, 2)},"
        f"{round((vy1 - float(p[1])) * sc, 2)}"
        for p in prim["points"]
    )
    tag = "polygon" if prim.get("closed") else "polyline"
    dash = (
        ' stroke-dasharray="5,4"' if prim.get("linestyle") == "dashed" else ""
    )
    efill = fill if prim.get("closed") else "none"
    return f'  <{tag} points="{pts_s}" fill="{efill}" {stk}{dash}{op}/>'


def _svg_primitive_tag(
    prim: Mapping[str, Any], style: _character_draw.ResolvedRigStyle,
    origin_scale: tuple[float, float, float],
) -> str:
    vx0, vy1, sc = origin_scale
    kind = str(prim["kind"])
    edge = style.resolve_color(prim.get("color_role", "ink"))
    fill = style.resolve_color(prim.get("fill_role", "none"))
    lw = style.stroke_width(str(prim.get("stroke_tier", "primary")))
    alp = float(prim.get("alpha", 1.0))
    op = f' opacity="{alp:.2f}"' if alp < 0.999 else ""
    stk = (
        'stroke="none"' if edge == "none"
        else f'stroke="{edge}" stroke-width="{lw}" '
        f'stroke-linecap="round" stroke-linejoin="round"'
    )
    if kind in ("arc", "polyline"):
        return _svg_arc_poly_tag(
            prim, style, edge, fill, lw, op, stk, origin_scale
        )
    if kind == "circle":
        cx_s = round((float(prim["cx"]) - vx0) * sc, 2)
        cy_s = round((vy1 - float(prim["cy"])) * sc, 2)
        return (
            f'  <circle cx="{cx_s}" cy="{cy_s}" '
            f'r="{round(float(prim["r"]) * sc, 2)}" fill="{fill}" {stk}{op}/>'
        )
    if kind == "ellipse":
        cx_s = round((float(prim["cx"]) - vx0) * sc, 2)
        cy_s = round((vy1 - float(prim["cy"])) * sc, 2)
        ang = -float(prim.get("angle_deg", 0.0))
        return (
            f'  <ellipse cx="{cx_s}" cy="{cy_s}" '
            f'rx="{round(float(prim["rx"]) * sc, 2)}" '
            f'ry="{round(float(prim["ry"]) * sc, 2)}" '
            f'transform="rotate({ang:.2f} {cx_s} {cy_s})" '
            f'fill="{fill}" {stk}{op}/>'
        )
    fs = round(max(9.0, float(prim.get("size_scale", 0.14)) * sc), 1)
    tcol = style.resolve_color(prim.get("color_role", "ink"))
    tx_s = round((float(prim["x"]) - vx0) * sc, 2)
    ty_s = round((vy1 - float(prim["y"])) * sc, 2)
    return (
        f'  <text x="{tx_s}" y="{ty_s}" fill="{tcol}" '
        f'font-family="Patrick Hand, Comic Neue, sans-serif" font-size="{fs}" '
        f'text-anchor="middle" dominant-baseline="central">'
        f'{html.escape(str(prim["text"]))}</text>'
    )


def _svg_speech_tags(
    rig: SolvedCharacterRig, style: _character_draw.ResolvedRigStyle,
    speech: str, origin_scale: tuple[float, float, float],
) -> list[str]:
    vx0, vy1, sc = origin_scale
    sign = float(rig.facing_sign)
    top_y = float(np.max(rig.metadata["head_contour_points"][:, 1])) + 0.04
    x2_s = round((float(rig.head_center[0]) + 0.018 * sign - vx0) * sc, 2)
    x1_s = round((float(rig.head_center[0]) + 0.074 * sign - vx0) * sc, 2)
    y1_s = round((vy1 - (top_y + 0.23)) * sc, 2)
    y2_s = round((vy1 - top_y) * sc, 2)
    fs = round(max(11.0, 0.095 * sc), 1)
    out = [
        f'  <line x1="{x1_s}" y1="{y1_s}" x2="{x2_s}" y2="{y2_s}" '
        f'stroke="{style.ink}" stroke-width="{style.strokes.leader}" '
        f'stroke-linecap="round"/>'
    ]
    for idx, ln in enumerate(reversed(speech.splitlines() or [speech])):
        ly_s = round((vy1 - (top_y + 0.285 + idx * 0.12)) * sc, 2)
        out.append(
            f'  <text x="{x1_s}" y="{ly_s}" fill="{style.ink}" '
            f'font-family="Patrick Hand, Comic Neue, sans-serif" '
            f'font-size="{fs}" text-anchor="middle">{html.escape(ln)}</text>'
        )
    return out


def export_character_svg(
    spec: CharacterSpec, path: str | pathlib.Path | None = None, *,
    preset: str = "classic", speech: str | None = None,
    height_px: float = 260.0, precise: bool | None = None,
) -> str:
    """Exports standalone XML-valid ``<svg>`` artwork of ``spec``."""
    rig = solve_character_kinematics(spec)
    style = _character_draw.resolve_rig_style(
        None, preset, None,
        str(rig.metadata.get("default_accent", "#0072B2")), precise,
    )
    sp_t = (0.36 + 0.12 * max(1, len(speech.splitlines()))) if speech else 0.0
    vx0, vx1 = min(rig.bbox[0] - 0.16, -0.46), max(rig.bbox[2] + 0.16, 0.46)
    vy0 = min(rig.bbox[1] - 0.14, -0.10)
    vy1 = max(rig.bbox[3] + 0.14 + sp_t, 1.15 + sp_t)
    sc = float(height_px) / 1.25
    w_px = round(max(vx1 - vx0, 0.5) * sc, 1)
    h_px = round(max(vy1 - vy0, 1.0) * sc, 1)
    font_css = _patrick_hand_font_face_css()
    defs_tag = (
        '  <defs><style type="text/css"><![CDATA[\n'
        f"    {font_css}\n"
        "    svg { font-family: 'Patrick Hand', 'Comic Neue', sans-serif; }\n"
        "  ]]></style></defs>"
    )
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px}" '
        f'height="{h_px}" viewBox="0 0 {w_px} {h_px}">',
        defs_tag,
        f'  <rect x="0" y="0" width="{w_px}" height="{h_px}" '
        f'fill="{style.bg}"/>',
        *(_svg_primitive_tag(p, style, (vx0, vy1, sc)) for p in rig.primitives),
    ]
    if speech:
        elems.extend(_svg_speech_tags(rig, style, speech, (vx0, vy1, sc)))
    elems.append("</svg>")
    svg_str = "\n".join(elems)
    if path is not None:
        out_p = pathlib.Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(svg_str, encoding="utf-8")
    return svg_str


def plot_character_atlas(
    *, preset: str = "classic", figsize: tuple[float, float] = (16.0, 18.0)
) -> mfigure.Figure:
    """Renders the 4-section Character, Pose, Expression & Prop Atlas."""
    return _character_draw.build_character_atlas_figure(
        preset=preset, figsize=figsize,
        catalog=load_storytelling_catalog(), render_fn=render_character_mpl,
    )
