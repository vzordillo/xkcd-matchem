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
"""Painter dispatch, Miller badges, and viewport finalization for 3D views."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

from matplotlib import axes as maxes
import numpy as np

from xkcd_matchem.core import bonding
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.render import _structure3d_geometry as s3g
from xkcd_matchem.render import _structure3d_queue as s3q
from xkcd_matchem.render import artistic3d
from xkcd_matchem.render import primitives
from xkcd_matchem.style import theme


def format_atom_label(
    atoms: structure.AtomsData,
    idx: int,
    show_labels: bool | str,
) -> str | None:
    """Resolves per-atom label for ``False``, ``True``, or ``'index'``."""
    if not show_labels:
        return None
    if isinstance(show_labels, str):
        key = show_labels.strip().lower()
        if key in ("none", "off", "false"):
            return None
        if key == "index":
            src_idxs = atoms.metadata.get("source_indices")
            site_idx = (
                int(src_idxs[idx])
                if isinstance(src_idxs, Sequence) and idx < len(src_idxs)
                else idx
            )
            return f"{atoms.symbols[idx]}{site_idx}"
    if atoms.atom_labels is not None:
        return str(atoms.atom_labels[idx])
    return atoms.symbols[idx]


def draw_queue_item(
    ax: maxes.Axes,
    item: s3g.PainterItem,
    z_layer: float,
    state: s3g.RenderState3D,
    *,
    ink_color: str | None = None,
) -> None:
    """Paints a single depth-ranked atom, bond, polyhedron, or vector item."""
    kind = item.kind
    payload = item.payload
    if kind == "atom" and isinstance(payload, int):
        primitives.draw_atom_sphere(
            ax,
            float(state.xy[payload, 0]),
            float(state.xy[payload, 1]),
            radius=state.radii[payload],
            facecolor=state.colors[payload],
            edgecolor=ink_color,
            linewidth=state.atom_lw,
            label=format_atom_label(state.atoms, payload, state.show_labels),
            highlight=state.style != "stick",
            zorder=z_layer,
        )
    elif kind == "bond" and isinstance(payload, s3g.BondPayload):
        primitives.draw_two_tone_bond(
            ax,
            payload.p_start,
            payload.p_end,
            c1=payload.col_start,
            c2=payload.col_end,
            edgecolor=ink_color,
            width=state.bond_w,
            order=payload.order,
            offset_scale=state.bond_off,
            zorder=z_layer,
            split_frac=payload.split_frac,
        )
    elif kind == "half" and isinstance(payload, s3g.HalfBondPayload):
        primitives.draw_half_bond(
            ax,
            payload.p_start,
            payload.p_end,
            color=payload.color,
            edgecolor=ink_color,
            width=state.bond_w,
            order=payload.order,
            offset_scale=state.bond_off,
            zorder=z_layer,
        )
    elif kind == "tri" and isinstance(payload, s3g.TrianglePayload):
        primitives.draw_polyhedron_triangle(
            ax,
            payload.verts_2d,
            facecolor=payload.facecolor,
            edgecolor=ink_color,
            zorder=z_layer,
        )
    elif (
        kind == "miller"
        and isinstance(payload, s3g.MillerPayload)
        and state.atoms.cell is not None
    ):
        primitives.draw_miller_plane(
            ax,
            state.atoms.cell,
            payload.hkl,
            payload.camera,
            center=payload.pivot,
            facecolor=payload.facecolor,
            edgecolor=payload.edgecolor,
            show_label=False,
            zorder=z_layer,
            span=payload.proj_span,
        )
    elif kind == "cell_edge" and isinstance(payload, s3g.CellEdgePayload):
        _, resolved_ink = s3g.resolve_axes_bg_ink(ax)
        stroke = resolved_ink if ink_color is None else ink_color
        pts = (
            np.vstack([payload.p0, payload.p1])
            if payload.pts_2d is None
            else payload.pts_2d
        )
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=stroke,
            linestyle="-",
            linewidth=payload.linewidth,
            solid_capstyle="butt" if payload.clipped else "round",
            zorder=z_layer,
        )
    elif kind == "hbond" and isinstance(payload, s3g.HBondPayload):
        ln = ax.plot(
            [float(payload.p_start[0]), float(payload.p_end[0])],
            [float(payload.p_start[1]), float(payload.p_end[1])],
            color=payload.color,
            linestyle=(0, (3.2, 2.4)),
            linewidth=payload.linewidth,
            alpha=0.82,
            solid_capstyle="round",
            zorder=z_layer,
        )[0]
        ln.set_sketch_params(0.0, 0.0, 0.0)
    elif kind == "vec" and isinstance(payload, s3g.VectorPayload):
        primitives.draw_vector_arrow_2d(
            ax,
            payload.tail_2d,
            payload.tip_2d,
            color=payload.color,
            edgecolor=ink_color,
            linewidth=max(1.35, 0.44 * state.bond_w),
            zorder=z_layer,
        )


def draw_miller_labels(
    ax: maxes.Axes,
    labels_meta: Sequence[tuple[tuple[int, int, int], np.ndarray, str]],
    zorder: float,
) -> None:
    """Places crisp ``(hkl)`` badges above the rendered crystal."""
    bg, ink = s3g.resolve_axes_bg_ink(ax)
    for hkl, centroid, edge_col in labels_meta:
        parts = [str(int(v)) for v in hkl]
        tag = (
            f"({''.join(parts)})"
            if all(len(p) == 1 for p in parts)
            else f"({' '.join(parts)})"
        )
        edge_clean = primitives.ensure_readable_text_color(edge_col, bg)
        badge = ax.text(
            float(centroid[0]),
            float(centroid[1]),
            tag,
            fontsize=9.2,
            color=ink,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": bg,
                "edgecolor": edge_clean,
                "linewidth": 1.0,
                "alpha": 0.92,
            },
            zorder=zorder,
        )
        patch = badge.get_bbox_patch()
        if patch is not None:
            patch.set_sketch_params(0.0, 0.0, 0.0)


def finalize_3d_viewport(
    ax: maxes.Axes,
    atoms: structure.AtomsData,
    cam: geometry.Camera,
    scene: s3g.SceneGeometry3D,
    front_z: float,
) -> None:
    """Applies viewport bounds and draws standalone crystal axes when active."""
    x_lo = float(np.min(scene.all_pts[:, 0])) - scene.margin
    x_hi = float(np.max(scene.all_pts[:, 0])) + scene.margin
    y_lo = float(np.min(scene.all_pts[:, 1])) - scene.margin
    y_hi = float(np.max(scene.all_pts[:, 1])) + scene.margin
    x_span = max(x_hi - x_lo, 2.0)
    standalone_axes = scene.cell_cfg.standalone_axes
    if standalone_axes in ("bottom_left", "top_left"):
        x_lo -= 0.28 * x_span
    elif standalone_axes in ("bottom_right", "top_right"):
        x_hi += 0.28 * x_span
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.set_axis_off()

    if atoms.cell is not None:
        bg, _ = s3g.resolve_axes_bg_ink(ax)
        axis_cols = (
            ("#F59E0B", "#34D399", "#56B4E9")
            if primitives.is_dark_color(bg)
            else ("#D55E00", "#009E73", "#0072B2")
        )
        if standalone_axes in s3g.CORNER_AXES_LOCS:
            primitives.draw_crystal_axes(
                ax,
                atoms.cell,
                cam,
                location=standalone_axes,
                colors=axis_cols,
                zorder=front_z + 2.5,
            )
        elif standalone_axes == "origin":
            primitives.draw_origin_tripod(
                ax,
                atoms.cell,
                cam,
                center=scene.pivot,
                zorder=front_z + 2.5,
                span=scene.proj_span,
            )


def render_prepared_3d(
    ax: maxes.Axes,
    atoms: structure.AtomsData,
    cam: geometry.Camera,
    scene: s3g.SceneGeometry3D,
    opts: s3g.RenderOptions3D,
    polyhedra: tuple[str, str | None]
    | Sequence[bonding.CoordinationPolyhedron]
    | None,
    miller_planes: Sequence[tuple[int, int, int]] | None,
    vec_arr: np.ndarray | None,
) -> None:
    """Executes cell backdrop, depth-sorted painter pass, and front cell."""
    bg_col, ink_col = s3g.resolve_axes_bg_ink(ax)
    cfg = scene.cell_cfg
    if cfg.draw_box and atoms.cell is not None:
        primitives.draw_unit_cell_box(
            ax,
            atoms.cell,
            cam,
            center=scene.pivot,
            edgecolor=ink_col,
            linewidth=scene.cell_lw,
            draw_back=True,
            draw_front=False,
            base_plane_color=cfg.base_plane_color,
            cell_axes=cfg.box_axes,
            span=scene.proj_span,
        )

    items, miller_labels = s3q.build_3d_painter_queue(
        atoms,
        cam,
        scene,
        opts,
        polyhedra,
        miller_planes,
        vec_arr,
        bg_color=bg_col,
    )
    if cfg.draw_box and atoms.cell is not None:
        s3q.add_front_cell_edges(
            items, atoms, cam, scene, show_labels=opts.show_labels
        )
        items.sort(key=lambda entry: entry.depth)
    state = s3g.RenderState3D(
        atoms=atoms,
        xy=scene.xy,
        colors=scene.colors,
        radii=scene.radii,
        bond_w=scene.bond_w,
        bond_off=scene.bond_off,
        atom_lw=scene.atom_lw,
        show_labels=opts.show_labels,
        style=opts.style,
        vector_color=opts.vector_color,
    )
    for rank, item in enumerate(items):
        draw_queue_item(ax, item, 2.0 + 0.02 * rank, state, ink_color=ink_col)

    front_z = 2.0 + 0.02 * (len(items) + 4)
    if cfg.draw_box and atoms.cell is not None:
        primitives.draw_unit_cell_box(
            ax,
            atoms.cell,
            cam,
            center=scene.pivot,
            edgecolor=ink_col,
            linewidth=scene.cell_lw,
            draw_back=False,
            draw_front=True,
            draw_front_edges=False,
            base_plane_color=None,
            cell_axes=cfg.box_axes,
            front_zorder=front_z,
            span=scene.proj_span,
        )
    if miller_labels:
        draw_miller_labels(ax, miller_labels, zorder=front_z + 1.5)
    finalize_3d_viewport(ax, atoms, cam, scene, front_z)


def _is_point_behind_lobe(
    pt_xy: np.ndarray,
    z_val: float,
    radius: float,
    art: artistic3d.ShadeArtData,
) -> bool:
    """Returns True when a front orbital lobe covers ``pt_xy`` in 3D depth."""
    z_max = art.lobe_z_max
    gs = art.grid_spec
    if z_max is None or gs is None or z_max.size == 0:
        return False
    if radius > 0.0:
        d2 = (gs.gx[None, :] - float(pt_xy[0])) ** 2 + (
            gs.gy[:, None] - float(pt_xy[1])
        ) ** 2
        disk = d2 <= (0.85 * radius) ** 2
        if np.any(disk):
            vals = z_max[disk]
            occ_frac = float(
                np.mean(np.isfinite(vals) & (vals > z_val + 0.20 * radius))
            )
            return occ_frac >= 0.35
    ix = int(
        np.clip(
            round((float(pt_xy[0]) - gs.x0) / max(gs.dx, 1e-12)),
            0,
            gs.res - 1,
        )
    )
    iy = int(
        np.clip(
            round((float(pt_xy[1]) - gs.y0) / max(gs.dy, 1e-12)),
            0,
            gs.res - 1,
        )
    )
    z_lobe = float(z_max[iy, ix])
    return bool(np.isfinite(z_lobe) and z_lobe > z_val + 0.06)


def _trim_foreground_bond_at_back_atoms(
    item: s3g.PainterItem,
    scene: s3g.SceneGeometry3D,
    atom_occ: Mapping[int, bool],
) -> s3g.PainterItem:
    """Trims a foreground bond where it meets an occluded back-layer atom."""
    payload = item.payload
    if not isinstance(payload, s3g.BondPayload):
        return item
    p_s, p_e = payload.p_start.copy(), payload.p_end.copy()
    vec = p_e - p_s
    seg_len = float(np.linalg.norm(vec))
    if seg_len <= 1e-6:
        return item
    unit = vec / seg_len
    d_start = np.linalg.norm(scene.xy - p_s[None, :], axis=1)
    i_start = int(np.argmin(d_start))
    if float(d_start[i_start]) < 1e-3 and atom_occ.get(i_start, False):
        p_s = p_s + min(0.45 * seg_len, float(scene.radii[i_start])) * unit
    d_end = np.linalg.norm(scene.xy - p_e[None, :], axis=1)
    i_end = int(np.argmin(d_end))
    if float(d_end[i_end]) < 1e-3 and atom_occ.get(i_end, False):
        p_e = p_e - min(0.45 * seg_len, float(scene.radii[i_end])) * unit
    return dataclasses.replace(
        item, payload=dataclasses.replace(payload, p_start=p_s, p_end=p_e)
    )


def _attenuate_item(item: s3g.PainterItem, bg_col: str) -> s3g.PainterItem:
    """Softens bond payload colors for items recessed behind a front lobe."""
    payload = item.payload
    if isinstance(payload, s3g.BondPayload):
        return dataclasses.replace(
            item,
            payload=dataclasses.replace(
                payload,
                col_start=theme.blend_colors(payload.col_start, bg_col, 0.48),
                col_end=theme.blend_colors(payload.col_end, bg_col, 0.48),
            ),
        )
    if isinstance(payload, s3g.HalfBondPayload):
        return dataclasses.replace(
            item,
            payload=dataclasses.replace(
                payload,
                color=theme.blend_colors(payload.color, bg_col, 0.48),
            ),
        )
    return item


def render_iso_atoms_partitioned(
    ax: maxes.Axes,
    atoms: structure.AtomsData,
    cam: geometry.Camera,
    art: artistic3d.ShadeArtData,
    *,
    palette: str | Mapping[str, str] = "xkcd",
    radius_scale: float = 1.08,
) -> None:
    """Draws 3D atoms/bonds depth-partitioned behind vs. in front of lobes."""
    if len(atoms) == 0:
        return
    bg_col, ink_col = s3g.resolve_axes_bg_ink(ax)
    cell_cfg = s3g.parse_cell_and_axes(
        False, False, atoms.cell is not None, False, bg_color=bg_col
    )
    scene = s3g.prepare_scene_geometry(
        atoms, ax, cam, "ball_and_stick", palette, cell_cfg, radius_scale, 0.85
    )
    opts = s3g.RenderOptions3D(
        style="ball_and_stick",
        palette=palette,
        show_labels=False,
        show_bonds=True,
        bond_scale=1.20,
    )
    items, _ = s3q.build_3d_painter_queue(
        atoms, cam, scene, opts, None, None, None, bg_color=bg_col
    )
    items.sort(key=lambda entry: entry.depth)
    state = s3g.RenderState3D(
        atoms=atoms,
        xy=scene.xy,
        colors=scene.colors,
        radii=scene.radii,
        bond_w=scene.bond_w,
        bond_off=scene.bond_off,
        atom_lw=scene.atom_lw,
        show_labels=False,
        style="ball_and_stick",
        vector_color="#D55E00",
    )
    muted_ink = theme.blend_colors(ink_col, bg_col, 0.62)
    atom_occ = {
        idx: _is_point_behind_lobe(
            scene.xy[idx], float(scene.depth[idx]), scene.radii[idx], art
        )
        for idx in range(len(atoms))
    }
    for rank, item in enumerate(items):
        payload = item.payload
        if item.kind == "atom" and isinstance(payload, int):
            if atom_occ[payload]:
                primitives.draw_atom_sphere(
                    ax,
                    float(scene.xy[payload, 0]),
                    float(scene.xy[payload, 1]),
                    radius=scene.radii[payload],
                    facecolor=theme.blend_colors(
                        scene.colors[payload], bg_col, 0.45
                    ),
                    edgecolor=muted_ink,
                    linewidth=max(0.95, 0.80 * scene.atom_lw),
                    highlight=False,
                    alpha=1.0,
                    zorder=2.0 + 0.02 * rank,
                )
            else:
                draw_queue_item(
                    ax, item, 45.0 + 0.02 * rank, state, ink_color=ink_col
                )
            continue
        mid_xy = (
            0.5 * (payload.p_start + payload.p_end)
            if isinstance(payload, (s3g.BondPayload, s3g.HalfBondPayload))
            else None
        )
        if mid_xy is not None and _is_point_behind_lobe(
            mid_xy, item.depth, 0.0, art
        ):
            draw_queue_item(
                ax,
                _attenuate_item(item, bg_col),
                2.0 + 0.02 * rank,
                state,
                ink_color=muted_ink,
            )
        else:
            draw_queue_item(
                ax,
                _trim_foreground_bond_at_back_atoms(item, scene, atom_occ),
                45.0 + 0.02 * rank,
                state,
                ink_color=ink_col,
            )
    finalize_3d_viewport(
        ax, atoms, cam, scene, front_z=45.0 + 0.02 * (len(items) + 4)
    )
