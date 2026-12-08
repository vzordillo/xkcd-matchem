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
"""JSON serialization and <=80-column Python codegen for StructureSession."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure


_MAX_COL = 78
_RESERVED_META = frozenset(
    {"occupancies", "selective_dynamics", "site_ids", "site_species"}
)


def to_json_safe(value: Any) -> Any:
    """Converts NumPy scalars, arrays, and nested containers to JSON types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    return str(value)


def atoms_to_dict(atoms: structure.AtomsData) -> dict[str, Any]:
    """Serializes ``AtomsData`` losslessly into a JSON-compatible dict."""
    clean_meta = {
        str(k): to_json_safe(v)
        for k, v in atoms.metadata.items()
        if k not in _RESERVED_META
    }
    payload: dict[str, Any] = {
        "symbols": list(atoms.symbols),
        "positions": [
            [float(c) for c in row] for row in atoms.positions.tolist()
        ],
        "cell": (
            None
            if atoms.cell is None
            else [[float(c) for c in row] for row in atoms.cell.tolist()]
        ),
        "pbc": [bool(atoms.pbc[0]), bool(atoms.pbc[1]), bool(atoms.pbc[2])],
        "bonds": [
            {
                "i": int(b.i),
                "j": int(b.j),
                "order": float(b.order),
                "shift": [int(b.shift[0]), int(b.shift[1]), int(b.shift[2])],
                "stereo": str(b.stereo),
            }
            for b in atoms.bonds
        ],
        "charges": (
            None
            if atoms.charges is None
            else [float(x) for x in atoms.charges.tolist()]
        ),
        "velocities": (
            None
            if atoms.velocities is None
            else [[float(c) for c in row] for row in atoms.velocities.tolist()]
        ),
        "forces": (
            None
            if atoms.forces is None
            else [[float(c) for c in row] for row in atoms.forces.tolist()]
        ),
        "energies": {str(k): float(v) for k, v in atoms.energies.items()},
        "atom_labels": (
            None if atoms.atom_labels is None else list(atoms.atom_labels)
        ),
        "occupancies": (
            None
            if atoms.occupancies is None
            else [float(x) for x in atoms.occupancies.tolist()]
        ),
        "magnetic_moments": (
            None
            if atoms.magnetic_moments is None
            else to_json_safe(atoms.magnetic_moments)
        ),
        "site_ids": (
            None
            if atoms.site_ids is None
            else [int(x) for x in atoms.site_ids.tolist()]
        ),
        "selective_dynamics": (
            None
            if atoms.selective_dynamics is None
            else [
                [bool(c) for c in row]
                for row in atoms.selective_dynamics.tolist()
            ]
        ),
        "site_species": (
            None
            if atoms.site_species is None
            else [
                {str(sym): float(w) for sym, w in sp.items()}
                for sp in atoms.site_species
            ]
        ),
        "metadata": clean_meta,
    }
    return payload


def atoms_from_dict(payload: Mapping[str, Any]) -> structure.AtomsData:
    """Reconstructs ``AtomsData`` losslessly from ``atoms_to_dict`` output."""
    if "symbols" not in payload or "positions" not in payload:
        raise exceptions.StructureError(
            "Serialized AtomsData requires 'symbols' and 'positions'."
        )
    raw_pbc = payload.get("pbc", [False, False, False])
    pbc = (bool(raw_pbc[0]), bool(raw_pbc[1]), bool(raw_pbc[2]))
    bonds = [
        structure.Bond(
            i=int(b["i"]),
            j=int(b["j"]),
            order=float(b.get("order", 1.0)),
            shift=(
                int(b.get("shift", [0, 0, 0])[0]),
                int(b.get("shift", [0, 0, 0])[1]),
                int(b.get("shift", [0, 0, 0])[2]),
            ),
            stereo=str(b.get("stereo", "none")),
        )
        for b in payload.get("bonds", [])
    ]
    meta = dict(payload.get("metadata", {}))
    if payload.get("site_species") is not None:
        meta["site_species"] = [
            {str(k): float(v) for k, v in sp.items()}
            for sp in payload["site_species"]
        ]
    cell_raw = payload.get("cell")
    chg_raw = payload.get("charges")
    vel_raw = payload.get("velocities")
    frc_raw = payload.get("forces")
    occ_raw = payload.get("occupancies")
    mag_raw = payload.get("magnetic_moments")
    sid_raw = payload.get("site_ids")
    sd_raw = payload.get("selective_dynamics")
    return structure.AtomsData(
        symbols=[str(s) for s in payload["symbols"]],
        positions=np.asarray(payload["positions"], dtype=np.float64),
        cell=(
            None
            if cell_raw is None
            else np.asarray(cell_raw, dtype=np.float64)
        ),
        pbc=pbc,
        bonds=bonds,
        charges=(
            None if chg_raw is None else np.asarray(chg_raw, dtype=np.float64)
        ),
        velocities=(
            None if vel_raw is None else np.asarray(vel_raw, dtype=np.float64)
        ),
        forces=(
            None if frc_raw is None else np.asarray(frc_raw, dtype=np.float64)
        ),
        energies={
            str(k): float(v) for k, v in payload.get("energies", {}).items()
        },
        atom_labels=(
            None
            if payload.get("atom_labels") is None
            else [str(s) for s in payload["atom_labels"]]
        ),
        metadata=meta,
        occupancies=(
            None if occ_raw is None else np.asarray(occ_raw, dtype=np.float64)
        ),
        magnetic_moments=(
            None if mag_raw is None else np.asarray(mag_raw, dtype=np.float64)
        ),
        site_ids=(
            None if sid_raw is None else np.asarray(sid_raw, dtype=np.int64)
        ),
        selective_dynamics=(
            None if sd_raw is None else np.asarray(sd_raw, dtype=bool)
        ),
    )


def _wrap_string(val: str, indent: int, prefix: str, suffix: str) -> list[str]:
    """Formats a potentially long Python string literal within ``_MAX_COL``."""
    single = f"{' ' * indent}{prefix}{val!r}{suffix}"
    if len(single) <= _MAX_COL:
        return [single]
    pad = " " * (indent + 4)
    avail = max(16, _MAX_COL - len(pad) - 4)
    chunks = [val[i : i + avail] for i in range(0, max(1, len(val)), avail)]
    lines = [f"{' ' * indent}{prefix}("]
    for chunk in chunks:
        lines.append(f"{pad}{chunk!r}")
    lines.append(f"{' ' * indent}){suffix}")
    return lines


def _format_mapping_expr(
    value: Mapping[Any, Any],
    indent: int,
    prefix: str,
    suffix: str,
) -> list[str]:
    """Formats a Python dictionary literal within ``_MAX_COL``."""
    pad = " " * indent
    inline_parts = [
        f"{str(k)!r}: {_inline_scalar(v)}" for k, v in value.items()
    ]
    if all("\n" not in p for p in inline_parts) and not any(
        "UNSUPPORTED" in p for p in inline_parts
    ):
        cand = f"{pad}{prefix}{{{', '.join(inline_parts)}}}{suffix}"
        if len(cand) <= _MAX_COL:
            return [cand]
    lines = [f"{pad}{prefix}{{"]
    for k, v in value.items():
        lines.extend(
            format_py_expr(
                v, indent=indent + 4, prefix=f"{str(k)!r}: ", suffix=","
            )
        )
    lines.append(f"{pad}}}{suffix}")
    return lines


def format_py_expr(
    value: Any,
    indent: int = 0,
    prefix: str = "",
    suffix: str = "",
) -> list[str]:
    """Formats a Python literal expression guaranteed ``<= 78`` columns."""
    pad = " " * indent
    if isinstance(value, np.ndarray):
        value = to_json_safe(value)
    if value is None or isinstance(value, (bool, int, float)):
        lit = repr(float(value)) if isinstance(value, float) else repr(value)
        return [f"{pad}{prefix}{lit}{suffix}"]
    if isinstance(value, str):
        return _wrap_string(value, indent, prefix, suffix)
    if isinstance(value, Mapping):
        return _format_mapping_expr(value, indent, prefix, suffix)
    if not isinstance(value, (tuple, list)):
        return _wrap_string(str(value), indent, prefix, suffix)

    is_tuple = isinstance(value, tuple)
    open_ch, close_ch = ("(", ")") if is_tuple else ("[", "]")
    items = list(value)
    trailing_comma = is_tuple and len(items) == 1

    inline_items = [_inline_scalar(it) for it in items]
    if all("UNSUPPORTED" not in s for s in inline_items):
        comma = "," if trailing_comma else ""
        body = ", ".join(inline_items) + comma
        cand = f"{pad}{prefix}{open_ch}{body}{close_ch}{suffix}"
        if len(cand) <= _MAX_COL:
            return [cand]

    lines = [f"{pad}{prefix}{open_ch}"]
    for it in items:
        lines.extend(format_py_expr(it, indent=indent + 4, suffix=","))
    lines.append(f"{pad}{close_ch}{suffix}")
    return lines


def _inline_scalar(value: Any) -> str:
    """Returns compact 1-line literal if simple, or sentinel otherwise."""
    if value is None or isinstance(value, (bool, int)):
        return repr(value)
    if isinstance(value, float):
        return repr(float(value))
    if isinstance(value, str) and len(value) <= 32:
        return repr(value)
    if isinstance(value, (list, tuple)) and len(value) <= 4:
        subs = [_inline_scalar(x) for x in value]
        if all("UNSUPPORTED" not in s for s in subs):
            if isinstance(value, tuple):
                comma = "," if len(subs) == 1 else ""
                return f"({', '.join(subs)}{comma})"
            return f"[{', '.join(subs)}]"
    return "UNSUPPORTED"


def format_call_stmt(
    lhs: str,
    func_name: str,
    pos_args: Sequence[Any],
    kw_args: Sequence[tuple[str, Any]],
    *,
    raw_first_arg: str | None = None,
) -> list[str]:
    """Formats ``lhs = func_name(...)`` guaranteed within ``_MAX_COL``."""
    arg_strs: list[str] = []
    if raw_first_arg is not None:
        arg_strs.append(raw_first_arg)
    can_inline = True
    for arg in pos_args:
        s = _inline_scalar(arg)
        if "UNSUPPORTED" in s:
            can_inline = False
        arg_strs.append(s)
    for key, val in kw_args:
        s = _inline_scalar(val)
        if "UNSUPPORTED" in s:
            can_inline = False
        arg_strs.append(f"{key}={s}")

    if can_inline:
        one_line = f"{lhs} = {func_name}({', '.join(arg_strs)})"
        if len(one_line) <= _MAX_COL:
            return [one_line]

    lines = [f"{lhs} = {func_name}("]
    if raw_first_arg is not None:
        lines.append(f"    {raw_first_arg},")
    for arg in pos_args:
        lines.extend(format_py_expr(arg, indent=4, suffix=","))
    for key, val in kw_args:
        lines.extend(
            format_py_expr(val, indent=4, prefix=f"{key}=", suffix=",")
        )
    lines.append(")")
    return lines


def format_atoms_init(
    atoms: structure.AtomsData,
    var_name: str,
) -> list[str]:
    """Emits ``<= 78``-column code reconstructing ``atoms`` bit-exactly."""
    d = atoms_to_dict(atoms)
    lines = [f"{var_name} = xm.AtomsData("]
    lines.extend(
        format_py_expr(d["symbols"], indent=4, prefix="symbols=", suffix=",")
    )
    lines.append("    positions=np.array(")
    lines.extend(format_py_expr(d["positions"], indent=8, suffix=","))
    lines.append("        dtype=np.float64,")
    lines.append("    ),")
    if d["cell"] is not None:
        lines.append("    cell=np.array(")
        lines.extend(format_py_expr(d["cell"], indent=8, suffix=","))
        lines.append("        dtype=np.float64,")
        lines.append("    ),")
    if any(d["pbc"]):
        pbc_tuple = (bool(d["pbc"][0]), bool(d["pbc"][1]), bool(d["pbc"][2]))
        lines.extend(
            format_py_expr(pbc_tuple, indent=4, prefix="pbc=", suffix=",")
        )
    if d["bonds"]:
        lines.append("    bonds=[")
        for b in d["bonds"]:
            b_shift = (b["shift"][0], b["shift"][1], b["shift"][2])
            lines.append("        xm.Bond(")
            lines.append(f"            i={b['i']},")
            lines.append(f"            j={b['j']},")
            lines.append(f"            order={repr(float(b['order']))},")
            lines.append(f"            shift={b_shift!r},")
            lines.append(f"            stereo={b['stereo']!r},")
            lines.append("        ),")
        lines.append("    ],")
    for arr_key, dtype_str in (
        ("charges", "np.float64"),
        ("velocities", "np.float64"),
        ("forces", "np.float64"),
        ("occupancies", "np.float64"),
        ("magnetic_moments", "np.float64"),
        ("site_ids", "np.int64"),
        ("selective_dynamics", "bool"),
    ):
        if d[arr_key] is not None:
            lines.append(f"    {arr_key}=np.array(")
            lines.extend(format_py_expr(d[arr_key], indent=8, suffix=","))
            lines.append(f"        dtype={dtype_str},")
            lines.append("    ),")
    if d["energies"]:
        lines.extend(
            format_py_expr(
                d["energies"], indent=4, prefix="energies=", suffix=","
            )
        )
    if d["atom_labels"] is not None:
        lines.extend(
            format_py_expr(
                d["atom_labels"], indent=4, prefix="atom_labels=", suffix=","
            )
        )
    meta_out = dict(d["metadata"])
    if d["site_species"] is not None:
        meta_out["site_species"] = d["site_species"]
    if meta_out:
        lines.extend(
            format_py_expr(meta_out, indent=4, prefix="metadata=", suffix=",")
        )
    lines.append(")")
    return lines


def _opt_kwargs(
    params: Mapping[str, Any],
    defaults: Sequence[tuple[str, Any]],
) -> list[tuple[str, Any]]:
    """Collects ``(key, val)`` kwargs that differ from ``defaults``."""
    out: list[tuple[str, Any]] = []
    for key, default_val in defaults:
        if key in params and params[key] != default_val:
            val = params[key]
            if key in ("hkl", "axes", "fault_shift") and isinstance(val, list):
                val = tuple(val)
            out.append((key, val))
    return out


def _fmt_wrap_or_center(
    op_kind: str,
    params: Mapping[str, Any],
    var_name: str,
) -> list[str]:
    """Formats ``wrap_positions`` and ``center_in_cell`` method calls."""
    if op_kind == "wrap_positions":
        tol = float(params.get("tol", 1e-9))
        if tol == 1e-9:
            return [f"{var_name} = {var_name}.wrap_positions()"]
        return format_call_stmt(
            var_name, f"{var_name}.wrap_positions", [], [("tol", tol)]
        )
    axes = tuple(int(a) for a in params.get("axes", [0, 1, 2]))
    if axes == (0, 1, 2):
        return [f"{var_name} = {var_name}.center_in_cell()"]
    return format_call_stmt(
        var_name, f"{var_name}.center_in_cell", [], [("axes", axes)]
    )


def _fmt_dope_or_disorder(
    op_kind: str,
    params: Mapping[str, Any],
    var_name: str,
) -> list[str]:
    """Formats ``dope_sublattice`` and ``realize_disordered_supercell``."""
    if op_kind == "dope_sublattice":
        if params.get("deterministic_python_seed", True):
            kws = _opt_kwargs(params, [("seed", 0)])
            return format_call_stmt(
                f"{var_name}, _doping_report",
                "xm.dope_sublattice",
                [
                    params["target_symbol"],
                    params["dopant_symbol"],
                    float(params["fraction"]),
                ],
                kws,
                raw_first_arg=var_name,
            )
        return format_call_stmt(
            var_name,
            "xm.substitute_sites",
            [params["substituted_site_ids"], params["dopant_symbol"]],
            [],
            raw_first_arg=var_name,
        )
    sc_arg = params.get("supercell", [2, 2, 2])
    if (
        isinstance(sc_arg, list)
        and len(sc_arg) == 3
        and not isinstance(sc_arg[0], list)
    ):
        sc_arg = tuple(int(v) for v in sc_arg)
    kws = [("supercell", sc_arg), *_opt_kwargs(params, [("seed", 0)])]
    return format_call_stmt(
        f"{var_name}, _disorder_report",
        "xm.realize_disordered_supercell",
        [],
        kws,
        raw_first_arg=var_name,
    )


def _fmt_coherent_interface(
    params: Mapping[str, Any],
    var_name: str,
    step_idx: int,
) -> list[str]:
    """Formats ``build_coherent_interface`` with exact top-slab literal."""
    top_var = f"_top_slab_{step_idx}"
    top_atoms = atoms_from_dict(params["top_slab"])
    lines = format_atoms_init(top_atoms, top_var)
    kws = _opt_kwargs(
        params,
        [
            ("interface_gap", 2.2),
            ("vacuum", 12.0),
            ("strain_top", True),
            ("mode", "atomistic"),
        ],
    )
    arg_pairs = [var_name, top_var] + [
        f"{k}={_inline_scalar(v)}" for k, v in kws
    ]
    joined = ", ".join(arg_pairs)
    one = f"{var_name} = xm.build_coherent_interface({joined})"
    if len(one) <= _MAX_COL and all(
        "UNSUPPORTED" not in s for s in arg_pairs
    ):
        lines.append(one)
        return lines
    lines.append(f"{var_name} = xm.build_coherent_interface(")
    lines.append(f"    {var_name},")
    lines.append(f"    {top_var},")
    for k, v in kws:
        lines.extend(format_py_expr(v, indent=4, prefix=f"{k}=", suffix=","))
    lines.append(")")
    return lines


def format_operation_lines(
    op_kind: str,
    params: Mapping[str, Any],
    var_name: str,
    step_idx: int,
) -> list[str]:
    """Formats one ``EditOperation`` into ``<= 78``-col Python statements."""
    if op_kind in ("wrap_positions", "center_in_cell"):
        return _fmt_wrap_or_center(op_kind, params, var_name)
    if op_kind in ("dope_sublattice", "realize_disordered_supercell"):
        return _fmt_dope_or_disorder(op_kind, params, var_name)
    if op_kind == "build_coherent_interface":
        return _fmt_coherent_interface(params, var_name, step_idx)
    return _format_standard_op(op_kind, params, var_name)


_STANDARD_OP_SPECS: dict[
    str, tuple[str, tuple[str, ...], tuple[tuple[str, Any], ...]]
] = {
    "add_atom": (
        "xm.add_atom",
        ("symbol", "position"),
        (
            ("fractional", False),
            ("site_id", None),
            ("charge", None),
            ("magnetic_moment", None),
            ("occupancy", 1.0),
            ("label", None),
            ("selective_dynamics", None),
        ),
    ),
    "remove_sites": (
        "xm.remove_sites",
        ("targets",),
        (("by_index", False),),
    ),
    "set_positions": (
        "xm.set_positions",
        ("positions",),
        (("site_ids", None), ("indices", None), ("fractional", False)),
    ),
    "set_selective_dynamics": (
        "xm.set_selective_dynamics",
        ("mask",),
        (("site_ids", None), ("indices", None)),
    ),
    "substitute_sites": (
        "xm.substitute_sites",
        ("targets", "new_symbol"),
        (("by_index", False),),
    ),
    "set_cell": (
        "xm.set_cell",
        ("cell",),
        (("scale_atoms", True),),
    ),
    "make_supercell": ("xm.make_supercell", ("matrix",), ()),
    "build_slab": (
        "xm.build_slab",
        ("hkl",),
        (
            ("layers", 4),
            ("vacuum", 12.0),
            ("shift", 0.0),
            ("min_inplane_length", 0.0),
            ("orthogonalize", False),
            ("center", True),
        ),
    ),
    "apply_strain": (
        "xm.apply_strain",
        ("strain",),
        (("mode", "engineering"),),
    ),
    "transform_sites": (
        "xm.transform_sites",
        (),
        (
            ("site_ids", None),
            ("indices", None),
            ("translation", None),
            ("rotation_deg", 0.0),
            ("axis", [0.0, 0.0, 1.0]),
            ("pivot", "com"),
        ),
    ),
    "create_vacancy": (
        "xm.create_vacancy",
        ("site_id",),
        (("by_index", False),),
    ),
    "create_antisite": (
        "xm.create_antisite",
        ("site_id", "new_symbol"),
        (("swap_site_id", None), ("by_index", False)),
    ),
    "create_interstitial": (
        "xm.create_interstitial",
        ("symbol",),
        (("position", "voronoi"), ("fractional", True), ("rank", 0)),
    ),
    "create_defect_complex": ("xm.create_defect_complex", ("steps",), ()),
    "create_stacking_fault": (
        "xm.create_stacking_fault",
        ("hkl", "fault_shift"),
        (("layers", 6), ("vacuum", 12.0), ("mode", "atomistic")),
    ),
    "build_mirror_twin_boundary": (
        "xm.build_mirror_twin_boundary",
        ("hkl",),
        (("layers_per_grain", 4), ("merge_tol", 0.5), ("mode", "atomistic")),
    ),
    "apply_dislocation_field": (
        "xm.apply_dislocation_field",
        ("burgers_vector",),
        (
            ("line_direction", [0.0, 0.0, 1.0]),
            ("core_point", None),
            ("kind", "screw"),
            ("poisson_ratio", 0.3),
            ("mode", "atomistic"),
        ),
    ),
    "niggli_reduce": ("xm.niggli_reduce", (), (("eps", 1e-5),)),
    "find_primitive_cell": (
        "xm.find_primitive_cell",
        (),
        (("symprec", 1e-3),),
    ),
    "standardize_cell": (
        "xm.standardize_cell",
        (),
        (("to_primitive", False), ("symprec", 1e-3)),
    ),
}


def _format_standard_op(
    op_kind: str,
    params: Mapping[str, Any],
    var_name: str,
) -> list[str]:
    """Formats standard single-structure ``xm.<op>(atoms, ...)`` calls."""
    if op_kind not in _STANDARD_OP_SPECS:
        raise exceptions.StructureError(f"Unknown edit operation {op_kind!r}.")
    fn_name, pos_keys, default_kws = _STANDARD_OP_SPECS[op_kind]
    pos_vals: list[Any] = []
    for k in pos_keys:
        val = params.get(k)
        if k in ("hkl", "fault_shift") and isinstance(val, list):
            val = tuple(val)
        pos_vals.append(val)
    if (
        op_kind in ("substitute_sites", "create_antisite")
        and pos_vals[-1] is None
    ):
        pos_vals.pop()
    kws = _opt_kwargs(params, default_kws)
    return format_call_stmt(
        var_name, fn_name, pos_vals, kws, raw_first_arg=var_name
    )


def generate_session_python_code(
    pristine: structure.AtomsData,
    operations: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    var_name: str = "atoms",
    source_expr: str | None = None,
) -> str:
    """Generates a runnable ``<= 80``-col Python script replaying all edits."""
    if not var_name.isidentifier():
        raise exceptions.StructureError(
            f"Invalid Python variable identifier: {var_name!r}."
        )
    body_lines: list[str] = []
    if source_expr is not None:
        init_line = f"{var_name} = {source_expr.strip()}"
        if len(init_line) <= _MAX_COL:
            body_lines.append(init_line)
        else:
            body_lines.extend(
                [f"{var_name} = (", f"    {source_expr.strip()}", ")"]
            )
    else:
        body_lines.extend(format_atoms_init(pristine, var_name))
    for idx, (op_kind, params) in enumerate(operations):
        body_lines.extend(
            format_operation_lines(op_kind, params, var_name, idx)
        )
    imports = ["import xkcd_matchem as xm"]
    if any("np." in line for line in body_lines):
        imports.insert(0, "import numpy as np")
    lines = [*imports, "", *body_lines]
    return "\n".join(lines) + "\n"
