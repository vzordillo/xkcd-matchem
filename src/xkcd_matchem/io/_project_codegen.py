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
"""PEP-8 <=80-column Python script generator for .xkcdmc.json StudioProject."""
# pylint: disable=too-many-lines

from __future__ import annotations

import ast
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import importlib
import math
import re
import textwrap
from typing import TYPE_CHECKING
from typing import Any
import warnings

from xkcd_matchem.core import _editor_codegen
from xkcd_matchem.core import exceptions
from xkcd_matchem.style import patterns


if TYPE_CHECKING:
    from xkcd_matchem.io import project as project_mod


__all__ = [
    "ProjectReproducibilityWarning",
    "project_to_python",
]

_MAX_COL = 78


class ProjectReproducibilityWarning(UserWarning):
    """Warning emitted when GUI-only transforms or raster imports exist."""


def _safe_ident(prefix: str, raw: str, used: set[str]) -> str:
    """Converts an arbitrary ID into a unique valid Python identifier."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", str(raw).strip()).strip("_")
    if not cleaned:
        cleaned = "item"
    cand = f"{prefix}_{cleaned}"
    if not cand[0].isalpha() and cand[0] != "_":
        cand = f"_{cand}"
    base = cand[:36]
    out = base
    idx = 2
    while out in used or not out.isidentifier():
        out = f"{base}_{idx}"
        idx += 1
    used.add(out)
    return out


def _wrap_comment(text: str, indent: int = 0, tag: str = "# ") -> list[str]:
    """Wraps a comment cleanly within ``_MAX_COL`` columns."""
    pad = " " * indent
    first_prefix = f"{pad}{tag}"
    sub_prefix = f"{pad}#   " if "NOTE [" in tag else f"{pad}# "
    width = max(28, _MAX_COL)
    wrapped = textwrap.wrap(
        text,
        width=width,
        initial_indent=first_prefix,
        subsequent_indent=sub_prefix,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped or [f"{pad}#"]


def _norm_codegen_val(value: Any) -> Any:
    """Normalizes JSON/NumPy values while preserving ``_RawExpr`` tokens."""
    if isinstance(value, _RawExpr):
        return value
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _norm_codegen_val(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_norm_codegen_val(v) for v in value)
    if isinstance(value, list):
        return [_norm_codegen_val(v) for v in value]
    return _editor_codegen.to_json_safe(value)


def _inline_lit(value: Any) -> str:
    """Formats a short inline Python literal or returns sentinel."""
    if isinstance(value, _RawExpr):
        return (
            value.code
            if ("\n" not in value.code and len(value.code) <= 36)
            else "UNSUPPORTED"
        )
    if value is None or isinstance(value, (bool, int, float)):
        return repr(float(value)) if isinstance(value, float) else repr(value)
    if isinstance(value, str) and len(value) <= 30 and "\n" not in value:
        return repr(value)
    if isinstance(value, (list, tuple)) and len(value) <= 4:
        subs = [_inline_lit(v) for v in value]
        if all("UNSUPPORTED" not in s for s in subs):
            comma = "," if (isinstance(value, tuple) and len(subs) == 1) else ""
            op_c, cl_c = ("(", ")") if isinstance(value, tuple) else ("[", "]")
            return f"{op_c}{', '.join(subs)}{comma}{cl_c}"
    return "UNSUPPORTED"


def _wrap_str_lit(
    val: str, indent: int, prefix: str = "", suffix: str = ""
) -> list[str]:
    """Formats a string literal guaranteed within ``_MAX_COL``."""
    pad = " " * indent
    single = f"{pad}{prefix}{val!r}{suffix}"
    if len(single) <= _MAX_COL and "\n" not in val:
        return [single]
    inner_pad = " " * (indent + 4)
    avail = max(12, _MAX_COL - len(inner_pad) - 6)
    chunks = [
        val[i : i + avail] for i in range(0, max(1, len(val)), avail)
    ]
    lines = [f"{pad}{prefix}("]
    for ch in chunks:
        lines.append(f"{inner_pad}{ch!r}")
    lines.append(f"{pad}){suffix}")
    return lines


def _fmt_mapping_expr(
    value: Mapping[Any, Any], indent: int, prefix: str, suffix: str
) -> list[str]:
    """Formats a mapping literal at ``indent`` within ``_MAX_COL``."""
    pad = " " * indent
    parts = [f"{str(k)!r}: {_inline_lit(v)}" for k, v in value.items()]
    if all("UNSUPPORTED" not in p for p in parts):
        cand = f"{pad}{prefix}{{{', '.join(parts)}}}{suffix}"
        if len(cand) <= _MAX_COL:
            return [cand]
    lines = [f"{pad}{prefix}{{"]
    for k, v in value.items():
        k_str = f"{str(k)!r}: "
        if len(" " * (indent + 4) + k_str) > _MAX_COL - 16:
            lines.extend(_wrap_str_lit(str(k), indent + 4, suffix=":"))
            lines.extend(_fmt_expr(v, indent + 8, suffix=","))
        else:
            lines.extend(_fmt_expr(v, indent + 4, prefix=k_str, suffix=","))
    lines.append(f"{pad}}}{suffix}")
    return lines


def _fmt_seq_expr(
    value: list[Any] | tuple[Any, ...], indent: int, prefix: str, suffix: str
) -> list[str]:
    """Formats a list or tuple literal at ``indent`` within ``_MAX_COL``."""
    pad = " " * indent
    is_tup = isinstance(value, tuple)
    op_c, cl_c = ("(", ")") if is_tup else ("[", "]")
    items = list(value)
    subs = [_inline_lit(it) for it in items]
    if all("UNSUPPORTED" not in s for s in subs):
        comma = "," if (is_tup and len(items) == 1) else ""
        cand = f"{pad}{prefix}{op_c}{', '.join(subs)}{comma}{cl_c}{suffix}"
        if len(cand) <= _MAX_COL:
            return [cand]
    lines = [f"{pad}{prefix}{op_c}"]
    for it in items:
        lines.extend(_fmt_expr(it, indent + 4, suffix=","))
    lines.append(f"{pad}{cl_c}{suffix}")
    return lines


def _fmt_expr(
    value: Any,
    indent: int = 0,
    prefix: str = "",
    suffix: str = "",
) -> list[str]:
    """Formats a Python literal expression at ``indent`` within ``_MAX_COL``."""
    value = _norm_codegen_val(value)
    pad = " " * indent
    if isinstance(value, _RawExpr):
        return _fmt_arg_lines(value, indent, prefix=prefix, suffix=suffix)
    if value is None or isinstance(value, (bool, int, float)):
        lit = repr(float(value)) if isinstance(value, float) else repr(value)
        cand = f"{pad}{prefix}{lit}{suffix}"
        return (
            [cand]
            if len(cand) <= _MAX_COL
            else [
                f"{pad}{prefix}(",
                f"{' ' * (indent + 4)}{lit}",
                f"{pad}){suffix}",
            ]
        )
    if isinstance(value, Mapping):
        return _fmt_mapping_expr(value, indent, prefix, suffix)
    if isinstance(value, (list, tuple)):
        return _fmt_seq_expr(value, indent, prefix, suffix)
    return _wrap_str_lit(
        value if isinstance(value, str) else str(value),
        indent,
        prefix,
        suffix,
    )


def _fmt_np_array(
    arr_val: Any,
    indent: int,
    *,
    dtype: str = "np.float64",
    prefix: str = "",
    suffix: str = "",
) -> list[str]:
    """Formats ``np.array(..., dtype=...)`` cleanly within ``_MAX_COL``."""
    pad = " " * indent
    clean = _editor_codegen.to_json_safe(arr_val)
    inline = _inline_lit(clean)
    if "UNSUPPORTED" not in inline:
        cand = f"{pad}{prefix}np.array({inline}, dtype={dtype}){suffix}"
        if len(cand) <= _MAX_COL:
            return [cand]
    lines = [f"{pad}{prefix}np.array("]
    lines.extend(_fmt_expr(clean, indent + 4, suffix=","))
    lines.append(f"{' ' * (indent + 4)}dtype={dtype},")
    lines.append(f"{pad}){suffix}")
    return lines


class _RawExpr:
    """Wrapper emitting an already-valid Python identifier or expression."""

    def __init__(self, code: str) -> None:
        self.code = code


def _fmt_arg_lines(
    val: Any, indent: int, prefix: str = "", suffix: str = ","
) -> list[str]:
    """Formats either a ``_RawExpr`` or literal argument at ``indent``."""
    pad = " " * indent
    if isinstance(val, _RawExpr):
        cand = f"{pad}{prefix}{val.code}{suffix}"
        if len(cand) <= _MAX_COL and "\n" not in val.code:
            return [cand]
        raw_lines = val.code.splitlines()
        out = [f"{pad}{prefix}{raw_lines[0]}"]
        for mid in raw_lines[1:]:
            out.append(f"{pad}{mid}")
        out[-1] = f"{out[-1]}{suffix}"
        return out
    return _fmt_expr(val, indent, prefix=prefix, suffix=suffix)


def _fmt_call(
    indent: int,
    lhs: str | None,
    func_name: str,
    pos_args: Sequence[Any] = (),
    kw_args: Sequence[tuple[str, Any]] = (),
) -> list[str]:
    """Formats ``[lhs = ]func_name(...)`` at ``indent`` within ``_MAX_COL``."""
    pad = " " * indent
    head_prefix = f"{lhs} = " if lhs else ""
    inline_parts: list[str] = []
    can_inline = True
    for arg in pos_args:
        if isinstance(arg, _RawExpr) and "\n" not in arg.code:
            inline_parts.append(arg.code)
        else:
            s = _inline_lit(arg)
            if "UNSUPPORTED" in s:
                can_inline = False
            inline_parts.append(s)
    for k, v in kw_args:
        if isinstance(v, _RawExpr) and "\n" not in v.code:
            inline_parts.append(f"{k}={v.code}")
        else:
            s = _inline_lit(v)
            if "UNSUPPORTED" in s:
                can_inline = False
            inline_parts.append(f"{k}={s}")
    if can_inline:
        cand = f"{pad}{head_prefix}{func_name}({', '.join(inline_parts)})"
        if len(cand) <= _MAX_COL:
            return [cand]
    lines = [f"{pad}{head_prefix}{func_name}("]
    for arg in pos_args:
        lines.extend(_fmt_arg_lines(arg, indent + 4, suffix=","))
    for k, v in kw_args:
        lines.extend(_fmt_arg_lines(v, indent + 4, prefix=f"{k}=", suffix=","))
    lines.append(f"{pad})")
    return lines


def _rewrap_indented_line(line: str) -> list[str]:
    """Re-wraps a rare indented literal or call line exceeding ``_MAX_COL``."""
    if len(line) <= _MAX_COL or not line.strip():
        return [line]
    lead = len(line) - len(line.lstrip(" "))
    stripped = line.strip()
    has_comma = stripped.endswith(",")
    core = stripped[:-1].strip() if has_comma else stripped
    suffix = "," if has_comma else ""

    # Case 1: single-line assignment call `lhs = fn(a, b, k=v)`
    if not has_comma and "=" in core:
        try:
            tree = ast.parse(core)
        except SyntaxError:
            tree = None
        if (
            tree is not None
            and len(tree.body) == 1
            and isinstance(tree.body[0], ast.Assign)
            and isinstance(tree.body[0].value, ast.Call)
        ):
            assign = tree.body[0]
            call = assign.value
            if isinstance(call, ast.Call):
                lhs_src = ast.get_source_segment(core, assign.targets[0]) or ""
                fn_src = ast.get_source_segment(core, call.func) or ""
                p_args = [
                    _RawExpr(ast.get_source_segment(core, a) or "")
                    for a in call.args
                ]
                k_args = [
                    (
                        kw.arg or "",
                        _RawExpr(ast.get_source_segment(core, kw.value) or ""),
                    )
                    for kw in call.keywords
                    if kw.arg is not None
                ]
                return _fmt_call(lead, lhs_src, fn_src, p_args, k_args)

    # Case 2: `key=literal,` or `'key': literal,` or bare `literal,`
    m_kw = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*=)(.+)$", core)
    m_kv = re.match(r"^('[^']*':\s*|\"[^\"]*\":\s*)(.+)$", core)
    prefix = ""
    expr_txt = core
    if m_kw:
        prefix, expr_txt = m_kw.group(1), m_kw.group(2)
    elif m_kv:
        prefix, expr_txt = m_kv.group(1), m_kv.group(2)
    try:
        val = ast.literal_eval(expr_txt)
        if not prefix and not suffix and isinstance(val, str):
            pad = " " * lead
            avail = max(12, _MAX_COL - lead - 2)
            return [
                f"{pad}{val[i : i + avail]!r}"
                for i in range(0, max(1, len(val)), avail)
            ]
        return _fmt_expr(val, indent=lead, prefix=prefix, suffix=suffix)
    except (ValueError, SyntaxError):
        return [line]


def _indent_session_code(raw_code: str, indent: int = 4) -> list[str]:
    """Strips imports from ``StructureSession.to_python_code`` and indents."""
    pad = " " * indent
    body: list[str] = []
    started = False
    for ln in raw_code.splitlines():
        s = ln.strip()
        if not started:
            if not s or s.startswith(("import ", "from ")):
                continue
            started = True
        if not s:
            body.append("")
            continue
        indented = f"{pad}{ln}"
        if len(indented) <= _MAX_COL:
            body.append(indented)
        else:
            for sub in _rewrap_indented_line(indented):
                if len(sub) <= _MAX_COL:
                    body.append(sub)
                else:
                    body.extend(_rewrap_indented_line(sub))
    return body


def _emit_peaks_expr(peaks_raw: Any, indent: int) -> list[str]:
    """Formats a list of ``xm.Peak(...)`` objects within ``_MAX_COL``."""
    pad = " " * indent
    items = list(peaks_raw or [])
    if not items:
        return [f"{pad}peaks=[],"]
    lines = [f"{pad}peaks=["]
    for pk in items:
        if isinstance(pk, Mapping):
            pos = float(pk.get("position", pk.get("x", 0.0)))
            inten = float(pk.get("intensity", pk.get("y", 0.0)))
            lbl = str(pk.get("label", ""))
        elif isinstance(pk, Sequence) and not isinstance(pk, str):
            seq = list(pk)
            pos = float(seq[0])
            inten = float(seq[1]) if len(seq) >= 2 else 1.0
            lbl = str(seq[2]) if len(seq) >= 3 else ""
        else:
            continue
        kws = [("label", lbl)] if lbl else []
        call_lns = _fmt_call(indent + 4, None, "xm.Peak", [pos, inten], kws)
        call_lns[-1] = f"{call_lns[-1]},"
        lines.extend(call_lns)
    lines.append(f"{pad}],")
    return lines


def _emit_spectrum_ctor(
    lhs: str,
    data: Mapping[str, Any],
    default_kind: str,
    indent: int,
) -> list[str]:
    """Emits ``lhs = xm.Spectrum(...)`` (with optional peak broadening)."""
    pad = " " * indent
    kind = str(
        data.get("spectrum_kind", data.get("modality", default_kind))
    )
    x_lbl = str(
        data.get(
            "x_label",
            r"2$\theta$ (deg)" if kind == "xrd" else "Wavenumber (cm^-1)",
        )
    )
    y_lbl = str(data.get("y_label", "Intensity (arb. units)"))
    x_raw = data.get("x", data.get("two_theta"))
    y_raw = data.get("y", data.get("intensity"))
    peaks = data.get("peaks", [])
    lines: list[str] = []

    if x_raw is None or y_raw is None:
        p_pos = [
            float(p["position"] if isinstance(p, Mapping) else p[0])
            for p in peaks
        ]
        p_int = [
            float(p["intensity"] if isinstance(p, Mapping) else p[1])
            for p in peaks
        ]
        x_min = float(data.get("x_min", min(p_pos, default=400.0) - 50.0))
        x_max = float(data.get("x_max", max(p_pos, default=3600.0) + 50.0))
        n_pts = int(data.get("n_points", 400))
        fwhm = float(data.get("fwhm", 15.0))
        prof = str(data.get("profile", "lorentzian"))
        lines.extend(
            _fmt_call(
                indent,
                f"_{lhs}_x",
                "np.linspace",
                [x_min, x_max, n_pts],
            )
        )
        lines.extend(
            _fmt_call(
                indent,
                f"_{lhs}_y",
                "xm.broaden_peaks",
                [p_pos, p_int, _RawExpr(f"_{lhs}_x")],
                [("fwhm", fwhm), ("profile", prof)],
            )
        )
        lines.append(f"{pad}{lhs} = xm.Spectrum(")
        lines.append(f"{' ' * (indent + 4)}x=_{lhs}_x,")
        lines.append(f"{' ' * (indent + 4)}y=_{lhs}_y,")
    else:
        lines.append(f"{pad}{lhs} = xm.Spectrum(")
        lines.extend(
            _fmt_np_array(x_raw, indent + 4, prefix="x=", suffix=",")
        )
        lines.extend(
            _fmt_np_array(y_raw, indent + 4, prefix="y=", suffix=",")
        )

    lines.extend(_fmt_expr(kind, indent + 4, prefix="kind=", suffix=","))
    lines.extend(_fmt_expr(x_lbl, indent + 4, prefix="x_label=", suffix=","))
    lines.extend(_fmt_expr(y_lbl, indent + 4, prefix="y_label=", suffix=","))
    if peaks:
        lines.extend(_emit_peaks_expr(peaks, indent + 4))
    lines.append(f"{pad})")
    return lines


def _emit_arr_map_field(
    key: str, tbl: Mapping[str, Any] | None, indent: int
) -> list[str]:
    """Formats an optional ``key={label: np.array(...)}`` ctor field."""
    if not tbl:
        return []
    pad = " " * indent
    out = [f"{pad}{key}={{"]
    for lbl, arr in tbl.items():
        out.extend(
            _fmt_np_array(arr, indent + 4, prefix=f"{str(lbl)!r}: ", suffix=",")
        )
    out.append(f"{pad}}},")
    return out


def _emit_bands_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.BandStructure(...)``."""
    pad = " " * indent
    k_dist = data.get("k_distances", data.get("k", [0.0, 1.0]))
    eigs = data.get("eigenvalues", [[[-1.0, 1.0], [-0.5, 1.5]]])
    lines = [
        f"{pad}{lhs} = xm.BandStructure(",
        *_fmt_np_array(k_dist, indent + 4, prefix="k_distances=", suffix=","),
        *_fmt_np_array(eigs, indent + 4, prefix="eigenvalues=", suffix=","),
        f"{' ' * (indent + 4)}"
        f"fermi_energy={float(data.get('fermi_energy', 0.0))!r},",
    ]
    if data.get("k_labels"):
        lines.extend(
            _fmt_expr(
                list(data["k_labels"]),
                indent + 4,
                prefix="k_labels=",
                suffix=",",
            )
        )
    if data.get("k_ticks"):
        tks = [float(v) for v in data["k_ticks"]]
        lines.extend(_fmt_expr(tks, indent + 4, prefix="k_ticks=", suffix=","))
    if data.get("occupations") is not None:
        lines.extend(
            _fmt_np_array(
                data["occupations"],
                indent + 4,
                prefix="occupations=",
                suffix=",",
            )
        )
    lines.extend(
        _emit_arr_map_field("projections", data.get("projections"), indent + 4)
    )
    lines.append(f"{pad})")
    return lines


def _emit_dos_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.DensityOfStates(...)``."""
    pad = " " * indent
    energies = data.get("energies", [-2.0, 0.0, 2.0])
    tdos = data.get("total_dos", [1.0, 0.0, 1.2])
    lines = [
        f"{pad}{lhs} = xm.DensityOfStates(",
        *_fmt_np_array(energies, indent + 4, prefix="energies=", suffix=","),
        *_fmt_np_array(tdos, indent + 4, prefix="total_dos=", suffix=","),
        f"{' ' * (indent + 4)}"
        f"fermi_energy={float(data.get('fermi_energy', 0.0))!r},",
    ]
    if data.get("spin_down_dos") is not None:
        lines.extend(
            _fmt_np_array(
                data["spin_down_dos"],
                indent + 4,
                prefix="spin_down_dos=",
                suffix=",",
            )
        )
    lines.extend(
        _emit_arr_map_field(
            "projected_dos", data.get("projected_dos"), indent + 4
        )
    )
    lines.append(f"{pad})")
    return lines


def _emit_cohp_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.CohpData(...)``."""
    pad = " " * indent
    lines = [
        f"{pad}{lhs} = xm.CohpData(",
        *_fmt_np_array(
            data["energies"], indent + 4, prefix="energies=", suffix=","
        ),
    ]
    for key in ("cohp", "icohp", "spin_down_cohp", "spin_down_icohp"):
        lines.extend(_emit_arr_map_field(key, data.get(key), indent + 4))
    ef = float(data.get("fermi_energy", 0.0))
    lines.append(f"{' ' * (indent + 4)}fermi_energy={ef!r},")
    if data.get("is_coop"):
        lines.append(f"{' ' * (indent + 4)}is_coop=True,")
    lines.append(f"{pad})")
    return lines


def _emit_phonons_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.PhononBandStructure(...)``."""
    pad = " " * indent
    q_dist = data.get("q_distances", data.get("k_distances", [0.0, 1.0]))
    freqs = data.get("frequencies", [[0.0, 4.0], [2.0, 5.0]])
    q_lbls = data.get("q_labels", data.get("k_labels", []))
    q_tks = data.get("q_ticks", data.get("k_ticks", []))
    lines = [
        f"{pad}{lhs} = xm.PhononBandStructure(",
        *_fmt_np_array(q_dist, indent + 4, prefix="q_distances=", suffix=","),
        *_fmt_np_array(freqs, indent + 4, prefix="frequencies=", suffix=","),
    ]
    if q_lbls:
        lines.extend(
            _fmt_expr(list(q_lbls), indent + 4, prefix="q_labels=", suffix=",")
        )
    if q_tks:
        tks = [float(x) for x in q_tks]
        lines.extend(_fmt_expr(tks, indent + 4, prefix="q_ticks=", suffix=","))
    lines.append(f"{pad})")
    return lines


def _emit_trajectory_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.Trajectory(...)`` from serialized frame dicts."""
    pad = " " * indent
    frames_raw = list(data.get("frames", []))
    frame_vars: list[_RawExpr] = []
    lines: list[str] = []
    for idx, f_dict in enumerate(frames_raw):
        f_atoms = _editor_codegen.atoms_from_dict(f_dict)
        f_var = f"_{lhs}_f{idx}"
        raw_init = "\n".join(_editor_codegen.format_atoms_init(f_atoms, f_var))
        lines.extend(_indent_session_code(raw_init, indent=indent))
        frame_vars.append(_RawExpr(f_var))

    lines.append(f"{pad}{lhs} = xm.Trajectory(")
    lines.append(f"{' ' * (indent + 4)}frames=[")
    for fv in frame_vars:
        lines.append(f"{' ' * (indent + 8)}{fv.code},")
    lines.append(f"{' ' * (indent + 4)}],")
    for key in ("times", "energies", "temperatures", "pressures"):
        if data.get(key) is not None:
            lines.extend(
                _fmt_np_array(
                    data[key], indent + 4, prefix=f"{key}=", suffix=","
                )
            )
    if data.get("metadata"):
        lines.extend(
            _fmt_expr(
                data["metadata"], indent + 4, prefix="metadata=", suffix=","
            )
        )
    lines.append(f"{pad})")
    return lines


_JS_CAMEL_TO_SNAKE: dict[str, str] = {
    "structureId": "structure_id", "twoTheta": "two_theta",
    "twoThetaRange": "two_theta_range", "xMin": "x_min", "xMax": "x_max",
    "nPoints": "n_points", "xLabel": "x_label", "yLabel": "y_label",
    "freqMHz": "spectrometer_mhz", "spectrometerMhz": "spectrometer_mhz",
    "ppmRange": "ppm_range", "bindingEnergy": "binding_energy",
    "kDistances": "k_distances", "fermiEnergy": "fermi_energy",
    "kLabels": "k_labels", "kTicks": "k_ticks", "totalDos": "total_dos",
    "projectedDos": "projected_dos", "spinDownDos": "spin_down_dos",
    "qDistances": "q_distances", "qLabels": "q_labels", "qTicks": "q_ticks",
    "currentDensity": "current_density", "chargeVoltage": "charge_voltage",
    "chargeCapacity": "charge_capacity", "bandGap": "band_gap",
    "fermiRange": "fermi_range", "yTrue": "y_true", "yPred": "y_pred",
}


def _norm_data_map(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Aliases common Browser Studio camelCase dataset keys to snake_case."""
    out = dict(raw)
    for camel, snake in _JS_CAMEL_TO_SNAKE.items():
        if camel in out and snake not in out:
            out[snake] = out[camel]
    return out


def _emit_dataset_lines(
    ds_id: str,
    ds_entry: Mapping[str, Any],
    ds_var: str,
    struct_vars: Mapping[str, str],
    indent: int,
) -> list[str]:
    """Emits Python lines reconstructing one ``datasets[ds_id]`` entry."""
    kind = str(ds_entry.get("kind", "")).strip().lower()
    data = _norm_data_map(dict(ds_entry.get("data", {})))
    lines = _wrap_comment(
        f"Dataset {ds_id!r} (kind={kind!r})", indent=indent
    )
    if kind == "xrd":
        ref_sid = str(data.get("structure_id", ""))
        has_xy = "x" in data or "two_theta" in data
        if ref_sid in struct_vars and not has_xy:
            kws: list[tuple[str, Any]] = []
            if "wavelength" in data:
                kws.append(("wavelength", float(data["wavelength"])))
            if "two_theta_range" in data:
                ttr = data["two_theta_range"]
                kws.append(("two_theta_range", (float(ttr[0]), float(ttr[1]))))
            if "fwhm" in data:
                kws.append(("fwhm", float(data["fwhm"])))
            lines.extend(
                _fmt_call(
                    indent,
                    ds_var,
                    "xm.compute_xrd",
                    [_RawExpr(struct_vars[ref_sid])],
                    kws,
                )
            )
        else:
            lines.extend(_emit_spectrum_ctor(ds_var, data, "xrd", indent))
    elif kind == "spectrum":
        lines.extend(_emit_spectrum_ctor(ds_var, data, "ir", indent))
    elif kind == "bands":
        lines.extend(_emit_bands_ctor(ds_var, data, indent))
    elif kind == "dos":
        lines.extend(_emit_dos_ctor(ds_var, data, indent))
    elif kind == "bands_dos":
        b_data = data.get("bands", data)
        d_data = data.get("dos", data)
        lines.extend(_emit_bands_ctor(f"{ds_var}_bands", b_data, indent))
        lines.extend(_emit_dos_ctor(f"{ds_var}_dos", d_data, indent))
        lines.append(
            f"{' ' * indent}{ds_var} = ({ds_var}_bands, {ds_var}_dos)"
        )
    elif kind == "cohp":
        lines.extend(_emit_cohp_ctor(ds_var, data, indent))
    elif kind == "phonons":
        lines.extend(_emit_phonons_ctor(ds_var, data, indent))
    elif kind in ("md_timeseries", "trajectory", "neb") and "frames" in data:
        lines.extend(_emit_trajectory_ctor(ds_var, data, indent))
    else:
        lines.extend(_fmt_expr(data, indent=indent, prefix=f"{ds_var} = "))
    lines.extend(
        _fmt_call_dict_assign("datasets", ds_id, ds_var, indent=indent)
    )
    return lines


def _fmt_call_dict_assign(
    dict_name: str, key: str, rhs_var: str, indent: int
) -> list[str]:
    """Formats ``dict_name[key] = rhs_var`` within ``_MAX_COL``."""
    pad = " " * indent
    one = f"{pad}{dict_name}[{key!r}] = {rhs_var}"
    if len(one) <= _MAX_COL:
        return [one]
    lines = [f"{pad}{dict_name}["]
    lines.extend(_wrap_str_lit(key, indent + 4))
    lines.append(f"{pad}] = {rhs_var}")
    return lines


def _camera_arg_expr(cam_raw: Any) -> Any:
    """Formats a camera preset string or ``xm.Camera(...)`` expression."""
    if isinstance(cam_raw, str):
        return cam_raw
    if isinstance(cam_raw, Mapping):
        kws: list[str] = []
        for key in ("azimuth", "elevation", "roll", "perspective", "zoom"):
            if key in cam_raw and cam_raw[key] is not None:
                kws.append(f"{key}={float(cam_raw[key])!r}")
        one_line = f"xm.Camera({', '.join(kws)})"
        if len(one_line) <= 50:
            return _RawExpr(one_line)
        body = "\n".join(f"    {kw}," for kw in kws)
        return _RawExpr(f"xm.Camera(\n{body}\n)")
    return None


def _emit_structure_2d_scene(
    scene: project_mod.ProjectScene,
    ax_var: str,
    s_var: _RawExpr,
    struct_vars: Mapping[str, str],
    theme_cfg: project_mod.ProjectTheme,
    indent: int,
    *,
    target_ax: str | None = None,
) -> list[str]:
    """Emits 2D skeletal molecule or reaction-scheme plot calls."""
    p = dict(scene.params)
    raw_style = p.get("style")
    if isinstance(raw_style, Mapping):
        if "show_cell" in raw_style and "show_cell" not in p:
            p["show_cell"] = bool(raw_style["show_cell"])
        if "show_labels" in raw_style and "show_labels" not in p:
            p["show_labels"] = bool(raw_style["show_labels"])
        mode_str = str(raw_style.get("mode", "ball_and_stick")).strip()
        p["style"] = mode_str or "ball_and_stick"
    ptype = (scene.plot_type or "").strip().lower()
    lhs = None if target_ax is not None else ax_var
    kws: list[tuple[str, Any]] = []
    if ptype == "reaction_scheme" and "reactants" in p and "products" in p:
        r_ids = [
            _RawExpr(struct_vars[r])
            for r in p["reactants"]
            if r in struct_vars
        ]
        p_ids = [
            _RawExpr(struct_vars[r])
            for r in p["products"]
            if r in struct_vars
        ]
        for opt_k in ("conditions_above", "conditions_below", "arrow"):
            if opt_k in p and p[opt_k] is not None:
                kws.append((opt_k, p[opt_k]))
        kws.append(("palette", p.get("palette", theme_cfg.element_palette)))
        kws.append(("preset", theme_cfg.preset))
        if scene.title:
            kws.append(("title", scene.title))
        if target_ax is not None:
            kws.append(("ax", _RawExpr(target_ax)))
        return _fmt_call(
            indent, lhs, "xm.plot_reaction_scheme", [r_ids, p_ids], kws
        )
    kws.extend(
        [
            ("mode", "2d"),
            ("palette", p.get("palette", theme_cfg.element_palette)),
            ("preset", theme_cfg.preset),
        ]
    )
    if scene.title:
        kws.append(("title", scene.title))
    if target_ax is not None:
        kws.append(("ax", _RawExpr(target_ax)))
    return _fmt_call(indent, lhs, "xm.plot_molecule", [s_var], kws)


def _emit_structure_scene(
    scene: project_mod.ProjectScene,
    ax_var: str,
    struct_vars: Mapping[str, str],
    theme_cfg: project_mod.ProjectTheme,
    indent: int,
    *,
    target_ax: str | None = None,
) -> list[str]:
    """Emits ``xm.plot_crystal`` / ``plot_molecule`` / ``plot_slab`` calls."""
    sid = scene.source_id
    if sid not in struct_vars:
        raise exceptions.StructureError(
            f"Scene {scene.scene_id!r} references unknown structure {sid!r}."
        )
    s_var = _RawExpr(struct_vars[sid])
    if scene.kind == "structure_2d":
        return _emit_structure_2d_scene(
            scene,
            ax_var,
            s_var,
            struct_vars,
            theme_cfg,
            indent,
            target_ax=target_ax,
        )

    p = dict(scene.params)
    raw_style = p.get("style")
    if isinstance(raw_style, Mapping):
        if "show_cell" in raw_style and "show_cell" not in p:
            p["show_cell"] = bool(raw_style["show_cell"])
        if "show_labels" in raw_style and "show_labels" not in p:
            p["show_labels"] = bool(raw_style["show_labels"])
        mode_str = str(raw_style.get("mode", "ball_and_stick")).strip()
        p["style"] = mode_str or "ball_and_stick"
    ptype = (scene.plot_type or "").strip().lower()
    cam_expr = _camera_arg_expr(p.get("camera"))
    kws: list[tuple[str, Any]] = []
    if "supercell" in p and ptype in ("slab", "crystal", "plot_crystal", ""):
        sc = p["supercell"]
        kws.append(("supercell", (int(sc[0]), int(sc[1]), int(sc[2]))))
    pos_args: list[Any]
    if ptype == "slab":
        kws.extend(_copy_known_kws(p, ("view", "vacuum_callout")))
        fn_name, pos_args = "xm.plot_slab", [s_var]
    elif ptype == "coordination":
        pos_args = [s_var, str(p.get("center", "Ti"))]
        if p.get("ligand") is not None:
            pos_args.append(str(p["ligand"]))
        fn_name = "xm.plot_coordination"
    elif ptype in ("molecule", "plot_molecule"):
        kws.append(("mode", "3d"))
        kws.extend(
            _copy_known_kws(
                p, ("style", "show_labels", "show_legend", "show_hbonds")
            )
        )
        fn_name, pos_args = "xm.plot_molecule", [s_var]
    else:
        kws.extend(
            _copy_known_kws(
                p,
                (
                    "style",
                    "show_cell",
                    "show_labels",
                    "show_legend",
                    "center_in_cell",
                    "boundary_atoms",
                ),
            )
        )
        fn_name, pos_args = "xm.plot_crystal", [s_var]

    if cam_expr is not None:
        kws.append(("camera", cam_expr))
    kws.append(("palette", p.get("palette", theme_cfg.element_palette)))
    kws.append(("preset", theme_cfg.preset))
    if scene.title:
        kws.append(("title", scene.title))
    if target_ax is not None:
        kws.append(("ax", _RawExpr(target_ax)))
    lhs = None if target_ax is not None else ax_var
    return _fmt_call(indent, lhs, fn_name, pos_args, kws)


def _copy_known_kws(
    params: Mapping[str, Any],
    allowed: Sequence[str],
    tuple_keys: frozenset[str] = frozenset(),
) -> list[tuple[str, Any]]:
    """Extracts present kwargs from ``params``, coercing tuple ranges."""
    out: list[tuple[str, Any]] = []
    for k in allowed:
        if k in params and params[k] is not None:
            val = params[k]
            if k in tuple_keys and isinstance(val, (list, tuple)):
                val = tuple(val)
            out.append((k, val))
    return out


_TUPLE_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "two_theta_range", "ppm_range", "ylim", "xlim", "fit_range",
        "fermi_range", "corners", "left_leg", "right_leg",
    }
)


def _pick_key(data: Mapping[str, Any], candidates: Sequence[str]) -> str:
    """Returns the first present key in ``data`` from ``candidates``."""
    return next((k for k in candidates if k in data), candidates[0])


_DIRECT_CONTAINER_PLOTTERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "xrd": (
        "xm.plot_xrd",
        ("wavelength", "two_theta_range", "fwhm", "label_peaks", "shade"),
    ),
    "spectrum": (
        "xm.plot_spectrum",
        ("invert_x", "show_sticks", "annotate_peaks", "fill_under", "shade"),
    ),
    "bands": ("xm.plot_bands", ("ylim", "shift_fermi", "fatband")),
    "dos": ("xm.plot_dos", ("orientation", "xlim", "shift_fermi", "shade")),
    "cohp": (
        "xm.plot_cohp",
        (
            "interactions", "minus_cohp", "integrated", "xlim", "ylim",
            "orientation", "shade_lobes",
        ),
    ),
    "phonons": (
        "xm.plot_phonon_bands",
        ("unit", "ylim", "highlight_imaginary"),
    ),
}

_PAIR_DICT_PLOTTERS: dict[
    str,
    tuple[
        str,
        tuple[str, ...],
        tuple[str, ...] | None,
        tuple[str, ...],
        tuple[str, ...],
    ],
] = {
    "cv": (
        "xm.plot_cyclic_voltammetry", ("potential", "scans", "x"),
        ("current", "y"), (),
        ("convention", "annotate_peaks", "show_e_half", "show_scan_arrows",
         "scan_labels"),
    ),
    "tafel": (
        "xm.plot_tafel", ("overpotential", "eta", "y"),
        ("current_density", "j", "x"), (),
        ("unit", "fit_range", "annotate_slope"),
    ),
    "battery": (
        "xm.plot_battery_profile", ("capacity", "x"), ("voltage", "y"),
        ("charge_voltage", "charge_capacity", "cycle_labels"),
        ("plateau_shade", "capacity_unit"),
    ),
    "dqdv": (
        "xm.plot_dqdv", ("voltage", "x"), ("capacity", "y"),
        ("charge_voltage", "charge_capacity"),
        ("smooth_window", "annotate_peaks", "capacity_unit"),
    ),
    "hull_2d": (
        "xm.plot_phase_diagram_2d", ("compositions", "x"), ("energies", "y"),
        ("labels",), ("xlabel",),
    ),
    "ternary": (
        "xm.plot_ternary_phase_diagram", ("compositions",), None,
        ("energies", "labels"), ("corners", "show_grid", "shade"),
    ),
    "eos": (
        "xm.plot_eos", ("volumes", "x"), ("energies", "y"), (),
        ("fit_birch_murnaghan", "energy_basis"),
    ),
    "volcano": (
        "xm.plot_volcano", ("descriptors", "x"), ("activities", "y"),
        ("labels",),
        ("left_leg", "right_leg", "fit_legs", "peak_shade", "xlabel", "ylabel",
         "invert_y"),
    ),
    "rdf": (
        "xm.plot_rdf", ("r", "r_vals", "x"), ("g", "g_vals", "y"), (),
        ("unit",),
    ),
    "parity": (
        "xm.plot_parity", ("y_true", "reference", "x"),
        ("y_pred", "predicted", "y"), (), ("unit", "show_metrics"),
    ),
}


def _emit_nmr_or_xps_plot(
    kind: str,
    ds_var: str,
    ax_var: str,
    merged: Mapping[str, Any],
    ds_data: Mapping[str, Any],
    tail_kws: list[tuple[str, Any]],
    indent: int,
) -> list[str]:
    """Emits ``xm.plot_nmr`` or ``xm.plot_xps`` calls."""
    if kind == "nmr":
        kws = _copy_known_kws(
            merged,
            (
                "spectrometer_mhz",
                "ppm_range",
                "fwhm_ppm",
                "show_integrals",
                "show_trees",
                "show_tms",
                "nucleus",
            ),
            _TUPLE_PARAM_KEYS,
        )
        if "resonances" in ds_data or "multiplets" in ds_data:
            rk = "resonances" if "resonances" in ds_data else "multiplets"
            pos = [_RawExpr(f"{ds_var}[{rk!r}]")]
        else:
            sk = "shifts_ppm" if "shifts_ppm" in ds_data else "shifts"
            pos = [_RawExpr(f"{ds_var}[{sk!r}]")]
            for ok in ("couplings_hz", "multiplicities", "integrals", "labels"):
                if ok in ds_data:
                    kws.insert(0, (ok, _RawExpr(f"{ds_var}[{ok!r}]")))
        return _fmt_call(indent, ax_var, "xm.plot_nmr", pos, kws + tail_kws)

    be_k = _pick_key(ds_data, ("binding_energy", "be", "x"))
    pos = [_RawExpr(f"{ds_var}[{be_k!r}]")]
    int_k = next(
        (k for k in ("intensity", "counts", "y") if k in ds_data), None
    )
    if int_k is not None:
        pos.append(_RawExpr(f"{ds_var}[{int_k!r}]"))
    kws = []
    if "components" in ds_data:
        kws.append(("components", _RawExpr(f"{ds_var}['components']")))
    kws.extend(
        _copy_known_kws(
            merged, ("background", "invert_x", "show_residuals", "fwhm")
        )
    )
    return _fmt_call(indent, ax_var, "xm.plot_xps", pos, kws + tail_kws)


def _emit_special_tabular_plot(
    kind: str,
    ds_var: str,
    ax_var: str,
    params: Mapping[str, Any],
    ds_data: Mapping[str, Any],
    tail_kws: list[tuple[str, Any]],
    indent: int,
) -> list[str]:
    """Emits defect, reaction/NEB, or MD timeseries/RMSD plot calls."""
    merged = {**ds_data, **params}
    if kind == "defect_formation":
        kws = _copy_known_kws(
            merged,
            ("band_gap", "fermi_range", "show_transitions"),
            _TUPLE_PARAM_KEYS,
        )
        arg = (
            _RawExpr(f"{ds_var}['defects']")
            if "defects" in ds_data
            else _RawExpr(ds_var)
        )
        fn, pos = "xm.plot_defect_formation", [arg]
    elif kind in ("reaction_profile", "neb"):
        ek = _pick_key(ds_data, ("energies", "y"))
        pos = [_RawExpr(f"{ds_var}[{ek!r}]")]
        if kind == "neb" or str(params.get("mode", "")).lower() == "neb":
            kws = _copy_known_kws(merged, ("unit", "annotate_ts"))
            fn = "xm.plot_neb"
        else:
            kws = (
                [("labels", _RawExpr(f"{ds_var}['labels']"))]
                if "labels" in ds_data
                else []
            )
            kws.extend(
                _copy_known_kws(
                    merged,
                    ("unit", "barriers", "smooth_connect", "barrier_mode"),
                )
            )
            fn = "xm.plot_reaction_profile"
    elif kind == "md_timeseries":
        if "frames" in ds_data:
            kws = _copy_known_kws(merged, ("quantity", "running_window"))
            fn, pos = "xm.plot_md_timeseries", [_RawExpr(ds_var)]
        else:
            tk = _pick_key(ds_data, ("times", "x"))
            rk = _pick_key(ds_data, ("rmsd", "values", "y"))
            kws = _copy_known_kws(merged, ("time_unit",))
            fn = "xm.plot_rmsd"
            pos = [_RawExpr(f"{ds_var}[{tk!r}]"), _RawExpr(f"{ds_var}[{rk!r}]")]
    else:
        raise exceptions.StructureError(
            f"Unsupported 2D plot_type / dataset kind {kind!r}."
        )
    return _fmt_call(indent, ax_var, fn, pos, kws + tail_kws)


def _emit_plot2d_from_dataset(
    kind: str,
    ds_var: str,
    ax_var: str,
    params: Mapping[str, Any],
    ds_data: Mapping[str, Any],
    theme_cfg: project_mod.ProjectTheme,
    title: str,
    indent: int,
    *,
    target_ax: str | None = None,
) -> list[str]:
    """Dispatches ``plot_2d`` scenes to the exact ``xm.plot_*`` function."""
    lhs = None if target_ax is not None else ax_var
    tail_kws: list[tuple[str, Any]] = [("preset", theme_cfg.preset)]
    if title:
        tail_kws.append(("title", title))

    if kind == "bands_dos":
        kws = _copy_known_kws(
            params, ("ylim", "shift_fermi"), _TUPLE_PARAM_KEYS
        )
        if target_ax is not None:
            pad = " " * indent
            lines = [
                f"{pad}{target_ax}.set_axis_off()",
                f"{pad}_bd_b = {target_ax}.inset_axes((0.0, 0.0, 0.65, 1.0))",
                f"{pad}_bd_d = {target_ax}.inset_axes((0.69, 0.0, 0.31, 1.0))",
            ]
            lines.extend(
                _fmt_call(
                    indent,
                    None,
                    "xm.plot_bands",
                    [_RawExpr(f"{ds_var}[0]")],
                    [*kws, *tail_kws, ("ax", _RawExpr("_bd_b"))],
                )
            )
            lines.extend(
                _fmt_call(
                    indent,
                    None,
                    "xm.plot_dos",
                    [_RawExpr(f"{ds_var}[1]")],
                    [
                        *kws,
                        ("preset", theme_cfg.preset),
                        ("ax", _RawExpr("_bd_d")),
                    ],
                )
            )
            return lines
        return _fmt_call(
            indent,
            ax_var,
            "xm.plot_bands_dos",
            [_RawExpr(f"{ds_var}[0]"), _RawExpr(f"{ds_var}[1]")],
            kws + tail_kws,
        )

    if target_ax is not None:
        tail_kws.append(("ax", _RawExpr(target_ax)))

    if kind in _DIRECT_CONTAINER_PLOTTERS:
        fn_name, allowed = _DIRECT_CONTAINER_PLOTTERS[kind]
        kws = _copy_known_kws(params, allowed, _TUPLE_PARAM_KEYS)
        return _fmt_call(
            indent, lhs, fn_name, [_RawExpr(ds_var)], kws + tail_kws
        )

    if kind in ("nmr", "xps"):
        return _emit_nmr_or_xps_plot(
            kind,
            ds_var,
            lhs or "",
            {**ds_data, **params},
            ds_data,
            tail_kws,
            indent,
        )

    if kind in _PAIR_DICT_PLOTTERS:
        fn_name, x_cands, y_cands, ref_kws, copy_kws = _PAIR_DICT_PLOTTERS[kind]
        xk = _pick_key(ds_data, x_cands)
        pos: list[Any] = [_RawExpr(f"{ds_var}[{xk!r}]")]
        if y_cands is not None and (
            kind not in ("cv", "battery")
            or any(yc in ds_data for yc in y_cands)
        ):
            yk = _pick_key(ds_data, y_cands)
            pos.append(_RawExpr(f"{ds_var}[{yk!r}]"))
        kws = [
            (rk, _RawExpr(f"{ds_var}[{rk!r}]"))
            for rk in ref_kws
            if rk in ds_data
        ]
        kws.extend(
            _copy_known_kws({**ds_data, **params}, copy_kws, _TUPLE_PARAM_KEYS)
        )
        return _fmt_call(indent, lhs, fn_name, pos, kws + tail_kws)

    return _emit_special_tabular_plot(
        kind, ds_var, lhs or "", params, ds_data, tail_kws, indent
    )


def _emit_character_call(
    ax_expr: str,
    char_spec: Mapping[str, Any],
    preset: str,
    indent: int,
    *,
    board_dims: tuple[float, float] | None = None,
) -> list[str]:
    """Emits an ``xm.draw_stick_scientist(...)`` statement onto ``ax_expr``."""
    if "xy" in char_spec and char_spec["xy"] is not None:
        xy_raw = char_spec["xy"]
        xy_tup = (round(float(xy_raw[0]), 4), round(float(xy_raw[1]), 4))
    elif board_dims is not None and (
        "x_mm" in char_spec or "y_mm" in char_spec
    ):
        bw, bh = max(board_dims[0], 1.0), max(board_dims[1], 1.0)
        cx_mm = float(char_spec.get("x_mm", 20.0)) + 0.5 * float(
            char_spec.get("w_mm", 28.0)
        )
        by_mm = float(char_spec.get("y_mm", 20.0)) + 0.90 * float(
            char_spec.get("h_mm", 42.0)
        )
        xy_tup = (
            round(min(0.95, max(0.05, cx_mm / bw)), 4),
            round(min(0.92, max(0.04, 1.0 - by_mm / bh)), 4),
        )
    else:
        xy_tup = (0.20, 0.12)

    c_name = str(char_spec.get("character", "cueball"))
    if "size" in char_spec and char_spec["size"] is not None:
        size = round(float(char_spec["size"]), 4)
    elif "scale" in char_spec and char_spec["scale"] is not None:
        size = round(float(char_spec["scale"]), 4)
    elif board_dims is not None and "h_mm" in char_spec:
        h_ratio = float(char_spec["h_mm"]) / max(board_dims[1], 1.0)
        size = round(min(0.65, max(0.14, h_ratio)), 4)
    else:
        size = 0.34

    kws: list[tuple[str, Any]] = []
    for k in (
        "pose",
        "facing",
        "flip",
        "prop",
        "left_prop",
        "right_prop",
        "hair",
        "accessory",
        "clothing",
        "expression",
        "emote",
        "speech",
        "bubble_kind",
        "coords",
        "rotation_deg",
    ):
        if k in char_spec and char_spec[k] is not None:
            kws.append((k, char_spec[k]))
    if "speech_offset" in char_spec and char_spec["speech_offset"] is not None:
        so = char_spec["speech_offset"]
        kws.append(("speech_offset", (float(so[0]), float(so[1]))))
    if "speech_xy" in char_spec and char_spec["speech_xy"] is not None:
        sxy = char_spec["speech_xy"]
        kws.append(("speech_xy", (float(sxy[0]), float(sxy[1]))))
    if "joints" in char_spec and char_spec["joints"] is not None:
        kws.append(("joints", dict(char_spec["joints"])))
    kws.append(("preset", preset))
    return _fmt_call(
        indent,
        None,
        "xm.draw_stick_scientist",
        [_RawExpr(ax_expr), xy_tup, c_name, size],
        kws,
    )


def _emit_trajectory_scene(
    scene: project_mod.ProjectScene,
    ax_var: str,
    struct_vars: Mapping[str, str],
    ds_vars: Mapping[str, str],
    datasets: Mapping[str, Mapping[str, Any]],
    theme_cfg: project_mod.ProjectTheme,
    indent: int,
    *,
    target_ax: str | None = None,
) -> list[str]:
    """Emits coupled trajectory sparkline/NEB plot and optional GIF export."""
    sid = scene.source_id
    p = dict(scene.params)
    raw_style = p.get("style")
    if isinstance(raw_style, Mapping):
        if "show_cell" in raw_style and "show_cell" not in p:
            p["show_cell"] = bool(raw_style["show_cell"])
        if "show_labels" in raw_style and "show_labels" not in p:
            p["show_labels"] = bool(raw_style["show_labels"])
        mode_str = str(raw_style.get("mode", "ball_and_stick")).strip()
        p["style"] = mode_str or "ball_and_stick"
    ptype = (scene.plot_type or "").strip().lower()
    lhs = None if target_ax is not None else ax_var
    tail_kws: list[tuple[str, Any]] = [("preset", theme_cfg.preset)]
    if scene.title:
        tail_kws.append(("title", scene.title))
    if target_ax is not None:
        tail_kws.append(("ax", _RawExpr(target_ax)))
    lines: list[str] = []

    if sid in ds_vars:
        d_var = ds_vars[sid]
        d_data = dict(datasets[sid].get("data", {}))
        if ptype == "neb":
            src_arg = (
                _RawExpr(d_var)
                if "frames" in d_data
                else _RawExpr(f"{d_var}['energies']")
            )
            kws = _copy_known_kws(p, ("unit", "annotate_ts"))
            lines.extend(
                _fmt_call(indent, lhs, "xm.plot_neb", [src_arg], kws + tail_kws)
            )
        elif "frames" in d_data:
            kws = _copy_known_kws(p, ("quantity", "running_window"))
            lines.extend(
                _fmt_call(
                    indent,
                    lhs,
                    "xm.plot_md_timeseries",
                    [_RawExpr(d_var)],
                    kws + tail_kws,
                )
            )
            if p.get("out_path"):
                akws = _copy_known_kws(p, ("fps", "stride", "ping_pong"))
                akws.append(("preset", theme_cfg.preset))
                lines.extend(
                    _fmt_call(
                        indent,
                        None,
                        "xm.animate_trajectory",
                        [_RawExpr(d_var), str(p["out_path"])],
                        akws,
                    )
                )
        else:
            lines.extend(
                _emit_special_tabular_plot(
                    "md_timeseries",
                    d_var,
                    lhs or "",
                    p,
                    d_data,
                    tail_kws,
                    indent,
                )
            )
        return lines

    if sid in struct_vars:
        s_var = struct_vars[sid]
        lines.extend(
            _fmt_call(
                indent,
                lhs,
                "xm.plot_crystal",
                [_RawExpr(s_var)],
                [
                    ("palette", p.get("palette", theme_cfg.element_palette)),
                    *tail_kws,
                ],
            )
        )
        if p.get("out_path"):
            okws = _copy_known_kws(p, ("n_frames", "fps", "elevation"))
            okws.append(("preset", theme_cfg.preset))
            lines.extend(
                _fmt_call(
                    indent,
                    None,
                    "xm.animate_orbit",
                    [_RawExpr(s_var), str(p["out_path"])],
                    okws,
                )
            )
        else:
            lines.extend(
                _wrap_comment(
                    f"Optional 360-deg orbit GIF: "
                    f"xm.animate_orbit({s_var}, 'orbit.gif')",
                    indent=indent,
                )
            )
        return lines

    raise exceptions.StructureError(
        f"Trajectory scene {scene.scene_id!r} has unknown source_id {sid!r}."
    )


def _emit_scene_lines(
    scene: project_mod.ProjectScene,
    ax_var: str,
    struct_vars: Mapping[str, str],
    ds_vars: Mapping[str, str],
    datasets: Mapping[str, Mapping[str, Any]],
    theme_cfg: project_mod.ProjectTheme,
    used_ids: set[str],
    indent: int,
    *,
    target_ax: str | None = None,
    assign_scenes_dict: bool = True,
) -> list[str]:
    """Emits Python statements rendering one ``ProjectScene``."""
    lines = _wrap_comment(
        f"Scene {scene.scene_id!r} (kind={scene.kind!r}, "
        f"preserve_physical_scale={scene.preserve_physical_scale})",
        indent=indent,
    )
    ptype = (scene.plot_type or "").strip().lower()
    eff_ax = target_ax if target_ax is not None else ax_var

    if scene.kind in ("structure_3d", "structure_2d"):
        lines.extend(
            _emit_structure_scene(
                scene,
                ax_var,
                struct_vars,
                theme_cfg,
                indent,
                target_ax=target_ax,
            )
        )
    elif scene.kind == "trajectory":
        lines.extend(
            _emit_trajectory_scene(
                scene,
                ax_var,
                struct_vars,
                ds_vars,
                datasets,
                theme_cfg,
                indent,
                target_ax=target_ax,
            )
        )
    elif scene.kind == "plot_2d":
        if ptype == "character":
            if target_ax is None:
                fig_var = _safe_ident("fig", scene.scene_id, used_ids)
                lines.extend(
                    _fmt_call(
                        indent,
                        f"{fig_var}, {ax_var}",
                        "plt.subplots",
                        [],
                        [("figsize", (5.4, 4.2))],
                    )
                )
            lines.append(f"{' ' * indent}{eff_ax}.set_axis_off()")
            c_spec = scene.params.get("character_spec", scene.params)
            if isinstance(c_spec, Mapping):
                lines.extend(
                    _emit_character_call(
                        eff_ax, c_spec, theme_cfg.preset, indent
                    )
                )
        elif scene.source_id in struct_vars and (ptype in ("", "xrd")):
            xrd_var = _safe_ident("xrd", scene.scene_id, used_ids)
            xkws = _copy_known_kws(
                scene.params,
                ("wavelength", "two_theta_range", "fwhm"),
                _TUPLE_PARAM_KEYS,
            )
            lines.extend(
                _fmt_call(
                    indent,
                    xrd_var,
                    "xm.compute_xrd",
                    [_RawExpr(struct_vars[scene.source_id])],
                    xkws,
                )
            )
            pkws = _copy_known_kws(
                scene.params,
                ("two_theta_range", "label_peaks", "shade"),
                _TUPLE_PARAM_KEYS,
            )
            pkws.append(("preset", theme_cfg.preset))
            if scene.title:
                pkws.append(("title", scene.title))
            if target_ax is not None:
                pkws.append(("ax", _RawExpr(target_ax)))
            lines.extend(
                _fmt_call(
                    indent,
                    None if target_ax is not None else ax_var,
                    "xm.plot_xrd",
                    [_RawExpr(xrd_var)],
                    pkws,
                )
            )
        elif scene.source_id in ds_vars:
            ds_entry = datasets[scene.source_id]
            eff_kind = ptype or str(ds_entry.get("kind", "")).strip().lower()
            lines.extend(
                _emit_plot2d_from_dataset(
                    eff_kind,
                    ds_vars[scene.source_id],
                    ax_var,
                    _norm_data_map(scene.params),
                    _norm_data_map(dict(ds_entry.get("data", {}))),
                    theme_cfg,
                    scene.title,
                    indent,
                    target_ax=target_ax,
                )
            )
        else:
            raise exceptions.StructureError(
                f"Scene {scene.scene_id!r} references unknown "
                f"source_id {scene.source_id!r}."
            )
    else:
        raise exceptions.StructureError(
            f"Unsupported scene kind {scene.kind!r}."
        )

    bg_style = theme_cfg.background.strip().lower()
    if (
        scene.kind == "plot_2d"
        and ptype != "bands_dos"
        and bg_style in patterns.BACKGROUND_STYLES
        and bg_style not in ("none", "paper")
    ):
        lines.extend(
            _fmt_call(
                indent,
                None,
                "xm.apply_background_grid",
                [_RawExpr(eff_ax)],
                [("style", bg_style)],
            )
        )

    for c_item in scene.params.get("characters", ()):
        if isinstance(c_item, Mapping):
            c_target = (
                f"{ax_var}[1][0]"
                if (ptype == "bands_dos" and target_ax is None)
                else eff_ax
            )
            lines.extend(
                _emit_character_call(
                    c_target, c_item, theme_cfg.preset, indent
                )
            )

    if assign_scenes_dict:
        lines.extend(
            _fmt_call_dict_assign(
                "scenes", scene.scene_id, eff_ax, indent=indent
            )
        )
    return lines


def _emit_composition_characters(
    project: project_mod.StudioProject,
    scene_ax_vars: Mapping[str, tuple[str, str]],
    used_ids: set[str],
    indent: int,
) -> list[str]:
    """Emits stick-scientist and callout overlays from ``composition``."""
    chars = list(project.composition.get("characters", []))
    anns = list(project.composition.get("annotations", []))
    if not chars and not anns:
        return []

    lines = [""]
    tmpl_name = project.composition.get("template", "single_panel")
    lines.extend(
        _wrap_comment(
            f"Composition overlays (template={tmpl_name!r})",
            indent=indent,
        )
    )
    stage_ax: str | None = None

    def _resolve_target_ax(target_id: str) -> str:
        nonlocal stage_ax
        if target_id and target_id in scene_ax_vars:
            ax_v, p_kind = scene_ax_vars[target_id]
            return f"{ax_v}[1][0]" if p_kind == "bands_dos" else ax_v
        if stage_ax is None:
            fig_v = _safe_ident("fig", "composition_stage", used_ids)
            stage_ax = _safe_ident("ax", "composition_stage", used_ids)
            lines.extend(
                _fmt_call(
                    indent,
                    f"{fig_v}, {stage_ax}",
                    "plt.subplots",
                    [],
                    [("figsize", (6.0, 4.2))],
                )
            )
            lines.append(f"{' ' * indent}{stage_ax}.set_axis_off()")
            lines.extend(
                _fmt_call_dict_assign(
                    "scenes", "composition_stage", stage_ax, indent=indent
                )
            )
        return stage_ax

    for c_entry in chars:
        if not isinstance(c_entry, Mapping):
            continue
        tgt = str(c_entry.get("target_scene_id", c_entry.get("panel_id", "")))
        ax_expr = _resolve_target_ax(tgt)
        lines.extend(
            _emit_character_call(
                ax_expr, c_entry, project.theme.preset, indent
            )
        )

    for a_entry in anns:
        if not isinstance(a_entry, Mapping) or "text" not in a_entry:
            continue
        tgt = str(a_entry.get("target_scene_id", a_entry.get("panel_id", "")))
        ax_expr = _resolve_target_ax(tgt)
        xy_r = a_entry.get("xy", (0.66, 0.80))
        kws: list[tuple[str, Any]] = [
            ("xy", (float(xy_r[0]), float(xy_r[1]))),
            ("kind", str(a_entry.get("kind", "line"))),
            ("preset", project.theme.preset),
        ]
        if a_entry.get("tail_xy") is not None:
            tr = a_entry["tail_xy"]
            kws.insert(1, ("tail_xy", (float(tr[0]), float(tr[1]))))
        lines.extend(
            _fmt_call(
                indent,
                None,
                "xm.draw_speech_bubble",
                [_RawExpr(ax_expr), str(a_entry["text"])],
                kws,
            )
        )
    return lines


_M6_BOARD_TEMPLATES: frozenset[str] = frozenset(
    {
        "board",
        "custom_board",
        "graphical_abstract",
        "talk_slide_16x9",
        "conference_poster",
        "lab_workflow",
    }
)


def _explainer_api_prefix() -> tuple[str, str | None]:
    """Resolves ``xm.`` vs ``xm_explainer.`` prefix for M6 layout helpers."""
    xm_pkg = importlib.import_module("xkcd_matchem")
    if hasattr(xm_pkg, "create_vertical_explainer"):
        return "xm.", None
    return (
        "xm_explainer.",
        "from xkcd_matchem.layout import explainer as xm_explainer",
    )


def _norm_eq_text(raw: str) -> str:
    r"""Wraps math equations in ``$...$`` and maps ``\le``/``\ge``."""
    clean = str(raw).strip()
    if not clean:
        return ""
    if "$" not in clean:
        clean = f"${clean}$"
    clean = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", clean)
    return re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", clean)


def _comp_opt(comp: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Reads ``key`` from ``comp`` or nested ``comp['template_config']``."""
    if key in comp and comp[key] is not None:
        return comp[key]
    tcfg = comp.get("template_config")
    if isinstance(tcfg, Mapping) and key in tcfg and tcfg[key] is not None:
        return tcfg[key]
    return default


def _node_target_id(node: Mapping[str, Any]) -> str:
    """Extracts target panel/scene/step identifier from a composer node."""
    for key in ("panel_id", "target_panel_id", "target_scene_id", "step_id"):
        val = node.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _unpack_m6_composition(
    comp: Mapping[str, Any],
) -> tuple[
    str,
    float,
    float,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Extracts deduplicated M6 panels, characters, annotations, & steps."""
    tmpl = str(comp.get("template", "single_panel")).strip().lower()
    w_mm = float(comp.get("width_mm", 180.0))
    h_mm = float(comp.get("height_mm", 120.0))
    panels = [dict(p) for p in comp.get("panels", []) if isinstance(p, Mapping)]
    chars = [
        dict(c) for c in comp.get("characters", []) if isinstance(c, Mapping)
    ]
    anns = [
        dict(a) for a in comp.get("annotations", []) if isinstance(a, Mapping)
    ]
    steps = [
        dict(s)
        for s in comp.get("explainer_steps", [])
        if isinstance(s, Mapping)
    ]
    extra_rasters: list[dict[str, Any]] = []

    raw_nodes = [
        dict(n)
        for n in comp.get("nodes", [])
        if isinstance(n, Mapping) and bool(n.get("visible", True))
    ]
    raw_nodes.sort(key=lambda n: float(n.get("z_index", 0.0)))
    seen_p = {
        str(p.get("panel_id", p.get("node_id", "")))
        for p in panels
        if p.get("panel_id") or p.get("node_id")
    }
    seen_c = {
        str(c.get("node_id", "")) for c in chars if c.get("node_id")
    }
    seen_a = {
        str(a.get("node_id", "")) for a in anns if a.get("node_id")
    }
    for node in raw_nodes:
        n_kind = str(node.get("kind", "")).strip().lower()
        nid = str(node.get("node_id", node.get("panel_id", "")))
        if n_kind == "scientific_panel" and (not nid or nid not in seen_p):
            panels.append(node)
        elif n_kind == "character" and (not nid or nid not in seen_c):
            chars.append(node)
        elif n_kind == "annotation" and (not nid or nid not in seen_a):
            anns.append(node)
        elif n_kind == "raster_import":
            extra_rasters.append(node)
    return tmpl, w_mm, h_mm, panels, chars, anns, steps, extra_rasters


def _is_active_m6_composition(
    tmpl: str,
    panels: Sequence[Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
    anns: Sequence[Mapping[str, Any]],
) -> bool:
    """Returns True when ``project.composition`` defines an M6 multi-layout."""
    if steps or panels:
        return True
    if tmpl in (
        *_M6_BOARD_TEMPLATES,
        "vertical_explainer",
        "mechanism_storyboard",
        "storyboard",
        "comic_strip_3p",
        "comic_strip",
    ):
        return True
    return any(
        str(a.get("subkind", a.get("kind", ""))).strip().lower()
        in ("scroll_card", "scrollcard", "colorbar")
        for a in anns
    )


def _resolve_node_scene(
    node: Mapping[str, Any],
    project: project_mod.StudioProject,
    scenes_by_id: Mapping[str, project_mod.ProjectScene],
    consumed: set[str],
    idx: int,
) -> project_mod.ProjectScene | None:
    """Resolves a ``ProjectScene`` from ``scene_id`` or inline panel fields."""
    from xkcd_matchem.io import project as proj_rt  # noqa: PLC0415

    sc_id = str(node.get("scene_id", "")).strip()
    if sc_id and sc_id in scenes_by_id:
        consumed.add(sc_id)
        return scenes_by_id[sc_id]

    s_ref = str(
        node.get(
            "structure_id",
            node.get("dataset_id", node.get("source_id", "")),
        )
    ).strip()
    if not s_ref:
        return None
    s_kind = str(node.get("scene_kind", "")).strip().lower()
    if not s_kind:
        s_kind = "structure_3d" if s_ref in project.structures else "plot_2d"
    p_params = dict(node.get("plot_params", node.get("params", {})))
    for k_opt in ("camera", "style", "supercell", "show_cell", "show_legend"):
        if k_opt in node and k_opt not in p_params:
            p_params[k_opt] = node[k_opt]
    fallback_id = node.get("panel_id", node.get("node_id", f"panel_{idx}"))
    syn_id = sc_id or str(fallback_id)
    return proj_rt.ProjectScene(
        scene_id=syn_id,
        kind=s_kind,
        title=str(node.get("scene_title", "")),
        source_id=s_ref,
        plot_type=str(node.get("plot_type", "")),
        params=p_params,
        preserve_physical_scale=bool(node.get("preserve_physical_scale", True)),
    )


def _chars_for_node(
    node: Mapping[str, Any],
    idx: int,
    all_chars: Sequence[Mapping[str, Any]],
    matched_char_idxs: set[int],
) -> list[dict[str, Any]]:
    """Collects inline and targeted characters belonging to a panel/step."""
    out = [
        dict(c) for c in node.get("characters", ()) if isinstance(c, Mapping)
    ]
    if "character" in node and not out:
        out.append(
            {
                "character": node["character"],
                "pose": node.get("pose", "point"),
                "speech": node.get("speech"),
                "prop": node.get("prop"),
                "bubble_kind": node.get("bubble_kind", "line"),
            }
        )
    keys = {
        str(v)
        for v in (
            node.get("panel_id"),
            node.get("node_id"),
            node.get("step_id"),
            node.get("scene_id"),
            f"panel_{idx}",
            str(idx),
        )
        if v is not None and str(v) != ""
    }
    for c_i, ch in enumerate(all_chars):
        tgt = _node_target_id(ch)
        if tgt and tgt in keys:
            matched_char_idxs.add(c_i)
            skip_k = (
                "panel_id",
                "target_panel_id",
                "target_scene_id",
                "step_id",
                "kind",
                "node_id",
            )
            clean_c = {k: v for k, v in ch.items() if k not in skip_k}
            out.append(clean_c)
    return out


def _mm_box_to_fig_tuple(
    node: Mapping[str, Any],
    board_dims: tuple[float, float],
    default_mm: tuple[float, float, float, float] = (15.0, 15.0, 60.0, 40.0),
) -> tuple[float, float, float, float]:
    """Converts ``x_mm, y_mm, w_mm, h_mm`` into ``(left, bottom, w, h)``."""
    bw, bh = max(board_dims[0], 1.0), max(board_dims[1], 1.0)
    xm_v = float(node.get("x_mm", default_mm[0]))
    ym_v = float(node.get("y_mm", default_mm[1]))
    wm_v = float(node.get("w_mm", default_mm[2]))
    hm_v = float(node.get("h_mm", default_mm[3]))
    return (
        round(xm_v / bw, 4),
        round((bh - (ym_v + hm_v)) / bh, 4),
        round(max(0.02, wm_v / bw), 4),
        round(max(0.02, hm_v / bh), 4),
    )


def _ann_xy_norm(
    ann: Mapping[str, Any],
    board_dims: tuple[float, float] | None,
    default_xy: tuple[float, float] = (0.50, 0.78),
) -> tuple[float, float]:
    """Resolves normalized ``(x, y)`` from ``xy`` or millimeter bounds."""
    if "xy" in ann and ann["xy"] is not None:
        xy_r = ann["xy"]
        return (round(float(xy_r[0]), 4), round(float(xy_r[1]), 4))
    if board_dims is not None and ("x_mm" in ann or "y_mm" in ann):
        bw, bh = max(board_dims[0], 1.0), max(board_dims[1], 1.0)
        cx = float(ann.get("x_mm", 20.0)) + 0.5 * float(ann.get("w_mm", 20.0))
        cy = float(ann.get("y_mm", 20.0)) + 0.5 * float(ann.get("h_mm", 12.0))
        return (
            round(min(0.96, max(0.04, cx / bw)), 4),
            round(min(0.96, max(0.04, 1.0 - cy / bh)), 4),
        )
    return default_xy


@dataclasses.dataclass(frozen=True)
class _M6CompCtx:
    """Shared codegen context for M6 multi-node composition emitters."""

    project: project_mod.StudioProject
    scenes_by_id: Mapping[str, project_mod.ProjectScene]
    consumed: set[str]
    struct_vars: Mapping[str, str]
    ds_vars: Mapping[str, str]
    used_ids: set[str]
    exp_pref: str
    indent: int = 4


def _emit_m6_scroll_card_ann(
    ann: Mapping[str, Any],
    *,
    txt: str,
    board_var: str,
    used_ids: set[str],
    indent: int,
) -> list[str]:
    """Emits ``board.add_scroll_card(...)`` (and optional checklist)."""
    bounds = [
        float(ann.get("x_mm", 12.0)),
        float(ann.get("y_mm", 18.0)),
        float(ann.get("w_mm", 76.0)),
        float(ann.get("h_mm", 64.0)),
    ]
    sc_var = _safe_ident("scroll", str(ann.get("node_id", "note")), used_ids)
    kws: list[tuple[str, Any]] = [
        ("orientation", str(ann.get("orientation", "portrait"))),
        ("background_grid", ann.get("background_grid", "ruled")),
    ]
    if ann.get("title"):
        kws.append(("title", str(ann["title"])))
    if ann.get("subtitle"):
        kws.append(("subtitle", str(ann["subtitle"])))
    items = ann.get("items", [txt] if txt else None)
    chk = ann.get("checklist")
    if items and not chk:
        kws.append(("items", list(items)))
        if "bullet" in ann:
            kws.append(("bullet", ann["bullet"]))
    out = _fmt_call(
        indent,
        sc_var if chk else None,
        f"{board_var}.add_scroll_card",
        bounds,
        kws,
    )
    if chk:
        out.extend(
            _fmt_call(
                indent, None, f"{sc_var}.write_checklist", [list(chk)], []
            )
        )
    return out


def _emit_m6_colorbar_ann(
    ann: Mapping[str, Any],
    *,
    txt: str,
    fig_expr: str,
    board_dims: tuple[float, float] | None,
    used_ids: set[str],
    indent: int,
) -> list[str]:
    """Emits a standalone ``ScalarMappable`` colorbar axis on ``fig_expr``."""
    nid = str(ann.get("node_id", "cbar"))
    cax_v = _safe_ident("cax", nid, used_ids)
    sm_v = _safe_ident("sm", nid, used_ids)
    raw_r = ann.get("rect", (0.88, 0.20, 0.03, 0.60))
    rect = (
        _mm_box_to_fig_tuple(ann, board_dims, (145.0, 22.0, 8.0, 68.0))
        if board_dims is not None
        else tuple(float(v) for v in raw_r)
    )
    vmin = float(ann.get("vmin", 0.0))
    vmax = float(ann.get("vmax", 1.0))
    norm_expr = _RawExpr(f"plt.Normalize({vmin!r}, {vmax!r})")
    cmap_s = str(ann.get("cmap", ann.get("colormap", "viridis")))
    out = _fmt_call(indent, cax_v, f"{fig_expr}.add_axes", [rect], [])
    out.extend(
        _fmt_call(
            indent,
            sm_v,
            "plt.cm.ScalarMappable",
            [],
            [("norm", norm_expr), ("cmap", cmap_s)],
        )
    )
    cb_kws: list[tuple[str, Any]] = [
        ("cax", _RawExpr(cax_v)),
        ("orientation", str(ann.get("orientation", "vertical"))),
    ]
    lbl = str(ann.get("label", ann.get("units", txt)))
    if lbl:
        cb_kws.append(("label", lbl))
    out.extend(
        _fmt_call(
            indent, None, f"{fig_expr}.colorbar", [_RawExpr(sm_v)], cb_kws
        )
    )
    return out


def _mm_pt_to_norm(
    pt: Any,
    board_dims: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Converts ``[x_mm, y_mm]`` to normalized figure/stage ``(x, y)``."""
    if (
        board_dims is None
        or not isinstance(pt, Sequence)
        or isinstance(pt, (str, bytes))
        or len(pt) != 2
    ):
        return None
    bw, bh = max(board_dims[0], 1.0), max(board_dims[1], 1.0)
    return (
        round(min(0.98, max(0.02, float(pt[0]) / bw)), 4),
        round(min(0.98, max(0.02, 1.0 - float(pt[1]) / bh)), 4),
    )


def _emit_m6_arrow_ann(
    ann: Mapping[str, Any],
    *,
    sub: str,
    txt: str,
    ax_expr: str,
    board_dims: tuple[float, float] | None,
    preset: str,
    indent: int,
) -> list[str]:
    """Emits ``xm.draw_callout`` or ``xm.draw_curved_arrow``."""
    end_mm = _mm_pt_to_norm(ann.get("end_mm"), board_dims)
    end_xy = (
        end_mm
        if end_mm is not None
        else _ann_xy_norm(ann, board_dims, (0.55, 0.55))
    )
    start_mm = _mm_pt_to_norm(ann.get("start_mm"), board_dims)
    t_raw = ann.get("tail_xy", ann.get("xytext", ann.get("start")))
    def_s = (
        round(max(0.06, end_xy[0] - 0.18), 4),
        round(min(0.92, end_xy[1] + 0.16), 4),
    )
    if start_mm is not None:
        start_xy = start_mm
    elif isinstance(t_raw, Sequence) and len(t_raw) == 2:
        start_xy = (round(float(t_raw[0]), 4), round(float(t_raw[1]), 4))
    else:
        start_xy = def_s
    lbl = txt or str(ann.get("label", ""))
    if lbl and sub == "callout":
        return _fmt_call(
            indent,
            None,
            "xm.draw_callout",
            [_RawExpr(ax_expr), lbl, end_xy, start_xy],
            [("preset", preset)],
        )
    akws: list[tuple[str, Any]] = [
        ("rad", float(ann.get("rad", 0.18))),
        ("preset", preset),
    ]
    if lbl:
        akws.append(("label", lbl))
    return _fmt_call(
        indent,
        None,
        "xm.draw_curved_arrow",
        [_RawExpr(ax_expr), start_xy, end_xy],
        akws,
    )


def _emit_m6_axes_overlay_ann(
    ann: Mapping[str, Any],
    *,
    sub: str,
    txt: str,
    ax_expr: str,
    board_dims: tuple[float, float] | None,
    preset: str,
    indent: int,
) -> list[str]:
    """Emits axes-level icon, equation, text, or speech-bubble annotations."""
    out: list[str] = []
    if sub in ("icon", "icon_prop"):
        icon_id = str(ann.get("icon", ann.get("name", "flask")))
        xy_i = _ann_xy_norm(ann, board_dims, (0.50, 0.50))
        out = _fmt_call(
            indent,
            None,
            "xm.draw_icon",
            [_RawExpr(ax_expr), icon_id, xy_i],
            [("size", float(ann.get("size", 0.16))), ("preset", preset)],
        )
    elif sub in ("equation", "text"):
        is_eq = sub == "equation"
        xy_t = _ann_xy_norm(
            ann, board_dims, (0.50, 0.50) if is_eq else (0.50, 0.85)
        )
        raw_eq = ann.get("equation", ann.get("latex", txt))
        content = _norm_eq_text(str(raw_eq)) if is_eq else txt
        fs_def = 11.5 if is_eq else 10.5
        fs_v = float(ann.get("fontsize", ann.get("font_size_pt", fs_def)))
        ha_v = "center" if is_eq else str(ann.get("ha", "center"))
        va_v = "center" if is_eq else str(ann.get("va", "center"))
        out = _fmt_call(
            indent,
            None,
            f"{ax_expr}.text",
            [xy_t[0], xy_t[1], content],
            [
                ("transform", _RawExpr(f"{ax_expr}.transAxes")),
                ("ha", ha_v),
                ("va", va_v),
                ("fontsize", fs_v),
            ],
        )
    elif txt:
        xy_b = _ann_xy_norm(ann, board_dims, (0.66, 0.80))
        valid_b = ("line", "speech", "thought", "narration")
        bkws: list[tuple[str, Any]] = [
            ("xy", xy_b),
            ("kind", sub if sub in valid_b else "line"),
            ("preset", preset),
        ]
        if ann.get("tail_xy") is not None:
            tr = ann["tail_xy"]
            t_pt = (round(float(tr[0]), 4), round(float(tr[1]), 4))
            bkws.insert(1, ("tail_xy", t_pt))
        out = _fmt_call(
            indent,
            None,
            "xm.draw_speech_bubble",
            [_RawExpr(ax_expr), txt],
            bkws,
        )
    return out


def _emit_m6_annotation(
    ann: Mapping[str, Any],
    *,
    ax_expr: str,
    board_var: str | None,
    fig_expr: str,
    board_dims: tuple[float, float] | None,
    preset: str,
    used_ids: set[str],
    indent: int,
) -> list[str]:
    """Emits Python statements for one M6 annotation node."""
    sub = str(ann.get("subkind", ann.get("kind", "line"))).strip().lower()
    txt = str(ann.get("text", ann.get("title", "")))
    if sub in ("scroll_card", "scrollcard") and board_var is not None:
        return _emit_m6_scroll_card_ann(
            ann,
            txt=txt,
            board_var=board_var,
            used_ids=used_ids,
            indent=indent,
        )
    if sub == "colorbar":
        return _emit_m6_colorbar_ann(
            ann,
            txt=txt,
            fig_expr=fig_expr,
            board_dims=board_dims,
            used_ids=used_ids,
            indent=indent,
        )
    if sub == "badge" and board_var is not None and board_dims is not None:
        bx = float(ann.get("x_mm", 14.0))
        by = float(ann.get("y_mm", 14.0))
        return _fmt_call(
            indent, None, f"{board_var}.add_badge", [bx, by, txt or "Note"], []
        )
    if sub in ("arrow", "callout"):
        return _emit_m6_arrow_ann(
            ann,
            sub=sub,
            txt=txt,
            ax_expr=ax_expr,
            board_dims=board_dims,
            preset=preset,
            indent=indent,
        )
    return _emit_m6_axes_overlay_ann(
        ann,
        sub=sub,
        txt=txt,
        ax_expr=ax_expr,
        board_dims=board_dims,
        preset=preset,
        indent=indent,
    )


def _emit_plot_cb_helper(
    cb_name: str,
    sc: project_mod.ProjectScene,
    ctx: _M6CompCtx,
) -> list[str]:
    """Emits ``def cb_name(ax): ...`` wrapping a 2D plot ``ProjectScene``."""
    pad = " " * ctx.indent
    body = _emit_scene_lines(
        sc,
        "ax",
        ctx.struct_vars,
        ctx.ds_vars,
        ctx.project.datasets,
        ctx.project.theme,
        ctx.used_ids,
        ctx.indent + 4,
        target_ax="ax",
        assign_scenes_dict=True,
    )
    return [f"{pad}def {cb_name}(ax):", *body]


def _emit_one_explainer_step(
    ctx: _M6CompCtx,
    idx: int,
    st: Mapping[str, Any],
    all_chars: Sequence[Mapping[str, Any]],
    matched_c: set[int],
) -> tuple[list[str], _RawExpr]:
    """Emits code for a single ``ExplainerStep`` definition."""
    lines: list[str] = []
    sc = _resolve_node_scene(
        st, ctx.project, ctx.scenes_by_id, ctx.consumed, idx
    )
    s_chars = _chars_for_node(st, idx, all_chars, matched_c)
    kws: list[tuple[str, Any]] = [
        ("title", str(st.get("title", f"Step {idx + 1}"))),
    ]
    body_v = st.get("body", st.get("text", st.get("caption", "")))
    if body_v:
        kws.append(("body", body_v))
    if st.get("equation"):
        kws.append(("equation", _norm_eq_text(str(st["equation"]))))
    if s_chars:
        kws.append(("characters", s_chars))
    if sc is not None and sc.kind in ("structure_3d", "structure_2d"):
        if sc.source_id not in ctx.struct_vars:
            raise exceptions.StructureError(
                "Explainer step references unknown structure "
                f"{sc.source_id!r}."
            )
        kws.append(("atoms", _RawExpr(ctx.struct_vars[sc.source_id])))
    elif sc is not None:
        cb_fn = _safe_ident("_step_plot", str(idx + 1), ctx.used_ids)
        lines.extend(_emit_plot_cb_helper(cb_fn, sc, ctx))
        kws.append(("plot_callback", _RawExpr(cb_fn)))
    if st.get("badge") or st.get("label"):
        kws.append(("badge", str(st.get("badge", st.get("label")))))
    if st.get("backdrop"):
        kws.append(("backdrop", str(st["backdrop"])))

    st_var = _safe_ident("step", str(idx + 1), ctx.used_ids)
    lines.extend(
        _fmt_call(ctx.indent, st_var, f"{ctx.exp_pref}ExplainerStep", [], kws)
    )
    return lines, _RawExpr(st_var)


def _enrich_explainer_steps(
    raw_steps: Sequence[Mapping[str, Any]],
    panels: Sequence[Mapping[str, Any]],
    anns: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merges panel narrative and standalone scroll/equation annotations."""
    enriched: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_steps):
        d_st = dict(st)
        if idx < len(panels):
            p_src = panels[idx]
            for pk in ("panel_id", "node_id", "narration", "caption"):
                if pk not in d_st and p_src.get(pk):
                    d_st[pk] = p_src[pk]
        enriched.append(d_st)

    if not enriched:
        return enriched

    for ann in anns:
        sub = str(ann.get("subkind", ann.get("kind", ""))).strip().lower()
        if sub in ("scroll_card", "scrollcard") and ann.get("items"):
            tgt = next(
                (
                    s
                    for s in enriched
                    if not s.get("body")
                    and not s.get("text")
                    and not s.get("caption")
                ),
                enriched[0],
            )
            if not tgt.get("body"):
                tgt["body"] = list(ann["items"])
        elif sub == "equation":
            eq_raw = ann.get("equation", ann.get("latex", ann.get("text", "")))
            if eq_raw:
                tgt = next(
                    (s for s in enriched if not s.get("equation")),
                    enriched[0],
                )
                if not tgt.get("equation"):
                    tgt["equation"] = str(eq_raw)
    return enriched


def _emit_m6_explainer_comp(
    ctx: _M6CompCtx,
    comp: Mapping[str, Any],
    raw_steps: Sequence[Mapping[str, Any]],
    panels: Sequence[Mapping[str, Any]],
    all_chars: Sequence[Mapping[str, Any]],
    anns: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Emits ``create_vertical_explainer(...)`` from ``composition``."""
    lines = [
        "",
        *_wrap_comment("Vertical scientific explainer composition", ctx.indent),
    ]
    eff_steps = _enrich_explainer_steps(raw_steps, panels, anns)
    matched_c: set[int] = set()
    for idx, st in enumerate(eff_steps):
        _chars_for_node(st, idx, all_chars, matched_c)
    for c_i, ch_m in enumerate(all_chars):
        if c_i not in matched_c and eff_steps:
            t_idx = min(c_i, len(eff_steps) - 1)
            cur_c = list(eff_steps[t_idx].get("characters", ()))
            skip_k = (
                "panel_id",
                "target_panel_id",
                "target_scene_id",
                "step_id",
                "kind",
                "node_id",
            )
            cur_c.append({k: v for k, v in ch_m.items() if k not in skip_k})
            eff_steps[t_idx]["characters"] = cur_c
            matched_c.add(c_i)

    emit_matched: set[int] = set()
    step_exprs: list[_RawExpr] = []
    for idx, st in enumerate(eff_steps):
        st_lines, st_expr = _emit_one_explainer_step(
            ctx, idx, st, all_chars, emit_matched
        )
        lines.extend(st_lines)
        step_exprs.append(st_expr)

    fig_var = _safe_ident("fig", "explainer", ctx.used_ids)
    w_in = round(float(comp.get("width_mm", 215.9)) / 25.4, 2)
    def_sh = max(
        2.8,
        float(comp.get("height_mm", 240.0)) / (25.4 * max(len(eff_steps), 1)),
    )
    sh_in = round(float(_comp_opt(comp, "step_height_in", def_sh)), 2)
    num_s = bool(
        _comp_opt(comp, "number_steps", _comp_opt(comp, "number_panels", True))
    )
    ekws: list[tuple[str, Any]] = [
        ("title", str(comp.get("title", ctx.project.metadata.title))),
        ("preset", ctx.project.theme.preset),
        ("width_in", w_in),
        ("step_height_in", sh_in),
        ("number_steps", num_s),
    ]
    if comp.get("subtitle"):
        ekws.insert(1, ("subtitle", str(comp["subtitle"])))
    lines.extend(
        _fmt_call(
            ctx.indent,
            fig_var,
            f"{ctx.exp_pref}create_vertical_explainer",
            [step_exprs],
            ekws,
        )
    )
    lines.extend(
        _fmt_call_dict_assign("scenes", "composition", fig_var, ctx.indent)
    )
    return lines


def _emit_one_storyboard_panel_spec(
    ctx: _M6CompCtx,
    idx: int,
    p_node: Mapping[str, Any],
    all_chars: Sequence[Mapping[str, Any]],
    matched_c: set[int],
) -> tuple[list[str], _RawExpr]:
    """Emits code for a single storyboard panel dict variable."""
    lines: list[str] = []
    sc = _resolve_node_scene(
        p_node, ctx.project, ctx.scenes_by_id, ctx.consumed, idx
    )
    p_chars = _chars_for_node(p_node, idx, all_chars, matched_c)
    p_dict: dict[str, Any] = {"framed": bool(p_node.get("framed", True))}
    for key_name in ("title", "narration", "caption", "backdrop"):
        if p_node.get(key_name):
            p_dict[key_name] = str(p_node[key_name])
    lbl = p_node.get("label", p_node.get("panel_label"))
    if lbl:
        p_dict["label"] = str(lbl)
    if p_node.get("equation"):
        p_dict["equation"] = _norm_eq_text(str(p_node["equation"]))
    if sc is not None and sc.kind in ("structure_3d", "structure_2d"):
        if sc.source_id not in ctx.struct_vars:
            raise exceptions.StructureError(
                "Storyboard panel references unknown structure "
                f"{sc.source_id!r}."
            )
        p_dict["atoms"] = _RawExpr(ctx.struct_vars[sc.source_id])
        if sc.kind == "structure_2d":
            p_dict["structure_mode"] = "2d"
        cam = _camera_arg_expr(sc.params.get("camera"))
        if cam is not None:
            p_dict["camera"] = cam
    elif sc is not None:
        cb_fn = _safe_ident("_panel_plot", str(idx + 1), ctx.used_ids)
        lines.extend(_emit_plot_cb_helper(cb_fn, sc, ctx))
        p_dict["plot_callback"] = _RawExpr(cb_fn)
    if p_chars:
        p_dict["characters"] = p_chars

    pv = _safe_ident("panel_spec", str(idx + 1), ctx.used_ids)
    lines.extend(_fmt_expr(p_dict, indent=ctx.indent, prefix=f"{pv} = "))
    return lines, _RawExpr(pv)


def _emit_m6_storyboard_comp(
    ctx: _M6CompCtx,
    comp: Mapping[str, Any],
    panels: Sequence[Mapping[str, Any]],
    all_chars: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Emits ``create_storyboard(...)`` from ``composition``."""
    lines = [
        "",
        *_wrap_comment("Multi-panel scientific storyboard", ctx.indent),
    ]
    matched_c: set[int] = set()
    p_vars: list[_RawExpr] = []

    for idx, p_node in enumerate(panels):
        p_lines, p_expr = _emit_one_storyboard_panel_spec(
            ctx, idx, p_node, all_chars, matched_c
        )
        lines.extend(p_lines)
        p_vars.append(p_expr)

    n_p = max(1, len(p_vars))
    cols = int(_comp_opt(comp, "cols", min(2, n_p)))
    rows = int(_comp_opt(comp, "rows", math.ceil(n_p / max(cols, 1))))
    skws: list[tuple[str, Any]] = [
        ("rows", rows),
        ("cols", cols),
        ("preset", ctx.project.theme.preset),
        ("number_panels", bool(_comp_opt(comp, "number_panels", True))),
        (
            "unify_physical_scale",
            bool(_comp_opt(comp, "unify_physical_scale", True)),
        ),
    ]
    col_r = _comp_opt(comp, "col_ratios")
    row_r = _comp_opt(comp, "row_ratios")
    if col_r:
        skws.insert(2, ("col_ratios", [float(x) for x in col_r]))
    if row_r:
        skws.insert(3, ("row_ratios", [float(x) for x in row_r]))
    if comp.get("title"):
        skws.insert(0, ("title", str(comp["title"])))
    fig_v = _safe_ident("fig", "storyboard", ctx.used_ids)
    lines.extend(
        _fmt_call(
            ctx.indent,
            fig_v,
            f"{ctx.exp_pref}create_storyboard",
            [p_vars],
            skws,
        )
    )
    lines.extend(
        _fmt_call_dict_assign("scenes", "composition", fig_v, ctx.indent)
    )
    return lines


def _emit_one_comic_panel_body(
    ctx: _M6CompCtx,
    *,
    strip_v: str,
    idx: int,
    p_node: Mapping[str, Any],
    all_chars: Sequence[Mapping[str, Any]],
    matched_c: set[int],
    panel_ax_map: dict[str, str],
) -> list[str]:
    """Emits backdrop, scene plot/structure, and characters for comic panel."""
    pad = " " * ctx.indent
    pax_v = _safe_ident("ax_p", str(idx + 1), ctx.used_ids)
    lines = [f"{pad}{pax_v} = {strip_v}.panel({idx})"]
    for k_id in ("panel_id", "node_id", "scene_id"):
        if p_node.get(k_id):
            panel_ax_map[str(p_node[k_id])] = pax_v
    b_drop = str(p_node.get("backdrop", "")).strip()
    if b_drop and b_drop.lower() != "clean":
        lines.extend(
            _fmt_call(
                ctx.indent,
                None,
                f"{ctx.exp_pref}draw_scene_backdrop",
                [_RawExpr(pax_v), b_drop],
                [("preset", ctx.project.theme.preset)],
            )
        )
    p_chars = _chars_for_node(p_node, idx, all_chars, matched_c)
    sc = _resolve_node_scene(
        p_node, ctx.project, ctx.scenes_by_id, ctx.consumed, idx
    )
    if sc is not None:
        t_ax = pax_v
        if p_chars:
            t_ax = _safe_ident("ax_in", str(idx + 1), ctx.used_ids)
            lines.append(
                f"{pad}{t_ax} = {pax_v}.inset_axes((0.40, 0.22, 0.56, 0.70))"
            )
        lines.extend(
            _emit_scene_lines(
                sc,
                t_ax,
                ctx.struct_vars,
                ctx.ds_vars,
                ctx.project.datasets,
                ctx.project.theme,
                ctx.used_ids,
                ctx.indent,
                target_ax=t_ax,
            )
        )
    for ch in p_chars:
        lines.extend(
            _emit_character_call(
                pax_v, ch, ctx.project.theme.preset, ctx.indent
            )
        )
    return lines


def _emit_m6_comic_comp(
    ctx: _M6CompCtx,
    comp: Mapping[str, Any],
    panels: Sequence[Mapping[str, Any]],
    all_chars: Sequence[Mapping[str, Any]],
    anns: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Emits ``xm.plot_comic_strip(...)`` composition from ``panels``."""
    lines = [
        "",
        *_wrap_comment("Multi-panel xkcd ComicStrip composition", ctx.indent),
    ]
    eff_panels = list(panels) or [{"title": "Panel 1"}, {"title": "Panel 2"}]
    cp_vars: list[_RawExpr] = []
    for idx, p_node in enumerate(eff_panels):
        pkws: list[tuple[str, Any]] = [
            (k, str(p_node[k]))
            for k in ("title", "caption", "narration")
            if p_node.get(k)
        ]
        if not bool(p_node.get("framed", True)):
            pkws.append(("framed", False))
        lbl = p_node.get("label", p_node.get("panel_label"))
        if lbl:
            pkws.append(("panel_number", str(lbl)))
        cp_v = _safe_ident("cpanel", str(idx + 1), ctx.used_ids)
        lines.extend(_fmt_call(ctx.indent, cp_v, "xm.ComicPanel", [], pkws))
        cp_vars.append(_RawExpr(cp_v))

    cols = int(_comp_opt(comp, "cols", min(3, len(cp_vars))))
    ckws: list[tuple[str, Any]] = [
        ("ncols", cols),
        ("number_panels", bool(_comp_opt(comp, "number_panels", False))),
        ("preset", ctx.project.theme.preset),
    ]
    col_r = _comp_opt(comp, "col_ratios")
    row_r = _comp_opt(comp, "row_ratios")
    if col_r:
        ckws.insert(1, ("col_ratios", [float(x) for x in col_r]))
    if row_r:
        ckws.insert(2, ("row_ratios", [float(x) for x in row_r]))
    if comp.get("title"):
        ckws.append(("title", str(comp["title"])))
    strip_v = _safe_ident("strip", "comic", ctx.used_ids)
    lines.extend(
        _fmt_call(ctx.indent, strip_v, "xm.plot_comic_strip", [cp_vars], ckws)
    )

    matched_c: set[int] = set()
    panel_ax_map: dict[str, str] = {}
    for idx, p_node in enumerate(eff_panels):
        lines.extend(
            _emit_one_comic_panel_body(
                ctx,
                strip_v=strip_v,
                idx=idx,
                p_node=p_node,
                all_chars=all_chars,
                matched_c=matched_c,
                panel_ax_map=panel_ax_map,
            )
        )

    default_ax = f"{strip_v}.panel(0)"
    for c_i, ch_m in enumerate(all_chars):
        if c_i not in matched_c:
            lines.extend(
                _emit_character_call(
                    default_ax, ch_m, ctx.project.theme.preset, ctx.indent
                )
            )
    for ann in anns:
        tgt = _node_target_id(ann)
        lines.extend(
            _emit_m6_annotation(
                ann,
                ax_expr=panel_ax_map.get(tgt, default_ax),
                board_var=None,
                fig_expr=f"{strip_v}.figure",
                board_dims=None,
                preset=ctx.project.theme.preset,
                used_ids=ctx.used_ids,
                indent=ctx.indent,
            )
        )
    lines.extend(
        _fmt_call_dict_assign("scenes", "composition", strip_v, ctx.indent)
    )
    return lines


def _emit_one_board_panel(
    ctx: _M6CompCtx,
    *,
    board_v: str,
    board_dims: tuple[float, float],
    has_board_title: bool,
    def_w: float,
    idx: int,
    p_node: Mapping[str, Any],
    all_chars: Sequence[Mapping[str, Any]],
    matched_c: set[int],
    panel_ax_map: dict[str, str],
) -> list[str]:
    """Emits one ``Board.add_card`` (or frameless axes) panel and contents."""
    lines: list[str] = []
    px = float(p_node.get("x_mm", 10.0 + idx * (def_w + 6.0)))
    py = float(p_node.get("y_mm", 22.0 if has_board_title else 10.0))
    pw = float(p_node.get("w_mm", def_w))
    ph = float(p_node.get("h_mm", max(30.0, board_dims[1] - py - 10.0)))

    if bool(p_node.get("framed", True)):
        card_v = _safe_ident("card", str(idx + 1), ctx.used_ids)
        ckws = [
            (k, str(p_node[k]))
            for k in ("title", "subtitle")
            if p_node.get(k)
        ]
        lines.extend(
            _fmt_call(
                ctx.indent,
                card_v,
                f"{board_v}.add_card",
                [px, py, pw, ph],
                ckws,
            )
        )
        pax_v = f"{card_v}.axes"
    else:
        pax_v = _safe_ident("ax_free", str(idx + 1), ctx.used_ids)
        f_rect = _mm_box_to_fig_tuple(
            {"x_mm": px, "y_mm": py, "w_mm": pw, "h_mm": ph}, board_dims
        )
        lines.extend(
            _fmt_call(
                ctx.indent, pax_v, f"{board_v}.figure.add_axes", [f_rect], []
            )
        )
        lines.append(f"{' ' * ctx.indent}for _sp in {pax_v}.spines.values():")
        lines.append(f"{' ' * (ctx.indent + 4)}_sp.set_visible(False)")

    for k_id in ("panel_id", "node_id", "scene_id"):
        if p_node.get(k_id):
            panel_ax_map[str(p_node[k_id])] = pax_v

    lbl = str(p_node.get("label", p_node.get("panel_label", ""))).strip()
    if lbl:
        lines.extend(
            _fmt_call(
                ctx.indent,
                None,
                f"{board_v}.add_badge",
                [round(px + 5.5, 2), round(py + 4.8, 2), lbl],
                [],
            )
        )

    b_drop = str(p_node.get("backdrop", "")).strip()
    if b_drop and b_drop.lower() != "clean":
        lines.extend(
            _fmt_call(
                ctx.indent,
                None,
                f"{ctx.exp_pref}draw_scene_backdrop",
                [_RawExpr(pax_v), b_drop],
                [("preset", ctx.project.theme.preset)],
            )
        )

    sc = _resolve_node_scene(
        p_node, ctx.project, ctx.scenes_by_id, ctx.consumed, idx
    )
    if sc is not None:
        lines.extend(
            _emit_scene_lines(
                sc,
                pax_v,
                ctx.struct_vars,
                ctx.ds_vars,
                ctx.project.datasets,
                ctx.project.theme,
                ctx.used_ids,
                ctx.indent,
                target_ax=pax_v,
            )
        )

    for ch in _chars_for_node(p_node, idx, all_chars, matched_c):
        lines.extend(
            _emit_character_call(
                pax_v, ch, ctx.project.theme.preset, ctx.indent
            )
        )
    return lines


def _emit_board_overlays(
    ctx: _M6CompCtx,
    *,
    board_v: str,
    board_dims: tuple[float, float],
    panel_ax_map: Mapping[str, str],
    all_chars: Sequence[Mapping[str, Any]],
    matched_c: set[int],
    anns: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Emits board-level free characters and annotation nodes."""
    lines: list[str] = []
    stage_ax: str | None = None

    def _ensure_stage_ax() -> str:
        nonlocal stage_ax
        if stage_ax is None:
            stage_ax = _safe_ident("ax", "board_overlay_stage", ctx.used_ids)
            lines.extend(
                _fmt_call(
                    ctx.indent,
                    stage_ax,
                    f"{board_v}.figure.add_axes",
                    [(0.0, 0.0, 1.0, 1.0)],
                    [],
                )
            )
            pad = " " * ctx.indent
            lines.append(f"{pad}{stage_ax}.patch.set_visible(False)")
            lines.append(f"{pad}{stage_ax}.set_axis_off()")
        return stage_ax

    preset = ctx.project.theme.preset
    for c_i, ch_m in enumerate(all_chars):
        if c_i in matched_c:
            continue
        tgt = _node_target_id(ch_m)
        if tgt and tgt in panel_ax_map:
            lines.extend(
                _emit_character_call(
                    panel_ax_map[tgt], ch_m, preset, ctx.indent
                )
            )
        else:
            lines.extend(
                _emit_character_call(
                    _ensure_stage_ax(),
                    ch_m,
                    preset,
                    ctx.indent,
                    board_dims=board_dims,
                )
            )

    for ann in anns:
        sub = str(ann.get("subkind", ann.get("kind", "line"))).strip().lower()
        tgt = _node_target_id(ann)
        if sub in ("scroll_card", "scrollcard", "colorbar", "badge"):
            a_ax = f"{board_v}.overlay"
            b_dims: tuple[float, float] | None = board_dims
        elif tgt and tgt in panel_ax_map:
            a_ax = panel_ax_map[tgt]
            b_dims = None
        else:
            a_ax = _ensure_stage_ax()
            b_dims = board_dims
        lines.extend(
            _emit_m6_annotation(
                ann,
                ax_expr=a_ax,
                board_var=board_v,
                fig_expr=f"{board_v}.figure",
                board_dims=b_dims,
                preset=preset,
                used_ids=ctx.used_ids,
                indent=ctx.indent,
            )
        )
    return lines


def _emit_m6_board_comp(
    ctx: _M6CompCtx,
    comp: Mapping[str, Any],
    tmpl: str,
    board_dims: tuple[float, float],
    panels: Sequence[Mapping[str, Any]],
    all_chars: Sequence[Mapping[str, Any]],
    anns: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Emits millimeter ``xm.Board(...)`` multi-panel composition."""
    w_mm, h_mm = board_dims
    lines = [
        "",
        *_wrap_comment(
            f"Millimeter Board composition (template={tmpl!r}, "
            f"{w_mm:.1f}x{h_mm:.1f} mm)",
            ctx.indent,
        ),
    ]
    board_v = _safe_ident("board", tmpl or "comp", ctx.used_ids)
    bkws: list[tuple[str, Any]] = [
        ("width_mm", w_mm),
        ("height_mm", h_mm),
        ("preset", ctx.project.theme.preset),
    ]
    for key_name in ("title", "subtitle"):
        if comp.get(key_name):
            bkws.append((key_name, str(comp[key_name])))
    bg_s = ctx.project.theme.background.strip().lower()
    if bg_s in patterns.BACKGROUND_STYLES and bg_s not in ("none", "paper"):
        bkws.append(("background_style", bg_s))
    lines.extend(_fmt_call(ctx.indent, board_v, "xm.Board", [], bkws))

    matched_c: set[int] = set()
    panel_ax_map: dict[str, str] = {}
    n_p = max(1, len(panels))
    def_w = round((w_mm - 20.0 - 6.0 * (n_p - 1)) / n_p, 2)
    has_title = bool(comp.get("title"))

    for idx, p_node in enumerate(panels):
        lines.extend(
            _emit_one_board_panel(
                ctx,
                board_v=board_v,
                board_dims=board_dims,
                has_board_title=has_title,
                def_w=def_w,
                idx=idx,
                p_node=p_node,
                all_chars=all_chars,
                matched_c=matched_c,
                panel_ax_map=panel_ax_map,
            )
        )

    lines.extend(
        _emit_board_overlays(
            ctx,
            board_v=board_v,
            board_dims=board_dims,
            panel_ax_map=panel_ax_map,
            all_chars=all_chars,
            matched_c=matched_c,
            anns=anns,
        )
    )
    lines.extend(
        _fmt_call_dict_assign("scenes", "composition", board_v, ctx.indent)
    )
    return lines


def _emit_non_api_diagnostics(
    project: project_mod.StudioProject,
    *,
    emit_warnings: bool,
) -> list[str]:
    """Emits ``# NOTE [GUI-ONLY OPERATION]:`` comments & optional warnings."""
    comments: list[str] = []
    seen_gt = {
        (gt.target_id, gt.operation) for gt in project.gui_only_transforms
    }
    seen_ra = {ra.asset_id for ra in project.raster_imports}

    for gt in project.gui_only_transforms:
        detail = (
            f"target={gt.target_id!r} operation={gt.operation!r} "
            f"({gt.reason or 'GUI-only visual override without Python API'})"
        )
        if gt.params:
            detail = f"{detail} params={gt.params!r}"
        comments.extend(
            _wrap_comment(detail, indent=0, tag="# NOTE [GUI-ONLY OPERATION]: ")
        )
        if emit_warnings:
            warnings.warn(
                f"GUI-only operation {gt.operation!r} on target "
                f"{gt.target_id!r} cannot be reproduced 1:1 via the pure "
                f"scientific Python API: {gt.reason or 'no API equivalent'}.",
                ProjectReproducibilityWarning,
                stacklevel=3,
            )

    for ra in project.raster_imports:
        detail = (
            f"raster_import={ra.asset_id!r} ({ra.name or ra.mime_type}, "
            f"{ra.width_px}x{ra.height_px}px, locked_aspect={ra.locked_aspect})"
            " is a flattened external raster asset separated from editable "
            "scientific scenes."
        )
        comments.extend(
            _wrap_comment(detail, indent=0, tag="# NOTE [GUI-ONLY OPERATION]: ")
        )
        if emit_warnings:
            warnings.warn(
                f"External raster import {ra.asset_id!r} "
                f"({ra.name or ra.mime_type}, {ra.width_px}x{ra.height_px}px) "
                "cannot be reproduced as a quantitative scientific Python "
                "plot scene.",
                ProjectReproducibilityWarning,
                stacklevel=3,
            )

    _, _, _, panels, _, _, _, extra_rasters = _unpack_m6_composition(
        project.composition
    )
    for idx, p_node in enumerate(panels):
        pid = str(
            p_node.get("panel_id", p_node.get("node_id", f"panel_{idx}"))
        )
        unlocked = (
            p_node.get("preserve_physical_scale") is False
            or bool(p_node.get("visual_stretch", False))
        )
        if unlocked and (pid, "visual_stretch") not in seen_gt:
            seen_gt.add((pid, "visual_stretch"))
            msg = (
                f"target={pid!r} operation='visual_stretch' "
                "(non-uniform GUI physical-scale unlock has no 1:1 A API)"
            )
            comments.extend(
                _wrap_comment(
                    msg, indent=0, tag="# NOTE [GUI-ONLY OPERATION]: "
                )
            )
            if emit_warnings:
                warnings.warn(
                    f"GUI-only operation 'visual_stretch' on target {pid!r} "
                    "cannot be reproduced 1:1 via unified physical-scale API.",
                    ProjectReproducibilityWarning,
                    stacklevel=3,
                )

    for idx, r_node in enumerate(extra_rasters):
        aid = str(
            r_node.get("asset_id", r_node.get("node_id", f"raster_{idx}"))
        )
        if aid not in seen_ra:
            seen_ra.add(aid)
            nm = str(r_node.get("name", "image/png"))
            w_p = int(r_node.get("natural_w", r_node.get("width_px", 0)))
            h_p = int(r_node.get("natural_h", r_node.get("height_px", 0)))
            msg = (
                f"raster_import={aid!r} ({nm}, {w_p}x{h_p}px, "
                "locked_aspect=True) is a flattened external raster asset."
            )
            comments.extend(
                _wrap_comment(
                    msg, indent=0, tag="# NOTE [GUI-ONLY OPERATION]: "
                )
            )
            if emit_warnings:
                warnings.warn(
                    f"External raster import {aid!r} ({nm}) cannot be "
                    "reproduced as a quantitative scientific Python scene.",
                    ProjectReproducibilityWarning,
                    stacklevel=3,
                )
    return comments


def _build_style_context_lines(
    project: project_mod.StudioProject,
) -> list[str]:
    """Builds font-policy guards and ``with xm.xkcd_style(...):`` block head."""
    req_font = project.theme.font_family.strip() or "Patrick Hand"
    is_xkcd_font = req_font.lower() in ("xkcd script", "xkcd-script", "xkcd")
    pre_lines: list[str] = []
    font_arg: Any = req_font

    if is_xkcd_font and project.metadata.commercial_safe:
        pre_lines.extend(
            _wrap_comment(
                "Font policy: metadata.commercial_safe=True enforces SIL OFL "
                "1.1 'Patrick Hand' instead of CC BY-NC 3.0 'xkcd Script'.",
            )
        )
        font_arg = "Patrick Hand"
    elif is_xkcd_font:
        pre_lines.extend(
            _wrap_comment(
                "Font policy: non-commercial CC BY-NC 3.0 'xkcd Script' "
                "(auto-falls back to SIL OFL 1.1 'Patrick Hand' when "
                "XM_COMMERCIAL_SAFE=1).",
            )
        )
        pre_lines.extend(
            [
                '_cs_env = os.environ.get("XM_COMMERCIAL_SAFE", "").strip()',
                '_active_font = "Patrick Hand" if _cs_env == "1" else '
                '"xkcd Script"',
            ]
        )
        font_arg = _RawExpr("_active_font")
    else:
        pre_lines.extend(
            _wrap_comment(
                f"Font policy: commercial-safe typeface {req_font!r} "
                f"(commercial_safe={project.metadata.commercial_safe}).",
            )
        )

    style_kws: list[tuple[str, Any]] = [("font", font_arg)]
    if project.theme.palette and project.theme.palette != "okabe_ito":
        style_kws.append(("palette", project.theme.palette))
    if project.theme.background.strip().startswith("#"):
        style_kws.append(("background", project.theme.background.strip()))
    style_kws.append(("precise", bool(project.theme.precise_mode)))

    ctx_call = _fmt_call(
        0, None, "xm.xkcd_style", [project.theme.preset], style_kws
    )
    ctx_call[0] = f"with {ctx_call[0]}"
    ctx_call[-1] = f"{ctx_call[-1]}:"
    return [*pre_lines, *ctx_call]


def _prepare_m6_composition_codegen(
    project: project_mod.StudioProject,
    struct_vars: Mapping[str, str],
    ds_vars: Mapping[str, str],
    used_ids: set[str],
) -> tuple[bool, str | None, set[str], list[str]]:
    """Dispatches active M6 composition codegen and tracks consumed scenes."""
    tmpl, w_mm, h_mm, panels, chars, anns, steps, _ = _unpack_m6_composition(
        project.composition
    )
    use_m6 = _is_active_m6_composition(tmpl, panels, steps, anns)
    exp_pref, exp_import = _explainer_api_prefix()
    if exp_import is not None:
        used_ids.add("xm_explainer")

    consumed: set[str] = set()
    if not use_m6:
        return False, exp_import, consumed, []

    ctx = _M6CompCtx(
        project=project,
        scenes_by_id={sc.scene_id: sc for sc in project.scenes},
        consumed=consumed,
        struct_vars=struct_vars,
        ds_vars=ds_vars,
        used_ids=used_ids,
        exp_pref=exp_pref,
        indent=4,
    )
    if tmpl == "vertical_explainer" or steps:
        comp_lines = _emit_m6_explainer_comp(
            ctx,
            project.composition,
            steps if steps else panels,
            panels,
            chars,
            anns,
        )
    elif tmpl in ("mechanism_storyboard", "storyboard"):
        comp_lines = _emit_m6_storyboard_comp(
            ctx, project.composition, panels, chars
        )
    elif tmpl in ("comic_strip_3p", "comic_strip"):
        comp_lines = _emit_m6_comic_comp(
            ctx, project.composition, panels, chars, anns
        )
    else:
        comp_lines = _emit_m6_board_comp(
            ctx,
            project.composition,
            tmpl,
            (w_mm, h_mm),
            panels,
            chars,
            anns,
        )
    return True, exp_import, consumed, comp_lines


def _wrap_script_body_lines(lines: Sequence[str]) -> list[str]:
    """Re-wraps any non-comment body lines exceeding ``_MAX_COL`` columns."""
    out: list[str] = []
    for raw_ln in lines:
        if len(raw_ln) <= _MAX_COL or raw_ln.lstrip().startswith("#"):
            out.append(raw_ln)
        else:
            out.extend(_rewrap_indented_line(raw_ln))
    return out


def project_to_python(
    project: project_mod.StudioProject,
    *,
    emit_warnings: bool = True,
) -> str:
    """Generates a runnable ``<= 80``-col PEP-8 Python script for ``project``.

    Args:
      project: Validated ``StudioProject`` instance.
      emit_warnings: When ``True``, emits ``ProjectReproducibilityWarning`` for
        every entry in ``project.gui_only_transforms`` and
        ``project.raster_imports``.

    Returns:
      Self-contained Python source string clean under
      ``ruff check --select E,W,F``.
    """
    diag_comments = _emit_non_api_diagnostics(
        project, emit_warnings=emit_warnings
    )
    used_ids: set[str] = {
        "xm",
        "np",
        "plt",
        "os",
        "structures",
        "datasets",
        "scenes",
    }
    ctx_head = _build_style_context_lines(project)
    inner: list[str] = [
        "    structures = {}",
        "    datasets = {}",
        "    scenes = {}",
    ]

    struct_vars: dict[str, str] = {}
    for sid in project.structures:
        session = project.get_structure_session(sid)
        s_var = _safe_ident("struct", sid, used_ids)
        struct_vars[sid] = s_var
        inner.append("")
        inner.extend(
            _wrap_comment(
                f"Structure {sid!r} ({len(session.history)} edit op(s))",
                indent=4,
            )
        )
        inner.extend(
            _indent_session_code(session.to_python_code(var_name=s_var), 4)
        )
        inner.extend(_fmt_call_dict_assign("structures", sid, s_var, indent=4))

    ds_vars: dict[str, str] = {}
    for did, ds_entry in project.datasets.items():
        d_var = _safe_ident("ds", did, used_ids)
        ds_vars[did] = d_var
        inner.append("")
        inner.extend(
            _emit_dataset_lines(did, ds_entry, d_var, struct_vars, indent=4)
        )

    use_m6, exp_import, consumed, m6_lines = _prepare_m6_composition_codegen(
        project, struct_vars, ds_vars, used_ids
    )

    scene_ax_vars: dict[str, tuple[str, str]] = {}
    for sc in project.scenes:
        if sc.scene_id in consumed:
            continue
        ax_var = _safe_ident("ax", sc.scene_id, used_ids)
        eff_ptype = (sc.plot_type or "").strip().lower()
        if not eff_ptype and sc.source_id in project.datasets:
            eff_ptype = str(project.datasets[sc.source_id].get("kind", ""))
        scene_ax_vars[sc.scene_id] = (ax_var, eff_ptype)
        inner.append("")
        inner.extend(
            _emit_scene_lines(
                sc,
                ax_var,
                struct_vars,
                ds_vars,
                project.datasets,
                project.theme,
                used_ids,
                indent=4,
            )
        )

    if use_m6:
        inner.extend(m6_lines)
    else:
        inner.extend(
            _emit_composition_characters(
                project, scene_ax_vars, used_ids, indent=4
            )
        )

    body_lines = _wrap_script_body_lines([*ctx_head, *inner])
    body_text = "\n".join(body_lines)

    imports: list[str] = []
    if "os." in body_text:
        imports.append("import os")
    if "plt." in body_text:
        imports.append("import matplotlib.pyplot as plt")
    if "np." in body_text:
        imports.append("import numpy as np")
    imports.append("import xkcd_matchem as xm")
    if exp_import is not None and "xm_explainer." in body_text:
        imports.append(exp_import)

    header = _wrap_comment(
        f"Reproducible xkcd-matchem project: {project.metadata.title} "
        f"(schema v{project.schema_version})"
    )
    if diag_comments:
        header.extend(["", *diag_comments])

    return "\n".join([*header, "", *imports, "", *body_lines]) + "\n"
