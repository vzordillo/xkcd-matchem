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

from __future__ import annotations

import ast
from collections.abc import Mapping
from collections.abc import Sequence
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


def _emit_bands_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.BandStructure(...)``."""
    pad = " " * indent
    k_dist = data.get("k_distances", data.get("k", [0.0, 1.0]))
    eigs = data.get("eigenvalues", [[[-1.0, 1.0], [-0.5, 1.5]]])
    ef = float(data.get("fermi_energy", 0.0))
    lines = [f"{pad}{lhs} = xm.BandStructure("]
    lines.extend(
        _fmt_np_array(k_dist, indent + 4, prefix="k_distances=", suffix=",")
    )
    lines.extend(
        _fmt_np_array(eigs, indent + 4, prefix="eigenvalues=", suffix=",")
    )
    lines.append(f"{' ' * (indent + 4)}fermi_energy={ef!r},")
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
        lines.extend(
            _fmt_expr(
                [float(v) for v in data["k_ticks"]],
                indent + 4,
                prefix="k_ticks=",
                suffix=",",
            )
        )
    if data.get("occupations") is not None:
        lines.extend(
            _fmt_np_array(
                data["occupations"],
                indent + 4,
                prefix="occupations=",
                suffix=",",
            )
        )
    if data.get("projections"):
        lines.append(f"{' ' * (indent + 4)}projections={{")
        for ch, arr in data["projections"].items():
            lines.extend(
                _fmt_np_array(
                    arr, indent + 8, prefix=f"{str(ch)!r}: ", suffix=","
                )
            )
        lines.append(f"{' ' * (indent + 4)}}},")
    lines.append(f"{pad})")
    return lines


def _emit_dos_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.DensityOfStates(...)``."""
    pad = " " * indent
    energies = data.get("energies", [-2.0, 0.0, 2.0])
    tdos = data.get("total_dos", [1.0, 0.0, 1.2])
    ef = float(data.get("fermi_energy", 0.0))
    lines = [f"{pad}{lhs} = xm.DensityOfStates("]
    lines.extend(
        _fmt_np_array(energies, indent + 4, prefix="energies=", suffix=",")
    )
    lines.extend(
        _fmt_np_array(tdos, indent + 4, prefix="total_dos=", suffix=",")
    )
    lines.append(f"{' ' * (indent + 4)}fermi_energy={ef!r},")
    if data.get("spin_down_dos") is not None:
        lines.extend(
            _fmt_np_array(
                data["spin_down_dos"],
                indent + 4,
                prefix="spin_down_dos=",
                suffix=",",
            )
        )
    if data.get("projected_dos"):
        lines.append(f"{' ' * (indent + 4)}projected_dos={{")
        for ch, arr in data["projected_dos"].items():
            lines.extend(
                _fmt_np_array(
                    arr, indent + 8, prefix=f"{str(ch)!r}: ", suffix=","
                )
            )
        lines.append(f"{' ' * (indent + 4)}}},")
    lines.append(f"{pad})")
    return lines


def _emit_cohp_ctor(
    lhs: str, data: Mapping[str, Any], indent: int
) -> list[str]:
    """Emits ``lhs = xm.CohpData(...)``."""
    pad = " " * indent
    lines = [f"{pad}{lhs} = xm.CohpData("]
    lines.extend(
        _fmt_np_array(
            data["energies"], indent + 4, prefix="energies=", suffix=","
        )
    )
    for key in ("cohp", "icohp", "spin_down_cohp", "spin_down_icohp"):
        tbl = data.get(key)
        if tbl:
            lines.append(f"{' ' * (indent + 4)}{key}={{")
            for b_lbl, arr in tbl.items():
                lines.extend(
                    _fmt_np_array(
                        arr,
                        indent + 8,
                        prefix=f"{str(b_lbl)!r}: ",
                        suffix=",",
                    )
                )
            lines.append(f"{' ' * (indent + 4)}}},")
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
    lines = [f"{pad}{lhs} = xm.PhononBandStructure("]
    lines.extend(
        _fmt_np_array(q_dist, indent + 4, prefix="q_distances=", suffix=",")
    )
    lines.extend(
        _fmt_np_array(freqs, indent + 4, prefix="frequencies=", suffix=",")
    )
    if q_lbls:
        lines.extend(
            _fmt_expr(list(q_lbls), indent + 4, prefix="q_labels=", suffix=",")
        )
    if q_tks:
        lines.extend(
            _fmt_expr(
                [float(x) for x in q_tks],
                indent + 4,
                prefix="q_ticks=",
                suffix=",",
            )
        )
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
    "structureId": "structure_id",
    "twoTheta": "two_theta",
    "twoThetaRange": "two_theta_range",
    "xMin": "x_min",
    "xMax": "x_max",
    "nPoints": "n_points",
    "xLabel": "x_label",
    "yLabel": "y_label",
    "freqMHz": "spectrometer_mhz",
    "spectrometerMhz": "spectrometer_mhz",
    "ppmRange": "ppm_range",
    "bindingEnergy": "binding_energy",
    "kDistances": "k_distances",
    "fermiEnergy": "fermi_energy",
    "kLabels": "k_labels",
    "kTicks": "k_ticks",
    "totalDos": "total_dos",
    "projectedDos": "projected_dos",
    "spinDownDos": "spin_down_dos",
    "qDistances": "q_distances",
    "qLabels": "q_labels",
    "qTicks": "q_ticks",
    "currentDensity": "current_density",
    "chargeVoltage": "charge_voltage",
    "chargeCapacity": "charge_capacity",
    "bandGap": "band_gap",
    "fermiRange": "fermi_range",
    "yTrue": "y_true",
    "yPred": "y_pred",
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
) -> list[str]:
    """Emits 2D skeletal molecule or reaction-scheme plot calls."""
    p = dict(scene.params)
    ptype = (scene.plot_type or "").strip().lower()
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
        return _fmt_call(
            indent, ax_var, "xm.plot_reaction_scheme", [r_ids, p_ids], kws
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
    return _fmt_call(indent, ax_var, "xm.plot_molecule", [s_var], kws)


def _emit_structure_scene(
    scene: project_mod.ProjectScene,
    ax_var: str,
    struct_vars: Mapping[str, str],
    theme_cfg: project_mod.ProjectTheme,
    indent: int,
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
            scene, ax_var, s_var, struct_vars, theme_cfg, indent
        )

    p = dict(scene.params)
    ptype = (scene.plot_type or "").strip().lower()
    cam_expr = _camera_arg_expr(p.get("camera"))
    kws: list[tuple[str, Any]] = []
    if "supercell" in p and ptype in ("slab", "crystal", ""):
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
    elif ptype == "molecule":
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
    return _fmt_call(indent, ax_var, fn_name, pos_args, kws)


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
        "two_theta_range",
        "ppm_range",
        "ylim",
        "xlim",
        "fit_range",
        "fermi_range",
        "corners",
        "left_leg",
        "right_leg",
    }
)


def _pick_key(data: Mapping[str, Any], candidates: Sequence[str]) -> str:
    """Returns the first present key in ``data`` from ``candidates``."""
    for key in candidates:
        if key in data:
            return key
    return candidates[0]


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
    "dos": (
        "xm.plot_dos",
        ("orientation", "xlim", "shift_fermi", "shade"),
    ),
    "cohp": (
        "xm.plot_cohp",
        (
            "interactions",
            "minus_cohp",
            "integrated",
            "xlim",
            "ylim",
            "orientation",
            "shade_lobes",
        ),
    ),
    "phonons": (
        "xm.plot_phonon_bands",
        ("unit", "ylim", "highlight_imaginary"),
    ),
}

# (fn_name, x_cands, y_cands, ref_data_kws, copy_kws)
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
        "xm.plot_cyclic_voltammetry",
        ("potential", "scans", "x"),
        ("current", "y"),
        (),
        (
            "convention",
            "annotate_peaks",
            "show_e_half",
            "show_scan_arrows",
            "scan_labels",
        ),
    ),
    "tafel": (
        "xm.plot_tafel",
        ("overpotential", "eta", "y"),
        ("current_density", "j", "x"),
        (),
        ("unit", "fit_range", "annotate_slope"),
    ),
    "battery": (
        "xm.plot_battery_profile",
        ("capacity", "x"),
        ("voltage", "y"),
        ("charge_voltage", "charge_capacity", "cycle_labels"),
        ("plateau_shade", "capacity_unit"),
    ),
    "dqdv": (
        "xm.plot_dqdv",
        ("voltage", "x"),
        ("capacity", "y"),
        ("charge_voltage", "charge_capacity"),
        ("smooth_window", "annotate_peaks", "capacity_unit"),
    ),
    "hull_2d": (
        "xm.plot_phase_diagram_2d",
        ("compositions", "x"),
        ("energies", "y"),
        ("labels",),
        ("xlabel",),
    ),
    "ternary": (
        "xm.plot_ternary_phase_diagram",
        ("compositions",),
        None,
        ("energies", "labels"),
        ("corners", "show_grid", "shade"),
    ),
    "eos": (
        "xm.plot_eos",
        ("volumes", "x"),
        ("energies", "y"),
        (),
        ("fit_birch_murnaghan", "energy_basis"),
    ),
    "volcano": (
        "xm.plot_volcano",
        ("descriptors", "x"),
        ("activities", "y"),
        ("labels",),
        (
            "left_leg",
            "right_leg",
            "fit_legs",
            "peak_shade",
            "xlabel",
            "ylabel",
            "invert_y",
        ),
    ),
    "rdf": (
        "xm.plot_rdf",
        ("r", "r_vals", "x"),
        ("g", "g_vals", "y"),
        (),
        ("unit",),
    ),
    "parity": (
        "xm.plot_parity",
        ("y_true", "reference", "x"),
        ("y_pred", "predicted", "y"),
        (),
        ("unit", "show_metrics"),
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
) -> list[str]:
    """Dispatches ``plot_2d`` scenes to the exact ``xm.plot_*`` function."""
    tail_kws: list[tuple[str, Any]] = [("preset", theme_cfg.preset)]
    if title:
        tail_kws.append(("title", title))

    if kind in _DIRECT_CONTAINER_PLOTTERS:
        fn_name, allowed = _DIRECT_CONTAINER_PLOTTERS[kind]
        kws = _copy_known_kws(params, allowed, _TUPLE_PARAM_KEYS)
        return _fmt_call(
            indent, ax_var, fn_name, [_RawExpr(ds_var)], kws + tail_kws
        )

    if kind == "bands_dos":
        kws = _copy_known_kws(
            params, ("ylim", "shift_fermi"), _TUPLE_PARAM_KEYS
        )
        return _fmt_call(
            indent,
            ax_var,
            "xm.plot_bands_dos",
            [_RawExpr(f"{ds_var}[0]"), _RawExpr(f"{ds_var}[1]")],
            kws + tail_kws,
        )

    if kind in ("nmr", "xps"):
        return _emit_nmr_or_xps_plot(
            kind,
            ds_var,
            ax_var,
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
        return _fmt_call(indent, ax_var, fn_name, pos, kws + tail_kws)

    return _emit_special_tabular_plot(
        kind, ds_var, ax_var, params, ds_data, tail_kws, indent
    )


def _emit_character_call(
    ax_expr: str,
    char_spec: Mapping[str, Any],
    preset: str,
    indent: int,
) -> list[str]:
    """Emits an ``xm.draw_stick_scientist(...)`` statement onto ``ax_expr``."""
    xy_raw = char_spec.get("xy", (0.20, 0.12))
    xy_tup = (float(xy_raw[0]), float(xy_raw[1]))
    c_name = str(char_spec.get("character", "cueball"))
    size = float(char_spec.get("size", 0.34))
    kws: list[tuple[str, Any]] = []
    for k in (
        "pose",
        "facing",
        "flip",
        "prop",
        "left_prop",
        "right_prop",
        "expression",
        "emote",
        "speech",
        "bubble_kind",
        "coords",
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
) -> list[str]:
    """Emits coupled trajectory sparkline/NEB plot and optional GIF export."""
    sid = scene.source_id
    p = dict(scene.params)
    ptype = (scene.plot_type or "").strip().lower()
    tail_kws: list[tuple[str, Any]] = [("preset", theme_cfg.preset)]
    if scene.title:
        tail_kws.append(("title", scene.title))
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
                _fmt_call(
                    indent, ax_var, "xm.plot_neb", [src_arg], kws + tail_kws
                )
            )
        elif "frames" in d_data:
            kws = _copy_known_kws(p, ("quantity", "running_window"))
            lines.extend(
                _fmt_call(
                    indent,
                    ax_var,
                    "xm.plot_md_timeseries",
                    [_RawExpr(d_var)],
                    kws + tail_kws,
                )
            )
            if p.get("out_path"):
                akws = _copy_known_kws(p, ("fps", "stride", "ping_pong"))
                lines.extend(
                    _fmt_call(
                        indent,
                        None,
                        "xm.animate_trajectory",
                        [_RawExpr(d_var), str(p["out_path"])],
                        akws + tail_kws,
                    )
                )
        else:
            lines.extend(
                _emit_special_tabular_plot(
                    "md_timeseries", d_var, ax_var, p, d_data, tail_kws, indent
                )
            )
        return lines

    if sid in struct_vars:
        s_var = struct_vars[sid]
        lines.extend(
            _fmt_call(
                indent,
                ax_var,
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
            lines.extend(
                _fmt_call(
                    indent,
                    None,
                    "xm.animate_orbit",
                    [_RawExpr(s_var), str(p["out_path"])],
                    okws + tail_kws,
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
) -> list[str]:
    """Emits Python statements rendering one ``ProjectScene``."""
    lines = _wrap_comment(
        f"Scene {scene.scene_id!r} (kind={scene.kind!r}, "
        f"preserve_physical_scale={scene.preserve_physical_scale})",
        indent=indent,
    )
    ptype = (scene.plot_type or "").strip().lower()

    if scene.kind in ("structure_3d", "structure_2d"):
        lines.extend(
            _emit_structure_scene(
                scene, ax_var, struct_vars, theme_cfg, indent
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
            )
        )
    elif scene.kind == "plot_2d":
        if ptype == "character":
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
            lines.append(f"{' ' * indent}{ax_var}.set_axis_off()")
            c_spec = scene.params.get("character_spec", scene.params)
            if isinstance(c_spec, Mapping):
                lines.extend(
                    _emit_character_call(
                        ax_var, c_spec, theme_cfg.preset, indent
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
            lines.extend(
                _fmt_call(
                    indent, ax_var, "xm.plot_xrd", [_RawExpr(xrd_var)], pkws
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
                [_RawExpr(ax_var)],
                [("style", bg_style)],
            )
        )

    for c_item in scene.params.get("characters", ()):
        if isinstance(c_item, Mapping):
            target_ax = (
                f"{ax_var}[1][0]" if ptype == "bands_dos" else ax_var
            )
            lines.extend(
                _emit_character_call(
                    target_ax, c_item, theme_cfg.preset, indent
                )
            )

    lines.extend(
        _fmt_call_dict_assign("scenes", scene.scene_id, ax_var, indent=indent)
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


def _emit_non_api_diagnostics(
    project: project_mod.StudioProject,
    *,
    emit_warnings: bool,
) -> list[str]:
    """Emits ``# NOTE [GUI-ONLY OPERATION]:`` comments & optional warnings."""
    comments: list[str] = []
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

    scene_ax_vars: dict[str, tuple[str, str]] = {}
    for sc in project.scenes:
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

    inner.extend(
        _emit_composition_characters(project, scene_ax_vars, used_ids, indent=4)
    )
    body_lines = [*ctx_head, *inner]
    body_text = "\n".join(body_lines)

    imports: list[str] = []
    if "os." in body_text:
        imports.append("import os")
    if "plt." in body_text:
        imports.append("import matplotlib.pyplot as plt")
    if "np." in body_text:
        imports.append("import numpy as np")
    imports.append("import xkcd_matchem as xm")

    header = _wrap_comment(
        f"Reproducible xkcd-matchem project: {project.metadata.title} "
        f"(schema v{project.schema_version})"
    )
    if diag_comments:
        header.extend(["", *diag_comments])

    return "\n".join([*header, "", *imports, "", *body_lines]) + "\n"
