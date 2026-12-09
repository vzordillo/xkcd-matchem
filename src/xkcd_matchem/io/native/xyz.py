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
"""Native parser and writer for XYZ and extended XYZ files."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import pathlib
import re
import shlex
from typing import Any

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.core import units
from xkcd_matchem.data import elements
from xkcd_matchem.io import fidelity
from xkcd_matchem.io import registry
from xkcd_matchem.io.native import _limits


_KEYVAL_PATTERN = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
_DEFAULT_PROPS: tuple[tuple[str, str, int], ...] = (
    ("species", "S", 1),
    ("pos", "R", 3),
)


def _parse_extxyz_comment(comment: str) -> dict[str, Any]:
    """Extracts Lattice, pbc, and scalar metadata from an extXYZ header line."""
    meta: dict[str, Any] = {"comment": comment}
    for match in _KEYVAL_PATTERN.finditer(comment):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else match.group(3)
        meta[key] = val
    return meta


def _parse_pbc_value(raw_pbc: str) -> tuple[bool, bool, bool] | None:
    """Parses extXYZ ``pbc`` strings such as ``'T T F'`` or ``'TTF'``."""
    cleaned = raw_pbc.replace(",", " ").strip()
    flags = cleaned.split()
    if len(flags) == 1 and len(flags[0]) == 3:
        flags = list(flags[0])
    if len(flags) != 3:
        return None
    return (
        flags[0].upper() in ("T", "TRUE", "1"),
        flags[1].upper() in ("T", "TRUE", "1"),
        flags[2].upper() in ("T", "TRUE", "1"),
    )


def _parse_properties_spec(raw_spec: str) -> list[tuple[str, str, int]]:
    """Parses ``Properties=name:type:cols:...`` into column triplets."""
    tokens = raw_spec.strip().split(":")
    if len(tokens) < 3 or len(tokens) % 3 != 0:
        raise exceptions.ParseError(
            f"Malformed extXYZ Properties specification: {raw_spec!r}"
        )
    specs: list[tuple[str, str, int]] = []
    for idx in range(0, len(tokens), 3):
        name = tokens[idx].strip().lower()
        dtype_code = tokens[idx + 1].strip().upper()
        try:
            width = int(tokens[idx + 2].strip())
        except ValueError as exc:
            raise exceptions.ParseError(
                f"Invalid column count in extXYZ Properties: {raw_spec!r}"
            ) from exc
        if dtype_code not in ("S", "R", "I", "L") or width <= 0:
            raise exceptions.ParseError(
                f"Invalid field spec '{name}:{dtype_code}:{width}' in extXYZ."
            )
        specs.append((name, dtype_code, width))
    return specs


def _tokenize_xyz_row(line: str) -> list[str]:
    """Splits an XYZ/extXYZ atom row supporting quoted string tokens."""
    if '"' in line or "'" in line:
        try:
            return shlex.split(line)
        except ValueError as exc:
            raise exceptions.ParseError(
                f"Unclosed quote in extXYZ atom row: {line!r}"
            ) from exc
    return line.split()


def _parse_extxyz_bool(token: str, dtype_code: str) -> bool:
    """Parses an extXYZ logical (``L``) or integer (``I``) mask token."""
    if dtype_code == "I":
        return int(token) != 0
    upper = token.strip().upper()
    if upper in ("T", "TRUE", "1"):
        return True
    if upper in ("F", "FALSE", "0"):
        return False
    raise exceptions.ParseError(f"Invalid extXYZ logical token: {token!r}")


def _parse_species_token(raw_sym: str) -> str:
    """Resolves an element symbol or atomic number string."""
    stripped = raw_sym.strip()
    if stripped.isdigit():
        return elements.get_element(int(stripped)).symbol
    return elements.get_element(stripped).symbol


def _parse_energies_from_header(
    meta: dict[str, Any],
    comment: str,
) -> dict[str, float]:
    """Extracts total and named scalar energies from extXYZ metadata."""
    energies: dict[str, float] = {}
    for ekey in ("energy", "Energy", "free_energy"):
        if ekey in meta:
            try:
                energies["total"] = float(meta[ekey])
                break
            except ValueError:
                pass
    if "total" not in energies:
        energy_match = re.search(
            r"(?<![A-Za-z0-9_])energy\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            comment,
        )
        if energy_match:
            energies["total"] = float(energy_match.group(1))
    for key, val in meta.items():
        if key.startswith("energy_") and len(key) > 7:
            sub_key = key[7:]
            with contextlib.suppress(TypeError, ValueError):
                energies[sub_key] = float(val)
    return energies


def _parse_atom_rows(
    lines: list[str],
    row_start: int,
    n_atoms: int,
    prop_specs: list[tuple[str, str, int]],
) -> dict[str, Any]:
    """Parses ``n_atoms`` rows according to ``prop_specs`` column layout."""
    total_cols = sum(spec[2] for spec in prop_specs)
    col_offsets: list[tuple[str, str, int, int]] = []
    offset = 0
    for name, dtype_code, width in prop_specs:
        col_offsets.append((name, dtype_code, offset, width))
        offset += width

    rows_tokens: list[list[str]] = []
    for idx in range(n_atoms):
        parts = _tokenize_xyz_row(lines[row_start + idx])
        if len(parts) < total_cols:
            raise exceptions.ParseError(
                f"Malformed XYZ atom line at {row_start + 1 + idx}: "
                f"expected >= {total_cols} columns, got {len(parts)}."
            )
        rows_tokens.append(parts)

    parsed: dict[str, Any] = {}
    for name, dtype_code, col0, width in col_offsets:
        try:
            _decode_property_column(
                parsed, rows_tokens, n_atoms, name, dtype_code, col0, width
            )
        except (exceptions.StructureError, ValueError) as exc:
            raise exceptions.ParseError(
                f"Invalid XYZ property {name!r} around line {row_start + 1}: "
                f"{exc}"
            ) from exc

    if "symbols" not in parsed or "positions" not in parsed:
        raise exceptions.ParseError(
            "extXYZ Properties must define both species and 3D pos columns."
        )
    return parsed


def _decode_property_column(
    parsed: dict[str, Any],
    rows_tokens: list[list[str]],
    n_atoms: int,
    name: str,
    dtype_code: str,
    col0: int,
    width: int,
) -> None:
    """Decodes a single extXYZ property slice across all atom rows."""
    if name in ("species", "element", "symbol", "z", "numbers") and width == 1:
        parsed["symbols"] = [
            _parse_species_token(row[col0]) for row in rows_tokens
        ]
    elif name in ("pos", "positions") and width == 3:
        arr = np.zeros((n_atoms, 3), dtype=np.float64)
        for idx, row in enumerate(rows_tokens):
            arr[idx] = [
                float(row[col0]),
                float(row[col0 + 1]),
                float(row[col0 + 2]),
            ]
        parsed["positions"] = arr
    elif name in ("forces", "force") and width == 3:
        arr = np.zeros((n_atoms, 3), dtype=np.float64)
        for idx, row in enumerate(rows_tokens):
            arr[idx] = [
                float(row[col0]),
                float(row[col0 + 1]),
                float(row[col0 + 2]),
            ]
        parsed["forces"] = arr
    elif name in ("vel", "velo", "velocities") and width == 3:
        arr = np.zeros((n_atoms, 3), dtype=np.float64)
        for idx, row in enumerate(rows_tokens):
            arr[idx] = [
                float(row[col0]),
                float(row[col0 + 1]),
                float(row[col0 + 2]),
            ]
        parsed["velocities"] = arr
    elif name in ("charge", "charges", "initial_charges") and width == 1:
        parsed["charges"] = np.array(
            [float(row[col0]) for row in rows_tokens], dtype=np.float64
        )
    elif name in (
        "magmom",
        "magmoms",
        "initial_magmoms",
        "magnetic_moments",
    ) and width in (1, 3):
        if width == 1:
            parsed["magnetic_moments"] = np.array(
                [float(row[col0]) for row in rows_tokens], dtype=np.float64
            )
        else:
            arr = np.zeros((n_atoms, 3), dtype=np.float64)
            for idx, row in enumerate(rows_tokens):
                arr[idx] = [
                    float(row[col0]),
                    float(row[col0 + 1]),
                    float(row[col0 + 2]),
                ]
            parsed["magnetic_moments"] = arr
    elif name in ("occupancy", "occupancies") and width == 1:
        parsed["occupancies"] = np.array(
            [float(row[col0]) for row in rows_tokens], dtype=np.float64
        )
    elif name in ("site_id", "site_ids") and width == 1:
        parsed["site_ids"] = np.array(
            [int(row[col0]) for row in rows_tokens], dtype=np.int64
        )
    elif (
        name in ("move_mask", "selective_dynamics")
        and width == 3
        and dtype_code in ("L", "I")
    ):
        mask = np.zeros((n_atoms, 3), dtype=bool)
        for idx, row in enumerate(rows_tokens):
            mask[idx] = [
                _parse_extxyz_bool(row[col0], dtype_code),
                _parse_extxyz_bool(row[col0 + 1], dtype_code),
                _parse_extxyz_bool(row[col0 + 2], dtype_code),
            ]
        parsed["selective_dynamics"] = mask
    elif (
        name in ("label", "labels", "atom_label", "atom_labels")
        and width == 1
    ):
        parsed["atom_labels"] = [row[col0] for row in rows_tokens]


def _parse_single_frame(
    lines: list[str],
    start: int,
    source: str | pathlib.Path = "",
) -> tuple[structure.AtomsData, int]:
    """Parses one XYZ or extXYZ frame starting at ``lines[start]``."""
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines):
        raise exceptions.ParseError("Unexpected end of XYZ stream.")
    try:
        n_atoms = int(lines[start].strip().split()[0])
    except (ValueError, IndexError) as exc:
        raise exceptions.ParseError(
            f"Invalid XYZ atom count line at line {start + 1}: {lines[start]!r}"
        ) from exc
    if n_atoms < 0:
        raise exceptions.ParseError(f"Negative XYZ atom count: {n_atoms}")
    _limits.check_atom_count(n_atoms, source=source)
    if start + 1 + n_atoms >= len(lines):
        raise exceptions.ParseError(
            "Truncated XYZ frame before all atoms read."
        )
    comment = lines[start + 1].strip()
    meta = _parse_extxyz_comment(comment)
    cell: np.ndarray | None = None
    pbc = (False, False, False)
    if "Lattice" in meta or "lattice" in meta:
        lat_raw = str(meta.get("Lattice", meta.get("lattice", "")))
        try:
            nums = [float(x) for x in lat_raw.split()]
        except ValueError as exc:
            raise exceptions.ParseError(
                f"Invalid extXYZ Lattice floats: {lat_raw!r}"
            ) from exc
        if len(nums) != 9:
            raise exceptions.ParseError(
                f"extXYZ Lattice requires 9 floats, got {len(nums)}."
            )
        cell = np.array(nums, dtype=np.float64).reshape((3, 3))
        pbc = (True, True, True)
    if "pbc" in meta or "PBC" in meta:
        parsed_pbc = _parse_pbc_value(
            str(meta.get("pbc", meta.get("PBC", "")))
        )
        if parsed_pbc is not None:
            pbc = parsed_pbc

    raw_props = meta.get("Properties") or meta.get("properties")
    prop_specs = (
        _parse_properties_spec(str(raw_props))
        if raw_props is not None
        else list(_DEFAULT_PROPS)
    )
    arrays = _parse_atom_rows(lines, start + 2, n_atoms, prop_specs)
    energies = _parse_energies_from_header(meta, comment)

    atoms = fidelity.build_atoms_data(
        symbols=arrays["symbols"],
        positions=arrays["positions"],
        cell=cell,
        pbc=pbc,
        charges=arrays.get("charges"),
        velocities=arrays.get("velocities"),
        forces=arrays.get("forces"),
        energies=energies,
        atom_labels=arrays.get("atom_labels"),
        metadata=meta,
        occupancies=arrays.get("occupancies"),
        magnetic_moments=arrays.get("magnetic_moments"),
        site_ids=arrays.get("site_ids"),
        selective_dynamics=arrays.get("selective_dynamics"),
    )
    return atoms, start + 2 + n_atoms


def _resolve_xyz_times(
    frames: list[structure.AtomsData],
    time_unit: str | None,
) -> tuple[np.ndarray | None, str | None]:
    """Extracts extXYZ frame times and resolves explicit time unit metadata."""
    if time_unit is not None:
        units.convert_time(0.0, time_unit, "fs")
    if not all("time" in frame.metadata for frame in frames):
        return None, None
    try:
        raw_times = np.array(
            [float(frame.metadata["time"]) for frame in frames],
            dtype=np.float64,
        )
    except ValueError:
        return None, None

    if time_unit is not None:
        return units.convert_time(raw_times, time_unit, "fs"), "fs"

    resolved_times = raw_times
    resolved_unit = "unspecified"
    if all("time_unit" in frame.metadata for frame in frames):
        frame_units = [
            str(frame.metadata["time_unit"]).strip() for frame in frames
        ]
        if all(frame_units):
            if len({u.lower() for u in frame_units}) == 1:
                u_str = frame_units[0]
                try:
                    resolved_times = units.convert_time(raw_times, u_str, "fs")
                    resolved_unit = "fs"
                except exceptions.StructureError:
                    resolved_unit = u_str
            else:
                try:
                    resolved_times = np.array(
                        [
                            units.convert_time(float(val), u_s, "fs")
                            for val, u_s in zip(
                                raw_times, frame_units, strict=True
                            )
                        ],
                        dtype=np.float64,
                    )
                    resolved_unit = "fs"
                except exceptions.StructureError:
                    resolved_unit = "unspecified"
    return resolved_times, resolved_unit


def read_xyz_trajectory(
    path: str | pathlib.Path,
    *,
    time_unit: str | None = None,
) -> trajectory.Trajectory:
    """Reads all frames from an XYZ or extended XYZ file into ``Trajectory``.

    Args:
      path: Path to an ``.xyz`` or ``.extxyz`` trajectory file.
      time_unit: Optional unit of ``time=...`` comment metadata (e.g. ``"ps"``
        or ``"fs"``). When supplied (or when frames specify ``time_unit=...``
        with a recognized unit), ``times`` are converted to canonical ``"fs"``
        and ``metadata["time_unit"] = "fs"``. When ``time=...`` appears with
        no unit information, ``times`` are preserved as parsed and
        ``metadata["time_unit"]`` is set to ``"unspecified"``.

    Returns:
      Parsed ``Trajectory`` instance.
    """
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    frames: list[structure.AtomsData] = []
    cursor = 0
    while cursor < len(lines):
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            break
        _limits.check_frame_count(len(frames) + 1, source=p)
        frame, cursor = _parse_single_frame(lines, cursor, source=p)
        frames.append(frame)
    if not frames:
        raise exceptions.ParseError(f"No XYZ frames found in {p}.")
    times, resolved_unit = _resolve_xyz_times(frames, time_unit)
    temps: np.ndarray | None = None
    if all("temperature" in frame.metadata for frame in frames):
        try:
            temps = np.array(
                [float(frame.metadata["temperature"]) for frame in frames],
                dtype=np.float64,
            )
        except ValueError:
            temps = None
    meta: dict[str, Any] = {"source": str(p)}
    if resolved_unit is not None:
        meta["time_unit"] = resolved_unit
    return trajectory.Trajectory(
        frames=frames,
        times=times,
        temperatures=temps,
        metadata=meta,
    )


def read_xyz(path: str | pathlib.Path) -> structure.AtomsData:
    """Reads only the first structure frame from an XYZ/extXYZ file."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    cursor = 0
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        raise exceptions.ParseError(f"No XYZ frames found in {p}.")
    frame, _ = _parse_single_frame(lines, cursor, source=p)
    frame.metadata.setdefault("source", str(p))
    return frame


def _format_extxyz_str_token(raw: str) -> str:
    """Quotes an extXYZ string token when it contains spaces or quotes."""
    cleaned = raw.replace("\n", " ").strip()
    if not cleaned:
        return '""'
    if any(ch.isspace() for ch in cleaned) or '"' in cleaned or "'" in cleaned:
        escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return cleaned


def _build_extxyz_columns(
    atoms: structure.AtomsData,
) -> tuple[list[str], list[Callable[[int], str]]]:
    """Builds ``Properties`` spec tokens and per-row formatters for extXYZ."""
    prop_parts: list[str] = ["species:S:1", "pos:R:3"]
    formatters: list[Callable[[int], str]] = [
        lambda i: f"{atoms.symbols[i]:<4s}",
        lambda i: (
            f"{atoms.positions[i, 0]:16.10f} "
            f"{atoms.positions[i, 1]:16.10f} "
            f"{atoms.positions[i, 2]:16.10f}"
        ),
    ]
    if atoms.forces is not None:
        forces = atoms.forces
        prop_parts.append("forces:R:3")
        formatters.append(
            lambda i: (
                f"{forces[i, 0]:16.10f} "
                f"{forces[i, 1]:16.10f} "
                f"{forces[i, 2]:16.10f}"
            )
        )
    if atoms.velocities is not None:
        vel = atoms.velocities
        prop_parts.append("vel:R:3")
        formatters.append(
            lambda i: (
                f"{vel[i, 0]:16.10f} {vel[i, 1]:16.10f} {vel[i, 2]:16.10f}"
            )
        )
    if atoms.charges is not None:
        chg = atoms.charges
        prop_parts.append("charge:R:1")
        formatters.append(lambda i: f"{chg[i]:14.10f}")
    if atoms.magnetic_moments is not None:
        mag = atoms.magnetic_moments
        if mag.ndim == 1:
            prop_parts.append("magmom:R:1")
            formatters.append(lambda i: f"{mag[i]:14.10f}")
        else:
            prop_parts.append("magmom:R:3")
            formatters.append(
                lambda i: (
                    f"{mag[i, 0]:14.10f} "
                    f"{mag[i, 1]:14.10f} "
                    f"{mag[i, 2]:14.10f}"
                )
            )
    if atoms.occupancies is not None:
        occ = atoms.occupancies
        prop_parts.append("occupancy:R:1")
        formatters.append(lambda i: f"{occ[i]:12.8f}")
    sids = fidelity.get_site_ids(atoms)
    if sids is not None:
        prop_parts.append("site_id:I:1")
        formatters.append(lambda i: f"{int(sids[i]):d}")
    sel = fidelity.get_selective_dynamics(atoms)
    if sel is not None:
        prop_parts.append("move_mask:L:3")
        formatters.append(
            lambda i: (
                f"{'T' if sel[i, 0] else 'F'} "
                f"{'T' if sel[i, 1] else 'F'} "
                f"{'T' if sel[i, 2] else 'F'}"
            )
        )
    if atoms.atom_labels is not None:
        lbls = atoms.atom_labels
        prop_parts.append("label:S:1")
        formatters.append(lambda i: _format_extxyz_str_token(lbls[i]))
    return prop_parts, formatters


def write_xyz(
    atoms: structure.AtomsData,
    path: str | pathlib.Path,
    *,
    comment: str | None = None,
    extended: bool | None = None,
) -> pathlib.Path:
    """Writes an ``AtomsData`` structure in classic or extended XYZ format.

    Args:
      atoms: Structure to serialize.
      path: Destination ``.xyz`` or ``.extxyz`` path.
      comment: Optional comment text (used verbatim in classic XYZ or stored as
        ``info=...`` in extended XYZ).
      extended: Forces extended XYZ ``Properties=...`` output when True or
        classic 4-column XYZ when False. Defaults to True for ``.extxyz``
        paths or when ``atoms.cell is not None``.

    Returns:
      Resolved ``pathlib.Path`` written to disk.
    """
    p = pathlib.Path(path)
    use_extended = (
        bool(extended)
        if extended is not None
        else (p.suffix.lower() == ".extxyz" or atoms.cell is not None)
    )
    if not use_extended:
        hdr = (
            comment
            if comment is not None
            else str(atoms.metadata.get("comment", atoms.formula()))
        )
        clean_hdr = hdr.replace("\n", " ").strip()
        lines = [str(len(atoms)), clean_hdr]
        for sym, pos in zip(atoms.symbols, atoms.positions, strict=True):
            lines.append(
                f"{sym:<4s} {pos[0]:16.10f} {pos[1]:16.10f} {pos[2]:16.10f}"
            )
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    comment_parts: list[str] = []
    if atoms.cell is not None:
        flat = " ".join(f"{val:.12f}" for val in atoms.cell.ravel())
        comment_parts.append(f'Lattice="{flat}"')
    pbc_str = " ".join("T" if flag else "F" for flag in atoms.pbc)
    comment_parts.append(f'pbc="{pbc_str}"')
    if "total" in atoms.energies:
        comment_parts.append(f"energy={atoms.energies['total']:.12g}")
    for ekey, eval_num in atoms.energies.items():
        if ekey != "total" and re.fullmatch(r"\w+", ekey):
            comment_parts.append(f"energy_{ekey}={float(eval_num):.12g}")

    prop_parts, formatters = _build_extxyz_columns(atoms)
    comment_parts.append("Properties=" + ":".join(prop_parts))
    if comment is not None:
        safe_c = comment.replace("\n", " ").replace('"', "'").strip()
        if safe_c:
            comment_parts.append(f'info="{safe_c}"')

    lines = [str(len(atoms)), " ".join(comment_parts)]
    for idx in range(len(atoms)):
        lines.append(" ".join(fmt_fn(idx) for fmt_fn in formatters))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


registry.register_format(
    registry.FormatSpec(
        name="xyz",
        extensions=(".xyz", ".extxyz"),
        filenames=(),
        reader=read_xyz,
        writer=write_xyz,
        description="XYZ and extended XYZ molecular/periodic coordinates",
    )
)
