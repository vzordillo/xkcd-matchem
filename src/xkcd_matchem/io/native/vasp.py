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
"""Native VASP parsers (POSCAR, CONTCAR, XDATCAR, DOSCAR, EIGENVAL, CHGCAR)."""

from __future__ import annotations

import collections
from collections.abc import Sequence
import pathlib
import re
import warnings

import numpy as np

from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.io import fidelity
from xkcd_matchem.io import registry
from xkcd_matchem.io.native import _limits


_split_touching_floats = _limits.split_touching_floats


def _parse_poscar_header_with_selective(
    lines: list[str],
    source: str | pathlib.Path = "",
) -> tuple[str, np.ndarray, np.ndarray, list[str], bool, bool, int]:
    """Parses VASP 4/5 header lines including Selective dynamics flag."""
    if len(lines) < 8:
        raise exceptions.ParseError("VASP POSCAR header is too short.")
    comment = lines[0].strip()
    scale_tokens = [float(tok) for tok in lines[1].strip().split()]
    if not scale_tokens or any(abs(v) < 1e-12 for v in scale_tokens):
        raise exceptions.ParseError(
            "VASP POSCAR scaling factor cannot be zero."
        )
    raw_cell = np.array(
        [[float(x) for x in lines[k].split()[:3]] for k in range(2, 5)],
        dtype=np.float64,
    )
    raw_vol = abs(float(np.linalg.det(raw_cell)))
    if raw_vol < 1e-12:
        raise exceptions.ParseError(
            "VASP POSCAR lattice matrix has zero determinant."
        )
    if len(scale_tokens) >= 3:
        if any(v <= 0.0 for v in scale_tokens[:3]):
            raise exceptions.ParseError(
                "VASP 3-component scaling factors must all be positive."
            )
        scale_vec = np.asarray(scale_tokens[:3], dtype=np.float64)
        cell = raw_cell * scale_vec[None, :]
    else:
        scale_val = scale_tokens[0]
        factor = (
            (-scale_val / raw_vol) ** (1.0 / 3.0)
            if scale_val < 0.0
            else scale_val
        )
        scale_vec = np.array([factor, factor, factor], dtype=np.float64)
        cell = raw_cell * factor

    tokens5 = lines[5].split()
    if all(tok.lstrip("+-").isdigit() for tok in tokens5):
        counts = [int(tok) for tok in tokens5]
        species = comment.split()[: len(counts)]
        if len(species) != len(counts):
            raise exceptions.ParseError(
                "VASP 4 POSCAR lacks species symbols line; use VASP 5 format."
            )
        idx = 6
    else:
        species = tokens5
        counts = [int(tok) for tok in lines[6].split()]
        idx = 7

    if len(species) != len(counts) or any(c < 0 for c in counts):
        raise exceptions.ParseError("Mismatch or negative VASP atom counts.")
    _limits.check_atom_count(sum(counts), source=source)
    symbols: list[str] = []
    for sym, cnt in zip(species, counts, strict=True):
        symbols.extend([sym] * cnt)
    if not symbols:
        raise exceptions.ParseError("VASP POSCAR contains zero atoms.")

    if idx >= len(lines):
        raise exceptions.ParseError("Truncated VASP coordinate mode line.")
    has_selective = lines[idx].strip().lower().startswith("s")
    if has_selective:
        idx += 1
    if idx >= len(lines):
        raise exceptions.ParseError("Truncated VASP coordinate mode line.")
    mode = lines[idx].strip().lower()
    is_cartesian = mode.startswith(("c", "k"))
    return (
        comment,
        cell,
        scale_vec,
        symbols,
        is_cartesian,
        has_selective,
        idx + 1,
    )


def _parse_poscar_header(
    lines: list[str],
    source: str | pathlib.Path = "",
) -> tuple[str, np.ndarray, np.ndarray, list[str], bool, int]:
    """Parses the common VASP 4/5 header lines through coordinate mode."""
    comment, cell, scale_vec, symbols, is_cartesian, _, start_row = (
        _parse_poscar_header_with_selective(lines, source=source)
    )
    return comment, cell, scale_vec, symbols, is_cartesian, start_row


def _parse_selective_flag(token: str, source: pathlib.Path) -> bool:
    """Parses a VASP ``T`` or ``F`` Selective dynamics token."""
    norm = token.strip().upper()
    if norm in ("T", "TRUE", ".TRUE."):
        return True
    if norm in ("F", "FALSE", ".FALSE."):
        return False
    raise exceptions.ParseError(
        f"Invalid Selective dynamics flag {token!r} in {source}."
    )


def read_poscar(path: str | pathlib.Path) -> structure.AtomsData:
    """Reads a VASP 4/5 ``POSCAR`` or ``CONTCAR`` structure file."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    comment, cell, scale_vec, symbols, is_cart, has_selective, start_row = (
        _parse_poscar_header_with_selective(lines, source=p)
    )
    n_atoms = len(symbols)
    if start_row + n_atoms > len(lines):
        raise exceptions.ParseError(
            f"Truncated POSCAR coordinate block in {p}."
        )
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    sel_arr = (
        np.zeros((n_atoms, 3), dtype=bool) if has_selective else None
    )
    for k in range(n_atoms):
        parts = lines[start_row + k].split()
        if len(parts) < 3:
            raise exceptions.ParseError(
                f"Malformed POSCAR coordinate line {start_row + k + 1} in {p}."
            )
        coords[k] = [float(parts[0]), float(parts[1]), float(parts[2])]
        if sel_arr is not None:
            if len(parts) < 6:
                raise exceptions.ParseError(
                    f"Missing Selective dynamics T/F flags at line "
                    f"{start_row + k + 1} in {p}."
                )
            sel_arr[k] = [
                _parse_selective_flag(parts[3], p),
                _parse_selective_flag(parts[4], p),
                _parse_selective_flag(parts[5], p),
            ]
    positions = coords * scale_vec[None, :] if is_cart else coords @ cell
    return fidelity.build_atoms_data(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=(True, True, True),
        metadata={"comment": comment, "source": str(p)},
        selective_dynamics=sel_arr,
    )


def write_poscar(
    atoms: structure.AtomsData,
    path: str | pathlib.Path,
    *,
    allow_disorder: bool = False,
    warn_on_loss: bool = False,
) -> fidelity.ExportFidelityReport:
    """Writes ``AtomsData`` in VASP 5 Direct POSCAR format with fidelity report.

    Args:
      atoms: Crystal structure with a non-None unit cell.
      path: Destination ``POSCAR`` / ``.vasp`` file path.
      allow_disorder: Allows collapsing partial occupancies / co-occupied
        ``site_species`` to majority species when True.
      warn_on_loss: Emits ``ExportWarning`` when fields are dropped or sites
        are permuted by species grouping.

    Returns:
      ``ExportFidelityReport`` recording preserved/dropped fields and exact
      species-grouping ``site_permutation``.
    """
    if atoms.cell is None:
        raise exceptions.StructureError("Writing POSCAR requires a unit cell.")
    report = fidelity.assess_export_fidelity(
        atoms, "poscar", allow_disorder=allow_disorder
    )
    if warn_on_loss and report.warnings:
        warnings.warn(
            "; ".join(report.warnings),
            fidelity.ExportWarning,
            stacklevel=2,
        )

    p = pathlib.Path(path)
    grouped: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
    for idx, sym in enumerate(atoms.symbols):
        grouped.setdefault(sym, []).append(idx)
    species = list(grouped.keys())
    counts = [str(len(grouped[s])) for s in species]
    frac = (
        np.zeros((0, 3), dtype=np.float64)
        if len(atoms) == 0
        else atoms.fractional_positions()
    )
    sel = fidelity.get_selective_dynamics(atoms)
    lines = [
        str(atoms.metadata.get("comment", atoms.formula())),
        "1.0",
    ]
    for row in atoms.cell:
        lines.append(f"  {row[0]:18.12f} {row[1]:18.12f} {row[2]:18.12f}")
    lines.append("  " + "  ".join(species))
    lines.append("  " + "  ".join(counts))
    if sel is not None:
        lines.append("Selective dynamics")
    lines.append("Direct")
    for sym in species:
        for idx in grouped[sym]:
            f = frac[idx]
            flag_suffix = (
                f"  {'T' if sel[idx, 0] else 'F'}"
                f"  {'T' if sel[idx, 1] else 'F'}"
                f"  {'T' if sel[idx, 2] else 'F'}"
                if sel is not None
                else ""
            )
            lines.append(
                f"  {f[0]:18.12f} {f[1]:18.12f} {f[2]:18.12f}{flag_suffix}"
            )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _is_xdatcar_coord_header(line: str) -> tuple[bool, bool]:
    """Detects ``Direct`` or ``Cartesian``/``Kartesian`` XDATCAR frame lines."""
    low = line.strip().lower()
    if low.startswith("direct"):
        return True, False
    if low.startswith(("cartesian", "kartesian")):
        return True, True
    return False, False


def read_xdatcar(path: str | pathlib.Path) -> trajectory.Trajectory:
    """Reads a multi-configuration VASP ``XDATCAR`` MD/relaxation trajectory."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    comment, cell, scale_vec, symbols, _, cursor = _parse_poscar_header(
        lines, source=p
    )
    n_atoms = len(symbols)
    frames: list[structure.AtomsData] = []
    idx = cursor - 1
    while idx < len(lines):
        if not lines[idx].strip():
            idx += 1
            continue
        is_hdr, is_cart = _is_xdatcar_coord_header(lines[idx])
        if not is_hdr and idx + 7 < len(lines):
            sub_hdr, _ = _is_xdatcar_coord_header(lines[idx + 7])
            if sub_hdr:
                comment, cell, scale_vec, symbols, is_cart, rel_cur = (
                    _parse_poscar_header(lines[idx:], source=p)
                )
                n_atoms = len(symbols)
                idx += rel_cur - 1
                is_hdr = True
        if is_hdr:
            idx += 1
            if idx + n_atoms > len(lines):
                break
            _limits.check_frame_count(len(frames) + 1, source=p)
            coords = np.array(
                [
                    [float(x) for x in lines[idx + k].split()[:3]]
                    for k in range(n_atoms)
                ],
                dtype=np.float64,
            )
            frame = (
                structure.AtomsData(
                    symbols=symbols,
                    positions=coords * scale_vec[None, :],
                    cell=cell,
                    pbc=(True, True, True),
                    metadata={"comment": comment, "source": str(p)},
                )
                if is_cart
                else structure.AtomsData.from_fractional(
                    symbols=symbols,
                    frac_positions=coords,
                    cell=cell,
                    pbc=(True, True, True),
                    metadata={"comment": comment, "source": str(p)},
                )
            )
            frames.append(frame)
            idx += n_atoms
        else:
            idx += 1
    if not frames:
        raise exceptions.ParseError(f"No XDATCAR configurations found in {p}.")
    return trajectory.Trajectory(frames=frames, metadata={"source": str(p)})


def _sum_doscar_l_shells(orb_mat: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregates VASP l- or lm-decomposed PDOS columns into s/p/d/f shells."""
    n_c = int(orb_mat.shape[1])
    if n_c in (36, 64):
        orb_mat = orb_mat[:, 0::4]
        n_c = int(orb_mat.shape[1])
    if n_c == 1:
        return {"s": orb_mat[:, 0].copy()}
    if n_c == 2:
        return {"s": orb_mat[:, 0].copy(), "p": orb_mat[:, 1].copy()}
    if n_c == 3:
        return {
            "s": orb_mat[:, 0].copy(),
            "p": orb_mat[:, 1].copy(),
            "d": orb_mat[:, 2].copy(),
        }
    if n_c == 4:
        return {
            "s": orb_mat[:, 0].copy(),
            "p": orb_mat[:, 1].copy(),
            "d": orb_mat[:, 2].copy(),
            "f": orb_mat[:, 3].copy(),
        }
    if n_c == 9:
        return {
            "s": orb_mat[:, 0].copy(),
            "p": np.asarray(np.sum(orb_mat[:, 1:4], axis=1), dtype=np.float64),
            "d": np.asarray(np.sum(orb_mat[:, 4:9], axis=1), dtype=np.float64),
        }
    if n_c == 16:
        return {
            "s": orb_mat[:, 0].copy(),
            "p": np.asarray(np.sum(orb_mat[:, 1:4], axis=1), dtype=np.float64),
            "d": np.asarray(np.sum(orb_mat[:, 4:9], axis=1), dtype=np.float64),
            "f": np.asarray(
                np.sum(orb_mat[:, 9:16], axis=1), dtype=np.float64
            ),
        }
    raise exceptions.ParseError(
        f"Unsupported VASP DOSCAR PDOS orbital column count: {n_c}."
    )


def _is_doscar_block_header(
    line: str,
    emax: float,
    emin: float,
    nedos: int,
) -> bool:
    """Returns True if ``line`` matches a repeated per-ion DOSCAR header."""
    parts = _split_touching_floats(line).split()
    if len(parts) not in (4, 5):
        return False
    try:
        e_hi = float(parts[0])
        e_lo = float(parts[1])
        n_val = float(parts[2])
    except ValueError:
        return False
    return (
        abs(n_val - float(nedos)) <= 1e-6
        and abs(e_hi - emax) <= 1e-2
        and abs(e_lo - emin) <= 1e-2
    )


def _infer_companion_symbols(
    doscar_path: pathlib.Path,
    n_atoms: int,
) -> list[str] | None:
    """Attempts to read element symbols from a sibling POSCAR or CONTCAR."""
    if n_atoms <= 0 or not doscar_path.parent.is_dir():
        return None
    for name in ("POSCAR", "CONTCAR"):
        cand = doscar_path.parent / name
        if not cand.is_file():
            continue
        try:
            atoms = read_poscar(cand)
        except exceptions.MatchemError:
            continue
        if len(atoms.symbols) == n_atoms:
            return list(atoms.symbols)
    return None


def _read_one_doscar_ion_block(
    lines: list[str],
    cursor: int,
    ion_idx: int,
    header_spec: tuple[float, float, int, bool],
    energies: np.ndarray,
    source: pathlib.Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int] | None:
    """Reads and decomposes one atom's PDOS block from ``lines[cursor:]``."""
    emax, emin, nedos, is_spin = header_spec
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        if ion_idx == 0:
            return None
        raise exceptions.ParseError(
            f"Truncated VASP DOSCAR PDOS blocks in {source}."
        )
    if _is_doscar_block_header(lines[cursor], emax, emin, nedos):
        cursor += 1
    rows: list[list[float]] = []
    while cursor < len(lines) and len(rows) < nedos:
        raw_ln = lines[cursor]
        cursor += 1
        if raw_ln.strip():
            rows.append(
                [float(x) for x in _split_touching_floats(raw_ln).split()]
            )
    if len(rows) != nedos:
        raise exceptions.ParseError(
            f"Incomplete VASP DOSCAR PDOS block for site {ion_idx + 1} "
            f"in {source}."
        )
    blk = np.asarray(rows, dtype=np.float64)
    e_cand_cols = (7, 9, 19, 33) if is_spin else (4, 5, 10, 17, 37, 65)
    has_e = int(blk.shape[1]) in e_cand_cols and bool(
        np.allclose(blk[:, 0], energies, atol=5e-2, rtol=1e-3)
    )
    orb_mat = blk[:, 1:] if has_e else blk
    if is_spin:
        if orb_mat.shape[1] % 2 != 0:
            raise exceptions.ParseError(
                f"Expected even spin-polarized PDOS columns in {source}, "
                f"got {orb_mat.shape[1]}."
            )
        return (
            _sum_doscar_l_shells(orb_mat[:, 0::2]),
            _sum_doscar_l_shells(orb_mat[:, 1::2]),
            cursor,
        )
    return _sum_doscar_l_shells(orb_mat), {}, cursor


def _parse_doscar_pdos_blocks(
    lines: list[str],
    cursor: int,
    header_spec: tuple[float, float, int, int, bool],
    energies: np.ndarray,
    symbols: Sequence[str] | None,
    source: pathlib.Path,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Parses optional site- and orbital-projected VASP DOSCAR blocks."""
    emax, emin, nedos, n_atoms, is_spin = header_spec
    if n_atoms <= 0:
        return {}, {}
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        return {}, {}

    _limits.check_atom_count(n_atoms, source=source)
    _limits.check_grid_voxels(nedos * (1 + n_atoms), source=source)
    pdos: dict[str, np.ndarray] = {}
    spin_dn_pdos: dict[str, np.ndarray] = {}
    site_pdos: dict[int, dict[str, np.ndarray]] = {}
    elem_pdos: dict[str, dict[str, np.ndarray]] = {}

    for ion_idx in range(n_atoms):
        parsed = _read_one_doscar_ion_block(
            lines,
            cursor,
            ion_idx,
            (emax, emin, nedos, is_spin),
            energies,
            source,
        )
        if parsed is None:
            return {}, {}
        up_map, dn_map, cursor = parsed
        site_pdos[ion_idx + 1] = up_map
        site_tot = np.zeros_like(energies, dtype=np.float64)
        for orb_k, vals in up_map.items():
            pdos[orb_k] = (
                pdos.get(orb_k, np.zeros_like(energies, dtype=np.float64))
                + vals
            )
            site_tot = site_tot + vals
        pdos[f"site_{ion_idx + 1}"] = site_tot

        for orb_k, vals in dn_map.items():
            dn_key = f"{orb_k}_down"
            pdos[dn_key] = (
                pdos.get(dn_key, np.zeros_like(energies, dtype=np.float64))
                + vals
            )
            spin_dn_pdos[orb_k] = (
                spin_dn_pdos.get(
                    orb_k, np.zeros_like(energies, dtype=np.float64)
                )
                + vals
            )
        if dn_map:
            spin_dn_pdos[f"site_{ion_idx + 1}"] = np.asarray(
                sum(dn_map.values()), dtype=np.float64
            )

        if symbols is not None and ion_idx < len(symbols):
            sym = str(symbols[ion_idx])
            pdos[sym] = (
                pdos.get(sym, np.zeros_like(energies, dtype=np.float64))
                + site_tot
            )
            el_bucket = elem_pdos.setdefault(sym, {})
            for orb_k, vals in up_map.items():
                el_bucket[orb_k] = (
                    el_bucket.get(
                        orb_k, np.zeros_like(energies, dtype=np.float64)
                    )
                    + vals
                )

    extra_meta: dict[str, object] = {"site_pdos": site_pdos}
    if elem_pdos:
        extra_meta["element_pdos"] = elem_pdos
    if spin_dn_pdos:
        extra_meta["spin_down_projected_dos"] = spin_dn_pdos
    return pdos, extra_meta


def read_doscar(
    path: str | pathlib.Path,
    *,
    symbols: Sequence[str] | None = None,
) -> electronic.DensityOfStates:
    """Reads total and site/orbital-projected DOS from a VASP ``DOSCAR`` file.

    Parses the total DOS block (non-spin-polarized 3-column or spin-polarized
    5-column ``ISPIN = 2``) and, when ``LORBIT >= 10`` atom-projected blocks
    follow, automatically populates ``DensityOfStates.projected_dos`` across
    ``l``-decomposed (``s, p, d[, f]``, 3/4 or 6/8 orbital columns) and
    ``lm``-resolved (``s..d_{x^2-y^2}[..f]``, 9/16 or 18/32 orbital columns)
    layouts with orbital-summed (``"s"``, ``"p"``, ``"d"``, ``"f"``), per-site
    (``"site_1"``, ...), and per-element channels.

    Args:
      path: Path to VASP ``DOSCAR``.
      symbols: Optional sequence of atomic symbols of length ``n_atoms`` for
        element-projected channels (inferred from a sibling ``POSCAR`` or
        ``CONTCAR`` when omitted and matching ``n_atoms``).

    Returns:
      Populated ``DensityOfStates`` instance with ``projected_dos`` and
      per-site/element breakdown metadata.

    Raises:
      ParseError: If ``DOSCAR`` is truncated, malformed, or exceeds resource
        ceilings in ``_limits``.
    """
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise exceptions.ParseError(f"Truncated VASP DOSCAR file: {p}")
    top_tokens = lines[0].split()
    n_atoms = (
        int(top_tokens[0])
        if top_tokens and top_tokens[0].lstrip("+-").isdigit()
        else 0
    )
    if n_atoms > 0:
        _limits.check_atom_count(n_atoms, source=p)
    hdr = _split_touching_floats(lines[5]).split()
    emax = float(hdr[0])
    emin = float(hdr[1])
    nedos = int(hdr[2])
    _limits.check_grid_voxels(nedos, source=p)
    fermi = float(hdr[3])

    data_rows: list[list[float]] = []
    cursor = 6
    while cursor < len(lines) and len(data_rows) < nedos:
        line = lines[cursor]
        cursor += 1
        if line.strip():
            data_rows.append(
                [float(x) for x in _split_touching_floats(line).split()]
            )
    if not data_rows:
        raise exceptions.ParseError(f"No DOS rows found in VASP DOSCAR: {p}")
    arr = np.array(data_rows, dtype=np.float64)
    is_spin = bool(arr.shape[1] >= 5)
    energies = arr[:, 0]
    resolved_syms = (
        list(symbols)
        if symbols is not None
        else _infer_companion_symbols(p, n_atoms)
    )
    pdos, extra_meta = _parse_doscar_pdos_blocks(
        lines,
        cursor,
        (emax, emin, nedos, n_atoms, is_spin),
        energies,
        resolved_syms,
        p,
    )
    meta: dict[str, object] = {"source": str(p), **extra_meta}
    if is_spin:
        return electronic.DensityOfStates(
            energies=energies,
            total_dos=arr[:, 1],
            projected_dos=pdos,
            spin_down_dos=arr[:, 2],
            fermi_energy=fermi,
            metadata=meta,
        )
    return electronic.DensityOfStates(
        energies=energies,
        total_dos=arr[:, 1],
        projected_dos=pdos,
        fermi_energy=fermi,
        metadata=meta,
    )


def read_eigenval(
    path: str | pathlib.Path,
    cell: np.ndarray | None = None,
) -> electronic.BandStructure:
    """Reads band eigenvalues from a VASP ``EIGENVAL`` file.

    Args:
      path: Path to ``EIGENVAL``.
      cell: Optional ``(3, 3)`` real-space lattice matrix in Angstrom used to
        convert fractional k-points into physical reciprocal-space distances
        ``B = 2 * pi * inv(A).T``.

    Returns:
      Parsed ``BandStructure`` with explicit ``k_coordinate_mode`` metadata.
    """
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    if len(lines) < 8:
        raise exceptions.ParseError(f"Truncated VASP EIGENVAL file: {p}")
    n_spin = int(lines[0].split()[3])
    hdr = lines[5].split()
    n_k = int(hdr[1])
    n_bands = int(hdr[2])
    if n_spin <= 0 or n_k < 0 or n_bands < 0:
        raise exceptions.ParseError(
            f"Invalid VASP EIGENVAL dimensions in {p}."
        )
    _limits.check_grid_voxels(n_spin * n_k * n_bands, source=p)
    cursor = 6
    k_coords = np.zeros((n_k, 3), dtype=np.float64)
    eig = np.zeros((n_spin, n_k, n_bands), dtype=np.float64)
    occ = np.zeros((n_spin, n_k, n_bands), dtype=np.float64)
    has_occ = True
    for ik in range(n_k):
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            raise exceptions.ParseError(f"Truncated EIGENVAL k-points in {p}.")
        k_coords[ik] = [float(x) for x in lines[cursor].split()[:3]]
        cursor += 1
        for ib in range(n_bands):
            if cursor >= len(lines):
                raise exceptions.ParseError(f"Truncated EIGENVAL bands in {p}.")
            vals = [float(x) for x in lines[cursor].split()]
            eig[0, ik, ib] = vals[1]
            if n_spin == 2 and len(vals) >= 3:
                eig[1, ik, ib] = vals[2]
            if n_spin == 1 and len(vals) >= 3:
                occ[0, ik, ib] = vals[2]
            elif n_spin == 2 and len(vals) >= 5:
                occ[0, ik, ib] = vals[3]
                occ[1, ik, ib] = vals[4]
            else:
                has_occ = False
            cursor += 1
    diffs: np.ndarray = np.diff(k_coords, axis=0)
    if cell is not None:
        b_mat = (
            2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
        )
        diffs = diffs @ b_mat
        k_mode = "reciprocal_angstrom_inv"
    else:
        k_mode = "fractional"
    k_dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    return electronic.BandStructure(
        k_distances=k_dist,
        eigenvalues=eig,
        occupations=occ if has_occ else None,
        metadata={"source": str(p), "k_coordinate_mode": k_mode},
    )


def read_chgcar(path: str | pathlib.Path) -> electronic.VolumetricGrid:
    """Reads a VASP ``CHGCAR``, ``AECCAR*``, or ``LOCPOT`` 3D grid file."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    comment, cell, scale_vec, symbols, is_cart, start_row = (
        _parse_poscar_header(lines, source=p)
    )
    n_atoms = len(symbols)
    if start_row + n_atoms > len(lines):
        raise exceptions.ParseError(f"Truncated VASP structure block in {p}.")
    coords = np.array(
        [
            [float(x) for x in lines[start_row + k].split()[:3]]
            for k in range(n_atoms)
        ],
        dtype=np.float64,
    )
    atoms = (
        structure.AtomsData(
            symbols=symbols,
            positions=coords * scale_vec[None, :],
            cell=cell,
            pbc=(True, True, True),
        )
        if is_cart
        else structure.AtomsData.from_fractional(
            symbols=symbols, frac_positions=coords, cell=cell
        )
    )
    cursor = start_row + n_atoms
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        raise exceptions.ParseError(f"Missing FFT grid dimensions in {p}.")
    dims = [int(x) for x in lines[cursor].split()[:3]]
    if len(dims) < 3 or any(d <= 0 for d in dims):
        raise exceptions.ParseError(
            f"Invalid VASP FFT grid dimensions {dims!r} in {p}."
        )
    nx, ny, nz = dims[0], dims[1], dims[2]
    n_vals = nx * ny * nz
    _limits.check_grid_voxels(n_vals, source=p)
    vals = np.fromstring(
        " ".join(lines[cursor + 1 :]), sep=" ", dtype=np.float64, count=n_vals
    )
    if vals.size < n_vals:
        raise exceptions.ParseError(f"Incomplete VASP grid data in {p}.")
    data: np.ndarray = vals.reshape((nx, ny, nz), order="F")
    upper_name = p.name.upper()
    is_potential = "LOCPOT" in upper_name or p.suffix.lower() == ".locpot"
    if not is_potential:
        vol = atoms.volume()
        if vol <= 1e-12:
            raise exceptions.ParseError(f"Singular cell volume in {p}.")
        data = data / vol
    voxel = np.vstack([cell[0] / nx, cell[1] / ny, cell[2] / nz])
    return electronic.VolumetricGrid(
        origin=np.zeros(3, dtype=np.float64),
        voxel_vectors=voxel,
        data=data,
        atoms=atoms,
        units="eV" if is_potential else "e/A^3",
        metadata={"comment": comment, "source": str(p)},
    )


def _orbital_group_map(headers: list[str]) -> dict[str, list[int]]:
    """Groups PROCAR orbital column headers into s, p, d, f, and tot indices."""
    groups: dict[str, list[int]] = {
        "s": [],
        "p": [],
        "d": [],
        "f": [],
        "tot": [],
    }
    for idx, col in enumerate(headers):
        key = col.strip().lower()
        if key == "ion":
            continue
        if key == "tot":
            groups["tot"].append(idx)
        elif key == "s":
            groups["s"].append(idx)
        elif key.startswith("p"):
            groups["p"].append(idx)
        elif key.startswith("d") or key == "x2-y2":
            groups["d"].append(idx)
        elif key.startswith("f"):
            groups["f"].append(idx)
    return {k: v for k, v in groups.items() if v}


def _parse_procar_band(
    lines: list[str],
    cursor: int,
    n_ions: int,
) -> tuple[float, float, dict[str, float], int]:
    """Parses one PROCAR band block -> ``(energy, occ, weights, next_idx)``."""
    band_hdr = lines[cursor]
    m_en = re.search(r"energy\s+([-+]?\d*\.?\d+)", band_hdr)
    m_occ = re.search(r"occ\.\s+([-+]?\d*\.?\d+)", band_hdr)
    energy = float(m_en.group(1)) if m_en else 0.0
    occ = float(m_occ.group(1)) if m_occ else 0.0
    cursor += 1
    while cursor < len(lines) and not lines[cursor].strip().startswith("ion"):
        cursor += 1
    if cursor >= len(lines):
        return energy, occ, {}, cursor
    col_hdrs = lines[cursor].split()
    orb_groups = _orbital_group_map(col_hdrs)
    cursor += 1

    tot_vals: list[float] | None = None
    ion_sum = np.zeros(len(col_hdrs), dtype=np.float64)
    seen_ions = 0
    while cursor < len(lines):
        row = lines[cursor].strip()
        if not row:
            cursor += 1
            if tot_vals is not None or seen_ions >= n_ions:
                break
            continue
        if row.startswith(("band ", "k-point ", "# of k-points:")):
            break
        parts = row.split()
        if parts[0].lower() == "tot":
            tot_vals = [float(x) for x in parts[1:]]
            cursor += 1
            break
        if parts[0].isdigit() and len(parts) >= len(col_hdrs):
            ion_sum[1 : len(col_hdrs)] += [
                float(x) for x in parts[1 : len(col_hdrs)]
            ]
            seen_ions += 1
        cursor += 1

    weights: dict[str, float] = {}
    vec = (
        np.array([0.0, *tot_vals], dtype=np.float64)
        if tot_vals is not None
        else ion_sum
    )
    for orb_name, cols in orb_groups.items():
        valid_cols = [c for c in cols if c < len(vec)]
        weights[orb_name] = float(np.sum(vec[valid_cols]))
    return energy, occ, weights, cursor


def _parse_procar_spin_block(
    lines: list[str],
    idx: int,
    source: pathlib.Path,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], int
]:
    """Parses one spin block from a VASP ``PROCAR`` file."""
    header = lines[idx]
    m_k = re.search(r"k-points:\s*(\d+)", header)
    m_b = re.search(r"bands:\s*(\d+)", header)
    m_i = re.search(r"ions:\s*(\d+)", header)
    if not (m_k and m_b and m_i):
        raise exceptions.ParseError(f"Malformed PROCAR header in {source}.")
    n_k, n_b, n_i = int(m_k.group(1)), int(m_b.group(1)), int(m_i.group(1))
    _limits.check_atom_count(n_i, source=source)
    _limits.check_grid_voxels(n_k * n_b, source=source)
    k_coords = np.zeros((n_k, 3), dtype=np.float64)
    eig = np.zeros((n_k, n_b), dtype=np.float64)
    occ = np.zeros((n_k, n_b), dtype=np.float64)
    proj: dict[str, np.ndarray] = {}
    idx += 1
    for ik in range(n_k):
        while idx < len(lines) and "k-point" not in lines[idx]:
            idx += 1
        if idx >= len(lines):
            raise exceptions.ParseError(
                f"Truncated PROCAR k-points in {source}."
            )
        k_rhs = _split_touching_floats(lines[idx].split(":", 1)[1])
        k_coords[ik] = [float(x) for x in k_rhs.split()[:3]]
        idx += 1
        for ib in range(n_b):
            while idx < len(lines) and not lines[idx].strip().startswith(
                "band "
            ):
                idx += 1
            en, oc, w_map, idx = _parse_procar_band(lines, idx, n_i)
            eig[ik, ib] = en
            occ[ik, ib] = oc
            for orb_key, val in w_map.items():
                if orb_key not in proj:
                    proj[orb_key] = np.zeros((n_k, n_b), dtype=np.float64)
                proj[orb_key][ik, ib] = val
    return k_coords, eig, occ, proj, idx


def read_procar(
    path: str | pathlib.Path,
    cell: np.ndarray | None = None,
) -> electronic.BandStructure:
    """Reads orbital-projected bands from a VASP ``PROCAR`` file."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    spin_blocks: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]
    ] = []
    idx = 0
    while idx < len(lines):
        if "# of k-points:" not in lines[idx]:
            idx += 1
            continue
        k_c, eig_b, occ_b, proj_b, idx = _parse_procar_spin_block(
            lines, idx, p
        )
        spin_blocks.append((k_c, eig_b, occ_b, proj_b))

    if not spin_blocks:
        raise exceptions.ParseError(f"No PROCAR data blocks found in {p}.")
    k_coords = spin_blocks[0][0]
    diffs: np.ndarray = np.diff(k_coords, axis=0)
    if cell is not None:
        b_mat = (
            2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
        )
        diffs = diffs @ b_mat
    k_dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    eig_3d = np.stack([blk[1] for blk in spin_blocks], axis=0)
    occ_3d = np.stack([blk[2] for blk in spin_blocks], axis=0)
    proj_3d = {
        key: np.stack([blk[3][key] for blk in spin_blocks], axis=0)
        for key in spin_blocks[0][3]
    }
    return electronic.BandStructure(
        k_distances=k_dist,
        eigenvalues=eig_3d,
        occupations=occ_3d,
        projections=proj_3d,
        metadata={"source": str(p)},
    )


registry.register_format(
    registry.FormatSpec(
        name="vasp",
        extensions=(".poscar", ".contcar", ".vasp"),
        filenames=("POSCAR", "CONTCAR"),
        reader=read_poscar,
        writer=write_poscar,
        description="VASP 4/5 crystal POSCAR/CONTCAR structure",
    )
)
registry.register_format(
    registry.FormatSpec(
        name="xdatcar",
        extensions=(".xdatcar",),
        filenames=("XDATCAR",),
        reader=read_xdatcar,
        description="VASP XDATCAR multi-frame trajectory",
    )
)
registry.register_format(
    registry.FormatSpec(
        name="doscar",
        extensions=(".doscar",),
        filenames=("DOSCAR",),
        reader=read_doscar,
        description="VASP DOSCAR density of states",
    )
)
registry.register_format(
    registry.FormatSpec(
        name="eigenval",
        extensions=(".eigenval",),
        filenames=("EIGENVAL",),
        reader=read_eigenval,
        description="VASP EIGENVAL electronic band eigenvalues",
    )
)
registry.register_format(
    registry.FormatSpec(
        name="procar",
        extensions=(".procar",),
        filenames=("PROCAR",),
        reader=read_procar,
        description="VASP PROCAR orbital-projected fatband weights",
    )
)
registry.register_format(
    registry.FormatSpec(
        name="chgcar",
        extensions=(".chgcar", ".locpot"),
        filenames=("CHGCAR", "LOCPOT", "AECCAR0", "AECCAR2"),
        reader=read_chgcar,
        description="VASP volumetric CHGCAR or LOCPOT grid",
    )
)
