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
"""Native parser and writer for Crystallographic Information Files (CIF)."""

from __future__ import annotations

import math
import pathlib
import re
import warnings

import numpy as np

from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import structure
from xkcd_matchem.data import elements
from xkcd_matchem.data import spacegroups
from xkcd_matchem.io import fidelity
from xkcd_matchem.io import registry
from xkcd_matchem.io.native import _limits


_PBC_3D = (True, True, True)
_SPECIES_KEY_PRECISION = 6


def _strip_uncertainty(token: str) -> float:
    """Parses a CIF float stripping trailing uncertainty parentheses."""
    cleaned = re.sub(r"\([^)]*\)", "", token.strip())
    return float(cleaned)


def _clean_element_symbol(raw: str) -> str:
    """Normalizes CIF element labels such as ``'Fe3+'`` or ``'Si1'``."""
    stripped = re.sub(r"[^A-Za-z]", "", raw.strip())
    if len(stripped) >= 2:
        cand2 = stripped[:2].capitalize()
        if cand2 in elements.ELEMENTS_BY_SYMBOL:
            return cand2
    if stripped:
        cand1 = stripped[0].upper()
        if cand1 in elements.ELEMENTS_BY_SYMBOL:
            return cand1
    raise exceptions.ParseError(f"Unrecognized CIF element symbol: {raw!r}")


def _tokenize_cif(text: str) -> list[str]:
    """Tokenizes CIF syntax with comments, quotes, and multiline blocks."""
    tokens: list[str] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith(";"):
            block = [line[1:]]
            idx += 1
            while idx < len(lines) and not lines[idx].startswith(";"):
                block.append(lines[idx])
                idx += 1
            tokens.append("\n".join(block).strip())
            idx += 1
            continue
        pos = 0
        n_len = len(line)
        while pos < n_len:
            ch = line[pos]
            if ch.isspace():
                pos += 1
            elif ch == "#":
                break
            elif ch in ("'", '"'):
                quote = ch
                pos += 1
                start = pos
                while pos < n_len and not (
                    line[pos] == quote
                    and (pos + 1 == n_len or line[pos + 1].isspace())
                ):
                    pos += 1
                tokens.append(line[start:pos])
                pos += 1
            else:
                start = pos
                while pos < n_len and not line[pos].isspace():
                    pos += 1
                tokens.append(line[start:pos])
        idx += 1
    return tokens


def _split_cif_data_blocks(
    tokens: list[str],
) -> list[tuple[str, list[str]]]:
    """Partitions CIF tokens into named ``data_<name>`` blocks."""
    blocks: list[tuple[str, list[str]]] = []
    cur_name = ""
    cur_tokens: list[str] = []
    for tok in tokens:
        if tok.lower().startswith("data_"):
            if cur_tokens:
                blocks.append((cur_name, cur_tokens))
            cur_name = tok[5:]
            cur_tokens = []
        else:
            cur_tokens.append(tok)
    if cur_tokens or not blocks:
        blocks.append((cur_name, cur_tokens))
    return blocks


def _parse_cif_symops(symops: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parses CIF affine symmetry strings into rotation/translation pairs."""
    parsed_ops: list[tuple[np.ndarray, np.ndarray]] = []
    for op_str in symops:
        parsed = spacegroups.parse_symop_string(op_str)
        if parsed is not None:
            parsed_ops.append(parsed)
    return parsed_ops


def _species_map_key(
    sp_map: dict[str, float],
) -> tuple[tuple[str, float], ...]:
    """Creates a canonical hashable key for a site species occupancy map."""
    return tuple(
        sorted(
            (sym, round(float(weight), _SPECIES_KEY_PRECISION))
            for sym, weight in sp_map.items()
        )
    )


def _majority_species(sp_map: dict[str, float]) -> str:
    """Returns the majority element symbol with deterministic tie-breaking."""
    return max(sp_map.items(), key=lambda kv: kv[1])[0]


def _mic_distances_sq(
    cand_frac: np.ndarray,
    existing_frac: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    """Computes exact nonorthogonal LLL MIC squared Cartesian distances."""
    raw_cart = (cand_frac[None, :] - existing_frac) @ cell
    mic_cart = geometry.minimum_image_vector(raw_cart, cell, _PBC_3D)
    return np.asarray(
        np.einsum("ij,ij->i", mic_cart, mic_cart), dtype=np.float64
    )


def _normalize_input_species_maps(
    site_symbols: list[str],
    site_occs: list[float] | None,
    species_maps: list[dict[str, float]] | None,
    source: str | pathlib.Path,
) -> list[dict[str, float]]:
    """Validates raw occupancies and builds per-row species occupancy maps."""
    if species_maps is not None:
        return [dict(sp) for sp in species_maps]
    eff_occs = (
        site_occs if site_occs is not None else [1.0] * len(site_symbols)
    )
    in_maps: list[dict[str, float]] = []
    for sym, raw_occ in zip(site_symbols, eff_occs, strict=True):
        if raw_occ < -1e-6 or raw_occ > 1.0 + 1e-3:
            raise exceptions.ParseError(
                f"Invalid CIF site occupancy {raw_occ} in {source}."
            )
        in_maps.append({sym: max(0.0, float(raw_occ))})
    return in_maps


def _accumulate_species_on_site(
    merged: dict[str, float],
    sp_map: dict[str, float],
    prev_sym: str,
    prev_lbl: str,
    new_sym: str,
    new_lbl: str,
    source: str | pathlib.Path,
) -> tuple[str, str, float]:
    """Merges ``sp_map`` into ``merged`` and validates ``<= 1.0`` total occ."""
    for el, weight in sp_map.items():
        if weight > 0.0:
            merged[el] = merged.get(el, 0.0) + float(weight)
    tot = sum(merged.values())
    if tot > 1.0 + 1e-3:
        raise exceptions.ParseError(
            f"Total site occupancy {tot:.4f} exceeds 1.0 in {source}."
        )
    if tot > 1.0:
        scale = 1.0 / tot
        for el in list(merged):
            merged[el] *= scale
        tot = 1.0
    maj_sym = _majority_species(merged) if merged else prev_sym
    out_lbl = new_lbl if (maj_sym != prev_sym and maj_sym == new_sym) else (
        prev_lbl
    )
    return maj_sym, out_lbl, tot


def _merge_cooccupied_sites(
    frac_sites: np.ndarray,
    site_symbols: list[str],
    site_labels: list[str],
    site_occs: list[float] | None,
    cell: np.ndarray,
    *,
    species_maps: list[dict[str, float]] | None = None,
    source: str | pathlib.Path = "",
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    list[float],
    list[dict[str, float]],
]:
    """Merges co-occupied sites within ``d_cart < 1e-2`` A onto single sites."""
    in_maps = _normalize_input_species_maps(
        site_symbols, site_occs, species_maps, source
    )
    out_fracs: list[np.ndarray] = []
    out_syms: list[str] = []
    out_labels: list[str] = []
    out_occs: list[float] = []
    out_species: list[dict[str, float]] = []

    for pos, sym, lbl, sp_map in zip(
        frac_sites, site_symbols, site_labels, in_maps, strict=True
    ):
        match_idx = -1
        if out_fracs:
            dists_sq = _mic_distances_sq(pos, np.vstack(out_fracs), cell)
            min_idx = int(np.argmin(dists_sq))
            if float(dists_sq[min_idx]) < 1e-4:
                match_idx = min_idx

        if match_idx >= 0:
            maj_sym, maj_lbl, tot = _accumulate_species_on_site(
                out_species[match_idx],
                sp_map,
                out_syms[match_idx],
                out_labels[match_idx],
                sym,
                lbl,
                source,
            )
            out_syms[match_idx] = maj_sym
            out_labels[match_idx] = maj_lbl
            out_occs[match_idx] = tot
        else:
            tot = sum(sp_map.values())
            if tot > 1.0 + 1e-3:
                raise exceptions.ParseError(
                    f"Total site occupancy {tot:.4f} exceeds 1.0 in {source}."
                )
            clean_sp = {
                el: (val / tot if tot > 1.0 else float(val))
                for el, val in sp_map.items()
                if val > 0.0
            } or {sym: 0.0}
            out_fracs.append(np.asarray(pos, dtype=np.float64))
            out_syms.append(_majority_species(clean_sp))
            out_labels.append(lbl)
            out_occs.append(min(tot, 1.0))
            out_species.append(clean_sp)

    return (
        np.vstack(out_fracs),
        out_syms,
        out_labels,
        out_occs,
        out_species,
    )


def _apply_symops(
    frac_sites: np.ndarray,
    site_symbols: list[str],
    site_labels: list[str],
    parsed_ops: list[tuple[np.ndarray, np.ndarray]],
    cell: np.ndarray,
    site_occupancies: list[float] | None = None,
    site_species: list[dict[str, float]] | None = None,
    source: str | pathlib.Path = "",
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    list[float] | None,
    list[dict[str, float]] | None,
]:
    """Expands asymmetric unit sites using CIF symmetry operations."""
    if not parsed_ops:
        return (
            frac_sites,
            site_symbols,
            site_labels,
            site_occupancies,
            site_species,
        )

    atom_limit = _limits.max_atoms()
    occs_in = (
        site_occupancies
        if site_occupancies is not None
        else [1.0] * len(site_symbols)
    )
    sp_in = (
        site_species
        if site_species is not None
        else [
            {sym: occ}
            for sym, occ in zip(site_symbols, occs_in, strict=True)
        ]
    )
    expanded_frac: list[np.ndarray] = []
    expanded_syms: list[str] = []
    expanded_lbls: list[str] = []
    expanded_occs: list[float] = []
    expanded_sp: list[dict[str, float]] = []
    by_key_frac: dict[tuple[tuple[str, float], ...], list[np.ndarray]] = {}

    def _is_duplicate(
        cand: np.ndarray,
        sp_key: tuple[tuple[str, float], ...],
    ) -> bool:
        bucket = by_key_frac.get(sp_key)
        if not bucket:
            return False
        dists_sq = _mic_distances_sq(cand, np.vstack(bucket), cell)
        return bool(np.any(dists_sq < 1e-4))

    for pos, sym, lbl, occ, sp_map in zip(
        frac_sites, site_symbols, site_labels, occs_in, sp_in, strict=True
    ):
        sp_key = _species_map_key(sp_map)
        wrapped = np.mod(pos, 1.0)
        wrapped = np.where(
            np.isclose(wrapped, 1.0, rtol=0.0, atol=1e-5), 0.0, wrapped
        )
        if not _is_duplicate(wrapped, sp_key):
            if len(expanded_frac) >= atom_limit:
                _limits.check_atom_count(len(expanded_frac) + 1, source=source)
            expanded_frac.append(wrapped)
            by_key_frac.setdefault(sp_key, []).append(wrapped)
            expanded_syms.append(sym)
            expanded_lbls.append(lbl)
            expanded_occs.append(occ)
            expanded_sp.append(dict(sp_map))

    for pos, sym, lbl, occ, sp_map in zip(
        frac_sites, site_symbols, site_labels, occs_in, sp_in, strict=True
    ):
        sp_key = _species_map_key(sp_map)
        for rot, trans in parsed_ops:
            cand = np.mod(rot @ pos + trans, 1.0)
            cand = np.where(
                np.isclose(cand, 1.0, rtol=0.0, atol=1e-5), 0.0, cand
            )
            if not _is_duplicate(cand, sp_key):
                if len(expanded_frac) >= atom_limit:
                    _limits.check_atom_count(
                        len(expanded_frac) + 1, source=source
                    )
                expanded_frac.append(cand)
                by_key_frac.setdefault(sp_key, []).append(cand)
                expanded_syms.append(sym)
                expanded_lbls.append(lbl)
                expanded_occs.append(occ)
                expanded_sp.append(dict(sp_map))

    return (
        np.vstack(expanded_frac),
        expanded_syms,
        expanded_lbls,
        expanded_occs if site_occupancies is not None else None,
        expanded_sp if site_species is not None else None,
    )


def _min_new_site_distance(
    expanded_frac: np.ndarray,
    n_input: int,
    cell: np.ndarray,
) -> float:
    """Returns min periodic Cartesian distance involving generated sites."""
    n_tot = len(expanded_frac)
    if n_tot <= 1 or n_tot <= n_input:
        return float("inf")
    new_frac = expanded_frac[n_input:]
    raw_cart = (
        new_frac[:, None, :] - expanded_frac[None, :, :]
    ).reshape(-1, 3) @ cell
    cart_df = geometry.minimum_image_vector(raw_cart, cell, _PBC_3D)
    dists = np.linalg.norm(cart_df, axis=1).reshape(len(new_frac), n_tot)
    for k in range(len(new_frac)):
        dists[k, n_input + k] = float("inf")
    return float(np.min(dists))


def _expand_sites_with_table(
    frac_arr: np.ndarray,
    syms: list[str],
    labels: list[str],
    occs: list[float] | None,
    species_maps: list[dict[str, float]] | None,
    scalars: dict[str, str],
    cell: np.ndarray,
    source: pathlib.Path,
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    list[float] | None,
    list[dict[str, float]] | None,
]:
    """Expands CIF sites via implicit space-group lookup and origin checks."""
    sg_name = (
        scalars.get("_space_group_name_h-m_alt")
        or scalars.get("_symmetry_space_group_name_h-m")
        or ""
    ).strip()
    raw_num = (
        scalars.get("_space_group_it_number")
        or scalars.get("_symmetry_int_tables_number")
        or ""
    ).strip()
    sg_num: int | None = int(raw_num) if raw_num.isdigit() else None
    raw_input = (frac_arr, syms, labels, occs, species_maps)
    if (
        (sg_num is None and not sg_name)
        or sg_num == 1
        or spacegroups.normalize_hm_symbol(sg_name) == "p1"
    ):
        return raw_input

    candidates = spacegroups.lookup_spacegroup_candidates(
        sg_name=sg_name, sg_number=sg_num
    )
    if not candidates:
        warnings.warn(
            f"CIF {source.name} declares space group {sg_name or sg_num!r} "
            "without symmetry operations; returning asymmetric unit only. Use "
            "pymatgen/ASE for full non-standard symmetry expansion.",
            UserWarning,
            stacklevel=3,
        )
        return raw_input

    evaluated: list[
        tuple[
            float,
            tuple[
                np.ndarray,
                list[str],
                list[str],
                list[float] | None,
                list[dict[str, float]] | None,
            ],
        ]
    ] = []
    for cand_ops in candidates:
        exp = _apply_symops(
            frac_arr,
            syms,
            labels,
            cand_ops,
            cell,
            site_occupancies=occs,
            site_species=species_maps,
            source=source,
        )
        if len(exp[0]) == len(frac_arr):
            return exp
        d_min = _min_new_site_distance(exp[0], len(frac_arr), cell)
        evaluated.append((d_min, exp))

    valid = [pair for pair in evaluated if pair[0] >= 0.85]
    if valid:
        return min(valid, key=lambda pair: len(pair[1][0]))[1]
    best_d, best_exp = max(evaluated, key=lambda pair: pair[0])
    if best_d >= 0.75:
        return best_exp
    warnings.warn(
        f"CIF {source.name} implicit space-group expansion for "
        f"{sg_name or sg_num!r} produced overlapping sites "
        f"(d_min={best_d:.2f} A); returning input sites unexpanded.",
        UserWarning,
        stacklevel=3,
    )
    return raw_input


def _extract_loops_and_scalars(
    tokens: list[str],
) -> tuple[dict[str, str], list[tuple[list[str], list[list[str]]]]]:
    """Splits CIF tokens into scalar tag map and loop tables."""
    scalars: dict[str, str] = {}
    loops: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low == "loop_":
            i += 1
            headers: list[str] = []
            while i < len(tokens) and tokens[i].startswith("_"):
                headers.append(tokens[i].lower())
                i += 1
            rows: list[list[str]] = []
            n_cols = len(headers)
            while i < len(tokens):
                nxt = tokens[i].lower()
                if nxt == "loop_" or nxt.startswith(("_", "data_")):
                    break
                if n_cols == 0 or i + n_cols > len(tokens):
                    i += 1
                    continue
                rows.append(tokens[i : i + n_cols])
                i += n_cols
            loops.append((headers, rows))
        elif tok.startswith("_") and i + 1 < len(tokens):
            scalars[low] = tokens[i + 1]
            i += 2
        else:
            i += 1
    return scalars, loops


def _parse_cif_occ(raw_occ: str) -> float:
    """Parses optional CIF site occupancy string."""
    cleaned = raw_occ.strip()
    if cleaned in ("?", "."):
        return 1.0
    return float(_strip_uncertainty(cleaned))


def _collect_cif_sites_and_symops(
    loops: list[tuple[list[str], list[list[str]]]],
    source: str | pathlib.Path = "",
) -> tuple[
    list[str], list[list[float]], list[str], list[str], list[float] | None
]:
    """Extracts symmetry operations, fractional sites, and occupancies."""
    symops: list[str] = []
    frac_list: list[list[float]] = []
    syms: list[str] = []
    labels: list[str] = []
    occs: list[float] = []
    has_occ = False
    for headers, rows in loops:
        for sym_tag in (
            "_space_group_symop_operation_xyz",
            "_symmetry_equiv_pos_as_xyz",
        ):
            if sym_tag in headers:
                col_idx = headers.index(sym_tag)
                symops.extend(row[col_idx] for row in rows)
        if not (
            "_atom_site_fract_x" in headers
            and "_atom_site_fract_y" in headers
            and "_atom_site_fract_z" in headers
        ):
            continue
        _limits.check_atom_count(len(frac_list) + len(rows), source=source)
        ix = headers.index("_atom_site_fract_x")
        iy = headers.index("_atom_site_fract_y")
        iz = headers.index("_atom_site_fract_z")
        it = (
            headers.index("_atom_site_type_symbol")
            if "_atom_site_type_symbol" in headers
            else None
        )
        il = (
            headers.index("_atom_site_label")
            if "_atom_site_label" in headers
            else None
        )
        io_occ = (
            headers.index("_atom_site_occupancy")
            if "_atom_site_occupancy" in headers
            else None
        )
        if io_occ is not None:
            has_occ = True
        for row in rows:
            raw_sym = row[it] if it is not None else row[il or 0]
            syms.append(_clean_element_symbol(raw_sym))
            labels.append(row[il] if il is not None else raw_sym)
            occs.append(
                _parse_cif_occ(row[io_occ]) if io_occ is not None else 1.0
            )
            frac_list.append(
                [
                    _strip_uncertainty(row[ix]),
                    _strip_uncertainty(row[iy]),
                    _strip_uncertainty(row[iz]),
                ]
            )
    return symops, frac_list, syms, labels, occs if has_occ else None


def _is_disordered_species_list(
    species_maps: list[dict[str, float]],
    occs: list[float],
) -> bool:
    """Returns True if any site is co-occupied or has partial occupancy."""
    for sp_map, occ in zip(species_maps, occs, strict=True):
        if len(sp_map) > 1 or abs(occ - 1.0) > 1e-6:
            return True
    return False


def _parse_cif_cell(
    scalars: dict[str, str],
    source: pathlib.Path,
) -> np.ndarray:
    """Parses CIF scalar cell parameters into a ``(3, 3)`` lattice matrix."""
    try:
        a = _strip_uncertainty(scalars["_cell_length_a"])
        b = _strip_uncertainty(scalars["_cell_length_b"])
        c = _strip_uncertainty(scalars["_cell_length_c"])
        alpha = _strip_uncertainty(scalars.get("_cell_angle_alpha", "90"))
        beta = _strip_uncertainty(scalars.get("_cell_angle_beta", "90"))
        gamma = _strip_uncertainty(scalars.get("_cell_angle_gamma", "90"))
    except (KeyError, ValueError) as exc:
        raise exceptions.ParseError(
            f"Missing or invalid unit-cell tags in CIF: {source}"
        ) from exc
    return geometry.cell_vectors_from_parameters(a, b, c, alpha, beta, gamma)


def _parse_cif_block(
    block_name: str,
    block_tokens: list[str],
    source: pathlib.Path,
) -> structure.AtomsData:
    """Parses a single CIF data block into ``AtomsData``."""
    scalars, loops = _extract_loops_and_scalars(block_tokens)
    cell = _parse_cif_cell(scalars, source)
    symops, frac_list, syms, labels, raw_occs = _collect_cif_sites_and_symops(
        loops, source=source
    )
    if not frac_list:
        raise exceptions.ParseError(
            f"No _atom_site_fract_* records in CIF: {source}"
        )
    _limits.check_atom_count(len(frac_list), source=source)

    merged_in = _merge_cooccupied_sites(
        np.array(frac_list, dtype=np.float64),
        syms,
        labels,
        raw_occs,
        cell,
        source=source,
    )
    parsed_ops = _parse_cif_symops(symops) if symops else []
    expanded = (
        _apply_symops(
            merged_in[0],
            merged_in[1],
            merged_in[2],
            parsed_ops,
            cell,
            site_occupancies=merged_in[3],
            site_species=merged_in[4],
            source=source,
        )
        if parsed_ops
        else _expand_sites_with_table(
            *merged_in, scalars, cell, source
        )
    )
    f_frac, f_syms, f_labels, f_occs, f_species = _merge_cooccupied_sites(
        expanded[0],
        expanded[1],
        expanded[2],
        expanded[3],
        cell,
        species_maps=expanded[4],
        source=source,
    )

    is_disordered = _is_disordered_species_list(f_species, f_occs)
    sg_name = (
        scalars.get("_space_group_name_h-m_alt")
        or scalars.get("_symmetry_space_group_name_h-m")
        or ""
    )
    occ_arr = (
        np.asarray(f_occs, dtype=np.float64)
        if (raw_occs is not None or is_disordered)
        else None
    )
    return fidelity.build_atoms_data(
        symbols=f_syms,
        positions=f_frac @ cell,
        cell=cell,
        pbc=_PBC_3D,
        atom_labels=f_labels,
        occupancies=occ_arr,
        metadata={
            "source": str(source),
            "space_group": sg_name,
            "data_block": block_name,
        },
        site_species=f_species if is_disordered else None,
    )


def _cell_parameters_from_vectors(
    cell: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Computes ``(a, b, c, alpha, beta, gamma)`` from row lattice vectors."""
    va, vb, vc = cell[0], cell[1], cell[2]
    a = float(np.linalg.norm(va))
    b = float(np.linalg.norm(vb))
    c = float(np.linalg.norm(vc))
    if a <= 1e-12 or b <= 1e-12 or c <= 1e-12:
        raise exceptions.StructureError(
            "Cannot compute CIF cell parameters from zero-length cell vectors."
        )
    cos_al = float(np.clip(np.dot(vb, vc) / (b * c), -1.0, 1.0))
    cos_be = float(np.clip(np.dot(va, vc) / (a * c), -1.0, 1.0))
    cos_ga = float(np.clip(np.dot(va, vb) / (a * b), -1.0, 1.0))
    return (
        a,
        b,
        c,
        math.degrees(math.acos(cos_al)),
        math.degrees(math.acos(cos_be)),
        math.degrees(math.acos(cos_ga)),
    )


def _ordered_site_species_entries(
    sp_map: dict[str, float],
    primary_sym: str,
) -> list[tuple[str, float]]:
    """Orders species entries with ``primary_sym`` first, then weight desc."""
    return sorted(
        sp_map.items(),
        key=lambda kv: (0 if kv[0] == primary_sym else 1, -kv[1], kv[0]),
    )


def _quote_cif_token(val: str) -> str:
    """Formats a CIF token, quoting strings with spaces or empty values."""
    cleaned = val.replace("\n", " ").strip()
    if not cleaned:
        return "''"
    if any(ch.isspace() for ch in cleaned) or cleaned.startswith(("_", "#")):
        safe = cleaned.replace("'", "")
        return f"'{safe}'"
    return cleaned


def write_cif(
    atoms: structure.AtomsData,
    path: str | pathlib.Path,
) -> pathlib.Path:
    """Writes an ``AtomsData`` structure to CIF 1.1 format (P 1 setting).

    Preserves fractional coordinates, atom labels, partial occupancies, and
    co-occupied multi-element ``site_species`` losslessly.

    Args:
      atoms: Structure to serialize.
      path: Destination ``.cif`` file path.

    Returns:
      Resolved ``pathlib.Path`` written to disk.
    """
    p = pathlib.Path(path)
    raw_block = str(
        atoms.metadata.get("data_block") or atoms.formula() or "structure"
    )
    block_name = re.sub(r"\s+", "_", raw_block.strip()) or "structure"

    lines: list[str] = [f"data_{block_name}"]
    if atoms.cell is not None:
        eff_cell = atoms.cell
        frac = (
            np.zeros((0, 3), dtype=np.float64)
            if len(atoms) == 0
            else atoms.fractional_positions()
        )
    else:
        lines.append(
            "# Synthetic non-periodic bounding box for aperiodic structure"
        )
        spans = (
            np.ptp(atoms.positions, axis=0) + 12.0
            if len(atoms) > 0
            else np.array([12.0, 12.0, 12.0], dtype=np.float64)
        )
        box_diag = np.maximum(spans, 10.0)
        eff_cell = np.diag(box_diag)
        frac = (
            np.zeros((0, 3), dtype=np.float64)
            if len(atoms) == 0
            else atoms.positions / box_diag[None, :]
        )

    a, b, c, alpha, beta, gamma = _cell_parameters_from_vectors(eff_cell)
    lines.extend(
        [
            f"_cell_length_a                  {a:.8f}",
            f"_cell_length_b                  {b:.8f}",
            f"_cell_length_c                  {c:.8f}",
            f"_cell_angle_alpha               {alpha:.8f}",
            f"_cell_angle_beta                {beta:.8f}",
            f"_cell_angle_gamma               {gamma:.8f}",
            "_space_group_name_H-M_alt       'P 1'",
            "_space_group_IT_number          1",
            "loop_",
            "  _atom_site_label",
            "  _atom_site_type_symbol",
            "  _atom_site_fract_x",
            "  _atom_site_fract_y",
            "  _atom_site_fract_z",
        ]
    )

    site_sp = fidelity.get_site_species(atoms)
    write_occ = site_sp is not None or atoms.occupancies is not None
    if write_occ:
        lines.append("  _atom_site_occupancy")

    for idx, (sym, f_vec) in enumerate(zip(atoms.symbols, frac, strict=True)):
        base_lbl = (
            atoms.atom_labels[idx]
            if atoms.atom_labels is not None
            else f"{sym}{idx + 1}"
        )
        if site_sp is not None:
            sp_entries = _ordered_site_species_entries(site_sp[idx], sym)
            for sp_rank, (sp_sym, sp_occ) in enumerate(sp_entries):
                row_lbl = base_lbl if sp_rank == 0 else f"{sp_sym}{idx + 1}"
                lines.append(
                    f"  {_quote_cif_token(row_lbl)} {sp_sym} "
                    f"{f_vec[0]:.10f} {f_vec[1]:.10f} {f_vec[2]:.10f} "
                    f"{float(sp_occ):.8f}"
                )
        elif write_occ and atoms.occupancies is not None:
            occ_val = float(atoms.occupancies[idx])
            lines.append(
                f"  {_quote_cif_token(base_lbl)} {sym} "
                f"{f_vec[0]:.10f} {f_vec[1]:.10f} {f_vec[2]:.10f} "
                f"{occ_val:.8f}"
            )
        else:
            lines.append(
                f"  {_quote_cif_token(base_lbl)} {sym} "
                f"{f_vec[0]:.10f} {f_vec[1]:.10f} {f_vec[2]:.10f}"
            )

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def read_cif_all(path: str | pathlib.Path) -> list[structure.AtomsData]:
    """Reads all structural ``data_`` blocks from a multi-structure CIF."""
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    tokens = _tokenize_cif(p.read_text(encoding="utf-8"))
    blocks = _split_cif_data_blocks(tokens)
    structures: list[structure.AtomsData] = []
    for block_name, block_tokens in blocks:
        _, loops = _extract_loops_and_scalars(block_tokens)
        if any("_atom_site_fract_x" in hdrs for hdrs, _ in loops):
            _limits.check_frame_count(len(structures) + 1, source=p)
            structures.append(_parse_cif_block(block_name, block_tokens, p))
    if not structures:
        raise exceptions.ParseError(
            f"No _atom_site_fract_* records in CIF: {p}"
        )
    return structures


def read_cif(
    path: str | pathlib.Path,
    block: int | str | None = None,
) -> structure.AtomsData:
    """Reads a Crystallographic Information File (CIF) into ``AtomsData``.

    Args:
      path: Filesystem path to the ``.cif`` file.
      block: Optional 0-based structural block index or ``data_<name>``
        identifier when reading multi-block CIFs (defaults to the first block
        containing atomic coordinates).

    Returns:
      Parsed ``AtomsData`` crystal structure.
    """
    p = pathlib.Path(path)
    _limits.check_file_size(p)
    tokens = _tokenize_cif(p.read_text(encoding="utf-8"))
    blocks = _split_cif_data_blocks(tokens)
    struct_blocks: list[tuple[str, list[str]]] = []
    for block_name, block_tokens in blocks:
        _, loops = _extract_loops_and_scalars(block_tokens)
        if any("_atom_site_fract_x" in hdrs for hdrs, _ in loops):
            struct_blocks.append((block_name, block_tokens))
    if not struct_blocks:
        raise exceptions.ParseError(
            f"No _atom_site_fract_* records in CIF: {p}"
        )
    if block is None:
        return _parse_cif_block(*struct_blocks[0], p)
    if isinstance(block, int):
        if not 0 <= block < len(struct_blocks):
            raise exceptions.ParseError(
                f"CIF block index {block} out of range "
                f"[0, {len(struct_blocks)})."
            )
        return _parse_cif_block(*struct_blocks[block], p)
    key = str(block).strip().removeprefix("data_").lower()
    for b_name, b_tokens in struct_blocks:
        if b_name.lower() == key:
            return _parse_cif_block(b_name, b_tokens, p)
    raise exceptions.ParseError(f"CIF data block {block!r} not found in {p}.")


registry.register_format(
    registry.FormatSpec(
        name="cif",
        extensions=(".cif",),
        filenames=(),
        reader=read_cif,
        writer=write_cif,
        description="Crystallographic Information File (CIF)",
    )
)
