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
"""Zero-dependency crystallographic space-group symmetry lookup (ITA 1..230)."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import re
from typing import Any

import numpy as np

from xkcd_matchem import _exceptions
from xkcd_matchem.data import _spacegroups_table


_CENTERING_VECTORS = _spacegroups_table.CENTERING_VECTORS
CENTERING_VECTORS = _CENTERING_VECTORS
_TWO_ORIGIN_GROUPS = _spacegroups_table.TWO_ORIGIN_GROUPS
TWO_ORIGIN_GROUPS = _TWO_ORIGIN_GROUPS
_SPACE_GROUP_SPECS = _spacegroups_table.SPACE_GROUP_SPECS
SPACE_GROUP_SPECS = _SPACE_GROUP_SPECS
_ORIGIN_1_SPECS = _spacegroups_table.ORIGIN_1_SPECS
ORIGIN_1_SPECS = _ORIGIN_1_SPECS
_SPACE_GROUP_META = _spacegroups_table.SPACE_GROUP_META
_HM_TO_IT = _spacegroups_table.HM_TO_IT


@dataclasses.dataclass(frozen=True)
class SpaceGroupInfo:
    """Crystallographic metadata for an International Tables space group.

    Attributes:
      number: International Tables space-group number (``1..230``).
      hm_symbol: Canonical short Hermann-Mauguin symbol (e.g. ``"Fm-3m"``).
      crystal_system: Lowercase crystal system (``"triclinic"`` to ``"cubic"``).
      point_group: Crystallographic point-group Hermann-Mauguin symbol.
      centering: Lattice centering letter (``"P"``, ``"A"``, ``"B"``, ``"C"``,
        ``"I"``, ``"F"``, or ``"R"``).
      order: Number of symmetry operations in the conventional unit cell.
      has_two_origins: ``True`` for the 24 two-origin centrosymmetric groups.
    """

    number: int
    hm_symbol: str
    crystal_system: str
    point_group: str
    centering: str
    order: int
    has_two_origins: bool = False

    @property
    def symbol(self) -> str:
        """Alias for ``hm_symbol``."""
        return self.hm_symbol

    def __getitem__(self, key: str) -> Any:
        """Supports dictionary-style access to metadata fields."""
        if key == "symbol":
            return self.hm_symbol
        if hasattr(self, key) and not key.startswith("_"):
            return getattr(self, key)
        raise KeyError(key)


def parse_affine_term(expr: str) -> tuple[np.ndarray, float]:
    """Parses one CIF affine axis expression such as ``'-x+1/2'``."""
    coeff = np.zeros(3, dtype=np.float64)
    shift = 0.0
    normalized = expr.replace(" ", "").lower()
    terms = re.findall(r"[+-]?[^+-]+", normalized)
    axis_map = {"x": 0, "y": 1, "z": 2}
    for term in terms:
        sign = -1.0 if term.startswith("-") else 1.0
        body = term.lstrip("+-")
        if body in axis_map:
            coeff[axis_map[body]] += sign
        elif body.endswith(("x", "y", "z")):
            axis = axis_map[body[-1]]
            pref = body[:-1]
            factor = float(pref) if pref else 1.0
            coeff[axis] += sign * factor
        elif "/" in body:
            num_s, den_s = body.split("/", maxsplit=1)
            denom = float(den_s)
            if abs(denom) < 1e-12:
                raise ValueError(f"Zero denominator in symop term {expr!r}")
            shift += sign * (float(num_s) / denom)
        else:
            shift += sign * float(body)
    return coeff, shift


def parse_symop_string(op_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Parses a 3-axis symmetry operation string into ``(rot, trans)``."""
    parts = op_str.split(",")
    if len(parts) != 3:
        return None
    rot = np.zeros((3, 3), dtype=np.float64)
    trans = np.zeros(3, dtype=np.float64)
    try:
        for row_idx, expr in enumerate(parts):
            c, s = parse_affine_term(expr)
            rot[row_idx] = c
            trans[row_idx] = s
    except ValueError:
        return None
    return rot, np.mod(trans, 1.0)


def _op_signature(rot: np.ndarray, trans: np.ndarray) -> tuple[int, ...]:
    """Returns exact quantized hash key for a crystallographic symop."""
    r_int = tuple(int(round(v)) for v in rot.ravel())
    t_wrapped = np.mod(trans, 1.0)
    t_wrapped = np.where(
        np.isclose(t_wrapped, 1.0, rtol=0.0, atol=1e-6), 0.0, t_wrapped
    )
    t_int = tuple(int(round(float(v) * 48.0)) % 48 for v in t_wrapped)
    return r_int + t_int


def expand_generators(
    centering: str,
    gen_ops: Sequence[str],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Closes a space-group generator set under composition and centering."""
    ops: list[tuple[np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(rot: np.ndarray, trans: np.ndarray) -> None:
        t_mod = np.mod(trans, 1.0)
        t_mod = np.where(
            np.isclose(t_mod, 1.0, rtol=0.0, atol=1e-6), 0.0, t_mod
        )
        sig = _op_signature(rot, t_mod)
        if sig not in seen and len(ops) < 192:
            seen.add(sig)
            ops.append((rot, t_mod))

    _add(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    for op_s in gen_ops:
        parsed = parse_symop_string(op_s)
        if parsed is not None:
            _add(*parsed)
    for cvec in _CENTERING_VECTORS.get(centering.upper(), ()):
        _add(np.eye(3, dtype=np.float64), np.asarray(cvec, dtype=np.float64))

    idx = 0
    while idx < len(ops) and len(ops) < 192:
        r_a, t_a = ops[idx]
        cur_snapshot = list(ops)
        for r_b, t_b in cur_snapshot:
            _add(r_a @ r_b, r_a @ t_b + t_a)
            _add(r_b @ r_a, r_b @ t_a + t_b)
        idx += 1
    return ops


def _extract_origin_choice(sg_name: str) -> str | None:
    """Extracts explicit ':1' or ':2' origin-choice suffix when present."""
    cleaned = re.sub(r"[\s_]+", "", sg_name.strip().lower())
    if ":" not in cleaned:
        return None
    suffix = cleaned.split(":", maxsplit=1)[1]
    return suffix if suffix in ("1", "2") else None


def normalize_hm_symbol(sg_name: str) -> str:
    """Normalizes a Hermann-Mauguin symbol for lookup."""
    base = re.sub(r"\([^)]*\)", "", sg_name.strip())
    cleaned = re.sub(r"[\s_]+", "", base.lower())
    if ":" in cleaned:
        cleaned = cleaned.split(":", maxsplit=1)[0]
    return cleaned


@functools.lru_cache(maxsize=256)
def _cached_group_ops(it_num: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Expands and caches symmetry operations for an IT space-group number."""
    _, centering, gens = _SPACE_GROUP_SPECS[it_num]
    return tuple(expand_generators(centering, gens))


@functools.lru_cache(maxsize=64)
def _cached_origin1_ops(
    it_num: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Expands and caches Origin Choice 1 symmetry operations."""
    _, centering, gens = _ORIGIN_1_SPECS[it_num]
    return tuple(expand_generators(centering, gens))


def _resolve_it_number(
    sg_name: str = "",
    sg_number: int | None = None,
) -> int | None:
    """Resolves ITA number from space-group number or H-M symbol."""
    if (
        sg_number is not None
        and not isinstance(sg_number, bool)
        and int(sg_number) in _SPACE_GROUP_SPECS
    ):
        return int(sg_number)
    if sg_name.strip():
        norm = normalize_hm_symbol(sg_name)
        if norm.isdigit() and int(norm) in _SPACE_GROUP_SPECS:
            return int(norm)
        return _HM_TO_IT.get(norm)
    return None


def _resolve_strict_it_number(number_or_symbol: int | str) -> int:
    """Resolves ITA number strictly, raising ``StructureError`` on failure."""
    if isinstance(number_or_symbol, bool):
        raise _exceptions.StructureError(
            "Space group identifier must be an integer 1..230 or H-M string."
        )
    if isinstance(number_or_symbol, (int, np.integer)):
        num = int(number_or_symbol)
        if num not in _SPACE_GROUP_SPECS:
            raise _exceptions.StructureError(
                f"Space group number {num} out of valid range 1..230."
            )
        return num
    if isinstance(number_or_symbol, str):
        it_num = _resolve_it_number(sg_name=number_or_symbol)
        if it_num is not None:
            return it_num
        raise _exceptions.StructureError(
            f"Unknown Hermann-Mauguin space-group symbol {number_or_symbol!r}."
        )
    raise _exceptions.StructureError(
        f"Unsupported space-group identifier {number_or_symbol!r}."
    )


def _copy_ops(
    ops: tuple[tuple[np.ndarray, np.ndarray], ...],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns fresh mutable array copies of cached symmetry operations."""
    return [(r.copy(), t.copy()) for r, t in ops]


def get_space_group_info(number_or_symbol: int | str) -> SpaceGroupInfo:
    """Returns crystallographic metadata for an ITA number or H-M symbol.

    Args:
      number_or_symbol: International Tables number (``1..230``) or standard
        Hermann-Mauguin symbol (e.g. ``"Fm-3m"``, ``"P 21/c"``, ``"Fd-3m:1"``).

    Returns:
      Populated ``SpaceGroupInfo`` record.

    Raises:
      StructureError: If the number or symbol does not match ``1..230``.
    """
    it_num = _resolve_strict_it_number(number_or_symbol)
    order, centering, _ = _SPACE_GROUP_SPECS[it_num]
    hm_sym, crystal_sys, point_grp = _SPACE_GROUP_META[it_num]
    return SpaceGroupInfo(
        number=it_num,
        hm_symbol=hm_sym,
        crystal_system=crystal_sys,
        point_group=point_grp,
        centering=centering,
        order=order,
        has_two_origins=it_num in _TWO_ORIGIN_GROUPS,
    )


def space_group_operations(
    number_or_symbol: int | str,
    *,
    origin_choice: int | str | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns closed ``(rot_3x3, trans_3)`` operations for an ITA space group.

    Args:
      number_or_symbol: International Tables number (``1..230``) or
        Hermann-Mauguin symbol (with optional ``":1"`` or ``":2"`` suffix).
      origin_choice: Optional explicit origin setting (``1`` or ``2``) for the
        24 two-origin centrosymmetric space groups. Defaults to ITA Origin
        Choice 2 (inversion at origin) for two-origin groups when omitted.

    Returns:
      List of ``(rot, trans)`` float64 arrays of shapes ``(3, 3)`` and ``(3,)``.

    Raises:
      StructureError: If ``number_or_symbol`` or ``origin_choice`` is invalid.
    """
    it_num = _resolve_strict_it_number(number_or_symbol)
    eff_choice: str | None = None
    if origin_choice is not None:
        if isinstance(origin_choice, bool):
            raise _exceptions.StructureError(
                f"Invalid origin_choice {origin_choice!r}; expected 1 or 2."
            )
        choice_str = str(origin_choice).strip()
        if choice_str not in ("1", "2"):
            raise _exceptions.StructureError(
                f"Invalid origin_choice {origin_choice!r}; expected 1 or 2."
            )
        eff_choice = choice_str
    elif isinstance(number_or_symbol, str):
        eff_choice = _extract_origin_choice(number_or_symbol)

    if eff_choice == "1":
        if it_num in _ORIGIN_1_SPECS:
            return _copy_ops(_cached_origin1_ops(it_num))
        return _copy_ops(_cached_group_ops(it_num))
    if eff_choice == "2":
        if it_num not in _ORIGIN_1_SPECS:
            hm_sym = _SPACE_GROUP_META[it_num][0]
            raise _exceptions.StructureError(
                f"Space group {it_num} ({hm_sym}) does not have an Origin "
                "Choice 2 setting."
            )
        return _copy_ops(_cached_group_ops(it_num))
    return _copy_ops(_cached_group_ops(it_num))


def lookup_spacegroup_symops(
    sg_name: str = "",
    sg_number: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Resolves standard symmetry operations from H-M symbol or IT number.

    Args:
      sg_name: Hermann-Mauguin space-group string (e.g. ``"Fm-3m"``).
      sg_number: International Tables space-group number (``1..230``).

    Returns:
      List of ``(rot_3x3, trans_3)`` pairs, or ``None`` if not in table.
    """
    it_num = _resolve_it_number(sg_name=sg_name, sg_number=sg_number)
    if it_num is None:
        return None
    if _extract_origin_choice(sg_name) == "1" and it_num in _ORIGIN_1_SPECS:
        return _copy_ops(_cached_origin1_ops(it_num))
    return _copy_ops(_cached_group_ops(it_num))


def lookup_spacegroup_candidates(
    sg_name: str = "",
    sg_number: int | None = None,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Returns candidate origin-choice symmetry tables for a space group."""
    it_num = _resolve_it_number(sg_name=sg_name, sg_number=sg_number)
    if it_num is None:
        return []
    origin = _extract_origin_choice(sg_name)
    if origin == "1" and it_num in _ORIGIN_1_SPECS:
        return [_copy_ops(_cached_origin1_ops(it_num))]
    if origin == "2" or it_num not in _ORIGIN_1_SPECS:
        return [_copy_ops(_cached_group_ops(it_num))]
    return [
        _copy_ops(_cached_group_ops(it_num)),
        _copy_ops(_cached_origin1_ops(it_num)),
    ]
