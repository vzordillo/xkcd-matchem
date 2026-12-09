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
"""Versioned .xkcdmc.json v1.0 Studio project schema, serialization & I/O."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import datetime
import json
import pathlib
import re
from typing import Any

from xkcd_matchem import _version
from xkcd_matchem.core import _editor_codegen
from xkcd_matchem.core import editor
from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import spectroscopy
from xkcd_matchem.core import structure
from xkcd_matchem.core import trajectory
from xkcd_matchem.io import _project_codegen
from xkcd_matchem.io.native import _limits


PROJECT_SCHEMA_VERSION = "1.0"
SCHEMA_VERSION = PROJECT_SCHEMA_VERSION

CANONICAL_DATASET_KINDS: frozenset[str] = frozenset(
    {
        "xrd",
        "spectrum",
        "nmr",
        "xps",
        "bands",
        "dos",
        "bands_dos",
        "cohp",
        "phonons",
        "cv",
        "tafel",
        "battery",
        "dqdv",
        "hull_2d",
        "ternary",
        "eos",
        "volcano",
        "defect_formation",
        "reaction_profile",
        "md_timeseries",
        "rdf",
        "parity",
    }
)
SUPPORTED_DATASET_KINDS: frozenset[str] = CANONICAL_DATASET_KINDS | frozenset(
    {"neb", "trajectory"}
)
SUPPORTED_SCENE_KINDS: frozenset[str] = frozenset(
    {"structure_3d", "structure_2d", "plot_2d", "trajectory"}
)

ProjectReproducibilityWarning = _project_codegen.ProjectReproducibilityWarning
project_to_python = _project_codegen.project_to_python

__all__ = [
    "CANONICAL_DATASET_KINDS",
    "PROJECT_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "SUPPORTED_DATASET_KINDS",
    "SUPPORTED_SCENE_KINDS",
    "GuiOnlyTransform",
    "ProjectMetadata",
    "ProjectReproducibilityWarning",
    "ProjectScene",
    "ProjectTheme",
    "RasterImportAsset",
    "StudioProject",
    "load_project",
    "project_to_python",
    "save_project",
    "validate_schema_version",
]

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")


def _utc_now_iso() -> str:
    """Returns current UTC timestamp in compact ISO-8601 format."""
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _default_composition() -> dict[str, Any]:
    """Returns default M6-ready composition dictionary."""
    return {
        "template": "single_panel",
        "width_mm": 180.0,
        "height_mm": 120.0,
        "panels": [],
        "characters": [],
        "annotations": [],
    }


def validate_schema_version(version: Any) -> tuple[int, int]:
    """Validates ``.xkcdmc.json`` schema version with 1.x compatibility.

    Args:
      version: Version string such as ``"1.0"`` or ``"1.1"``.

    Returns:
      Parsed ``(major, minor)`` version tuple.

    Raises:
      ParseError: If ``version`` is missing, malformed, ``< 1.0``, or
        ``>= 2.0``.
    """
    if not isinstance(version, str) or not version.strip():
        raise exceptions.ParseError(
            f"Missing or non-string .xkcdmc.json schema_version: {version!r}."
        )
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise exceptions.ParseError(
            f"Malformed .xkcdmc.json schema_version {version!r}; "
            "expected '<major>.<minor>'."
        )
    major = int(match.group(1))
    minor = int(match.group(2))
    if major >= 2:
        raise exceptions.ParseError(
            f"Unsupported .xkcdmc.json major schema_version {version!r} "
            "(>= 2.0); upgrade xkcd-matchem to open v2+ projects."
        )
    if major < 1:
        raise exceptions.ParseError(
            f"Unsupported legacy .xkcdmc.json schema_version {version!r} "
            "(< 1.0); expected '1.0' or compatible '1.x'."
        )
    return major, minor


def _require_nonempty_str(val: Any, field_name: str) -> str:
    """Validates that ``val`` is a non-empty string."""
    if not isinstance(val, str) or not val.strip():
        raise exceptions.ParseError(
            f"Project field {field_name!r} must be a non-empty string."
        )
    return val.strip()


def _require_mapping(val: Any, field_name: str) -> Mapping[str, Any]:
    """Validates that ``val`` is a JSON object mapping."""
    if not isinstance(val, Mapping):
        raise exceptions.ParseError(
            f"Project field {field_name!r} must be a JSON object/dict."
        )
    return val


@dataclasses.dataclass
class ProjectMetadata:
    """Top-level provenance and licensing metadata for a Studio project."""

    title: str = "Untitled Studio Project"
    created_utc: str = ""
    xkcd_matchem_version: str = _version.__version__
    commercial_safe: bool = True
    description: str = ""
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalizes timestamps, flags, and JSON-safe provenance."""
        self.title = str(self.title).strip() or "Untitled Studio Project"
        self.created_utc = str(self.created_utc).strip() or _utc_now_iso()
        self.xkcd_matchem_version = (
            str(self.xkcd_matchem_version).strip() or _version.__version__
        )
        self.commercial_safe = bool(self.commercial_safe)
        self.description = str(self.description)
        raw_prov = _require_mapping(self.provenance, "metadata.provenance")
        self.provenance = dict(_editor_codegen.to_json_safe(raw_prov))

    def to_dict(self) -> dict[str, Any]:
        """Serializes metadata to a JSON-compatible dictionary."""
        return {
            "title": self.title,
            "created_utc": self.created_utc,
            "xkcd_matchem_version": self.xkcd_matchem_version,
            "commercial_safe": self.commercial_safe,
            "description": self.description,
            "provenance": _editor_codegen.to_json_safe(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectMetadata:
        """Reconstructs ``ProjectMetadata`` from a parsed JSON mapping."""
        obj = _require_mapping(data, "metadata")
        return cls(
            title=str(obj.get("title", "Untitled Studio Project")),
            created_utc=str(obj.get("created_utc", "")),
            xkcd_matchem_version=str(
                obj.get("xkcd_matchem_version", _version.__version__)
            ),
            commercial_safe=bool(obj.get("commercial_safe", True)),
            description=str(obj.get("description", "")),
            provenance=dict(obj.get("provenance", {})),
        )


@dataclasses.dataclass
class ProjectTheme:
    """Visual theme, commercial-safe font, and quantitative precision policy."""

    preset: str = "classic"
    font_family: str = "Patrick Hand"
    precise_mode: bool = False
    palette: str = "okabe_ito"
    element_palette: str = "xkcd"
    background: str = "none"

    def __post_init__(self) -> None:
        """Normalizes theme preset, font, palette, and precision toggles."""
        self.preset = str(self.preset).strip() or "classic"
        self.font_family = str(self.font_family).strip() or "Patrick Hand"
        self.precise_mode = bool(self.precise_mode)
        self.palette = str(self.palette).strip() or "okabe_ito"
        self.element_palette = str(self.element_palette).strip() or "xkcd"
        self.background = str(self.background).strip() or "none"

    def to_dict(self) -> dict[str, Any]:
        """Serializes theme settings to a JSON-compatible dictionary."""
        return {
            "preset": self.preset,
            "font_family": self.font_family,
            "precise_mode": self.precise_mode,
            "palette": self.palette,
            "element_palette": self.element_palette,
            "background": self.background,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectTheme:
        """Reconstructs ``ProjectTheme`` from a parsed JSON mapping."""
        obj = _require_mapping(data, "theme")
        return cls(
            preset=str(obj.get("preset", "classic")),
            font_family=str(obj.get("font_family", "Patrick Hand")),
            precise_mode=bool(obj.get("precise_mode", False)),
            palette=str(obj.get("palette", "okabe_ito")),
            element_palette=str(obj.get("element_palette", "xkcd")),
            background=str(obj.get("background", "none")),
        )


@dataclasses.dataclass
class ProjectScene:
    """Editable scientific 3D/2D scene node preserving physical units."""

    scene_id: str
    kind: str = "plot_2d"
    title: str = ""
    source_id: str = ""
    plot_type: str = ""
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    preserve_physical_scale: bool = True

    def __post_init__(self) -> None:
        """Validates scene identifiers, ``kind``, and JSON-safe ``params``."""
        self.scene_id = _require_nonempty_str(self.scene_id, "scene.scene_id")
        self.kind = _require_nonempty_str(self.kind, "scene.kind")
        if self.kind not in SUPPORTED_SCENE_KINDS:
            allowed = ", ".join(sorted(SUPPORTED_SCENE_KINDS))
            raise exceptions.ParseError(
                f"Unsupported scene kind {self.kind!r} in scene "
                f"{self.scene_id!r}. Supported: {allowed}."
            )
        self.title = str(self.title)
        self.source_id = str(self.source_id)
        self.plot_type = str(self.plot_type)
        raw_p = _require_mapping(self.params, "scene.params")
        self.params = dict(_editor_codegen.to_json_safe(raw_p))
        self.preserve_physical_scale = bool(self.preserve_physical_scale)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the scientific scene node to a JSON-compatible dict."""
        return {
            "scene_id": self.scene_id,
            "kind": self.kind,
            "title": self.title,
            "source_id": self.source_id,
            "plot_type": self.plot_type,
            "params": _editor_codegen.to_json_safe(self.params),
            "preserve_physical_scale": self.preserve_physical_scale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectScene:
        """Reconstructs ``ProjectScene`` from a parsed JSON mapping."""
        obj = _require_mapping(data, "scenes[]")
        if "scene_id" not in obj:
            raise exceptions.ParseError("Scene object requires 'scene_id'.")
        return cls(
            scene_id=str(obj["scene_id"]),
            kind=str(obj.get("kind", "plot_2d")),
            title=str(obj.get("title", "")),
            source_id=str(obj.get("source_id", "")),
            plot_type=str(obj.get("plot_type", "")),
            params=dict(obj.get("params", {})),
            preserve_physical_scale=bool(
                obj.get("preserve_physical_scale", True)
            ),
        )


@dataclasses.dataclass
class RasterImportAsset:
    """Flattened external raster/artwork node separated from editable scenes."""

    asset_id: str
    name: str = ""
    mime_type: str = "image/png"
    width_px: int = 0
    height_px: int = 0
    locked_aspect: bool = True
    data_uri_or_path: str = ""

    def __post_init__(self) -> None:
        """Validates raster dimensions and enforces ``locked_aspect=True``."""
        self.asset_id = _require_nonempty_str(
            self.asset_id, "raster_imports.asset_id"
        )
        self.name = str(self.name)
        self.mime_type = str(self.mime_type).strip() or "image/png"
        self.width_px = int(self.width_px)
        self.height_px = int(self.height_px)
        if self.width_px < 0 or self.height_px < 0:
            raise exceptions.ParseError(
                "RasterImportAsset width_px and height_px must be >= 0."
            )
        if not bool(self.locked_aspect):
            raise exceptions.ParseError(
                f"RasterImportAsset {self.asset_id!r} requires "
                "locked_aspect=True to prevent non-uniform distortion."
            )
        self.locked_aspect = True
        self.data_uri_or_path = str(self.data_uri_or_path)

    def to_dict(self) -> dict[str, Any]:
        """Serializes the raster asset node to a JSON-compatible dictionary."""
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "mime_type": self.mime_type,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "locked_aspect": True,
            "data_uri_or_path": self.data_uri_or_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RasterImportAsset:
        """Reconstructs ``RasterImportAsset`` from a parsed JSON mapping."""
        obj = _require_mapping(data, "raster_imports[]")
        if "asset_id" not in obj:
            raise exceptions.ParseError(
                "RasterImportAsset object requires 'asset_id'."
            )
        return cls(
            asset_id=str(obj["asset_id"]),
            name=str(obj.get("name", "")),
            mime_type=str(obj.get("mime_type", "image/png")),
            width_px=int(obj.get("width_px", 0)),
            height_px=int(obj.get("height_px", 0)),
            locked_aspect=bool(obj.get("locked_aspect", True)),
            data_uri_or_path=str(obj.get("data_uri_or_path", "")),
        )


@dataclasses.dataclass
class GuiOnlyTransform:
    """Explicit record of a GUI-only visual transform lacking a Python API."""

    target_id: str
    operation: str
    reason: str = ""
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validates target/operation identifiers and JSON-safe ``params``."""
        self.target_id = _require_nonempty_str(
            self.target_id, "gui_only_transforms.target_id"
        )
        self.operation = _require_nonempty_str(
            self.operation, "gui_only_transforms.operation"
        )
        self.reason = str(self.reason)
        raw_p = _require_mapping(self.params, "gui_only_transforms.params")
        self.params = dict(_editor_codegen.to_json_safe(raw_p))

    def to_dict(self) -> dict[str, Any]:
        """Serializes the GUI-only transform record to a dictionary."""
        return {
            "target_id": self.target_id,
            "operation": self.operation,
            "reason": self.reason,
            "params": _editor_codegen.to_json_safe(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GuiOnlyTransform:
        """Reconstructs ``GuiOnlyTransform`` from a parsed JSON mapping."""
        obj = _require_mapping(data, "gui_only_transforms[]")
        if "target_id" not in obj or "operation" not in obj:
            raise exceptions.ParseError(
                "GuiOnlyTransform requires 'target_id' and 'operation'."
            )
        return cls(
            target_id=str(obj["target_id"]),
            operation=str(obj["operation"]),
            reason=str(obj.get("reason", "")),
            params=dict(obj.get("params", {})),
        )


def _coerce_structure_session(
    entry: editor.StructureSession | structure.AtomsData | Mapping[str, Any],
) -> editor.StructureSession:
    """Coerces a ``StructureSession``, ``AtomsData``, or raw dict cleanly."""
    if isinstance(entry, editor.StructureSession):
        return entry
    if isinstance(entry, structure.AtomsData):
        return editor.StructureSession(entry)
    if not isinstance(entry, Mapping):
        raise exceptions.ParseError(
            f"Unsupported structure entry type {type(entry).__name__}."
        )
    try:
        if "pristine_atoms" in entry:
            payload = dict(entry)
            payload.setdefault("schema_version", editor.SCHEMA_VERSION)
            return editor.StructureSession.from_dict(payload)
        if "atoms" in entry and isinstance(entry["atoms"], Mapping):
            payload = {
                "schema_version": str(
                    entry.get("schema_version", editor.SCHEMA_VERSION)
                ),
                "pristine_atoms": entry["atoms"],
                "operations": list(entry.get("operations", [])),
                "redo_operations": list(entry.get("redo_operations", [])),
            }
            return editor.StructureSession.from_dict(payload)
        if "symbols" in entry and "positions" in entry:
            atoms = editor.atoms_from_dict(entry)
            return editor.StructureSession(atoms)
    except exceptions.StructureError as exc:
        raise exceptions.ParseError(
            f"Invalid serialized structure entry: {exc}"
        ) from exc
    raise exceptions.ParseError(
        "Structure entry must be a StructureSession dict ('pristine_atoms') "
        "or a serialized AtomsData dict ('symbols' and 'positions')."
    )


def _serialize_domain_data_object(payload: Any) -> dict[str, Any]:
    """Converts domain containers (Spectrum, BandStructure, etc.) to dicts."""
    raw: Mapping[str, Any] | None = None
    if isinstance(payload, spectroscopy.Spectrum):
        raw = {
            "x": payload.x,
            "y": payload.y,
            "spectrum_kind": payload.kind,
            "x_label": payload.x_label,
            "y_label": payload.y_label,
            "peaks": [
                {
                    "position": pk.position,
                    "intensity": pk.intensity,
                    "label": pk.label,
                }
                for pk in payload.peaks
            ],
            "metadata": payload.metadata,
        }
    elif isinstance(payload, electronic.BandStructure):
        raw = {
            "k_distances": payload.k_distances,
            "eigenvalues": payload.eigenvalues,
            "fermi_energy": payload.fermi_energy,
            "k_labels": payload.k_labels,
            "k_ticks": payload.k_ticks,
            "occupations": payload.occupations,
            "projections": payload.projections,
            "metadata": payload.metadata,
        }
    elif isinstance(payload, electronic.DensityOfStates):
        raw = {
            "energies": payload.energies,
            "total_dos": payload.total_dos,
            "projected_dos": payload.projected_dos,
            "fermi_energy": payload.fermi_energy,
            "spin_down_dos": payload.spin_down_dos,
            "metadata": payload.metadata,
        }
    elif (
        isinstance(payload, tuple)
        and len(payload) == 2
        and isinstance(payload[0], electronic.BandStructure)
        and isinstance(payload[1], electronic.DensityOfStates)
    ):
        raw = {
            "bands": _serialize_domain_data_object(payload[0]),
            "dos": _serialize_domain_data_object(payload[1]),
        }
    elif isinstance(payload, electronic.CohpData):
        raw = {
            "energies": payload.energies,
            "cohp": payload.cohp,
            "icohp": payload.icohp,
            "fermi_energy": payload.fermi_energy,
            "spin_down_cohp": payload.spin_down_cohp,
            "spin_down_icohp": payload.spin_down_icohp,
            "is_coop": payload.is_coop,
            "metadata": payload.metadata,
        }
    elif isinstance(payload, electronic.PhononBandStructure):
        raw = {
            "q_distances": payload.q_distances,
            "frequencies": payload.frequencies,
            "q_labels": payload.q_labels,
            "q_ticks": payload.q_ticks,
            "metadata": payload.metadata,
        }
    elif isinstance(payload, trajectory.Trajectory):
        raw = {
            "frames": [editor.atoms_to_dict(f) for f in payload.frames],
            "times": payload.times,
            "energies": payload.energies,
            "temperatures": payload.temperatures,
            "pressures": payload.pressures,
            "metadata": payload.metadata,
        }
    elif isinstance(payload, Mapping):
        raw = payload

    if raw is None:
        raise exceptions.ParseError(
            f"Dataset 'data' must be a dict or domain container, got "
            f"{type(payload).__name__}."
        )
    return dict(_editor_codegen.to_json_safe(raw))


def _normalize_dataset_entry(
    dataset_id: str,
    entry: Mapping[str, Any],
    *,
    allow_forward_kinds: bool = False,
) -> dict[str, Any]:
    """Validates and normalizes a ``datasets[dataset_id]`` dictionary."""
    _require_nonempty_str(dataset_id, "dataset_id")
    obj = _require_mapping(entry, f"datasets[{dataset_id!r}]")
    kind = _require_nonempty_str(
        obj.get("kind", ""), f"datasets[{dataset_id!r}].kind"
    ).lower()
    if not allow_forward_kinds and kind not in SUPPORTED_DATASET_KINDS:
        allowed = ", ".join(sorted(SUPPORTED_DATASET_KINDS))
        raise exceptions.ParseError(
            f"Unsupported dataset kind {kind!r} for dataset {dataset_id!r}. "
            f"Supported: {allowed}."
        )
    units_raw = obj.get("units", {})
    units = dict(
        _editor_codegen.to_json_safe(
            _require_mapping(units_raw, f"datasets[{dataset_id!r}].units")
        )
    )
    data_dict = _serialize_domain_data_object(obj.get("data", {}))
    return {
        "kind": kind,
        "name": str(obj.get("name", dataset_id)),
        "units": units,
        "provenance": str(obj.get("provenance", "")),
        "data": data_dict,
    }


def _normalize_composition(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalizes the M6-ready ``composition`` layout dictionary."""
    if raw is None:
        return _default_composition()
    obj = _require_mapping(raw, "composition")
    base = _default_composition()
    merged = {**base, **_editor_codegen.to_json_safe(obj)}
    merged["template"] = str(merged.get("template", "single_panel"))
    merged["width_mm"] = float(merged.get("width_mm", 180.0))
    merged["height_mm"] = float(merged.get("height_mm", 120.0))
    for list_key in ("panels", "characters", "annotations"):
        val = merged.get(list_key, [])
        if not isinstance(val, list):
            raise exceptions.ParseError(
                f"composition.{list_key} must be a list."
            )
    return merged


@dataclasses.dataclass
class StudioProject:
    """Versioned ``.xkcdmc.json`` v1.0 multi-workspace Studio project."""

    schema_version: str = PROJECT_SCHEMA_VERSION
    metadata: ProjectMetadata = dataclasses.field(
        default_factory=ProjectMetadata
    )
    theme: ProjectTheme = dataclasses.field(default_factory=ProjectTheme)
    structures: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )
    datasets: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )
    scenes: list[ProjectScene] = dataclasses.field(default_factory=list)
    raster_imports: list[RasterImportAsset] = dataclasses.field(
        default_factory=list
    )
    composition: dict[str, Any] = dataclasses.field(
        default_factory=_default_composition
    )
    gui_only_transforms: list[GuiOnlyTransform] = dataclasses.field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        """Validates schema version and coerces all nested project sections."""
        _, minor = validate_schema_version(self.schema_version)
        self.schema_version = self.schema_version.strip()
        if isinstance(self.metadata, Mapping):
            self.metadata = ProjectMetadata.from_dict(self.metadata)
        if isinstance(self.theme, Mapping):
            self.theme = ProjectTheme.from_dict(self.theme)

        raw_structs = _require_mapping(self.structures, "structures")
        norm_structs: dict[str, dict[str, Any]] = {}
        for sid, s_val in raw_structs.items():
            clean_id = _require_nonempty_str(sid, "structure_id")
            norm_structs[clean_id] = _coerce_structure_session(s_val).to_dict()
        self.structures = norm_structs

        raw_ds = _require_mapping(self.datasets, "datasets")
        norm_ds: dict[str, dict[str, Any]] = {}
        for did, d_val in raw_ds.items():
            clean_did = _require_nonempty_str(did, "dataset_id")
            norm_ds[clean_did] = _normalize_dataset_entry(
                clean_did, d_val, allow_forward_kinds=minor > 0
            )
        self.datasets = norm_ds

        if not isinstance(self.scenes, list):
            raise exceptions.ParseError("Project 'scenes' must be a list.")
        self.scenes = [
            sc if isinstance(sc, ProjectScene) else ProjectScene.from_dict(sc)
            for sc in self.scenes
        ]

        if not isinstance(self.raster_imports, list):
            raise exceptions.ParseError(
                "Project 'raster_imports' must be a list."
            )
        self.raster_imports = [
            ra
            if isinstance(ra, RasterImportAsset)
            else RasterImportAsset.from_dict(ra)
            for ra in self.raster_imports
        ]

        self.composition = _normalize_composition(self.composition)

        if not isinstance(self.gui_only_transforms, list):
            raise exceptions.ParseError(
                "Project 'gui_only_transforms' must be a list."
            )
        self.gui_only_transforms = [
            gt
            if isinstance(gt, GuiOnlyTransform)
            else GuiOnlyTransform.from_dict(gt)
            for gt in self.gui_only_transforms
        ]

    def get_structure_session(
        self, structure_id: str
    ) -> editor.StructureSession:
        """Reconstructs ``StructureSession`` (with history) by ID."""
        if structure_id not in self.structures:
            raise exceptions.StructureError(
                f"Unknown structure_id {structure_id!r} in StudioProject."
            )
        return _coerce_structure_session(self.structures[structure_id])

    def add_structure_session(
        self,
        structure_id: str,
        session: (
            editor.StructureSession | structure.AtomsData | Mapping[str, Any]
        ),
    ) -> editor.StructureSession:
        """Adds or updates a structure session under ``structure_id``."""
        clean_id = _require_nonempty_str(structure_id, "structure_id")
        coerced = _coerce_structure_session(session)
        self.structures[clean_id] = coerced.to_dict()
        return coerced

    def add_dataset(
        self,
        dataset_id: str,
        kind: str | Mapping[str, Any] = "",
        data: Any = None,
        *,
        name: str = "",
        units: Mapping[str, str] | None = None,
        provenance: str = "",
    ) -> dict[str, Any]:
        """Registers a typed 2D scientific dataset under ``dataset_id``."""
        clean_id = _require_nonempty_str(dataset_id, "dataset_id")
        _, minor = validate_schema_version(self.schema_version)
        if isinstance(kind, Mapping) and data is None:
            entry = dict(kind)
        else:
            entry = {
                "kind": str(kind),
                "name": name or clean_id,
                "units": dict(units or {}),
                "provenance": provenance,
                "data": {} if data is None else data,
            }
        normalized = _normalize_dataset_entry(
            clean_id, entry, allow_forward_kinds=minor > 0
        )
        self.datasets[clean_id] = normalized
        return normalized

    def add_scene(
        self,
        scene: ProjectScene | Mapping[str, Any] | str,
        *,
        kind: str = "plot_2d",
        title: str = "",
        source_id: str = "",
        plot_type: str = "",
        params: Mapping[str, Any] | None = None,
        preserve_physical_scale: bool = True,
    ) -> ProjectScene:
        """Appends or updates a scientific ``ProjectScene`` by ID."""
        if isinstance(scene, ProjectScene):
            node = scene
        elif isinstance(scene, Mapping):
            node = ProjectScene.from_dict(scene)
        else:
            node = ProjectScene(
                scene_id=str(scene),
                kind=kind,
                title=title,
                source_id=source_id,
                plot_type=plot_type,
                params=dict(params or {}),
                preserve_physical_scale=preserve_physical_scale,
            )
        for idx, existing in enumerate(self.scenes):
            if existing.scene_id == node.scene_id:
                self.scenes[idx] = node
                return node
        self.scenes.append(node)
        return node

    def add_raster_import(
        self, asset: RasterImportAsset | Mapping[str, Any]
    ) -> RasterImportAsset:
        """Appends a locked-aspect flattened external ``RasterImportAsset``."""
        node = (
            asset
            if isinstance(asset, RasterImportAsset)
            else RasterImportAsset.from_dict(asset)
        )
        self.raster_imports.append(node)
        return node

    def add_gui_only_transform(
        self, transform: GuiOnlyTransform | Mapping[str, Any]
    ) -> GuiOnlyTransform:
        """Appends an explicit non-API ``GuiOnlyTransform`` provenance note."""
        node = (
            transform
            if isinstance(transform, GuiOnlyTransform)
            else GuiOnlyTransform.from_dict(transform)
        )
        self.gui_only_transforms.append(node)
        return node

    def to_dict(self) -> dict[str, Any]:
        """Serializes the full project into the ``.xkcdmc.json`` v1.0 dict."""
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "theme": self.theme.to_dict(),
            "structures": _editor_codegen.to_json_safe(self.structures),
            "datasets": _editor_codegen.to_json_safe(self.datasets),
            "scenes": [sc.to_dict() for sc in self.scenes],
            "raster_imports": [ra.to_dict() for ra in self.raster_imports],
            "composition": _normalize_composition(self.composition),
            "gui_only_transforms": [
                gt.to_dict() for gt in self.gui_only_transforms
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serializes the project to a formatted ``.xkcdmc.json`` string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StudioProject:
        """Validates and reconstructs a ``StudioProject`` from a dictionary."""
        obj = _require_mapping(data, "root")
        if "schema_version" not in obj:
            raise exceptions.ParseError(
                "Serialized .xkcdmc.json project requires 'schema_version'."
            )
        ver = obj["schema_version"]
        validate_schema_version(ver)
        return cls(
            schema_version=str(ver).strip(),
            metadata=ProjectMetadata.from_dict(obj.get("metadata", {})),
            theme=ProjectTheme.from_dict(obj.get("theme", {})),
            structures=dict(
                _require_mapping(obj.get("structures", {}), "structures")
            ),
            datasets=dict(
                _require_mapping(obj.get("datasets", {}), "datasets")
            ),
            scenes=list(obj.get("scenes", [])),
            raster_imports=list(obj.get("raster_imports", [])),
            composition=_normalize_composition(obj.get("composition")),
            gui_only_transforms=list(obj.get("gui_only_transforms", [])),
        )

    @classmethod
    def from_json(cls, text: str) -> StudioProject:
        """Parses and validates a ``StudioProject`` from a JSON string."""
        if not isinstance(text, str):
            raise exceptions.ParseError(
                "StudioProject.from_json requires a JSON string."
            )
        byte_len = len(text.encode("utf-8"))
        limit = _limits.max_file_bytes()
        if byte_len > limit:
            raise exceptions.ParseError(
                f"Project JSON payload ({byte_len} bytes) exceeds parser "
                f"limit {limit} bytes (override with XM_MAX_FILE_BYTES)."
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise exceptions.ParseError(
                f"Invalid .xkcdmc.json syntax: {exc}"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise exceptions.ParseError(
                ".xkcdmc.json root must be a JSON object."
            )
        return cls.from_dict(parsed)

    def to_python_code(self, *, emit_warnings: bool = True) -> str:
        """Generates a PEP-8 ``<= 80``-col Python script for this project."""
        return _project_codegen.project_to_python(
            self, emit_warnings=emit_warnings
        )


def save_project(
    project: StudioProject,
    path: str | pathlib.Path,
) -> pathlib.Path:
    """Writes ``project`` to disk as a UTF-8 ``.xkcdmc.json`` file.

    Args:
      project: ``StudioProject`` instance to serialize.
      path: Destination file path (typically ending in ``.xkcdmc.json``).

    Returns:
      ``pathlib.Path`` pointing to the written project file.
    """
    if not isinstance(project, StudioProject):
        raise TypeError("save_project requires a StudioProject instance.")
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(project.to_json(indent=2) + "\n", encoding="utf-8")
    return out


def load_project(
    source: str | pathlib.Path | Mapping[str, Any],
) -> StudioProject:
    """Loads and validates a ``StudioProject`` from path, JSON text, or dict.

    Enforces ``_limits.check_file_size`` (``XM_MAX_FILE_BYTES``) prior to
    reading from disk.

    Args:
      source: Path to a ``.xkcdmc.json`` file, raw JSON string, or dictionary.

    Returns:
      Validated ``StudioProject`` instance.
    """
    if isinstance(source, Mapping):
        return StudioProject.from_dict(source)
    if isinstance(source, str) and source.lstrip().startswith("{"):
        return StudioProject.from_json(source)
    path = pathlib.Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Project file not found: {path}")
    _limits.check_file_size(path)
    return StudioProject.from_json(path.read_text(encoding="utf-8"))
