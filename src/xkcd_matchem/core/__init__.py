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
"""Core data models and scientific geometry/bonding/editing algorithms."""

from __future__ import annotations

from xkcd_matchem.core import _solvers_relocated
from xkcd_matchem.core import bonding
from xkcd_matchem.core import brillouin
from xkcd_matchem.core import builders
from xkcd_matchem.core import defects
from xkcd_matchem.core import editor
from xkcd_matchem.core import electrochem_thermo
from xkcd_matchem.core import electronic
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import isosurface
from xkcd_matchem.core import kinetics
from xkcd_matchem.core import neighbors
from xkcd_matchem.core import relax
from xkcd_matchem.core import spectroscopy
from xkcd_matchem.core import structure
from xkcd_matchem.core import symmetry
from xkcd_matchem.core import trajectory
from xkcd_matchem.core import units
from xkcd_matchem.core import wulff


__all__ = [
    "INTERNAL_UNITS",
    "ArrheniusFitResult",
    "AtomsData",
    "BandGapResult",
    "BandStructure",
    "Bond",
    "BrillouinFacet",
    "BrillouinZone",
    "Camera",
    "CohpData",
    "CoordinationPolyhedron",
    "DensityOfStates",
    "DisorderRealizationReport",
    "DopingReport",
    "EOSFitResult",
    "EditOperation",
    "EyringFitResult",
    "HydrogenBond",
    "InterstitialCandidate",
    "IsosurfaceMesh",
    "KineticsODEResult",
    "MatchemError",
    "MolecularOrbitals",
    "NeighborHit",
    "OptionalDependencyError",
    "ParseError",
    "Peak",
    "PhononBandStructure",
    "PhononThermoResult",
    "PourbaixDiagramResult",
    "PourbaixSpecies",
    "RandlesFitResult",
    "RelaxationReport",
    "ScientificProvenance",
    "SessionDiffSummary",
    "SlabTermination",
    "Spectrum",
    "StructureError",
    "StructureSession",
    "StructureValidationReport",
    "StyleError",
    "SymmetryDataset",
    "Trajectory",
    "UnsupportedFormatError",
    "VolumetricGrid",
    "WulffFacet",
    "WulffShape",
    "add_atom",
    "analyze_symmetry",
    "apply_dislocation_field",
    "apply_edit_operation",
    "apply_strain",
    "atoms_from_dict",
    "atoms_to_dict",
    "birch_murnaghan_energy",
    "birch_murnaghan_pressure",
    "broaden_peaks",
    "build_coherent_interface",
    "build_mirror_twin_boundary",
    "build_slab",
    "cell_vectors_from_parameters",
    "compute_brillouin_zone",
    "compute_phonon_thermodynamics",
    "compute_pourbaix_diagram",
    "compute_randles_eis",
    "compute_shirley_background",
    "compute_tetrahedral_order",
    "compute_wulff_shape",
    "compute_xrd",
    "convert_energy",
    "convert_pressure",
    "convert_time",
    "create_antisite",
    "create_defect_complex",
    "create_interstitial",
    "create_stacking_fault",
    "create_vacancy",
    "crystal_field_levels",
    "dope_sublattice",
    "enumerate_slab_terminations",
    "expand_nmr_multiplet",
    "extract_isosurface",
    "fill_crystal_field_orbitals",
    "find_coordination_polyhedra",
    "find_interstitial_sites",
    "find_periodic_neighbors",
    "find_primitive_cell",
    "fit_arrhenius",
    "fit_birch_murnaghan",
    "fit_eyring",
    "fit_randles_eis",
    "infer_bond_orders",
    "infer_bonds",
    "infer_hbonds",
    "make_supercell",
    "miller_plane_polygon",
    "minimum_image_vector",
    "niggli_reduce",
    "project_points",
    "realize_disordered_supercell",
    "relax_structure",
    "remove_sites",
    "rotation_matrix",
    "set_cell",
    "set_positions",
    "set_selective_dynamics",
    "solve_kinetics_ode",
    "standardize_cell",
    "substitute_sites",
    "transform_sites",
    "unit_cell_edges",
    "validate_structure",
]

INTERNAL_UNITS = units.INTERNAL_UNITS
ArrheniusFitResult = kinetics.ArrheniusFitResult
AtomsData = structure.AtomsData
BandGapResult = electronic.BandGapResult
BandStructure = electronic.BandStructure
Bond = structure.Bond
BrillouinFacet = brillouin.BrillouinFacet
BrillouinZone = brillouin.BrillouinZone
Camera = geometry.Camera
CohpData = electronic.CohpData
CoordinationPolyhedron = bonding.CoordinationPolyhedron
DensityOfStates = electronic.DensityOfStates
DisorderRealizationReport = builders.DisorderRealizationReport
DopingReport = builders.DopingReport
EOSFitResult = wulff.EOSFitResult
EditOperation = editor.EditOperation
EyringFitResult = kinetics.EyringFitResult
HydrogenBond = bonding.HydrogenBond
InterstitialCandidate = defects.InterstitialCandidate
IsosurfaceMesh = isosurface.IsosurfaceMesh
KineticsODEResult = kinetics.KineticsODEResult
MatchemError = exceptions.MatchemError
MolecularOrbitals = electronic.MolecularOrbitals
NeighborHit = neighbors.NeighborHit
OptionalDependencyError = exceptions.OptionalDependencyError
ParseError = exceptions.ParseError
Peak = spectroscopy.Peak
PhononBandStructure = electronic.PhononBandStructure
PhononThermoResult = electrochem_thermo.PhononThermoResult
PourbaixDiagramResult = electrochem_thermo.PourbaixDiagramResult
PourbaixSpecies = electrochem_thermo.PourbaixSpecies
RandlesFitResult = electrochem_thermo.RandlesFitResult
RelaxationReport = relax.RelaxationReport
ScientificProvenance = units.ScientificProvenance
SessionDiffSummary = editor.SessionDiffSummary
SlabTermination = builders.SlabTermination
Spectrum = spectroscopy.Spectrum
StructureError = exceptions.StructureError
StructureSession = editor.StructureSession
StructureValidationReport = defects.StructureValidationReport
StyleError = exceptions.StyleError
SymmetryDataset = symmetry.SymmetryDataset
Trajectory = trajectory.Trajectory
UnsupportedFormatError = exceptions.UnsupportedFormatError
VolumetricGrid = electronic.VolumetricGrid
WulffFacet = wulff.WulffFacet
WulffShape = wulff.WulffShape
add_atom = editor.add_atom
analyze_symmetry = symmetry.analyze_symmetry
apply_dislocation_field = defects.apply_dislocation_field
apply_edit_operation = editor.apply_edit_operation
apply_strain = builders.apply_strain
atoms_from_dict = editor.atoms_from_dict
atoms_to_dict = editor.atoms_to_dict
birch_murnaghan_energy = wulff.birch_murnaghan_energy
birch_murnaghan_pressure = wulff.birch_murnaghan_pressure
broaden_peaks = spectroscopy.broaden_peaks
build_coherent_interface = defects.build_coherent_interface
build_mirror_twin_boundary = defects.build_mirror_twin_boundary
build_slab = builders.build_slab
cell_vectors_from_parameters = geometry.cell_vectors_from_parameters
compute_brillouin_zone = brillouin.compute_brillouin_zone
compute_phonon_thermodynamics = electrochem_thermo.compute_phonon_thermodynamics
compute_pourbaix_diagram = electrochem_thermo.compute_pourbaix_diagram
compute_randles_eis = electrochem_thermo.compute_randles_eis
compute_shirley_background = _solvers_relocated.compute_shirley_background
compute_tetrahedral_order = trajectory.compute_tetrahedral_order
compute_wulff_shape = wulff.compute_wulff_shape
compute_xrd = spectroscopy.compute_xrd
convert_energy = units.convert_energy
convert_pressure = units.convert_pressure
convert_time = units.convert_time
create_antisite = defects.create_antisite
create_defect_complex = defects.create_defect_complex
create_interstitial = defects.create_interstitial
create_stacking_fault = defects.create_stacking_fault
create_vacancy = defects.create_vacancy
crystal_field_levels = _solvers_relocated.crystal_field_levels
dope_sublattice = builders.dope_sublattice
enumerate_slab_terminations = builders.enumerate_slab_terminations
expand_nmr_multiplet = _solvers_relocated.expand_nmr_multiplet
extract_isosurface = isosurface.extract_isosurface
fill_crystal_field_orbitals = _solvers_relocated.fill_crystal_field_orbitals
find_coordination_polyhedra = bonding.find_coordination_polyhedra
find_interstitial_sites = defects.find_interstitial_sites
find_periodic_neighbors = neighbors.find_periodic_neighbors
find_primitive_cell = symmetry.find_primitive_cell
fit_arrhenius = kinetics.fit_arrhenius
fit_birch_murnaghan = wulff.fit_birch_murnaghan
fit_eyring = kinetics.fit_eyring
fit_randles_eis = electrochem_thermo.fit_randles_eis
infer_bond_orders = bonding.infer_bond_orders
infer_bonds = bonding.infer_bonds
infer_hbonds = bonding.infer_hbonds
make_supercell = builders.make_supercell
miller_plane_polygon = geometry.miller_plane_polygon
minimum_image_vector = geometry.minimum_image_vector
niggli_reduce = symmetry.niggli_reduce
project_points = geometry.project_points
realize_disordered_supercell = builders.realize_disordered_supercell
relax_structure = relax.relax_structure
remove_sites = editor.remove_sites
rotation_matrix = geometry.rotation_matrix
set_cell = builders.set_cell
set_positions = editor.set_positions
set_selective_dynamics = editor.set_selective_dynamics
solve_kinetics_ode = kinetics.solve_kinetics_ode
standardize_cell = symmetry.standardize_cell
substitute_sites = builders.substitute_sites
transform_sites = builders.transform_sites
unit_cell_edges = geometry.unit_cell_edges
validate_structure = defects.validate_structure
