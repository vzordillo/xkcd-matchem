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
"""xkcd-style visualization suite for chemistry and materials science."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from xkcd_matchem import _version


if TYPE_CHECKING:
    from xkcd_matchem import core
    from xkcd_matchem import data
    from xkcd_matchem import io
    from xkcd_matchem import layout
    from xkcd_matchem import plots
    from xkcd_matchem import render
    from xkcd_matchem import style
    from xkcd_matchem.io.native import cif
    from xkcd_matchem.io.native import lobster
    from xkcd_matchem.io.native import phonopy
    from xkcd_matchem.io.native import vasp

    ArrheniusFitResult = core.ArrheniusFitResult
    AtomsData = core.AtomsData
    BACKGROUND_STYLES = style.BACKGROUND_STYLES
    Badge = layout.Badge
    BandGapResult = core.BandGapResult
    BandStructure = core.BandStructure
    Board = layout.Board
    Bond = core.Bond
    BrillouinFacet = core.BrillouinFacet
    BrillouinZone = core.BrillouinZone
    CODATA2022 = data.CODATA2022
    CROMER_MANN_TABLE = data.CROMER_MANN_TABLE
    Camera = core.Camera
    Card = layout.Card
    CharacterSpec = render.CharacterSpec
    CohpData = core.CohpData
    ComicPanel = layout.ComicPanel
    ComicStrip = layout.ComicStrip
    ConferencePosterLayout = layout.ConferencePosterLayout
    Container = layout.Container
    CoordinationPolyhedron = core.CoordinationPolyhedron
    DensityOfStates = core.DensityOfStates
    DisorderRealizationReport = core.DisorderRealizationReport
    DopingReport = core.DopingReport
    ELEMENTS_BY_SYMBOL = data.ELEMENTS_BY_SYMBOL
    ELEMENTS_BY_Z = data.ELEMENTS_BY_Z
    EditOperation = core.EditOperation
    ElementRecord = data.ElementRecord
    ExplainerStep = layout.ExplainerStep
    ExportFidelityReport = io.ExportFidelityReport
    ExportWarning = io.ExportWarning
    EyringFitResult = core.EyringFitResult
    GraphicalAbstractLayout = layout.GraphicalAbstractLayout
    GuiOnlyTransform = io.GuiOnlyTransform
    HydrogenBond = core.HydrogenBond
    INTERNAL_UNITS = core.INTERNAL_UNITS
    InteractiveView = render.InteractiveView
    InterstitialCandidate = core.InterstitialCandidate
    IsosurfaceMesh = core.IsosurfaceMesh
    IsotropicCharacterTransform = render.IsotropicCharacterTransform
    KineticsODEResult = core.KineticsODEResult
    LayoutAuditReport = style.LayoutAuditReport
    MatchemError = core.MatchemError
    MechanismComicLayout = layout.MechanismComicLayout
    MolecularOrbitals = core.MolecularOrbitals
    NeighborHit = core.NeighborHit
    OKABE_ITO = style.OKABE_ITO
    OptionalDependencyError = core.OptionalDependencyError
    PRESETS = style.PRESETS
    ParseError = core.ParseError
    Peak = core.Peak
    PhononBandStructure = core.PhononBandStructure
    PhononThermoResult = core.PhononThermoResult
    PourbaixDiagramResult = core.PourbaixDiagramResult
    PourbaixSpecies = core.PourbaixSpecies
    ProjectMetadata = io.ProjectMetadata
    ProjectReproducibilityWarning = io.ProjectReproducibilityWarning
    ProjectScene = io.ProjectScene
    ProjectTheme = io.ProjectTheme
    RandlesFitResult = core.RandlesFitResult
    RasterImportAsset = io.RasterImportAsset
    RelaxationReport = core.RelaxationReport
    RenderedCharacterMPL = render.RenderedCharacterMPL
    RoutedSpeechCalloutMPL = render.RoutedSpeechCalloutMPL
    SCENE_BACKDROP_KINDS = layout.SCENE_BACKDROP_KINDS
    SHADE_STYLES = style.SHADE_STYLES
    ScatteringCoeffs = data.ScatteringCoeffs
    ScientificProvenance = core.ScientificProvenance
    ScrollCard = layout.ScrollCard
    SessionDiffSummary = core.SessionDiffSummary
    SlabTermination = core.SlabTermination
    SolvedCharacterRig = render.SolvedCharacterRig
    SpaceGroupInfo = data.SpaceGroupInfo
    Spectrum = core.Spectrum
    StrokeHierarchy = style.StrokeHierarchy
    StructureError = core.StructureError
    StructureSession = core.StructureSession
    StructureValidationReport = core.StructureValidationReport
    StudioProject = io.StudioProject
    StyleError = core.StyleError
    SymmetryDataset = core.SymmetryDataset
    TalkSlideLayout = layout.TalkSlideLayout
    ThemePreset = style.ThemePreset
    Trajectory = core.Trajectory
    UnsupportedFormatError = core.UnsupportedFormatError
    VisualFingerprint = style.VisualFingerprint
    VolumetricGrid = core.VolumetricGrid
    WulffFacet = core.WulffFacet
    WulffShape = core.WulffShape
    add_atom = core.add_atom
    analyze_symmetry = core.analyze_symmetry
    animate_isosurface = plots.animate_isosurface
    animate_orbit = plots.animate_orbit
    animate_trajectory = plots.animate_trajectory
    annotate_angle = render.annotate_angle
    annotate_distance = render.annotate_distance
    apply_background_grid = style.apply_background_grid
    apply_dislocation_field = core.apply_dislocation_field
    apply_edit_operation = core.apply_edit_operation
    apply_strain = core.apply_strain
    assess_export_fidelity = io.assess_export_fidelity
    atomic_form_factor = data.atomic_form_factor
    atoms_from_dict = core.atoms_from_dict
    atoms_to_dict = core.atoms_to_dict
    audit_figure_layout = style.audit_figure_layout
    avoid_text_overlaps = style.avoid_text_overlaps
    broaden_peaks = core.broaden_peaks
    build_coherent_interface = core.build_coherent_interface
    build_mirror_twin_boundary = core.build_mirror_twin_boundary
    build_slab = core.build_slab
    clear_background_grid = style.clear_background_grid
    compute_background_grid_coords = style.compute_background_grid_coords
    compute_brillouin_zone = core.compute_brillouin_zone
    compute_phonon_thermodynamics = core.compute_phonon_thermodynamics
    compute_pourbaix_diagram = core.compute_pourbaix_diagram
    compute_randles_eis = core.compute_randles_eis
    compute_scroll_max_chars = layout.compute_scroll_max_chars
    compute_shirley_background = core.compute_shirley_background
    compute_tetrahedral_order = core.compute_tetrahedral_order
    compute_wulff_shape = core.compute_wulff_shape
    compute_xrd = core.compute_xrd
    convert_energy = core.convert_energy
    convert_pressure = core.convert_pressure
    convert_time = core.convert_time
    create_antisite = core.create_antisite
    create_computational_workflow_comic = (
        layout.create_computational_workflow_comic
    )
    create_concept_explainer = layout.create_concept_explainer
    create_conference_poster = layout.create_conference_poster
    create_defect_complex = core.create_defect_complex
    create_graphical_abstract = layout.create_graphical_abstract
    create_interstitial = core.create_interstitial
    create_lab_workflow_storyboard = layout.create_lab_workflow_storyboard
    create_mechanism_comic = layout.create_mechanism_comic
    create_stacking_fault = core.create_stacking_fault
    create_storyboard = layout.create_storyboard
    create_talk_slide = layout.create_talk_slide
    create_vacancy = core.create_vacancy
    create_vertical_explainer = layout.create_vertical_explainer
    crystal_field_levels = core.crystal_field_levels
    dope_sublattice = core.dope_sublattice
    draw_callout = render.draw_callout
    draw_crystal_axes = render.draw_crystal_axes
    draw_curved_arrow = render.draw_curved_arrow
    draw_defect_site = render.draw_defect_site
    draw_element_badge = render.draw_element_badge
    draw_icon = render.draw_icon
    draw_scene_backdrop = layout.draw_scene_backdrop
    draw_speech_bubble = layout.draw_speech_bubble
    draw_stick_scientist = layout.draw_stick_scientist
    draw_vector_arrow_2d = render.draw_vector_arrow_2d
    ensure_readable_text_color = render.ensure_readable_text_color
    enumerate_slab_terminations = core.enumerate_slab_terminations
    expand_nmr_multiplet = core.expand_nmr_multiplet
    export_character_svg = render.export_character_svg
    export_interactive_html = render.export_interactive_html
    extract_isosurface = core.extract_isosurface
    fetch_xkcd_script = style.fetch_xkcd_script
    figure_visual_fingerprint = style.figure_visual_fingerprint
    fill_crystal_field_orbitals = core.fill_crystal_field_orbitals
    find_coordination_polyhedra = core.find_coordination_polyhedra
    find_interstitial_sites = core.find_interstitial_sites
    find_periodic_neighbors = core.find_periodic_neighbors
    find_primitive_cell = core.find_primitive_cell
    fit_arrhenius = core.fit_arrhenius
    fit_eyring = core.fit_eyring
    fit_randles_eis = core.fit_randles_eis
    from_ase = io.from_ase
    from_cclib = io.from_cclib
    from_mdanalysis = io.from_mdanalysis
    from_mdtraj = io.from_mdtraj
    from_pymatgen = io.from_pymatgen
    from_rdkit = io.from_rdkit
    from_smiles = io.from_smiles
    generate_python_snippet = render.generate_python_snippet
    get_atomic_mass = data.get_atomic_mass
    get_covalent_radius = data.get_covalent_radius
    get_default_font = style.get_default_font
    get_element = data.get_element
    get_element_color = style.get_element_color
    get_jmol_color = data.get_jmol_color
    get_palette = style.get_palette
    get_sample_path = data.get_sample_path
    get_space_group_info = data.get_space_group_info
    get_vdw_radius = data.get_vdw_radius
    infer_bond_orders = core.infer_bond_orders
    infer_bonds = core.infer_bonds
    infer_hbonds = core.infer_hbonds
    is_dark_color = render.is_dark_color
    list_background_styles = style.list_background_styles
    list_characters = render.list_characters
    list_element_palettes = style.list_element_palettes
    list_expressions = render.list_expressions
    list_formats = io.list_formats
    list_icons = render.list_icons
    list_poses = render.list_poses
    list_presets = style.list_presets
    list_props = render.list_props
    list_samples = data.list_samples
    list_shade_styles = style.list_shade_styles
    load = io.load
    load_project = io.load_project
    load_sample = io.load_sample
    load_storytelling_catalog = render.load_storytelling_catalog
    load_trajectory = io.load_trajectory
    make_supercell = core.make_supercell
    muted_surface_color = render.muted_surface_color
    niggli_reduce = core.niggli_reduce
    plot_arrhenius = plots.plot_arrhenius
    plot_bands = plots.plot_bands
    plot_bands_dos = plots.plot_bands_dos
    plot_bar_comparison = plots.plot_bar_comparison
    plot_battery_profile = plots.plot_battery_profile
    plot_brillouin_zone = plots.plot_brillouin_zone
    plot_catalytic_cycle = plots.plot_catalytic_cycle
    plot_character_atlas = render.plot_character_atlas
    plot_cohp = plots.plot_cohp
    plot_comic_strip = layout.plot_comic_strip
    plot_coordination = plots.plot_coordination
    plot_crystal = plots.plot_crystal
    plot_crystal_field = plots.plot_crystal_field
    plot_cyclic_voltammetry = plots.plot_cyclic_voltammetry
    plot_defect_formation = plots.plot_defect_formation
    plot_dos = plots.plot_dos
    plot_dqdv = plots.plot_dqdv
    plot_eis = plots.plot_eis
    plot_eos = plots.plot_eos
    plot_eyring = plots.plot_eyring
    plot_graph_network = plots.plot_graph_network
    plot_histogram = plots.plot_histogram
    plot_icon_sheet = render.plot_icon_sheet
    plot_isosurface = plots.plot_isosurface
    plot_kinetics_ode = plots.plot_kinetics_ode
    plot_md_timeseries = plots.plot_md_timeseries
    plot_mo_diagram = plots.plot_mo_diagram
    plot_molecule = plots.plot_molecule
    plot_msd = plots.plot_msd
    plot_neb = plots.plot_neb
    plot_nmr = plots.plot_nmr
    plot_parity = plots.plot_parity
    plot_periodic_table = plots.plot_periodic_table
    plot_phase_diagram_2d = plots.plot_phase_diagram_2d
    plot_phonon_bands = plots.plot_phonon_bands
    plot_phonon_bands_dos = plots.plot_phonon_bands_dos
    plot_phonon_thermo = plots.plot_phonon_thermo
    plot_pipeline_diagram = plots.plot_pipeline_diagram
    plot_pourbaix = plots.plot_pourbaix
    plot_rdf = plots.plot_rdf
    plot_reaction_profile = plots.plot_reaction_profile
    plot_reaction_scheme = plots.plot_reaction_scheme
    plot_rietveld = plots.plot_rietveld
    plot_rmsd = plots.plot_rmsd
    plot_scroll_card = layout.plot_scroll_card
    plot_slab = plots.plot_slab
    plot_spacegroup_distribution = plots.plot_spacegroup_distribution
    plot_spectrum = plots.plot_spectrum
    plot_structure_graph = plots.plot_structure_graph
    plot_tafel = plots.plot_tafel
    plot_tauc = plots.plot_tauc
    plot_ternary_phase_diagram = plots.plot_ternary_phase_diagram
    plot_volcano = plots.plot_volcano
    plot_volumetric_slice = plots.plot_volumetric_slice
    plot_wulff_shape = plots.plot_wulff_shape
    plot_xps = plots.plot_xps
    plot_xrd = plots.plot_xrd
    project_to_python = io.project_to_python
    read_cif_all = cif.read_cif_all
    read_cohpcar = lobster.read_cohpcar
    read_doscar = vasp.read_doscar
    read_phonopy_bands = phonopy.read_phonopy_bands
    read_procar = vasp.read_procar
    realize_disordered_supercell = core.realize_disordered_supercell
    register_element_palette = style.register_element_palette
    register_font = style.register_font
    register_palette = style.register_palette
    register_preset = style.register_preset
    relax_structure = core.relax_structure
    remove_sites = core.remove_sites
    render_character_mpl = render.render_character_mpl
    render_scroll_list = layout.render_scroll_list
    render_structure_2d = render.render_structure_2d
    render_structure_3d = render.render_structure_3d
    resolve_hatch = style.resolve_hatch
    resolve_ink = render.resolve_ink
    route_character_speech_mpl = render.route_character_speech_mpl
    save = io.save
    save_figure = layout.save_figure
    save_project = io.save_project
    save_structure = io.save_structure
    set_cell = core.set_cell
    set_default_font = style.set_default_font
    set_positions = core.set_positions
    set_selective_dynamics = core.set_selective_dynamics
    shade_between = style.shade_between
    solve_character_kinematics = render.solve_character_kinematics
    solve_kinetics_ode = core.solve_kinetics_ode
    space_group_operations = data.space_group_operations
    spacegroup_to_crystal_system = plots.spacegroup_to_crystal_system
    standardize_cell = core.standardize_cell
    stroke_weights = style.stroke_weights
    style_existing_axes = style.style_existing_axes
    substitute_sites = core.substitute_sites
    to_ase = io.to_ase
    to_pymatgen = io.to_pymatgen
    transform_sites = core.transform_sites
    use_xkcd_script = style.use_xkcd_script
    validate_structure = core.validate_structure
    view_structure = render.view_structure
    visual_similarity = style.visual_similarity
    wrap_scroll_text = layout.wrap_scroll_text
    write_cif = io.write_cif
    write_poscar = io.write_poscar
    write_xyz = io.write_xyz
    xkcd_style = style.xkcd_style

__version__ = _version.__version__

__all__ = [
    "ArrheniusFitResult",
    "AtomsData",
    "BACKGROUND_STYLES",
    "Badge",
    "BandGapResult",
    "BandStructure",
    "Board",
    "Bond",
    "BrillouinFacet",
    "BrillouinZone",
    "CODATA2022",
    "CROMER_MANN_TABLE",
    "Camera",
    "Card",
    "CharacterSpec",
    "CohpData",
    "ComicPanel",
    "ComicStrip",
    "ConferencePosterLayout",
    "Container",
    "CoordinationPolyhedron",
    "DensityOfStates",
    "DisorderRealizationReport",
    "DopingReport",
    "ELEMENTS_BY_SYMBOL",
    "ELEMENTS_BY_Z",
    "EditOperation",
    "ElementRecord",
    "ExplainerStep",
    "ExportFidelityReport",
    "ExportWarning",
    "EyringFitResult",
    "GraphicalAbstractLayout",
    "GuiOnlyTransform",
    "HydrogenBond",
    "INTERNAL_UNITS",
    "InteractiveView",
    "InterstitialCandidate",
    "IsosurfaceMesh",
    "IsotropicCharacterTransform",
    "KineticsODEResult",
    "LayoutAuditReport",
    "MatchemError",
    "MechanismComicLayout",
    "MolecularOrbitals",
    "NeighborHit",
    "OKABE_ITO",
    "OptionalDependencyError",
    "PRESETS",
    "ParseError",
    "Peak",
    "PhononBandStructure",
    "PhononThermoResult",
    "PourbaixDiagramResult",
    "PourbaixSpecies",
    "ProjectMetadata",
    "ProjectReproducibilityWarning",
    "ProjectScene",
    "ProjectTheme",
    "RandlesFitResult",
    "RasterImportAsset",
    "RelaxationReport",
    "RenderedCharacterMPL",
    "RoutedSpeechCalloutMPL",
    "SCENE_BACKDROP_KINDS",
    "SHADE_STYLES",
    "ScatteringCoeffs",
    "ScientificProvenance",
    "ScrollCard",
    "SessionDiffSummary",
    "SlabTermination",
    "SolvedCharacterRig",
    "SpaceGroupInfo",
    "Spectrum",
    "StrokeHierarchy",
    "StructureError",
    "StructureSession",
    "StructureValidationReport",
    "StudioProject",
    "StyleError",
    "SymmetryDataset",
    "TalkSlideLayout",
    "ThemePreset",
    "Trajectory",
    "UnsupportedFormatError",
    "VisualFingerprint",
    "VolumetricGrid",
    "WulffFacet",
    "WulffShape",
    "__version__",
    "add_atom",
    "analyze_symmetry",
    "animate_isosurface",
    "animate_orbit",
    "animate_trajectory",
    "annotate_angle",
    "annotate_distance",
    "apply_background_grid",
    "apply_dislocation_field",
    "apply_edit_operation",
    "apply_strain",
    "assess_export_fidelity",
    "atomic_form_factor",
    "atoms_from_dict",
    "atoms_to_dict",
    "audit_figure_layout",
    "avoid_text_overlaps",
    "broaden_peaks",
    "build_coherent_interface",
    "build_mirror_twin_boundary",
    "build_slab",
    "clear_background_grid",
    "compute_background_grid_coords",
    "compute_brillouin_zone",
    "compute_phonon_thermodynamics",
    "compute_pourbaix_diagram",
    "compute_randles_eis",
    "compute_scroll_max_chars",
    "compute_shirley_background",
    "compute_tetrahedral_order",
    "compute_wulff_shape",
    "compute_xrd",
    "convert_energy",
    "convert_pressure",
    "convert_time",
    "core",
    "create_antisite",
    "create_computational_workflow_comic",
    "create_concept_explainer",
    "create_conference_poster",
    "create_defect_complex",
    "create_graphical_abstract",
    "create_interstitial",
    "create_lab_workflow_storyboard",
    "create_mechanism_comic",
    "create_stacking_fault",
    "create_storyboard",
    "create_talk_slide",
    "create_vacancy",
    "create_vertical_explainer",
    "crystal_field_levels",
    "data",
    "dope_sublattice",
    "draw_callout",
    "draw_crystal_axes",
    "draw_curved_arrow",
    "draw_defect_site",
    "draw_element_badge",
    "draw_icon",
    "draw_scene_backdrop",
    "draw_speech_bubble",
    "draw_stick_scientist",
    "draw_vector_arrow_2d",
    "ensure_readable_text_color",
    "enumerate_slab_terminations",
    "expand_nmr_multiplet",
    "export_character_svg",
    "export_interactive_html",
    "extract_isosurface",
    "fetch_xkcd_script",
    "figure_visual_fingerprint",
    "fill_crystal_field_orbitals",
    "find_coordination_polyhedra",
    "find_interstitial_sites",
    "find_periodic_neighbors",
    "find_primitive_cell",
    "fit_arrhenius",
    "fit_eyring",
    "fit_randles_eis",
    "from_ase",
    "from_cclib",
    "from_mdanalysis",
    "from_mdtraj",
    "from_pymatgen",
    "from_rdkit",
    "from_smiles",
    "generate_python_snippet",
    "get_atomic_mass",
    "get_covalent_radius",
    "get_default_font",
    "get_element",
    "get_element_color",
    "get_jmol_color",
    "get_palette",
    "get_sample_path",
    "get_space_group_info",
    "get_vdw_radius",
    "infer_bond_orders",
    "infer_bonds",
    "infer_hbonds",
    "io",
    "is_dark_color",
    "layout",
    "list_background_styles",
    "list_characters",
    "list_element_palettes",
    "list_expressions",
    "list_formats",
    "list_icons",
    "list_poses",
    "list_presets",
    "list_props",
    "list_samples",
    "list_shade_styles",
    "load",
    "load_project",
    "load_sample",
    "load_storytelling_catalog",
    "load_trajectory",
    "make_supercell",
    "muted_surface_color",
    "niggli_reduce",
    "plot_arrhenius",
    "plot_bands",
    "plot_bands_dos",
    "plot_bar_comparison",
    "plot_battery_profile",
    "plot_brillouin_zone",
    "plot_catalytic_cycle",
    "plot_character_atlas",
    "plot_cohp",
    "plot_comic_strip",
    "plot_coordination",
    "plot_crystal",
    "plot_crystal_field",
    "plot_cyclic_voltammetry",
    "plot_defect_formation",
    "plot_dos",
    "plot_dqdv",
    "plot_eis",
    "plot_eos",
    "plot_eyring",
    "plot_graph_network",
    "plot_histogram",
    "plot_icon_sheet",
    "plot_isosurface",
    "plot_kinetics_ode",
    "plot_md_timeseries",
    "plot_mo_diagram",
    "plot_molecule",
    "plot_msd",
    "plot_neb",
    "plot_nmr",
    "plot_parity",
    "plot_periodic_table",
    "plot_phase_diagram_2d",
    "plot_phonon_bands",
    "plot_phonon_bands_dos",
    "plot_phonon_thermo",
    "plot_pipeline_diagram",
    "plot_pourbaix",
    "plot_rdf",
    "plot_reaction_profile",
    "plot_reaction_scheme",
    "plot_rietveld",
    "plot_rmsd",
    "plot_scroll_card",
    "plot_slab",
    "plot_spacegroup_distribution",
    "plot_spectrum",
    "plot_structure_graph",
    "plot_tafel",
    "plot_tauc",
    "plot_ternary_phase_diagram",
    "plot_volcano",
    "plot_volumetric_slice",
    "plot_wulff_shape",
    "plot_xps",
    "plot_xrd",
    "plots",
    "project_to_python",
    "read_cif_all",
    "read_cohpcar",
    "read_doscar",
    "read_phonopy_bands",
    "read_procar",
    "realize_disordered_supercell",
    "register_element_palette",
    "register_font",
    "register_palette",
    "register_preset",
    "relax_structure",
    "remove_sites",
    "render",
    "render_character_mpl",
    "render_scroll_list",
    "render_structure_2d",
    "render_structure_3d",
    "resolve_hatch",
    "resolve_ink",
    "route_character_speech_mpl",
    "save",
    "save_figure",
    "save_project",
    "save_structure",
    "set_cell",
    "set_default_font",
    "set_positions",
    "set_selective_dynamics",
    "shade_between",
    "solve_character_kinematics",
    "solve_kinetics_ode",
    "space_group_operations",
    "spacegroup_to_crystal_system",
    "standardize_cell",
    "stroke_weights",
    "style",
    "style_existing_axes",
    "substitute_sites",
    "to_ase",
    "to_pymatgen",
    "transform_sites",
    "use_xkcd_script",
    "validate_structure",
    "view_structure",
    "visual_similarity",
    "wrap_scroll_text",
    "write_cif",
    "write_poscar",
    "write_xyz",
    "xkcd_style",
]

_SUBMODULES = frozenset(
    {"core", "data", "io", "layout", "plots", "render", "style"}
)

_CORE = "xkcd_matchem.core"
_DATA = "xkcd_matchem.data"
_IO = "xkcd_matchem.io"
_LAYOUT = "xkcd_matchem.layout"
_PLOTS = "xkcd_matchem.plots"
_RENDER = "xkcd_matchem.render"
_STYLE = "xkcd_matchem.style"
_NATIVE_CIF = "xkcd_matchem.io.native.cif"
_NATIVE_LOBSTER = "xkcd_matchem.io.native.lobster"
_NATIVE_PHONOPY = "xkcd_matchem.io.native.phonopy"
_NATIVE_VASP = "xkcd_matchem.io.native.vasp"

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "ArrheniusFitResult": (_CORE, "ArrheniusFitResult"),
    "AtomsData": (_CORE, "AtomsData"),
    "BACKGROUND_STYLES": (_STYLE, "BACKGROUND_STYLES"),
    "Badge": (_LAYOUT, "Badge"),
    "BandGapResult": (_CORE, "BandGapResult"),
    "BandStructure": (_CORE, "BandStructure"),
    "Board": (_LAYOUT, "Board"),
    "Bond": (_CORE, "Bond"),
    "BrillouinFacet": (_CORE, "BrillouinFacet"),
    "BrillouinZone": (_CORE, "BrillouinZone"),
    "CODATA2022": (_DATA, "CODATA2022"),
    "CROMER_MANN_TABLE": (_DATA, "CROMER_MANN_TABLE"),
    "Camera": (_CORE, "Camera"),
    "Card": (_LAYOUT, "Card"),
    "CharacterSpec": (_RENDER, "CharacterSpec"),
    "CohpData": (_CORE, "CohpData"),
    "ComicPanel": (_LAYOUT, "ComicPanel"),
    "ComicStrip": (_LAYOUT, "ComicStrip"),
    "ConferencePosterLayout": (_LAYOUT, "ConferencePosterLayout"),
    "Container": (_LAYOUT, "Container"),
    "CoordinationPolyhedron": (_CORE, "CoordinationPolyhedron"),
    "DensityOfStates": (_CORE, "DensityOfStates"),
    "DisorderRealizationReport": (_CORE, "DisorderRealizationReport"),
    "DopingReport": (_CORE, "DopingReport"),
    "ELEMENTS_BY_SYMBOL": (_DATA, "ELEMENTS_BY_SYMBOL"),
    "ELEMENTS_BY_Z": (_DATA, "ELEMENTS_BY_Z"),
    "EditOperation": (_CORE, "EditOperation"),
    "ElementRecord": (_DATA, "ElementRecord"),
    "ExplainerStep": (_LAYOUT, "ExplainerStep"),
    "ExportFidelityReport": (_IO, "ExportFidelityReport"),
    "ExportWarning": (_IO, "ExportWarning"),
    "EyringFitResult": (_CORE, "EyringFitResult"),
    "GraphicalAbstractLayout": (_LAYOUT, "GraphicalAbstractLayout"),
    "GuiOnlyTransform": (_IO, "GuiOnlyTransform"),
    "HydrogenBond": (_CORE, "HydrogenBond"),
    "INTERNAL_UNITS": (_CORE, "INTERNAL_UNITS"),
    "InteractiveView": (_RENDER, "InteractiveView"),
    "InterstitialCandidate": (_CORE, "InterstitialCandidate"),
    "IsosurfaceMesh": (_CORE, "IsosurfaceMesh"),
    "IsotropicCharacterTransform": (_RENDER, "IsotropicCharacterTransform"),
    "KineticsODEResult": (_CORE, "KineticsODEResult"),
    "LayoutAuditReport": (_STYLE, "LayoutAuditReport"),
    "MatchemError": (_CORE, "MatchemError"),
    "MechanismComicLayout": (_LAYOUT, "MechanismComicLayout"),
    "MolecularOrbitals": (_CORE, "MolecularOrbitals"),
    "NeighborHit": (_CORE, "NeighborHit"),
    "OKABE_ITO": (_STYLE, "OKABE_ITO"),
    "OptionalDependencyError": (_CORE, "OptionalDependencyError"),
    "PRESETS": (_STYLE, "PRESETS"),
    "ParseError": (_CORE, "ParseError"),
    "Peak": (_CORE, "Peak"),
    "PhononBandStructure": (_CORE, "PhononBandStructure"),
    "PhononThermoResult": (_CORE, "PhononThermoResult"),
    "PourbaixDiagramResult": (_CORE, "PourbaixDiagramResult"),
    "PourbaixSpecies": (_CORE, "PourbaixSpecies"),
    "ProjectMetadata": (_IO, "ProjectMetadata"),
    "ProjectReproducibilityWarning": (_IO, "ProjectReproducibilityWarning"),
    "ProjectScene": (_IO, "ProjectScene"),
    "ProjectTheme": (_IO, "ProjectTheme"),
    "RandlesFitResult": (_CORE, "RandlesFitResult"),
    "RasterImportAsset": (_IO, "RasterImportAsset"),
    "RelaxationReport": (_CORE, "RelaxationReport"),
    "RenderedCharacterMPL": (_RENDER, "RenderedCharacterMPL"),
    "RoutedSpeechCalloutMPL": (_RENDER, "RoutedSpeechCalloutMPL"),
    "SCENE_BACKDROP_KINDS": (_LAYOUT, "SCENE_BACKDROP_KINDS"),
    "SHADE_STYLES": (_STYLE, "SHADE_STYLES"),
    "ScatteringCoeffs": (_DATA, "ScatteringCoeffs"),
    "ScientificProvenance": (_CORE, "ScientificProvenance"),
    "ScrollCard": (_LAYOUT, "ScrollCard"),
    "SessionDiffSummary": (_CORE, "SessionDiffSummary"),
    "SlabTermination": (_CORE, "SlabTermination"),
    "SolvedCharacterRig": (_RENDER, "SolvedCharacterRig"),
    "SpaceGroupInfo": (_DATA, "SpaceGroupInfo"),
    "Spectrum": (_CORE, "Spectrum"),
    "StrokeHierarchy": (_STYLE, "StrokeHierarchy"),
    "StructureError": (_CORE, "StructureError"),
    "StructureSession": (_CORE, "StructureSession"),
    "StructureValidationReport": (_CORE, "StructureValidationReport"),
    "StudioProject": (_IO, "StudioProject"),
    "StyleError": (_CORE, "StyleError"),
    "SymmetryDataset": (_CORE, "SymmetryDataset"),
    "TalkSlideLayout": (_LAYOUT, "TalkSlideLayout"),
    "ThemePreset": (_STYLE, "ThemePreset"),
    "Trajectory": (_CORE, "Trajectory"),
    "UnsupportedFormatError": (_CORE, "UnsupportedFormatError"),
    "VisualFingerprint": (_STYLE, "VisualFingerprint"),
    "VolumetricGrid": (_CORE, "VolumetricGrid"),
    "WulffFacet": (_CORE, "WulffFacet"),
    "WulffShape": (_CORE, "WulffShape"),
    "add_atom": (_CORE, "add_atom"),
    "analyze_symmetry": (_CORE, "analyze_symmetry"),
    "animate_isosurface": (_PLOTS, "animate_isosurface"),
    "animate_orbit": (_PLOTS, "animate_orbit"),
    "animate_trajectory": (_PLOTS, "animate_trajectory"),
    "annotate_angle": (_RENDER, "annotate_angle"),
    "annotate_distance": (_RENDER, "annotate_distance"),
    "apply_background_grid": (_STYLE, "apply_background_grid"),
    "apply_dislocation_field": (_CORE, "apply_dislocation_field"),
    "apply_edit_operation": (_CORE, "apply_edit_operation"),
    "apply_strain": (_CORE, "apply_strain"),
    "assess_export_fidelity": (_IO, "assess_export_fidelity"),
    "atomic_form_factor": (_DATA, "atomic_form_factor"),
    "atoms_from_dict": (_CORE, "atoms_from_dict"),
    "atoms_to_dict": (_CORE, "atoms_to_dict"),
    "audit_figure_layout": (_STYLE, "audit_figure_layout"),
    "avoid_text_overlaps": (_STYLE, "avoid_text_overlaps"),
    "broaden_peaks": (_CORE, "broaden_peaks"),
    "build_coherent_interface": (_CORE, "build_coherent_interface"),
    "build_mirror_twin_boundary": (_CORE, "build_mirror_twin_boundary"),
    "build_slab": (_CORE, "build_slab"),
    "clear_background_grid": (_STYLE, "clear_background_grid"),
    "compute_background_grid_coords": (
        _STYLE,
        "compute_background_grid_coords",
    ),
    "compute_brillouin_zone": (_CORE, "compute_brillouin_zone"),
    "compute_phonon_thermodynamics": (
        _CORE,
        "compute_phonon_thermodynamics",
    ),
    "compute_pourbaix_diagram": (_CORE, "compute_pourbaix_diagram"),
    "compute_randles_eis": (_CORE, "compute_randles_eis"),
    "compute_scroll_max_chars": (_LAYOUT, "compute_scroll_max_chars"),
    "compute_shirley_background": (_CORE, "compute_shirley_background"),
    "compute_tetrahedral_order": (_CORE, "compute_tetrahedral_order"),
    "compute_wulff_shape": (_CORE, "compute_wulff_shape"),
    "compute_xrd": (_CORE, "compute_xrd"),
    "convert_energy": (_CORE, "convert_energy"),
    "convert_pressure": (_CORE, "convert_pressure"),
    "convert_time": (_CORE, "convert_time"),
    "create_antisite": (_CORE, "create_antisite"),
    "create_computational_workflow_comic": (
        _LAYOUT,
        "create_computational_workflow_comic",
    ),
    "create_concept_explainer": (_LAYOUT, "create_concept_explainer"),
    "create_conference_poster": (_LAYOUT, "create_conference_poster"),
    "create_defect_complex": (_CORE, "create_defect_complex"),
    "create_graphical_abstract": (_LAYOUT, "create_graphical_abstract"),
    "create_interstitial": (_CORE, "create_interstitial"),
    "create_lab_workflow_storyboard": (
        _LAYOUT,
        "create_lab_workflow_storyboard",
    ),
    "create_mechanism_comic": (_LAYOUT, "create_mechanism_comic"),
    "create_stacking_fault": (_CORE, "create_stacking_fault"),
    "create_storyboard": (_LAYOUT, "create_storyboard"),
    "create_talk_slide": (_LAYOUT, "create_talk_slide"),
    "create_vacancy": (_CORE, "create_vacancy"),
    "create_vertical_explainer": (_LAYOUT, "create_vertical_explainer"),
    "crystal_field_levels": (_CORE, "crystal_field_levels"),
    "dope_sublattice": (_CORE, "dope_sublattice"),
    "draw_callout": (_RENDER, "draw_callout"),
    "draw_crystal_axes": (_RENDER, "draw_crystal_axes"),
    "draw_curved_arrow": (_RENDER, "draw_curved_arrow"),
    "draw_defect_site": (_RENDER, "draw_defect_site"),
    "draw_element_badge": (_RENDER, "draw_element_badge"),
    "draw_icon": (_RENDER, "draw_icon"),
    "draw_scene_backdrop": (_LAYOUT, "draw_scene_backdrop"),
    "draw_speech_bubble": (_LAYOUT, "draw_speech_bubble"),
    "draw_stick_scientist": (_LAYOUT, "draw_stick_scientist"),
    "draw_vector_arrow_2d": (_RENDER, "draw_vector_arrow_2d"),
    "ensure_readable_text_color": (_RENDER, "ensure_readable_text_color"),
    "enumerate_slab_terminations": (_CORE, "enumerate_slab_terminations"),
    "expand_nmr_multiplet": (_CORE, "expand_nmr_multiplet"),
    "export_character_svg": (_RENDER, "export_character_svg"),
    "export_interactive_html": (_RENDER, "export_interactive_html"),
    "extract_isosurface": (_CORE, "extract_isosurface"),
    "fetch_xkcd_script": (_STYLE, "fetch_xkcd_script"),
    "figure_visual_fingerprint": (_STYLE, "figure_visual_fingerprint"),
    "fill_crystal_field_orbitals": (_CORE, "fill_crystal_field_orbitals"),
    "find_coordination_polyhedra": (_CORE, "find_coordination_polyhedra"),
    "find_interstitial_sites": (_CORE, "find_interstitial_sites"),
    "find_periodic_neighbors": (_CORE, "find_periodic_neighbors"),
    "find_primitive_cell": (_CORE, "find_primitive_cell"),
    "fit_arrhenius": (_CORE, "fit_arrhenius"),
    "fit_eyring": (_CORE, "fit_eyring"),
    "fit_randles_eis": (_CORE, "fit_randles_eis"),
    "from_ase": (_IO, "from_ase"),
    "from_cclib": (_IO, "from_cclib"),
    "from_mdanalysis": (_IO, "from_mdanalysis"),
    "from_mdtraj": (_IO, "from_mdtraj"),
    "from_pymatgen": (_IO, "from_pymatgen"),
    "from_rdkit": (_IO, "from_rdkit"),
    "from_smiles": (_IO, "from_smiles"),
    "generate_python_snippet": (_RENDER, "generate_python_snippet"),
    "get_atomic_mass": (_DATA, "get_atomic_mass"),
    "get_covalent_radius": (_DATA, "get_covalent_radius"),
    "get_default_font": (_STYLE, "get_default_font"),
    "get_element": (_DATA, "get_element"),
    "get_element_color": (_STYLE, "get_element_color"),
    "get_jmol_color": (_DATA, "get_jmol_color"),
    "get_palette": (_STYLE, "get_palette"),
    "get_sample_path": (_DATA, "get_sample_path"),
    "get_space_group_info": (_DATA, "get_space_group_info"),
    "get_vdw_radius": (_DATA, "get_vdw_radius"),
    "infer_bond_orders": (_CORE, "infer_bond_orders"),
    "infer_bonds": (_CORE, "infer_bonds"),
    "infer_hbonds": (_CORE, "infer_hbonds"),
    "is_dark_color": (_RENDER, "is_dark_color"),
    "list_background_styles": (_STYLE, "list_background_styles"),
    "list_characters": (_RENDER, "list_characters"),
    "list_element_palettes": (_STYLE, "list_element_palettes"),
    "list_expressions": (_RENDER, "list_expressions"),
    "list_formats": (_IO, "list_formats"),
    "list_icons": (_RENDER, "list_icons"),
    "list_poses": (_RENDER, "list_poses"),
    "list_presets": (_STYLE, "list_presets"),
    "list_props": (_RENDER, "list_props"),
    "list_samples": (_DATA, "list_samples"),
    "list_shade_styles": (_STYLE, "list_shade_styles"),
    "load": (_IO, "load"),
    "load_project": (_IO, "load_project"),
    "load_sample": (_IO, "load_sample"),
    "load_storytelling_catalog": (_RENDER, "load_storytelling_catalog"),
    "load_trajectory": (_IO, "load_trajectory"),
    "make_supercell": (_CORE, "make_supercell"),
    "muted_surface_color": (_RENDER, "muted_surface_color"),
    "niggli_reduce": (_CORE, "niggli_reduce"),
    "plot_arrhenius": (_PLOTS, "plot_arrhenius"),
    "plot_bands": (_PLOTS, "plot_bands"),
    "plot_bands_dos": (_PLOTS, "plot_bands_dos"),
    "plot_bar_comparison": (_PLOTS, "plot_bar_comparison"),
    "plot_battery_profile": (_PLOTS, "plot_battery_profile"),
    "plot_brillouin_zone": (_PLOTS, "plot_brillouin_zone"),
    "plot_catalytic_cycle": (_PLOTS, "plot_catalytic_cycle"),
    "plot_character_atlas": (_RENDER, "plot_character_atlas"),
    "plot_cohp": (_PLOTS, "plot_cohp"),
    "plot_comic_strip": (_LAYOUT, "plot_comic_strip"),
    "plot_coordination": (_PLOTS, "plot_coordination"),
    "plot_crystal": (_PLOTS, "plot_crystal"),
    "plot_crystal_field": (_PLOTS, "plot_crystal_field"),
    "plot_cyclic_voltammetry": (_PLOTS, "plot_cyclic_voltammetry"),
    "plot_defect_formation": (_PLOTS, "plot_defect_formation"),
    "plot_dos": (_PLOTS, "plot_dos"),
    "plot_dqdv": (_PLOTS, "plot_dqdv"),
    "plot_eis": (_PLOTS, "plot_eis"),
    "plot_eos": (_PLOTS, "plot_eos"),
    "plot_eyring": (_PLOTS, "plot_eyring"),
    "plot_graph_network": (_PLOTS, "plot_graph_network"),
    "plot_histogram": (_PLOTS, "plot_histogram"),
    "plot_icon_sheet": (_RENDER, "plot_icon_sheet"),
    "plot_isosurface": (_PLOTS, "plot_isosurface"),
    "plot_kinetics_ode": (_PLOTS, "plot_kinetics_ode"),
    "plot_md_timeseries": (_PLOTS, "plot_md_timeseries"),
    "plot_mo_diagram": (_PLOTS, "plot_mo_diagram"),
    "plot_molecule": (_PLOTS, "plot_molecule"),
    "plot_msd": (_PLOTS, "plot_msd"),
    "plot_neb": (_PLOTS, "plot_neb"),
    "plot_nmr": (_PLOTS, "plot_nmr"),
    "plot_parity": (_PLOTS, "plot_parity"),
    "plot_periodic_table": (_PLOTS, "plot_periodic_table"),
    "plot_phase_diagram_2d": (_PLOTS, "plot_phase_diagram_2d"),
    "plot_phonon_bands": (_PLOTS, "plot_phonon_bands"),
    "plot_phonon_bands_dos": (_PLOTS, "plot_phonon_bands_dos"),
    "plot_phonon_thermo": (_PLOTS, "plot_phonon_thermo"),
    "plot_pipeline_diagram": (_PLOTS, "plot_pipeline_diagram"),
    "plot_pourbaix": (_PLOTS, "plot_pourbaix"),
    "plot_rdf": (_PLOTS, "plot_rdf"),
    "plot_reaction_profile": (_PLOTS, "plot_reaction_profile"),
    "plot_reaction_scheme": (_PLOTS, "plot_reaction_scheme"),
    "plot_rietveld": (_PLOTS, "plot_rietveld"),
    "plot_rmsd": (_PLOTS, "plot_rmsd"),
    "plot_scroll_card": (_LAYOUT, "plot_scroll_card"),
    "plot_slab": (_PLOTS, "plot_slab"),
    "plot_spacegroup_distribution": (_PLOTS, "plot_spacegroup_distribution"),
    "plot_spectrum": (_PLOTS, "plot_spectrum"),
    "plot_structure_graph": (_PLOTS, "plot_structure_graph"),
    "plot_tafel": (_PLOTS, "plot_tafel"),
    "plot_tauc": (_PLOTS, "plot_tauc"),
    "plot_ternary_phase_diagram": (_PLOTS, "plot_ternary_phase_diagram"),
    "plot_volcano": (_PLOTS, "plot_volcano"),
    "plot_volumetric_slice": (_PLOTS, "plot_volumetric_slice"),
    "plot_wulff_shape": (_PLOTS, "plot_wulff_shape"),
    "plot_xps": (_PLOTS, "plot_xps"),
    "plot_xrd": (_PLOTS, "plot_xrd"),
    "project_to_python": (_IO, "project_to_python"),
    "read_cif_all": (_NATIVE_CIF, "read_cif_all"),
    "read_cohpcar": (_NATIVE_LOBSTER, "read_cohpcar"),
    "read_doscar": (_NATIVE_VASP, "read_doscar"),
    "read_phonopy_bands": (_NATIVE_PHONOPY, "read_phonopy_bands"),
    "read_procar": (_NATIVE_VASP, "read_procar"),
    "realize_disordered_supercell": (_CORE, "realize_disordered_supercell"),
    "register_element_palette": (_STYLE, "register_element_palette"),
    "register_font": (_STYLE, "register_font"),
    "register_palette": (_STYLE, "register_palette"),
    "register_preset": (_STYLE, "register_preset"),
    "relax_structure": (_CORE, "relax_structure"),
    "remove_sites": (_CORE, "remove_sites"),
    "render_character_mpl": (_RENDER, "render_character_mpl"),
    "render_scroll_list": (_LAYOUT, "render_scroll_list"),
    "render_structure_2d": (_RENDER, "render_structure_2d"),
    "render_structure_3d": (_RENDER, "render_structure_3d"),
    "resolve_hatch": (_STYLE, "resolve_hatch"),
    "resolve_ink": (_RENDER, "resolve_ink"),
    "route_character_speech_mpl": (_RENDER, "route_character_speech_mpl"),
    "save": (_IO, "save"),
    "save_figure": (_LAYOUT, "save_figure"),
    "save_project": (_IO, "save_project"),
    "save_structure": (_IO, "save_structure"),
    "set_cell": (_CORE, "set_cell"),
    "set_default_font": (_STYLE, "set_default_font"),
    "set_positions": (_CORE, "set_positions"),
    "set_selective_dynamics": (_CORE, "set_selective_dynamics"),
    "shade_between": (_STYLE, "shade_between"),
    "solve_character_kinematics": (_RENDER, "solve_character_kinematics"),
    "solve_kinetics_ode": (_CORE, "solve_kinetics_ode"),
    "space_group_operations": (_DATA, "space_group_operations"),
    "spacegroup_to_crystal_system": (
        _PLOTS,
        "spacegroup_to_crystal_system",
    ),
    "standardize_cell": (_CORE, "standardize_cell"),
    "stroke_weights": (_STYLE, "stroke_weights"),
    "style_existing_axes": (_STYLE, "style_existing_axes"),
    "substitute_sites": (_CORE, "substitute_sites"),
    "to_ase": (_IO, "to_ase"),
    "to_pymatgen": (_IO, "to_pymatgen"),
    "transform_sites": (_CORE, "transform_sites"),
    "use_xkcd_script": (_STYLE, "use_xkcd_script"),
    "validate_structure": (_CORE, "validate_structure"),
    "view_structure": (_RENDER, "view_structure"),
    "visual_similarity": (_STYLE, "visual_similarity"),
    "wrap_scroll_text": (_LAYOUT, "wrap_scroll_text"),
    "write_cif": (_IO, "write_cif"),
    "write_poscar": (_IO, "write_poscar"),
    "write_xyz": (_IO, "write_xyz"),
    "xkcd_style": (_STYLE, "xkcd_style"),
}


def __getattr__(name: str) -> object:
    """Lazily resolves top-level symbols and subpackages (PEP 562)."""
    if name in _SUBMODULES:
        mod = importlib.import_module(f"xkcd_matchem.{name}")
        globals()[name] = mod
        return mod
    target = _LAZY_MAP.get(name)
    if target is not None:
        mod_path, attr_name = target
        val = getattr(importlib.import_module(mod_path), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Returns all public and imported attributes on ``xkcd_matchem``."""
    return sorted(set(globals()) | set(__all__))
