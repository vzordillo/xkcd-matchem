# Visual Gallery

Every figure and animated GIF below is generated automatically by `scripts/generate_gallery.py` using bundled sample datasets and depth-sorted 3D scenes. Library plots, the Interactive 3D Studio, and default `scripts/generate_gallery.py` runs use commercial-safe **SIL OFL 1.1 `Patrick Hand`** out of the box (with `--xkcd-script` / `xm.use_xkcd_script()` available as an explicit non-commercial **CC BY-NC 3.0** opt-in; see [Citation & Scientific Attributions](reference/attributions.md)). Click any tutorial link to inspect and run the exact Python code behind each figure.

## Animated Motion & Theme Explorer

Looping GIFs are rendered with `xm.animate_trajectory()`, `xm.animate_orbit()`, and `xm.animate_isosurface()` (`pip install "xkcd-matchem[animation]"` — see [Tutorial 15: Animated GIFs](tutorials/15_animations_md_orbits_and_isosurfaces.ipynb)):

<div class="xm-media-grid xm-media-grid-3">
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/crystal_orbit.gif" loading="lazy" decoding="async" alt="TiO2 coordination polyhedra 360 degree orbit" />
    </div>
    <figcaption>
      <strong>3D Coordination Polyhedra Orbit</strong>
      <span>Orbiting TiO<sub>6</sub> coordination octahedra with depth-sorted faces.</span>
    </figcaption>
  </figure>
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/neb_reaction.gif" loading="lazy" decoding="async" alt="SN2 NEB reaction pathway animation" />
    </div>
    <figcaption>
      <strong>Climbing-Image NEB Pathway</strong>
      <span>Animating a 9-image S<sub>N</sub>2 reaction path into a smooth ping-pong GIF.</span>
    </figcaption>
  </figure>
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/theme_switcher.gif" loading="lazy" decoding="async" alt="Live theme and color palette switching animation" />
    </div>
    <figcaption>
      <strong>Live Theme &amp; Palette Switching</strong>
      <span>Switching light, warm paper, and dark chalkboard presets on the fly.</span>
    </figcaption>
  </figure>
</div>

### MLIP Water &rarr; Ice I<sub>h</sub> Crystallization MD

Direct-coexistence **seeded ice growth** of 32 H<sub>2</sub>O molecules (16-H<sub>2</sub>O Ice I<sub>h</sub> seed templating 16 melted water molecules — not spontaneous homogeneous nucleation) simulated locally with the **MACE-MPA-0** foundation potential (`scripts/simulate_water_to_ice_mlip.py`, bundled as `water_to_ice.xyz`; full provenance in [Citation & Scientific Attributions](reference/attributions.md)), cooled and annealed down to a stable **0 K** hexagonal Ice I<sub>h</sub> crystal (`q = 0.98`, `fmax = 0.02 eV/Å`), rendered with dynamic dashed hydrogen bonds (`show_hbonds=True`), live Errington–Debenedetti tetrahedral order $q(t)$, and exothermic potential energy $\Delta E(t)$ — see [Tutorial 15: Animated GIFs](tutorials/15_animations_md_orbits_and_isosurfaces.ipynb):

<figure class="xm-gallery-figure">
  <img src="_static/gallery/water_to_ice_md.gif" loading="lazy" decoding="async" alt="MACE-MPA-0 water to ice Ih MD crystallization animation" />
</figure>

## Full Multi-Domain Showcase

A quick overview spanning molecules, periodic crystals, electronic structure, spectroscopy, and thermodynamics in one view:

<figure class="xm-gallery-figure">
  <img src="_static/gallery/hero_showcase.png" loading="lazy" decoding="async" alt="Hero showcase spanning molecules, crystals, XRD, bands, NEB, and convex hulls" />
</figure>

## Molecules: 3D Ball-and-Stick, Spacefill & 2D Skeletal

Compare `plot_molecule(..., style="ball_and_stick")`, `style="spacefill"` (van der Waals spheres illustrating steric bulk), and `mode="2d"` with seamless two-tone bonds, automatic organic bond-order perception, condensed polar heteroatom groups, and inline element legends.
See [Tutorial 02: Molecules in 3D, 2D & Interactive Studio](tutorials/02_molecules_3d_and_2d.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/molecules_3d_2d.png" loading="lazy" decoding="async" alt="3D ball-and-stick, spacefill, and 2D skeletal molecular renderers" />
</figure>

## Crystals, Slabs, Miller Planes & Powder XRD

Combine `plot_crystal()` with `(111)` Miller lattice planes and supercells, `plot_slab(..., view="side")` (automatic shaded slab/vacuum band detection for TiO<sub>2</sub>(110)), `plot_coordination()` (highlighting TiO<sub>6</sub> octahedral ligand cages), and pure-NumPy Cu K&alpha;<sub>1</sub> powder diffraction via `plot_xrd()`.
See [Tutorial 03: Crystals, Slabs & Polyhedra](tutorials/03_crystals_slabs_and_polyhedra.ipynb) and [Tutorial 06: Spectroscopy & Powder XRD](tutorials/06_spectroscopy_and_powder_xrd.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/crystal_polyhedra_xrd.png" loading="lazy" decoding="async" alt="Crystals, slabs, coordination polyhedra, and powder XRD" />
</figure>

## Electronic Band Structure & Density of States

Fermi-aligned silicon bands paired with its electronic density of states, parsed natively from Quantum ESPRESSO `bands.dat` and `dos.dat` via `plot_bands_dos()`.
See [Tutorial 04: Electronic Band Structures & DOS](tutorials/04_electronic_structure_bands_dos.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/bands_dos.png" loading="lazy" decoding="async" alt="Silicon electronic band structure and density of states" />
</figure>

## Molecular Orbitals & Volumetric Charge Density

Pair ORCA molecular orbital energy ladders (`plot_mo_diagram()`, highlighting the HOMO–LUMO energy gap) with affine-accurate 2D slices of Gaussian `.cube` 3D volumetric grids (`plot_volumetric_slice()`).
See [Tutorial 05: Molecular Orbitals & Volumetric Cubes](tutorials/05_orbitals_and_volumetric_cubes.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/mo_and_cube.png" loading="lazy" decoding="async" alt="Molecular orbital diagram and volumetric cube slice" />
</figure>

## IR & UV-Vis Spectra (Exploratory Sketches)

Visualize Gaussian harmonic vibrational IR transitions and ORCA TDDFT electronic UV-Vis absorption peaks with `plot_spectrum()` and customizable line broadening (or `with xm.xkcd_style(precise=True):` for zero-wiggle curves).
See [Tutorial 06: Spectroscopy & Powder XRD](tutorials/06_spectroscopy_and_powder_xrd.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/spectroscopy.png" loading="lazy" decoding="async" alt="IR and UV-Vis broadened spectroscopy plots" />
</figure>

## Reaction Energy Profiles & Climbing-Image NEB

Sketch multi-step catalytic energy landscapes (`plot_reaction_profile()`) alongside Nudged Elastic Band (NEB) minimum-energy pathways (`plot_neb()`) in eV, kJ/mol, or kcal/mol.
See [Tutorial 07: Reaction Pathways & NEB](tutorials/07_reaction_pathways_and_neb.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/reaction_neb.png" loading="lazy" decoding="async" alt="Reaction energy profile and climbing-image NEB barrier" />
</figure>

## Molecular Dynamics RMSD & Radial Distribution

Plot periodic-unwrapped MD structural drift traces (`plot_md_timeseries()`) and radial distribution functions $g(r)$ (`plot_rdf()`) from LAMMPS and GROMACS outputs.
See [Tutorial 08: MD Trajectories & RDF](tutorials/08_md_trajectories_and_rdf.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/md_trajectory_rdf.png" loading="lazy" decoding="async" alt="Molecular dynamics RMSD trajectory and radial distribution function" />
</figure>

## Convex Hull, Equations of State & ML Parity

Bring together binary stability hulls (`plot_phase_diagram_2d()`), third-order Birch–Murnaghan equation-of-state fits (`plot_eos()`, extracting $V_0$ and $B_0$), and ML interatomic potential parity benchmarks (`plot_parity()`).
See [Tutorial 09: Thermodynamics & ML Parity](tutorials/09_thermodynamics_and_ml_parity.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/thermo_hull_eos.png" loading="lazy" decoding="async" alt="Binary convex hull, Birch-Murnaghan EOS fit, and ML parity plot" />
</figure>

## Opt-In Poster Composition (`Board`, `Container`, `Card`, `Badge`)

Individual plots always stay borderless on an open canvas. When assembling a full conference poster or group-meeting handout in millimeter coordinates, opt into `xm.Board` to stack cards vertically or side by side inside container boxes.
See [Tutorial 10: Opt-In Poster Boards & Interoperability](tutorials/10_posters_boards_and_interoperability.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/poster_board.png" loading="lazy" decoding="async" alt="Millimeter-accurate poster board composition with stacked cards" />
</figure>

## Periodic Table of Elements & Property Heatmaps

Render all 118 elements by chemical family, map custom datasets or built-in atomic properties (`electronegativity`, `covalent_radius`, `vdw_radius`, `atomic_mass`) with hatched missing tiles, or spotlight formulas like `"LiFePO4"` using `plot_periodic_table()`.
See [Tutorial 11: Periodic Table, Scrolls, Grids, Icons & Graphs](tutorials/11_periodic_table_scrolls_and_informatics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/periodic_table.png" loading="lazy" decoding="async" alt="118-element xkcd periodic table and property heatmap" />
</figure>

## Materials Informatics (Ternary Hulls, Space Group Sunbursts & Histograms)

Explore ternary Gibbs convex hulls (`plot_ternary_phase_diagram()`), two-ring crystal-system/space-group sunbursts (`plot_spacegroup_distribution()`), and hatched property histograms with KDE overlays (`plot_histogram()`).
See [Tutorial 11: Periodic Table, Scrolls, Grids, Icons & Graphs](tutorials/11_periodic_table_scrolls_and_informatics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/materials_informatics.png" loading="lazy" decoding="async" alt="Ternary phase diagram, space-group sunburst, and property histogram" />
</figure>

## Background Grids, Hatched Shading & Vintage Scroll Cards

Layer notebook/graph/dotgrid/isometric/blueprint paper backgrounds (`background_grid=`, `apply_background_grid()`), hatched or stippled fills (`shade=`), and vintage parchment scroll cards (`plot_scroll_card()`, `board.add_scroll_card()`).
See [Tutorial 11: Periodic Table, Scrolls, Grids, Icons & Graphs](tutorials/11_periodic_table_scrolls_and_informatics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/scrolls_grids_shading.png" loading="lazy" decoding="async" alt="Vintage parchment scroll cards, background grids, and hatched shading" />
</figure>

## xkcd MatChem Icons, Element Badges & GNN Structure Graphs

Drop playful vector icons (`flask`, `crystal`, `battery`, `graphene`, `catalyst`, `dft`, `neural_net`, and 9 more) and element badges (`draw_element_badge()`) onto any figure, or turn molecules and periodic crystals into Graph Neural Network (GNN) structure graphs (`plot_structure_graph()`, `plot_graph_network()`).
See [Tutorial 11: Periodic Table, Scrolls, Grids, Icons & Graphs](tutorials/11_periodic_table_scrolls_and_informatics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/icons_and_graphs.png" loading="lazy" decoding="async" alt="MatChem vector icons, element badges, and GNN crystal graphs" />
</figure>

## Bond-Free Crystals & Planar Flat 2D Crystal GNN Graphs

Pass `show_bonds=False` to `plot_crystal()`, `plot_slab()`, or `plot_molecule()` for pure atomic lattice views, or use `plot_structure_graph(..., layout="planar", multi_edges=True, show_shift_labels=True)` for 2D crystallographic quotient multigraphs with fanned periodic translation edges (`000`, `100`, `010`, `001`).
See [Tutorial 11: Periodic Table, Scrolls, Grids, Icons & Graphs](tutorials/11_periodic_table_scrolls_and_informatics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/crystal_graphs_2d.png" loading="lazy" decoding="async" alt="Bond-free unit cell sites and planar 2D crystal GNN quotient multigraphs" />
</figure>

## 3D Isosurfaces, Phonons, Wulff Shapes & Reaction Schemes

Render zero-dependency 3D orbital/density isosurfaces (`plot_isosurface()`), Phonopy phonon dispersions with imaginary-mode highlights (`plot_phonon_bands()`), equilibrium 3D Wulff crystal habits (`plot_wulff_shape()`), unified-Å 2D skeletal reaction schemes (`plot_reaction_scheme()`), and narrative `ComicStrip` figures.
See [Tutorial 12: 3D Isosurfaces, Phonons, Wulff Shapes & Comic Strips](tutorials/12_isosurfaces_phonons_wulff_and_comics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/flagship_features.png" loading="lazy" decoding="async" alt="3D orbital isosurfaces, phonon dispersions, Wulff crystal habits, and 2D reaction schemes" />
</figure>

## xkcd Pen-and-Ink 3D Isosurface Shading Techniques

Compare all 8 depth-occluded orbital shading styles side by side: smooth blending (`"solid"`), parallel pen flicks (`"hatch"`), comic cross-hatching (`"crosshatch"`), intrinsic 3D-axis latitude contours (`"contour"`), cross-contours (`"cross_contour"`), fine-liner stippling (`"stipple"`), wandering curl scumbling (`"scumble"`), and clean silhouettes (`"outline"`).
See [Tutorial 12: 3D Isosurfaces, Phonons, Wulff Shapes & Comic Strips](tutorials/12_isosurfaces_phonons_wulff_and_comics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/isosurface_shading_styles.png" loading="lazy" decoding="async" alt="Eight pen-and-ink 3D orbital isosurface shading styles compared" />
</figure>

### Orthographic Isometric 360&deg; Orbit Comparison

Evaluate how shading styles, 3D axis contours, surface-anchored stippling/scumbling, and atom-sphere depth occlusion behave across a full 360&deg; orthographic isometric rotation (`elevation = 35.3°`, `perspective = 0.0`).
See [Tutorial 15: Animated GIFs](tutorials/15_animations_md_orbits_and_isosurfaces.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/isosurface_shading_orbit.gif" loading="lazy" decoding="async" alt="360 degree orthographic isometric orbit across 3D isosurface shading modes" />
</figure>

## xkcd Stick Scientists, Plot Commentary & Comic Strips

Drop aspect-ratio-invariant `xkcd.com` characters and inclusive scientific role archetypes (`"cueball"`, `"ponytail"`, `"megan"`, `"beret"`, `"goggles"`, `"researcher"`, `"computationalist"`, `"spectroscopist"`, `"safety_lead"`, and 8 more) with articulated 7-joint FK poses, `+28°` grip-angled props, exterior comic emotes, and authentic open line-leader speech directly onto any data plot (`draw_stick_scientist()`) or compose variable-width multi-panel stories (`plot_comic_strip()`).
See [Character, Pose, Prop & Icon Atlas](character_atlas.md) and [Tutorial 12: 3D Isosurfaces, Phonons, Wulff Shapes & Comic Strips](tutorials/12_isosurfaces_phonons_wulff_and_comics.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/xkcd_comics_and_stickmen.png" loading="lazy" decoding="async" alt="Stick scientists, inline plot commentary, and multi-panel research comic strips" />
</figure>

## Character, Pose, Expression & Scientific Prop Atlas

Browse all 17 character and scientific role identifiers, 29 articulated forward-kinematics poses, 10 expressions and exterior emotes, modular headwear/PPE accessories, and 21 grip-angled scientific props rendered from the shared `storytelling_catalog.json` vector IR via `plot_character_atlas()`.
See the full browsable reference tables in [Character, Pose, Prop & Icon Atlas](character_atlas.md).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/character_atlas.png" loading="lazy" decoding="async" alt="Multi-section visual atlas of all 17 stick-scientist archetypes and roles, articulated FK poses, exterior comic emotes, and scientific props" />
</figure>

## First Brillouin Zones, Volcano Catalysis, Defects & LOBSTER COHP

Render zero-dependency Wigner–Seitz 3D first Brillouin zones with high-symmetry $k$-paths (`plot_brillouin_zone()`), Sabatier catalysis volcano curves (`plot_volcano()`), semiconductor defect formation energy diagrams marking `(q1/q2)` charge-transition kinks (`plot_defect_formation()`), and LOBSTER `-pCOHP` / `-ICOHP` bonding curves (`plot_cohp()`).
See [Tutorial 13: Brillouin Zones, Catalysis Volcanos, Defects & LOBSTER COHP](tutorials/13_brillouin_volcano_defects_and_cohp.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/brillouin_cohp_volcano.png" loading="lazy" decoding="async" alt="First Brillouin zones, LOBSTER COHP curves, Sabatier volcanos, and defect formation energies" />
</figure>

## Crystal-Field Theory, Electrochemistry, Battery dQ/dV, NMR & XPS

Plot barycenter-conserving *d*-orbital crystal-field splittings (`plot_crystal_field()`), IUPAC or US-convention cyclic voltammograms (`plot_cyclic_voltammetry()`), Tafel kinetic slopes (`plot_tafel()`), galvanostatic battery charge/discharge plateaus (`plot_battery_profile()`), differential capacity redox peaks (`plot_dqdv()`), first-order ¹H NMR multiplet splitting trees (`plot_nmr()`), and XPS core-level fits with iterative Shirley backgrounds (`plot_xps()`).
See [Tutorial 14: Crystal-Field Splitting, Electrochemistry, NMR/XPS & SciComm Templates](tutorials/14_crystalfield_electrochem_nmr_and_templates.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/electrochem_crystalfield_nmr.png" loading="lazy" decoding="async" alt="Crystal-field splitting, cyclic voltammetry, battery dQ/dV, 1H NMR, and XPS deconvolution" />
</figure>

## Quantitative Catalysis, Fragment MOs, Impedance, Rietveld, Tauc & Kinetics

Combine isotropic radial Tolman catalytic cycles (`plot_catalytic_cycle()`), 3-column fragment orbital correlation diagrams (`plot_mo_diagram()`), equal-aspect Nyquist impedance spectra with nonlinear Randles equivalent-circuit fits (`plot_eis()`), two-panel powder XRD Rietveld refinements with difference residuals (`plot_rietveld()`), Tauc optical-gap extrapolations (`plot_tauc()`), and Arrhenius rate regressions with two-sided Student-$t$ confidence bands (`plot_arrhenius()`).
See [Scientific Visualization & Communication Cookbook](cookbook.md).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/m7_scientific_expansion.png" loading="lazy" decoding="async" alt="Suzuki-Miyaura catalytic cycle, 3-column fragment MO diagram, Nyquist EIS Randles semicircle, NaCl Rietveld refinement, Tauc optical onset, and Arrhenius kinetics" />
</figure>

## Turnkey SciComm Templates: Graphical Abstracts, Talk Slides & Mechanism Comics

Assemble polished science-communication layouts in one call: journal TOC graphical abstracts (`create_graphical_abstract()`), 16:9 widescreen talk slides with stick-scientist presenters (`create_talk_slide()`), multi-card conference posters (`create_conference_poster()`), and multi-panel mechanism comic strips (`create_mechanism_comic()`).
See [Tutorial 14: Crystal-Field Splitting, Electrochemistry, NMR/XPS & SciComm Templates](tutorials/14_crystalfield_electrochem_nmr_and_templates.ipynb).

<figure class="xm-gallery-figure">
  <img src="_static/gallery/scicomm_layout_templates.png" loading="lazy" decoding="async" alt="Turnkey SciComm layout templates for graphical abstracts, 16:9 talk slides, and mechanism comics" />
</figure>
