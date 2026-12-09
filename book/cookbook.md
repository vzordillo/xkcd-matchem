# Scientific Visualization & Communication Cookbook

`xkcd-matchem` bridges playful, approachable hand-drawn science communication and rigorous periodic geometry, physical units (`xm.INTERNAL_UNITS`, `xm.CODATA2022`), and analytical solvers — requiring **only** `numpy`, `scipy`, and `matplotlib` at runtime.

This cookbook is organized along two complementary axes:

1. **Part I — Recipes by Communication Objective:** Copy-pasteable workflows for *Publication & Preprint Figures*, *Quantitative `precise=True` Inspection*, *Lecture Explainers & Storyboards*, and *Offline 6-Workspace Studio Round-Trips*.
2. **Part II — Recipes Across All 15 Scientific Domains:** Complete mathematical definitions, physical interpretations, units and sign conventions, validity ranges, primary peer-reviewed citations, explicit model limitations, and runnable `<= 80`-column Python recipes for every scientific model in `xkcd-matchem`.

<figure class="xm-showcase-banner">
  <img src="_static/gallery/hero_showcase.png" loading="lazy" decoding="async" alt="Six-panel xkcd-matchem scientific showcase covering molecules, coordination polyhedra, powder XRD, electronic bands, NEB reaction barriers, and binary convex hulls" />
</figure>

:::{important}
**Zero Fabricated Physics & Transparent Fidelity:** Every model below states whether its output is **Quantitative Exact** (e.g., LLL minimum-image vectors, 3D convex hulls, Wulff half-space polyhedra, 230 ITA space-group closures), **Quantitative Approximate** (e.g., kinematical Cromer–Mann powder XRD, harmonic Bose–Einstein phonon thermodynamics, first-order weak-coupling $^1\mathrm{H}$ NMR, iterative Shirley XPS backgrounds), or **Schematic / Illustrative** (e.g., point-charge crystal-field ladders, `mode="schematic"` dislocation cartoons). See the [Capability & Validation Matrix](reference/capabilities.md) for the complete classification table.
:::

---

## Part I: Recipes by Communication Objective

### Objective 1 — Publication & Preprint Figures (Millimeter Boards & Vector Export)

When preparing graphical abstracts, journal figures, or preprint panels:

- Keep commercial-safe **SIL OFL 1.1 `Patrick Hand`** active (the out-of-the-box default; optionally enforce `XM_COMMERCIAL_SAFE=1` in CI).
- Use millimeter-accurate `xm.Board` or `xm.create_graphical_abstract()` with the colorblind-safe Okabe & Ito (2008) palette (`palette="okabe_ito"`).
- Export archival vector graphics (`SVG` with embedded glyph paths or `PDF` with Type 42 fonts) via `xm.save_figure()`.

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

with xm.xkcd_style("graphical_abstract", palette="okabe_ito"):
    layout = xm.create_graphical_abstract(
        title="Doped TiO2 (110) Photocatalyst Design",
        takeaway="Six-Pillar 4-tier strokes + commercial-safe Patrick Hand",
    )
    xm.plot_coordination(
        "tio2_slab.poscar",
        center="Ti",
        ligand="O",
        ax=layout.left_ax,
        title="TiO6 Octahedral Network",
    )
    xm.plot_xrd(
        "tio2_slab.poscar",
        ax=layout.right_ax,
        label_peaks=4,
        title="Cu Ka1 Powder XRD",
    )
    audit = xm.audit_figure_layout(layout.figure)
    assert audit.border_leak_ratio == 0.0
plt.close("all")
```

### Objective 2 — Quantitative `precise=True` Curve & Structure Inspection

Hand-drawn long-wavelength path drift (`~100 px`) prevents viewers from over-interpreting back-of-the-envelope sketches, while strict coordinate dividers (`axvline`, $E_F = 0$, $\omega = 0$, $y = x$) always remain un-sketched (`sketch=(0, 0, 0)`). Whenever you need **zero-jitter straight curves** to inspect subtle spectral shoulders, band-edge extrema, or residual trends while preserving the 4-tier `StrokeHierarchy` and un-sketched paper halos, pass `precise=True`:

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

bands = xm.load_sample("si_qe_bands.dat")
dos = xm.load_sample("si_qe_dos.dat")
gap = bands.analyze_band_gap()

with xm.xkcd_style("minimal", precise=True):
    fig, (ax_b, ax_d) = xm.plot_bands_dos(
        bands,
        dos,
        ylim=(-4.5, 4.5),
        title=f"Si Indirect Gap = {gap.fundamental_gap:.2f} eV (Precise Mode)",
    )
plt.close("all")
```

### Objective 3 — Lecture Explainers, Mechanism Comics & Unified-Å Storyboards

For classroom derivations, seminar slides (`talk_16x9` or `talk_dark`), and group-meeting handouts, combine `xm.ExplainerStep`, `xm.create_vertical_explainer()`, and `xm.create_storyboard(..., unify_physical_scale=True)` so multi-molecule panels share a single physical Angstrom scale (`1 Å` = identical rendered length across reactant, transition state, and product):

<figure class="xm-gallery-figure">
  <img src="_static/gallery/scicomm_layout_templates.png" loading="lazy" decoding="async" alt="Turnkey graphical abstract, 16:9 talk slide, conference poster, and unified-scale mechanism comic layouts" />
</figure>

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

neb = xm.load_trajectory("sn2_neb.xyz")
steps = [
    xm.ExplainerStep(
        title="1. Nucleophilic Approach",
        body="Backside attack aligns Cl- collinearly with the C-Cl sigma* MO.",
        equation=r"$k(T) = (\kappa k_B T / h)\,\exp(-\Delta G^\ddagger / RT)$",
        atoms=neb[0],
        characters=[
            {
                "character": "professor",
                "pose": "teach",
                "prop": "pointer",
                "speech": "Watch the C-Cl bond stretch!",
            }
        ],
    ),
    xm.ExplainerStep(
        title="2. Pentacoordinate Transition State",
        body="Trigonal-bipyramidal carbon inverts umbrella stereochemistry.",
        atoms=neb[4],
        badge="Saddle Point",
    ),
]

with xm.xkcd_style("classic"):
    fig = xm.create_vertical_explainer(
        steps,
        title="Bimolecular SN2 Walden Inversion",
        use_scroll_cards=True,
    )
plt.close("all")
```

### Objective 4 — Offline 6-Workspace Studio & `.xkcdmc.json` Round-Trips

The standalone HTML Studio (`xm.view_structure()`, `xm.export_interactive_html()`, or `book/_static/interactive_studio.html`) runs **100% offline** across desktop and mobile viewports (`320–1920` CSS px, WCAG 2.2 AA) with six shared-state workspaces:

1. **`1. 3D Structure & Defects`:** Raycast picking, periodic ghost resolution to canonical `site_id`s, 230 ITA space groups, 118-element Periodic Table doping, slabs, Voronoi interstitials, LLL MIC validation, and **Pristine vs. Modified Split Diff**.
2. **`2. 2D Plots & Spectra`:** Live Cromer–Mann powder XRD computed directly from the edited 3D crystal plus 9 additional 2D spectroscopy, electronic, electrochemistry, thermo, NEB, and MLIP parity sub-modes.
3. **`3. Trajectories & Animations`:** Docked 2D $\Delta E(t)$ / `RMSD(t)` sparkline timeline synchronized 1:1 with the 3D viewport and turntable keyframing.
4. **`4. Project (.xkcdmc.json)`:** Schema v1.0 project manifest, commercial-safe font verification, and `gui_only_transforms` reproducibility audit.
5. **`5. Character & Props`:** Interactive 7-joint FK rig, 17 roles, 29 poses, 21 props, 18 icons, and standalone SVG/Python snippet export.
6. **`6. Figure & Comic Composer`:** Millimeter WYSIWYG layout board across 7 templates with live 3D/2D scene slots and a mobile **Panel & Card Stack Editor**.

```python
import xkcd_matchem as xm

# Build and edit deterministically via StructureSession (< 1e-12 A JS parity)
session = xm.StructureSession(xm.load_sample("nacl.cif"))
session.dope_sublattice("Na", "K", fraction=0.25, seed=7)
session.create_vacancy(site_id=1)

# Package into a versioned .xkcdmc.json v1.0 StudioProject & emit PEP-8 Python
project = xm.StudioProject(
    metadata=xm.ProjectMetadata(title="K-Doped NaCl Defect Study"),
    theme=xm.ProjectTheme(preset="classic", precise_mode=False),
    structures={"doped_nacl": session.to_dict()},
)
script_src = xm.project_to_python(project)
assert "StructureSession" in script_src or "dope_sublattice" in script_src
```

---

## Part II: Scientific Models & Recipes Across All 15 Domains

<figure class="xm-gallery-figure">
  <img src="_static/gallery/m7_scientific_expansion.png" loading="lazy" decoding="async" alt="Six-panel scientific expansion showcase: Suzuki-Miyaura catalytic cycle, 3-column fragment MO diagram, Nyquist EIS Randles semicircle, NaCl Rietveld refinement, direct-gap Tauc optical onset, and Arrhenius Student-t regression" />
</figure>

### Domain 1 — Molecular & Biomolecular Chemistry (3D & 2D Skeletal Depiction)

<figure class="xm-gallery-figure">
  <img src="_static/gallery/molecules_3d_2d.png" loading="lazy" decoding="async" alt="3D ball-and-stick and 2D skeletal molecular depictions with condensed heteroatom groups and stereobonds" />
</figure>

- **Mathematical Definition:** When explicit topology (`SDF`, `MOL2`, PDB `CONECT`) is absent, covalent bonds are perceived between sites $(i, j)$ satisfying $d_{\min} \le \|\mathbf{r}_j - \mathbf{r}_i\|_2 \le f_{\mathrm{tol}}(r_{\mathrm{cov}, i} + r_{\mathrm{cov}, j})$ (`f_tol = 1.20`), and integer/aromatic bond orders $b_{ij} \in \{1, 1.5, 2, 3\}$ are assigned from BODR covalent radii ratios and formal valence deficits.
- **Physical Interpretation:** Preserves true 3D Cartesian geometry (`mode="3d"`) or projects planar/conformational skeletons (`mode="2d"`) onto unified Angstrom coordinates while condensing polar heteroatom protons (`-OH`, `-NH2`, `-SH`) in `show_hydrogens="polar"` mode.
- **Required Inputs, Units & Conventions:** Cartesian coordinates in $\text{\AA}$ (`AtomsData` or `.xyz`/`.sdf`/`.mol2`/`.pdb`); dummy biomolecular PDB `CRYST1` boxes without periodic covalent percolation automatically normalize to `pbc=(False, False, False)`.
- **Assumptions & Validity Range:** Heuristic covalent-radius bond perception targets neutral main-group and standard coordination complexes near equilibrium bond lengths.
- **Primary Reference Citation:** Guha, R. et al., *J. Chem. Inf. Model.* **46**, 991–998 (2006) (Blue Obelisk BODR covalent radii).
- **Known Limitations:** Transition-metal agostic, multi-center ($\eta^5$-Cp), or highly stretched transition-state distances should supply explicit `Bond` lists or `SDF`/`PDB CONECT` records; 3D-free graph-to-2D ring layout without RDKit is deferred (`B1`).

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

with xm.xkcd_style("classic"):
    fig, (ax3d, ax2d) = plt.subplots(1, 2, figsize=(8.6, 3.8))
    xm.plot_molecule("alaninedipeptide.pdb", ax=ax3d, title="3D Peptide")
    xm.plot_molecule("aspirin.xyz", ax=ax2d, mode="2d", title="2D Aspirin")
plt.close("all")
```

---

### Domain 2 — Crystallography, 230 ITA Space Groups, Disorder & Wulff Shapes

<figure class="xm-gallery-figure">
  <img src="_static/gallery/crystal_polyhedra_xrd.png" loading="lazy" decoding="async" alt="Periodic unit cells, Miller planes, TiO6 coordination polyhedra, slabs, and powder XRD" />
</figure>

#### M2 Symmetry, Niggli Reduction, Supercells & Equilibrium Wulff Polyhedra

- **Mathematical Definition:**
  - *Space-Group Closure (230 ITA Groups):* Given affine Seitz generators $\{(\mathbf{W}_g, \mathbf{w}_g)\}$ on fractional coordinates $\mathbf{f} \in [0, 1)^3$, equivalent orbits are generated via $\mathbf{f}' \equiv \mathbf{W}_g \mathbf{f} + \mathbf{w}_g \pmod 1$ and deduplicated under LLL-reduced minimum-image distance $\|\Delta\mathbf{r}\|_{\mathrm{MIC}} < \epsilon_{\mathrm{sym}}$.
  - *General $3\times 3$ Supercells:* For integer matrix $\mathbf{P} \in \mathbb{Z}^{3\times 3}$ with $\det\mathbf{P} \ge 1$, the transformed row-vector cell is $\mathbf{A}' = \mathbf{P}\mathbf{A}$ with exact volume $V' = (\det\mathbf{P})\,V_0$.
  - *Equilibrium Wulff Construction:* Given orientation-dependent surface energies $\gamma(\mathbf{h})$, the equilibrium crystal shape is the bounded convex polyhedron

    $$W = \left\{ \mathbf{x} \in \mathbb{R}^3 \;\middle|\; \hat{\mathbf{n}}_{hkl} \cdot \mathbf{x} \le \gamma_{hkl} \;\;\forall (hkl) \right\}$$

- **Physical Interpretation:** Minimizes total anisotropic surface free energy $\oint_{\partial W} \gamma(\hat{\mathbf{n}})\,dA$ at constant volume (Gibbs–Wulff theorem), while `AtomsData.site_species` represents substitutional partial occupancy (e.g., $\mathrm{Fe_{0.5}Mn_{0.5}}$) on a single crystallographic site without unphysical $d = 0\text{ \AA}$ atom overlap.
- **Required Inputs, Units & Conventions:** Row-vector lattice matrix $\mathbf{A} \in \mathbb{R}^{3\times 3}$ in $\text{\AA}$; surface energies $\gamma_{hkl} > 0$ in $\mathrm{J/m^2}$ or $\mathrm{eV/\AA^2}$; space-group numbers $1\text{–}230$ (with explicit `origin_choice=1|2` across all 24 two-origin groups).
- **Assumptions & Validity Range:** Wulff shapes assume macroscopic continuum thermodynamics (neglecting edge/corner energies and substrate epitaxy); `realize_disordered_supercell` samples uncorrelated random site occupations matching target stoichiometry up to discrete supercell denominator rounding $1 / N_{\mathrm{sites}}$.
- **Primary Reference Citation:** Wulff, G., *Z. Kristallogr.* **34**, 449–530 (1901); Křivý, I. & Gruber, B., *Acta Crystallogr. A* **32**, 297–298 (1976) (Niggli reduction).
- **Known Limitations:** Incommensurately modulated `(3+d)D` superspace CIFs and magnetic `mCIF` groups are outside the 3D 230-group table; `realize_disordered_supercell` does not optimize Warren–Cowley short-range order (SQS).

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

si = xm.load_sample("si_diamond.cif")
sym = xm.analyze_symmetry(si, symprec=1e-3)
prim = xm.find_primitive_cell(si)
mos2_rt3 = xm.make_supercell(
    xm.load_sample("mos2_2h.poscar"),
    [[2, 1, 0], [-1, 1, 0], [0, 0, 1]],
)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.0))
    xm.plot_crystal(
        mos2_rt3,
        ax=ax1,
        title=f"MoS2 (rt3 x rt3) | Si SG #{sym.space_group_number}",
    )
    xm.plot_wulff_shape(
        prim,
        {(1, 1, 1): 1.24, (1, 0, 0): 1.39, (1, 1, 0): 1.48},
        ax=ax2,
        title="Si Equilibrium Wulff Polyhedron",
    )
plt.close("all")
```

---

### Domain 3 — Surface Slabs, Alloy Doping, Point/Planar Defects & MIC Validation

- **Mathematical Definition:**
  - *Nonorthogonal LLL Minimum-Image Clash & Self-Image Check (`validate_structure`):* Using Gauss/LLL basis reduction $\tilde{\mathbf{A}} = \mathbf{U}\mathbf{A}$ (`det U = ±1`) and Gram-bounded integer search, minimum periodic pair separations $d_{ij}^{\mathrm{MIC}} = \min_{\mathbf{n} \in \mathbb{Z}_{\mathrm{pbc}}^3} \|\mathbf{r}_j - \mathbf{r}_i + \mathbf{n}\mathbf{A}\|_2$ are flagged as covalent clashes when $d_{ij}^{\mathrm{MIC}} < f_{\mathrm{clash}}(r_{\mathrm{cov}, i} + r_{\mathrm{cov}, j})$ (`f_clash = 0.70`), and periodic defect self-interaction is flagged when the Wigner–Seitz diameter $d_{\mathrm{self}} = 2\,r_{\mathrm{WS}} < 8.0\text{ \AA}$.
  - *Defect Formation Energy Envelope (`plot_defect_formation`):*

    $$E^f[X^q](E_F) = E_{\mathrm{tot}}[X^q] - E_{\mathrm{tot}}[\mathrm{host}] - \sum_i n_i \mu_i + q(E_{\mathrm{VBM}} + E_F) + E_{\mathrm{corr}}^q$$

    with thermodynamic transition levels $\varepsilon(q_1/q_2) = (E^f[X^{q_2}](0) - E^f[X^{q_1}](0)) / (q_1 - q_2)$ along the lower convex envelope $\min_q E^f[X^q](E_F)$.
- **Physical Interpretation:** Constructs `(hkl)` slabs (flagging Tasker out-of-plane dipole moments), seeded alloy substitutions (`DopingReport`), 3D Voronoi interstitial pockets, generalized stacking faults, mirror twins, and Volterra dislocations (`mode="atomistic"` physical coordinates vs. `mode="schematic"` textbook illustrations blocked from silent DFT export).
- **Required Inputs, Units & Conventions:** Coordinates in $\text{\AA}$, energies in $\mathrm{eV}$, Fermi energy $E_F$ referenced to $E_{\mathrm{VBM}} = 0\text{ eV}$.
- **Assumptions & Validity Range:** `validate_structure` tests **geometric and crystallographic sanity only** — never electronic convergence, phonon dynamical stability ($\omega^2 > 0$), or thermodynamic hull stability ($E_{\mathrm{hull}} = 0$). Structural edits are **never** implicitly relaxed unless `xm.relax_structure(atoms, calculator=...)` is explicitly invoked.
- **Primary Reference Citation:** Wulff, G., *Z. Kristallogr.* **34**, 449–530 (1901); Krivý, I. & Gruber, B., *Acta Crystallogr. A* **32**, 297–298 (1976).
- **Known Limitations:** Continuum Volterra dislocation fields are non-periodic along directions normal to the dislocation line unless embedded in a dipole/quadrupole cell; self-consistent Brouwer defect-equilibria solvers are deferred (`B6`).

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

si_sc = xm.make_supercell(xm.load_sample("si_diamond.cif"), (2, 2, 2))
si_def = xm.create_vacancy(si_sc, site_id=0)
si_def = xm.create_interstitial(si_def, "C", position="voronoi", rank=0)
report = xm.validate_structure(si_def, reference=si_sc)
assert report.is_geometrically_valid

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.0))
    slab = xm.build_slab(xm.load_sample("si_diamond.cif"), (1, 1, 1), layers=4)
    xm.plot_slab(slab, ax=ax1, title="Cleaved Si(111) Slab")
    xm.plot_defect_formation(
        {"V_O": [(2, -0.4), (0, 1.3)], "O_i": [(0, 1.9), (-2, 4.8)]},
        band_gap=3.2,
        ax=ax2,
        title="Oxide Defect Envelope",
    )
plt.close("all")
```

---

### Domain 4 — Electronic Structure, VASP PDOS, COHP & 14-Bravais Brillouin Zones

<figure class="xm-gallery-figure">
  <img src="_static/gallery/brillouin_cohp_volcano.png" loading="lazy" decoding="async" alt="First Brillouin zone k-path, LOBSTER -pCOHP bonding analysis, Sabatier catalysis volcano, and defect transition levels" />
</figure>

#### M7 14-Bravais Setyawan–Curtarolo First Brillouin Zones & VASP `DOSCAR` PDOS

- **Mathematical Definition:** Given primitive real-space row vectors $\mathbf{A}_p$, the physics-convention reciprocal basis is $\mathbf{B} = 2\pi(\mathbf{A}_p^{-1})^\top$ ($\text{\AA}^{-1}$). The first Brillouin zone is the Wigner–Seitz Voronoi cell around $\Gamma = \mathbf{0}$:

  $$\mathrm{BZ}_1 = \left\{ \mathbf{k} \in \mathbb{R}^3 \;\middle|\; \mathbf{k} \cdot \mathbf{G} \le \frac{1}{2}\|\mathbf{G}\|_2^2 \;\;\forall \mathbf{G} \in \Lambda^* \setminus \{\mathbf{0}\} \right\}, \quad V_{\mathrm{BZ}} = \frac{(2\pi)^3}{|\det \mathbf{A}_p|}$$

  with Euler characteristic $V - E + F = 2$. High-symmetry points and paths are classified across **all 14 3D Bravais lattices**: `CUB`, `FCC`, `BCC`, `TET`, `BCT` (`BCT1`/`BCT2`), `ORC`, `ORCF` (`ORCF1`/`ORCF2`/`ORCF3`), `ORCI`, `ORCC`, `HEX`, `RHL` (`RHL1`/`RHL2`), `MCL`, `MCLC`, and `TRI`.
- **Physical Interpretation:** Maps crystal momentum paths for Kohn–Sham dispersion $E_{n\mathbf{k}}$, site/orbital-projected VASP `DOSCAR` PDOS (`s`, `p`, `d`, `f` channels), occupation-aware fundamental/direct/indirect band gaps (`BandGapResult`), and LOBSTER $-\mathrm{pCOHP}(E)$ bonding ($>0$) vs. antibonding ($<0$) lobes.
- **Required Inputs, Units & Conventions:** Lattice vectors in $\text{\AA}$, reciprocal vectors in $\text{\AA}^{-1}$ ($2\pi$ factor included), energies in $\mathrm{eV}$ shifted to $E_F = 0\text{ eV}$ when `shift_fermi=True`.
- **Assumptions & Validity Range:** Metric-tolerance Bravais classification assumes standard reduced/conventional lattice orientations (pass `backend="seekpath"` when optional `seekpath` is installed for arbitrary space-group settings); DFT Kohn–Sham gaps systematically underestimate quasiparticle $GW$ gaps.
- **Primary Reference Citation:** Setyawan, W. & Curtarolo, S., *Comput. Mater. Sci.* **49**, 299–312 (2010).
- **Known Limitations:** Built-in `read_doscar` extracts collinear spin-unpolarized and spin-polarized `s/p/d/f` blocks; non-collinear spinor magnetizations and 2D Fermi-surface contours (`B4`) are deferred.

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

# Body-centered tetragonal (BCT) cell -> Setyawan-Curtarolo high-symmetry path
bct_cell = np.array(
    [[-1.65, 1.65, 2.40], [1.65, -1.65, 2.40], [1.65, 1.65, -2.40]]
)
bz = xm.compute_brillouin_zone(bct_cell)

with xm.xkcd_style("classic"):
    fig = plt.figure(figsize=(8.8, 4.0))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    xm.plot_brillouin_zone(bz, ax=ax1, title="BCT First Brillouin Zone")
    xm.plot_cohp("si_cohp.lobster", ax=ax2, title="Si-Si -pCOHP Bonding")
plt.close("all")
```

---

### Domain 5 — Quantum Chemistry: 3-Column Fragment MO Interactions, Spin Ladders & 3D Isosurfaces

<figure class="xm-gallery-figure">
  <img src="_static/gallery/mo_and_cube.png" loading="lazy" decoding="async" alt="Molecular orbital energy ladder, 3D HOMO volumetric isosurface, and zero-skipping volumetric slice" />
</figure>

#### M7 3-Column Fragment Correlation (`A — AB — B`) & Spin-Polarized $\alpha/\beta$ Ladders

- **Mathematical Definition:** Given discrete canonical or Kohn–Sham orbital levels $\{\varepsilon_i, n_i, \sigma_i\}$ ($\sigma_i \in \{\alpha, \beta\}$), two-center orbital interaction lowers the in-phase bonding combination and raises the out-of-phase antibonding combination ($|\Delta E_+|\ge |\Delta E_-|$ with overlap $S_{AB} > 0$). Volumetric isosurfaces extract $\mathcal{S}(\pm c) = \{\mathbf{r} \in \mathbb{R}^3 \mid \psi(\mathbf{r}) = \pm c\}$ via Kuhn 6-tetrahedra Marching Tetrahedra.
- **Physical Interpretation:** Visualizes frontier orbital hybridization (`Fragment A — Complex AB — Fragment B`) with dashed `sw.guide` correlation lines, open-shell unrestricted $\alpha/\beta$ spin splitting (`split_spin="auto"`), HOMO–LUMO gaps, and depth-partitioned pen-and-ink 3D orbital lobes (`8` shading styles).
- **Required Inputs, Units & Conventions:** Orbital energies in $\mathrm{eV}$ (`MolecularOrbitals`), occupations $n_i \in [0, 2]$ (restricted) or $[0, 1]$ (spin-polarized `spin=["alpha", ..., "beta", ...]`); Gaussian `.cube` grids converted automatically from Bohr to $\text{\AA}$ via `CODATA2022`.
- **Assumptions & Validity Range:** One-electron orbital correlation ladders are Koopmans/Kohn–Sham single-determinant pictures; `correlations="auto"` pairs fragment and complex orbitals by energy-window proximity when explicit symmetry/overlap indices `(side, frag_idx, complex_idx)` are not supplied.
- **Primary Reference Citation:** Mohr, P. J. et al., *Rev. Mod. Phys.* **97**, 025002 (2025) (`CODATA2022` $a_0$ & $E_h$ conversions).
- **Known Limitations:** Multi-configurational active-space occupation entanglement and ab-initio Racah $B, C$ multiplet terms in `plot_crystal_field` (which uses schematic point-charge barycenter splitting) are outside single-determinant ladders.

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

frag_a = xm.MolecularOrbitals(
    energies=np.array([-13.6, -10.2]),
    occupations=np.array([2.0, 2.0]),
    labels=["1sigma", "2sigma"],
)
frag_b = xm.MolecularOrbitals(
    energies=np.array([-11.4, -7.8]),
    occupations=np.array([2.0, 0.0]),
    labels=["pi", "pi*"],
)
complex_ab = xm.MolecularOrbitals(
    energies=np.array([-14.4, -12.1, -9.5, -6.4]),
    occupations=np.array([2.0, 2.0, 2.0, 0.0]),
    labels=["1a1", "1b1", "2a1", "2b1*"],
)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    xm.plot_mo_diagram(
        complex_ab,
        ax=ax1,
        left_fragment=frag_a,
        right_fragment=frag_b,
        fragment_labels=("Donor A", "Adduct AB", "Acceptor B"),
        correlations="auto",
        title="3-Column Fragment MO Diagram",
    )
    xm.plot_isosurface(
        "water_homo.cube",
        ax=ax2,
        shade="crosshatch",
        title="H2O HOMO (Crosshatched)",
    )
plt.close("all")
```

---

### Domain 6 — X-Ray Diffraction & Quantitative Rietveld Difference Profiles

- **Mathematical Definition:**
  - *Kinematical Powder XRD (`compute_xrd`):* For reciprocal reflections $\mathbf{G}_{hkl}$ satisfying Bragg's law $\lambda = 2 d_{hkl}\sin\theta$ ($s = \sin\theta/\lambda = 1/(2 d_{hkl})$), the occupancy-weighted structure factor and Lorentz–polarization intensity are

    $$F_{hkl} = \sum_{j=1}^{N} \left(\sum_{\alpha} c_{j,\alpha}\,f_\alpha(s)\right) e^{-B s^2} e^{2\pi i (h u_j + k v_j + l w_j)}, \quad I_{hkl} \propto |F_{hkl}|^2 \frac{1 + \cos^2(2\theta)}{\sin^2\theta \cos\theta}$$

    where $f_\alpha(s) = \sum_{m=1}^{4} a_m e^{-b_m s^2} + c$ (Cromer–Mann for $Z = 2\text{–}103$) and $f_{\mathrm{H}}(s) = (1 + (2\pi a_0 s)^2)^{-2}$ (exact spherical $1s$).
  - *Rietveld Difference Profile (`plot_rietveld`):* Displays observed step intensities $y_{\mathrm{obs}}(2\theta_i)$, calculated profile $y_{\mathrm{calc}}(2\theta_i)$ (`sw.overlay`), phase Bragg tick positions, residual curve $\Delta y_i = y_{\mathrm{obs}, i} - y_{\mathrm{calc}, i}$ around a straight $y = 0$ guide, and weighted profile R-factor $R_{\mathrm{wp}} = \sqrt{\sum w_i (y_{\mathrm{obs},i} - y_{\mathrm{calc},i})^2 / \sum w_i y_{\mathrm{obs},i}^2}$ with $\chi^2 = (R_{\mathrm{wp}} / R_{\mathrm{exp}})^2$.
- **Physical Interpretation:** Connects atomic Wyckoff positions and site occupancies (`AtomsData.site_species`) to powder Bragg peak intensities, and inspects full-pattern refinement residuals for peak-shape asymmetry, strain, or unindexed impurity phases.
- **Required Inputs, Units & Conventions:** $2\theta$ in degrees, X-ray wavelength $\lambda$ in $\text{\AA}$ (default CODATA 2022 Cu $K\alpha_1 = 1.54059313\text{ \AA}$), isotropic Debye–Waller $B$ in $\text{\AA}^2$.
- **Assumptions & Validity Range:** `compute_xrd` assumes an ideal random powder average in the kinematical single-scattering limit; `plot_rietveld` visualizes pre-computed or externally refined $(y_{\mathrm{obs}}, y_{\mathrm{calc}})$ profiles.
- **Primary Reference Citation:** Cromer, D. T. & Mann, J. B., Los Alamos Report **LA-3816** (1968); *Acta Crystallogr. A* **24**, 321–324 (1968); Mohr, P. J. et al., *Rev. Mod. Phys.* **97**, 025002 (2025).
- **Known Limitations:** `compute_xrd` omits anomalous dispersion ($f' + i f''$), sample absorption, dynamical extinction, March–Dollase preferred orientation, and axial-divergence peak asymmetry (it is a forward kinematical calculator, not a Rietveld nonlinear refinement engine).

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

spec = xm.compute_xrd(xm.load_sample("nacl.cif"), two_theta_range=(20.0, 80.0))
rng = np.random.default_rng(42)
y_calc = spec.y + 3.0
y_obs = y_calc + rng.normal(0.0, 0.9, size=spec.x.size)
ticks = [pk.position for pk in spec.peaks[:6]]

with xm.xkcd_style("classic"):
    fig, (ax_top, ax_diff) = xm.plot_rietveld(
        spec.x,
        y_obs,
        y_calc,
        bragg_ticks={"NaCl (Fm-3m)": ticks},
        r_wp=4.2,
        chi2=1.18,
    )
plt.close("all")
```

---

### Domain 7 — Vibrational, Optical, XPS, $^1\mathrm{H}$ NMR & Tauc Band-Gap Spectroscopy

<figure class="xm-gallery-figure">
  <img src="_static/gallery/spectroscopy.png" loading="lazy" decoding="async" alt="Broadened IR and UV-Vis spectra with underlying stick transitions behind primary curves" />
</figure>

#### M7 Tauc Optical Gap Extrapolation, Shirley XPS Background & First-Order $^1\mathrm{H}$ NMR

- **Mathematical Definition:**
  - *Tauc Relation (`plot_tauc`):* Near a parabolic band edge of optical gap $E_g^{\mathrm{opt}}$, the interband absorption coefficient $\alpha(h\nu)$ obeys

    $$(\alpha h\nu)^n = B\,(h\nu - E_g^{\mathrm{opt}})$$

    with exponent $n = 2$ (`"direct"` allowed), $n = 1/2$ (`"indirect"` allowed), $n = 2/3$ (`"direct_forbidden"`), or $n = 1/3$ (`"indirect_forbidden"`). Ordinary least squares over the linear onset window $y = m(h\nu) + b$ yields the x-intercept $E_g^{\mathrm{opt}} = -b / m$ and delta-method $1\sigma$ uncertainty $\sigma_{E_g}$.
  - *Iterative Shirley XPS Background (`compute_shirley_background`):* Solves the integral equation $B^{(k+1)}(E) = I_{\mathrm{low}} + (I_{\mathrm{high}} - I_{\mathrm{low}}) \frac{\int_{E_{\mathrm{low}}}^{E} [I(E') - B^{(k)}(E')]\,dE'}{\int_{E_{\mathrm{low}}}^{E_{\mathrm{high}}} [I(E') - B^{(k)}(E')]\,dE'}$ to convergence.
  - *First-Order $^1\mathrm{H}$ NMR (`expand_nmr_multiplet`):* Recursive tree splitting $\nu \pm J_{ij} / (2 \nu_0)$ ($\nu_0$ in $\mathrm{MHz}$, $\delta$ in $\mathrm{ppm}$).
- **Physical Interpretation:** Extracts optical absorption onsets ($E_g^{\mathrm{opt}}$), subtracts inelastic photoelectron scattering steps in core-level XPS, and constructs weak-coupling spin-spin NMR multiplets with step integrals.
- **Required Inputs, Units & Conventions:** Photon energy $h\nu$ in $\mathrm{eV}$, absorption $\alpha$ in $\mathrm{cm^{-1}}$ or absorbance $A$ (arb. units); XPS binding energy in $\mathrm{eV}$ (`invert_x=True` IUPAC convention); NMR chemical shift $\delta$ in $\mathrm{ppm}$ relative to TMS at $0\text{ ppm}$.
- **Assumptions & Validity Range:** Tauc extrapolation assumes parabolic 3D bands without dominant below-gap excitonic peaks or Urbach defect tails skewing the baseline; NMR splitting assumes weak coupling $|\Delta\nu| / J \gg 10$.
- **Primary Reference Citation:** Tauc, J., Grigorovici, R. & Vancu, A., *Phys. Status Solidi* **15**, 627–637 (1966); Shirley, D. A., *Phys. Rev. B* **5**, 4709–4714 (1972).
- **Known Limitations:** Kubelka–Munk diffuse-reflectance $F(R_\infty)$ preprocessing or sub-gap baseline subtraction must be applied before `plot_tauc` when strong Mie scattering background is present; second-order AB roofing, 2D COSY/HSQC, and Doniach–Šunjić asymmetric metallic XPS lineshapes are deferred (`B5`).

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

hv = np.linspace(1.8, 3.4, 140)
alpha = np.where(
    hv > 2.40, 1.2e4 * np.sqrt(np.maximum(hv - 2.40, 0.0)) / hv, 40.0
)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.0))
    xm.plot_tauc(
        hv,
        alpha,
        transition="direct",
        fit_window=(2.55, 3.20),
        ax=ax1,
    )
    xm.plot_nmr(
        shifts_ppm=[7.28, 3.66, 1.24],
        couplings_hz=[0.0, 7.1, 7.1],
        multiplicities=["s", "q", "t"],
        integrals=[5, 2, 3],
        ax=ax2,
        title="1H NMR (400 MHz)",
    )
plt.close("all")
```

---

### Domain 8 — Electrochemistry: Quantitative Nernstian Pourbaix, Randles EIS, Voltammetry & Batteries

<figure class="xm-gallery-figure">
  <img src="_static/gallery/electrochem_crystalfield_nmr.png" loading="lazy" decoding="async" alt="Cyclic voltammetry, crystal-field d-orbital splitting, 1H NMR multiplet trees, and Shirley XPS deconvolution" />
</figure>

#### M7 Quantitative Nernstian Pourbaix Solver & Nyquist/Bode Randles EIS

- **Mathematical Definition:**
  - *Nernstian Pourbaix Free-Energy Potential (`compute_pourbaix_diagram`):* Balancing aqueous species normalized to one conserved metal atom via $\mathrm{H_2O}$ ($\Delta G_{\mathrm{H_2O}}^\circ = 0$ convention on the SHE scale), $\mathrm{H^+}$, and $e^-$, the electrochemical grand potential of species $i$ at temperature $T$ and activity $a_i$ is

    $$\mu_i(\mathrm{pH}, E) = \Delta G_i^\circ + k_B T \ln a_i - n_{\mathrm{H}^+, i}\,k_B T \ln(10)\,\mathrm{pH} - n_{e, i}\,e E$$

    Predominance regions minimize $\mu_i(\mathrm{pH}, E)$, overlaid with the $\mathrm{H_2/H^+}$ ($E = -\frac{k_B T \ln 10}{e}\mathrm{pH}$, slope $-0.059159\text{ V/pH}$ at $298.15\text{ K}$) and $\mathrm{O_2/H_2O}$ ($+1.229\text{ V}$ at $\mathrm{pH}=0$) water stability window.
  - *Generalized Randles Impedance (`compute_randles_eis`, `fit_randles_eis`, `plot_eis`):* For angular frequency $\omega = 2\pi f$, series resistance $R_s$, charge-transfer resistance $R_{\mathrm{ct}}$, double-layer capacitance / CPE $Z_{\mathrm{dl}}^{-1} = C_{\mathrm{dl}}(j\omega)^\alpha$ ($\alpha \in (0, 1]$), and semi-infinite Warburg diffusion $Z_W = \sigma_W (1 - j)/\sqrt{\omega}$,

    $$Z(\omega) = R_s + \frac{1}{C_{\mathrm{dl}}(j\omega)^\alpha + \left(R_{\mathrm{ct}} + \sigma_W (1 - j)\omega^{-1/2}\right)^{-1}}$$

- **Physical Interpretation:** Predicts pH–potential corrosion/passivation/immunity phase maps from standard Gibbs energies $\Delta G_i^\circ$ and separates ohmic electrolyte resistance ($R_s$), interfacial kinetic semicircle diameter ($R_{\mathrm{ct}}$), and $45^\circ$ mass-transport Warburg tails on equal-aspect Nyquist plots (`aspect="equal"`).
- **Required Inputs, Units & Conventions:** $\Delta G_i^\circ$ in $\mathrm{eV}$ (`CODATA2022`), $E$ in $\mathrm{V\ vs.\ SHE}$, dissolved ion concentration in $\mathrm{mol/L}$ (default $10^{-6}\text{ M}$), EIS frequencies $f$ in $\mathrm{Hz}$, impedances $Z', -Z''$ in $\Omega$.
- **Assumptions & Validity Range:** Ideal dilute-solution Nernstian activities ($a_i = c_i / c^\circ$, unit solid/water activity) for single-metal aqueous systems at constant $T$ (default $298.15\text{ K}$); Randles EIS assumes linear small-signal response ($\delta E \lesssim 10\text{ mV}$) and stationary causality (Kramers–Kronig validity).
- **Primary Reference Citation:** Pourbaix, M., *Atlas of Electrochemical Equilibria in Aqueous Solutions* (Pergamon, 1966); Randles, J. E. B., *Discuss. Faraday Soc.* **1**, 11–19 (1947); Mohr, P. J. et al., *Rev. Mod. Phys.* **97**, 025002 (2025).
- **Known Limitations:** Multi-element non-stoichiometric alloy co-precipitation Pourbaix tie-lines, Pitzer high-ionic-strength activity coefficients, and arbitrary multi-transmission-line porous-electrode EIS networks require specialized electrochemistry packages.

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

zn_species = [
    xm.PourbaixSpecies("Zn(s)", delta_g0_ev=0.0, n_electrons=0, n_protons=0),
    xm.PourbaixSpecies(
        "Zn2+(aq)",
        delta_g0_ev=-1.525,
        n_electrons=-2,
        n_protons=0,
        concentration=1e-6,
        phase="aqueous",
    ),
    xm.PourbaixSpecies(
        "ZnO(s)", delta_g0_ev=-0.848, n_electrons=-2, n_protons=-2
    ),
    xm.PourbaixSpecies(
        "ZnO2^2-(aq)",
        delta_g0_ev=0.804,
        n_electrons=-2,
        n_protons=-4,
        concentration=1e-6,
        phase="aqueous",
    ),
]
freqs = np.logspace(-1, 5, 45)
z_sim = xm.compute_randles_eis(freqs, r_s=12.0, r_ct=85.0, c_dl=2.5e-5)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    xm.plot_pourbaix(species=zn_species, ax=ax1, title="Zn-H2O Pourbaix")
    xm.plot_eis(
        z_complex=z_sim,
        freq_hz=freqs,
        mode="nyquist",
        fit_randles=True,
        ax=ax2,
    )
plt.close("all")
```

---

### Domain 9 — Lattice Dynamics, Phonon Bands+DOS & Harmonic Phonon Thermodynamics

- **Mathematical Definition:** Integrating positive harmonic phonon frequencies $\{\omega_{\mathbf{q}\nu} > 0\}$ ($x_{\mathbf{q}\nu} = \hbar \omega_{\mathbf{q}\nu} / (k_B T)$, normalized across $N_{\mathbf{q}}$ sampled wavevectors for an $N$-atom unit cell) under Bose–Einstein statistics yields zero-point energy, vibrational Helmholtz free energy, entropy, and isochoric heat capacity:

  $$E_{\mathrm{ZPE}} = \frac{1}{N_{\mathbf{q}}}\sum_{\mathbf{q},\nu} \frac{1}{2}\hbar\omega_{\mathbf{q}\nu}, \quad F_{\mathrm{vib}}(T) = E_{\mathrm{ZPE}} + \frac{k_B T}{N_{\mathbf{q}}}\sum_{\mathbf{q},\nu} \ln\!\left(1 - e^{-x_{\mathbf{q}\nu}}\right)$$

  $$C_V(T) = \frac{k_B}{N_{\mathbf{q}}}\sum_{\mathbf{q},\nu} \frac{x_{\mathbf{q}\nu}^2\,e^{x_{\mathbf{q}\nu}}}{\left(e^{x_{\mathbf{q}\nu}} - 1\right)^2} \xrightarrow{T \gg \Theta_D} 3 N R$$

- **Physical Interpretation:** Couples phonon dispersion branches $\omega_\nu(\mathbf{q})$ with Gaussian-broadened phonon density of states (`plot_phonon_bands_dos`), highlights dynamically unstable imaginary modes ($\omega < -10^{-3}\text{ THz}$), and computes temperature-dependent $C_V(T)$, $S(T)$, and $F(T)$ approaching the classical $3 N R$ Dulong–Petit asymptote (`plot_phonon_thermo`).
- **Required Inputs, Units & Conventions:** Frequencies in $\mathrm{THz}$ ($\omega / 2\pi$; converted via `CODATA2022` Planck constant $h$ and $N_A$), temperatures $T$ in $\mathrm{K}$, $C_V$ and $S$ in $\mathrm{J/(mol\cdot K)}$ per unit cell, $F$ and $E_{\mathrm{ZPE}}$ in $\mathrm{eV}$ and $\mathrm{kJ/mol}$.
- **Assumptions & Validity Range:** Harmonic crystal approximation at fixed volume ($C_V$, not isobaric $C_P$); strictly valid below temperatures where anharmonic phonon–phonon lifetimes or thermal expansion dominate. Imaginary modes ($\omega < -10^{-3}\text{ THz}$) are excluded from Bose–Einstein sums and counted/warned explicitly.
- **Primary Reference Citation:** Mohr, P. J. et al., *Rev. Mod. Phys.* **97**, 025002 (2025) (`CODATA2022` $h, k_B, N_A$).
- **Known Limitations:** Band-path `band.yaml` frequencies provide rapid path-averaged estimates; quantitative bulk thermodynamic integration requires a uniform Monkhorst–Pack $\mathbf{q}$-mesh DOS (`mesh.yaml` or frequency array), and quasi-harmonic $C_P(T) / \alpha_V(T)$ thermal expansion is not included.

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

ph = xm.load_sample("si_phonon_bands.yaml")
thermo = xm.compute_phonon_thermodynamics(ph, [100.0, 300.0, 900.0])
assert thermo is not None

with xm.xkcd_style("classic"):
    fig1, _ = xm.plot_phonon_bands_dos(ph, sigma=0.25)
    fig2, ax2 = xm.plot_phonon_thermo(ph, temp_range=(20.0, 1000.0))
plt.close("all")
```

---

### Domain 10 — Phase Diagrams, Convex Hulls, Equations of State & Catalysis Volcanos

<figure class="xm-gallery-figure">
  <img src="_static/gallery/thermo_hull_eos.png" loading="lazy" decoding="async" alt="Binary convex hull, 3rd-order Birch-Murnaghan equation of state fit, and Pourbaix diagram" />
</figure>

- **Mathematical Definition:**
  - *3rd-Order Isothermal Birch–Murnaghan EOS (`fit_birch_murnaghan`, `plot_eos`):* Defining Eulerian finite strain $f = \frac{1}{2}\left[(V_0 / V)^{2/3} - 1\right]$,

    $$E(V) = E_0 + \frac{9 V_0 B_0}{16}\left\{ \left[(V_0 / V)^{2/3} - 1\right]^3 B_0' + \left[(V_0 / V)^{2/3} - 1\right]^2 \left[6 - 4(V_0 / V)^{2/3}\right] \right\}$$

  - *2D/3D Thermodynamic Convex Hulls (`plot_phase_diagram_2d`, `plot_ternary_phase_diagram`):* Lower convex envelope $\Delta E_{\mathrm{hull}}(x) = \Delta E_f(x) - E_{\mathrm{hull}}(x) \ge 0$ over composition simplex vertices.
- **Physical Interpretation:** Extracts equilibrium cell volume $V_0$, ground-state energy $E_0$, isothermal bulk modulus $B_0$ ($\mathrm{GPa}$), pressure derivative $B_0'$, and $1\sigma$ Jacobian covariance errors (`spans_minimum` check), while convex hulls and Sabatier volcanos (`plot_volcano`) identify thermodynamically stable stoichiometries and optimal descriptor adsorption energies $\Delta G_{\mathrm{ads}}$.
- **Required Inputs, Units & Conventions:** Volumes in $\text{\AA}^3$, energies in $\mathrm{eV}$ (`energy_basis="cell" | "formula_unit" | "atom"`), bulk modulus $B_0$ converted via `1 eV/Å³ = 160.2176634 GPa` (`CODATA2022`).
- **Assumptions & Validity Range:** Continuous single-phase elastic compression without first-order polymorphic phase transitions across the sampled volume bracket $V_{\min} < V_0 < V_{\max}$ (`|f| \lesssim 0.15`); 0 K static formation enthalpies neglect configurational/vibrational $T\Delta S$.
- **Primary Reference Citation:** Murnaghan, F. D., *Proc. Natl. Acad. Sci. U.S.A.* **30**, 244–247 (1944); Birch, F., *Phys. Rev.* **71**, 809–824 (1947).
- **Known Limitations:** Finite-temperature CALPHAD $T\text{–}x$ liquidus/solidus phase diagrams and Ellingham oxide nomographs are deferred (`B7`).

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

vols = np.linspace(36.0, 45.0, 9)
enes = xm.core.wulff.birch_murnaghan_energy(vols, -10.8, 40.2, 98.0, 4.2)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.0))
    xm.plot_eos(vols, enes, ax=ax1, title="Birch-Murnaghan EOS")
    xm.plot_volcano(
        [-0.9, -0.5, -0.25, 0.05, 0.35],
        [-0.75, -0.35, -0.10, -0.22, -0.58],
        labels=["Mo", "Co", "Pt", "Au", "Ag"],
        ax=ax2,
        title="HER Sabatier Volcano",
    )
plt.close("all")
```

---

### Domain 11 — Statistical Mechanics & MD: Einstein $D$ MSD, 2D/3D Periodic RDF & Trajectories

<figure class="xm-gallery-figure">
  <img src="_static/gallery/md_trajectory_rdf.png" loading="lazy" decoding="async" alt="Molecular dynamics trajectory time-series and periodic radial distribution function g(r)" />
</figure>

#### M7 Einstein Diffusion MSD (`plot_msd`) & 1D/2D/3D Periodic RDF (`compute_rdf`)

- **Mathematical Definition:**
  - *Unwrapped Mean-Squared Displacement & Einstein Relation (`Trajectory.msd`, `plot_msd`):* From unwrapped trajectories $\mathbf{r}_i(t)$ in $d \in \{1, 2, 3\}$ dimensions,

    $$\mathrm{MSD}(t) = \frac{1}{N_s}\sum_{i \in S} \left\|\mathbf{r}_i(t) - \mathbf{r}_i(0)\right\|_2^2 \xrightarrow{t \gg \tau_c} 2 d\,D\,t + c_0, \quad D = \frac{1}{2 d}\frac{d\,\mathrm{MSD}}{dt}$$

    converting $1\text{ \AA}^2/\mathrm{ps} = 10^{-4}\text{ cm}^2/\mathrm{s}$.
  - *Periodic Radial Distribution Function (`Trajectory.compute_rdf`):* Integrates spherical shell volumes $V_{\mathrm{shell}}(r_k) = \frac{4\pi}{3}(r_{\mathrm{out},k}^3 - r_{\mathrm{in},k}^3)$ across periodic images with exact finite-size same-species normalization $N_\alpha(N_\alpha - 1)/V_{\mathrm{eff}}$ (and occupied-slab effective volume / planar normalization for partial PBC slabs `pbc=(True, True, False)`).
- **Physical Interpretation:** Distinguishes ballistic/caged sub-diffusive motion ($\alpha \neq 1$) from Fickian self-diffusion ($D$ in $\text{\AA}^2/\mathrm{ps}$ and $\mathrm{cm^2/s}$), tracks solvation-shell coordination peaks in $g_{\alpha\beta}(r)$, and monitors Errington–Debenedetti tetrahedral order $q(t)$ (`plot_md_timeseries(..., quantity="tetrahedral_order")`).
- **Required Inputs, Units & Conventions:** Coordinates in $\text{\AA}$, canonical MD times in $\mathrm{fs}$ (`timestep_ps` optional override when raw frame timestamps are absent), dimensionality $d \in \{1, 2, 3\}$.
- **Assumptions & Validity Range:** Frame-to-frame minimum-image unwrapping requires atomic displacements per saved interval $< r_{\mathrm{WS}}$ (explicit LAMMPS `xu/yu/zu` or `ix/iy/iz` image flags bypass Nyquist aliasing); linear Einstein extraction requires sampling the long-time diffusive regime ($\mathrm{d}\ln\mathrm{MSD}/\mathrm{d}\ln t \approx 1$).
- **Primary Reference Citation:** Einstein, A., *Ann. Phys.* **322**, 549–560 (1905); Errington, J. R. & Debenedetti, P. G., *Nature* **409**, 318–321 (2001).
- **Known Limitations:** Single-origin `r(t) - r(0)` MSD has higher variance at late lag times than multi-origin block-averaged Green–Kubo VACF integrals; 2D free-energy surfaces (FES/PMF) and FFT VACF spectra are deferred (`B9`).

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

# Synthetic 3D Brownian trajectory with analytical D = 0.25 A^2/ps
rng = np.random.default_rng(7)
dt_ps = 0.10
steps = rng.normal(0.0, np.sqrt(2.0 * 0.25 * dt_ps), size=(60, 120, 3))
pos = np.cumsum(steps, axis=0)
frames = [xm.AtomsData(["Li"] * 120, p) for p in pos]
traj = xm.Trajectory(frames, times=np.arange(60) * (dt_ps * 1000.0))

with xm.xkcd_style("classic"):
    fig1, ax1 = xm.plot_msd(traj, fit_window=(1.5, 5.5))
    ice = xm.load_trajectory("water_to_ice.xyz")
    r_oo, g_oo = ice.compute_rdf(r_max=4.2, pair=("O", "O"))
    ax2 = xm.plot_rdf(r_oo, g_oo, title="Water -> Ice O-O g(r)")
plt.close("all")
```

---

### Domain 12 — Chemical Kinetics: Arrhenius, Eyring TST & Coupled Mass-Action ODEs

- **Mathematical Definition:**
  - *Arrhenius Linearization (`fit_arrhenius`, `plot_arrhenius`):*

    $$\ln k(T) = \ln A - \frac{E_a}{R T}$$

  - *Eyring Transition-State Theory (`fit_eyring`, `plot_eyring`):*

    $$\ln\!\left(\frac{k(T)}{T}\right) = \ln\!\left(\frac{\kappa k_B}{h}\right) + \frac{\Delta S^\ddagger}{R} - \frac{\Delta H^\ddagger}{R T}, \quad \Delta G^\ddagger(T_{\mathrm{ref}}) = \Delta H^\ddagger - T_{\mathrm{ref}}\Delta S^\ddagger$$

    Both regressions construct exact two-sided $100(1 - \alpha)\%$ Student-$t$ working-line confidence bands $\hat{y}(x) \pm t_{1-\alpha/2,\,n-2}\,s_{\hat{y}}\sqrt{\frac{1}{n} + \frac{(x - \bar{x})^2}{S_{xx}}}$, drawn *behind* experimental scatter points.
  - *Coupled Elementary Mass-Action ODEs (`solve_kinetics_ode`, `plot_kinetics_ode`):* Integrates $\frac{dc_i}{dt} = \sum_r (\nu_{r,i}^{\mathrm{prod}} - \nu_{r,i}^{\mathrm{react}})\left(k_r \prod_j c_j^{\nu_{r,j}^{\mathrm{react}}} - k_{r,\mathrm{rev}} \prod_j c_j^{\nu_{r,j}^{\mathrm{prod}}}\right)$ via `scipy.integrate.solve_ivp`.
- **Physical Interpretation:** Separates enthalpic ($\Delta H^\ddagger$, $E_a$) and entropic ($\Delta S^\ddagger$, pre-exponential $A$) contributions to thermal rate constants and tracks transient reactive intermediates $[B]_{\max}(t_{\max})$.
- **Required Inputs, Units & Conventions:** Temperatures $T > 0$ in $\mathrm{K}$, rate constants $k > 0$ in $\mathrm{s^{-1}}$ (first-order Eyring standard state; bimolecular $k$ in $\mathrm{M^{-1}\,s^{-1}}$ defines $\Delta S^\ddagger$ relative to $1\text{ M}$ standard concentration), $E_a$ & $\Delta H^\ddagger$ reported in both $\mathrm{eV}$ and $\mathrm{kJ/mol}$ (`CODATA2022`), $\Delta S^\ddagger$ in $\mathrm{J/(mol\cdot K)}$.
- **Assumptions & Validity Range:** Temperature-independent $E_a, \Delta H^\ddagger, \Delta S^\ddagger$ over the fitted interval, thermal equilibrium between reactants and the dividing surface, negligible quantum-mechanical Wigner/Eckart tunneling ($\kappa = 1$ default), and well-mixed isothermal mass-action kinetics.
- **Primary Reference Citation:** Eyring, H., *J. Chem. Phys.* **3**, 107–115 (1935); Mohr, P. J. et al., *Rev. Mod. Phys.* **97**, 025002 (2025).
- **Known Limitations:** Extremely stiff multi-timescale combustion/microkinetic networks (`k_fast / k_slow > 10^9`) should pass `method="Radau"` or `"BDF"` to `solve_kinetics_ode`; non-Arrhenius curved tunneling plots require curved-TST solvers.

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

temps = np.array([300.0, 320.0, 340.0, 360.0, 380.0, 400.0])
r_gas = 8.314462618
rates = (2.08366e10 * temps) * np.exp(-18.0 / r_gas) * np.exp(
    -62000.0 / (r_gas * temps)
)
rxns = [
    {"reactants": {"A": 1}, "products": {"B": 1}, "k": 0.8},
    {"reactants": {"B": 1}, "products": {"C": 1}, "k": 0.3},
]

with xm.xkcd_style("classic"):
    fig1, ax1 = xm.plot_arrhenius(temps, rates)
    fig2, ax2 = xm.plot_eyring(temps, rates)
    fig3, ax3 = xm.plot_kinetics_ode(
        ["A", "B", "C"],
        rxns,
        {"A": 1.0, "B": 0.0, "C": 0.0},
        t_span=(0.0, 12.0),
    )
plt.close("all")
```

---

### Domain 13 — Reaction Mechanisms, Multi-Pathway Profiles, NEB & Radial Catalytic Cycles

<figure class="xm-gallery-figure">
  <img src="_static/gallery/reaction_neb.png" loading="lazy" decoding="async" alt="Multi-step reaction free-energy profile, climbing-image SN2 NEB barrier, and unified-scale 2D reaction scheme" />
</figure>

#### M7 Multi-Pathway $\Delta\Delta G^\ddagger$ Overlays & Radial `plot_catalytic_cycle`

- **Mathematical Definition:**
  - *Comparative Reaction Landscapes (`plot_reaction_profile(..., additional_pathways=...)`):* Plots reference and catalyzed step plateaus $\{G_s^{(p)}\}$ on a shared energy axis, computing effective span/elementary barriers $\Delta G^\ddagger$ and catalytic barrier lowering $\Delta\Delta G^\ddagger = \Delta G_{\mathrm{uncat}}^\ddagger - \Delta G_{\mathrm{cat}}^\ddagger$.
  - *Radial Catalytic Cycle (`plot_catalytic_cycle`):* Places $M$ cycle intermediates on an isotropic circle $\mathbf{c}_m = R(\cos\theta_m, \sin\theta_m)$ ($\theta_m = \frac{\pi}{2} - \frac{2\pi m}{M}$, `aspect="equal"`), connecting turnovers via clockwise `sw.primary` circular arcs and reactant-in / product-out stoichiometry via tangential `sw.overlay` entry/exit arcs.
- **Physical Interpretation:** Communicates how a catalyst stabilizes the rate-determining transition state ($\Delta\Delta G^\ddagger > 0$) while closing a stoichiometric turnover loop without net catalyst consumption.
- **Required Inputs, Units & Conventions:** Energies in $\mathrm{eV}$, $\mathrm{kJ/mol}$, or $\mathrm{kcal/mol}$ (`convert_energy` via `CODATA2022`); cycle `steps` as intermediate labels or `{"label": ..., "delta_g": ...}` mappings plus optional `transfers=[{"step": m, "in": ..., "out": ...}]`.
- **Assumptions & Validity Range:** `plot_catalytic_cycle` is a **Schematic / Illustrative** catalytic network layout (turnovers must satisfy mass and charge balance supplied by the user); `plot_neb` renders supplied MEP/CI-NEB frame energies (`Numerical Analysis` coordinate interpolation is not performed inside the plotter).
- **Primary Reference Citation:** Eyring, H., *J. Chem. Phys.* **3**, 107–115 (1935).
- **Known Limitations:** Energetic span ($\delta E$ Kozuch–Shaik TOF) steady-state microkinetic turnover-frequency integration is not solved automatically inside `plot_catalytic_cycle`.

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    xm.plot_reaction_profile(
        [0.0, 1.45, -0.35],
        labels=["R", "TS", "P"],
        pathway_label="Uncatalyzed",
        additional_pathways=[
            {
                "energies": [0.0, 0.68, -0.35],
                "label": "Pd-Catalyzed",
                "linestyle": "--",
            }
        ],
        ax=ax1,
        title="Catalytic Barrier Lowering",
    )
    xm.plot_catalytic_cycle(
        ["Pd(0)L2", "RPd(II)XL2", "RPd(II)R'L2", "Pd(0)L2 + R-R'"],
        catalyst_center_label="Suzuki-Miyaura\nCycle",
        transfers=[
            {"step": 0, "in": "R-X"},
            {"step": 1, "in": "R'-B(OH)2", "out": "X-B(OH)2"},
            {"step": 3, "out": "R-R'"},
        ],
        ax=ax2,
        title="Radial Catalytic Cycle",
    )
plt.close("all")
```

---

### Domain 14 — Materials Informatics: KDE Parity, Epistemic Uncertainty, Periodic Tables & GNN Graphs

<figure class="xm-gallery-figure">
  <img src="_static/gallery/materials_informatics.png" loading="lazy" decoding="async" alt="MLIP parity benchmark, ternary phase diagram, KDE distribution, and periodic GNN structure graph" />
</figure>

#### M7 Gaussian KDE Point-Density Parity, $\pm 1\sigma/2\sigma$ Uncertainty Ribbons & Residual Insets

- **Mathematical Definition:** Given reference targets $y_i$ and model predictions $\hat{y}_i$ ($i = 1,\dots,N$) with optional per-point predictive standard deviations $\sigma_i$:

  $$\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^N |\hat{y}_i - y_i|, \quad \mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2}, \quad R^2 = 1 - \frac{\sum (\hat{y}_i - y_i)^2}{\sum (y_i - \bar{y})^2}$$

  When `density="kde"` (or `"auto"` for dense clouds), points are colored by bivariate Gaussian kernel density $\hat{f}(y, \hat{y})$ (`scipy.stats.gaussian_kde`), epistemic uncertainty `y_std` renders behind the scatter cloud around a straight $y = x$ `sw.guide` line, and `residual_inset=True` adds a marginal $r_i = \hat{y}_i - y_i$ histogram.
- **Physical Interpretation:** Prevents dense $N > 500$ MLIP energy/force test sets from saturating into an opaque ink blob near $y = x$, while revealing heteroscedastic uncertainty calibration and systematic bias tails.
- **Required Inputs, Units & Conventions:** Matched 1D arrays `y_true`, `y_pred`, and optional non-negative `y_std` in identical physical units (`eV/atom`, `meV/Å`, `GPa`).
- **Assumptions & Validity Range:** Gaussian KDE bandwidth (Scott's rule) assumes non-degenerate 2D variance (`N >= 5` non-collinear points; automatically falls back to solid scatter when singular); $\pm 1\sigma/2\sigma$ coverage assumes approximately Gaussian predictive errors.
- **Primary Reference Citation:** Okabe, M. & Ito, K., *Color Universal Design (CUD)* (2008) (perceptually accessible palettes).
- **Known Limitations:** `plot_parity` visualizes user-supplied `y_std` uncertainties (e.g., committee ensemble spread or GP variance) without performing post-hoc isotonic/conformal recalibration.

```python
import matplotlib.pyplot as plt
import numpy as np
import xkcd_matchem as xm

rng = np.random.default_rng(11)
y_true = rng.normal(-4.5, 1.1, size=320)
y_std = 0.06 + 0.05 * np.abs(y_true + 4.5)
y_pred = y_true + rng.normal(0.0, y_std)

with xm.xkcd_style("classic"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.1))
    xm.plot_parity(
        y_true,
        y_pred,
        y_std=y_std,
        density="kde",
        residual_inset=True,
        unit="eV/atom",
        ax=ax1,
        title="MLIP KDE & Uncertainty Parity",
    )
    xm.plot_structure_graph(
        "si_diamond.cif",
        multi_edges=True,
        ax=ax2,
        title="Si Periodic Quotient Multigraph",
    )
plt.close("all")
```

---

### Domain 15 — Stick-Scientist Comics, Articulated Characters, ScrollCards & Turnkey Layouts

<figure class="xm-gallery-figure">
  <img src="_static/gallery/character_atlas.png" loading="lazy" decoding="async" alt="Complete Character, Pose, Expression, and Prop Atlas driven by storytelling_catalog.json" />
</figure>

- **Mathematical Definition:** Characters are parameterized by a single declarative JSON vector catalog (`storytelling_catalog.json`) and a deterministic **7-joint 2D forward-kinematics (FK) solver** (`torso_lean_deg`, `head_tilt_deg`, `left_arm`, `right_arm`, `left_leg`, `right_leg`, `facing`). Placement uses an isotropic physical-point affine transform $\mathbf{T} = \mathrm{Scale}(s_{\mathrm{pt}}, s_{\mathrm{pt}}) \circ \mathrm{Translation}(x, y)$ so heads remain exact geometric circles ($|w_{\mathrm{px}} / h_{\mathrm{px}} - 1| = 0$) on any subplot aspect ratio, before and after `tight_layout()`.
- **Physical / Visual Interpretation:** Pairs authentic faceless `xkcd`-style scientists (17 classic & neutral scientific role IDs, 29 poses, 10 exterior comic emotes, 21 `+28°` grip-angled props, 18 theme-adaptive icons) with Pillar 6 open borderless `sw.leader` speech ticks and auto-wrapping dark/light `ScrollCard` notes.
- **Required Inputs, Units & Conventions:** `xy` in axes fraction (`coords="axes"`, default) or data units (`coords="data"`), `size` as fraction of axes height, joint overrides in degrees.
- **Assumptions & Validity Range:** **Schematic / Educational Illustration** — 100% original procedural Apache-2.0 geometry (`NOTICE`), defaulting to commercial-safe SIL OFL 1.1 `Patrick Hand` across light and dark themes (`classic` through `dark_chalk` and `blueprint`).
- **Primary Reference Citation:** Okabe, M. & Ito, K., *Color Universal Design (CUD)* (2008) (WCAG-contrasted theme palettes).
- **Known Limitations:** 2D planar rig (`facing="left" | "right"`); out-of-plane 3D skeletal perspective foreshortening is intentionally omitted to preserve authentic flat `xkcd` line-art clarity.

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

panels = [
    xm.ComicPanel(title="1. Unrelaxed Input", caption="Check LLL MIC clashes"),
    xm.ComicPanel(title="2. Live Studio XRD", caption="Doped Bragg shift"),
    xm.ComicPanel(caption="Saved to .xkcdmc.json!"),
]

with xm.xkcd_style("dark_chalk"):
    strip = xm.plot_comic_strip(
        panels,
        col_ratios=(1.0, 1.25, 0.95),
        frameless_panels=(2,),
    )
    xm.draw_stick_scientist(
        strip.axes[0],
        (0.45, 0.12),
        character="safety_lead",
        pose="inspect",
        prop="magnifying_glass",
        speech="d_min = 2.35 A: zero clashes.",
    )
    xm.draw_stick_scientist(
        strip.axes[1],
        (0.42, 0.12),
        character="spectroscopist",
        pose="point",
        prop="pointer",
        speech="Vegard shift on (200)!",
    )
    xm.draw_stick_scientist(
        strip.axes[2],
        (0.50, 0.12),
        character="computationalist",
        pose="cheer",
        expression="eureka",
        speech="< 1e-12 A Python parity!",
    )
plt.close("all")
```

---

## Primary Literature References Cited in This Cookbook

1. **Birch (1947):** Birch, F. "Finite Elastic Strain of Cubic Crystals." *Physical Review* **71**, 809–824 (1947).
2. **CODATA 2022:** Mohr, P. J.; Newell, D. B.; Taylor, B. N.; Tiesinga, E. "CODATA recommended values of the fundamental physical constants: 2022." *Reviews of Modern Physics* **97**, 025002 (2025).
3. **Cromer & Mann (1968):** Cromer, D. T.; Mann, J. B. *X-Ray Scattering Factors Computed from Numerical Hartree-Fock Wave Functions.* Los Alamos Scientific Laboratory Report **LA-3816** (1968); *Acta Crystallographica Section A* **24**, 321–324 (1968).
4. **Einstein (1905):** Einstein, A. "Über die von der molekularkinetischen Theorie der Wärme geforderte Bewegung von in ruhenden Flüssigkeiten suspendierten Teilchen." *Annalen der Physik* **322**, 549–560 (1905).
5. **Errington & Debenedetti (2001):** Errington, J. R.; Debenedetti, P. G. "Relationship between structural order and the anomalies of liquid water." *Nature* **409**, 318–321 (2001).
6. **Eyring (1935):** Eyring, H. "The Activated Complex in Chemical Reactions." *The Journal of Chemical Physics* **3**, 107–115 (1935).
7. **Guha et al. / BODR (2006):** Guha, R. et al. "The Blue Obelisk—Interoperability in Chemical Informatics." *Journal of Chemical Information and Modeling* **46**, 991–998 (2006).
8. **Křivý & Gruber (1976):** Křivý, I.; Gruber, B. "A unified algorithm for determining the reduced (Niggli) cell." *Acta Crystallographica Section A* **32**, 297–298 (1976).
9. **Murnaghan (1944):** Murnaghan, F. D. "The Compressibility of Media under Extreme Pressures." *Proceedings of the National Academy of Sciences of the U.S.A.* **30**, 244–247 (1944).
10. **Okabe & Ito (2008):** Okabe, M.; Ito, K. *Color Universal Design (CUD) — How to make figures and presentations that are friendly to Colorblind people* (2002; rev. 2008).
11. **Pourbaix (1966):** Pourbaix, M. *Atlas of Electrochemical Equilibria in Aqueous Solutions.* Pergamon Press (1966).
12. **Randles (1947):** Randles, J. E. B. "Kinetics of rapid electrode reactions." *Discussions of the Faraday Society* **1**, 11–19 (1947).
13. **Setyawan & Curtarolo (2010):** Setyawan, W.; Curtarolo, S. "High-throughput electronic band structure calculations: Challenges and tools." *Computational Materials Science* **49**, 299–312 (2010).
14. **Shirley (1972):** Shirley, D. A. "High-Resolution X-Ray Photoemission Spectrum of the Valence Bands of Gold." *Physical Review B* **5**, 4709–4714 (1972).
15. **Tauc, Grigorovici & Vancu (1966):** Tauc, J.; Grigorovici, R.; Vancu, A. "Optical Properties and Electronic Structure of Amorphous Germanium." *Physica Status Solidi* **15**, 627–637 (1966).
16. **Wulff (1901):** Wulff, G. "Zur Frage der Geschwindigkeit des Wachsthums und der Auflösung der Krystallflächen." *Zeitschrift für Kristallographie* **34**, 449–530 (1901).
