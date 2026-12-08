# xkcd-matchem: Chemistry & Materials Science Visualization Suite

<div class="xm-hero">
  <p class="xm-hero-lead">
    <strong>Approachable hand-drawn science communication backed by honest periodic geometry.</strong>
    <code>xkcd-matchem</code> turns molecules, crystals, slabs, electronic band structures, spectra, reaction pathways, and MD trajectories into clear figures for lectures, talks, graphical abstracts, and posters — powered by <strong>29 zero-dependency file readers</strong>, a <strong>4-tier stroke hierarchy</strong>, quantitative <code>precise=True</code> straight-line mode, and an <strong>offline 6-Workspace Interactive Studio</strong>.
  </p>
  <div class="xm-cta-row">
    <a class="xm-cta-btn xm-cta-primary" href="_static/interactive_studio.html" target="_blank" rel="noopener">
      Launch Full-Screen 3D Studio
    </a>
    <a class="xm-cta-btn xm-cta-secondary" href="playground.html">
      Embedded Playground
    </a>
    <a class="xm-cta-btn xm-cta-secondary" href="cookbook.html">
      15-Domain Cookbook
    </a>
    <a class="xm-cta-btn xm-cta-secondary" href="gallery.html">
      Explore Visual Gallery
    </a>
    <a class="xm-cta-btn xm-cta-ghost" href="reference/api.html">
      API Reference
    </a>
  </div>
  <div class="xm-meta-strip" aria-label="Platform highlights">
    <span class="xm-pill">Python 3.10+ &middot; NumPy + SciPy + Matplotlib</span>
    <span class="xm-pill">29 Native Readers &middot; 230 ITA Space Groups</span>
    <span class="xm-pill">100% Offline 6-Workspace Studio &amp; Docs</span>
    <span class="xm-pill">SIL OFL 1.1 Commercial-Safe Default Font</span>
  </div>
</div>

<figure class="xm-showcase-banner">
  <img src="_static/gallery/hero_showcase.png" loading="lazy" decoding="async" alt="Six-panel xkcd-matchem showcase spanning 3D aspirin, rutile TiO2 coordination polyhedra, NaCl powder XRD, silicon band structure, SN2 NEB barrier, and binary convex hull" />
</figure>

## Quickstart in Four Lines

Install with `pip install xkcd-matchem` and plot any bundled sample or local simulation output directly — switch seamlessly between playful lecture sketches (`precise=False`, default) and zero-jitter quantitative curve inspection (`precise=True`):

```python
import xkcd_matchem as xm

# Pass precise=True for zero-jitter straight quantitative curves
with xm.xkcd_style("classic", precise=False):
    ax = xm.plot_crystal(
        "si_diamond.cif",
        miller_planes=[(1, 1, 1)],
        crystal_axes="corner",
        title="Si (111)",
    )
    xm.draw_stick_scientist(
        ax,
        xy=(0.12, 0.72),
        size=0.20,
        character="ponytail",
        pose="point",
        speech="Check (111)!",
    )
    xm.save_figure(ax.figure, "si_111.svg")
```

## Animated Workflows in Motion

<div class="xm-media-grid xm-media-grid-3">
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/crystal_orbit.gif" loading="lazy" decoding="async" alt="Orbiting 3D TiO2 coordination polyhedra with depth-sorted octahedral faces" />
    </div>
    <figcaption>
      <strong>3D Coordination Polyhedra Orbit</strong>
      <span>Depth-sorted TiO<sub>6</sub> coordination cages across a locked 360&deg; viewport (<code>xm.animate_orbit</code>).</span>
    </figcaption>
  </figure>
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/water_to_ice_md.gif" loading="lazy" decoding="async" alt="MACE-MPA-0 seeded direct-coexistence water to hexagonal ice MD crystallization with H-bonds and tetrahedral order parameter" />
    </div>
    <figcaption>
      <strong>MACE-MPA-0 Water &rarr; Ice I<sub>h</sub> MD</strong>
      <span>Seeded direct-coexistence ice growth with live dashed H-bonds, order <em>q</em>(<em>t</em>), and &Delta;<em>E</em>(<em>t</em>).</span>
    </figcaption>
  </figure>
  <figure class="xm-figure-card">
    <div class="xm-figure-media">
      <img src="_static/gallery/neb_reaction.gif" loading="lazy" decoding="async" alt="Looping 9-image SN2 climbing-image NEB transition-state trajectory" />
    </div>
    <figcaption>
      <strong>Climbing-Image NEB Pathway</strong>
      <span>9-frame S<sub>N</sub>2 Walden inversion animated with ping-pong transition-state looping (<code>xm.animate_trajectory</code>).</span>
    </figcaption>
  </figure>
</div>

## Pick Your Starting Point

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Interactive 6-Workspace Studio
:link: playground
:link-type: doc
Build &amp; dope 3D crystals, compute live powder XRD, scrub 2D-to-3D trajectories, pose 7-joint FK characters, compose millimeter posters/comics, and export `.xkcdmc.json` + Python code offline.
:::

:::{grid-item-card} Scientific Visualization Cookbook
:link: cookbook
:link-type: doc
Equations, physical interpretations, units, assumptions, primary citations, and `<= 80`-column Python recipes across 4 communication objectives and all 15 scientific domains.
:::

:::{grid-item-card} Visual Gallery & Character Atlas
:link: gallery
:link-type: doc
Browse showcase figures, looping GIFs, and the 17-role articulated Character, Pose, Prop &amp; Icon Atlas — each linked straight to runnable Python code.
:::

:::{grid-item-card} Installation & Setup
:link: installation
:link-type: doc
Install the lightweight core (`numpy`, `scipy`, `matplotlib`), optional ASE/pymatgen/RDKit/cclib bridges, and deterministic contributor virtualenvs.
:::

:::{grid-item-card} Guided Tutorials (01–16)
:link: tutorials/01_quickstart_and_themes
:link-type: doc
Sequential hands-on notebooks from quickstart themes, molecules, crystals, bands, and cubes (`01–05`) through spectra, NEB, MD, hulls, posters, phonons, volcanos, NMR/XPS, animations, and storytelling (`06–16`).
:::

:::{grid-item-card} Architecture, Capabilities & API
:link: reference/architecture
:link-type: doc
Inspect the 10-capability platform design, `.xkcdmc.json` &amp; `StructureSession` parity contracts, 3-tier Fidelity &amp; `B1–B12` Backlog Matrix, 29 parser specs, and domain-split Python API.
:::
::::

:::{note}
**Commercial-Safe Defaults First, Full Control Always**
Every built-in preset, library plot, and Interactive Studio export defaults out of the box to commercial-safe **SIL OFL 1.1 `Patrick Hand`** typography (alongside bundled **`Comic Neue`** under SIL OFL 1.1), pairing cleanly with the **Apache-2.0** codebase. Optional non-commercial **`xkcd Script`** (**CC BY-NC 3.0**) is strictly opt-in via `xm.use_xkcd_script()` and hard-blocked whenever `XM_COMMERCIAL_SAFE=1` is set — see [Citation & Scientific Attributions](reference/attributions.md).
:::

:::{warning}
**Playful Exploration vs. Quantitative Curve Inspection (`precise=True`)**
Intentional xkcd-style path wiggle makes slides, posters, and lectures engaging while straight reference guides (`sketch=(0, 0, 0)`) preserve honest coordinate alignment. Whenever you want exact straight-line peak shoulders or quantitative curve inspection with the same 4-tier stroke hierarchy and Okabe–Ito palettes, wrap your call in `with xm.xkcd_style(precise=True):` (or toggle **Precise** in the Interactive Studio), and consult the **[Capability, Fidelity & Backlog Matrix](reference/capabilities.md)**.
:::
