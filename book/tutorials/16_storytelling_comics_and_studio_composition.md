# Tutorial 16: Scientific Storytelling, Comics & WYSIWYG Studio Composition

`xkcd-matchem` bridges quantitative materials/chemistry plotting and playful visual communication across **both** declarative Python (`Matplotlib`) and the 100% offline **Multi-Workspace Browser Studio** (`Canvas 2D` + standalone `@font-face` `SVG` + `.xkcdmc.json` v1.0).

This tutorial walks through:

1. Declarative Python storytelling (`create_vertical_explainer`, `create_storyboard`, variable-width & frameless `ComicStrip`, auto-wrapping dark-theme `ScrollCard`, and `draw_scene_backdrop`);
2. Interactive character posing (`5. Character & Props`) and multi-panel WYSIWYG board composition (`6. Figure & Comic Composer`) in the offline Browser Studio;
3. Round-trip `.xkcdmc.json` serialization into PEP-8 (`<= 80` col) Python scripts for batch Matplotlib regeneration.

---

## 1. Variable-Width & Frameless Research `ComicStrip`

Following **SciViz Design Pillar 6**, `ComicStrip` and `plot_comic_strip` support unequal column width ratios (`col_ratios`), frameless beat or punchline panels (`frameless_panels`), and open borderless `sw.leader` speech callouts (`kind="line"` default) around isotropic circular-headed stick scientists:

```python
import xkcd_matchem as xm

with xm.xkcd_style(preset="classic"):
    strip = xm.plot_comic_strip(
        3,
        ncols=3,
        col_ratios=(1.0, 1.25, 1.05),
        frameless_panels=(2,),
        number_panels=True,
        title="Vegard Expansion & Powder XRD Shift",
    )
    strip.add_narration(0, "1. Pristine Rocksalt NaCl")
    strip.add_stick_scientist(
        0,
        xy=(0.24, 0.12),
        character="spectroscopist",
        pose="operate_lab",
        left_prop="flask",
        right_prop="pipette",
        speech="Let's dope 25% K onto the Na sublattice.",
    )

    nacl = xm.load("nacl.cif")
    xm.plot_xrd(nacl, ax=strip.panel(1), title="Cu Ka XRD")

    strip.add_stick_scientist(
        2,
        xy=(0.35, 0.12),
        character="beret",
        pose="eureka",
        expression="eureka",
        facing="left",
        speech="Lower 2-theta—bigger lattice!",
    )
```

:::{tip}
Keep `bubble_kind="line"` (the Pillar 6 default) for crisp `xkcd.com` borderless dialogue ticks (`0.18H–0.40H` in `sw.leader`), and reserve `bubble_kind="thought"` or `"narration"` for internal monologues and panel headers.
:::

---

## 2. Auto-Wrapping Theme-Adaptive `ScrollCard` & Lab Backdrops

`ScrollCard` automatically wraps long explanatory sentences onto ruled baselines and adapts its parchment, vellum, or chalkboard fills across all 9 light and dark presets (`classic`, `dark_chalk`, `talk_dark`, `blueprint`) with `>= 4.5:1` WCAG 2.1 contrast. Pair `ScrollCard` notes with muted `sw.guide` vector backdrops (`draw_scene_backdrop`) so foreground data and characters stay prominent:

```python
import xkcd_matchem as xm

with xm.xkcd_style(preset="dark_chalk"):
    board = xm.Board(
        width_mm=220.0,
        height_mm=110.0,
        title="Dark-Chalk Lecture Explainer",
        preset="dark_chalk",
    )
    card_3d = board.add_card(
        x_mm=8.0,
        y_mm=22.0,
        w_mm=96.0,
        h_mm=80.0,
        title="(a) Diamond-Cubic Silicon",
    )
    xm.plot_crystal(xm.load("si_diamond.cif"), ax=card_3d.axes)

    notes = board.add_scroll_card(
        x_mm=112.0,
        y_mm=22.0,
        w_mm=100.0,
        h_mm=80.0,
        title="Key Crystallographic Rules",
    )
    notes.write_checklist(
        [
            ("Canonical [0, 1)^3 sites define stoichiometry", True),
            ("Boundary ghosts aid visual symmetry only", True),
            ("Geometric MIC check != DFT hull stability", True),
        ]
    )
```

---

## 3. Declarative Vertical Explainers & Unified-Å Storyboards

For step-by-step teaching handouts and reaction mechanism walkthroughs, use `create_vertical_explainer` (`ExplainerStep`) and `create_storyboard` (which unifies physical Angstrom coordinate scaling across molecular/crystal transformation panels when `unify_physical_scale=True`):

```python
import xkcd_matchem as xm

steps = [
    xm.ExplainerStep(
        title="Bragg's Law in Reciprocal Space",
        body=(
            "Constructive interference occurs when the path difference "
            "between (hkl) planes equals an integer multiple of lambda."
        ),
        equation=r"$2 d_{hkl} \sin\theta = n \lambda$",
        badge="Step 1",
        backdrop="whiteboard_room",
        characters=[
            {
                "character": "professor",
                "pose": "teach",
                "right_prop": "chalk",
                "speech": "Shorter Mo Ka compresses peaks to lower 2-theta!",
            }
        ],
    ),
    xm.ExplainerStep(
        title="Structure Factor Extinctions in Rocksalt",
        body="Mixed even/odd (hkl) reflections cancel identically in Fm-3m.",
        atoms=xm.load("nacl.cif"),
        badge="Step 2",
        backdrop="lab_bench",
    ),
]

fig_explainer = xm.create_vertical_explainer(
    steps,
    title="Kinematical Powder Diffraction Explainer",
    preset="classic",
)
```

Multi-panel storyboards arrange $R \times C$ narrative grids with custom `col_ratios`, multi-character peer dialogue, scene backdrops (`"clean"`, `"lab_bench"`, `"whiteboard_room"`, `"hpc_cluster"`, `"lecture_hall"`), and optional frameless punchline beats:

```python
import xkcd_matchem as xm

sn2_frames = xm.load_trajectory("sn2_neb.xyz")
fig_story = xm.create_storyboard(
    [
        {
            "title": "Reactant Complex",
            "atoms": sn2_frames[0],
            "backdrop": "clean",
            "characters": [
                {
                    "character": "ponytail",
                    "pose": "point",
                    "speech": "Backside Cl- nucleophile approaches!",
                }
            ],
        },
        {
            "title": "Pentacoordinate TS",
            "atoms": sn2_frames[4],
            "backdrop": "clean",
            "characters": [
                {
                    "character": "megan",
                    "pose": "point_up",
                    "expression": "excited",
                    "speech": "Planar CH3 inversion at the saddle point!",
                }
            ],
        },
        {
            "title": "Inverted Product",
            "atoms": sn2_frames[-1],
            "framed": False,
            "characters": [
                {
                    "character": "cueball",
                    "pose": "cheer",
                    "expression": "eureka",
                    "facing": "left",
                    "speech": "Unified Angstrom scale across all 3 panels!",
                }
            ],
        },
    ],
    rows=1,
    cols=3,
    col_ratios=(1.0, 1.15, 1.0),
    unify_physical_scale=True,
    title="SN2 Walden Inversion Storyboard",
)
```

---

## 4. Browser Studio Workflow: Character Editor -> WYSIWYG Composer -> `.xkcdmc.json` -> Python

You can design multi-panel figures, 16:9 talk slides, A0 posters, and comic strips interactively in the offline Browser Studio ([Interactive Studio](../playground.md)) and regenerate them identically in Python:

1. **Edit structures & 2D plots (`Workspaces 1 & 2`):** Load or cleave/dope a crystal in **`1. 3D Structure & Defects`**, then compute its live Bragg pattern or upload spectroscopy data in **`2. 2D Plots & Spectra`**.
2. **Pose custom scientists (`5. Character & Props`):** Pick from all **17** character roles, **29** poses, **7-joint FK sliders** (`Torso Lean`, `Head Tilt`, `L/R Shoulder`, `L/R Elbow`, `L/R Hip`, `L/R Knee`), **21** props, or **18** scientific icons. Click **`Save Character Preset`** to store reusable commentators, then click **`Insert into Composer ->`**.
3. **Compose on a millimeter board (`6. Figure & Comic Composer`):**
   - Choose a starter template (`Graphical Abstract`, `16:9 Talk Slide`, `Conference Poster`, `3-Panel Comic Strip`, `Vertical Scientific Explainer`, `Unified-Å Mechanism Storyboard`, or `Lab / Computational Workflow`).
   - Add live **`+ 3D Structure Panel`** and **`+ 2D Plot Panel`** slots (which stay live-linked to physical coordinate scales rather than flattening to bitmaps), **`+ Text / Math Equation`** (`$...$`), **`+ ScrollCard Note`**, and **`+ Colorbar / Legend`**.
   - On desktop (`>= 1024px`), drag, snap, marquee-select, resize with 8 handles, or nudge with `Arrow` (`1 mm`) / `Shift + Arrow` (`5 mm`). On phones (`320–768px`), switch to the **`Panel & Card Stack Editor`** (`>= 44x44px` touch cards) while backing Canvas DPR stays capped `<= 4096×4096` px.
4. **Export SVG or round-trip `.xkcdmc.json` to Python (`Workspace 4 / 6`):** Save a self-contained `.xkcdmc.json` archive and regenerate publication PDFs/SVGs in Python:

```python
import xkcd_matchem as xm

# Load an exported Studio .xkcdmc.json v1.0 project archive
project = xm.load_project("study_board.xkcdmc.json")

# Emit PEP-8 (<= 80 col) reproducible Python script
python_script = xm.project_to_python(project)
print(python_script)
```

:::{note}
**Physical Scale Lock & Provenance Warnings:**
If you explicitly uncheck **Preserve Physical Coordinate Scale** on a scientific panel or import an external PNG/SVG graphic (`[Imported Raster — Locked Aspect]`), Studio records the override in `gui_only_transforms` / `raster_imports` and emits `# NOTE [GUI-ONLY OPERATION]:` comments plus `ProjectReproducibilityWarning` during `xm.project_to_python(project)` so non-API visual tweaks are never silently hidden.
:::
