# Character, Pose, Prop & Icon Atlas

`xkcd-matchem` unifies scientific storytelling across Python (`Matplotlib`) and the offline Browser Studio (`Canvas 2D` and standalone `SVG`) through a single declarative JSON vector catalog (`src/xkcd_matchem/data/storytelling_catalog.json`), a deterministic **7-joint 2D forward-kinematics (FK) rig**, physical-point isotropic head transforms, and a contour-aware speech router.

<div class="xm-hero">
  <p class="xm-hero-lead">
    Every stick-scientist archetype, scientific role, pose, lab prop, and vector icon below renders identically across all <strong>9 light and dark theme presets</strong> (<code>classic</code> through <code>dark_chalk</code> and <code>blueprint</code>), maintains mathematically circular heads (<code>|w/h - 1| &lt; 0.01</code>) on any subplot aspect ratio, and routes Pillar 6 borderless <code>sw.leader</code> speech pointers cleanly around headwear and held instruments.
  </p>
  <div class="xm-meta-strip">
    <span class="xm-pill">17 Character &amp; Role IDs</span>
    <span class="xm-pill">29 Articulated FK Poses</span>
    <span class="xm-pill">10 Expressions &amp; Emotes</span>
    <span class="xm-pill">21 Grip-Angled Lab Props</span>
    <span class="xm-pill">18 Theme-Adaptive Vector Icons</span>
    <span class="xm-pill">100% Procedural Apache-2.0 Geometry</span>
  </div>
</div>

## Complete Visual Character, Pose, Expression & Prop Sheet

Render the full multi-panel reference sheet in Python with `xm.plot_character_atlas(preset="classic")`:

<figure class="xm-gallery-figure">
  <img src="_static/gallery/character_atlas.png" loading="lazy" decoding="async" alt="Visual atlas of all 17 character archetypes and scientific roles, articulated FK poses, exterior comic emotes, and grip-angled scientific props" />
</figure>

Characters pair directly with quantitative scientific plots and variable-width multi-panel comic strips (`xm.draw_stick_scientist()`, `xm.ComicStrip`, `xm.plot_comic_strip()`):

<figure class="xm-gallery-figure">
  <img src="_static/gallery/xkcd_comics_and_stickmen.png" loading="lazy" decoding="async" alt="Stick scientists providing inline plot commentary with contour-aware line leaders and multi-panel research comic strips" />
</figure>

---

## 1. Character Archetypes & Scientific Role Identifiers (17 IDs + Aliases)

All characters share the same normalized 7-joint FK skeleton (`y = 0.0` ground between feet, `y = 1.0` top of circular head, `head_radius = 0.12`) and compose modular `hair`, `accessory`, and `clothing` layers. Both the 5 classic `xkcd`-inspired homage identifiers and 12 inclusive, role-based scientific identifiers (plus `theorist` and `experimentalist` aliases) are supported interchangeable keys for `character=`:

| Character ID | Accepted Alias | Category | Default Hair | Default Accessory | Default Clothing | Recommended SciComm Context |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cueball` | — | Classic | `none` | `none` | `none` | Minimalist narrator, general-purpose plot commentator |
| `ponytail` | — | Classic | `ponytail` | `none` | `none` | Principal investigator, lecture presenter, peer dialogue |
| `megan` | — | Classic | `short_bob` | `none` | `none` | Data analyst, benchtop discussion, mechanism walkthrough |
| `beret` | — | Classic | `none` | `beret` | `none` | Wild-hypothesis proposer, curious outsider, punchline beat |
| `goggles` | — | Classic | `none` | `safety_goggles` | `lab_coat` | Wet-lab synthesis, hazardous reagent &amp; laser safety callouts |
| `researcher` | — | Scientific Role | `wavy_shoulder` | `round_glasses` | `lab_coat` | Multi-disciplinary materials &amp; chemistry lead |
| `professor` | — | Scientific Role | `side_part` | `rect_glasses` | `collar_tie` | Classroom derivation, seminar keynote, thesis committee |
| `grad_student` | — | Scientific Role | `spiky` | `round_glasses` | `id_badge` | Late-night DFT convergence, lab notebook troubleshooting |
| `lab_scientist` | — | Scientific Role | `top_bun` | `safety_goggles` | `lab_coat` | Synthesis, titration, glovebox &amp; electrochemistry workflows |
| `computationalist` | `theorist` | Scientific Role | `curly_crown` | `rect_glasses` | `none` | Electronic structure, MLIP training, MD &amp; HPC workflows |
| `engineer` | — | Scientific Role | `short_bob` | `hard_hat` | `id_badge` | Scale-up reactor, battery pack &amp; pilot-plant engineering |
| `technician` | — | Scientific Role | `side_part` | `face_shield` | `lab_apron` | Cryogenics, corrosive etching, beamline &amp; cleanroom ops |
| `reviewer` | — | Scientific Role | `none` | `rect_glasses` | `collar_tie` | Manuscript critique, benchmark validation &amp; methods audit |
| `presenter` | — | Scientific Role | `ponytail` | `headset` | `id_badge` | 16:9 `TalkSlide` presenter, conference poster pitch |
| `audience_member` | — | Scientific Role | `curly_crown` | `none` | `none` | Q&amp;A questioner, tutorial student perspective |
| `spectroscopist` | `experimentalist` | Scientific Role | `wavy_shoulder` | `safety_goggles` | `gloves` | XRD, NMR, XPS, IR/Raman &amp; optical characterization |
| `safety_lead` | — | Scientific Role | `top_bun` | `hard_hat` | `lab_coat` | EHS compliance callouts, SOP &amp; hazard warning badges |

:::{tip}
Every character's default appearance can be customized per call by passing `hair=`, `accessory=`, or `clothing=` overrides to `xm.draw_stick_scientist(...)` or `xm.CharacterSpec(...)`.
:::

---

## 2. Articulated 7-Joint Forward-Kinematics Poses (29 Poses + Alias)

Each named pose expands deterministically into 7 skeletal parameters: `torso_lean_deg`, `head_tilt_deg`, `left_arm = (shoulder_deg, elbow_deg)`, `right_arm = (shoulder_deg, elbow_deg)`, `left_leg = (hip_deg, knee_deg)`, and `right_leg = (hip_deg, knee_deg)` plus `facing = "right" | "left"`.

### Skeleton Geometry & Joint Coordinates

| Joint / Landmark | Rest Local `(x, y)` | Segment Length | Notes |
| :--- | :--- | :--- | :--- |
| Ground anchor | `(0.00, 0.00)` | — | Midpoint between feet in `"stand"` (`coords="axes"` or `"data"`) |
| `hip` | `(0.00, 0.38)` | `0.38 H` above ground | Root pivot for torso lean and left/right upper legs |
| `shoulder` | `(0.00, 0.70)` | `0.32 H` above hip | Shoulder socket for left/right upper arms |
| `neck` | `(0.00, 0.76)` | `0.38 H` torso | Top of torso &amp; head-tilt pivot |
| `head_center` (`headCenter`) | `(0.00, 0.88)` | `r = 0.12 H` | Isotropic circular head (`top = 1.00 H` at rest) |
| `left_elbow` / `right_elbow` | Solved via FK | `0.17 H` upper arm | Connected smoothly to hands (`0.16 H` forearm) |
| `left_hand` / `right_hand` | Solved via FK | `0.16 H` lower arm | Prop attachment sockets with `+28°` grip-angle offset |
| `left_knee` / `right_knee` | Solved via FK | `0.20 H` upper leg | Connected to feet (`0.19 H` lower leg) |

### Named Pose Reference Table

| Pose ID | Alias | Posture &amp; Limb Action | Typical Pairing |
| :--- | :--- | :--- | :--- |
| `stand` | — | Neutral upright stance, arms relaxed at sides | Baseline commentary, listening beat |
| `sit` | — | Seated 90° hip/knee bend with lowered hip anchor | Desk work, audience seating, terminal session |
| `walk` | — | Mid-stride alternating arm/leg swing | Lab tour, sequential workflow progression |
| `run` | — | Forward-leaning sprint with bent elbows and knees | Deadline rush, unstable exothermic runaway gag |
| `think` | — | Right hand resting cleanly under chin `(0.09, 0.78)` | Hypothesis formation, puzzling anomaly inspection |
| `explain` | — | Open gesturing right forearm, relaxed counter-arm | Mechanism walkthrough, tutorial callout |
| `read` | — | Downward head tilt holding document at chest level | Pairs with `paper`, `notebook`, or `clipboard` |
| `write` | — | Slight lean with active writing hand &amp; support hand | Pairs with `clipboard`, `notebook`, or `chalk` |
| `point` | — | Extended right arm pointing horizontally/slightly up | Pointing at spectral peaks, kinks, or `pointer` target |
| `point_up` | — | High-angle right arm pointing toward upper plot region | Highlighting TS barrier tops, conduction bands, titles |
| `point_down` | — | Low-angle right arm pointing toward lower axis/baseline | Highlighting convex-hull vertices or ground states |
| `present` | — | Open welcoming back arm + raised presentation forearm | `TalkSlide` &amp; `GraphicalAbstract` host pose |
| `whiteboard` | — | Shoulder-height reach toward an adjacent board/panel | Pairs with `chalk`, `whiteboard`, or `pointer` |
| `operate_lab` | — | Two-handed benchtop manipulation height | Titration (`flask` + `pipette`), sample preparation |
| `computer` | — | Symmetric typing forearms at desk height | Pairs with `laptop` or `monitor` |
| `hold_one` | — | Single raised right hand cradling a specimen or vessel | Pairs with `flask`, `crystal_sample`, `coffee_mug` |
| `hold_both` | — | Symmetric outward/forward two-handed presentation | Comparing two props (`left_prop` + `right_prop`) |
| `discuss` | — | Conversational dual-hand gesture | Two-character panel dialogue |
| `argue` | — | Emphatic forward lean with outstretched pointing arm | Reviewer vs. author debate comic |
| `inspect` | — | Forward lean + close-up raised right hand | Pairs with `magnifying_glass`, `sample_vial`, `test_tube` |
| `cheer` | `celebrate` | Both arms raised high in celebratory V | Converged calculation, accepted paper, zero imaginary modes |
| `frustrated` | — | Both hands raised toward sides of head | Non-converging SCF loop, broken symmetry |
| `shrug` | — | Classic palms-up outward bent elbows | Ambiguous error bars, unexpected null result |
| `wave` | — | Friendly raised waving right hand | Intro/outro tutorial guide card |
| `facepalm` | — | Forward nod with right hand raised to forehead | Sign-error discovery, unit-conversion mishap |
| `carry` | — | Slight counter-lean supporting a two-handed load | Carrying `server_rack`, `beaker`, or `molecular_model` |
| `microscope` | — | Bent-forward benchtop viewing posture | Optical/electron microscopy inspection |
| `teach` | — | Raised instructional index/chalk gesture + book hand | Lecture derivation card (`ScrollCard`) |
| `eureka` | — | High celebratory right arm + uplifted head tilt | Breakthrough insight, pairs with `expression="eureka"` |

---

## 3. Expressions & Exterior Comic Emotes (Pillar 6)

Following **SciViz Design Pillar 6**, `xkcd-matchem` preserves authentic `xkcd.com` **faceless blank circular heads** by default (`expression="neutral"`), conveying scientific mood and comedic timing through head-tilt deltas, body posture, and crisp exterior comic emote vectors rather than non-xkcd facial mouths:

| Expression ID | Shorthand Emote Alias | Head / Torso Delta | Exterior Vector Cue | Narrative Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `neutral` | — | `0°` / `0°` | None (pure blank circle) | Authentic `xkcd.com` deadpan delivery |
| `curious` | `"?"` | `+7°` tilt | Floating `?` glyph | Questioning an unexpected shoulder or outlier |
| `confused` | `"??"` | `-8°` tilt | Double `??` glyph | Unexplained phase impurity or unit mismatch |
| `excited` | `"sparkles"` | `+5°` tilt | Radiating comic burst ticks | High-selectivity hit, clean diffraction pattern |
| `skeptical` | — | `-5°` / `-2°` lean | Minimalist brow cue | Peer-review doubt, overfitting suspicion |
| `surprised` | `"!"` | `+4°` / `-3°` lean | Crisp `!` exclamation | Sudden phase transition or exotic state |
| `worried` | `"sweat"` | `-4°` / `+3°` lean | Exterior comic sweat drop | Imaginary phonon mode or safety warning |
| `exhausted` | `"zzz"` | `-12°` / `+9°` slump | Muted `zzz` drift | Long MD equilibration or 500-step NEB job |
| `frustrated` | `"anger"` | `-3°` / `+4°` lean | Crossed comic tension ticks | SCF oscillation or crashed cluster queue |
| `eureka` | `"idea"` | `+6°` / `-2°` lean | Glowing vector lightbulb | Mechanistic breakthrough or descriptor discovery |

---

## 4. Modular Hairstyles, Headwear Accessories & Safety PPE

Mix and match any hairstyle, eyewear/headwear accessory, and lab clothing layer on any character:

| Layer Argument | Valid Identifiers | Visual Details &amp; Dark-Theme Behavior |
| :--- | :--- | :--- |
| `hair=` (8 options) | `none`, `ponytail`, `short_bob`, `curly_crown`, `top_bun`, `spiky`, `wavy_shoulder`, `side_part` | Rotates rigidly with `head_tilt_deg` and mirrors cleanly with `facing="left"` |
| `accessory=` (8 options) | `none`, `beret`, `safety_goggles`, `round_glasses`, `rect_glasses`, `hard_hat`, `face_shield`, `headset` | Contour-tracked so `routeSpeechCalloutJS` / `route_character_speech_mpl` never cross `beret` stems or `hard_hat` brims |
| `clothing=` (6 options) | `none`, `lab_coat`, `gloves`, `id_badge`, `collar_tie`, `lab_apron` | Uses theme-adapted `surface`, `accent`, and `ink` roles passing WCAG contrast on `classic`, `dark_chalk`, and `blueprint` |

---

## 5. Scientific & Presentation Props (21 Grip-Angled Assets)

Attach props to the right hand (`prop=` or `right_prop=`) and/or left hand (`left_prop=`). Forearm-aligned instruments (`pointer`, `laser_pointer`, `chalk`, `magnifying_glass`) mount with an explicit **`+28°` grip-angle offset** and handle/ferrule detail so pointers never merge collinearly into a "3x-long telescoping arm", while liquid-bearing vessels (`flask`, `beaker`, `coffee_mug`) remain gravity-aligned:

| Prop ID | Alias | Grip Mode &amp; Offset | Vector Geometry Highlights |
| :--- | :--- | :--- | :--- |
| `pointer` | — | Forearm `+28°` | Grip handle, tapered `sw.overlay` shaft, accent tip ferrule |
| `laser_pointer` | — | Forearm `+28°` | Handheld casing, dashed vermilion beam ray, glowing spot |
| `flask` | — | Upright `0°` | Erlenmeyer conical body, flared neck rim, translucent liquid meniscus |
| `beaker` | — | Upright `0°` | Pouring spout, straight walls, theme-accented solution level |
| `test_tube` | — | Upright `+14°` | Rounded glass base, rim lip, slight inspection tilt |
| `pipette` | — | Forearm `-52°` | Plunger cap, ergonomic barrel, tapered dispensing tip |
| `sample_vial` | — | Upright `0°` | Screw-cap septum top + clear sample chamber |
| `microscope` | — | Upright `0°` | Base plate, curved C-arm, angled eyepiece, sample stage |
| `molecular_model` | `crystal_model` | Upright `0°` | Ball-and-stick 3-atom triad with primary &amp; ligand spheres |
| `crystal_sample` | — | Upright `0°` | Faceted octahedral mineral specimen with internal ridge line |
| `laptop` | — | Upright `0°` | Base keyboard deck + angled clamshell screen |
| `monitor` | — | Upright `0°` | Widescreen display on stand showing an ascending data trace |
| `paper` | — | Upright `-8°` | Manuscript page with subtle `sw.guide` ruled lines |
| `notebook` | — | Upright `-6°` | Bound lab notebook cover with spine accent rule |
| `clipboard` | — | Upright `-6°` | Backing board, top metal clip, ruled inspection lines |
| `whiteboard` | — | Upright `0°` | Framed board surface with multi-peak curve sketch |
| `presentation_screen` | — | Upright `0°` | Projection screen with top bar for talk/poster scenes |
| `server_rack` | — | Upright `0°` | HPC node enclosure, rack dividers, emerald status LED |
| `coffee_mug` | `coffee` | Upright `0°` | Ceramic body, side C-handle, rising `sw.guide` steam wisp |
| `chalk` | — | Forearm `+26°` | Compact board chalk / marker cylinder |
| `magnifying_glass` | — | Forearm `+28°` | Handle + translucent lens circle for defect/peak inspection |

---

## 6. Scientific Vector Icons & Element Badges (18 Icons)

All scientific icons in `xm.draw_icon()`, `xm.plot_icon_sheet()`, and Browser Studio `XMCharacterRig.renderIconCanvasJS()` / `renderIconSVGJS()` share semantic `color_role` tokens and the 4-tier `StrokeHierarchy` (`sw.primary`, `sw.frame`, `sw.overlay`, `sw.guide`), adapting automatically to dark presets (`dark_chalk`, `blueprint`, `talk_dark`):

| Icon ID | Domain | Visual Description |
| :--- | :--- | :--- |
| `flask` | Wet Chemistry | Bubbling Erlenmeyer flask with flared neck rim and liquid fill |
| `beaker` | Wet Chemistry | Spouted laboratory beaker with meniscus |
| `pipette` | Wet Chemistry | Precision micropipette with accent plunger |
| `atom` | Quantum / Atomic | Rutherford–Bohr nucleus with three 60°-crossed orbital ellipses |
| `molecule` | Molecular | Ball-and-stick bent triatomic molecule |
| `benzene` | Organic | Aromatic Kekulé hexagon with delocalized inner ring |
| `crystal` | Crystallography | Faceted bipyramidal crystal polyhedron with internal facet guides |
| `graphene` | 2D Materials | Fused honeycomb hexagonal carbon lattice |
| `battery` | Electrochemistry | Cell casing, positive terminal cap, and charge-level fill |
| `catalyst` | Catalysis | Supported hemispherical nanoparticle on a surface terrace |
| `magnet` | Magnetism / Spin | Horseshoe U-magnet with contrasting north/south pole tips |
| `photon` | Spectroscopy | Sinusoidal wave packet labeled with proportional `hν` text |
| `xrd` | Diffraction | Baseline scan with sharp Bragg diffraction peaks |
| `thermometer` | Thermodynamics | Capillary stem and filled bulb sensor |
| `flame` | Thermochemistry | Layered outer and inner Bunsen flame contours |
| `dft` | Electronic Structure | Compute tile with size-proportional `DFT` typography |
| `neural_net` | Materials Informatics | 3-layer connected GNN / MLIP node-and-edge graph |
| `microscope` | Characterization | Benchtop optical microscope with stage and objective |

Use `xm.draw_element_badge(ax, "Pt", xy=(0.15, 0.82), size=0.10)` to place periodic-table element tiles with size-proportional symbol and atomic-number typography and automatic `best_contrast_text` foreground selection.

---

## 7. Copy-Pasteable Python Recipes

### Custom Joint Angles, Modular PPE & Two-Handed Props

```python
import matplotlib.pyplot as plt
import xkcd_matchem as xm

with xm.xkcd_style(preset="classic"):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.set_axis_off()

    # Two-handed lab props + modular role/expression + Pillar 6 line speech
    xm.draw_stick_scientist(
        ax,
        (0.32, 0.14),
        character="spectroscopist",
        pose="operate_lab",
        expression="eureka",
        left_prop="flask",
        right_prop="pipette",
        speech="Clean 2H-MoS2 exciton split!",
    )

    # Fine-grained 7-joint FK overrides (angles in degrees)
    xm.draw_stick_scientist(
        ax,
        (0.74, 0.14),
        character="computationalist",
        pose="point",
        facing="left",
        prop="pointer",
        joints={
            "torso_lean_deg": 3.0,
            "head_tilt_deg": 5.0,
            "right_arm": (84.0, 20.0),
        },
        speech="Matches PBE0+SOC within 0.03 eV.",
    )
```

### Variable-Width & Frameless Punchline `ComicStrip`

```python
import xkcd_matchem as xm

panels = [
    xm.ComicPanel(
        title="1. Geometry Input",
        caption="Unrelaxed defect supercell",
    ),
    xm.ComicPanel(
        title="2. MLIP Pre-Relaxation",
        caption="fmax < 0.02 eV/A in 38 steps",
    ),
    xm.ComicPanel(
        caption="Zero imaginary phonon modes!",
    ),
]

with xm.xkcd_style(preset="classic"):
    strip = xm.plot_comic_strip(
        panels,
        col_ratios=(1.0, 1.35, 0.95),
        frameless_panels=(2,),
        panel_size=(3.8, 3.8),
    )
    xm.draw_stick_scientist(
        strip.axes[0],
        (0.45, 0.12),
        character="grad_student",
        pose="think",
        expression="curious",
        speech="Will this interstitial clash?",
    )
    xm.draw_stick_scientist(
        strip.axes[1],
        (0.42, 0.12),
        character="theorist",
        pose="computer",
        prop="laptop",
        speech="Running opt-in BFGS...",
    )
    xm.draw_stick_scientist(
        strip.axes[2],
        (0.50, 0.12),
        character="professor",
        pose="cheer",
        expression="excited",
        speech="Ship the phonon band plot!",
    )
```

### Standalone Character SVG Export & Visual Reference Sheet

```python
import xkcd_matchem as xm

# Render the complete 4-section Character, Pose, Expression & Prop Atlas
fig = xm.plot_character_atlas(preset="classic")

# Export any configured character directly as standalone XML-valid vector SVG
spec = xm.CharacterSpec(
    character="safety_lead",
    pose="present",
    expression="neutral",
    right_prop="clipboard",
)
svg_markup = xm.export_character_svg(
    spec,
    "safety_lead_callout.svg",
    preset="dark_chalk",
    speech="Verify Wigner-Seitz self-image >= 8 A.",
)
```

---

## 8. Procedural Provenance & Commercial-Safe Licensing

:::{important}
**100% Original Procedural Apache-2.0 Vector Coordinates:** Every character skeleton, hairstyle, eyewear/PPE accessory, exterior emote, lab prop, and scientific icon in `storytelling_catalog.json`, `xkcd_matchem.render.character_rig`, `studio_character_rig.js`, `xkcd_matchem.layout.comic`, and `xkcd_matchem.render.icons` is constructed entirely from original procedural mathematical primitives (`circle`, `ellipse`, `polyline`, `arc`, `text`) authored for `xkcd-matchem` and licensed under **Apache License 2.0** (`LICENSE`, `NOTICE`). No scanned artwork, bitmap sprites, or third-party SVG paths are bundled.
:::

- **Classic Homage vs. Neutral Role Identifiers:** Classic identifiers (`cueball`, `ponytail`, `megan`, `beret`, `goggles`) are provided as minimal stick-figure homage names alongside neutral, domain-specific scientific role identifiers (`researcher`, `professor`, `grad_student`, `lab_scientist`, `computationalist` / `theorist`, `engineer`, `technician`, `reviewer`, `presenter`, `audience_member`, `spectroscopist` / `experimentalist`, `safety_lead`) for enterprise, educational, and journal workflows.
- **Commercial-Safe Default Typography:** Character speech callouts, standalone SVG exports (`export_character_svg` and `XMCharacterRig.exportStandaloneCharacterSVGJS`), and default gallery builds use **SIL Open Font License 1.1 `Patrick Hand`** (with bundled **SIL OFL 1.1 `Comic Neue`** as an alternate). Non-commercial **CC BY-NC 3.0 `xkcd Script`** is never active unless explicitly requested via `xm.use_xkcd_script()` and is hard-blocked when `XM_COMMERCIAL_SAFE=1` is set (see [Citation & Scientific Attributions](reference/attributions.md)).
