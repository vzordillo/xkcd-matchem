# Poster Boards, SciComm Templates, Comics & Export (`xkcd_matchem.layout`)

Millimeter-accurate multi-panel poster boards, turnkey graphical abstract and 16:9 talk-slide layouts, parchment scroll cards, `xkcd.com`-style stick-scientist comic strips, and publication-clean vector/raster figure exporters.

- **Turnkey SciComm layout recipes (top-level `xm.*`):** `xm.create_graphical_abstract()`, `xm.GraphicalAbstractLayout`, `xm.create_talk_slide()`, `xm.TalkSlideLayout`, `xm.create_conference_poster()`, `xm.ConferencePosterLayout`, `xm.create_mechanism_comic()`, `xm.MechanismComicLayout`, `xm.create_vertical_explainer()`, `xm.ExplainerStep`, `xm.create_storyboard()`, `xm.draw_scene_backdrop()`, `xm.create_concept_explainer()`, `xm.create_computational_workflow_comic()`, `xm.create_lab_workflow_storyboard()`.

## Milestone 6 Scientific Storytelling, Explainers, Storyboards & Studio Composer

:::{tip}
Every composition created in **Workspace 5 (`5. Character & Props`)** and **Workspace 6 (`6. Figure & Comic Composer`)** of the offline Browser Studio (`window.XMComposerEngine`) round-trips through `.xkcdmc.json` (`xm.load_project` -> `xm.project_to_python`) into runnable `<= 80`-column Python code using `xm.Board`, `xm.plot_comic_strip`, `xm.create_vertical_explainer`, `xm.create_storyboard`, and `xm.draw_stick_scientist` — while explicitly warning via `ProjectReproducibilityWarning` whenever locked-aspect `raster_imports` or unlocked `gui_only_transforms` are present.
:::

## Milestone 4 Articulated Characters, Variable-Width Comics & Unified-Å Mechanisms

See [Character, Pose, Prop & Icon Atlas](../character_atlas.md) for visual tables of all 17 characters/roles, 29 FK poses, 10 expressions/emotes, 21 props, and 18 icons:

| Capability / API | Milestone 4–6 Parameters & Behavior |
| :--- | :--- |
| `draw_stick_scientist` | Preserves all `v0.1.0` arguments (`ax`, `xy`, `scale`, `pose`, `character`, `facing`, `prop`, `speech`, `speech_offset`, `color`) and adds `size`, `flip=False`, `bubble_kind="line"`, `preset=None`, `expression="neutral"`, `hair=None`, `accessory=None`, `clothing=None`, `left_prop=None`, `right_prop=None`, `joints=None`, `rotation_deg=0.0`, and `coords="axes"`. Uses physical-point isotropic scaling for circular heads and `+28°` grip-angled props. |
| `ComicStrip` & `plot_comic_strip` | Supports variable panel column/row ratios (`col_ratios=`, `row_ratios=`), frameless beat or punchline panels (`frameless_panels=` / per-panel `framed=False`), and un-sketched caption/bubble frames while defaulting to Pillar 6 borderless `"line"` speech ticks. |
| `create_mechanism_comic` | Enforces a single unified physical Angstrom (`Å`) bounding scale across all reaction steps (`reactant`, `TS`, `product`) per SciViz Pillar 4, paired with short contour-aware `sw.leader` commentary pointers. |
| `create_vertical_explainer` & `create_storyboard` | Stepwise vertical scientific explainers (`ExplainerStep`, reading-order badges, `$...$` equations, embedded structures/plots) and multi-character storyboards with `sw.guide` vector backdrops (`draw_scene_backdrop`), frameless beat panels, and unified physical-Å structure scaling. |
| `ScrollCard` | Physical-width word-wrapping (`auto_wrap=True`, `compute_scroll_max_chars`, `wrap_scroll_text`) and WCAG `>= 4.5:1` parchment/vellum/dark/blueprint theme adaptation across all 9 presets. |

## Vertical Scientific Explainers, Storyboards & Scene Backdrops (`layout.explainer`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.explainer
   :members:
```

## Millimeter Poster Boards, Containers & Cards (`layout.canvas`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.canvas
   :members:
```

## Turnkey SciComm Layout Templates (`layout.templates`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.templates
   :members:
   :exclude-members: SCENE_BACKDROP_KINDS, ExplainerStep, create_computational_workflow_comic, create_concept_explainer, create_lab_workflow_storyboard, create_storyboard, create_vertical_explainer, draw_scene_backdrop
```

## Parchment Scroll Cards (`layout.scroll`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.scroll
   :members:
```

## Stick Scientists, Speech Leaders & Comic Strips (`layout.comic`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.comic
   :members:
```

## Figure Export (`layout.export`)

```{eval-rst}
.. automodule:: xkcd_matchem.layout.export
   :members:
```
