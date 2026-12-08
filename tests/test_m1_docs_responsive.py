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
"""Milestone 1 responsive docs, IA, asset diet, and offline config tests."""

from __future__ import annotations

import pathlib
import re


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BOOK_DIR = REPO_ROOT / "book"

EXPECTED_AUTOMODULES: tuple[str, ...] = (
    "xkcd_matchem",
    "xkcd_matchem.core.bonding",
    "xkcd_matchem.core.brillouin",
    "xkcd_matchem.core.electrochem_thermo",
    "xkcd_matchem.core.electronic",
    "xkcd_matchem.core.exceptions",
    "xkcd_matchem.core.geometry",
    "xkcd_matchem.core.isosurface",
    "xkcd_matchem.core.kinetics",
    "xkcd_matchem.core.neighbors",
    "xkcd_matchem.core.spectroscopy",
    "xkcd_matchem.core.structure",
    "xkcd_matchem.core.trajectory",
    "xkcd_matchem.core.units",
    "xkcd_matchem.core.wulff",
    "xkcd_matchem.io.loader",
    "xkcd_matchem.io.registry",
    "xkcd_matchem.layout.canvas",
    "xkcd_matchem.layout.comic",
    "xkcd_matchem.layout.explainer",
    "xkcd_matchem.layout.export",
    "xkcd_matchem.layout.scroll",
    "xkcd_matchem.layout.templates",
    "xkcd_matchem.plots.animations",
    "xkcd_matchem.plots.charts",
    "xkcd_matchem.plots.crystalfield",
    "xkcd_matchem.plots.electrochem",
    "xkcd_matchem.plots.electronic",
    "xkcd_matchem.plots.graphs",
    "xkcd_matchem.plots.kinetics",
    "xkcd_matchem.plots.materials",
    "xkcd_matchem.plots.ptable",
    "xkcd_matchem.plots.reactions",
    "xkcd_matchem.plots.spectroscopy",
    "xkcd_matchem.plots.structure",
    "xkcd_matchem.plots.thermo",
    "xkcd_matchem.plots.trajectory",
    "xkcd_matchem.render.artistic3d",
    "xkcd_matchem.render.callouts",
    "xkcd_matchem.render.icons",
    "xkcd_matchem.render.interactive",
    "xkcd_matchem.render.primitives",
    "xkcd_matchem.render.structure2d",
    "xkcd_matchem.render.structure3d",
    "xkcd_matchem.style.fonts",
    "xkcd_matchem.style.layout",
    "xkcd_matchem.style.palettes",
    "xkcd_matchem.style.patterns",
    "xkcd_matchem.style.theme",
)


def test_toc_orders_tutorials_sequentially_and_nests_api_domains() -> None:
    """_toc.yml orders tutorials 01..05 (Basic) and 06..16 (Advanced)."""
    toc_text = (BOOK_DIR / "_toc.yml").read_text(encoding="utf-8")
    tutorial_nums = [
        int(num)
        for num in re.findall(r"tutorials/(\d{2})_[A-Za-z0-9_]+", toc_text)
    ]
    assert tutorial_nums == list(range(1, 17))

    basic_idx = toc_text.index("caption: Basic Usage")
    adv_idx = toc_text.index("caption: Advanced Usage")
    ref_idx = toc_text.index("caption: Reference")
    assert basic_idx < adv_idx < ref_idx

    basic_block = toc_text[basic_idx:adv_idx]
    adv_block = toc_text[adv_idx:ref_idx]
    basic_nums = [
        int(num)
        for num in re.findall(r"tutorials/(\d{2})_", basic_block)
    ]
    adv_nums = [
        int(num)
        for num in re.findall(r"tutorials/(\d{2})_", adv_block)
    ]
    assert basic_nums == [1, 2, 3, 4, 5]
    assert adv_nums == [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    for subpage in (
        "reference/api",
        "reference/api_core",
        "reference/api_plots",
        "reference/api_render",
        "reference/api_layout",
        "reference/api_io",
        "reference/api_style",
    ):
        assert f"file: {subpage}" in toc_text


def test_domain_split_api_reference_covers_all_public_modules() -> None:
    """Domain-split api*.md pages preserve 100% of automodule targets."""
    api_pages = sorted((BOOK_DIR / "reference").glob("api*.md"))
    page_names = [page.name for page in api_pages]
    assert page_names == [
        "api.md",
        "api_core.md",
        "api_io.md",
        "api_layout.md",
        "api_plots.md",
        "api_render.md",
        "api_style.md",
    ]

    found_modules: list[str] = []
    for page in api_pages:
        text = page.read_text(encoding="utf-8")
        mods = re.findall(r"\.\.\s+automodule::\s+([A-Za-z0-9_.]+)", text)
        assert mods, f"{page.name} must contain automodule directives"
        found_modules.extend(mods)

    assert len(found_modules) == len(set(found_modules)), (
        "Duplicate automodule targets across api*.md pages cause Sphinx "
        "object registration conflicts."
    )
    missing = set(EXPECTED_AUTOMODULES) - set(found_modules)
    assert not missing, f"Missing automodule targets: {sorted(missing)}"


def test_orphan_font_removed_and_gallery_uses_lazy_html_img() -> None:
    """Orphan PatrickHand TTF is removed and gallery media lazy-loads."""
    orphan_font = BOOK_DIR / "_static" / "fonts" / "PatrickHand-Regular.ttf"
    assert not orphan_font.exists()

    for md_name in ("intro.md", "gallery.md"):
        content = (BOOK_DIR / md_name).read_text(encoding="utf-8")
        md_imgs = re.findall(r"!\[[^\]]*\]\(_static/gallery/[^)]+\)", content)
        assert not md_imgs, (
            f"{md_name} uses Markdown image syntax for _static/gallery/, "
            "causing Sphinx to duplicate assets into _build/html/_images/."
        )
        img_tags = re.findall(
            r"<img\b[^>]*src=\"_static/gallery/[^\"]+\"[^>]*>",
            content,
        )
        assert img_tags, f"{md_name} must embed gallery media via <img> tags"
        for tag in img_tags:
            assert 'loading="lazy"' in tag, tag
            assert 'decoding="async"' in tag, tag
            assert 'alt="' in tag, tag


def test_homepage_playground_and_docs_content_invariants() -> None:
    """Homepage, playground, installation, and attributions cover M1 UX."""
    intro = (BOOK_DIR / "intro.md").read_text(encoding="utf-8")
    assert "_static/interactive_studio.html" in intro
    assert "xm-cta-btn" in intro
    assert "xm-media-grid" in intro
    assert "precise=True" in intro

    playground = (BOOK_DIR / "playground.md").read_text(encoding="utf-8")
    assert "Open Full-Screen Interactive Studio" in playground
    assert 'class="xm-studio-iframe"' in playground

    install = (BOOK_DIR / "installation.md").read_text(encoding="utf-8")
    assert "JUPYTER_DATA_DIR" in install
    assert "precise=True" in install

    attrib = (BOOK_DIR / "reference" / "attributions.md").read_text(
        encoding="utf-8"
    )
    assert "Patrick Hand" in attrib
    assert "SIL OFL 1.1" in attrib
    assert "CC BY-NC 3.0" in attrib


def test_offline_zero_cdn_config_and_responsive_assets() -> None:
    """_config.yml, custom.css, and custom.js enforce offline mobile UX."""
    cfg = (BOOK_DIR / "_config.yml").read_text(encoding="utf-8")
    assert "recursive_update: true" in cfg
    assert "sphinx_thebe" not in cfg
    assert "sphinx.ext.viewcode" not in cfg
    assert "data:image/svg+xml" in cfg
    assert "thebe: false" in cfg
    assert "html_context:" in cfg
    assert "default_mode: light" in cfg
    assert "mathjax_path: custom.js" in cfg
    assert "unpkg.com" not in cfg
    assert "cdn.jsdelivr.net" not in cfg

    css = (BOOK_DIR / "_static" / "custom.css").read_text(encoding="utf-8")
    assert "clamp(480px, 76svh, 820px)" in css
    assert "overflow-wrap: anywhere" in css
    assert "min-height: 44px" in css
    assert "min-height: 24px" in css
    assert "prefers-reduced-motion: reduce" in css
    assert 'html[data-theme="dark"]' in css

    js = (BOOK_DIR / "_static" / "custom.js").read_text(encoding="utf-8")
    assert "__xmDocsInit" in js
    assert "renderOfflineMath" in js
    assert "wrapResponsiveTables" in js
    assert "xm-doc-theme" in js
