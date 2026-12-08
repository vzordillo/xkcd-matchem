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
"""Milestone 7 documentation, cookbook, architecture, and changelog tests."""

from __future__ import annotations

import ast
import inspect
import os
import pathlib
import re
from typing import Any

import matplotlib.pyplot as plt

import xkcd_matchem as xm


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BOOK_DIR = REPO_ROOT / "book"

_GFM_ALERT_RE = re.compile(
    r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]",
    re.IGNORECASE,
)
_PY_FENCE_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _extract_python_blocks(md_path: pathlib.Path) -> list[str]:
    """Extracts all fenced ``python`` code blocks from a Markdown file."""
    return _PY_FENCE_RE.findall(md_path.read_text(encoding="utf-8"))


def _block_ready_for_exec(tree: ast.Module) -> bool:
    """Returns True when all ``xm.<symbol>`` calls/kwargs exist in this tree."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "xm"
            and not hasattr(xm, node.attr)
        ):
            return False
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "xm"
        ):
            target = getattr(xm, node.func.attr, None)
            if target is None:
                return False
            try:
                sig = inspect.signature(target)
            except (TypeError, ValueError):
                continue
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            if has_var_kw:
                continue
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in sig.parameters:
                    return False
    return True


def test_changelog_keep_a_changelog_and_version_preservation() -> None:
    """CHANGELOG.md summarizes M1-M7 under v0.1.0 without version bumps."""
    assert xm.__version__ == "0.1.0"
    changelog_path = REPO_ROOT / "CHANGELOG.md"
    assert changelog_path.is_file()
    text = changelog_path.read_text(encoding="utf-8")

    assert "Keep a Changelog" in text
    assert "## [0.1.0]" in text
    bumped_minor = "## [0." + "2.0]"
    assert bumped_minor not in text
    assert "## [1.0.0]" not in text

    for section in ("### Added", "### Changed", "### Fixed", "### Security"):
        assert section in text, f"Missing {section} in CHANGELOG.md"

    required_tokens = (
        "230 International Tables",
        "StructureSession",
        "ExportFidelityReport",
        ".xkcdmc.json",
        "6-Workspace",
        "320–1920px",
        "WCAG 2.2 AA",
        "storytelling_catalog.json",
        "7-joint",
        "Patrick Hand",
        "SIL OFL 1.1",
        "CC BY-NC 3.0",
        "precise: bool",
        "14 3D Bravais lattices",
        "compute_pourbaix_diagram",
        "plot_eis",
        "plot_phonon_thermo",
        "plot_catalytic_cycle",
        "plot_rietveld",
        "plot_tauc",
        "plot_msd",
        "plot_arrhenius",
        "plot_eyring",
        "plot_kinetics_ode",
        "XM_MAX_FILE_BYTES",
    )
    for tok in required_tokens:
        assert tok in text, f"CHANGELOG.md missing milestone item {tok!r}"


def test_toc_and_intro_register_cookbook_and_architecture() -> None:
    """_toc.yml and intro.md expose cookbook and reference/architecture."""
    toc_text = (BOOK_DIR / "_toc.yml").read_text(encoding="utf-8")
    atlas_idx = toc_text.index("- file: character_atlas")
    cook_idx = toc_text.index("- file: cookbook")
    play_idx = toc_text.index("- file: playground")
    assert atlas_idx < cook_idx < play_idx

    ref_idx = toc_text.index("caption: Reference")
    arch_idx = toc_text.index("- file: reference/architecture")
    cap_idx = toc_text.index("- file: reference/capabilities")
    assert ref_idx < arch_idx < cap_idx

    intro_text = (BOOK_DIR / "intro.md").read_text(encoding="utf-8")
    assert ":link: cookbook" in intro_text
    assert ":link: reference/architecture" in intro_text
    assert "cookbook.html" in intro_text


def test_cookbook_objectives_15_domains_citations_and_lazy_imgs() -> None:
    """book/cookbook.md covers 4 objectives, 15 domains, math & citations."""
    cookbook_path = BOOK_DIR / "cookbook.md"
    assert cookbook_path.is_file()
    text = cookbook_path.read_text(encoding="utf-8")

    for obj_num in range(1, 5):
        assert f"### Objective {obj_num} —" in text

    for dom_num in range(1, 16):
        assert f"### Domain {dom_num} —" in text, (
            f"Cookbook missing Domain {dom_num}"
        )

    required_fields = (
        "**Mathematical Definition:**",
        "**Physical Interpretation:**",
        "**Required Inputs, Units & Conventions:**",
        "**Assumptions & Validity Range:**",
        "**Primary Reference Citation:**",
        "**Known Limitations:**",
    )
    for field in required_fields:
        assert text.count(field) >= 12, (
            f"Expected {field} across scientific domain sections in cookbook.md"
        )

    primary_citations = (
        "Birch (1947)",
        "Murnaghan (1944)",
        "Setyawan & Curtarolo (2010)",
        "Cromer & Mann (1968)",
        "Shirley (1972)",
        "Tauc, Grigorovici & Vancu (1966)",
        "Eyring (1935)",
        "Wulff (1901)",
        "Gruber (1976)",
        "Okabe & Ito (2008)",
        "CODATA 2022",
    )
    for cite in primary_citations:
        assert cite in text, f"Cookbook missing primary citation {cite!r}"

    # Zero duplicate Markdown gallery images; all lazy HTML <img> paths exist
    assert not re.findall(r"!\[[^\]]*\]\(_static/gallery/[^)]+\)", text)
    img_srcs = re.findall(
        r'<img\s+src="(_static/gallery/[^"]+)"([^>]*)>',
        text,
    )
    assert len(img_srcs) >= 8
    for rel_src, attrs in img_srcs:
        assert 'loading="lazy"' in attrs
        assert 'decoding="async"' in attrs
        assert 'alt="' in attrs
        assert (BOOK_DIR / rel_src).is_file(), f"Missing image {rel_src}"


def test_architecture_and_capabilities_reference_completeness() -> None:
    """architecture.md & capabilities.md cover design, fidelity & B1-B12."""
    arch_path = BOOK_DIR / "reference" / "architecture.md"
    assert arch_path.is_file()
    arch_text = arch_path.read_text(encoding="utf-8")

    arch_required = (
        "Ten-Capability Unified Platform Architecture",
        "site_ids",
        "site_species",
        "25-Operation `StructureSession`",
        "< 1e-12 Å",
        "storytelling_catalog.json",
        "7-Joint",
        "< 1e-16",
        "1.00000",
        ".xkcdmc.json",
        "gui_only_transforms",
        "raster_imports",
        "ExportFidelityReport",
        "Six SciViz Design Pillars",
        "precise=True",
        "relax_structure",
        "Patrick Hand",
        "SIL Open Font License 1.1",
        "CC BY-NC 3.0",
        "WCAG 2.2 AA",
        "320, 360, 375, 390, 430, 768, 1024, 1440, 1920",
        "Panel & Card Stack Editor",
    )
    for tok in arch_required:
        assert tok in arch_text, f"architecture.md missing {tok!r}"

    arch_imgs = re.findall(
        r'<img\s+src="(\.\./_static/gallery/[^"]+)"([^>]*)>',
        arch_text,
    )
    assert arch_imgs
    for rel_src, attrs in arch_imgs:
        assert 'loading="lazy"' in attrs
        assert 'decoding="async"' in attrs
        assert (arch_path.parent / rel_src).resolve().is_file()

    cap_path = BOOK_DIR / "reference" / "capabilities.md"
    cap_text = cap_path.read_text(encoding="utf-8")
    for tier in (
        "`Quantitative Exact`",
        "`Quantitative Approximate",
        "`Schematic / Qualitative`",
        "INTERNAL_UNITS",
        "write_cif",
        "Selective dynamics",
        "extxyz",
        "6-Workspace Offline Browser",
    ):
        assert tier in cap_text, f"capabilities.md missing {tier!r}"

    for backlog_num in range(1, 13):
        tag = f"`B{backlog_num}`"
        assert tag in cap_text, f"capabilities.md missing backlog item {tag}"


def test_zero_raw_gfm_admonitions_across_entire_book() -> None:
    """All book/ Markdown files use MyST ::: admonitions (0 GFM [!..])."""
    md_files = sorted(BOOK_DIR.rglob("*.md"))
    assert len(md_files) >= 15
    offenders: list[str] = []
    for md_file in md_files:
        content = md_file.read_text(encoding="utf-8")
        hits = _GFM_ALERT_RE.findall(content)
        if hits:
            rel = md_file.relative_to(REPO_ROOT)
            offenders.append(f"{rel}: {hits}")
    assert not offenders, (
        f"Raw GitHub [!...] alerts found in book/ Markdown: {offenders}"
    )


def test_deliverable_fenced_python_blocks_80_cols_and_runnable(
    tmp_path: pathlib.Path,
) -> None:
    """Fenced Python blocks obey <= 80 cols, parse cleanly, and execute."""
    checked_pages = (
        BOOK_DIR / "cookbook.md",
        BOOK_DIR / "reference" / "architecture.md",
        BOOK_DIR / "reference" / "capabilities.md",
        BOOK_DIR / "intro.md",
        BOOK_DIR / "installation.md",
        BOOK_DIR / "character_atlas.md",
        BOOK_DIR / "playground.md",
    )
    cookbook_blocks = _extract_python_blocks(BOOK_DIR / "cookbook.md")
    assert len(cookbook_blocks) >= 18

    for page in checked_pages:
        blocks = _extract_python_blocks(page)
        for idx, block in enumerate(blocks, start=1):
            for line_no, line in enumerate(block.splitlines(), start=1):
                assert len(line) <= 80, (
                    f"{page.relative_to(REPO_ROOT)} block #{idx} line "
                    f"{line_no} is {len(line)} cols (> 80): {line!r}"
                )
            ast.parse(block, filename=f"{page.name}#block{idx}")

    # Execute every block across key Markdown pages in isolated cwd
    executed_count = 0
    prev_cwd = pathlib.Path.cwd()
    try:
        os.chdir(tmp_path)
        for page in (
            BOOK_DIR / "cookbook.md",
            BOOK_DIR / "reference" / "architecture.md",
            BOOK_DIR / "character_atlas.md",
            BOOK_DIR / "installation.md",
        ):
            for idx, block in enumerate(_extract_python_blocks(page), start=1):
                tree = ast.parse(block, filename=f"{page.name}#block{idx}")
                assert _block_ready_for_exec(tree), (
                    f"{page.name} block #{idx} references missing xm.* API"
                )
                ns: dict[str, Any] = {"__name__": "__cookbook_test__"}
                exec(  # noqa: S102  # pylint: disable=exec-used
                    compile(tree, f"{page.name}#block{idx}", "exec"),
                    ns,
                )
                plt.close("all")
                executed_count += 1
    finally:
        plt.close("all")
        os.chdir(prev_cwd)

    assert executed_count >= 23
