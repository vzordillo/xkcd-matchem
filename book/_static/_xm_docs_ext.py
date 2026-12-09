# ruff: noqa: INP001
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
"""Sphinx post-build asset trimmer for unused webpack source maps."""

from __future__ import annotations

import pathlib
import shutil
from typing import Any

from PIL import Image


def _prune_unused_sourcemaps(app: Any, exception: Exception | None) -> None:
    """Remove unused theme sourcemaps, caches, and non-English locale packs.

    Args:
        app: Active Sphinx application instance.
        exception: Build exception raised by Sphinx, if any.
    """
    if exception is not None or getattr(app.builder, "format", "") != "html":
        return
    outdir = pathlib.Path(app.outdir)
    static_dir = outdir / "_static"
    if not static_dir.is_dir():
        return
    for map_file in static_dir.rglob("*.map"):
        if map_file.is_file():
            map_file.unlink()
    for unused_dir in (
        static_dir / "__pycache__",
        static_dir / "locales",
        outdir / "_sources",
    ):
        if unused_dir.is_dir():
            shutil.rmtree(unused_dir)
    copied_self = static_dir / "_xm_docs_ext.py"
    if copied_self.is_file():
        copied_self.unlink()
    _optimize_built_pngs(outdir)


def _optimize_built_pngs(outdir: pathlib.Path) -> None:
    """Compresses built HTML PNG copies without altering source assets."""
    for folder in (outdir / "_images", outdir / "_static" / "gallery"):
        if not folder.is_dir():
            continue
        for png_path in sorted(folder.glob("*.png")):
            with Image.open(png_path) as img:
                if img.mode == "P":
                    continue
                rgb = img.convert("RGBA" if "A" in img.getbands() else "RGB")
                pal = rgb.quantize(colors=256, dither=Image.Dither.NONE)
                pal.save(png_path, format="PNG", optimize=True)


def setup(app: Any) -> dict[str, Any]:
    """Register the post-build asset diet hook with Sphinx.

    Args:
        app: Active Sphinx application instance.

    Returns:
        Sphinx extension metadata dictionary.
    """
    app.connect("build-finished", _prune_unused_sourcemaps)
    return {
        "version": "0.2.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
