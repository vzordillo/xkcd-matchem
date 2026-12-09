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
"""Milestone 1 core, style, and native I/O hardening and deduplication tests."""

from __future__ import annotations

import pathlib
import sys

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem import style
from xkcd_matchem.core import brillouin
from xkcd_matchem.core import exceptions
from xkcd_matchem.core import geometry
from xkcd_matchem.core import neighbors
from xkcd_matchem.core import wulff
from xkcd_matchem.io import loader
from xkcd_matchem.io.adapters import ase_adapter
from xkcd_matchem.io.native import _limits
from xkcd_matchem.io.native import cp2k
from xkcd_matchem.io.native import gaussian
from xkcd_matchem.io.native import gromacs
from xkcd_matchem.io.native import lobster
from xkcd_matchem.io.native import orca
from xkcd_matchem.io.native import pdb
from xkcd_matchem.io.native import phonopy
from xkcd_matchem.io.native import qe
from xkcd_matchem.io.native import sdf
from xkcd_matchem.io.native import vasp
from xkcd_matchem.style import fonts
from xkcd_matchem.style import layout
from xkcd_matchem.style import palettes
from xkcd_matchem.style import patterns
from xkcd_matchem.style import theme


matplotlib.use("Agg")


def test_https_font_url_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    url = "https://example.com/xkcd-script.ttf"
    assert fonts._validate_https_url(url) == url
    for bad_url in (
        "http://example.com/xkcd-script.ttf",
        "file:///etc/passwd",
        "ftp://example.com/font.ttf",
        "https:///missing_host.ttf",
    ):
        with pytest.raises(exceptions.StyleError, match="Refusing insecure"):
            fonts._validate_https_url(bad_url)

    monkeypatch.setattr(
        fonts, "_XKCD_SCRIPT_URL", "http://insecure.example/font.ttf"
    )
    with pytest.raises(exceptions.StyleError, match="Refusing insecure"):
        fonts.fetch_xkcd_script(cache_dir=tmp_path / "font_cache")


def test_unified_wcag_and_shared_theme_helpers() -> None:
    # Verify exact IEC 61966-2-1 0.04045 cutoff and delegation parity.
    assert theme.relative_luminance("#000000") == pytest.approx(0.0)
    assert theme.relative_luminance("#FFFFFF") == pytest.approx(1.0)
    assert theme.wcag_contrast_ratio("#FFFFFF", "#000000") == pytest.approx(
        21.0
    )
    boundary_hex = "#0A0A0A"  # sRGB 10/255 = 0.0392157; #0B0B0B = 0.043137
    assert layout.relative_luminance(boundary_hex) == pytest.approx(
        theme.relative_luminance(boundary_hex)
    )
    assert style.wcag_contrast_ratio(
        "#F0E442", palettes.DARK_BOARD
    ) == pytest.approx(
        theme.wcag_contrast_ratio("#F0E442", palettes.DARK_BOARD)
    )

    # High-contrast text on yellow badge even on dark themes.
    badge_txt = theme.best_contrast_text("#F0E442")
    assert theme.wcag_contrast_ratio(badge_txt, "#F0E442") >= 4.5

    # ensure_wcag_color / ensure_wcag_contrast parity including mid-gray pole.
    lifted = theme.ensure_wcag_color("#003366", palettes.DARK_BOARD)
    assert theme.wcag_contrast_ratio(lifted, palettes.DARK_BOARD) >= 4.5
    assert layout.ensure_wcag_contrast(
        "#003366", palettes.DARK_BOARD
    ) == lifted
    high_pole = theme.ensure_wcag_color("#777777", "#6E6E6E", min_ratio=4.5)
    assert theme.wcag_contrast_ratio(high_pole, "#6E6E6E") >= 4.5
    max_pole = theme.ensure_wcag_color("#777777", "#777777", min_ratio=7.0)
    assert max_pole.lower() in ("#ffffff", "#000000")

    # Shared guide, series, and un-sketched legend helpers.
    assert theme.theme_muted_guide(palettes.PAPER) == palettes.MUTED_GRAY
    assert (
        theme.theme_muted_guide(patterns.BLUEPRINT_BG)
        == patterns.BLUEPRINT_GRID
    )
    assert theme.theme_muted_guide(palettes.DARK_BOARD) == "#94A3B8"

    assert (
        theme.theme_series_color("#0072B2", palettes.PAPER, palettes.INK)
        == "#0072B2"
    )
    assert (
        theme.theme_series_color(
            "#000000", palettes.DARK_BOARD, palettes.DARK_CHALK
        )
        == palettes.DARK_CHALK
    )
    assert (
        theme.theme_series_color(
            "#0072B2", palettes.DARK_BOARD, palettes.DARK_CHALK
        )
        == "#56B4E9"
    )
    dark_lifted = theme.theme_series_color(
        "#1B263B", palettes.DARK_BOARD, palettes.DARK_CHALK
    )
    assert theme.wcag_contrast_ratio(dark_lifted, palettes.DARK_BOARD) >= 3.5

    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0], label="Series A")
    leg = theme.style_legend(
        ax,
        palettes.DARK_CHALK,
        palettes.DARK_BOARD,
        title="Legend",
        frameon=True,
    )
    sketch_1 = leg.get_frame().get_sketch_params()
    assert sketch_1 is not None
    assert sketch_1[0] == 0.0
    # Re-styling existing legend with empty kwargs preserves un-sketched frame.
    leg2 = theme.style_legend(ax, palettes.INK, palettes.PAPER)
    assert leg2 is leg
    sketch_2 = leg2.get_frame().get_sketch_params()
    assert sketch_2 is not None
    assert sketch_2[0] == 0.0
    plt.close(fig)


def test_precise_mode_context_and_nested_inheritance() -> None:
    before_sketch = matplotlib.rcParams["path.sketch"]
    assert not theme.is_precise_mode()

    with theme.xkcd_style("classic", precise=True):
        assert theme.is_precise_mode()
        assert matplotlib.rcParams["path.sketch"] == (0.0, 0.0, 0.0)
        assert theme.stroke_weights("classic").primary == pytest.approx(1.8)

        # Inner plotter-style context with default precise=None inherits True.
        vols = [18.0, 19.0, 20.0, 21.0, 22.0]
        enes = [-10.1, -10.4, -10.5, -10.42, -10.2]
        ax = xm.plot_eos(vols, enes, preset="dark_chalk")
        sp_sketch = ax.spines["bottom"].get_sketch_params()
        assert sp_sketch is not None
        assert sp_sketch[0] == 0.0
        plt.close(ax.figure)

        # Explicit inner precise=False temporarily re-enables sketch wiggle.
        with theme.xkcd_style("classic", precise=False):
            assert not theme.is_precise_mode()
            assert matplotlib.rcParams["path.sketch"][0] > 0.0

        assert theme.is_precise_mode()
        assert matplotlib.rcParams["path.sketch"] == (0.0, 0.0, 0.0)

    assert not theme.is_precise_mode()
    assert matplotlib.rcParams["path.sketch"] == before_sketch


def test_loader_ase_unknown_format_handling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    unknown = tmp_path / "mystery.unrecognized_ext"
    unknown.write_text("not a chemistry format\n", encoding="utf-8")

    # 1. With ASE simulated as missing.
    monkeypatch.setitem(sys.modules, "ase", None)
    monkeypatch.setitem(sys.modules, "ase.io", None)
    with pytest.raises(exceptions.UnsupportedFormatError):
        loader.load(unknown)
    monkeypatch.undo()

    # 2. With simulated ASE UnknownFileTypeError from ase.io.formats.
    unknown_err_cls = type(
        "UnknownFileTypeError",
        (Exception,),
        {"__module__": "ase.io.formats"},
    )
    monkeypatch.setattr(
        ase_adapter,
        "read_via_ase",
        lambda *_a, **_k: (_ for _ in ()).throw(
            unknown_err_cls("unrecognized_ext")
        ),
    )
    with pytest.raises(exceptions.UnsupportedFormatError, match="unrecognized"):
        loader.load(unknown)

    # 3. Genuine unexpected runtime errors from ASE still propagate.
    monkeypatch.setattr(
        ase_adapter,
        "read_via_ase",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("io boom")),
    )
    with pytest.raises(RuntimeError, match="io boom"):
        loader.load(unknown)


def test_all_native_parsers_enforce_limits_and_share_float_splitter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    # 1. Shared Fortran touching-float splitter identity and accuracy.
    assert vasp._split_touching_floats is _limits.split_touching_floats
    assert qe._split_touching_floats is _limits.split_touching_floats
    assert (
        _limits.split_touching_floats("1.23-4.56-0.78 1.0e-3-2.0")
        == "1.23 -4.56 -0.78 1.0e-3 -2.0"
    )

    # 2. Every native parser module imports and invokes check_file_size.
    native_dir = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src"
        / "xkcd_matchem"
        / "io"
        / "native"
    )
    parser_modules = [
        p
        for p in sorted(native_dir.glob("*.py"))
        if p.name not in ("__init__.py", "_limits.py")
    ]
    assert len(parser_modules) == 14
    for mod_file in parser_modules:
        src = mod_file.read_text(encoding="utf-8")
        assert "_limits.check_file_size(" in src, (
            f"{mod_file.name} is missing _limits.check_file_size guard"
        )

    # 3. File-size ceiling triggers ParseError across all 9 newly guarded files.
    samples: list[tuple[str, str, object]] = [
        (
            "md.ener",
            "# Step Time\n0 0.0 0.1 300.0 -10.0\n1 0.5 0.1 301.0 -10.1\n",
            cp2k.read_cp2k_ener,
        ),
        (
            "xtb.out",
            "$coord\n0.0 0.0 0.0 H\n0.0 0.0 1.4 H\n$end\n",
            cp2k.read_xtb_out,
        ),
        (
            "h2.gjf",
            "# HF/3-21G\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
            gaussian.read_gaussian_gjf,
        ),
        (
            "h2.log",
            " Standard orientation:\n1\n2\n3\n4\n"
            " 1 1 0 0.0 0.0 0.0\n 2 1 0 0.0 0.0 0.74\n ----\n",
            gaussian.read_gaussian_log,
        ),
        (
            "h2.fchk",
            "Atomic numbers I N= 2\n 1 1\n"
            "Current cartesian coordinates R N= 6\n"
            " 0.0 0.0 0.0 0.0 0.0 1.4\n",
            gaussian.read_gaussian_fchk,
        ),
        (
            "h2.gro",
            "H2\n2\n    1H2      H1    1   0.000   0.000   0.000\n"
            "    1H2      H2    2   0.000   0.000   0.074\n   1.0 1.0 1.0\n",
            gromacs.read_gro,
        ),
        (
            "rdf.xvg",
            '@ title "RDF"\n0.1 0.0\n0.2 1.2\n',
            gromacs.read_xvg,
        ),
        (
            "COHPCAR.lobster",
            "COHP\n1 1 2 0 0\nAverage\n-1.0 0.1 0.1\n0.0 -0.2 0.0\n",
            lobster.read_cohpcar,
        ),
        (
            "h2.inp",
            "! HF\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n",
            orca.read_orca_inp,
        ),
        (
            "h2.orca",
            "CARTESIAN COORDINATES (ANGSTROEM)\n---\n"
            "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n",
            orca.read_orca_out,
        ),
        (
            "two.pdb",
            "MODEL        1\n"
            "ATOM      1  H   UNK A   1       0.000   0.000   0.000  1.00  0.00"
            "           H\n"
            "ATOM      2  H   UNK A   1       0.000   0.000   0.740  1.00  0.00"
            "           H\n"
            "ENDMDL\n"
            "MODEL        2\n"
            "ATOM      1  H   UNK A   1       0.000   0.000   0.000  1.00  0.00"
            "           H\n"
            "ATOM      2  H   UNK A   1       0.000   0.000   0.760  1.00  0.00"
            "           H\n"
            "ENDMDL\n",
            pdb.read_pdb_trajectory,
        ),
        (
            "band.yaml",
            "phonon:\n- q-position: [0, 0, 0]\n  distance: 0.0\n  band:\n"
            "  - frequency: 1.0\n- q-position: [0.5, 0, 0]\n  distance: 0.5\n"
            "  band:\n  - frequency: 2.0\n",
            phonopy.read_phonopy_bands,
        ),
        (
            "si.pwi",
            "CELL_PARAMETERS angstrom\n3 0 0\n0 3 0\n0 0 3\n"
            "ATOMIC_POSITIONS crystal\nSi 0 0 0\nSi 0.25 0.25 0.25\n",
            qe.read_qe_in,
        ),
        (
            "si.pwo",
            "     lattice parameter (alat)  =       5.0000  a.u.\n"
            "ATOMIC_POSITIONS (angstrom)\nSi 0.0 0.0 0.0\nSi 1.3 1.3 1.3\n\n",
            qe.read_qe_out,
        ),
        (
            "bands.dat",
            " &plot nbnd= 2, nks= 2 /\n0.0 0.0 0.0\n-1.0 1.0\n"
            "0.5 0.0 0.0\n-0.5 1.5\n",
            qe.read_qe_bands,
        ),
        (
            "dos.dat",
            "# E (eV)  dos(E)  EFermi =  1.20 eV\n0.0 1.0\n1.0 2.0\n",
            qe.read_qe_dos,
        ),
        (
            "h2.sdf",
            "H2\n  xm\n\n  2  1  0  0  0  0            999 V2000\n"
            "    0.0000    0.0000    0.0000 H   0  0\n"
            "    0.0000    0.0000    0.7400 H   0  0\n"
            "  1  2  1  0\nM  END\n",
            sdf.read_sdf,
        ),
        (
            "h2.mol2",
            "@<TRIPOS>ATOM\n1 H1 0.0 0.0 0.0 H\n2 H2 0.0 0.0 0.74 H\n",
            sdf.read_mol2,
        ),
    ]

    for fname, content, reader in samples:
        fpath = tmp_path / fname
        fpath.write_text(content, encoding="utf-8")
        # Baseline parse succeeds with normal limits.
        assert reader(fpath) is not None  # type: ignore[operator]
        # File-byte ceiling triggers ParseError.
        monkeypatch.setenv("XM_MAX_FILE_BYTES", "4")
        with pytest.raises(exceptions.ParseError, match="XM_MAX_FILE_BYTES"):
            reader(fpath)  # type: ignore[operator]
        monkeypatch.delenv("XM_MAX_FILE_BYTES")

    # 4. Atom-count ceiling (XM_MAX_ATOMS=1) blocks 2-atom structure files.
    monkeypatch.setenv("XM_MAX_ATOMS", "1")
    for fname, reader in (
        ("xtb.out", cp2k.read_xtb_out),
        ("h2.gjf", gaussian.read_gaussian_gjf),
        ("h2.log", gaussian.read_gaussian_log),
        ("h2.fchk", gaussian.read_gaussian_fchk),
        ("h2.gro", gromacs.read_gro),
        ("h2.inp", orca.read_orca_inp),
        ("h2.orca", orca.read_orca_out),
        ("two.pdb", pdb.read_pdb),
        ("si.pwi", qe.read_qe_in),
        ("si.pwo", qe.read_qe_out),
        ("h2.sdf", sdf.read_sdf),
        ("h2.mol2", sdf.read_mol2),
    ):
        with pytest.raises(exceptions.ParseError, match="XM_MAX_ATOMS"):
            reader(tmp_path / fname)
    monkeypatch.delenv("XM_MAX_ATOMS")

    # 5. Frame ceiling (XM_MAX_FRAMES=1) blocks multi-frame streams, while
    # single-frame read_pdb(max_frames=1) remains backward-compatible.
    monkeypatch.setenv("XM_MAX_FRAMES", "1")
    assert pdb.read_pdb(tmp_path / "two.pdb").formula() == "H2"
    for fname, reader in (
        ("md.ener", cp2k.read_cp2k_ener),
        ("rdf.xvg", gromacs.read_xvg),
        ("two.pdb", pdb.read_pdb_trajectory),
        ("band.yaml", phonopy.read_phonopy_bands),
    ):
        with pytest.raises(exceptions.ParseError, match="XM_MAX_FRAMES"):
            reader(tmp_path / fname)  # type: ignore[operator]
    monkeypatch.delenv("XM_MAX_FRAMES")


def test_canonical_core_lll_and_3d_polygon_deduplication() -> None:
    assert neighbors._lll_reduce_with_transform is (
        geometry.lll_reduce_with_transform
    )
    assert brillouin._deduplicate_points_3d is geometry.deduplicate_points_3d
    assert wulff._deduplicate_points_3d is geometry.deduplicate_points_3d
    assert brillouin._order_ccw_and_area is geometry.order_ccw_and_area_3d
    assert wulff._order_polygon_ccw is geometry.order_polygon_ccw_3d
    assert wulff._polygon_area_3d is geometry.polygon_area_3d

    skewed = np.array(
        [[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [9.0, 4.0, 1.0]], dtype=np.float64
    )
    red, u_mat = geometry.lll_reduce_with_transform(skewed)
    assert abs(round(float(np.linalg.det(u_mat)))) == 1
    assert np.allclose(red, u_mat.astype(np.float64) @ skewed)

    # 1D basis fast-path and validation errors.
    red1, u1 = geometry.lll_reduce_with_transform(np.array([[2.0, 0.0, 0.0]]))
    assert u1.shape == (1, 1)
    assert u1[0, 0] == 1
    assert np.allclose(red1, [[2.0, 0.0, 0.0]])
    with pytest.raises(exceptions.StructureError):
        geometry.lll_reduce_with_transform(skewed, delta=1.0)

    # Coplanar 3D square with duplicate vertex.
    pts = np.array(
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [2.0, 2.0, 1.0 + 1e-9],
        ],
        dtype=np.float64,
    )
    dedup = geometry.deduplicate_points_3d(pts, tol=1e-6)
    assert len(dedup) == 4
    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ordered, area = geometry.order_ccw_and_area_3d(dedup, normal)
    assert len(ordered) == 4
    assert area == pytest.approx(4.0)
    cross = np.cross(ordered[1] - ordered[0], ordered[2] - ordered[0])
    assert float(np.dot(cross, normal)) > 0.0
    assert geometry.polygon_area_3d(dedup[:2], normal) == 0.0
