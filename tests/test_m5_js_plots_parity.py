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
"""Milestone 5 Node-vs-Python 2D solvers, parsers, Six-Pillar SVG & codegen."""

from __future__ import annotations

import ast
import json
import pathlib
import shutil
import subprocess
from typing import Any
from xml.etree import ElementTree as ET

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.core import spectroscopy as core_spec
from xkcd_matchem.core import wulff as core_wulff
from xkcd_matchem.data import scattering
from xkcd_matchem.plots import _spectroscopy_nmr_core as nmr_core
from xkcd_matchem.plots import _spectroscopy_xps as spec_xps
from xkcd_matchem.render import _interactive_payload
from xkcd_matchem.style import theme


matplotlib.use("Agg")

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SAMPLES_DIR = _REPO_ROOT / "src" / "xkcd_matchem" / "data" / "samples"
_JS_PLOTS_PATH = (
    _REPO_ROOT
    / "src"
    / "xkcd_matchem"
    / "data"
    / "templates"
    / "studio_plots_2d.js"
)

ALL_9_PRESETS: tuple[str, ...] = (
    "classic",
    "notebook",
    "poster",
    "minimal",
    "dark_chalk",
    "blueprint",
    "talk_16x9",
    "talk_dark",
    "graphical_abstract",
)


def _require_node() -> str:
    """Locates the Node.js binary for executing studio_plots_2d.js."""
    found = shutil.which("node")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if pathlib.Path(candidate).is_file():
            return candidate
    pytest.skip("Node.js runtime not available")
    raise AssertionError("unreachable")


def _run_node_plots(
    tmp_path: pathlib.Path,
    script_body: str,
    payload: dict[str, Any] | None = None,
    name: str = "plots2d_driver.js",
) -> dict[str, Any]:
    """Executes a Node test script against studio_plots_2d.js."""
    node_bin = _require_node()
    driver_file = tmp_path / name
    payload_file = tmp_path / f"{name}.json"
    payload_file.write_text(json.dumps(payload or {}), encoding="utf-8")
    full_js = (
        "const fs = require('fs');\n"
        f"const XMP = require({json.dumps(str(_JS_PLOTS_PATH))});\n"
        "const INP = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
        f"{script_body}\n"
    )
    driver_file.write_text(full_js, encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver_file), str(payload_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    res: dict[str, Any] = json.loads(proc.stdout)
    return res


def _serialize_atoms_for_js(atoms: xm.AtomsData) -> dict[str, Any]:
    """Serializes AtomsData fields including site_species & occupancies."""
    base = _interactive_payload.serialize_editor_fields(atoms)
    base.update(
        {
            "symbols": list(atoms.symbols),
            "positions": atoms.positions.tolist(),
            "cell": atoms.cell.tolist() if atoms.cell is not None else None,
            "pbc": [bool(p) for p in atoms.pbc],
        }
    )
    return base


def test_js_exports_and_compact_bundled_js_safety(
    tmp_path: pathlib.Path,
) -> None:
    """XMPlots2D loads cleanly both raw and after compact_bundled_js."""
    raw_src = _JS_PLOTS_PATH.read_text(encoding="utf-8")
    compacted = _interactive_payload.compact_bundled_js(raw_src)
    compact_file = tmp_path / "studio_plots_2d.min.js"
    compact_file.write_text(compacted, encoding="utf-8")

    node_bin = _require_node()
    driver = tmp_path / "check_min.js"
    driver.write_text(
        f"require({json.dumps(str(compact_file))});\n"
        "const api = globalThis.XMPlots2D;\n"
        "const ds = api.getCurated2DDatasetsJS();\n"
        "const svg = api.exportPlot2DSVGJS(ds[0]);\n"
        "const xrdFallback = api.computeXRDJS(ds[0].data.structure || {\n"
        "  symbols: ['Fe', 'O'],\n"
        "  positions: [[0, 0, 0], [2.15, 2.15, 2.15]],\n"
        "  cell: [[4.3, 0, 0], [0, 4.3, 0], [0, 0, 4.3]],\n"
        "  pbc: [true, true, true],\n"
        "});\n"
        "process.stdout.write(JSON.stringify({\n"
        "  ok: Boolean(\n"
        "    api &&\n"
        "    ds.length === 10 &&\n"
        "    svg.startsWith('<svg') &&\n"
        "    xrdFallback.peaks.length > 0\n"
        "  ),\n"
        "  keys: Object.keys(api),\n"
        "}));\n",
        encoding="utf-8",
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, str(driver)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    for req_fn in (
        "computeXRDJS",
        "broadenSpectrumJS",
        "expandNMRMultipletJS",
        "computeShirleyBackgroundJS",
        "fitBirchMurnaghanJS",
        "computeTrajectoryMetricsJS",
        "parse2DFileJS",
        "getCurated2DDatasetsJS",
        "renderPlot2DCanvasJS",
        "exportPlot2DSVGJS",
        "buildProjectObjectJS",
        "parseProjectObjectJS",
        "plot2DToPythonSnippetJS",
    ):
        assert req_fn in out["keys"]


def test_xrd_parity_nacl_si_and_disordered_fe_mn_o(
    tmp_path: pathlib.Path,
) -> None:
    """JS computeXRDJS matches compute_xrd <1e-4 deg 2theta & <0.5%."""
    nacl = xm.load_sample("nacl.cif")
    si = xm.load_sample("si_diamond.cif")
    assert isinstance(nacl, xm.AtomsData)
    assert isinstance(si, xm.AtomsData)

    # Substitutionally disordered rocksalt Fe0.5Mn0.5O (a = 4.38 A)
    a_fmo = 4.38
    cell_fmo = np.diag([a_fmo, a_fmo, a_fmo])
    frac_fmo = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    site_sp = tuple(
        [{"Fe": 0.5, "Mn": 0.5} for _ in range(4)]
        + [{"O": 1.0} for _ in range(4)]
    )
    fmo = xm.AtomsData(
        symbols=["Fe"] * 4 + ["O"] * 4,
        positions=frac_fmo @ cell_fmo,
        cell=cell_fmo,
        pbc=(True, True, True),
        metadata={"site_species": site_sp},
    )

    cm_compact = {
        sym: [
            *[round(v, 5) for v in rec.a],
            *[round(v, 5) for v in rec.b],
            round(rec.c, 5),
        ]
        for sym, rec in scattering.CROMER_MANN_TABLE.items()
    }

    cases = {
        "nacl": nacl,
        "si": si,
        "fe_mn_o": fmo,
    }
    py_refs = {
        key: core_spec.compute_xrd(
            st,
            two_theta_range=(10.0, 90.0),
            fwhm=0.35,
            step=0.05,
        )
        for key, st in cases.items()
    }

    script = """
    globalThis.XM_CROMER_MANN = INP.cm_compact;
    const out = {};
    for (const [k, st] of Object.entries(INP.structures)) {
      out[k] = XMP.computeXRDJS(st, {
        twoThetaRange: [10.0, 90.0],
        fwhm: 0.35,
        step: 0.05,
      });
    }
    delete globalThis.XM_CROMER_MANN;
    process.stdout.write(JSON.stringify(out));
    """
    js_res = _run_node_plots(
        tmp_path,
        script,
        {
            "structures": {
                k: _serialize_atoms_for_js(v) for k, v in cases.items()
            },
            "cm_compact": cm_compact,
        },
    )

    for key, py_spec in py_refs.items():
        js_spec = js_res[key]
        assert len(js_spec["peaks"]) == len(py_spec.peaks)
        for js_pk, py_pk in zip(js_spec["peaks"], py_spec.peaks, strict=True):
            assert abs(js_pk["position"] - py_pk.position) < 1e-4
            assert abs(js_pk["intensity"] - py_pk.intensity) < 0.5
            assert js_pk["label"] == py_pk.label
        y_js = np.asarray(js_spec["y"], dtype=np.float64)
        assert y_js.shape == py_spec.y.shape
        assert float(np.max(np.abs(y_js - py_spec.y))) < 0.05


def test_broaden_spectrum_parity_all_profiles(
    tmp_path: pathlib.Path,
) -> None:
    """JS broadenSpectrumJS matches broaden_peaks across all 4 profiles."""
    pos = [820.0, 1186.0, 1688.0, 1754.0]
    amp = [45.0, 100.0, 88.0, 96.0]
    x_grid = np.linspace(600.0, 2000.0, 350)

    script = """
    const out = {};
    for (const prof of ['lorentzian', 'gaussian', 'pseudo_voigt', 'voigt']) {
      for (const norm of ['height', 'area']) {
        out[`${prof}_${norm}`] = XMP.broadenSpectrumJS(
          { positions: INP.pos, intensities: INP.amp },
          { xGrid: INP.x_grid, fwhm: 32.0, profile: prof, normalize: norm }
        ).y;
      }
    }
    process.stdout.write(JSON.stringify(out));
    """
    js_res = _run_node_plots(
        tmp_path,
        script,
        {"pos": pos, "amp": amp, "x_grid": x_grid.tolist()},
    )
    for prof in ("lorentzian", "gaussian", "pseudo_voigt", "voigt"):
        for norm in ("height", "area"):
            py_y = core_spec.broaden_peaks(
                pos,
                amp,
                x_grid,
                fwhm=32.0,
                profile=prof,
                normalize=norm,
            )
            js_y = np.asarray(js_res[f"{prof}_{norm}"], dtype=np.float64)
            scale = max(float(np.max(np.abs(py_y))), 1.0)
            assert float(np.max(np.abs(js_y - py_y))) / scale < 1e-9


def test_shirley_background_and_xps_components_parity(
    tmp_path: pathlib.Path,
) -> None:
    """JS computeShirleyBackgroundJS matches Python Shirley <1e-6."""
    # Test both ascending and descending binding energy grids
    be_desc = np.linspace(293.0, 281.0, 241)
    comps = [
        {"center": 284.8, "amplitude": 6400.0, "fwhm": 1.15, "label": "C-C"},
        {"center": 286.5, "amplitude": 2300.0, "fwhm": 1.25, "label": "C-O"},
        {
            "center": 288.9,
            "amplitude": 1500.0,
            "fwhm": 1.30,
            "splitting": 1.4,
            "branching_ratio": 0.5,
            "label": "O-C=O",
        },
    ]
    peaks_synth = core_spec.broaden_peaks(
        [284.8, 286.5, 288.9, 290.3],
        [6400.0, 2300.0, 1500.0, 750.0],
        be_desc,
        fwhm=1.20,
        profile="pseudo_voigt",
    )
    order = np.argsort(be_desc)
    cum = nmr_core.cumulative_trapezoid(be_desc[order], peaks_synth[order])
    inv_ord = np.empty_like(order)
    inv_ord[order] = np.arange(be_desc.size)
    step_bg = 800.0 + 1700.0 * (cum[inv_ord] / float(cum[-1]))
    counts = step_bg + peaks_synth + 25.0 * np.sin(be_desc * 4.0)

    py_bg = spec_xps.compute_shirley_background(be_desc, counts)
    be_asc, y_asc, bg_asc, env_asc, _, _ = spec_xps.prepare_xps_arrays(
        be_desc, counts, comps, fwhm=1.2, background="shirley"
    )

    script = """
    const res = XMP.computeShirleyBackgroundJS(INP.be, INP.counts, {
      components: INP.comps,
      fwhm: 1.2,
    });
    process.stdout.write(JSON.stringify(res));
    """
    js_res = _run_node_plots(
        tmp_path,
        script,
        {
            "be": be_desc.tolist(),
            "counts": counts.tolist(),
            "comps": comps,
        },
    )

    js_bg = np.asarray(js_res["background"], dtype=np.float64)
    assert float(np.max(np.abs(js_bg - py_bg))) < 1e-6

    js_env_asc = np.asarray(js_res["envelope"], dtype=np.float64)[order]
    js_res_asc = np.asarray(js_res["residual"], dtype=np.float64)[order]
    assert float(np.max(np.abs(js_bg[order] - bg_asc))) < 1e-6
    assert float(np.max(np.abs(js_env_asc - env_asc))) < 1e-6
    assert float(np.max(np.abs(js_res_asc - (y_asc - env_asc)))) < 1e-6
    assert len(js_res["components"]) == 4


def test_nmr_multiplet_parity_all_splitting_codes(
    tmp_path: pathlib.Path,
) -> None:
    """JS expandNMRMultipletJS matches expand_nmr_multiplet within <1e-9."""
    specs: list[tuple[float, float, str, Any, float]] = [
        (2.15, 3.0, "s", 0.0, 400.0),
        (7.42, 2.0, "d", 8.4, 400.0),
        (1.22, 3.0, "t", 7.0, 400.0),
        (3.70, 2.0, "q", 7.0, 400.0),
        (1.65, 2.0, "quint", 7.2, 500.0),
        (1.48, 2.0, "sext", 7.1, 500.0),
        (2.92, 1.0, "sept", 6.8, 600.0),
        (5.82, 1.0, "dd", [17.2, 10.4], 400.0),
        (6.24, 1.0, "dt", [15.6, 6.8], 400.0),
        (3.95, 1.0, "ddd", [11.2, 7.6, 3.4], 600.0),
    ]

    script = """
    const singles = INP.specs.map((sp) =>
      XMP.expandNMRMultipletJS(sp[0], sp[1], sp[2], sp[3], sp[4])
    );
    const full = XMP.expandNMRMultipletJS([
      { shift: 3.70, integral: 2.0, multiplicity: 'q', j_hz: 7.0 },
      { shift: 2.61, integral: 1.0, multiplicity: 's', j_hz: 0.0 },
      { shift: 1.22, integral: 3.0, multiplicity: 't', j_hz: 7.0 },
    ], { freqMHz: 400.0, ppmMin: -0.25, ppmMax: 4.5, lineWidthHz: 7.2 });
    process.stdout.write(JSON.stringify({ singles, full }));
    """
    js_res = _run_node_plots(
        tmp_path,
        script,
        {"specs": [list(s) for s in specs]},
    )

    for sp, js_item in zip(specs, js_res["singles"], strict=True):
        py_pos, py_wt = nmr_core.expand_nmr_multiplet(
            sp[0], sp[1], sp[2], sp[3], sp[4]
        )
        js_pos = np.asarray(js_item["positions_ppm"], dtype=np.float64)
        js_wt = np.asarray(js_item["stick_areas"], dtype=np.float64)
        assert js_pos.shape == py_pos.shape
        assert float(np.max(np.abs(js_pos - py_pos))) < 1e-9
        assert float(np.max(np.abs(js_wt - py_wt))) < 1e-9

    assert js_res["full"]["total_protons"] == pytest.approx(6.0, abs=1e-12)
    assert js_res["full"]["integral"][0] == pytest.approx(6.0, rel=1e-2)
    assert js_res["full"]["integral"][-1] == pytest.approx(0.0, abs=1e-9)


def test_birch_murnaghan_eos_parity(tmp_path: pathlib.Path) -> None:
    """JS fitBirchMurnaghanJS matches fit_birch_murnaghan within <1e-4."""
    v_cu = np.linspace(10.2, 13.6, 11)
    b0_cu_ev = 138.6 / 160.2176634
    e_cu = core_wulff.birch_murnaghan_energy(
        v_cu, -3.725, 11.82, b0_cu_ev, 4.85
    )

    rng = np.random.default_rng(42)
    v_si = np.linspace(17.5, 23.5, 13)
    b0_si_ev = 98.4 / 160.2176634
    e_si = core_wulff.birch_murnaghan_energy(
        v_si, -10.842, 20.04, b0_si_ev, 4.22
    ) + rng.normal(0.0, 3e-4, size=v_si.size)

    py_cu = core_wulff.fit_birch_murnaghan(v_cu, e_cu, energy_basis="atom")
    py_si = core_wulff.fit_birch_murnaghan(v_si, e_si, energy_basis="cell")

    script = """
    const cu = XMP.fitBirchMurnaghanJS(INP.v_cu, INP.e_cu, {
      energyBasis: 'atom',
    });
    const si = XMP.fitBirchMurnaghanJS(INP.v_si, INP.e_si, {
      energyBasis: 'cell',
    });
    process.stdout.write(JSON.stringify({ cu, si }));
    """
    js_res = _run_node_plots(
        tmp_path,
        script,
        {
            "v_cu": v_cu.tolist(),
            "e_cu": e_cu.tolist(),
            "v_si": v_si.tolist(),
            "e_si": e_si.tolist(),
        },
    )

    for key, py_fit in (("cu", py_cu), ("si", py_si)):
        jf = js_res[key]
        assert abs(jf["v0"] - py_fit.v0) < 1e-4
        assert abs(jf["e0"] - py_fit.e0) < 1e-4
        assert abs(jf["b0_gpa"] - py_fit.b0_gpa) < 1e-4
        assert abs(jf["b0_prime"] - py_fit.b0_prime) < 1e-4
        assert abs(jf["rmse_ev"] - py_fit.rmse_ev) < 1e-6
        assert abs(jf["r_squared"] - py_fit.r_squared) < 1e-6


def test_trajectory_metrics_kabsch_rmsd_and_energy_parity(
    tmp_path: pathlib.Path,
) -> None:
    """JS computeTrajectoryMetricsJS matches Trajectory.rmsd & energy."""
    sn2 = xm.load_trajectory(_SAMPLES_DIR / "sn2_neb.xyz")
    cu_md = xm.load_trajectory(_SAMPLES_DIR / "cu_md.lammpstrj")

    def _pack_traj(traj: xm.Trajectory) -> dict[str, Any]:
        return {
            "symbols": list(traj[0].symbols),
            "cell": (
                traj[0].cell.tolist() if traj[0].cell is not None else None
            ),
            "pbc": [bool(x) for x in traj[0].pbc],
            "frames": [
                {
                    "positions": fr.positions.tolist(),
                    "cell": (
                        fr.cell.tolist() if fr.cell is not None else None
                    ),
                    "energy": fr.energies.get("total"),
                }
                for fr in traj.frames
            ],
        }

    script = """
    const mSn2 = XMP.computeTrajectoryMetricsJS(INP.sn2);
    const mCu = XMP.computeTrajectoryMetricsJS(INP.cu);
    process.stdout.write(JSON.stringify({ sn2: mSn2, cu: mCu }));
    """
    res = _run_node_plots(
        tmp_path,
        script,
        {"sn2": _pack_traj(sn2), "cu": _pack_traj(cu_md)},
    )

    assert np.allclose(res["sn2"]["rmsdA"], sn2.rmsd(), atol=1e-9)
    assert np.allclose(
        res["sn2"]["deltaEnergyEv"],
        sn2.energy_profile(relative=True),
        atol=1e-9,
    )
    assert res["sn2"]["hasEnergy"] is True
    assert max(res["sn2"]["trackedDistanceA"]) - min(
        res["sn2"]["trackedDistanceA"]
    ) > 1.0
    assert np.allclose(res["cu"]["rmsdA"], cu_md.rmsd(), atol=1e-9)


def test_parse_2d_scientific_files_parity(tmp_path: pathlib.Path) -> None:
    """JS parse2DFileJS parses QE, VASP, LOBSTER, Phonopy, XVG, CSV, TSV."""
    qe_bands_txt = (_SAMPLES_DIR / "si_qe_bands.dat").read_text(
        encoding="utf-8"
    )
    qe_dos_txt = (_SAMPLES_DIR / "si_qe_dos.dat").read_text(encoding="utf-8")
    cohp_txt = (_SAMPLES_DIR / "si_cohp.lobster").read_text(encoding="utf-8")
    phonon_txt = (_SAMPLES_DIR / "si_phonon_bands.yaml").read_text(
        encoding="utf-8"
    )
    xvg_txt = (_SAMPLES_DIR / "water_rdf.xvg").read_text(encoding="utf-8")

    doscar_txt = "\n".join(
        [
            "  2   2   0   0",
            "  0.200E+02  0.543E-09  0.543E-09  0.543E-09  0.500E-15",
            "  300.0",
            "  CAR",
            " Diamond Si",
            "     10.000    -10.000      5      5.4200      1.0000",
            "   -4.000   0.5200   0.2000",
            "   -1.000   1.8400   2.1000",
            "    5.420   0.0000   8.0000",
            "    6.600   0.4500   8.2000",
            "    8.000   1.6200   9.9000",
        ]
    )
    eigenval_txt = "\n".join(
        [
            "    2    2    1    1",
            "  0.200E+02  0.543E-09  0.543E-09  0.543E-09  0.500E-15",
            "  1.0000000E-04",
            "  CAR",
            " Diamond Si",
            "       8       3       4",
            "",
            "  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.5000000E+00",
            "    1       -5.800000   1.000000",
            "    2        6.250000   1.000000",
            "    3        9.650000   0.000000",
            "    4       10.200000   0.000000",
            "",
            "  0.2500000E+00  0.0000000E+00  0.2500000E+00  0.2500000E+00",
            "    1       -7.100000   1.000000",
            "    2        5.900000   1.000000",
            "    3        8.100000   0.000000",
            "    4       10.000000   0.000000",
            "",
            "  0.5000000E+00  0.0000000E+00  0.5000000E+00  0.2500000E+00",
            "    1       -9.160000   1.000000",
            "    2        5.350000   1.000000",
            "    3        7.390000   0.000000",
            "    4        9.880000   0.000000",
        ]
    )
    csv_txt = (
        "Reference (eV),Predicted (eV),Uncertainty_sigma\n"
        "-2.50,-2.46,0.05\n"
        "-1.20,-1.24,0.06\n"
        "0.10,0.13,0.04\n"
    )
    tsv_txt = (
        "Volume (A^3)\tEnergy (eV)\n"
        "10.8\t-3.68\n"
        "11.4\t-3.71\n"
        "11.8\t-3.72\n"
        "12.4\t-3.70\n"
    )

    script = """
    process.stdout.write(JSON.stringify({
      qe_bands: XMP.parse2DFileJS(INP.qe_bands, 'bands.dat'),
      qe_dos: XMP.parse2DFileJS(INP.qe_dos, 'dos.dat'),
      cohp: XMP.parse2DFileJS(INP.cohp, 'COHPCAR.lobster'),
      phonons: XMP.parse2DFileJS(INP.phonons, 'band.yaml'),
      xvg: XMP.parse2DFileJS(INP.xvg, 'water_rdf.xvg'),
      doscar: XMP.parse2DFileJS(INP.doscar, 'DOSCAR'),
      eigenval: XMP.parse2DFileJS(INP.eigenval, 'EIGENVAL'),
      csv: XMP.parse2DFileJS(INP.csv, 'parity.csv'),
      tsv: XMP.parse2DFileJS(INP.tsv, 'cu_eos.tsv'),
    }));
    """
    res = _run_node_plots(
        tmp_path,
        script,
        {
            "qe_bands": qe_bands_txt,
            "qe_dos": qe_dos_txt,
            "cohp": cohp_txt,
            "phonons": phonon_txt,
            "xvg": xvg_txt,
            "doscar": doscar_txt,
            "eigenval": eigenval_txt,
            "csv": csv_txt,
            "tsv": tsv_txt,
        },
    )

    py_bands = xm.load(_SAMPLES_DIR / "si_qe_bands.dat")
    assert isinstance(py_bands, xm.BandStructure)
    assert np.allclose(
        res["qe_bands"]["data"]["k_distances"], py_bands.k_distances, atol=1e-9
    )
    assert np.allclose(
        res["qe_bands"]["data"]["eigenvalues"], py_bands.eigenvalues, atol=1e-9
    )

    py_dos = xm.load(_SAMPLES_DIR / "si_qe_dos.dat")
    assert isinstance(py_dos, xm.DensityOfStates)
    assert res["qe_dos"]["data"]["fermi_energy"] == pytest.approx(
        py_dos.fermi_energy
    )

    py_cohp = xm.read_cohpcar(_SAMPLES_DIR / "si_cohp.lobster")
    assert np.allclose(
        res["cohp"]["data"]["energies"], py_cohp.energies, atol=1e-9
    )

    py_ph = xm.read_phonopy_bands(_SAMPLES_DIR / "si_phonon_bands.yaml")
    assert np.allclose(
        res["phonons"]["data"]["frequencies"], py_ph.frequencies, atol=1e-9
    )

    assert res["xvg"]["kind"] == "rdf"
    assert res["doscar"]["data"]["fermi_energy"] == pytest.approx(5.42)
    assert res["eigenval"]["data"]["fermi_energy"] == pytest.approx(6.25)
    assert res["csv"]["kind"] == "parity"
    assert len(res["csv"]["data"]["y_std"]) == 3
    assert res["tsv"]["kind"] == "eos"
    assert res["tsv"]["data"]["fit"]["v0"] > 10.0


def test_six_pillar_svg_validity_and_canvas_across_10_families_and_9_presets(
    tmp_path: pathlib.Path,
) -> None:
    """JS exportPlot2DSVGJS & renderPlot2DCanvasJS obey Six Pillars."""
    script = """
    const catalog = XMP.getCurated2DDatasetsJS();
    const extraIds = [
      'cohp', 'tafel', 'battery', 'dqdv',
      'hull_2d', 'volcano', 'defect_formation',
    ];
    const allItems = [
      ...catalog,
      ...extraIds.map((id) => XMP.getCurated2DDatasetJS(id)),
    ];
    const svgs = [];
    for (const ds of allItems) {
      svgs.push({
        id: ds.id,
        kind: ds.kind,
        preset: 'classic',
        svgSketch: XMP.exportPlot2DSVGJS(ds, {
          preset: 'classic',
          precise: false,
        }),
        svgPrecise: XMP.exportPlot2DSVGJS(ds, {
          preset: 'classic',
          precise: true,
        }),
      });
    }
    const presetSvgs = INP.presets.map((pr) => ({
      preset: pr,
      svg: XMP.exportPlot2DSVGJS(catalog[3], { preset: pr }),
    }));

    // Mock Canvas 2D context & sparkline interactive frame hit-testing
    const ops = [];
    const mockCtx = {
      canvas: { width: 640, height: 400 },
      save() {},
      restore() {},
      beginPath() {},
      closePath() {},
      clip() {},
      moveTo(x, y) { ops.push(['M', x, y]); },
      lineTo(x, y) { ops.push(['L', x, y]); },
      quadraticCurveTo() {},
      arc() { ops.push(['A']); },
      rect() {},
      fillRect() { ops.push(['FR']); },
      fill() { ops.push(['F']); },
      stroke() { ops.push(['S']); },
      fillText(t) { ops.push(['T', String(t)]); },
      setLineDash() {},
      translate() {},
      rotate() {},
    };
    const nebLayout = XMP.renderPlot2DCanvasJS(mockCtx, catalog[8], {
      preset: 'dark_chalk',
    });
    const tsPx = nebLayout.dataToPx(0.5, 0.8515, 0);
    const seekIdx = nebLayout.nearestFrameAtPx(tsPx[0], tsPx[1]);

    process.stdout.write(JSON.stringify({
      familyCount: catalog.length,
      svgs,
      presetSvgs,
      canvasOpsCount: ops.length,
      ariaSummary: nebLayout.ariaSummary,
      seekIdx,
    }));
    """
    res = _run_node_plots(
        tmp_path,
        script,
        {"presets": list(ALL_9_PRESETS)},
    )

    assert res["familyCount"] == 10
    assert res["canvasOpsCount"] > 40
    assert "TS" in res["ariaSummary"]
    assert res["seekIdx"] == 4

    for entry in res["svgs"]:
        root_s = ET.fromstring(entry["svgSketch"])  # noqa: S314
        root_p = ET.fromstring(entry["svgPrecise"])  # noqa: S314
        assert root_s.tag.endswith("svg")
        assert root_p.attrib["data-precise"] == "true"
        assert "@font-face" in entry["svgSketch"]
        assert "Patrick Hand" in entry["svgSketch"]

        # Pillar 4: sketch vs precise curves differ while frames stay straight
        if entry["svgSketch"].find('class="xm-tier-primary"') >= 0:
            assert entry["svgSketch"] != entry["svgPrecise"]

        # Pillar 5: spectral sticks/error bars render BEFORE primary curves
        idx_stick = entry["svgSketch"].find('class="xm-tier-stick"')
        idx_prim = entry["svgSketch"].find('class="xm-tier-primary"')
        if idx_stick >= 0 and idx_prim >= 0:
            assert idx_stick < idx_prim

        # Pillar 2: ALL text annotations use preset.ink_color (#111111)
        for txt_el in root_s.iter():
            if txt_el.tag.endswith("text"):
                assert txt_el.attrib.get("fill", "").upper() == "#111111"

        # Pillar 4: IR, NMR, and XPS invert the horizontal x-axis
        if entry["kind"] in ("nmr", "xps") or entry["id"] == "spectrum_ir":
            tick_els = [
                el
                for el in root_s.iter()
                if el.tag.endswith("text")
                and el.attrib.get("class") == "xm-tick-label"
                and el.attrib.get("text-anchor") == "middle"
            ]
            assert len(tick_els) >= 2
            v0 = float(tick_els[0].text or "0")
            v1 = float(tick_els[-1].text or "0")
            x0 = float(tick_els[0].attrib["x"])
            x1 = float(tick_els[-1].attrib["x"])
            assert (v1 - v0) * (x1 - x0) < 0.0

    # Verify all 9 light/dark presets obey Pillar 1 & Pillar 2 WCAG ink text
    for p_item in res["presetSvgs"]:
        pr_name = p_item["preset"]
        pr_obj = theme.get_preset(pr_name)
        sw_py = theme.stroke_weights(pr_obj)
        svg_root = ET.fromstring(p_item["svg"])  # noqa: S314
        for el in svg_root.iter():
            if el.tag.endswith("text"):
                fill_hex = el.attrib.get("fill", "")
                assert fill_hex.upper() == pr_obj.ink_color.upper()
                assert (
                    theme.wcag_contrast_ratio(fill_hex, pr_obj.axes_facecolor)
                    >= 7.0
                )
            tier = el.attrib.get("data-tier")
            if tier in ("frame", "primary", "overlay", "leader", "guide"):
                lw = float(el.attrib["stroke-width"])
                assert lw == pytest.approx(getattr(sw_py, tier), abs=1e-2)


def test_project_v1_schema_and_80_col_python_codegen_execution(
    tmp_path: pathlib.Path,
) -> None:
    """JS buildProjectObjectJS & plot2DToPythonSnippetJS emit <=80-col."""
    nacl = xm.load_sample("nacl.cif")
    assert isinstance(nacl, xm.AtomsData)

    script = """
    const catalog = XMP.getCurated2DDatasetsJS();
    const extraIds = [
      'cohp', 'tafel', 'battery', 'dqdv',
      'hull_2d', 'volcano', 'defect_formation',
    ];
    const allItems = [
      ...catalog,
      ...extraIds.map((id) => XMP.getCurated2DDatasetJS(id)),
    ];
    const snippets = allItems.map((ds) => ({
      id: ds.id,
      code: XMP.plot2DToPythonSnippetJS(ds, {
        preset: 'classic',
        precise: ds.id === 'xrd_live',
      }),
    }));

    const proj = XMP.buildProjectObjectJS({
      metadata: {
        title: 'Milestone 5 Reproducible Multi-Workspace Project',
        description: 'NaCl crystal + powder XRD + Cu EOS + SN2 barrier',
      },
      theme: { preset: 'dark_chalk', precise_mode: true },
      structures: { nacl_main: INP.nacl },
      datasets: {
        xrd_1: catalog[0],
        eos_1: catalog[7],
        neb_1: {
          kind: 'neb',
          name: 'SN2 Barrier',
          data: { energies: [0.0, 0.35, 0.85, 0.25, -0.22], unit: 'eV' },
        },
        traj_1: {
          kind: 'trajectory',
          name: 'MD Energy',
          data: {
            frameIndex: [0, 1, 2, 3],
            deltaEnergyEv: [0.0, 0.1, 0.04, 0.02],
          },
        },
      },
      scenes: [
        {
          scene_id: 'sc_cryst',
          kind: 'structure_3d',
          title: 'NaCl Unit Cell',
          source_id: 'nacl_main',
          plot_type: 'plot_crystal',
          params: {},
        },
        {
          scene_id: 'sc_xrd',
          kind: 'plot_2d',
          title: 'NaCl Powder XRD',
          source_id: 'xrd_1',
          plot_type: 'plot_xrd',
          params: {},
        },
        {
          scene_id: 'sc_eos',
          kind: 'plot_2d',
          title: 'Cu Birch-Murnaghan EOS',
          source_id: 'eos_1',
          plot_type: 'plot_eos',
          params: {},
        },
        {
          scene_id: 'sc_neb',
          kind: 'plot_2d',
          title: 'SN2 NEB Profile',
          source_id: 'neb_1',
          plot_type: 'plot_neb',
          params: {},
        },
        {
          scene_id: 'sc_traj',
          kind: 'plot_2d',
          title: 'MD Sparkline',
          source_id: 'traj_1',
          plot_type: 'plot_md_timeseries',
          params: {},
        },
      ],
      composition: {
        template: 'single',
        characters: [
          {
            character: 'megan',
            pose: 'point',
            xy: [0.18, 0.14],
            speech: 'Clean (200) Bragg peak!',
          },
        ],
      },
      raster_imports: [
        {
          asset_id: 'sem_ref',
          name: 'micrograph.png',
          mime_type: 'image/png',
          width_px: 512,
          height_px: 512,
          data_uri_or_path: 'micrograph.png',
        },
      ],
      gui_only_transforms: [
        {
          target_id: 'sc_xrd',
          operation: 'css_pan_zoom',
          reason: 'Interactive browser canvas viewport pan offset',
          params: { dx_px: 12 },
        },
      ],
    });
    const roundTrip = XMP.parseProjectObjectJS(JSON.stringify(proj));
    const projCode = XMP.projectToPythonJS(roundTrip);

    let rejectedV2 = false;
    try {
      XMP.parseProjectObjectJS({ schema_version: '2.0' });
    } catch (err) {
      rejectedV2 = String(err.message).includes('ParseError');
    }

    process.stdout.write(JSON.stringify({
      snippets,
      roundTrip,
      projCode,
      rejectedV2,
    }));
    """
    res = _run_node_plots(
        tmp_path,
        script,
        {"nacl": _serialize_atoms_for_js(nacl)},
    )

    assert res["rejectedV2"] is True
    rt = res["roundTrip"]
    assert set(rt.keys()) == {
        "schema_version",
        "metadata",
        "theme",
        "structures",
        "datasets",
        "scenes",
        "raster_imports",
        "composition",
        "gui_only_transforms",
    }
    assert rt["schema_version"] == "1.0"
    assert rt["raster_imports"][0]["locked_aspect"] is True

    # Verify <= 80-col PEP-8 compliance and Python execution for every snippet
    for item in res["snippets"]:
        code = item["code"]
        for line in code.splitlines():
            assert len(line) <= 80, f"{item['id']} line > 80 cols: {line!r}"
        ast.parse(code)
        ns: dict[str, Any] = {}
        exec(code, ns)  # noqa: S102
        plt.close("all")

    proj_code = res["projCode"]
    assert "NOTE [GUI-ONLY OPERATION]" in proj_code
    assert "NOTE [GUI-ONLY RASTER IMPORT]" in proj_code
    for line in proj_code.splitlines():
        assert len(line) <= 80, f"project code line > 80 cols: {line!r}"
    ast.parse(proj_code)
    proj_ns: dict[str, Any] = {}
    exec(proj_code, proj_ns)  # noqa: S102
    assert isinstance(proj_ns["atoms_1"], xm.AtomsData)
    plt.close("all")
