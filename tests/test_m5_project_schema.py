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
"""Tests .xkcdmc.json v1.0 StudioProject schema, I/O, and Python codegen."""

from __future__ import annotations

import ast
import pathlib
import shutil
import subprocess
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import xkcd_matchem as xm
from xkcd_matchem.io import project as proj_mod


def _find_ruff_binary() -> str | None:
    """Locates ruff binary in PATH or workspace virtualenv."""
    found = shutil.which("ruff")
    if found is not None:
        return found
    venv_ruff = pathlib.Path(
        "/Users/zielle/Desktop/xkcd-matchem/.venv/bin/ruff"
    )
    if venv_ruff.is_file():
        return str(venv_ruff)
    return None


def _verify_pep8_ruff_and_exec(
    code: str,
    tmp_path: pathlib.Path,
    name: str = "generated_project.py",
) -> dict[str, Any]:
    """Verifies <=80-col lines, AST syntax, ruff E/W/F=0, and executes code."""
    lines = code.splitlines()
    assert lines, "Generated project script is empty"
    for idx, line in enumerate(lines, start=1):
        assert len(line) <= 80, (
            f"Line {idx} exceeds 80 cols ({len(line)}): {line!r}"
        )
    ast.parse(code)

    script_file = tmp_path / name
    script_file.write_text(code, encoding="utf-8")
    ruff_bin = _find_ruff_binary()
    assert ruff_bin is not None, "ruff binary required for E,W,F verification"
    proc = subprocess.run(  # noqa: S603
        [
            ruff_bin,
            "check",
            "--select",
            "E,W,F",
            "--line-length",
            "80",
            "--no-cache",
            str(script_file),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"ruff E,W,F failed on generated script:\n{proc.stdout}\n{proc.stderr}"
        f"\n--- CODE ---\n{code}"
    )

    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102  # pylint: disable=exec-used
    return ns


def _assert_atoms_parity(
    actual: xm.AtomsData,
    expected: xm.AtomsData,
    tol: float = 1e-12,
) -> None:
    """Asserts <1e-12 A coordinate, cell, symbol, PBC, and site_id parity."""
    assert actual.symbols == expected.symbols
    assert actual.pbc == expected.pbc
    assert actual.site_ids is not None
    assert expected.site_ids is not None
    assert np.array_equal(actual.site_ids, expected.site_ids)
    if len(expected) > 0:
        pos_err = float(np.max(np.abs(actual.positions - expected.positions)))
        assert pos_err < tol, f"Position drift {pos_err:.3e} A >= {tol:.1e} A"
    if expected.cell is not None:
        assert actual.cell is not None
        cell_err = float(np.max(np.abs(actual.cell - expected.cell)))
        assert cell_err < tol, f"Cell drift {cell_err:.3e} A >= {tol:.1e} A"
    else:
        assert actual.cell is None


def test_project_schema_v1_round_trip_and_coercion(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies .xkcdmc.json v1.0 keys, disk I/O, and raw dict coercion."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    sess = xm.StructureSession(si)
    sess.make_supercell([2, 1, 1])
    sess.create_vacancy(0)
    sess.center_in_cell()
    sess.undo()  # Leave 1 operation on redo_stack to test redo preservation!

    water = xm.AtomsData(
        symbols=["O", "H", "H"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
        ),
    )

    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(
            title="Silicon Defect Study",
            description="Round-trip schema verification",
            commercial_safe=True,
            provenance={"author": "Studio M5"},
        ),
        theme=proj_mod.ProjectTheme(
            preset="blueprint",
            font_family="Patrick Hand",
            precise_mode=True,
            palette="okabe_ito",
            element_palette="jmol",
            background="grid",
        ),
        # Pass raw AtomsData dict and {"atoms": ..., "operations": ...} directly
        structures={
            "raw_water": xm.atoms_to_dict(water),
            "wrapped_water": {
                "atoms": xm.atoms_to_dict(water),
                "operations": [
                    {
                        "op": "substitute_sites",
                        "params": {
                            "targets": [0],
                            "new_symbol": "S",
                            "by_index": False,
                        },
                    }
                ],
            },
        },
    )
    proj.add_structure_session("si_def", sess)
    proj.add_dataset(
        "si_xrd",
        "xrd",
        xm.compute_xrd(sess.current_atoms, two_theta_range=(20.0, 60.0)),
        name="Defective Si XRD",
        units={"x": "deg", "y": "%"},
        provenance="compute_xrd",
    )
    scene_node = proj.add_scene(
        "scene_xrd",
        kind="plot_2d",
        title="Si Vacancy XRD",
        source_id="si_xrd",
        plot_type="xrd",
        params={"two_theta_range": [20.0, 60.0], "label_peaks": 3},
    )
    assert scene_node.preserve_physical_scale is True
    # Replacing existing scene_id updates in place without duplicating
    proj.add_scene(
        proj_mod.ProjectScene(
            scene_id="scene_xrd",
            kind="plot_2d",
            title="Si Vacancy XRD Updated",
            source_id="si_xrd",
            plot_type="xrd",
        )
    )
    assert len(proj.scenes) == 1
    assert proj.scenes[0].title == "Si Vacancy XRD Updated"

    raw_dict = proj.to_dict()
    assert tuple(raw_dict.keys()) == (
        "schema_version",
        "metadata",
        "theme",
        "structures",
        "datasets",
        "scenes",
        "raster_imports",
        "composition",
        "gui_only_transforms",
    )
    assert raw_dict["schema_version"] == "1.0"
    assert raw_dict["metadata"]["xkcd_matchem_version"] == "0.1.0"

    out_file = tmp_path / "nested" / "study.xkcdmc.json"
    saved_path = proj_mod.save_project(proj, out_file)
    assert saved_path == out_file
    assert out_file.is_file()

    reloaded = proj_mod.load_project(out_file)
    assert reloaded.to_dict() == raw_dict
    assert proj_mod.load_project(proj.to_json(indent=2)).to_dict() == raw_dict
    assert proj_mod.load_project(raw_dict).to_dict() == raw_dict

    restored_si = reloaded.get_structure_session("si_def")
    assert len(restored_si.history) == 2
    assert len(restored_si.redo_stack) == 1
    _assert_atoms_parity(restored_si.current_atoms, sess.current_atoms)

    restored_h2s = reloaded.get_structure_session("wrapped_water")
    assert restored_h2s.current_atoms.symbols == ["S", "H", "H"]
    _assert_atoms_parity(
        reloaded.get_structure_session("raw_water").current_atoms, water
    )


def test_schema_version_validation_and_file_size_guard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests semver >=2.0 rejection, 1.x forward compat, and _limits guard."""
    # Forward-compatible minor version 1.2 with future dataset kind succeeds
    fwd = proj_mod.StudioProject.from_dict(
        {
            "schema_version": "1.2",
            "datasets": {
                "nyquist": {
                    "kind": "eis_future",
                    "name": "EIS",
                    "units": {"z_re": "Ohm"},
                    "provenance": "potentiostat",
                    "data": {"z_re": [1.0, 2.0], "z_im": [0.1, 0.4]},
                }
            },
        }
    )
    assert fwd.schema_version == "1.2"
    assert fwd.datasets["nyquist"]["kind"] == "eis_future"

    # Unsupported major versions >= 2.0, < 1.0, or malformed raise ParseError
    for bad_ver in ("2.0", "2.1", "3.0.0", "0.9", "0.0", "", "v1.0", None, 1):
        with pytest.raises(xm.ParseError):
            proj_mod.StudioProject.from_dict({"schema_version": bad_ver})

    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject.from_dict({})
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject.from_json("{malformed")
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject.from_json("[1, 2, 3]")
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject().add_dataset("bad_k", "unknown_v1_kind", {})
    with pytest.raises(xm.ParseError):
        proj_mod.ProjectScene(scene_id="s1", kind="not_a_scene_kind")
    with pytest.raises(xm.ParseError):
        proj_mod.RasterImportAsset(
            asset_id="img1", width_px=100, height_px=80, locked_aspect=False
        )
    with pytest.raises(xm.ParseError):
        proj_mod.RasterImportAsset(asset_id="img2", width_px=-5, height_px=80)
    with pytest.raises(xm.StructureError):
        proj_mod.StudioProject().get_structure_session("missing")
    with pytest.raises(FileNotFoundError):
        proj_mod.load_project(tmp_path / "nonexistent.xkcdmc.json")

    # Enforce _limits.check_file_size via XM_MAX_FILE_BYTES
    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="Oversized Guard Test")
    )
    p_file = proj_mod.save_project(proj, tmp_path / "guard.xkcdmc.json")
    monkeypatch.setenv("XM_MAX_FILE_BYTES", "64")
    with pytest.raises(xm.ParseError, match="XM_MAX_FILE_BYTES"):
        proj_mod.load_project(p_file)
    with pytest.raises(xm.ParseError, match="XM_MAX_FILE_BYTES"):
        proj_mod.StudioProject.from_json(proj.to_json())


def test_all_25_structure_session_ops_project_round_trip_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Preserves all 25 StructureSession ops to <1e-12 A via .xkcdmc.json."""
    # Session A (crystal: symmetry, supercell, doping, defects, strain, cell)
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    sess_a = xm.StructureSession(si)
    sess_a.standardize_cell(to_primitive=False)
    sess_a.find_primitive_cell(symprec=1e-3)
    sess_a.make_supercell([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    sess_a.dope_sublattice("Si", "Ge", 0.25, seed=5)
    sess_a.substitute_sites([1], "C")
    sess_a.create_vacancy(0)
    sess_a.create_antisite(2, "Sn")
    sess_a.create_interstitial("Li", position="voronoi", rank=0)
    sess_a.create_defect_complex(
        [{"kind": "antisite", "site_id": 3, "symbol": "C"}]
    )
    assert sess_a.current_atoms.cell is not None
    sess_a.set_cell(sess_a.current_atoms.cell * 1.01, scale_atoms=True)
    sess_a.apply_strain(
        [0.01, -0.005, 0.015, 0.0, 0.0, 0.0], mode="engineering"
    )
    sess_a.transform_sites(
        site_ids=[2],
        translation=[0.03, -0.02, 0.01],
        rotation_deg=5.0,
        axis=[0.0, 0.0, 1.0],
        pivot="com",
    )
    sess_a.niggli_reduce()
    sess_a.wrap_positions()
    sess_a.center_in_cell(axes=(0, 1, 2))

    # Session B (molecule + long metadata string: add, set_pos, set_sd, remove)
    mol = xm.AtomsData(
        symbols=["O", "H", "H"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
        ),
        bonds=[xm.Bond(0, 1, 1.0), xm.Bond(0, 2, 1.0)],
        metadata={"long_provenance_note": "X" * 115},
    )
    sess_b = xm.StructureSession(mol)
    sess_b.add_atom("F", [0.0, 0.0, 1.80], charge=-0.25, label="F1")
    sess_b.set_positions([[0.0, 0.05, 1.84]], site_ids=[3])
    sess_b.set_selective_dynamics([True, True, False], site_ids=[3])
    sess_b.remove_sites(1)

    # Session C (disordered crystal -> realize_disordered_supercell)
    dis = xm.AtomsData.from_cell_parameters(
        symbols=["Fe", "O"],
        frac_positions=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        a=4.2,
        b=4.2,
        c=4.2,
        metadata={"site_species": [{"Fe": 0.5, "Mn": 0.5}, {"O": 1.0}]},
    )
    sess_c = xm.StructureSession(dis)
    sess_c.realize_disordered_supercell((2, 2, 1), seed=11)

    # Session D (slab + coherent interface) & E (stacking fault) & F (twin+disl)
    nacl = xm.load("nacl.cif")
    assert isinstance(nacl, xm.AtomsData)
    top_slab = xm.build_slab(nacl, (1, 0, 0), layers=2, vacuum=8.0)
    sess_d = xm.StructureSession(nacl)
    sess_d.build_slab((1, 0, 0), layers=2, vacuum=8.0)
    sess_d.build_coherent_interface(top_slab, interface_gap=2.3, vacuum=10.0)

    sess_e = xm.StructureSession(nacl)
    sess_e.create_stacking_fault((1, 1, 1), (0.2, 0.2), layers=4)

    sess_f = xm.StructureSession(nacl)
    sess_f.build_mirror_twin_boundary((1, 1, 1), layers_per_grain=3)
    sess_f.apply_dislocation_field([0.0, 0.0, 1.1], kind="screw")

    all_sessions = {
        "si_ops": sess_a,
        "mol_ops": sess_b,
        "dis_ops": sess_c,
        "iface_ops": sess_d,
        "sf_ops": sess_e,
        "twin_disl_ops": sess_f,
    }
    covered_ops = {
        op.op for s in all_sessions.values() for op in s.history
    }
    assert len(covered_ops) == 25, f"Expected all 25 ops, got {covered_ops}"

    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="25-Op Parity Suite")
    )
    for key, s_obj in all_sessions.items():
        proj.add_structure_session(key, s_obj)

    saved = proj_mod.save_project(proj, tmp_path / "ops25.xkcdmc.json")
    reloaded = proj_mod.load_project(saved)

    code = proj_mod.project_to_python(reloaded)
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "ops25_gen.py")
        for key, orig_sess in all_sessions.items():
            json_atoms = reloaded.get_structure_session(key).current_atoms
            code_atoms = ns["structures"][key]
            _assert_atoms_parity(json_atoms, orig_sess.current_atoms, tol=1e-12)
            _assert_atoms_parity(code_atoms, orig_sess.current_atoms, tol=1e-12)
    finally:
        plt.close("all")


def test_gui_only_and_raster_reproducibility_warnings_and_fonts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies ProjectReproducibilityWarning, NOTE comments, and font guard."""
    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(
            title="Provenance Audit Project",
            commercial_safe=False,
        ),
        theme=proj_mod.ProjectTheme(
            preset="dark_chalk",
            font_family="xkcd Script",
            precise_mode=True,
        ),
    )
    proj.add_raster_import(
        proj_mod.RasterImportAsset(
            asset_id="tem_fig",
            name="hrtem_micrograph.png",
            mime_type="image/png",
            width_px=1200,
            height_px=900,
            locked_aspect=True,
            data_uri_or_path="hrtem_micrograph.png",
        )
    )
    proj.add_gui_only_transform(
        proj_mod.GuiOnlyTransform(
            target_id="panel_a",
            operation="css_freehand_crop",
            reason="Manual browser CSS clip-path has no Matplotlib equivalent",
            params={"inset_px": [10, 20, 10, 20]},
        )
    )

    with pytest.warns(
        proj_mod.ProjectReproducibilityWarning
    ) as recorded_warns:
        code_warn = proj_mod.project_to_python(proj, emit_warnings=True)

    msgs = [str(w.message) for w in recorded_warns]
    assert len(msgs) == 2
    assert any("css_freehand_crop" in m and "panel_a" in m for m in msgs)
    assert any("tem_fig" in m and "hrtem_micrograph.png" in m for m in msgs)
    assert code_warn.count("# NOTE [GUI-ONLY OPERATION]:") == 2

    # When emit_warnings=False, comments remain in code but zero warnings fire
    with warnings.catch_warnings(record=True) as silent_caught:
        warnings.simplefilter("always")
        code_silent = proj_mod.project_to_python(proj, emit_warnings=False)
    repro_warns = [
        w
        for w in silent_caught
        if issubclass(w.category, proj_mod.ProjectReproducibilityWarning)
    ]
    assert not repro_warns
    assert code_silent == code_warn

    # Execute generated code under XM_COMMERCIAL_SAFE=1 to prove font fallback!
    monkeypatch.setenv("XM_COMMERCIAL_SAFE", "1")
    try:
        ns = _verify_pep8_ruff_and_exec(code_warn, tmp_path, "diag_gen.py")
        assert ns["_active_font"] == "Patrick Hand"
    finally:
        plt.close("all")

    # And when metadata.commercial_safe=True, xkcd Script is clamped directly
    proj_safe = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(commercial_safe=True),
        theme=proj_mod.ProjectTheme(font_family="xkcd Script"),
    )
    safe_code = proj_safe.to_python_code(emit_warnings=False)
    assert "font='Patrick Hand'" in safe_code
    _verify_pep8_ruff_and_exec(safe_code, tmp_path, "safe_font_gen.py")


def test_project_codegen_exec_and_ruff_across_all_scientific_scenes(
    tmp_path: pathlib.Path,
) -> None:
    """Executes project_to_python() across 3D + 10+ 2D families + characters."""
    si = xm.load("si_diamond.cif")
    aspirin = xm.load("aspirin.xyz")
    assert isinstance(si, xm.AtomsData)
    assert isinstance(aspirin, xm.AtomsData)

    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(
            title="Multi-Workspace Scientific Showcase",
            commercial_safe=True,
        ),
        theme=proj_mod.ProjectTheme(
            preset="classic",
            font_family="Patrick Hand",
            precise_mode=False,
        ),
    )
    proj.add_structure_session("si_cryst", xm.StructureSession(si))
    proj.add_structure_session("aspirin_mol", xm.StructureSession(aspirin))

    # 1. Spectrum (IR broadened from peaks)
    proj.add_dataset(
        "ir_spec",
        "spectrum",
        {
            "modality": "ir",
            "x_min": 800.0,
            "x_max": 3400.0,
            "n_points": 240,
            "fwhm": 28.0,
            "peaks": [
                {"position": 1750.0, "intensity": 95.0, "label": "C=O"},
                {"position": 1605.0, "intensity": 52.0, "label": "Ar C=C"},
                {"position": 2980.0, "intensity": 44.0, "label": "O-H"},
            ],
        },
    )

    # 2. 1H NMR (Ethanol quartet / triplet / singlet)
    proj.add_dataset(
        "ethanol_nmr",
        "nmr",
        {
            "spectrometer_mhz": 400.0,
            "ppm_range": [0.0, 4.5],
            "resonances": [
                {
                    "shift": 3.69,
                    "integral": 2.0,
                    "multiplicity": "q",
                    "j_hz": 7.0,
                    "label": "CH2",
                },
                {
                    "shift": 2.61,
                    "integral": 1.0,
                    "multiplicity": "s",
                    "j_hz": 0.0,
                    "label": "OH",
                },
                {
                    "shift": 1.25,
                    "integral": 3.0,
                    "multiplicity": "t",
                    "j_hz": 7.0,
                    "label": "CH3",
                },
            ],
        },
    )

    # 3. XPS C 1s with Shirley background
    be_grid = np.linspace(282.0, 291.0, 90)
    c1s_raw = (
        120.0
        + 40.0 * (be_grid - 282.0) / 9.0
        + 680.0 * np.exp(-0.5 * ((be_grid - 284.8) / 0.55) ** 2)
        + 240.0 * np.exp(-0.5 * ((be_grid - 286.4) / 0.60) ** 2)
    )
    proj.add_dataset(
        "c1s_xps",
        "xps",
        {
            "binding_energy": be_grid,
            "intensity": c1s_raw,
            "background": "shirley",
            "components": [
                {
                    "center": 284.8,
                    "amplitude": 680.0,
                    "fwhm": 1.2,
                    "label": "C-C",
                },
                {
                    "center": 286.4,
                    "amplitude": 240.0,
                    "fwhm": 1.3,
                    "label": "C-O",
                },
            ],
        },
    )

    # 4. Birch-Murnaghan EOS
    v_eos = np.linspace(36.0, 45.0, 7)
    e_eos = -10.8 + 0.032 * (v_eos - 40.2) ** 2
    proj.add_dataset("si_eos", "eos", {"volumes": v_eos, "energies": e_eos})

    # 5. Synchronized Electronic Bands & DOS
    k_d = np.linspace(0.0, 2.0, 25)
    eigs = np.column_stack(
        [-1.8 - 0.7 * np.cos(np.pi * k_d), 1.2 + 0.8 * np.cos(np.pi * k_d)]
    )
    bs_obj = xm.BandStructure(
        k_distances=k_d,
        eigenvalues=eigs,
        fermi_energy=0.0,
        k_labels=["G", "X", "L"],
        k_ticks=[0.0, 1.0, 2.0],
    )
    e_dos = np.linspace(-4.0, 4.0, 60)
    tdos = np.where(np.abs(e_dos) > 0.6, np.sqrt(np.abs(e_dos)), 0.0)
    dos_obj = xm.DensityOfStates(
        energies=e_dos, total_dos=tdos, fermi_energy=0.0
    )
    proj.add_dataset("si_bands_dos", "bands_dos", (bs_obj, dos_obj))

    # 6. Cyclic Voltammetry (CV)
    th = np.linspace(0.0, 2.0 * np.pi, 60)
    pot_cv = 0.25 + 0.35 * np.sin(th)
    cur_cv = 1.8 * np.sin(th + 0.5) * np.exp(-4.0 * (pot_cv - 0.25) ** 2)
    proj.add_dataset("fc_cv", "cv", {"potential": pot_cv, "current": cur_cv})

    # 7. Reaction Profile + Trajectory + Parity
    proj.add_dataset(
        "sn2_rxn",
        "reaction_profile",
        {
            "energies": [0.0, 0.78, -0.42],
            "labels": ["Reactants", "TS", "Products"],
            "unit": "eV",
        },
    )
    f0 = aspirin.copy()
    f1 = aspirin.copy()
    f1.positions = f1.positions + 0.04
    f2 = aspirin.copy()
    f2.positions = f2.positions + 0.08
    traj_obj = xm.Trajectory(
        frames=[f0, f1, f2],
        times=np.array([0.0, 0.5, 1.0]),
        energies=np.array([-100.0, -99.65, -99.92]),
    )
    proj.add_dataset("md_traj", "md_timeseries", traj_obj)
    proj.add_dataset(
        "mlip_parity",
        "parity",
        {
            "y_true": [-5.2, -4.8, -4.1, -3.5],
            "y_pred": [-5.18, -4.75, -4.14, -3.47],
            "unit": "eV/atom",
        },
    )

    # Register scientific scenes across all 4 scene kinds + characters!
    proj.add_scene(
        "s_cryst3d",
        kind="structure_3d",
        title="Si Diamond 3D",
        source_id="si_cryst",
        plot_type="crystal",
        params={"camera": {"azimuth": -55.0, "elevation": 22.0}},
    )
    proj.add_scene(
        "s_mol2d",
        kind="structure_2d",
        title="Aspirin 2D",
        source_id="aspirin_mol",
        plot_type="molecule",
    )
    proj.add_scene(
        "s_live_xrd",
        kind="plot_2d",
        title="Live Si Powder XRD",
        source_id="si_cryst",
        plot_type="xrd",
        params={"two_theta_range": [20.0, 80.0], "fwhm": 0.35},
    )
    proj.add_scene(
        "s_ir",
        kind="plot_2d",
        title="Aspirin IR",
        source_id="ir_spec",
        plot_type="spectrum",
    )
    proj.add_scene(
        "s_nmr",
        kind="plot_2d",
        title="Ethanol 1H NMR",
        source_id="ethanol_nmr",
        plot_type="nmr",
    )
    proj.add_scene(
        "s_xps",
        kind="plot_2d",
        title="C 1s XPS (Shirley)",
        source_id="c1s_xps",
        plot_type="xps",
    )
    proj.add_scene(
        "s_eos",
        kind="plot_2d",
        title="Si Birch-Murnaghan EOS",
        source_id="si_eos",
        plot_type="eos",
    )
    proj.add_scene(
        "s_bd",
        kind="plot_2d",
        title="Si Bands & DOS",
        source_id="si_bands_dos",
        plot_type="bands_dos",
        params={"ylim": [-3.5, 3.5]},
    )
    proj.add_scene(
        "s_cv",
        kind="plot_2d",
        title="Ferrocene CV",
        source_id="fc_cv",
        plot_type="cv",
    )
    proj.add_scene(
        "s_rxn",
        kind="plot_2d",
        title="SN2 Barrier",
        source_id="sn2_rxn",
        plot_type="reaction_profile",
    )
    proj.add_scene(
        "s_traj",
        kind="trajectory",
        title="Aspirin MD RMSD",
        source_id="md_traj",
        plot_type="md_timeseries",
        params={"quantity": "rmsd"},
    )
    proj.add_scene(
        "s_parity",
        kind="plot_2d",
        title="MLIP Parity",
        source_id="mlip_parity",
        plot_type="parity",
    )
    proj.add_scene(
        "s_char",
        kind="plot_2d",
        title="Presenter Character",
        plot_type="character",
        params={
            "character": "megan",
            "xy": [0.30, 0.12],
            "size": 0.48,
            "pose": "point",
            "prop": "pointer",
            "speech": "Bragg peaks match!",
            "bubble_kind": "line",
        },
    )
    proj.composition["characters"] = [
        {
            "target_scene_id": "s_rxn",
            "character": "ponytail",
            "xy": [0.84, 0.10],
            "size": 0.28,
            "pose": "think",
            "speech": "Low Ea!",
        }
    ]

    # Round-trip through .xkcdmc.json file first, then generate & exec Python!
    saved = proj_mod.save_project(proj, tmp_path / "showcase.xkcdmc.json")
    loaded = proj_mod.load_project(saved)
    code = proj_mod.project_to_python(loaded)
    assert "with xm.xkcd_style(" in code
    assert "xm.compute_xrd(" in code
    assert "xm.draw_stick_scientist(" in code

    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "showcase_gen.py")
        assert set(ns["structures"].keys()) == {"si_cryst", "aspirin_mol"}
        _assert_atoms_parity(ns["structures"]["si_cryst"], si)
        _assert_atoms_parity(ns["structures"]["aspirin_mol"], aspirin)
        expected_scenes = {sc.scene_id for sc in loaded.scenes}
        assert expected_scenes.issubset(set(ns["scenes"].keys()))
    finally:
        plt.close("all")


def test_remaining_2d_dataset_families_codegen_and_exec(
    tmp_path: pathlib.Path,
) -> None:
    """Covers remaining v1.0 dataset kinds (cohp, phonons, tafel, hull)."""
    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="Extended 2D Domains"),
        theme=proj_mod.ProjectTheme(preset="minimal", precise_mode=True),
    )
    e_grid = np.linspace(-4.0, 2.0, 30)
    proj.add_dataset(
        "fe_cohp",
        "cohp",
        xm.CohpData(
            energies=e_grid,
            cohp={"Fe1-C1": -np.sin(e_grid)},
            icohp={"Fe1-C1": -0.4 * np.ones_like(e_grid)},
            fermi_energy=0.0,
        ),
    )
    q_d = np.linspace(0.0, 1.0, 20)
    proj.add_dataset(
        "si_ph",
        "phonons",
        xm.PhononBandStructure(
            q_distances=q_d,
            frequencies=np.column_stack(
                [4.0 * np.sin(0.5 * np.pi * q_d), 9.0 - q_d]
            ),
            q_labels=["G", "X"],
            q_ticks=[0.0, 1.0],
        ),
    )
    proj.add_dataset(
        "her_tafel",
        "tafel",
        {
            "overpotential": [40.0, 72.0, 103.0, 135.0],
            "current_density": [0.1, 1.0, 10.0, 100.0],
            "unit": "mV",
        },
    )
    proj.add_dataset(
        "lfp_bat",
        "battery",
        {
            "capacity": [0.0, 50.0, 120.0, 160.0],
            "voltage": [3.55, 3.43, 3.41, 3.10],
            "charge_voltage": [3.30, 3.46, 3.48, 3.65],
        },
    )
    proj.add_dataset(
        "lfp_dqdv",
        "dqdv",
        {
            "voltage": [3.10, 3.35, 3.42, 3.45, 3.60],
            "capacity": [160.0, 145.0, 80.0, 20.0, 0.0],
        },
    )
    proj.add_dataset(
        "ab_hull",
        "hull_2d",
        {
            "compositions": [0.0, 0.33, 0.5, 0.75, 1.0],
            "energies": [0.0, -0.28, -0.35, -0.10, 0.0],
            "labels": ["A", "A2B", "AB", "AB3", "B"],
        },
    )
    proj.add_dataset(
        "abc_tern",
        "ternary",
        {
            "compositions": [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.5, 0.0],
            ],
            "energies": [0.0, 0.0, 0.0, -0.32],
            "corners": ["Li", "Fe", "O"],
            "labels": ["Li", "Fe", "O", "LiFe"],
        },
    )
    proj.add_dataset(
        "oer_volc",
        "volcano",
        {
            "descriptors": [-1.2, -0.8, -0.45, -0.1, 0.3],
            "activities": [-0.9, -0.5, -0.22, -0.55, -0.95],
            "labels": ["Mo", "Co", "Pt", "Ag", "Au"],
        },
    )
    proj.add_dataset(
        "si_defects",
        "defect_formation",
        {
            "band_gap": 1.12,
            "defects": {"V_Si": [[0, 3.4], [-1, 3.9], [-2, 4.6]]},
        },
    )
    r_grid = np.linspace(0.5, 6.0, 40)
    proj.add_dataset(
        "cu_rdf",
        "rdf",
        {
            "r": r_grid,
            "g": 1.0 + 2.2 * np.exp(-((r_grid - 2.55) / 0.22) ** 2),
        },
    )

    for did, entry in proj.datasets.items():
        proj.add_scene(
            f"sc_{did}",
            kind="plot_2d",
            title=did,
            source_id=did,
            plot_type=entry["kind"],
        )

    assert proj_mod.CANONICAL_DATASET_KINDS.issubset(
        proj_mod.SUPPORTED_DATASET_KINDS
    )
    code = proj.to_python_code()
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "extended_2d_gen.py")
        assert len(ns["scenes"]) == len(proj.scenes)
    finally:
        plt.close("all")


def test_structure_variants_trajectories_overlays_and_error_guards(
    tmp_path: pathlib.Path,
) -> None:
    """Covers slab/coord/scheme, standalone bands/dos, NEB/orbit & overlays."""
    nacl = xm.load("nacl.cif")
    tio2 = xm.load("tio2_slab.poscar")
    water = xm.AtomsData(
        symbols=["O", "H", "H"],
        positions=np.array(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
        ),
    )
    assert isinstance(nacl, xm.AtomsData)
    assert isinstance(tio2, xm.AtomsData)

    proj = proj_mod.StudioProject(
        metadata=proj_mod.ProjectMetadata(title="Variants & Overlays"),
        theme=proj_mod.ProjectTheme(
            preset="notebook",
            palette="okabe_ito",
            background="grid",
        ),
    )
    proj.add_structure_session("nacl", nacl)
    proj.add_structure_session("tio2", tio2)
    proj.add_structure_session("water", water)

    # Dataset XRD from structureId (camelCase JS alias) + Bands + DOS + NMR
    proj.add_dataset(
        "live_xrd_ds",
        {
            "kind": "xrd",
            "name": "NaCl Live XRD",
            "units": {"x": "deg"},
            "provenance": "browser_studio",
            "data": {
                "structureId": "nacl",
                "wavelength": 1.5406,
                "twoThetaRange": [20.0, 70.0],
                "fwhm": 0.4,
            },
        },
    )
    k_d = np.linspace(0.0, 1.0, 12)
    eigs = np.zeros((1, 12, 2), dtype=np.float64)
    eigs[0, :, 0] = -1.2 - 0.3 * np.cos(np.pi * k_d)
    eigs[0, :, 1] = 1.4 + 0.4 * np.cos(np.pi * k_d)
    occ = np.zeros_like(eigs)
    occ[0, :, 0] = 2.0
    proj.add_dataset(
        "only_bands",
        "bands",
        xm.BandStructure(
            k_distances=k_d,
            eigenvalues=eigs,
            fermi_energy=0.0,
            occupations=occ,
            projections={"s": np.full_like(eigs, 0.5)},
        ),
    )
    e_g = np.linspace(-3.0, 3.0, 24)
    proj.add_dataset(
        "only_dos",
        "dos",
        xm.DensityOfStates(
            energies=e_g,
            total_dos=np.abs(e_g),
            projected_dos={"p": 0.4 * np.abs(e_g)},
            spin_down_dos=0.8 * np.abs(e_g),
            fermi_energy=0.0,
        ),
    )
    proj.add_dataset(
        "arr_nmr",
        "nmr",
        {
            "shifts_ppm": [1.2, 3.7],
            "couplings_hz": [7.0, 7.0],
            "multiplicities": ["t", "q"],
            "integrals": [3.0, 2.0],
            "labels": ["Me", "CH2"],
            "freqMHz": 400.0,
        },
    )
    proj.add_dataset("neb_curve", "neb", {"energies": [0.0, 0.45, 0.82, -0.15]})
    proj.add_dataset(
        "rmsd_1d",
        "md_timeseries",
        {"times": [0.0, 1.0, 2.0], "rmsd": [0.0, 0.14, 0.21]},
    )

    proj.add_scene(
        "sc_slab",
        kind="structure_3d",
        source_id="tio2",
        plot_type="slab",
        params={"supercell": [1, 1, 1], "view": "side", "vacuum_callout": True},
    )
    proj.add_scene(
        "sc_coord",
        kind="structure_3d",
        source_id="nacl",
        plot_type="coordination",
        params={"center": "Na", "ligand": "Cl", "camera": "isometric"},
    )
    proj.add_scene(
        "sc_mol3d",
        kind="structure_3d",
        source_id="water",
        plot_type="molecule",
        params={"style": "ball_and_stick", "show_labels": True},
    )
    proj.add_scene(
        "sc_scheme",
        kind="structure_2d",
        source_id="water",
        plot_type="reaction_scheme",
        params={
            "reactants": ["water"],
            "products": ["water"],
            "conditions_above": "hv",
            "arrow": "->",
        },
    )
    proj.add_scene(
        "sc_xrd_ds",
        kind="plot_2d",
        source_id="live_xrd_ds",
        plot_type="xrd",
        params={
            "characters": [
                {
                    "character": "beret",
                    "xy": [0.80, 0.14],
                    "size": 0.25,
                    "speech": "Clean reflections!",
                    "speech_offset": [-0.08, 0.18],
                    "joints": {"torso_lean_deg": 4.0},
                }
            ]
        },
    )
    proj.add_scene(
        "sc_bands",
        kind="plot_2d",
        source_id="only_bands",
        plot_type="bands",
        params={"fatband": "s"},
    )
    proj.add_scene(
        "sc_dos",
        kind="plot_2d",
        source_id="only_dos",
        plot_type="dos",
    )
    proj.add_scene(
        "sc_arr_nmr",
        kind="plot_2d",
        source_id="arr_nmr",
        plot_type="nmr",
    )
    proj.add_scene(
        "sc_neb",
        kind="trajectory",
        source_id="neb_curve",
        plot_type="neb",
        params={"annotate_ts": True},
    )
    proj.add_scene(
        "sc_rmsd1d",
        kind="trajectory",
        source_id="rmsd_1d",
        plot_type="md_timeseries",
    )
    proj.add_scene(
        "sc_orbit",
        kind="trajectory",
        source_id="nacl",
        plot_type="orbit",
    )
    proj.composition["characters"] = [
        {
            "character": "goggles",
            "xy": [0.35, 0.12],
            "size": 0.36,
            "pose": "eureka",
        }
    ]
    proj.composition["annotations"] = [
        {
            "text": "100% reproducible!",
            "xy": [0.65, 0.78],
            "tail_xy": [0.42, 0.52],
            "kind": "line",
        }
    ]

    code = proj.to_python_code()
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "variants_gen.py")
        assert "composition_stage" in ns["scenes"]
    finally:
        plt.close("all")

    # Error guards for dangling scene source_ids and non-StudioProject save
    bad_p1 = proj_mod.StudioProject()
    bad_p1.add_scene("s1", kind="structure_3d", source_id="missing_struct")
    with pytest.raises(xm.StructureError):
        bad_p1.to_python_code()

    bad_p2 = proj_mod.StudioProject()
    bad_p2.add_scene("s2", kind="plot_2d", source_id="missing_ds")
    with pytest.raises(xm.StructureError):
        bad_p2.to_python_code()

    bad_p3 = proj_mod.StudioProject()
    bad_p3.add_scene("s3", kind="trajectory", source_id="missing_traj")
    with pytest.raises(xm.StructureError):
        bad_p3.to_python_code()

    with pytest.raises(TypeError):
        proj_mod.save_project({}, tmp_path / "bad.xkcdmc.json")  # type: ignore[arg-type]


def test_codegen_formatter_edge_cases_and_validation_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Covers overlong call rewrapping, tuple peaks, hex bg & validation."""
    si = xm.load("si_diamond.cif")
    assert isinstance(si, xm.AtomsData)
    sess = xm.StructureSession(si)
    # Long structure ID makes single-line session op exceed 78 cols at indent 4
    sess.make_supercell([2, 2, 1])

    proj = proj_mod.StudioProject(
        metadata={"title": "Edge Case Project"},  # type: ignore[arg-type]
        theme={  # type: ignore[arg-type]
            "preset": "classic",
            "palette": "vibrant",
            "background": "#FBF9F4",
        },
        scenes=[
            {  # type: ignore[list-item]
                "scene_id": "very_long_scene_identifier_for_dict_wrap_check",
                "kind": "plot_2d",
                "source_id": "tuple_peaks_spec",
                "plot_type": "spectrum",
            }
        ],
        raster_imports=[
            {  # type: ignore[list-item]
                "asset_id": "r1",
                "name": "img.png",
                "width_px": 64,
                "height_px": 64,
            }
        ],
        gui_only_transforms=[
            {  # type: ignore[list-item]
                "target_id": "r1",
                "operation": "nudge",
                "reason": "pixel shift",
            }
        ],
    )
    proj.add_structure_session("id_len_75_test", sess)
    proj.add_dataset(
        "tuple_peaks_spec",
        "spectrum",
        {
            "x": [1000.0, 1500.0, 2000.0],
            "y": [10.0, 80.0, 20.0],
            "peaks": [(1500.0, 80.0, "C=C")],
        },
    )

    code = proj.to_python_code(emit_warnings=False)
    try:
        ns = _verify_pep8_ruff_and_exec(code, tmp_path, "edge_gen.py")
        assert "id_len_75_test" in ns["structures"]
    finally:
        plt.close("all")

    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject.from_json(123)  # type: ignore[arg-type]
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject(scenes="not_a_list")  # type: ignore[arg-type]
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject(raster_imports="bad")  # type: ignore[arg-type]
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject(gui_only_transforms="bad")  # type: ignore[arg-type]
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject(composition={"panels": "bad"})
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject().add_dataset("bad_data", "xrd", 42)
    with pytest.raises(xm.ParseError):
        proj_mod.StudioProject().add_structure_session("bad_s", {"foo": 1})
