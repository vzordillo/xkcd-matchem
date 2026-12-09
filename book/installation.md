# Installation & Optional Extras

## Core Package

`xkcd-matchem` has a light core footprint: **Python 3.10+**, **NumPy**, **SciPy**, and **Matplotlib**. All **18 bundled sample files** (molecules, crystals, slabs, DFT outputs, LOBSTER COHP tables, Phonopy bands, spectra, orbital cubes, and MD/NEB trajectories) and bundled comic-style fonts ship inside the wheel.

Out of the box, every built-in preset and the offline 3D Studio default to commercial-safe **`Patrick Hand`** (**SIL OFL 1.1**, pairing cleanly with the **Apache-2.0** source code), alongside **`Comic Neue`** (**SIL OFL 1.1**). For non-commercial/academic talks and notebooks, **`xkcd Script`** (**CC BY-NC 3.0**) is available strictly as an explicit opt-in via `xm.use_xkcd_script()` (and hard-blocked with a `StyleError` whenever `XM_COMMERCIAL_SAFE=1` is set).

Install directly from [PyPI](https://pypi.org/project/xkcd-matchem/):

```bash
pip install xkcd-matchem
```

:::{tip}
To test unreleased commits from GitHub `main`, install via `pip install git+https://github.com/vzordillo/xkcd-matchem.git`.
:::

### Quick Verification & Quantitative `precise=True` Mode

Once installed, check the CLI, inspect the bundled examples and built-in file parsers, and render a verification figure:

```bash
xkcd-matchem --version
xkcd-matchem samples
xkcd-matchem formats
xkcd-matchem render si_diamond.cif -o si_check.png
```

You should see `xkcd-matchem 0.2.0`, all **18 sample datasets** (alphabetically from `alaninedipeptide.pdb` to `water_to_ice.xyz`), all **29 zero-dependency native formats**, and a rendered `si_check.png` crystal figure.

To render exact straight-line curves with zero hand-drawn path jitter while keeping the 4-tier stroke hierarchy, un-sketched paper halos, and Okabe–Ito palettes, enable quantitative `precise=True` mode:

```python
import xkcd_matchem as xm

with xm.xkcd_style("classic", precise=True):
    ax = xm.plot_xrd(
        "nacl.cif",
        title="NaCl Powder XRD (Precise Straight-Line Mode)",
    )
    xm.save_figure(ax.figure, "nacl_precise.svg")
```

## Optional Ecosystem Adapters

Already using ASE, pymatgen, RDKit, cclib, or MDAnalysis? Install only the bridges you need — none are required for the core library:

| Extra Key | Installs | Install this if you want to... |
| :--- | :--- | :--- |
| `ase` | `ase>=3.22` | Convert ASE `Atoms` (`xm.from_ase`, `xm.to_ase`) or fall back to `xm.io.read_via_ase()` for extra formats |
| `pymatgen` | `pymatgen>=2024.1` | Convert `Structure` / `Molecule` objects via `xm.from_pymatgen` and `xm.to_pymatgen` |
| `rdkit` | `rdkit>=2023.9` | Generate 3D conformers directly from SMILES strings (`xm.from_smiles`, `xm.from_rdkit`) |
| `qm` | `cclib>=1.8` | Parse quantum chemistry logfiles beyond native Gaussian/ORCA subsets (`xm.from_cclib`, `xm.io.read_via_cclib`) |
| `md` | `MDAnalysis>=2.6`, `mdtraj>=1.9` | Import MDAnalysis `Universe` or MDTraj `Trajectory` objects (`xm.from_mdanalysis`, `xm.from_mdtraj`) |
| `animation` | `pillow>=10.0` | Export looping GIF animations via `xm.animate_trajectory()`, `xm.animate_orbit()`, and `xm.animate_isosurface()` |

For example, to add ASE, pymatgen, RDKit, and GIF animation support together:

```bash
pip install "xkcd-matchem[ase,pymatgen,rdkit,animation]"
```

:::{tip}
Want to run the tutorials in your browser with zero local setup? Open any tutorial directly in **Google Colab** (using the rocket button at the top right of each tutorial page), launch on **[Binder](https://mybinder.org/v2/gh/vzordillo/xkcd-matchem/main?urlpath=lab%2Ftree%2Fbook%2Ftutorials%2F01_quickstart_and_themes.ipynb)**, or explore structures offline right now in the **[Interactive 3D Studio](playground.md)**.
:::

## Contributor & Deterministic Documentation Setup

To run the full quality gate, test suite, and local 100%-offline Jupyter Book build (isolating `JUPYTER_DATA_DIR` inside `.venv` so user-level `~/Library/Jupyter/kernels/python3` overrides never shadow `.venv/bin/python`):

```bash
git clone https://github.com/vzordillo/xkcd-matchem.git
cd xkcd-matchem
python -m venv .venv
source .venv/bin/activate
pip install -e ".[animation,dev,docs]"

# Register an isolated python3 kernelspec inside .venv for notebook execution
export JUPYTER_DATA_DIR="$PWD/.venv/share/jupyter"
python -m ipykernel install --sys-prefix --name python3

ruff check . --no-cache
pylint src/xkcd_matchem
mypy src/xkcd_matchem
pytest --cov=xkcd_matchem --cov-fail-under=90
jupyter-book build book/ -W
```
