# Unified File I/O & Format Registry (`xkcd_matchem.io`)

Zero-dependency loader, trajectory reader, writer, format registry, and optional lazy ecosystem bridges (`ASE`, `pymatgen`, `RDKit`, `cclib`, `MDAnalysis`, `MDTraj`). See **[Supported Formats & Validation Contracts](supported_formats.md)** for per-format physical scopes and configurable `XM_MAX_*` parser safety ceilings.

## Unified Loader & Saver (`io.loader`)

```{eval-rst}
.. automodule:: xkcd_matchem.io.loader
   :members:
```

## Format Specification Registry (`io.registry`)

```{eval-rst}
.. automodule:: xkcd_matchem.io.registry
   :members:
```


## Export Fidelity Diagnostics & Structure Saving (`io.fidelity`)

```{eval-rst}
.. automodule:: xkcd_matchem.io.fidelity
   :members:
```

## Studio Project Schema & Reproducible Python Codegen (`io.project`)

Versioned `.xkcdmc.json` (`schema_version = "1.0"`) multi-workspace Studio project loader, saver, and `<= 80`-column PEP-8 Python script generator (`xm.load_project`, `xm.save_project`, `xm.project_to_python`).

:::{important}
Edited atomistic `StructureSession` entries inside `project.structures` preserve full IEEE-754 `float64` precision (`< 1e-12 Å` round-trip parity) and ordered undo/redo operations. Any visual-only browser override (`gui_only_transforms`) or flattened external bitmap (`raster_imports`, always `locked_aspect=True`) emits an explicit `ProjectReproducibilityWarning` and `# NOTE [GUI-ONLY OPERATION]:` provenance comment during Python code generation.
:::

```{eval-rst}
.. automodule:: xkcd_matchem.io.project
   :members:
```

## Optional ASE & Pymatgen Ecosystem Bridges (`io.adapters`)

```{eval-rst}
.. automodule:: xkcd_matchem.io.adapters.ase_adapter
   :members:

.. automodule:: xkcd_matchem.io.adapters.pymatgen_adapter
   :members:
```
