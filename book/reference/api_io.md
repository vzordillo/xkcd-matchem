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

## Optional ASE & Pymatgen Ecosystem Bridges (`io.adapters`)

```{eval-rst}
.. automodule:: xkcd_matchem.io.adapters.ase_adapter
   :members:

.. automodule:: xkcd_matchem.io.adapters.pymatgen_adapter
   :members:
```
