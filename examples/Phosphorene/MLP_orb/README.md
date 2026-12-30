# MACHINE-LEARNED POTENTIAL -- NOT DFT

Everything below this directory was relaxed with a
machine-learned interatomic potential, not with DFT.

| setting | value |
|---|---|
| material | `Phosphorene` |
| backend | `orb` |
| model | `default` |
| fmax | `0.005` |
| optimizer | `lbfgs` |
| device | `cpu` |

`nanotubes/` and `ripples/` mirror the matching `dft/`
directories, so the same readers work on both. Each set
carries its own README with the comparison table as it was
printed, and each `<nn>.vasp/mlip.json` records that
structure's deviation from the DFT geometry.

No flexoelectric coefficient comes out of an MLIP. These
are geometries for a charge model to be applied to.

