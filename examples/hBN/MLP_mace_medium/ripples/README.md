# MACHINE-LEARNED POTENTIAL -- NOT DFT

Geometries in this directory were relaxed with a machine-learned
interatomic potential, **not** with DFT. They are laid out like a
VASP run so the same readers work on them. Do not mix them into a
`dft/` tree and do not quote an energy here as a DFT energy: the
absolute values are on a different scale entirely, and only
differences within this directory mean anything.

| setting | value |
|---|---|
| backend | `mace` |
| model | `medium` |
| fmax | `0.005` |
| optimizer | `lbfgs` |
| steps | `400` |
| device | `cpu` |
| threads | `8` |
| cell | `fixed (matches ISIF = 2)` |

`POSCAR_<nn>.vasp` is the input, `<nn>.vasp/CONTCAR` the relaxed
result, `<nn>.vasp/mlip.json` the per-structure record including the
deviation from the DFT geometry where one was available.

No flexoelectric coefficient comes out of an MLIP: these are
geometries for a charge model to be applied to, nothing more.

## Comparison against DFT, as printed at run time

```

ripples: relaxing 6 structures with fmax = 0.005 eV/Ang
             ripp 00  converged in 0 steps, fmax 0.0000 eV/Ang, E = -175.071732 eV (-8.753587/atom), moved max 0.00000 nm, rms 0.00000 nm, drift 0.00000 nm
             ripp 01  converged in 2 steps, fmax 0.0020 eV/Ang, E = -175.060990 eV (-8.753049/atom), moved max 0.00024 nm, rms 0.00016 nm, drift 0.00000 nm
             ripp 02  converged in 3 steps, fmax 0.0043 eV/Ang, E = -175.028550 eV (-8.751428/atom), moved max 0.00048 nm, rms 0.00032 nm, drift 0.00000 nm
             ripp 03  converged in 20 steps, fmax 0.0042 eV/Ang, E = -174.975675 eV (-8.748784/atom), moved max 0.00518 nm, rms 0.00351 nm, drift 0.00000 nm
             ripp 04  converged in 23 steps, fmax 0.0028 eV/Ang, E = -174.898276 eV (-8.744914/atom), moved max 0.00450 nm, rms 0.00325 nm, drift 0.00000 nm
             ripp 05  converged in 23 steps, fmax 0.0029 eV/Ang, E = -174.796234 eV (-8.739812/atom), moved max 0.00547 nm, rms 0.00353 nm, drift 0.00000 nm
  (124s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     ripp 00      0.00000      0.00000     -175.0717     -175.9722
     ripp 01      0.00013      0.00008     -175.0610     -175.9613
     ripp 02      0.00026      0.00016     -175.0286     -175.9279
     ripp 03      0.00473      0.00314     -174.9757     -175.8714
     ripp 04      0.00329      0.00208     -174.8983     -175.7938
     ripp 05      0.00265      0.00169     -174.7962     -175.6874
```
