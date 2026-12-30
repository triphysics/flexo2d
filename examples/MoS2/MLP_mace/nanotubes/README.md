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
| model | `default` |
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

nanotubes: relaxing 6 structures with fmax = 0.005 eV/Ang
             nano 00  converged in 19 steps, fmax 0.0027 eV/Ang, E = -515.473577 eV (-7.159355/atom), moved max 0.02582 nm, rms 0.02193 nm, drift 0.00000 nm
             nano 01  converged in 19 steps, fmax 0.0030 eV/Ang, E = -559.430226 eV (-7.172182/atom), moved max 0.02399 nm, rms 0.02032 nm, drift 0.00000 nm
             nano 02  converged in 19 steps, fmax 0.0038 eV/Ang, E = -647.100659 eV (-7.190007/atom), moved max 0.02124 nm, rms 0.01795 nm, drift 0.00000 nm
             nano 03  converged in 19 steps, fmax 0.0045 eV/Ang, E = -734.554643 eV (-7.201516/atom), moved max 0.01926 nm, rms 0.01628 nm, drift 0.00000 nm
             nano 04  converged in 20 steps, fmax 0.0016 eV/Ang, E = -865.488164 eV (-7.212401/atom), moved max 0.01719 nm, rms 0.01456 nm, drift 0.00000 nm
             nano 05  converged in 20 steps, fmax 0.0022 eV/Ang, E = -1039.794622 eV (-7.220796/atom), moved max 0.01528 nm, rms 0.01302 nm, drift 0.00000 nm
  (658s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     nano 00      0.01373      0.01081     -515.4736     -516.1886
     nano 01      0.01223      0.00950     -559.4302     -560.4558
     nano 02      0.01093      0.00845     -647.1007     -648.7825
     nano 03      0.00707      0.00506     -734.5546     -736.9015
     nano 04      0.00739      0.00541     -865.4882     -868.8275
     nano 05      0.00630      0.00467    -1039.7946    -1045.1053
```
