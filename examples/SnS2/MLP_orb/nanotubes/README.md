# MACHINE-LEARNED POTENTIAL -- NOT DFT

Geometries in this directory were relaxed with a machine-learned
interatomic potential, **not** with DFT. They are laid out like a
VASP run so the same readers work on them. Do not mix them into a
`dft/` tree and do not quote an energy here as a DFT energy: the
absolute values are on a different scale entirely, and only
differences within this directory mean anything.

| setting | value |
|---|---|
| backend | `orb` |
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

  no DFT nanotubes output to compare against -- relaxing to produce the
  starting geometries for it, which is what this run is for

nanotubes: relaxing 6 structures with fmax = 0.005 eV/Ang
             nano 00  converged in 23 steps, fmax 0.0020 eV/Ang, E = -259.862000 eV (-4.331033/atom), moved max 0.03327 nm, rms 0.03122 nm, drift 0.00000 nm
             nano 01  converged in 23 steps, fmax 0.0021 eV/Ang, E = -286.724182 eV (-4.344306/atom), moved max 0.02989 nm, rms 0.02817 nm, drift 0.00000 nm
             nano 02  converged in 23 steps, fmax 0.0028 eV/Ang, E = -340.289642 eV (-4.362688/atom), moved max 0.02513 nm, rms 0.02384 nm, drift 0.00000 nm
             nano 03  converged in 22 steps, fmax 0.0038 eV/Ang, E = -367.011292 eV (-4.369182/atom), moved max 0.02327 nm, rms 0.02215 nm, drift 0.00000 nm
             nano 04  converged in 23 steps, fmax 0.0042 eV/Ang, E = -447.009399 eV (-4.382445/atom), moved max 0.01965 nm, rms 0.01871 nm, drift 0.00000 nm
             nano 05  converged in 23 steps, fmax 0.0048 eV/Ang, E = -526.839600 eV (-4.390330/atom), moved max 0.01740 nm, rms 0.01658 nm, drift 0.00000 nm
  (734s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV   (dr is from the RIGID ROLL)
     nano 00      0.03327      0.03122     -259.8620
     nano 01      0.02989      0.02817     -286.7242
     nano 02      0.02513      0.02384     -340.2896
     nano 03      0.02327      0.02215     -367.0113
     nano 04      0.01965      0.01871     -447.0094
     nano 05      0.01740      0.01658     -526.8396
```
