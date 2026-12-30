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

nanotubes: relaxing 6 structures with fmax = 0.005 eV/Ang
             nano 00  converged in 9 steps, fmax 0.0013 eV/Ang, E = -349.097379 eV (-8.727434/atom), moved max 0.00771 nm, rms 0.00668 nm, drift 0.00000 nm
             nano 01  converged in 9 steps, fmax 0.0020 eV/Ang, E = -384.215173 eV (-8.732163/atom), moved max 0.00789 nm, rms 0.00694 nm, drift 0.00000 nm
             nano 02  converged in 9 steps, fmax 0.0038 eV/Ang, E = -454.403979 eV (-8.738538/atom), moved max 0.00839 nm, rms 0.00759 nm, drift 0.00000 nm
             nano 03  converged in 9 steps, fmax 0.0047 eV/Ang, E = -489.481788 eV (-8.740746/atom), moved max 0.00869 nm, rms 0.00794 nm, drift 0.00000 nm
             nano 04  converged in 10 steps, fmax 0.0003 eV/Ang, E = -594.672665 eV (-8.745186/atom), moved max 0.00952 nm, rms 0.00891 nm, drift 0.00000 nm
             nano 05  converged in 10 steps, fmax 0.0004 eV/Ang, E = -699.822152 eV (-8.747777/atom), moved max 0.01062 nm, rms 0.01010 nm, drift 0.00000 nm
  (255s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     nano 00      0.00240      0.00195     -349.0974     -350.8646
     nano 01      0.00257      0.00215     -384.2152     -386.1566
     nano 02      0.00275      0.00224     -454.4040     -456.7135
     nano 03      0.00279      0.00235     -489.4818     -491.9661
     nano 04      0.00281      0.00246     -594.6727     -597.6898
     nano 05      0.00375      0.00327     -699.8222     -703.3933
```
