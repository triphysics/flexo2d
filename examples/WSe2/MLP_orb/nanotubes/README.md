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
             nano 00  converged in 20 steps, fmax 0.0044 eV/Ang, E = -509.404968 eV (-7.075069/atom), moved max 0.04506 nm, rms 0.04271 nm, drift 0.00000 nm
             nano 01  converged in 20 steps, fmax 0.0049 eV/Ang, E = -553.279907 eV (-7.093332/atom), moved max 0.04207 nm, rms 0.03991 nm, drift 0.00000 nm
             nano 02  converged in 21 steps, fmax 0.0047 eV/Ang, E = -640.811096 eV (-7.120123/atom), moved max 0.03702 nm, rms 0.03511 nm, drift 0.00000 nm
             nano 03  converged in 20 steps, fmax 0.0050 eV/Ang, E = -728.122620 eV (-7.138457/atom), moved max 0.03276 nm, rms 0.03105 nm, drift 0.00000 nm
             nano 04  converged in 20 steps, fmax 0.0049 eV/Ang, E = -858.803894 eV (-7.156699/atom), moved max 0.02768 nm, rms 0.02617 nm, drift 0.00000 nm
             nano 05  converged in 22 steps, fmax 0.0048 eV/Ang, E = -1032.692383 eV (-7.171475/atom), moved max 0.02282 nm, rms 0.02150 nm, drift 0.00000 nm
  (1014s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV   (dr is from the RIGID ROLL)
     nano 00      0.04506      0.04271     -509.4050
     nano 01      0.04207      0.03991     -553.2799
     nano 02      0.03702      0.03511     -640.8111
     nano 03      0.03276      0.03105     -728.1226
     nano 04      0.02768      0.02617     -858.8039
     nano 05      0.02282      0.02150    -1032.6924
```
