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

nanotubes: relaxing 6 structures with fmax = 0.005 eV/Ang
             nano 00  converged in 28 steps, fmax 0.0046 eV/Ang, E = -212.592941 eV (-5.314824/atom), moved max 0.01648 nm, rms 0.01467 nm, drift 0.00000 nm
             nano 01  converged in 25 steps, fmax 0.0043 eV/Ang, E = -234.161224 eV (-5.321846/atom), moved max 0.00738 nm, rms 0.00632 nm, drift 0.00000 nm
             nano 02  converged in 9 steps, fmax 0.0028 eV/Ang, E = -277.248138 eV (-5.331695/atom), moved max 0.00752 nm, rms 0.00694 nm, drift 0.00000 nm
             nano 03  converged in 9 steps, fmax 0.0025 eV/Ang, E = -298.771240 eV (-5.335201/atom), moved max 0.00697 nm, rms 0.00640 nm, drift 0.00000 nm
             nano 04  converged in 9 steps, fmax 0.0040 eV/Ang, E = -363.282349 eV (-5.342387/atom), moved max 0.00570 nm, rms 0.00516 nm, drift 0.00000 nm
             nano 05  converged in 10 steps, fmax 0.0049 eV/Ang, E = -427.734100 eV (-5.346676/atom), moved max 0.00487 nm, rms 0.00435 nm, drift 0.00000 nm
  (557s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     nano 00      0.02185      0.02038     -212.5929     -212.6140
     nano 01      0.02504      0.02330     -234.1612     -234.2287
     nano 02      0.02743      0.02637     -277.2481     -277.3876
     nano 03      0.02575      0.02476     -298.7712     -298.9416
     nano 04      0.02278      0.02198     -363.2823     -363.5363
     nano 05      0.01906      0.01837     -427.7341     -428.0636
```
