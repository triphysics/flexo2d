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

ripples: relaxing 6 structures with fmax = 0.005 eV/Ang
             ripp 00  converged in 2 steps, fmax 0.0003 eV/Ang, E = -260.600419 eV (-7.238901/atom), moved max 0.00039 nm, rms 0.00032 nm, drift 0.00000 nm
             ripp 01  converged in 40 steps, fmax 0.0042 eV/Ang, E = -260.596794 eV (-7.238800/atom), moved max 0.05218 nm, rms 0.03829 nm, drift 0.00000 nm
             ripp 02  converged in 50 steps, fmax 0.0040 eV/Ang, E = -260.563182 eV (-7.237866/atom), moved max 0.10380 nm, rms 0.07625 nm, drift 0.00000 nm
             ripp 03  converged in 55 steps, fmax 0.0045 eV/Ang, E = -260.430094 eV (-7.234169/atom), moved max 0.15662 nm, rms 0.11429 nm, drift 0.00000 nm
             ripp 04  converged in 54 steps, fmax 0.0044 eV/Ang, E = -260.083950 eV (-7.224554/atom), moved max 0.13414 nm, rms 0.09585 nm, drift 0.00000 nm
             ripp 05  converged in 53 steps, fmax 0.0044 eV/Ang, E = -259.544667 eV (-7.209574/atom), moved max 0.08276 nm, rms 0.05624 nm, drift 0.00000 nm
  (466s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     ripp 00      0.00090      0.00074     -260.6004     -262.1484
     ripp 01      0.00525      0.00326     -260.5968     -262.1412
     ripp 02      0.00275      0.00154     -260.5632     -262.0874
     ripp 03      0.01895      0.01327     -260.4301     -261.8726
     ripp 04      0.02342      0.01644     -260.0840     -261.3013
     ripp 05      0.00421      0.00202     -259.5447     -260.3384
```
