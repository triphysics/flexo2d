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

ripples: relaxing 6 structures with fmax = 0.005 eV/Ang
             ripp 00  converged in 4 steps, fmax 0.0015 eV/Ang, E = -107.170464 eV (-5.358523/atom), moved max 0.00052 nm, rms 0.00050 nm, drift 0.00000 nm
             ripp 01  converged in 39 steps, fmax 0.0046 eV/Ang, E = -107.172867 eV (-5.358643/atom), moved max 0.03694 nm, rms 0.02705 nm, drift 0.00000 nm
             ripp 02  converged in 41 steps, fmax 0.0045 eV/Ang, E = -107.175789 eV (-5.358789/atom), moved max 0.07369 nm, rms 0.05394 nm, drift 0.00000 nm
             ripp 03  converged in 45 steps, fmax 0.0036 eV/Ang, E = -107.166504 eV (-5.358325/atom), moved max 0.11041 nm, rms 0.08072 nm, drift 0.00000 nm
             ripp 04  converged in 48 steps, fmax 0.0033 eV/Ang, E = -107.124557 eV (-5.356228/atom), moved max 0.14749 nm, rms 0.10734 nm, drift 0.00000 nm
             ripp 05  converged in 60 steps, fmax 0.0030 eV/Ang, E = -107.024323 eV (-5.351216/atom), moved max 0.17350 nm, rms 0.12496 nm, drift 0.00000 nm
  (78598s total)

         run  max |dr| nm  rms |dr| nm     E_mlip eV      E_dft eV
     ripp 00      0.00039      0.00037     -107.1705     -107.2634
     ripp 01      0.00616      0.00450     -107.1729     -107.2625
     ripp 02      0.00903      0.00665     -107.1758     -107.2563
     ripp 03      0.00446      0.00348     -107.1665     -107.2326
     ripp 04      0.00790      0.00591     -107.1246     -107.1631
     ripp 05      0.00271      0.00197     -107.0243     -107.0091
```
