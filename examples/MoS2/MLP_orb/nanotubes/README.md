# MACHINE-LEARNED POTENTIAL -- NOT DFT

Everything below this directory was relaxed with a machine-learned
interatomic potential, not with DFT. No flexoelectric coefficient comes out
of an MLIP.

These are the **MoS2 tubes rolled from `MoS2/POSCAR`**
-- the relaxed primitive cell -- relaxed with `orb` /
`orb_v3_conservative_inf_omat` at fmax `0.005` eV/Ang, cell fixed.

`nanotubes/` beside this directory holds the **old sheet's** geometries and
must not be used to seed this set: `a` differs by 0.358 %, so the axial
period differs and the cell check in
`generate_ci_sets.py --seed-relaxed-from-mlip` would refuse them.

Written by `prescreen_relaxed_primcell.py --export-seeds`. The analysis that
produced them, and the calibration that says how far they are from DFT, is in
`MoS2/dft/nanotubes/mlip_prescreen/`.
