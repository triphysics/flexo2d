# MoS2 — Born effective charges (`BEC_relaxed_cell/`)

One DFPT run on `examples/MoS2/POSCAR`, the flat primitive cell at the
**relaxed** a = 3.1844 A, unmodified.

**This directory exists to be compared against `MoS2/BEC/`, which is at a = 3.1800 A.**
The two runs share `INCAR` and `KPOINTS` byte-for-byte -- same ENCUT 520, same
11x11x1 mesh, same `LEPSILON` -- and differ in the lattice constant and nothing
else. That is deliberate: changing the cutoff as well would confound `dZ*/da` with
`dZ*/dE_cut`, and the pair would measure neither.

`LEPSILON = .TRUE.` gives the Born charge tensors and the dielectric tensor.

Read it with

    python examples/analyse_dft_sets.py --born

which applies the acoustic sum rule before reporting anything. That matters more
than it sounds: phosphorene's raw in-plane `Z*_xx = -0.0134` on all four atoms is
**entirely** sum-rule violation, and the corrected value is zero exactly, as its
symmetry requires. An uncorrected number here would have been read as a small
nonzero charge and used to explain a 1.5 % error.

`ENCUT = 520` against the production 450 is deliberate and is not a mismatch:
nothing here is subtracted from a 450 eV run, and it is what the finished h-BN and
MoS2 runs used, so all four materials' charges are measured identically.

POTCAR: `cat Mo_sv/POTCAR S/POTCAR > POTCAR` — in the POSCAR's species order.
