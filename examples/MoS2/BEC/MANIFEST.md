# MoS2 — Born effective charges (`BEC/`)

One DFPT run on the flat primitive cell at a = 3.1800 A -- the sheet `examples/MoS2/POSCAR`
held when this was run, **not** the 3.1844 A it holds now.

The POSCAR here is therefore the record of what ran, and this script compares
against it rather than regenerating it: a finished calculation did not use a cell
it never saw. `MoS2/BEC_relaxed_cell/` is the same run at the current sheet, and the
pair is what measures whether `Z*` moves with `a`.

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
