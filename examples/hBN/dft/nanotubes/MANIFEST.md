# hBN — relaxed nanotubes (`nanotubes/`)

The **same 6 POSCARs** as `nanotubes_CI/`, byte for byte, with the ions free. Both
halves are written from one `tube_series` call in one pass, so they cannot drift
apart: the clamped-ion value is this set's starting point by construction.

    phi^LM = phi^total(here) - phi^CI(nanotubes_CI)

`INCAR` is `nanotubes_CI/INCAR` with the ionic tags changed and nothing else --
same `ENCUT`, same `PREC Accurate`, same `EDIFF`, same `ADDGRID`, `LVHAR` kept. The
h-BN and MoS2 relaxed series under `nanotubes/` do not meet that bar (no `PREC` line, so
VASP's default `Normal`; one MoS2 tube at `EDIFF = 1E-05`), which is a small but
unquantified difference inside their decompositions. This set has none.

POTCAR: `cat B/POTCAR N/POTCAR > POTCAR` — in the POSCAR's species order.
Not shipped: VASP POTCARs are licensed.

`run_vasp` loops over `POSCAR_*` exactly as the clamped-ion script does, so the run
directories come out index-matched and the analyser pairs them without being told.

The same six tubes with the ions free, so this set gives
`phi^total` and `phi^LM = phi^total - phi^CI(nanotubes_CI/)`.

**For h-BN the lattice-mediated term is the large one**: the published GGA
split is `-0.0502` clamped against `-0.1760` lattice-mediated, so `phi^LM`
carries **78 %** of the `-0.2262` total. Measured here: `phi^total = -0.2219`
(**-1.9 %**) and `phi^LM = -0.1721` (**-2.2 %**), with the clamped-ion share
coming out at 22 % against the reference's own 22 %.

`phi^LM` is a difference of two fitted intercepts, not a measurement. For
h-BN it is the well-conditioned one: propagating the 2.2 % and 0.6 %
leave-one-out spreads through the subtraction gives **+-1.0 %**.

Seeded from `MLP_orb/nanotubes/`; `PROVENANCE.md` says what that means and
`nanotubes_roll_control/` is the check that the seeding did not change which
minimum the DFT found. Cost: 3.9 h for the set.
