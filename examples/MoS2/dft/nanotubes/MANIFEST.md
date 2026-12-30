# MoS2 — relaxed nanotubes (`nanotubes/`)

The **same 6 POSCARs** as `nanotubes_CI/`, byte for byte, with the ions free. Both
halves are written from one `tube_series` call in one pass, so they cannot drift
apart: the clamped-ion value is this set's starting point by construction.

    phi^LM = phi^total(here) - phi^CI(nanotubes_CI)

`INCAR` is `nanotubes_CI/INCAR` with the ionic tags changed and nothing else --
same `ENCUT`, same `PREC Accurate`, same `EDIFF`, same `ADDGRID`, `LVHAR` kept. The
h-BN and MoS2 relaxed series under `nanotubes/` do not meet that bar (no `PREC` line, so
VASP's default `Normal`; one MoS2 tube at `EDIFF = 1E-05`), which is a small but
unquantified difference inside their decompositions. This set has none.

POTCAR: `cat Mo_sv/POTCAR S/POTCAR > POTCAR` — in the POSCAR's species order.
Not shipped: VASP POTCARs are licensed.

`run_vasp` loops over `POSCAR_*` exactly as the clamped-ion script does, so the run
directories come out index-matched and the analyser pairs them without being told.

The same six tubes with the ions free, so this set gives
`phi^total` and `phi^LM = phi^total - phi^CI(nanotubes_CI/)`.

**For MoS2 the lattice-mediated term is the small one**: the published GGA
split is `-0.3301` clamped against `-0.0395` lattice-mediated, so `phi^LM`
carries **11 %** of the `-0.3696` total, against h-BN's 78 %. Measured here:
`phi^total = -0.3774` (**+2.1 %**) and `phi^LM = -0.0413` (**+4.6 %**), with
the clamped-ion share at 89 % against the reference's own 89 %.

**Read that +4.6 % against its own error bar, not against zero.** `phi^LM` is
`phi^total - phi^CI` and the clamped-ion term is 89 % of the total here, so
propagating the 1.0 % and 0.6 % leave-one-out spreads through the subtraction
leaves `phi^LM` with **+-9.8 %**. The deviation is half of that.

Every tube ran at `1 1 7` and `EDIFF = 1E-06`, which the series this replaced
did not: its tube 05 ran at `1 1 3` and its tubes 02-05 at `1E-05`, and
`drop_relaxed=(5,)` was live because of it. This set needs no such exception.

Seeded from `MLP_orb/nanotubes/`, which is what made it affordable: the
roll-control tube took 52 ionic steps and 6.2 h from the rigid roll against
10 steps and 1.3 h from the seed. Cost: 28.3 h for the set, against the 58 h
estimated before seeding.
