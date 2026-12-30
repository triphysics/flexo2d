# WSe2 — relaxed nanotubes (`nanotubes/`)

The **same 6 POSCARs** as `nanotubes_CI/`, byte for byte, with the ions free. Both
halves are written from one `tube_series` call in one pass, so they cannot drift
apart: the clamped-ion value is this set's starting point by construction.

    phi^LM = phi^total(here) - phi^CI(nanotubes_CI)

`INCAR` is `nanotubes_CI/INCAR` with the ionic tags changed and nothing else --
same `ENCUT`, same `PREC Accurate`, same `EDIFF`, same `ADDGRID`, `LVHAR` kept. The
h-BN and MoS2 relaxed series under `nanotubes/` do not meet that bar (no `PREC` line, so
VASP's default `Normal`; one MoS2 tube at `EDIFF = 1E-05`), which is a small but
unquantified difference inside their decompositions. This set has none.

POTCAR: `cat W_sv/POTCAR Se/POTCAR > POTCAR` — in the POSCAR's species order.
Not shipped: VASP POTCARs are licensed.

`run_vasp` loops over `POSCAR_*` exactly as the clamped-ion script does, so the run
directories come out index-matched and the analyser pairs them without being told.
