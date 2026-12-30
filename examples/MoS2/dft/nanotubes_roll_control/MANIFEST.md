# MoS2 — rigid-roll control on the orb seeding

**One tube: (12,12), 72 atoms, R = 1.053 nm.** The same relaxation as
`nanotubes/00.vasp`, with the same INCAR and the same k-mesh, started from the **rigid
roll** instead of from the orb geometry.

## What it answers

Seeding the relaxed series from an MLIP is safe if and only if the DFT converges to
the same minimum from either start. The risk is not that the MLIP is imprecise --
the DFT fixes that -- but that it prefers a **different basin**, in which case the DFT
relaxes faithfully into it and reports a converged answer for a structure the
reference never computed. Nothing else in this material's input tree tests for
that.

The tightest tube is used because its relaxation is the largest in the series, so it
is where a wrong basin is most likely -- and because it is the cheapest run in the
set, so the control costs the least it can.

## How to read it

    python examples/analyse_dft_sets.py --clamped --only MoS2

and compare this `CONTCAR` with `nanotubes/00.vasp/CONTCAR` atom by atom, rigid
translation removed. `EDIFFG = -5E-03` leaves each atom within roughly 0.005 Å of
the minimum, so agreement at that level means one basin. A disagreement of 0.05 Å
or more means two, and then **the whole seeded series is void** — rewrite
`nanotubes/` from the rolls with `generate_ci_sets.py --only MoS2 --force` and run it
the slow way.

This is 1T-SnS2's test more than anyone's: a 1T' distortion is a real structure, and
an MLIP nudging the tube toward it would look like nothing at all in the
convergence log.

POTCAR: `cat Mo_sv/POTCAR S/POTCAR > POTCAR` — in the POSCAR's species order.
