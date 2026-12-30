# MoS2 — clamped-ion nanotube set

1H-MoS2 rolled from its **relaxed** primitive cell:
`a = 3.1844 A`, S-S height `3.1241 A`.

This set is the clamped-ion condition itself -- one static SCF per tube on
the rigid roll, no subtraction. It measured `phi^CI = -0.3361 nV.m` against a
published GGA `-0.3301`, **+1.8 %**, where the sheet it replaced gave
`-0.3607`, +9.3 %. That closed 80 % of the gap.

The residual is 1.8x this set's own 1.0 % leave-one-out spread, so something
small is probably still there. At MoS2's measured sensitivity of 67 % of
`phi^CI` per 1 % of `a` it needs only **0.027 % more in `a`** -- 0.86 mA --
to account for. `lattice_encut450/` tested the obvious candidate, a cutoff
mismatch between the ENCUT 700 relaxation and the ENCUT 450 tube runs, and
**ruled it out**: MoS2's equilibrium moves only +0.0059 % between the two
cutoffs, five times too little.

MoS2 is a trilayer, `h = 0.1577 nm`, so the outer S shell carries
`h/R = 15.0 %` strain at the tightest tube. That strain is not an error -- it
is what the clamped-ion condition *means* for a sheet of finite thickness --
but it is why the raw flexovoltage drifts 8 % across the series and the
`kappa -> 0` extrapolation is doing real work.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.31844, 0.31844 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.087820 nm^2, 3 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Half-thickness `h = 0.1562` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (12,12) | armchair | 1.0534 | 0.9493 | 0.148 | 0.3184 | 72 | 4.419 | 0.2305–0.2512 | 1.481 |
| POSCAR_01.vasp | (13,13) | armchair | 1.1412 | 0.8763 | 0.137 | 0.3184 | 78 | 4.595 | 0.2313–0.2505 | 1.494 |
| POSCAR_02.vasp | (15,15) | armchair | 1.3168 | 0.7594 | 0.119 | 0.3184 | 90 | 4.946 | 0.2327–0.2493 | 1.516 |
| POSCAR_03.vasp | (17,17) | armchair | 1.4923 | 0.6701 | 0.105 | 0.3184 | 102 | 5.297 | 0.2337–0.2484 | 1.532 |
| POSCAR_04.vasp | (20,20) | armchair | 1.7557 | 0.5696 | 0.089 | 0.3184 | 120 | 5.824 | 0.2349–0.2473 | 1.551 |
| POSCAR_05.vasp | (24,24) | armchair | 2.1068 | 0.4747 | 0.074 | 0.3184 | 144 | 6.526 | 0.2360–0.2463 | 1.568 |

Curvature spans 0.475–0.949 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **-0.3301** nV.m, lattice-mediated **-0.0395**, total **-0.3696**.

Not Table I of the main text, which is LDA and gives clamped-ion -0.2704 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

## Running it

```sh
cat Mo_sv/POTCAR S/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
sbatch run_vasp
```

`run_vasp` is written by `generate_ci_sets.py` and is deliberately **not** tracked:
`.gitignore` excludes `run_vasp*` because a queue script is site-specific. Re-run the generator
to get it back, and expect to edit the module lines and the partition for your cluster.

`KPOINTS` is `1 1 7`: the tube axis is **c** and the vacuum is along a and b, so only c needs sampling. The same mesh is used for every tube in the set, which is what makes the series comparable — the axial period is identical across it.

## Checking the runs before you believe them

```sh
# A static run never prints 'reached required accuracy' -- that
# is the *ionic* message and there is no ionic loop here. The
# marker for an SCF that met EDIFF is this one:
grep -L 'aborting loop because EDIFF is reached' */OUTCAR

for d in */; do  # nothing moved: this is the clamped-ion condition
  diff <(tail -n +9 $d/POSCAR) <(tail -n +9 $d/CONTCAR) >/dev/null \
    || echo "$d MOVED"
done
```

Then `python examples/analyse_dft_sets.py --clamped` reads `LOCPOT` and `CHGCAR` and fits `p = a/R + c/R^3`. Both observables are computed: Poisson's equation on the CHGCAR, and the step read straight off the `LVHAR` potential. They agreed to 2.9 % (h-BN) and 0.38 % (MoS2) on the sets already run, which is the error bar on the measurement as opposed to on the physics.
