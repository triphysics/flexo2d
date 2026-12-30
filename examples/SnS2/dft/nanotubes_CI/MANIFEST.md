# SnS2 — clamped-ion nanotube set

1T-SnS2, a = 3.7000 A, h = 0.1478 nm. Octahedral, not trigonal prismatic.

**The hard test, and the only one that can falsify the multiplicative reading.**
Three things differ from the heteropolar pair at once, and each is the point:

1. **The sign.** Published GGA `phi^CI = +0.1763` nV.m, where h-BN and MoS2 are both
   negative. Two hypotheses that are indistinguishable on negative values come
   apart here. A multiplicative systematic -- our magnitude 9.2 % too large, sign
   preserved -- predicts `+0.1926`. A systematic that pushes phi toward negative by
   9.2 % of its magnitude predicts `+0.1600`. Those differ by 0.033 nV.m, which is
   20 % and far outside the 0.4-2.9 % that this package's two observables disagree
   by on the same SCF. One run decides it.

2. **The mirror.** 1H-MoS2 and flat h-BN both have `sigma_h`; 1T-SnS2 has inversion
   instead, with no z -> -z mirror at all. Both forbid a dipole in the flat sheet, so
   both are legitimate, but they are different symmetries and the rigid roll places
   its neutral surface on a mirror plane. Phosphorene is the existing precedent for
   an inversion-only sheet and it came out at x1.015, so the machinery handles the
   case -- but phosphorene is also homopolar, so no run so far has had both a
   nonzero Born charge and no `sigma_h`.

3. **The balance.** `+0.1763` clamped-ion against `+0.1467` lattice-mediated: **55 %
   clamped-ion**, the only near-balanced entry in the table, where h-BN is 22 % and
   MoS2 89 %. So the relaxed counterpart here is not a formality; it carries nearly
   half the answer, and it is why `relaxed_set=True` writes it.

Also the most functional-stable row in the reference: LDA `+0.1864` to GGA `+0.1763`
is only `-5.4 %`, against `+31.8 %` for h-BN and `+22.1 %` for MoS2. Whatever this
set measures, it will not be a disguised functional difference.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.37000, 0.37000 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.118559 nm^2, 3 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Half-thickness `h = 0.1478` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (10,10) | armchair | 1.0200 | 0.9804 | 0.145 | 0.3700 | 60 | 4.336 | 0.2464–0.2719 | 1.542 |
| POSCAR_01.vasp | (11,11) | armchair | 1.1220 | 0.8913 | 0.132 | 0.3700 | 66 | 4.540 | 0.2477–0.2708 | 1.560 |
| POSCAR_02.vasp | (13,13) | armchair | 1.3259 | 0.7542 | 0.111 | 0.3700 | 78 | 4.948 | 0.2496–0.2692 | 1.588 |
| POSCAR_03.vasp | (14,14) | armchair | 1.4279 | 0.7003 | 0.104 | 0.3700 | 84 | 5.152 | 0.2504–0.2686 | 1.598 |
| POSCAR_04.vasp | (17,17) | armchair | 1.7339 | 0.5767 | 0.085 | 0.3700 | 102 | 5.764 | 0.2521–0.2671 | 1.624 |
| POSCAR_05.vasp | (20,20) | armchair | 2.0399 | 0.4902 | 0.072 | 0.3700 | 120 | 6.376 | 0.2533–0.2660 | 1.641 |

Curvature spans 0.490–0.980 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **+0.1763** nV.m, lattice-mediated **+0.1467**, total **+0.3229**. The two parts sum to
+0.3230: the reference rounds all three entries independently.

Not Table I of the main text, which is LDA and gives clamped-ion +0.1864 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

## Running it

```sh
cat Sn_d/POTCAR S/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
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
