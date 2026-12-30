# WSe2 — clamped-ion nanotube set

1H-WSe2, a = 3.3223 A, h = 0.1680 nm. Same structure type as MoS2, same
chiralities, same k-mesh: the only things that change are the two elements.

**The controlled replication.** The published GGA clamped-ion value is `-0.3739` nV.m
(Table 5 of the supplement; the LDA Table I of the main text says `-0.3158`, and using
that was this benchmark's largest error). If the heteropolar excess is the constant
factor the h-BN/MoS2 pair suggests, this set lands at

    phi^CI = -0.3739 x 1.0922 = **-0.4084 nV.m**

and if instead the excess is a property of the particular elements -- a PAW or
pseudopotential artifact, which W_sv with its 14 valence electrons and 5d shell is
the natural place to expose -- it does not. Mo -> W is a much bigger change of
pseudopotential than S -> Se, so a factor that survives here is not an element
effect.

`nkz = 7` matches h-BN's and MoS2's. At T = 3.3223 A that is 2.33 nm of axial
sampling against MoS2's 2.23 nm, so this series is sampled marginally *denser* than
the one it is being compared with -- the safe direction for a difference that is
meant to be read as physics.

No spin-orbit coupling, deliberately: the reference does not include it, and W is
exactly where it would matter most. That makes the comparison like-for-like and
makes this set silent about the real WSe2.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.33223, 0.33223 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.095588 nm^2, 3 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Half-thickness `h = 0.1680` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (12,12) | armchair | 1.0990 | 0.9099 | 0.153 | 0.3322 | 72 | 4.534 | 0.2436–0.2656 | 1.466 |
| POSCAR_01.vasp | (13,13) | armchair | 1.1906 | 0.8399 | 0.141 | 0.3322 | 78 | 4.717 | 0.2445–0.2648 | 1.480 |
| POSCAR_02.vasp | (15,15) | armchair | 1.3738 | 0.7279 | 0.122 | 0.3322 | 90 | 5.084 | 0.2459–0.2636 | 1.501 |
| POSCAR_03.vasp | (17,17) | armchair | 1.5569 | 0.6423 | 0.108 | 0.3322 | 102 | 5.450 | 0.2470–0.2626 | 1.518 |
| POSCAR_04.vasp | (20,20) | armchair | 1.8317 | 0.5459 | 0.092 | 0.3322 | 120 | 5.999 | 0.2482–0.2615 | 1.537 |
| POSCAR_05.vasp | (24,24) | armchair | 2.1980 | 0.4550 | 0.076 | 0.3322 | 144 | 6.732 | 0.2494–0.2604 | 1.554 |

Curvature spans 0.455–0.910 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **-0.3739** nV.m, lattice-mediated **-0.0531**, total **-0.4269**. The two parts sum to
-0.4270: the reference rounds all three entries independently.

Not Table I of the main text, which is LDA and gives clamped-ion -0.3158 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

## Running it

```sh
cat W_sv/POTCAR Se/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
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
