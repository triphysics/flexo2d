# Graphene_armchair — clamped-ion nanotube set

Graphene armchair control, 2 tubes. R = 0.680 and 1.360 nm, which bracket the zigzag
series and match the h-BN radii (0.690, 1.381 nm) to better than 2 %. These tubes are
**metallic**, which is the whole point of running them: they test whether the
flexovoltage of a carbon tube depends on whether its bands cross the Fermi level.
`nkz = 15` not 9, so that 15 x 0.2466 nm = 3.70 nm of axial sampling matches the zigzag
set's 9 x 0.4271 nm = 3.84 nm -- a metal needs at least that, and comparing two
k-meshes would confound the answer.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.24680, 0.24680 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.052750 nm^2, 2 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Half-thickness `h = 0.0000` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (10,10) | armchair | 0.6803 | 1.4699 | 0.000 | 0.2468 | 40 | 3.361 | 0.1422–0.1425 | 1.727 |
| POSCAR_01.vasp | (20,20) | armchair | 1.3607 | 0.7349 | 0.000 | 0.2468 | 80 | 4.721 | 0.1424–0.1425 | 1.731 |

Curvature spans 0.735–1.470 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **-0.1245** nV.m, lattice-mediated **+0.0000**, total **-0.1245**.

Not Table I of the main text, which is LDA and gives clamped-ion -0.1134 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

That lattice-mediated zero is exact, not rounded: graphene's Born charges vanish by
symmetry, so an ionic displacement cannot polarize it at leading order in curvature.
The total *is* the clamped-ion value, which is why this material needs no relaxed
counterpart and why a disagreement here cannot be blamed on ionic relaxation.

## Running it

```sh
cp C/POTCAR POTCAR    # VASP-licensed, never committed, never redistributed
sbatch run_vasp
```

`run_vasp` is written by `generate_ci_sets.py` and is deliberately **not** tracked:
`.gitignore` excludes `run_vasp*` because a queue script is site-specific. Re-run the generator
to get it back, and expect to edit the module lines and the partition for your cluster.

`KPOINTS` is `1 1 15`: the tube axis is **c** and the vacuum is along a and b, so only c needs sampling. The same mesh is used for every tube in the set, which is what makes the series comparable — the axial period is identical across it.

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
