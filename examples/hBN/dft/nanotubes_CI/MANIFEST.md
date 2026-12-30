# hBN — clamped-ion nanotube set

h-BN rolled from its **relaxed** primitive cell:
`a = 2.5130 A`, flat.

This set is the clamped-ion condition itself -- one static SCF per tube on
the rigid roll, no subtraction. It measured `phi^CI = -0.0498 nV.m` against a
published GGA `-0.0502`, **-0.9 %**, inside its own 2.2 % leave-one-out
spread on the intercept.

**It replaced a set rolled from a sheet that was 0.358 % compressed**, the
largest residual strain of any sheet here, which gave `-0.0548` (+9.2 %).
h-BN is the clean half of that test because it is flat and two-atom: both
sites are fixed by symmetry, so `a` is the only structural parameter there
is and the sheet could not have been wrong in any other way. The sensitivity
is severe -- 0.358 % in `a` moved `phi^CI` by 9.2 %, an amplification of 26.

## The sheet

```
lattice      : hexagonal
  a, b       : 0.25130, 0.25130 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.054690 nm^2, 2 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg as given, so (n,0) is zigzag and (n,n) is armchair -- the textbook setting
```

Half-thickness `h = 0.0000` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (10,10) | armchair | 0.6927 | 1.4435 | 0.000 | 0.2513 | 40 | 3.385 | 0.1448–0.1451 | 1.986 |
| POSCAR_01.vasp | (11,11) | armchair | 0.7620 | 1.3123 | 0.000 | 0.2513 | 44 | 3.524 | 0.1449–0.1451 | 1.988 |
| POSCAR_02.vasp | (13,13) | armchair | 0.9006 | 1.1104 | 0.000 | 0.2513 | 52 | 3.801 | 0.1449–0.1451 | 1.991 |
| POSCAR_03.vasp | (14,14) | armchair | 0.9698 | 1.0311 | 0.000 | 0.2513 | 56 | 3.940 | 0.1450–0.1451 | 1.993 |
| POSCAR_04.vasp | (17,17) | armchair | 1.1777 | 0.8491 | 0.000 | 0.2513 | 68 | 4.355 | 0.1450–0.1451 | 1.995 |
| POSCAR_05.vasp | (20,20) | armchair | 1.3855 | 0.7218 | 0.000 | 0.2513 | 80 | 4.771 | 0.1450–0.1451 | 1.996 |

Curvature spans 0.722–1.444 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **-0.0502** nV.m, lattice-mediated **-0.1760**, total **-0.2262**.

Not Table I of the main text, which is LDA and gives clamped-ion -0.0381 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

## Running it

```sh
cat B/POTCAR N/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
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
