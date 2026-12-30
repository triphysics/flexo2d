# Graphene — clamped-ion nanotube set

Graphene, a = 2.4680 A (the sheet in Graphene/POSCAR; lattice/ puts the E(a) minimum at 2.46765 A, so it carries +0.014 % -- see below). Flat, h = 0, monatomic.

**Zigzag, where the other two are armchair, and that is deliberate.** Every armchair
(n,n) carbon tube is metallic -- the band crossing is symmetry-protected and does not
close as R grows -- so its free carriers screen the radial dipole and its kappa -> 0
limit is a 1D metal's flexovoltage, not flat graphene's. A zigzag (n,0) tube with
`n % 3 != 0` is semiconducting, with a gap that falls as 1/R and vanishes in the
same limit the extrapolation takes, so it approaches the flat semimetal from the
insulating side. Every n here is 2 mod 3, one family, no level crossing along the
series. The price is 1.73x the atoms per nm of radius, because the zigzag axial
period is a*sqrt(3) instead of a.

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
| POSCAR_00.vasp | (17,0) | zigzag | 0.6678 | 1.4976 | 0.000 | 0.4275 | 68 | 3.336 | 0.1423–0.1425 | 1.722 |
| POSCAR_01.vasp | (20,0) | zigzag | 0.7856 | 1.2729 | 0.000 | 0.4275 | 80 | 3.571 | 0.1424–0.1425 | 1.725 |
| POSCAR_02.vasp | (23,0) | zigzag | 0.9034 | 1.1069 | 0.000 | 0.4275 | 92 | 3.807 | 0.1424–0.1425 | 1.727 |
| POSCAR_03.vasp | (26,0) | zigzag | 1.0213 | 0.9792 | 0.000 | 0.4275 | 104 | 4.043 | 0.1424–0.1425 | 1.728 |
| POSCAR_04.vasp | (29,0) | zigzag | 1.1391 | 0.8779 | 0.000 | 0.4275 | 116 | 4.278 | 0.1424–0.1425 | 1.729 |
| POSCAR_05.vasp | (32,0) | zigzag | 1.2569 | 0.7956 | 0.000 | 0.4275 | 128 | 4.514 | 0.1424–0.1425 | 1.729 |

Curvature spans 0.796–1.498 /nm, a factor of 1.88. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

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

`KPOINTS` is `1 1 9`: the tube axis is **c** and the vacuum is along a and b, so only c needs sampling. The same mesh is used for every tube in the set, which is what makes the series comparable — the axial period is identical across it.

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
