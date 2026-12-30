# Phosphorene_armchair — clamped-ion nanotube set

Phosphorene armchair (0,n): the circumference runs along the armchair axis, so the
sheet curves along armchair and the tube axis is the zigzag direction
(T = 0.330 nm). These are byte-for-byte the geometries `Phosphorene/dft/nanotubes/`
already relaxed, so this set splits that total into clamped-ion and
lattice-mediated parts.

The published split here is `-0.0130` clamped-ion and `-0.0461` lattice-mediated:
**22 % clamped-ion**, the most lattice-dominated entry in Table 1, more so even than
h-BN's 19 %. So this is the set that tests the lattice-mediated machinery, where the
zigzag set tests the electronic one. Do not read a *relative* error off `-0.0130` --
it is smaller than this package's absolute scatter. Read the absolute difference,
and read the CI/LM *ratio*, which is what reproduced well for h-BN and MoS2.

`nkz = 7` against the zigzag set's 5 is not an inconsistency: `7 x 0.330 = 2.310` nm
and `5 x 0.462 = 2.310` nm, so the two series sample the same axial length.

## The sheet

```
lattice      : rectangular
  a, b       : 0.33000, 0.46200 nm  (b/a = 1.40000)
  gamma      : 90.000 deg
  cell area  : 0.152460 nm^2, 4 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 0, r2 = 49/25
  tubes      : every (n, m) is commensurate
               but the metric needs a denominator of 25, so the axial period of a chiral tube is long and its cell has many hundreds of atoms. tube_candidates() prints the cost of each direction.
```

Half-thickness `h = 0.1050` nm.

## Tubes — `POSCAR_NN.vasp`

| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) | atoms | box (nm) | bond range (nm) | gap |
|---|---|---|---|---|---|---|---|---|---|---|
| POSCAR_00.vasp | (0,10) | axial | 0.7353 | 1.3600 | 0.143 | 0.3300 | 40 | 3.681 | 0.2083–0.2365 | 1.392 |
| POSCAR_01.vasp | (0,11) | axial | 0.8088 | 1.2364 | 0.130 | 0.3300 | 44 | 3.828 | 0.2095–0.2351 | 1.403 |
| POSCAR_02.vasp | (0,13) | axial | 0.9559 | 1.0462 | 0.110 | 0.3300 | 52 | 4.122 | 0.2113–0.2331 | 1.416 |
| POSCAR_03.vasp | (0,14) | axial | 1.0294 | 0.9714 | 0.102 | 0.3300 | 56 | 4.269 | 0.2121–0.2323 | 1.421 |
| POSCAR_04.vasp | (0,17) | axial | 1.2500 | 0.8000 | 0.084 | 0.3300 | 68 | 4.710 | 0.2138–0.2304 | 1.432 |
| POSCAR_05.vasp | (0,20) | axial | 1.4706 | 0.6800 | 0.071 | 0.3300 | 80 | 5.151 | 0.2150–0.2292 | 1.440 |

Curvature spans 0.680–1.360 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

## What this set is compared against

Springolo, Royo & Stengel, PRL 127, 216801 (2021), **supplement Table 5 (GGA)**:
clamped-ion **+0.2495** nV.m, lattice-mediated **-0.0105**, total **+0.2390**.

Not Table I of the main text, which is LDA and gives clamped-ion +0.2320 here. This
package computes PBE, so Table 5 is the like-for-like row; comparing against Table I
measures the functional and attributes it to the method, which is what this project
did for months.

## Running it

```sh
cp P/POTCAR POTCAR    # VASP-licensed, never committed, never redistributed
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
