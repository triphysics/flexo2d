# Phosphorene — clamped-ion nanotube set

Phosphorene, a = 3.300 A (zigzag) x b = 4.620 A (armchair), 4 atoms, puckered
with h = 0.105 nm.

**Zigzag (n,0): the circumference runs along the zigzag axis, so the sheet curves
along zigzag and the tube axis is the armchair direction (T = 0.462 nm).** The
published clamped-ion flexovoltage splits by direction and the two values are
nothing like each other -- `+0.2320` nV.m zigzag against `-0.0130` armchair, a factor
of 18 and opposite in sign. Zigzag is the one worth measuring: it is the largest
clamped-ion term in the whole of Table 1 and the only positive one, where armchair
is small enough that this package's own systematic error would swallow it.

That choice also settles a question this project has been carrying. The existing
`nanotubes/` series is `(0,n)` -- circumference along armchair -- and `docs/validation.md`
records its extrapolated total as `+0.002` nV.m against `+0.217` zigzag and `-0.059`
armchair, concluding that it matches *neither* and that phosphorene is unresolved. If
the direction assignment were the problem, this set lands near `+0.232`. If instead
the extrapolation is the problem -- raw `phi` here needs `R >= 9.19` nm for 1 %, far
beyond the 1.37 nm reached -- then this set fails too, and in that case the
leave-one-out spread is the number to report, not the intercept.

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
| POSCAR_00.vasp | (13,0) | axial | 0.6828 | 1.4646 | 0.154 | 0.4620 | 52 | 3.576 | 0.2036–0.2411 | 1.226 |
| POSCAR_01.vasp | (15,0) | axial | 0.7878 | 1.2693 | 0.133 | 0.4620 | 60 | 3.786 | 0.2060–0.2385 | 1.258 |
| POSCAR_02.vasp | (18,0) | axial | 0.9454 | 1.0578 | 0.111 | 0.4620 | 72 | 4.101 | 0.2086–0.2357 | 1.294 |
| POSCAR_03.vasp | (20,0) | axial | 1.0504 | 0.9520 | 0.100 | 0.4620 | 80 | 4.311 | 0.2099–0.2344 | 1.311 |
| POSCAR_04.vasp | (23,0) | axial | 1.2080 | 0.8278 | 0.087 | 0.4620 | 92 | 4.626 | 0.2114–0.2327 | 1.331 |
| POSCAR_05.vasp | (26,0) | axial | 1.3655 | 0.7323 | 0.077 | 0.4620 | 104 | 4.941 | 0.2126–0.2315 | 1.347 |

Curvature spans 0.732–1.465 /nm, a factor of 2.00. `gap` is the ratio of the (n+1)-th to the n-th neighbour distance, minimised over atoms; above 1.15 means the bond network is still the flat sheet's.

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

`KPOINTS` is `1 1 5`: the tube axis is **c** and the vacuum is along a and b, so only c needs sampling. The same mesh is used for every tube in the set, which is what makes the series comparable — the axial period is identical across it.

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
