# Input file builder

flexo2d does not run DFT. What it does is write the inputs -- `POSCAR`,
`INCAR`, `KPOINTS` and a `MANIFEST.md` -- so that a series of calculations is
*internally consistent*, which is the property the whole method rests on. The
clamped-ion and relaxed runs must start from the same structure or their
difference is not relaxation; every tube in a series must share a k-mesh or
the slope against `1/R` is contaminated.

This page covers the six generators. [running.md](running.md) is the shorter
map of all eight scripts.

## The shared contract

Every generator obeys the same three rules.

* **`--check` writes nothing.** It compares what is on disk against what the
  script would produce, byte for byte where that is meaningful, and reports
  every disagreement. Run it after pulling, and before believing a result.
* **A finished run is never silently rewritten.** The input files of a
  completed calculation are the record of what was run. Overwriting them
  would make the result unreproducible, so it is refused; `--force` is
  required and says why.
* **`--only <Material>`** restricts the work to one material.

What a POTCAR should be is *stated* and never shipped: VASP potentials are
licensed by the VASP developers. Each `MANIFEST.md` names the exact PAW the
finished runs used -- `Mo_sv` rather than `Mo`, and so on -- and gives the
`cat` line that builds it from your own installation. A different potential
silently changes the answer.

## `generate_ci_sets.py` -- the main generator

This is the single source for every directory under
`examples/<Material>/dft/`, plus the DFPT runs. One invocation writes, for
each material it is configured for:

| directory | what it is | key INCAR |
|---|---|---|
| `dft/nanotubes_CI/` | the rigid rolls -- **the clamped-ion condition itself** | `NSW = 0`, `IBRION = -1` |
| `dft/nanotubes/` | the same tubes with the ions free | a relaxation |
| `dft/nanotubes_roll_control/` | one tube re-run from the roll, where the relaxed set was MLIP-seeded | as the relaxed set |
| `dft/lattice/` | `E(a)` around the sheet's constant, at the cutoff the cell was relaxed at | `ENCUT = 700`, `EDIFF = 1E-08`, `ISIF = 2` |
| `dft/lattice_encut450/` | the same scan at the production tube cutoff | `ENCUT = 450` |
| `BEC/` | one DFPT run for the in-plane Born charges | `LEPSILON = .TRUE.`, `ENCUT = 520` |
| `BEC_relaxed_cell/` | the same DFPT at the relaxed sheet | as `BEC/` |

```sh
python examples/generate_ci_sets.py --check          # verify, write nothing
python examples/generate_ci_sets.py                  # write everything
python examples/generate_ci_sets.py --only Graphene
```

Running the check on one material:

```
==============================================================================
hBN: 6 tubes, (10,10) to (20,20), armchair, R = 0.693-1.385 nm, 40-80 atoms, h/R <= 0.000
   bond network intact in all 6 (every neighbour gap > 1.15)
   one axial period, 0.2513 nm, so one k-mesh (1 1 7) is right for the whole series
   ...
==============================================================================
checked: every clamped-ion POSCAR matches the relaxed series it will be subtracted from
```

The last line is the point of the script. The clamped-ion POSCARs are
produced by the *same* `tube_series` call with the *same* chiralities as the
relaxed series, so `--check` compares them against
`<Material>/dft/nanotubes/POSCAR_NN.vasp` where that exists and fails if a
single byte differs.

### Why the clamped-ion INCAR looks the way it does

```
ENCUT  =  450          (must match the relaxed runs exactly)
ADDGRID= .TRUE.        (must match -- it sets the FFT grid)
NSW    =  0            ! the ions must NOT move -- that is the whole point
IBRION = -1
LVHAR  = .TRUE.
LCHARG = .TRUE.
```

`NSW = 0` is not an economy. The rigid roll is the affine plate map that the
clamped-ion coefficient is *defined* against -- arc length preserved on the
mirror plane, every other sublattice stretched by `h / R` -- so one SCF on
the unrelaxed tube gives the clamped-ion flexovoltage with no subtraction.
Letting the ions move would compute something else.

`ENCUT` and `ADDGRID` must match the relaxed runs exactly because `φ^LM` is
obtained by **subtracting** two totals. A cutoff mismatch between the two
puts the difference of two basis-set errors into the answer. `LVHAR` and
`LCHARG` are what produce the `LOCPOT` and `CHGCAR` the analysis reads, and
they give two independent routes to the same number.

### One k-mesh per series

The tubes in a series share an axial period, so they share a `KPOINTS`:

```
K-Spacing Value to Generate K-Mesh: 0.060
0
Gamma
 1   1   7
0.0  0.0  0.0
```

The vacuum is along `a` and `b`, so only `c` is sampled. The script asserts
the axial period is identical across the series rather than assuming it, and
prints the period it found. A series with two different meshes in it would
put a sampling difference into the slope against `1/R`.

The flat primitive cells of `lattice/` get a Gamma-centred in-plane mesh
scaled to the cell: `n` divisions along the shorter axis and proportionally
fewer along a longer one, so an anisotropic cell like phosphorene's is not
oversampled by 40 % along `b`.

### The lattice scans

`lattice/` measures the sheet's own equilibrium constant at the cutoff the
cell was relaxed at; `lattice_encut450/` repeats it at the production tube
cutoff. The second exists because the first thing to get right about a new
material is its own equilibrium lattice constant *at your own settings*: the
flexovoltage response to an error in `a` is steep, and two sheets built by
hand before their relaxations existed are what a nine per cent discrepancy
turned out to be.

`EDIFF = 1E-08` rather than `1E-06`, because this is an energy *difference*
of order 1 meV across steps in `a` of a few thousandths of an angstrom.
`ISIF = 2` so the stress tensor is computed and printed -- the residual
in-plane stress from this scan is what
`make_sheet_from_relax.py` later compares a relaxation's stress against.

### `--seed-relaxed-from-mlip`

```sh
python examples/generate_ci_sets.py --seed-relaxed-from-mlip orb --only MoS2
```

Replaces the *relaxed* series' starting POSCARs with MLIP-relaxed geometries,
to cut DFT ionic steps. Only the starting point changes; the answer the DFT
converges to does not depend on it, and its cost does.

**The clamped-ion set is never touched.** The rigid roll is the clamped-ion
condition, not a starting guess for anything.

Seeding is refused for the whole material, writing nothing, unless the cell
is bit-identical to the roll's, the species and their order are unchanged,
every neighbour gap is still above 1.15 so the bond network is still the flat
sheet's, and no atom moved further than the recorded bound. When it is
accepted, a `PROVENANCE.md` goes into the directory saying which backend and
model produced the geometry, and `nanotubes_roll_control/` re-runs one tube
from the plain roll as the check that the seeding did not change which
minimum was found.

## The other generators

### `generate_dft_sets.py`

Matched ripple and nanotube POSCAR sets, so the two deformation routes can be
compared at the same amplitude of curvature. `--check` and `--only` as above.

### `generate_ripples.py`

A rippled deformation series, written out for DFT.

```sh
python examples/generate_ripples.py --amplitudes 0.0 0.2 0.4 --periods 1 --out ripples/
```

| flag | what it does |
|---|---|
| `--amplitudes` | the corrugation amplitudes to write |
| `--periods`, `--nx`, `--ny` | the corrugation and the supercell |
| `--unitcell` | the sheet to start from |
| `--out`, `--xyz` | where to write, and in which format |

Ripples are a diagnostic here, not a route to a coefficient -- see
[features.md](features.md#what-is-a-result-here-and-what-is-not).

### `make_sheet_from_relax.py`

Turns a converged primitive-cell relaxation into the canonical sheet POSCAR
every tube is rolled from. This is the one file an error in which is an error
in every number downstream, and nothing later can detect it.

```sh
python examples/make_sheet_from_relax.py MoS2 hBN --check
python examples/make_sheet_from_relax.py MoS2 hBN
```

It writes nothing unless four gates pass:

1. **The run converged.** The `OUTCAR` must report ionic convergence, and the
   residual in-plane stress must be no larger than the Pulay stress measured
   independently in that material's `lattice/` scan. A relaxation that
   stopped early produces a perfectly well-formed CONTCAR.
2. **Only what is already symmetric is snapped.** In-plane fractional
   coordinates within `--tol` of a rational with denominator ≤ 6 are set to
   it exactly; everything else is left alone and reported. A coordinate
   *outside* the tolerance is never moved -- if the relaxation broke the
   symmetry, that is a result to look at, not noise to round away.
3. **The vacuum is restored without moving an atom.** `ISIF = 4` holds the
   volume, so a cell whose `a` grew comes back with `c` shrunk. Rescaling `c`
   back has to rescale the fractional `z` by the inverse ratio, or the sheet
   silently gets thicker; the Cartesian thickness is asserted unchanged
   afterwards.
4. **`z` is symmetrized about the mirror plane, if there is one.**
