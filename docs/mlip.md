# Machine-learned potentials, and the charge models they are scored with

A universal MLIP gives geometry and nothing else -- no flexoelectric
coefficient. What it is good for is relaxing a structure DFT would take days
over, and the way to decide whether to trust it for a given material is to
score it against DFT you already have. The point-charge probe is the
sensitive instrument for that, which is why the Born-charge machinery lives
on this page rather than with the method.

The probe is **not** a flexoelectric coefficient: see
[*What is a result here*](../README.md#what-is-a-result-here-and-what-is-not).

## Using Born effective charges

Run the flat primitive cell once with `LEPSILON = .TRUE.` (two atoms, a minute
or two), then:

<!-- docs-test: skip needs the OUTCAR of a LEPSILON run, which is not kept in the repository -->

```python
import flexo2d as fx

flat = fx.read_poscar("BEC/POSCAR")
z = fx.born_charges_by_species("BEC/OUTCAR", flat.species)   # {'B': (3,3), ...}
charges = fx.BornCharges(z)                 # hexagonal monolayer
# charges = fx.BornCharges(z, normal_species="Mo")   # trilayer: see below

shell = fx.NeighbourShell("B", "N", cutoff=0.20)
print(fx.tube_flexo(tube_series, charges, shell).report())
```

The harmonic-ripple pipeline that used to consume the same charge model
(`FlexoCalculation`) is retired; it lives in [flexo2d-fem](https://github.com/triphysics/flexo2d-fem) and that
repository's README says why.

`born_charges_by_species` enforces the acoustic sum rule — a translation of the
crystal cannot polarise it, so `Σ_a Z*_a` must vanish, and an uncorrected set
makes every cluster dipole depend on where its origin is put. It warns if the
run misses the rule by more than 0.05 e, which means too few k-points, too low
an `ENCUT`, or an unconverged SCF.

The one thing to get right is the **local normal**, since that is the axis the
tensor is rotated about. It is measured by fitting a plane to each atom's *own
sublattice* — not to its neighbours of all species, because a sublattice of a
layered crystal is planar while a mixed environment need not be. In MoS₂ the
in-plane S–S distance is 0.316 nm and the S–S distance across the layer is
0.313 nm, equal to one percent, so no cutoff separates them: the sulphur
neighbourhood is a trigonal prism and has no normal. Hence `normal_species`,
naming the sublattice that defines the mid-surface. `local_normals` warns when
the fit is not planar enough to mean anything rather than returning noise, so
you find out. For a tube no fitting happens at all — the local normal *is* the
radial direction, which is exact and free.


## Relaxation with a machine-learned potential

A universal MLIP predicts energy, forces and stress and nothing else — there
are no electrons in one, so **no flexoelectric coefficient comes out of it**.
What it buys is geometry, cheaply: relaxed structures that the charge model is
then applied to, at radii and wavelengths DFT cannot reach.

```bash
python examples/validate_mlip.py --backend orb --only hBN
```

That relaxes the same inputs the DFT relaxed, from the same starting
geometry, and scores the answer against the DFT already on disk — geometry,
bending modulus, ripple survival, and `f3131` with the same Born charges.
Useful flags: `--backend mace|orb|uma`, `--model`, `--kind nanotubes|ripples`,
`--max N`, `--fmax` (default 0.005 eV/Å, matching `EDIFFG`), `--threads`.

In your own code:

<!-- docs-test: skip needs ASE and a downloaded MLIP model; examples/validate_mlip.py exercises this path -->

```python
from flexo2d import mlip

mlip.set_threads()                      # see the note below; worth 3x here
calc = mlip.calculator("orb")           # or "mace", "uma"

relaxed = mlip.relax(tube, calc).structure
series  = [r.structure for r in mlip.relax_series(tubes, calc)]

result = fx.tube_flexo(fx.TubeSeries(tubes=series, cells=cells, sheet=sheet),
                       born_charges, scheme)
```

`relax` holds the cell fixed (matching `ISIF = 2`), reports the displacement
with rigid translation removed, and says plainly when it ran out of steps.
Positions cross the nm/Å boundary in exactly one place, `to_ase`/`from_ase`.

### What it writes

Unless you pass `--no-write`, each run leaves a tree shaped like the `dft/`
one beside it, so the same readers work on both:

```
examples/hBN/MLP_orb/
  README.md                        what produced this, and that it is not DFT
  nanotubes/
    POSCAR_00.vasp                 the input
    00.vasp/POSCAR                 the same, beside its result
    00.vasp/CONTCAR                the relaxed geometry
    00.vasp/relax.log              optimiser trajectory: step, energy, fmax
    00.vasp/mlip.json              settings, energy, convergence, and the
                                   deviation from the DFT geometry
    README.md                      the comparison table as it was printed
    summary.json
  ripples/ ...
```

The directory is `MLP_<backend>`, with the model appended when one is named
(`MLP_mace_medium-mpa-0`) — two models of one backend can disagree by more
than the backend choice does, so they must not overwrite each other.
`--outdir` overrides the whole path.

**These files look exactly like VASP output, and that is deliberate** — it is
also the hazard. A relaxed CONTCAR from a machine-learned potential sitting
in a tree of DFT output is a mistake waiting to be made months later, so the
provenance is in the directory name, in a README at every level, in the
comment line of every POSCAR and CONTCAR, and in the JSON. Do not move these
into a `dft/` tree, and do not quote an energy here as a DFT energy: the
absolute scales differ, and only differences within one directory mean
anything.

One wrinkle worth knowing: `roll` builds tubes with species interleaved
(B N B N …) while a POSCAR must group them, so the files are regrouped on
the way out. The POSCAR and CONTCAR written side by side always agree index
for index — that is checked, and is what `analyse_dft_sets.py` requires — and
`mlip.json` records the permutation against the in-memory order so a charge
array built in memory can be mapped onto the files rather than guessed at.

### Validate per material before trusting it

| h-BN | ORB v3 cons. | MACE-MP-0 | MACE-MPA-0 | DFT |
|---|---|---|---|---|
| max \|dr\|, tubes | **0.0006–0.0023 nm** | 0.0077–0.0084 | 0.0040–0.0073 | — |
| bending modulus | 0.878 eV (−4.9 %) | 0.879 eV (−4.9 %) | 1.258 eV (**+36 %**) | 0.924 ± 0.026 |
| ripple retention | **101.0 %** | 100.7 % | **0.3 %** ✗ | 101.0 % |
| `f3131` | **−2.92e−02 (−3.1 %)** | −3.69e−02 (+22 %) | −2.44e−02 (−19 %) | −3.016e−02 e |

| phosphorene | ORB v3 cons. | MACE-MPA-0 | DFT |
|---|---|---|---|
| max \|dr\|, tubes | 0.019–0.027 nm | 0.028–0.090 nm | — |
| bending modulus | 1.292 eV (−6.5 %) | 0.327 ± 0.422 (**−76 %**) | 1.382 ± 0.017 |
| ripple collapse | 0.4 % ✓ | 0.8 % ✓ | 2.0 % |

| MoS₂ | ORB v3 cons. | MACE-MP-0 | DFT |
|---|---|---|---|
| max \|dr\|, tubes | 0.0011–0.0102 nm | 0.0063–0.0137 nm | — |
| bending modulus | 8.496 ± 0.082 eV (−1.9 %) | 5.753 ± 0.207 (**−34 %**) | 8.662 ± 0.097 |
| ripple collapse | 2 % ✓ | 2 % ✓ | 2.0 % |
| `f3131` (Born) | +2.262e−02 (**+6.3 %**) | +3.078e−02 (**+44.6 %**) | +2.129e−02 |

MACE-MP-0's MoS₂ modulus is not merely low: its per-tube value *falls* with R
(6.03 → 5.49 eV) where both DFT and ORB rise (8.54 → 8.78 and 8.38 → 8.59).
The sign of the higher-order curvature term is wrong, which is the energetic
shadow of the same geometry error that puts `f3131` 45 % high.

Four things those tables are there to teach:

- **Energetic validation does not license coefficient use.** ORB and
  MACE-MP-0 give the *identical* bending-modulus error (−4.9 %, three
  figures) and both reproduce the ripple retention — then differ by 25
  percentage points on `f3131`. The coefficient lives in a ~0.01 nm buckling;
  ORB's geometry error is well under that, MACE-MP-0's is the same size as it.
- **A better general-purpose model can be worse here.** MACE-MPA-0 supersedes
  MACE-MP-0 on bulk benchmarks and fails this one badly: on h-BN it puts the
  rippled configuration 0.0007 eV *below* flat, so it has no bending penalty
  at small amplitude and flattens ripples DFT keeps at 101 %.
- **Validation is per material.** ORB is ten times less accurate on puckered
  phosphorene than on flat-walled h-BN, and its error drifts monotonically
  with R (−2.6 % → −3.9 %) — the direction you would want to extrapolate.
  The ranking holds across all three materials — ORB −3.1 %, +6.3 %, n/a
  against MACE +22.4 %, +44.6 %, n/a on h-BN, MoS₂, phosphorene — but the
  size of ORB's error does not: 3 % on h-BN, 6 % on MoS₂. Nothing in the
  energetic checks predicts which.
- **An MLIP can audit a DFT run.** The one MoS₂ tube whose DFT energy and
  density are off-trend, (24,24) at `KPOINTS = 1 1 3`, is also the one tube
  where ORB's relaxed geometry disagrees with DFT by more than 0.005 nm
  (0.0102 nm against 0.0011–0.0046 for the rest) and the only one where ORB's
  energy lands *above* the DFT energy, breaking an otherwise monotone offset
  by 5.1 meV/atom — the same 4.8 meV/atom the 1/R² fit sees. A model smooth
  across a series makes a cheap consistency check on the series.

Phosphorene gets no `f3131` row because its four P Born tensors cancel in
pairs, so `born_charges_by_species` refuses — the guard doing its job.

### Using one as a DFT starting point

Everything above scores an MLIP as a *substitute* for DFT, where the bar is
high because the coefficient lives in a 0.01 nm buckling. There is a second,
much easier use: the relaxed tube series' DFT answer does not depend on where
the relaxation starts, only its *cost* does. So an MLIP pre-relaxation is
free accuracy-wise and buys ionic steps — provided it is the same tube and
the run still converges to the same minimum.

Measured on MoS₂, the one material with rolls, MLIP geometries and a
finished DFT relaxed series all on disk: ORB closes **80-97 %** of the
roll-to-DFT displacement where MACE-MP-0 closes 66-75 %, and that bought
**69 %** of the ionic steps on the tubes whose DFT relaxation ran to a tight
minimum.

#### The gate, before trusting a new element

```sh
python examples/validate_mlip.py --backend orb --sheet --only MoS2 --only WSe2 --only SnS2
```

Three atoms per material. It relaxes the flat primitive cell at fixed cell
and checks the half-thickness `h` against the DFT value, exiting non-zero
past 2 %. `h` is the single free internal coordinate of a 1H or 1T monolayer,
and the tube's internal relaxation is that same chalcogen shell moving -- so
the gate tests the model on exactly the degree of freedom it is about to be
trusted with, at three atoms instead of 144. Include a material the model is
already known to work on, as the calibration: a pass on MoS₂ with a failure
on WSe₂ is the model not knowing tungsten, which is worth finding out for the
price of three atoms.

Run it before seeding anything. A *direct-force* ORB model must not be used
for a bending modulus even where its geometry passes.

#### Seeding, and what it refuses

```sh
python examples/validate_mlip.py --backend orb --only WSe2 --kind nanotubes
python examples/generate_ci_sets.py --only WSe2 --seed-relaxed-from-mlip orb
```

`nanotubes_CI/` is **never** seeded: the rigid roll *is* the clamped-ion
condition, not a starting guess for anything. Only `nanotubes/` is, so every
roll stays on disk byte-identical for comparison.

Four things are checked before anything is written, and a failure in any of
them refuses the whole material: the cell is bit-identical (a free-cell MLIP
run would change the tube's vacuum and axial period), the species and their
order are unchanged, the bond network is still the flat sheet's by the same
neighbour-gap test the rolls pass, and no atom moved further than
`MLIP_SEED_MAX_DR_NM = 0.1` nm. A `PROVENANCE.md` records the backend, the
settings and the per-tube displacement.

**That table is read back, not decoration.** Every gate asks whether the
geometry *could* be that tube relaxed — and the rigid roll passes all of
them, at zero displacement. So a `PROVENANCE.md` left beside POSCARs that
have been reverted to the rolls would be invisible, and the file would then
assert a seeding that is not there. `--check` compares the measured
displacement against the recorded one and says so:

```
!! nanotubes/ records an MLIP seeding but 6 of its POSCARs are not this tube:
   POSCAR_00.vasp: sits 0.0000/0.0000 A (rms/max) from the roll, but
   PROVENANCE.md records 0.4271/0.4506. It IS the rigid roll, so the seeding
   was undone and the provenance now asserts something that is not there.
```

This is the property phosphorene's `(0,11)` never had: its relaxed run
started from a file 0.0081 nm off the roll with no record of why, so nobody
could show it was the same geometry and the tube had to be dropped from the
decomposition. The offsets under seeding are *larger*, not smaller. The
difference is that they are recorded, bounded, checked and reproducible.

#### The control, which is not optional

Seeding also writes `dft/nanotubes_roll_control/`: the tightest tube,
started from the rigid roll, same INCAR and same k-mesh. Compare its
`CONTCAR` with the seeded run's.

The risk is not that the MLIP is imprecise — DFT fixes that. It is that the
MLIP prefers a **different basin**, in which case DFT relaxes faithfully into
it, converges cleanly, and reports a flexovoltage for a structure the
reference never computed. Nothing in the convergence log looks wrong.
Agreement at the `EDIFFG` level means one basin; 0.05 Å or more means two,
and then the whole seeded series is void.

It is written automatically rather than suggested, because a control that has
to be remembered is a control that does not happen.

**1T-SnS₂ is the case to worry about**, since 1T′ is a real distortion and a
wrong basin there would look plausible.

All four controls have now been run. h-BN and WSe₂ agree with their seeded
tubes to 0.002 Å or better. MoS₂ and SnS₂ differ by up to 0.013 Å and
0.020 Å, between the two thresholds. Nearly all of it is a uniform change of
radius rather than a rearrangement within the wall, so neither shows a second
basin, but a tighter `EDIFFG` is what would settle it.

### Two practical notes

**Threads.** `nproc` reports 1 inside some containers while the affinity mask
holds every core, and torch believes `nproc`. `mlip.set_threads()` fixes it,
worth 3× per force call on this machine.

**Precision.** Measured on the (10,10) h-BN tube, single against double
precision differs by 1e−5 eV/Å (ORB) and 4e−5 (MACE) — a hundred times below
the 0.005 eV/Å convergence target. Each backend keeps its author's
recommendation, and `mlip.precision_check()` re-makes that measurement on a
new system rather than inheriting this one. Use a **conservative** ORB model,
never a direct-force one: its forces are not the gradient of its energy, so
an `E` against `1/R²` fit from it is not a bending modulus. `orb_calculator`
refuses them.

`flexo2d.mlip` is the only module needing ASE; `import flexo2d` pulls neither
ase nor torch.
