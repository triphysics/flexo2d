# Tutorial: h-BN from a sheet to a flexovoltage

This is the whole chain on one material. It starts from the h-BN sheet
shipped in `examples/hBN/POSCAR` and ends at the flexovoltage
**phi = -0.2219 nV.m**, split into its clamped-ion and lattice-mediated
parts and scored against the published value.

**What a clone can and cannot run.** Reading the sheet, enumerating the
tubes, taking the clamped-ion / lattice-mediated difference and looking at
the figures all run from a bare clone in seconds. Writing the DFT inputs and
building the POTCAR need a VASP `POTCAR` you supply yourself. Then comes the
DFT itself: six tubes of 40-80 atoms,
twice, which is a few thousand core-hours on a cluster, and its output --
`CHGCAR` and `LOCPOT` grids, about 68 GB -- is far too large to keep in the
repository. So the steps that read DFT output are marked as skipped here,
with the real output of this project's own run pasted beneath, and you
should expect your own numbers to differ in the last digit.

Everything here is h-BN because h-BN is the cleanest case: it is flat and
two-atom, so the lattice constant `a` is the only structural parameter
there is. For a material with an internal coordinate -- the chalcogen height
in MoS2, the pucker in phosphorene -- read [lattices.md](lattices.md) before
you start.

## The sheet, and what the package makes of it

The sheet is the single source of truth for everything downstream. Read it
and ask what it is:

```python
import flexo2d as fx

sheet = fx.read_sheet("examples/hBN/POSCAR")
print(fx.lattice_report(sheet))
```

<!-- docs-test: output -->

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

Three lines of that report matter before you spend any DFT time.

`a = 0.25130 nm` is **this sheet's own relaxed lattice constant**, not a
literature value. It came from `examples/hBN/dft/relax/`, a primitive-cell
relaxation at `ISIF = 4`, converted by
`examples/make_sheet_from_relax.py`. If you are bringing your own material,
relax its primitive cell first and generate the sheet the same way. A sheet
carrying residual strain shifts the answer: h-BN's was +0.358 % compressed
before it was re-rolled, and correcting that moved phi^CI by 9 %.

`primitive : yes` means there is no centring translation hiding in the cell.
`tubes : every (n, m) is commensurate` means the hexagonal lattice admits
every chirality -- which is not true of every lattice, and is the next thing
to check.

## Which tubes this lattice admits

Commensurability is a property of the *direction*, not of the radius. Ask
for the primitive directions:

```python
allowed = fx.tube_candidates(sheet, max_index=4)
print(f"{len(allowed)} primitive directions; the first few:")
for c in allowed[:6]:
    print(f"  ({c.n},{c.m}) {c.kind}: {c.n_cells} primitive cells per period")
```

<!-- docs-test: output -->

```
24 primitive directions; the first few:
  (0,1) zigzag: 2 primitive cells per period
  (1,0) zigzag: 2 primitive cells per period
  (1,-1) zigzag: 2 primitive cells per period
  (1,1) armchair: 2 primitive cells per period
  (1,-2) armchair: 2 primitive cells per period
  (2,-1) armchair: 2 primitive cells per period
```

A hexagonal lattice is the easy case and the list is simply long. A
rectangular lattice with an irrational `(b/a)^2` collapses to `(1,0)` and
`(0,1)`; an oblique one admits nothing at all. Asking this question costs
nothing and can save a campaign.

Pick one direction and vary `n` along it. This series uses armchair
`(n,n)`, six radii from 0.69 to 1.39 nm:

```python
series = fx.tube_series(sheet, [(n, n) for n in (10, 11, 13, 14, 17, 20)])
print(f"{'(n,m)':>8} {'atoms':>7} {'R (nm)':>9} {'1/R (1/nm)':>12} {'kind':>10}")
for cell, tube in zip(series.cells, series.tubes):
    print(f"{f'({cell.n},{cell.m})':>8} {len(tube.positions):>7} "
          f"{cell.radius:9.4f} {1.0 / cell.radius:12.4f} {cell.kind:>10}")
```

<!-- docs-test: output -->

```
   (n,m)   atoms    R (nm)   1/R (1/nm)       kind
 (10,10)      40    0.6927       1.4435   armchair
 (11,11)      44    0.7620       1.3123   armchair
 (13,13)      52    0.9006       1.1104   armchair
 (14,14)      56    0.9698       1.0311   armchair
 (17,17)      68    1.1777       0.8491   armchair
 (20,20)      80    1.3855       0.7218   armchair
```

Why these six. The observable is extrapolated to zero curvature, so the
series has to **span** enough `1/R` for a fit to mean anything -- here a
factor of two -- while staying inside what you can afford. Staying on one
direction keeps the axial period, and therefore the k-mesh, identical across
the whole series: a series that changes the k-mesh partway is comparing two
different calculations. One tube below 0.69 nm would be cheaper still, but
tight tubes break the bond network, and that is checked in the next step.

## Write the DFT inputs

One script writes every set this material needs -- the clamped-ion rolls,
their relaxed counterparts, the lattice scans and the Born-charge run:

```sh
python examples/generate_ci_sets.py --only hBN
```

Run it with `--check` first, and whenever you come back to a campaign. It
writes nothing and verifies everything already on disk:

```sh
python examples/generate_ci_sets.py --only hBN --check
```

```
==============================================================================
hBN: 6 tubes, (10,10) to (20,20), armchair, R = 0.693-1.385 nm, 40-80 atoms, h/R <= 0.000
   bond network intact in all 6 (every neighbour gap > 1.15)
   one axial period, 0.2513 nm, so one k-mesh (1 1 7) is right for the whole series
   ...
   6 finished run directories present (00.vasp..05.vasp)
   ...
==============================================================================
checked: every clamped-ion POSCAR matches the relaxed series it will be subtracted from
```

The last line is the one that matters. phi^CI and phi^total are subtracted
from one another, so they must be the *same tubes*; `--check` compares every
clamped-ion POSCAR byte-for-byte against the relaxed set it will be
subtracted from. `bond network intact` is the geometric gate: roll a sheet
too tightly and bonds cross, which DFT will happily converge and report a
meaningless number for.

What you get, under `examples/hBN/dft/`:

| directory | what it is |
|---|---|
| `nanotubes_CI/` | the six rigid rolls. **The rigid roll is the clamped-ion condition** -- nothing relaxes, so `NSW = 0` |
| `nanotubes/` | the same six tubes with the ions free: this gives the total |
| `lattice/`, `lattice_encut450/` | `E(a)` around the sheet's own constant, at both cutoffs |
| `BEC/`, `BEC_relaxed_cell/` | one `LEPSILON` run for the in-plane Born charges |

`INCAR` carries `LCHARG = .TRUE.` so `CHGCAR` is written, and
`LVHAR = .TRUE.` so `LOCPOT` is too. The second is not redundant: it gives
an independent route to the same number -- see
[checking your own answer](#checking-your-own-answer).

## Build the POTCAR and submit

`POTCAR` is licensed VASP material and is not in this repository. Build it
from your own installation, in the order `POSCAR` lists the species:

```sh
cd examples/hBN/dft/nanotubes_CI/00.vasp
cat $VASP_PP_PATH/potpaw_PBE/B/POTCAR $VASP_PP_PATH/potpaw_PBE/N/POTCAR > POTCAR
```

Then submit all twelve runs the way your cluster wants. Budget a few
thousand core-hours: the clamped-ion set is single-point, the relaxed set is
an ionic relaxation of the same cells.

There is a shortcut for the relaxed half. An MLIP pre-relaxation can cut the
DFT ionic steps substantially, and
`generate_ci_sets.py --seed-relaxed-from-mlip` writes the seeded inputs --
but only after its gates pass. Read [mlip.md](mlip.md) before using it; the
seeding is also what `nanotubes_roll_control/` exists to check.

## The clamped-ion number

With the `nanotubes_CI/` runs finished:

```sh
python examples/analyse_dft_sets.py --only hBN --clamped
```

<!-- docs-test: skip needs the CHGCAR and LOCPOT grids from twelve finished VASP runs, about 68 GB -->

```python
# the same thing from Python, for one tube rather than the whole series
st, grid = fx.read_chgcar("examples/hBN/dft/nanotubes_CI/00.vasp/CHGCAR",
                          pbc=(False, False, True))
m = fx.radial_moment(st, grid, fx.read_zval("POTCAR"))
print(m.report())
```

This project's own run prints:

```
clamped ion (rolled geometry, nothing relaxed)  (6 tubes)
      (n,m)   R (nm)   kappa    dV (V)       phi  phi_LOCPOT  plateau     grid    |Dxy|
    (10,10)   0.6927  1.4435   -0.0816   -0.0565     -0.0559     3.0%  3.3e-04  3.6e-06
    (11,11)   0.7620  1.3123   -0.0715   -0.0545     -0.0549     1.5%  3.2e-04  2.9e-05
    (13,13)   0.9006  1.1104   -0.0601   -0.0541     -0.0534     0.4%  6.6e-05  4.8e-06
    (14,14)   0.9698  1.0311   -0.0537   -0.0521     -0.0528     0.2%  4.4e-04  5.1e-06
    (17,17)   1.1777  0.8491   -0.0446   -0.0525     -0.0517     0.1%  1.2e-04  8.1e-06
    (20,20)   1.3855  0.7218   -0.0373   -0.0516     -0.0510     0.1%  7.4e-04  1.3e-06
  raw phi drifts 9.1% across the series, so the extrapolation is doing the work
  odd fit p = a/R + c/R^3: c = -1.698e-04, max resid 5.5e-05 e/nm, leave-one-out spread on the intercept 2.2%
  -> phi(kappa->0) = -0.0498 nV.m   [LOCPOT route -0.0495, -0.5%]
```

Read the columns right to left. `|Dxy|` is the in-plane dipole, which
symmetry forces to zero and which is therefore a check that the grid was
read correctly, not a result. `grid` is the residual charge the integration
misses. `plateau` is how flat the potential is in the vacuum -- 3 % on the
tightest tube, falling to 0.1 % on the loosest, because the tight tube's
vacuum gap is the smallest. `phi_LOCPOT` is the same flexovoltage read off
the Hartree potential instead of integrated from the charge density; the two
routes agree to 0.5 %.

Then the extrapolation. Raw `phi` drifts 9.1 % across the series, so the
answer is **not** any one tube's value -- it is the `kappa -> 0` intercept of
`p = a/R + c/R^3`. Only odd powers appear, because reversing the curvature
must reverse the polarization. The leave-one-out spread, 2.2 %, is the
honest error bar: drop any one tube and the intercept moves by that much.

## The relaxed series, and the split

The same command also reads `nanotubes/` and reports the total, then the
decomposition:

<!-- docs-test: skip the same twelve runs -->

```python
# phi^LM is obtained by subtraction, which is why writing the inputs
# insisted the two sets are the same tubes
phi_total, phi_ci = -0.2219, -0.0498
print(f"phi^LM = {phi_total - phi_ci:+.4f} nV.m")
```

```
relaxed (the total)  (6 tubes)
      (n,m)   R (nm)   kappa    dV (V)       phi  phi_LOCPOT  plateau     grid    |Dxy|
    (10,10)   0.6948  1.4392   -0.3329   -0.2313     -0.2313     0.6%  8.5e-05  8.3e-05
    (11,11)   0.7640  1.3090   -0.3011   -0.2300     -0.2299     0.3%  2.0e-04  8.7e-05
    (13,13)   0.9024  1.1082   -0.2534   -0.2287     -0.2283     0.1%  1.1e-04  2.9e-05
    (14,14)   0.9715  1.0293   -0.2335   -0.2269     -0.2273     0.1%  1.7e-04  2.2e-04
    (17,17)   1.1793  0.8480   -0.1902   -0.2243     -0.2249     0.0%  8.2e-04  2.4e-04
    (20,20)   1.3869  0.7210   -0.1616   -0.2241     -0.2242     0.0%  2.2e-04  2.9e-04
  raw phi drifts 3.2% across the series, so the extrapolation is doing the work
  odd fit p = a/R + c/R^3: c = -2.598e-04, max resid 6.1e-05 e/nm, leave-one-out spread on the intercept 0.6%
  -> phi(kappa->0) = -0.2219 nV.m   [LOCPOT route -0.2223, +0.2%]

  term                      ours  published     diff
  clamped ion            -0.0498    -0.0502      -1%
  lattice-mediated       -0.1721    -0.1760      -2%   (by subtraction)
  total                  -0.2219    -0.2262      -2%
  clamped-ion share of the total: ours 22%, published 22%
```

That table is the result, and you can reproduce its arithmetic from a clone:

```python
ci, total = -0.0498, -0.2219
lm = total - ci
pub_ci, pub_lm, pub_total = -0.0502, -0.1760, -0.2262
print(f"  {'term':<18}{'ours':>9}{'published':>11}{'diff':>7}")
for label, ours, pub in (("clamped ion", ci, pub_ci),
                         ("lattice-mediated", lm, pub_lm),
                         ("total", total, pub_total)):
    print(f"  {label:<18}{ours:>9.4f}{pub:>11.4f}"
          f"{100 * (abs(ours) - abs(pub)) / abs(pub):>6.0f}%")
print(f"  clamped-ion share: ours {100 * ci / total:.0f}%, "
      f"published {100 * pub_ci / pub_total:.0f}%")
```

<!-- docs-test: output -->

```
  term                   ours  published   diff
  clamped ion         -0.0498    -0.0502    -1%
  lattice-mediated    -0.1721    -0.1760    -2%
  total               -0.2219    -0.2262    -2%
  clamped-ion share: ours 22%, published 22%
```

**Which published values.** Those come from Springolo, Royo & Stengel,
supplement **Table 5**, which is GGA. The main text's Table I is **LDA**
(-0.2009 / -0.0381 / -0.1628). This package computes PBE, so Table 5 is the
like-for-like comparison; scoring against Table I would make the same
calculation look 30 % off when the difference is the functional. See
[validation.md](validation.md).

The lattice-mediated term is four times the clamped-ion one. That is the
physics worth taking away: h-BN's flexoelectric response is dominated by how
the ions move when the sheet bends, not by the electronic response at frozen
geometry.

## The figures

With the runs on disk, `--figures` writes a figure set per material:

```sh
python examples/analyse_dft_sets.py --only hBN --clamped --density --born --figures
```

They are committed, so you can look at them from a clone:

```python
import os

for f in sorted(os.listdir("examples/figures")):
    if f.startswith("hBN_"):
        print(" ", f)
```

<!-- docs-test: output -->

```
  hBN_bending.png
  hBN_born_charges.png
  hBN_density_profile.png
  hBN_f3131.png
  hBN_geometry.png
  hBN_locpot_check.png
  hBN_polarization.png
  hBN_ripple_retention.png
```

The one to read first is the polarization plot: it is the fit of the
clamped-ion and the relaxed series drawn, both routes on the same axes.

![polarization against curvature, both routes](../examples/figures/hBN_polarization.png)

Then the density profile, which is where the package's central trap is
visible. It plots the **running log moment** against radius, and the axis
says `running Lambda_log / N_e`: where that curve ends is the polarization.
The first radial moment, which looks like the natural thing to integrate, is
94 % geometry for h-BN -- a neutral spherical cloud contributes to it at
first order in curvature whether or not it is polarized. That is why
`radial_moment` reports `artifact_fraction`, and why no number in this
package comes from the first moment.

![running log moment against radius](../examples/figures/hBN_density_profile.png)

One caveat about that list: `hBN_locpot_check.png` is committed and is a
genuine figure from an earlier run, but **nothing in the current code writes
it** -- `draw()` in `analyse_dft_sets.py` produces the other seven stems.
Treat it as a record, not as something `--figures` will regenerate.

## Checking your own answer

Four checks, in the order they are worth running.

**The LOCPOT cross-check is free, and you already have it.** `phi_LOCPOT` in
both tables above is the flexovoltage read off the Hartree potential rather
than integrated from the charge density -- two independent routes through
two different VASP outputs. They agree to 0.5 % here. If yours disagree by
more than a few percent, the grid is being read wrong, and no amount of
extrapolation will fix that:

<!-- docs-test: skip needs a LOCPOT from a LVHAR run -->

```python
st, pot = fx.read_locpot("examples/hBN/dft/nanotubes/00.vasp/LOCPOT",
                         pbc=(False, False, True))
print(fx.potential_step(st, pot).report())
```

**Check the series, not the point.** The leave-one-out spread on the
intercept -- 2.2 % clamped-ion, 0.6 % relaxed -- is printed for you. A
series whose spread exceeds the difference you are trying to measure has not
measured it.

**Two numbers this package prints are diagnostics, not coefficients.** The
`f3131` figure and the point-charge probe in `flexo2d.charges` both carry
units of a flexoelectric coefficient and neither is one. The point-charge
model gives h-BN **+0.273 nV.m where the measured flexovoltage is -0.2219**
-- wrong sign -- because bending displaces atoms along the local normal and
couples through `Z*_perp`, which a static charge partition cannot represent.
Quote the flexovoltage.

**Know which convention you are in.** `f3131` in the harmonic convention is
`-2x` the transverse coefficient in the curvature convention, because
`u_zx = (1/2) dU_z/dx`. A factor of two separates two literatures here. See
[method.md](method.md).

## Where to go next

* Another material: [lattices.md](lattices.md) first -- what your cell
  allows and what `read_sheet` quietly fixes -- then
  [structures.md](structures.md) for the geometric traps.
* The full set of results and the limits: [validation.md](validation.md).
* Why the ripple route is not used here:
  [structures.md](structures.md#what-each-deformation-is-for).
