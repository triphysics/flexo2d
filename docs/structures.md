# Generating the input structures

Building the deformation series a DFT campaign consumes: rippled sheets and
nanotubes. The traps here are geometric and silent -- a cell that does not
match its own periodic image gives a wrong coefficient with nothing raised
-- so each one is called out where it bites.

See [lattices.md](lattices.md) for which chiralities a given lattice admits.

## What each deformation is for

**Tubes produce the result. Ripples do not, and cannot.** This is the one
thing to know before reading the rest of this page, and it is stated here
rather than repeated as a disclaimer beside every mention of a ripple.

A nanotube has uniform curvature it cannot relax away: its circumference is
fixed by the chiral indices and the lattice. A ripple is held only by its own
elastic energy, and for most materials that is not enough. Measured on the
DFT sets in this repository, the fraction of an imposed amplitude surviving
an ions-only relaxation is **101 %** for h-BN and **2 %** for MoS₂ and
phosphorene -- the isometric construction shortens the projected cell, so
flattening buys back in-plane strain energy. There is nothing left to measure
a coefficient from.

So ripples earn their place as three other things:

1. **A stability diagnostic.** Whether an imposed corrugation survives is a
   property of the material worth knowing, and it is what ruled the ripple
   route out rather than an assumption that did.
2. **A check on a machine-learned potential.** Retention is one of the three
   tests in [mlip.md](mlip.md), and it is the one that caught MACE-MPA-0
   putting a rippled h-BN configuration *below* flat.
3. **The flat energy reference.** Amplitude zero is the flat sheet in the
   same supercell, which is what a bending modulus is measured against.

Because of that, the ripple constructors live in `flexo2d.build` and are
**not** re-exported at the top level. `flexo2d.isometric_ripple` raises an
error pointing at `flexo2d.build.isometric_ripple` and saying why. The
superseded machinery that did fit coefficients to ripples was split out to
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem), which explains itself at length -- including why the
coefficient it produced is not the observable.

## Generating the input structures

`flexo2d.build` makes the deformation series for you:

```python
from flexo2d import (read_poscar, prepare_sheet, planar_supercell,
                     supercell, write_poscar_series)
from flexo2d.build import ripple_series   # not re-exported: see above

# prepare_sheet first: the file is in the gamma = 120 setting, and (-1, 2)
# is the orthogonal partner of (1, 0) only at gamma = 60. Then the
# rectangular cell -- see point 2 above. Feeding the hexagonal primitive
# cell straight to ripple_series raises rather than quietly being wrong.
sheet  = prepare_sheet(read_poscar("examples/hBN/POSCAR"))
cell   = planar_supercell(sheet, (1, 0), (-1, 2))
flat   = supercell(cell, 8, 1)
series = ripple_series(flat, amplitudes=[0.0, 0.04, 0.08, 0.12, 0.16, 0.20])
write_poscar_series("ripples/", series)     # POSCAR_00.vasp ... then relax IONS ONLY
```

or `python examples/generate_ripples.py --out ripples/`.

Files are written as `POSCAR_<nn>.vasp` — the extension viewers such as VESTA
recognise, with the index zero padded so sorting keeps the series in amplitude
order. The sheet is centred in the vacuum, so it does not straddle the cell
boundary.

The bend is **isometric**: the neutral surface keeps its arc length and the
cell shortens to match. This matters more than it sounds. Adding `A·cos(kx)` to
z without shortening the cell stretches the sheet by
`⟨√(1+(Ak sin u)²)⟩ − 1`, which for the amplitudes used here reaches **+2.2%**
of spurious uniform tensile strain — roughly twenty times the real membrane
strain (−0.11%) and of the opposite sign. It would contaminate the bending
signal with a piezoelectric response.

Periodicity is checked directly: rippling a 1× cell with one period and tiling it
twice reproduces a 2× cell rippled with two periods to 1e-9, and the
neutral-surface arc spacing is uniform to 1e-5 nm *including across the cell
boundary*.

### Amplitude limits

One period of `A·cos(kx)` has arc length of at least its total variation, `4A`,
no matter how far the cell is squeezed. So an isometric ripple only exists while

```
4 · n_periods · A  <  L_flat          (flexo2d.build.max_amplitude)
```

A short cell hits this fast — a 0.55 nm cell caps out at A < 0.14 nm. Past the
bound there is no solution and the cell length collapses to zero; `flexo2d`
refuses with the bound in the message rather than returning a degenerate cell.

A second, usually tighter limit: an offset surface a distance `h` from a curve
of curvature `κ` is only regular while `|h·κ| < 1`. Beyond that the inner
chalcogen layer folds through itself. That is refused too, and a bending strain
above 30% warns — it is far outside the linear response the coefficient is
defined in.

## Nanotubes — the independent route

A tube carries **uniform** curvature, `κ = 1/R`. That removes nearly everything
delicate about the ripple route: no harmonic ansatz, no Fourier fit, no phase to
chase, no amplitude/wavevector confound. The radial polarization is simply
linear in `1/R`, and the slope is the coefficient.

```python
from flexo2d import (read_sheet, lattice_report, tube_series,
                     write_tube_poscars, tube_flexo, FixedCharges,
                     NeighbourShell)

sheet  = read_sheet("examples/MoS2/POSCAR")      # any 2D cell, any orientation
print(lattice_report(sheet))                     # what it is, what it allows
series = tube_series(sheet, [(24, 0), (32, 0), (48, 0), (64, 0)])
write_tube_poscars("tubes/", series)             # POSCAR_00.vasp ...
# ... relax, read the CONTCARs back, then:
print(tube_flexo(series, FixedCharges({"Mo": 1.083, "S": -0.5415}),
                 NeighbourShell("Mo", "S", cutoff=0.30)).report())
```

Use `read_sheet`, not `read_poscar`, when the cell is going to be rolled: see
[Reading someone else's unit cell](lattices.md#reading-someone-elses-unit-cell) below for
why that matters more than it looks.

`chiral_cell` solves `p(C·a₁) + q(C·a₂) = 0` over the integers, so any
chirality works, not just armchair and zigzag — it reproduces the textbook
periods exactly (`(5,5)` → `|T| = a`, `(9,0)` → `|T| = √3a`, `(7,3)` → 158
cells). The roll is the same offset-surface map as `isometric_ripple` with
constant curvature, so the neutral surface keeps its arc length and the walls
stretch and compress as `h/R`.

The ripple route and the tube route were once cross-checked against each
other on this cell and agreed to 0.33 % at rigid ion. That comparison used
the harmonic ripple fit, which is no longer in this package -- it is in
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem), and the table is
in that repository's `docs/ripple-vs-tube.md` with the reading of its third
row. `examples/nanotubes.py` no longer computes it, and says so.

What this package measures on a tube is the flexovoltage, not a coefficient
in either convention; see [method.md](method.md#units-and-the-factor-of-two-convention).

Two things to know:

* **A tube's net dipole is exactly zero** by Cₙ symmetry, so this cannot be read
  from a VASP `LCALCPOL` run or a dipole correction. What is nonzero is the
  radial first moment, which is what `radial_polarization` computes.
* **`Structure.in_plane_area` is the wrong area for a tube** — it returns the
  vacuum box cross-section, an order of magnitude too large. Use
  `tube_surface_area(radius, length)`. A regression test guards this.

