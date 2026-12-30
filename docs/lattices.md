# Lattices: what a cell allows, and what it hides

Commensurability is a property of the lattice rather than a choice, and the
input cell is a bigger hazard than the chirality algebra. This page covers
which `(n, m)` a lattice admits, what `read_sheet` fixes about someone
else's POSCAR, and what to check when applying the package to a material it
has never seen.

## Which chiralities a lattice allows

Commensurability is a property of the lattice, not a choice. A tube needs a
lattice vector exactly perpendicular to `C = n a₁ + m a₂`. Writing
`r₁ = (a₁·a₂)/|a₁|²` and `r₂ = |a₂|²/|a₁|²`, **every** `(n, m)` works if and
only if both are rational — and when they are not, specific families still do.
`tube_candidates(sheet)` enumerates them rather than deducing them, because the
deduction is easy to get wrong:

| lattice | `r₁`, `r₂` | chiralities that work |
|---|---|---|
| hexagonal | `1/2`, `1` | all |
| square | `0`, `1` | all |
| rectangular, `(b/a)²` rational | `0`, `(b/a)²` | all |
| rectangular, otherwise | `0`, irrational | `(n,0)` and `(0,m)` only |
| centred-rectangular (rhombic) | irrational, `1` | `(n,n)` and `(n,−n)` only |
| oblique | irrational, irrational | none |

The rhombic row is the one that catches people: `|a₁| = |a₂|` makes `(1,1)` and
`(1,−1)` perpendicular *at any angle*, so a lattice with an irrational metric
still has two tube directions — its own rectangular axes. `chiral_cell` refuses
per chirality, with the reason, rather than returning a thirty-thousand-atom
approximation.

"All" in the third row is true but not free. Phosphorene as usually tabulated
has `b/a = 1.4`, so `r₂ = 49/25` and every chirality is commensurate — but the
denominator is what sets the axial period, and `(1,1)` needs 74 primitive cells
and a 19.9 nm repeat. `lattice_report` says so, and `tube_candidates` prints
the cell count per direction, so the cost is visible before a DFT campaign is
committed to:

```
     (n,m)      kind  cells     T nm  R/unit nm
     (0,1)     axial      1   0.3300     0.0735
     (1,0)     axial      1   0.4620     0.0525
    (1,-1)    chiral     74  19.8714     0.0904
     (2,1)    chiral    149  28.1971     0.1282
```

Two notes on the mechanics, both of which were bugs before they were notes.
The quantities above are read off the **symmetry** once the lattice has been
classified, not off the lattice vectors: a hexagonal cell written to five or
six significant figures misses `r₁ = 1/2` by more than any sane rational
tolerance, and reporting it as incommensurate would be simply false. And half
the members of each achiral family make `C·a₁` or `C·a₂` vanish *exactly*
— `C·a₁ = 0` for `(1,−2)`, `C·a₂ = 0` for `(2,−1)` — so those tests need a
tolerance that clears file round-off. With a 10⁻¹² threshold, `(2,−1)` came out
at 2 primitive cells and its point-group partner `(1,−2)` at 9 405 023, with an
axial period of 1.2 mm.


## Reading someone else's unit cell

`read_sheet(path)` reads a POSCAR/CONTCAR and then fixes three things that are
invisible in the file and each silently change what `(n, m)` means:

1. **The frame.** The vacuum may be along `a` or `b`, or the sheet tilted out
   of the xy plane. `reorient_sheet` identifies the vacuum from where the atoms
   actually are — not from `pbc`, which `read_poscar` has no way to know and
   always reports as `(True, True, False)`.
2. **Primitivity.** A cell holding two formula units related by a translation
   is a supercell, and indices on its basis are not the conventional ones.
   `primitive_sheet` finds the centring translations from the atoms and divides
   them out.
3. **The setting.** `gauss_reduce` puts the basis in its reduced form, and for
   a hexagonal lattice `standardize_sheet` pins `γ = 60°`, where `(n,0)` is
   zigzag and `(n,n)` armchair. At `γ = 120°` — equally reduced, equally
   common — `(n,n)` is zigzag and armchair is `(n,−n)`, so an index pair copied
   from a paper is a different tube.

**Point 2 is not a corner case, and it cost a day of this project's time.** The
MoS₂ cell first used here was a rectangular setting of the hexagonal lattice: a
centred two-point cell with `b/a = √3`, whose rows alternate in `y`, so the repeat along
`a` spans *two* Mo columns. Slicing out "one column" by eye produces a cell that
tiles into 0.176 nm Mo–S bonds instead of 0.236 nm — and nothing about the
result looks wrong until you count the coordination. That mistake produced a
spurious 13% tube/ripple discrepancy that was reported and then retracted; with
the cell `prepare_sheet` returns, the two routes agree to 0.33%.

The invariant worth knowing: the same crystal handed in rotated, with its
vectors renamed, as a 16-fold supercell, and with a slanted vacuum vector gives
`f_transverse` identical to nine digits. A regression test asserts exactly that.

`lattice_report(sheet)` prints the lot — Bravais type, `a`, `b`, `γ`, whether
the basis is reduced and primitive, the exact metric ratios, and which
chiralities follow:

```
lattice      : hexagonal
  a, b       : 0.31500, 0.31500 nm  (b/a = 1.00000)
  gamma      : 60.000 deg
  cell area  : 0.085931 nm^2, 3 atoms
  primitive  : yes (no centring translation found)
  metric     : r1 = 1/2, r2 = 1
  tubes      : every (n, m) is commensurate
  convention : gamma = 60.0 deg, so (n,0) is zigzag and (n,n) is armchair
```

`examples/nanotubes.py --poscar FILE --candidates` is the command-line form.

## Applying it to another 2D material

Four steps, in this order. Each one is cheap and each one catches a class of
mistake the next one cannot.

1. **Relax its primitive cell, and make the sheet from that.** Run the cell
   at `ISIF = 4` and a high cutoff, then convert the result with
   `examples/make_sheet_from_relax.py`, which gates the run before it writes.
   The sheet's lattice constant must be the material's **own** equilibrium at
   your settings, not a literature value: residual strain moves the answer,
   and for h-BN a +0.358 % compression moved phi^CI by 9 %.
2. **Ask what the lattice allows.** `lattice_report` and `tube_candidates`,
   as above. An oblique lattice admits no commensurate tube at all, and you
   want to know that before writing any inputs.
3. **Add it to the generator.** `MATERIALS` in
   `examples/generate_ci_sets.py` takes a `poscar` and a list of
   `chiralities`; stay on one direction so the axial period, and therefore
   the k-mesh, is the same across the series. Then
   `python examples/generate_ci_sets.py --only <Name> --check` -- it writes
   nothing and reports whether the bond network survives the roll and
   whether the clamped-ion and relaxed sets are the same tubes.
4. **Run the series and extrapolate.** `analyse_dft_sets.py --only <Name>
   --clamped`. The leave-one-out spread it prints is your error bar.

[tutorial-hbn.md](tutorial-hbn.md) walks all four with real output.

**One thing to decide before step 1.** If the material has an internal
coordinate -- a chalcogen height, a pucker -- then `a` is not the only
structural parameter and `ISIF = 4` must be allowed to relax the rest. A
sheet whose internal coordinate is held at a guessed value is wrong in a way
no lattice check can see.

The retired harmonic ripple route had a different recipe, built on
`ripple_series`, a neighbour-shell cutoff and a point-charge model. It lives
in [flexo2d-fem](https://github.com/triphysics/flexo2d-fem), in that
repository's `docs/another-material.md`, together with the reasons it was
retired.
