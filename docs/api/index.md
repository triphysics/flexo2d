# API reference

Generated from the docstrings, which are the authority for behaviour. There
is no hand-written copy of a signature anywhere in these pages, so they
cannot disagree with the code.

| module | what it is for |
|---|---|
| [`flexo2d.density`](density.md) | the observable: the log moment and the potential step |
| [`flexo2d.vasp`](vasp.md) | reading CHGCAR, LOCPOT, OUTCAR and POTCAR |
| [`flexo2d.tube`](tube.md) | rolling a sheet into a nanotube |
| [`flexo2d.lattice`](lattice.md) | working out what someone else's unit cell is |
| [`flexo2d.build`](build.md) | ripple generation |
| [`flexo2d.mlip`](mlip.md) | relaxation with a machine-learned potential |
| [`flexo2d.charges`](charges.md) | charge models for the point-charge probe |
| [`flexo2d.clusters`](clusters.md) | cutting a sheet into neutral local groups |
| [`flexo2d.fields`](fields.md) | the deformation fields a fit is run against |
| [`flexo2d.structure`](structure.md) | the containers: Structure and ConfigSeries |
| [`flexo2d.io`](io.md) | POSCAR, extxyz and npz |
| [`flexo2d.units`](units.md) | internal units, and conversion to SI |
| [`flexo2d.species`](species.md) | atomic masses and reference charge sets |
| [`flexo2d.plots`](plots.md) | every figure |

The superseded harmonic ripple-fitting pipeline is absent because it is no
longer here. It was split out to [flexo2d-fem](https://github.com/triphysics/flexo2d-fem), where it serves as
the analytic benchmark for a C1 finite-element solver -- a verification asset
rather than a retired route kept out of sentiment. The record of why the
harmonic route was abandoned went with it, stated in that repository's README
and pinned by a test. Do not build a coefficient on it.

## What is stable, and what is not

`flexo2d.__all__` lists 54 names. They are not all equally settled, and
a package others install should say so rather than imply that every one is
a promise.

**Settled.** The observable and the readers: `radial_moment`,
`RadialMoment`, `potential_step`, `PotentialStep`, `read_chgcar`,
`read_locpot`, `read_zval`, `Structure`, `ConfigSeries`, `read_poscar`,
`write_poscar`. These have been in use across every result this package has
produced, and are checked against VASP's own electrostatic potential.

**Settled, with a warning attached.** `tube_flexo`, `TubeFlexoResult`,
`radial_polarization`, `BornCharges`, `FixedCharges` and the first radial
moment reached through `RadialMoment.polarization`. The interfaces are
stable; what they return is **not** a flexoelectric coefficient, and the
docstrings say so at length. They are kept because reproducing a published
convention is what pins a disagreement in the literature to the definition
rather than to anybody's numerics.

**Diagnostic, not a route to a coefficient.** `isometric_ripple`,
`ripple_series` and the rest of `flexo2d.build`. Ripple survival is a real
measurement; the harmonic fit that used to turn it into a coefficient is in
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem).

```{toctree}
:hidden:

density
vasp
tube
lattice
build
mlip
charges
clusters
fields
structure
io
units
species
plots
```
