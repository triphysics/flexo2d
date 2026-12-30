# flexo2d documentation

**Given nanotube DFT output for a 2D material, produce its flexovoltage.**

The observable is the electrostatic potential step across the bent sheet's
wall. For a neutral cell with cylindrical symmetry, Poisson's equation gives
`p = eps0 dphi = (1 / 2 pi L) integral rho ln(r/r0) dV` in e/nm, and
`phi = dV R` in nV.m is what the literature tabulates. It needs no charges
assigned to any atom, and it is the only quantity in this package checked
against anything outside it.

## Where to start

New here: [About](about.md) → [Features](features.md) →
[Installation](installation.md) → the [h-BN tutorial](tutorial-hbn.md),
which walks the whole chain on one material. The pages after it are the
reference behind that walkthrough.

Already running it: [Running flexo2d](running.md) for the scripts,
[Input file builder](input-builder.md) for what the generators write.

Applying it to a material this package has not seen:
[Lattices](lattices.md) first, then [Structures](structures.md).

## The pages

| | page | what is in it |
|---|---|---|
| 1 | [About](about.md) | what this is, the observable, licence, version, layout |
| 2 | [Features](features.md) | what it computes, what it refuses, and which printed numbers are **not** results |
| 3 | [Installation](installation.md) | install, the four extras, the MLIP backend, building these pages |
| 4 | [Tutorial: h-BN](tutorial-hbn.md) | **start here.** The shipped sheet to a flexovoltage, step by step |
| 5 | [Running flexo2d](running.md) | the eight scripts, their flags, and which are safe to repeat |
| 6 | [Input file builder](input-builder.md) | what the generators write, and why each INCAR tag is what it is |
| 7 | [The method](method.md) | what is measured and in which convention; the first-radial-moment trap and the factor-of-two trap |
| 8 | [Structures](structures.md) | generating the input sets, and the geometric traps that give a wrong answer silently |
| 9 | [Lattices](lattices.md) | what your unit cell allows, and what `read_sheet` quietly fixes about it |
| 10 | [Machine-learned potentials](mlip.md) | relaxing with an MLIP, the gates to run first, and what seeding refuses |
| 11 | [Validation](validation.md) | what this has been measured against, and the caveats that remain |
| 12 | [Citing](citing.md) | how to cite this package, and the literature it rests on |
| 13 | [API reference](api/index.md) | generated from the docstrings, with a note on which names are settled |

One thing to know before reading any comparison against the published
values: the reference has **two** tables, and they are different
exchange-correlation functionals. Main-text Table I is LDA; Table 5 of the
Supplemental Material is PBE/GGA. This package computes PBE, so Table 5 is
the like-for-like row. Scoring against Table I was the largest error in this
benchmark, and the pages here say which table every number is against.

The runs still outstanding are listed under
[What is not yet run](validation.md#what-is-not-yet-run).

```{toctree}
:hidden:
:numbered:
:maxdepth: 2

about
features
installation
tutorial-hbn
running
input-builder
method
structures
lattices
mlip
validation
citing
api/index
```
