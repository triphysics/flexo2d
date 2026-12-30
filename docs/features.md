# Features

What flexo2d computes, what each capability needs from you, and what it
refuses to do. The reference for behaviour is the docstrings
([api/index.md](api/index.md)); this page is the map.

## What it computes

| capability | what it needs | where |
|---|---|---|
| **The flexovoltage** of a bent sheet, from the charge density | a nanotube `CHGCAR` and the `POTCAR` it was run with (for `ZVAL`) | `radial_moment`, `flexo2d.density` |
| **The same number off VASP's own potential**, as an independent check | a `LOCPOT` from an `LVHAR = .TRUE.` run | `potential_step` |
| **The coefficient**, by fitting the response against `1/R` | a series of tubes of different radius | `analyse_dft_sets.py --density` |
| **The clamped-ion / lattice-mediated split** | one extra SCF per tube on the rigid roll | `analyse_dft_sets.py --clamped` |
| **In-plane Born charges** | one DFPT (`LEPSILON`) run per material | `analyse_dft_sets.py --born` |
| **Residual strain** in the sheet you rolled from | that material's `lattice/` energy scan | `analyse_dft_sets.py --lattice` |
| **Which tubes a lattice admits**, for any 2D cell | a sheet `POSCAR` | `lattice_report`, `tube_candidates`, `tube_series` |
| **A canonical sheet** from a converged relaxation | a primitive-cell `ISIF = 4` run | `make_sheet_from_relax.py` |
| **Input sets to run**: rigid rolls, relaxed tubes, lattice scans, DFPT | a sheet `POSCAR` | [input-builder.md](input-builder.md) |
| **Machine-learned relaxation**, geometry only | ASE and one backend | [mlip.md](mlip.md) |
| **Figures** for every stage | the DFT output above | `analyse_dft_sets.py --figures` |

The flexovoltage route is pure numpy. matplotlib is needed only for the
figures, ASE and a backend only for the MLIP; `import flexo2d` pulls none of
them. See [installation.md](installation.md).

## What is a result here, and what is not

Only the flexovoltage. Three other numbers are computed and printed, and
**none of them is a coefficient**. They are in the package because each
earns its place as a diagnostic, and each has been mistaken for a result
before:

* **The first radial moment.** Kept for comparison against the
  artifact-dominated definition in the literature.
  `RadialMoment.artifact_fraction` says how much of it is pure geometry:
  94 % for h-BN, 96 % for MoS₂, 99.8 % for phosphorene. A neutral spherical
  charge cloud contributes to it at leading order in curvature.
* **The point-charge probe** (`tube_flexo` with `BornCharges` or
  `FixedCharges`). For h-BN it gives +0.273 nV·m where the truth is −0.2262
  -- wrong sign -- and it matches neither half of the clamped-ion /
  lattice-mediated split. It earns its place as a *geometry* fingerprint: it
  turns ~0.01 nm of buckling into one scalar, which is how one MLIP was
  separated from another when the bending modulus and ripple retention
  agreed to three figures.
* **`f3131`**, the harmonic ripple coefficient. It carries the units of a
  flexoelectric coefficient and it is not a coefficient of the quantity this
  package reports. It is not produced here at all any more: the pipeline
  that fitted it was split out to
  [flexo2d-fem](https://github.com/triphysics/flexo2d-fem), where it is a
  verification asset rather than a measurement. Note the convention trap:
  `f3131 (harmonic) = −2 × f_transverse (curvature)`, because
  `u_zx = ½ ∂U_z/∂x`. [method.md](method.md) has the full statement.

Ripples are the package's control group rather than a route to a number: an
imposed corrugation survives relaxation at 101 % in h-BN and **2 %** in MoS₂
and phosphorene, which is *why* this package is tube-based. They remain
useful as a stability diagnostic, as one of the three checks on a
machine-learned potential, and as the flat energy reference a bending
modulus is measured against -- so they live in `flexo2d.build` and are
deliberately not re-exported at the top level.

## What it refuses to do

A refusal here is a feature: each one marks a place where carrying on
produces a well-formed wrong answer.

* **Overwrite the inputs of a finished run.** `generate_ci_sets.py` treats
  the input files of a completed calculation as the record of what was run.
  `--force` is required, and says so.
* **Write a sheet from a relaxation that did not converge.**
  `make_sheet_from_relax.py` checks ionic convergence and compares the
  residual in-plane stress against the Pulay stress measured independently
  in that material's own `lattice/` scan. It writes nothing unless every
  gate passes.
* **Move a coordinate that is outside its symmetry tolerance.** If the
  relaxation broke a symmetry, that is a result to look at, not noise to
  round away.
* **Seed a clamped-ion set from an MLIP.** The rigid roll *is* the
  clamped-ion condition, so it is never a starting guess.
  `--seed-relaxed-from-mlip` touches only the relaxed series, and refuses
  the whole material if the cell is not bit-identical to the roll's, the
  species order changed, the bond network is not the flat sheet's, or any
  atom moved further than the stated bound.
* **Roll a stack of two sheets.** `roll` maps every atom through one radius,
  which is the physics of bending for a covalent sheet and fiction for two
  van der Waals layers.
* **Build a chirality whose cell would be ruinously long.** `chiral_cell`
  refuses rather than silently returning something unusable.

## What it does not do

* **It does not run DFT.** It writes inputs and reads outputs. VASP is the
  only code supported: the readers are `CHGCAR`, `LOCPOT`, `OUTCAR` and
  `POTCAR`, and the generators write `POSCAR`, `INCAR` and `KPOINTS`.
* **It does not ship the DFT output.** `CHGCAR` and `LOCPOT` files are
  gigabytes; POTCAR files are licensed and not redistributable. The sheets,
  the inputs and the figures are here, and the manifests say how to rebuild
  the rest.
* **It does not assign charges to atoms** for the result. Only the
  point-charge probe does, and that is the diagnostic above.
