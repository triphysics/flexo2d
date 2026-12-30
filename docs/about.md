# About flexo2d

**Given nanotube DFT output for a 2D material, produce its flexovoltage.**

flexo2d turns the charge density of a nanotube DFT run into the
flexoelectric response of the flat sheet it was rolled from. It does not run
the DFT: it builds the input geometries, and it reads what your code wrote
back. Nothing in it is specific to one material -- a new material is a new
sheet, and the package works out which nanotubes that sheet's lattice admits.

## The observable

The electrostatic potential step across the bent sheet's wall. For a neutral
cell with cylindrical symmetry, Poisson's equation gives

```
p = eps0 dphi = (1 / 2 pi L) integral rho ln(r/r0) dV     [e/nm]
phi = dV R                                                 [nV.m]
```

and `phi` in nV.m is what the literature tabulates. It needs no charges
assigned to any atom, and it is the only quantity in this package checked
against anything outside it. [method.md](method.md) derives it; `r0` cancels
for a neutral cell, which is why the arbitrary length in the logarithm does
not matter.

One thing to know before reading any comparison against the published
values: the reference has **two** tables, and they are different
exchange-correlation functionals. Main-text Table I is LDA; Table 5 of the
Supplemental Material is PBE/GGA. This package computes PBE, so Table 5 is
the like-for-like row. Scoring against Table I was the largest error in this
benchmark, and the pages here say which table every number is against.

## Version and stability

Version 0.1.0. This is pre-1.0 and the API is **not** settled;
[api/index.md](api/index.md) says which names are stable and which are
expected to move. There are no releases on an index yet, so the only
installation route is from a checkout -- see
[installation.md](installation.md).

## Licence

BSD 3-Clause, in [`../LICENSE`](../LICENSE).

One thing that licence does **not** cover: VASP POTCAR files are licensed by
the VASP developers and are neither committed here nor redistributable. Every
generated input set carries a `MANIFEST.md` saying how to build the POTCAR it
needs from your own installation, naming the exact PAW the finished runs used
-- `Mo_sv` rather than `Mo`, and so on -- because a different potential
silently changes the answer.

## Author and citation

Tribhuwan Pandey, University of Antwerpen
([ORCID 0000-0002-0373-7716](https://orcid.org/0000-0002-0373-7716)).

[`../CITATION.cff`](../CITATION.cff) holds the machine-readable form.
[citing.md](citing.md) has what to cite -- this package, the work it is
validated against, and the literature it rests on.

## Reporting a problem

Open an issue at [github.com/triphysics/flexo2d/issues](https://github.com/triphysics/flexo2d/issues),
with the command you ran and what it printed. [`../TODO.md`](../TODO.md) lists what is known
to be missing, so a check there may save the message.

## Layout

```
flexo2d/
  density         THE RESULT: the log moment, the potential step, and
                  potential_step() to read the same number off a LOCPOT
  vasp            CHGCAR / LOCPOT / OUTCAR / POTCAR readers
  tube            rolling a sheet into a tube, and the 1/R geometry
  lattice         what someone else's cell is, and which tubes it admits
  build           ripple generation: a stability diagnostic, an MLIP check
                  and the flat energy reference. See structures.md
  mlip            MACE / ORB / UMA relaxation (geometry only)
  plots           every figure
  structure io units species        plumbing
  charges clusters fields           the point-charge probe. NOT a coefficient
  (the superseded harmonic ripple-fitting pipeline was split out to
   flexo2d-fem -- see "The harmonic route" in docs/api/index.md)
data/             mos2_ripple.npz     rippled MoS2 monolayer, 11 amplitudes
examples/         the eight scripts. See running.md
  figures/              where --figures writes
examples/<Material>/
  POSCAR                the sheet, AT ITS OWN RELAXED LATTICE CONSTANT: the
                        single source of truth, re-derivable from dft/relax/
                        with make_sheet_from_relax.py where that run exists
  dft/relax/            the primitive cell relaxed at ISIF = 4, which is what
                        makes POSCAR reproducible rather than historical
  dft/nanotubes_CI/     rigid rolls -- the clamped-ion condition itself
  dft/nanotubes/        the same tubes with the ions free
  dft/nanotubes_roll_control/
                        one tube from the roll, where the relaxed set was
                        seeded from an MLIP
  dft/lattice/          E(a) around the sheet's own constant, at the cutoff
                        the cell was relaxed at (ENCUT 700)
  dft/lattice_encut450/ the same scan at the production tube cutoff, for the
                        three materials whose equilibrium was re-measured
  BEC/                  one LEPSILON run for the in-plane Born charges
  BEC_relaxed_cell/     the same DFPT at the relaxed sheet, for the two
                        materials that were re-rolled
  MLP_<backend>/        MLIP geometries. NEVER mixed into dft/
tests/            synthetic round trip with planted coefficients, the
                  rigid-sphere null test, the LOCPOT gate, periodicity
                  checks on the generator, the lattice invariant that an
                  awkward input cell changes nothing, and a session guard
                  that fails the run if any test writes into examples/
```

## A note on the code examples

Every Python block in these pages is executed by `tests/test_docs.py`,
sharing one namespace per page -- so a page can be read top to bottom and
pasted as you go. Blocks that cannot run, because they need DFT output too
large to keep in the repository, are marked as skipped with the reason.
Where a block is followed by its output, that output is checked too.
