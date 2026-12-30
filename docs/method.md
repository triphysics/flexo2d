# The method, and the units it reports

What this package measures, how it measures it, and the conventions the
numbers carry. The authority for behaviour is the module docstring of
`flexo2d.density`, which carries the full derivation; this page is the
summary you need before reading a result.

## The observable: a potential step across a bent wall

Roll a sheet into a nanotube and its wall carries curvature `kappa = 1/R`
that it cannot relax away, because the circumference is fixed by the chiral
indices and the lattice. Run one self-consistent SCF. The flexoelectric
response is then the electrostatic potential difference between the tube's
axis and the vacuum outside it.

For a neutral cell with cylindrical symmetry Poisson's equation integrates in
closed form, and

```
p = eps0 dphi = (1 / 2 pi L) integral rho(r) ln(r / r0) dV      [e/nm]
phi = dV * R                                                    [nV.m]
```

`phi` is what the literature tabulates. Two properties make this the
observable rather than one candidate among several:

* **No charge is assigned to any atom.** Every other route has to decide how
  much charge belongs to which atom -- a Bader partition, a formal charge, a
  Born tensor -- and that decision is the largest uncertainty in the answer.
  For h-BN, moving from a Bader charge of 1.1 e to the Born `Z*_perp` of
  0.268 e changes the coefficient by a factor of four, and no
  partition-based argument settles which is right.
* **`r0` cancels.** For a neutral cell the reference radius drops out. It is
  chosen as the *geometric* mean of the nuclear radii so that the ion term
  vanishes in closed form, leaving one grid sum rather than a difference of
  two large numbers.

Graphene is the clean demonstration of why a point-charge model cannot
substitute: its Born charges vanish by symmetry, so every point-charge model
predicts exactly zero, and graphene's flexoelectric response is real.

## The trap: the first radial moment

The obvious thing to write down instead is the first radial moment,
`P_r = (1 / 2 pi R L) integral rho (r - r0) dV`. Do not read a coefficient off
it. A neutral, spherically symmetric charge cloud sitting symmetrically about
`r0` contributes to it at **first order in the curvature**, because
`r = R0 + s_r + s_t^2 / 2 R0` -- so most of what it reports is geometry, not
response. With `ln` the two second-order terms cancel and a symmetric cloud
contributes nothing.

`RadialMoment.artifact_fraction` says how much of the first moment is that
artifact: 94 % for h-BN, 96 % for MoS2, 99.8 % for phosphorene. It is
computed and reported anyway, because reproducing the other published
convention is what pins a disagreement in the literature to the definition
rather than to anybody's numerics.

## The pipeline

| step | module | what it does |
|---|---|---|
| 1 | `lattice` | read someone else's cell, work out what it is and which `(n, m)` it admits |
| 2 | `tube` | roll the sheet -- one radius per atom about the mirror plane |
| 3 | `io` | write `POSCAR_<nn>.vasp` for DFT |
| — | *(your DFT)* | one static SCF per tube for the clamped-ion term; an ions-only relaxation for the total |
| 4 | `vasp` | read `CHGCAR`, `LOCPOT`, `OUTCAR`, `POTCAR` back |
| 5 | `density` | **the result**: the log moment, the potential step, and the checks |
| 6 | `plots` | the figures, which are checks as much as pictures |

`examples/analyse_dft_sets.py` drives steps 4-6 over a whole series and fits
`p` against `1/R`; the slope is the coefficient.
[tutorial-hbn.md](tutorial-hbn.md) walks the whole chain on one material.

**The rigid roll is the clamped-ion condition**, not an approximation to it:
`tube.roll` maps every atom through one radius about the mirror plane, which
is the affine plate map the coefficient is defined against. So the
clamped-ion term needs one SCF per tube and no subtraction, and the
lattice-mediated term follows by difference from the relaxed series.

## Units, and the factor-of-two convention

`RadialMoment.polarization_log` is in `e/nm`; `RadialMoment.flexovoltage`
reports `phi = dV * R` in `nV.m`, which is what the published tables use.
`flexo2d.units.to_si` converts.

**Read the convention before comparing with anything.** A coefficient can be
quoted against the curvature `kappa = -d2U_z/dx2`, which is what a nanotube
measures and what much of the literature means, or against `d(u_zx)/dx` with
`u_zx = (1/2) dU_z/dx`, which is what a harmonic ripple fit reports. The two
differ by a fixed factor:

```
f3131 (harmonic convention)  =  -2 * f_transverse (curvature convention)
```

**Half, and of opposite sign.** `TubeFlexoResult` reports both numbers side
by side so the comparison is never implicit; the attribute carrying the
second is `f_modes_convention`, named after `modes.py`, which is **not in
this package** -- it is in
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem), where the
harmonic route lives. This is the classic factor-of-two trap in
flexoelectricity; getting it wrong moves MoS2 between 0.10 and 0.26, and a
tube makes it unmissable because `1/R` is unambiguously a curvature.

## What `ENCUT` to run: two cutoffs, on purpose

The primitive cell is relaxed at
`ENCUT = 700`; every tube and ripple SCF runs at the production
`ENCUT = 450`. Relaxing high is the standard precaution against Pulay
stress: a relaxation that changes the cell at a fixed cutoff changes the
number of plane waves with it, and the directly-computed stress carries
that offset where the energy curve does not. Measured on h-BN, the σ = 0
crossing sits 2.75 mÅ from the minimum of E(a) at 450 eV against 0.53 mÅ
at 700, so a cell relaxed to σ = 0 at the production cutoff would come out
~0.11 % small.

Transporting that geometry down to 450 eV is only sound if the
*equilibrium* is itself cutoff-stable, which is a separate claim and one
this package now checks rather than assumes — because φ^CI amplifies `a` by
about 28 pp of error per 1 % of strain, so the usual "cutoff effects on
geometry are negligible" does not get a free pass here. For h-BN the
equilibrium `a` moves **+0.029 %** between the two cutoffs, which
propagates to 0.9 pp in φ^CI against a 2.2 % leave-one-out spread: below
the resolution, so the practice holds. MoS₂ moves only **+0.0059 %**, five
times less, and the reason is the PAW rather than the structure: 450 eV is
1.74× sulphur's `ENMAX` of 259 eV but only 1.12× nitrogen's 400 eV, so h-BN
runs the production cutoff *below* the usual `ENCUT ≥ 1.3 × ENMAX`
guideline and MoS₂ well above it. **The question to ask of a new sheet is
what multiple of `ENMAX` the production cutoff is** — one `grep` per
POTCAR. See
[validation.md](validation.md#the-production-cutoff).
