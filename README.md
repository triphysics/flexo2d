# flexo2d

**Given nanotube DFT output for a 2D material, produce its flexovoltage.**

The observable is the electrostatic potential step across the bent sheet's
wall. For a neutral cell with cylindrical symmetry, Poisson's equation gives

```
p = ε₀Δφ = (1 / 2πL) ∫ ρ ln(r/r₀) dV        [e/nm]
φ = ΔV · R                                   [nV·m, the units of the literature]
```

No charges are assigned to any atom. Nothing in it is specific to one
material: a new material is a new sheet, and the package works out which
nanotubes its lattice admits.

<!-- docs-test: skip needs CHGCAR/LOCPOT/POTCAR from a DFT run, far too large to keep in the repository -->

```python
import flexo2d as fx

st, grid = fx.read_chgcar("CHGCAR", pbc=(False, False, True))
m = fx.radial_moment(st, grid, fx.read_zval("POTCAR"))
print(m.report())          # potential step, flexovoltage, and the checks

# where a LVHAR run exists, the same number read straight off VASP:
st, pot = fx.read_locpot("LOCPOT", pbc=(False, False, True))
print(fx.potential_step(st, pot).report())
```

Fit `p` against `1/R` across a tube series for the coefficient:

```
python examples/analyse_dft_sets.py --only hBN --density --figures
```

## How far it has been checked

| against | result |
|---|---|
| VASP's own `LVHAR` potential, 6 h-BN tubes | **0.17 %** mean, 0.33 % worst |
| [Springolo, Royo & Stengel, PRL **127**, 216801 (2021)](https://arxiv.org/abs/2010.08470), total flexovoltage | h-BN −0.2219 vs −0.2262 nV·m (**−1.9 %**); MoS₂ −0.3774 vs −0.3696 (**+2.1 %**) |
| the same reference, **clamped-ion** term, four materials | graphene ×0.989, phosphorene zigzag ×1.015, h-BN re-rolled **×0.992**, MoS₂ re-rolled **×1.018** |
| the same reference, **lattice-mediated** term, two materials | h-BN −0.1721 vs −0.1760 (**−2.2 %**); MoS₂ −0.0413 vs −0.0395 (**+4.6 %**) |
| [Kumar, Codony *et al.*, arXiv:2010.13899](https://arxiv.org/abs/2010.13899) — *the artifact-dominated definition*, reproduced on purpose | h-BN 0.206 vs 0.20 e; MoS₂ 0.560 vs 0.57; phosphorene 0.329 vs 0.31–0.33 |

Rows two and three are the result. The fourth is there because reproducing
the *other* published definition to 3 %, with a different code and a
different bending construction, is what pins the order-of-magnitude
disagreement in the literature to the definition rather than to anybody's
numerics — 94 % of that number for h-BN, 96 % for MoS₂ and 99.8 % for
phosphorene is a geometric artifact that a neutral spherical charge cloud
contributes to at leading order in curvature.

> **Which published table.** The reference has two. Its main-text Table I is
> **LDA**; Table 5 of the Supplemental Material is **PBE/GGA**. This package
> computes PBE, so Table 5 is the like-for-like row, and the numbers above
> are against it. Comparing against Table I measures the exchange-correlation
> functional and attributes it to the method — which this project did for
> months, and it was the largest single error in the benchmark. The
> reference's own LDA→PBE changes are +9.8 % (C), +7.5 % (P zigzag), +31.8 %
> (BN), +22.1 % (MoS₂) and −49.2 % (Si), with a sign flip for P (armchair):
> the same size as the disagreement being measured. Against Table I the
> clamped-ion ratios above read ×1.086 / ×1.091 / ×1.438 / ×1.334 instead.

**What the clamped-ion row says.** Splitting our answer the way the reference
splits theirs — six extra single-point SCFs per material, on the rigidly
rolled geometry, which *is* the clamped-ion condition — puts all four
materials inside ±1.8 %. For a long time it did not: h-BN ×1.092 and
MoS₂ ×1.093 — 9.2 % and 9.3 % high, agreeing to 0.1 pp while their Born
charges differ by 2.8×, which looked like a property of the method, and
specifically of heteropolar sheets, the two materials with Z\* ≠ 0.

**It was the sheets.** Both were rolled from primitive cells sitting
−0.36 % and −0.14 % below their own relaxed lattice constant. Re-rolling the
identical six tubes from each material's own relaxed cell — same INCAR, same
k-mesh, same POTCARs, `a` the only changed variable — moved φ^CI from
−0.0548 to −0.0498 for h-BN and from −0.3607 to −0.3361 for MoS₂. The
response is steep: a **+0.358 %** error in `a` cost h-BN **9.2 %** in φ^CI, an
amplification of ≈26, and MoS₂'s is ≈67. So the first thing to get right
about a new material is its own equilibrium lattice constant, at your own
settings — which is what `examples/make_sheet_from_relax.py` is for.

The homopolar/heteropolar split that the +9.2 % seemed to establish does not
survive: all four materials now straddle the reference. Three candidate
*error laws* were tested by prediction and all three are dead, which is why
`MEASURED_CI` in `analyse_dft_sets.py` still holds the as-built values and
the re-rolled ones live in `MEASURED_REROLLED`.

## The clamped-ion / lattice-mediated split

The reference reports φ = φ^CI + φ^LM. Ours splits the same way, and the two
halves are different kinds of evidence: φ^CI is a pure electronic response on
a fixed geometry, φ^LM is what the ions add when they are allowed to move.
Comparing only the total cannot say which half a discrepancy lives in — and
the two trade places between materials, h-BN being 78 % lattice-mediated
where MoS₂ is 89 % clamped-ion.

**The rigid roll is the clamped-ion condition**, not an approximation to it:
`tube.roll` maps every atom through one radius about the mirror plane, which
is the affine plate map the coefficient is defined against. So φ^CI needs one
SCF per tube and no subtraction, and φ^LM follows from the relaxed series.

```sh
python examples/generate_ci_sets.py                  # write every input set
python examples/generate_ci_sets.py --check          # verify, write nothing

python examples/analyse_dft_sets.py --clamped        # phi^CI, and the split
python examples/analyse_dft_sets.py --lattice        # residual sheet strain
python examples/analyse_dft_sets.py --born           # in-plane Born charges
```

`generate_ci_sets.py` is the single source for these directories; it refuses
to rewrite the inputs of a run that has already finished, because those files
are the record of what was run. Each set carries a `MANIFEST.md` saying what
it is for and what it is compared against.

| material | set | status |
|---|---|---|
| graphene | zigzag (n,0), + 2 armchair as a metallicity control | run |
| h-BN | armchair (n,n) | run |
| MoS₂ | armchair (n,n) | run |
| phosphorene | zigzag (n,0) **and** armchair (0,n) — the two differ 6.7× | run |
| WSe₂, SnS₂ | armchair (n,n) | run |

The last row was a pre-registered test: its predictions were recorded before
the runs existed, and `tests/test_ci_sets.py` recomputes them from the
published table so they cannot drift. It refuted them.

| material | φ^CI predicted from the +9.2 % excess | measured | published | error |
|---|---|---|---|---|
| WSe₂ | −0.4084 | **−0.3784** | −0.3739 | **+1.2 %** |
| SnS₂ | +0.1925 multiplicative, +0.1601 directional | **+0.1746** | +0.1763 | **−1.0 %** |

Both materials are heteropolar and neither carries the excess, so it was not
a property of heteropolar sheets. Both were rolled from their own relaxed
cells, which fits the explanation above.

## What is a result here, and what is not

Only the flexovoltage. Two other things are computed and reported, and
neither is a coefficient:

- **The first radial moment** — kept for the comparison above.
  `RadialMoment.artifact_fraction` says how much of it is geometry.
- **The point-charge probe** (`tube_flexo` with `BornCharges` or
  `FixedCharges`) — for h-BN it gives +0.273 nV·m where the truth is −0.2262,
  wrong sign, and it matches neither term of the clamped-ion /
  lattice-mediated decomposition (−0.0502 and −0.1760). It earns its place as a *geometry*
  fingerprint: it turns ~0.01 nm of buckling into one scalar, which is how
  ORB (−3.1 %) was separated from MACE-MP-0 (+22.4 %) on h-BN when the
  bending modulus and ripple retention agreed to three figures.

Ripples are the third, and they are the package's control group: an imposed
corrugation survives relaxation at 101 % in h-BN and **2 %** in MoS₂ and
phosphorene, which is *why* this package is tube-based rather than an
assumption that it should be. They remain useful as a stability diagnostic,
as one of the three checks on a machine-learned potential, and as the flat
energy reference a bending modulus is measured against — so they live in
`flexo2d.build` and are deliberately not re-exported at the top level.
[docs/structures.md](docs/structures.md#what-each-deformation-is-for) has the
reasoning; the harmonic pipeline that used to fit coefficients to them was
split out to [flexo2d-fem](https://github.com/triphysics/flexo2d-fem).

## Documentation

[docs/index.md](docs/index.md) is the front door and gives the whole
thirteen-section spine. The short path: [what this
is](docs/about.md) → [what it can and cannot
do](docs/features.md) → [install it](docs/installation.md) → [the h-BN
tutorial](docs/tutorial-hbn.md), which walks the whole chain on one
material.

| page | what is in it |
|---|---|
| [docs/about.md](docs/about.md) | what this is, the observable, licence, version, layout |
| [docs/features.md](docs/features.md) | what it computes, what it refuses, and which printed numbers are **not** results |
| [docs/installation.md](docs/installation.md) | install, the four extras, the MLIP backend, building the pages |
| [docs/tutorial-hbn.md](docs/tutorial-hbn.md) | **start here**: h-BN from the shipped sheet to a flexovoltage, step by step |
| [docs/running.md](docs/running.md) | the eight scripts, their flags, and which are safe to repeat |
| [docs/input-builder.md](docs/input-builder.md) | what the generators write, and why each INCAR tag is what it is |
| [docs/method.md](docs/method.md) | the observable, the pipeline, units and sign conventions |
| [docs/structures.md](docs/structures.md) | generating ripple and nanotube input sets |
| [docs/lattices.md](docs/lattices.md) | which chiralities a lattice allows; reading someone else's cell |
| [docs/mlip.md](docs/mlip.md) | machine-learned relaxation, and the charge models that score it |
| [docs/validation.md](docs/validation.md) | every check, in full, and the caveats that remain |
| [docs/citing.md](docs/citing.md) | how to cite this package, and the literature it rests on |

The same pages, with the API reference, are online at
[flexo2d.readthedocs.io](https://flexo2d.readthedocs.io).

The API reference is the docstrings, which are the authority for behaviour;
`flexo2d.density` carries the derivation of the observable.

## Install and test

Needs Python 3.9+ and numpy, and nothing else: the flexovoltage route is pure
numpy. matplotlib is only for plotting, and ASE plus one of mace-torch /
orb-models / fairchem-core only for `flexo2d.mlip`. sympy is no longer needed
at all: nothing here solves symbolically since the harmonic pipeline left.

```
git clone https://github.com/triphysics/flexo2d.git
cd flexo2d
pip install -e '.[test]'
pytest tests -q
```

`pip install -e .` alone installs the package but not pytest, so the second
line would not run. The other extras are `plotting` (matplotlib), `mlip` (ASE,
plus one backend of your own choosing) and `docs`.
[docs/installation.md](docs/installation.md) has the full treatment.

## Licence

BSD 3-Clause — see [LICENSE](LICENSE). The retired harmonic pipeline, split
out to [flexo2d-fem](https://github.com/triphysics/flexo2d-fem), carries the
same licence.

One thing this licence does **not** cover: VASP POTCAR files are licensed by
the VASP developers and are neither committed here nor redistributable. Every
manifest tells you how to build the one it needs from your own installation,
naming the exact PAW the finished runs used — `Mo_sv` rather than `Mo`, and so
on — because a different potential silently changes the answer.

## Citation

[CITATION.cff](CITATION.cff) has the machine-readable form; GitHub renders it
as a "Cite this repository" button. If you use this package, please also cite
the work it is validated against:

> M. Springolo, M. Royo and M. Stengel, *Direct and converse flexoelectricity
> in two-dimensional materials*, Phys. Rev. Lett. **127**, 216801 (2021).
> [doi:10.1103/PhysRevLett.127.216801](https://doi.org/10.1103/PhysRevLett.127.216801)

The comparisons in this repository use that paper's **supplement Table 5
(GGA)**, not main-text Table I, which is LDA. Confusing the two is worth a
few per cent and is the kind of misquote that survives because it looks right.
The in-plane block is M. Springolo, M. Royo and M. Stengel, *In-plane
flexoelectricity in two-dimensional D3d crystals*, Phys. Rev. Lett. **131**,
236203 (2023).

[docs/citing.md](docs/citing.md) has the BibTeX, and an entry into the wider
literature -- the bulk flexoelectricity theory this rests on, and the
2D/nanotube-curvature line it belongs to.
