# How far this has been checked

What this package has been measured against, and what is still open: the
comparison with VASP's own electrostatic potential, the two published
conventions it reproduces, the clamped-ion / lattice-mediated split across
four materials, and the caveats that remain. The four headline figures are in
the [README](../README.md#how-far-it-has-been-checked); this page is where
they come from.

## Validation against the published literature

Two groups have published first-principles transverse flexoelectric
coefficients for these materials, by two different definitions, and they
disagree with each other by more than an order of magnitude. `flexo2d`
reproduces **both**, which is what pins down that the disagreement is the
definition and not the numerics.

**Codony / Kumar et al.** ([arXiv:2010.13899](https://arxiv.org/abs/2010.13899),
fifty monolayers, SPARC/Cyclix) define μ = ∂p_r/∂κ with
p_r = (1/A)∫(r − R_eff)ρ_e dV — the first radial charge moment per sheet area.
That is exactly our *linear* moment:

| | our μ (e) | published (e) | difference |
|---|---|---|---|
| h-BN | 0.206 | 0.20 | 3.0 % |
| MoS₂ | 0.560 | 0.57, 0.58 | −1.7 % |
| phosphorene | 0.329 | 0.31, 0.33 | −0.4 % |

Different code (VASP vs SPARC), different bending construction (explicit
nanotubes vs cyclic symmetry), different pseudopotentials (PAW vs SG15 ONCV),
3–6× different curvature range — same numbers to 3 %.

**Springolo, Royo & Stengel** ([PRL 127, 216801 (2021)](https://arxiv.org/abs/2010.08470),
long-wave DFPT in ABINIT) instead report the **flexovoltage** φ = ΔV·R in
nV·m, where ΔV is the electrostatic potential drop across the bent layer.
That is our *log* moment: φ[nV·m] = a[e]·18.095 with a = −`f3131`/2.

**Which of their tables.** The paper has two. Main-text **Table I is LDA**;
**Table 5 of the Supplemental Material is PBE/GGA**. Everything here is PBE,
so Table 5 is the like-for-like comparison. Scoring against Table I measures
the functional and attributes it to the method, and it is what this page did
until the error was found: their own LDA→PBE changes are +9.8 % (C), +7.5 %
(P zigzag), +31.8 % (BN), +22.1 % (MoS₂), −49.2 % (Si) and a sign flip for
P (armchair) — the same size as the disagreement being measured. Both are
given below so the functional difference stays visible instead of being
absorbed into our error.

| route | h-BN φ (nV·m) | MoS₂ φ (nV·m) |
|---|---|---|
| **log moment, re-rolled sheet (ours)** | **−0.2219** | **−0.3774** |
| published total, **GGA** (Table 5) | −0.2262 | −0.3696 |
| | **−1.9 %** | **+2.1 %** |
| *log moment, as-built sheet (ours)* | *−0.2225* | *−0.3947* (−0.340 at the tightest tube) |
| *the same comparison, as built* | *−2 %* | *+7 %* |
| published clamped-ion, GGA | −0.0502 | −0.3301 |
| published lattice-mediated, GGA | −0.1760 | −0.0395 |
| *published total, LDA (Table I)* | *−0.2009* | *−0.3269* |
| *the same comparison against LDA* | *+11 %* | *+21 %* |
| Born tensor, point charge (ours) | +0.273 | −0.193 |
| linear moment (ours) | −3.73 | −10.14 |

The re-rolled row is the one to quote. Both sheets were built before their
own lattice relaxation existed; rebuilt at their equilibria with the same
INCAR, k-mesh and POTCARs, the totals move to −0.2219 and −0.3774. MoS₂'s
as-built +7 % is mostly the sheet, and what is left is +2.1 %. The as-built
rows stay because every other figure in this file was computed from them.

The MoS₂ figure is the fit over the five tubes with a consistent axial
k-mesh. Running `analyse_dft_sets.py --density` over all six gives −0.372
(+14 %) instead — *closer* to the reference, but only because the
under-converged (24,24) tube pulls the fit, and it is also the tube with the
worst grid error in that table (9.2e−03 against 2.3e−04 to 2.6e−03) and the
one whose φ breaks an otherwise monotone series. The five-tube number is the
one to quote; the agreement improving when a known-bad point is added is
coincidence, not evidence.

Three things follow, and they decide what this package should and should not
report:

1. **The log moment is the right observable, and ours is right.** −2 % and
   +7 % against a rigorous DFPT reference, where that reference itself states
   the direct-nanotube route is *still ~10 % off at its largest tube* and
   converges slowly. We are at the accuracy the method allows, not below it.
   (Against the LDA table these read +11 % and +21 %, and the apparent
   "~10 % method floor" that number seemed to show was the functional.)
2. **The linear moment is an artifact, and this is not our finding.** Stengel
   et al. identified it in 2021, by the same null test we ran independently:
   a layer of well-spaced rare-gas atoms, where "no response should occur, as
   an arbitrary mechanical deformation consists in the trivial displacement of
   non-interacting (and spherically symmetric) neutral atoms". They attribute
   the discrepancy with Codony et al. to "the neglect … of the metric term",
   and note their own values are "almost two orders of magnitude smaller". Our
   artifact fractions — 94 % h-BN, 96 % MoS₂, 99.8 % phosphorene — are the
   same statement measured on our own data.
3. **The point-charge routes do not map onto either term of the correct
   decomposition.** Our Born number is +0.273 nV·m for h-BN where the true
   total is −0.2262 and the lattice-mediated part is −0.1760: wrong sign,
   wrong size. A rigid Born tensor on a bent tube is not the lattice-mediated
   flexoelectric response. These routes stay in the package as a cheap
   geometric diagnostic; they are not a coefficient.

**Phosphorene is resolved in one direction and not the other, and the
distinction is the whole point.** The series this page was written around is
`Phosphorene/dft/nanotubes/`, which is **(0,n)** — the circumference along
armchair. Its extrapolated total is +0.002 nV·m, and it matches neither
published direction. That remains true, and it is the armchair row.

The **zigzag** (n,0) clamped-ion set, added later, gives **+0.2532** nV·m
against the published GGA **+0.2495** — **+1.5 %**, the closest agreement of
any material in this benchmark. So "phosphorene is unresolved" is a statement
about the armchair direction only, and quoting it of phosphorene as a whole
gets the best result in the project backwards.

Why armchair is the hard one, and not an accident of effort: its published
φ^CI is +0.0372 nV·m, *smaller than this package\'s own absolute scatter* of
0.010–0.090, and four of its six tubes have a vacuum plateau 79–140 % of the
potential step. The two observables disagree by −10.4 % there against 0.4–2.9 %
everywhere else. `analyse_dft_sets.py` prints that set as **UNRESOLVED**
rather than as a disagreement with the reference, which is the honest reading
when the signal is below the noise.

## The clamped-ion / lattice-mediated decomposition

The reference reports φ = φ^CI + φ^LM, and the two halves are different
evidence. Comparing only the total cannot say which half a discrepancy lives
in, and the halves trade places: h-BN is 78 % lattice-mediated where MoS₂ is
89 % clamped-ion.

**The rigid roll is the clamped-ion condition**, not an approximation to it.
`tube.roll` maps every atom through one radius about the sheet's mirror
plane, which is the affine plate map φ^CI is defined against — so it needs
one SCF per tube and no subtraction. φ^LM then follows from the relaxed
series by difference. Written by `generate_ci_sets.py`, read by
`analyse_dft_sets.py --clamped`.

### Both halves, both materials, on the re-rolled sheets

| | clamped ion | lattice-mediated | total | CI share |
|---|---|---|---|---|
| **h-BN** ours | −0.0498 | −0.1721 | **−0.2219** | 22 % |
| published GGA | −0.0502 | −0.1760 | −0.2262 | 22 % |
| | −0.8 % | −2.2 % | −1.9 % | |
| **MoS₂** ours | −0.3361 | −0.0413 | **−0.3774** | 89 % |
| published GGA | −0.3301 | −0.0395 | −0.3696 | 89 % |
| | +1.8 % | +4.6 % | +2.1 % | |

**The CI/LM inversion is reproduced exactly**: 22 % against the reference's
own 22 %, 89 % against its 89 %. The reference's sentence is "while the
former dominates in the TMDs, the reverse is true for BN", and both ends of
that reversal come out right, not only the magnitudes.

**Read φ^LM with its propagated error, not its face value.** φ^LM is
`total − ci`, a difference of two fitted intercepts. For MoS₂ the clamped-ion
term is 89 % of the total, so propagating the two leave-one-out spreads
(1.0 % and 0.6 %) leaves φ^LM with **±9.8 %** — its +4.6 % against the
reference is *half its own error bar*. h-BN inverts this: φ^LM is 78 % of its
total, propagating to **±1.0 %**, so h-BN's −2.2 % is the sharper of the two
measurements even though the two percentages look comparable. This asymmetry
is a property of the decomposition, not of the materials' physics, and it is
recorded as `lm_err_pct` in `MEASURED_REROLLED` so a small difference of
large numbers is never read as a measurement.

The relaxed fits are the better ones throughout: leave-one-out spread 0.6 %
for both materials against 2.2 % and 1.0 % on the clamped-ion half, and
two-observable gaps (Poisson on CHGCAR against the LVHAR step) of 0.2 % and
0.5 % at the intercept.

#### What the internal relaxation actually does

Decomposing the roll → relaxed displacement into a **breathing** part (the
mean radius, which moves both sublattices together and so separates no
charge) and a **buckling** part (the shell-minus-centre radial separation,
which is the dipole-active one):

| | breathing | buckling |
|---|---|---|
| h-BN, as-built sheet | 470 → 684 mÅ, *grows* with R | 321.6 → 158.5 mÅ |
| h-BN, re-rolled sheet | 170 → 126 mÅ, *falls* with R | 320.1 → 157.4 mÅ |
| change | 2.8–5.4× smaller | **−0.7 % to +0.1 %** |
| MoS₂, change | −5 % to +70 % | **−0.7 % to +0.8 %** |

Correcting the sheet changes the dipole-active coordinate by **under 1 % in
all twelve tubes** while changing the dipole-neutral one by up to 5×. On the
as-built sheet the breathing *grows* with circumference, because a compressed
sheet relieves its strain in proportion to radius; on the corrected sheet it
*falls* with radius, which is genuine curvature response. So most of what the
as-built relaxed series was relaxing was the sheet error, in a mode φ^LM
cannot see.

φ^LM nonetheless moved **+2.6 %** for h-BN between the two sheets (−0.1677 →
−0.1721), which is 2.8× the ±1.0 % it is good to. The geometry barely moved
where it matters, so **that change is electronic, not geometric**: the same
buckling in a differently strained sheet separates a different amount of
charge. An MLIP pre-screen using fixed point charges predicted −0.2 % and was
refuted by this; it had the geometry right and the polarization wrong by an
order of magnitude. The strain dependence of the Born charges was the obvious
candidate for the residual, **and it has since been measured and ruled out**.
That measurement settles the pre-registered charge hypothesis (13× short) and
only indicates something about the product model (at 1.9 σ). MoS₂'s apparent
+21.5 % is weaker still as a second test — 1.5 σ on its own ±13.9 %, and its
as-built relaxed series ran tubes 02–05 at `EDIFF = 1E-05` and tube 05 at
k-mesh `1 1 3`, and tube 05's internal relaxation came out 835 mÅ against the
re-rolled series' 1420 mÅ, so it under-relaxed.

### Four materials, and they split in two

| | our φ^CI | published, GGA | ratio | in-plane \|Z\*\| | sheet strain |
|---|---|---|---|---|---|
| graphene (zigzag) | −0.1231 | −0.1245 | **×0.989** | 0 exactly | +0.014 % |
| phosphorene (zigzag) | +0.2532 | +0.2495 | **×1.015** | 0 exactly | +0.034 % |
| h-BN | −0.0548 | −0.0502 | **×1.092** | 2.705 | −0.360 % |
| MoS₂ | −0.3607 | −0.3301 | **×1.093** | 0.955 | −0.141 % |

The two sheets whose in-plane Born charges vanish **by symmetry** are
reproduced essentially exactly, and they *bracket* the reference — −1.1 % and
+1.5 %, 2.6 pp apart, which is inside the 2–3 % that two observables on the
same SCF disagree by. They share nothing else: a flat monatomic honeycomb
against a puckered orthorhombic four-atom cell, different roll axes,
flexovoltages of opposite sign.

The two with nonzero charges both sit at **+9.2 %** — +9.2 and +9.3, agreeing
to 0.1 pp while their charges differ by 2.8×.

The zeros are exact, not small. Both materials' atoms form a single symmetry
orbit, so every Z\* tensor is equal and the acoustic sum rule forces each to
vanish. Phosphorene is the instructive case: its *raw* `Z*_xx` is −0.0134 on
all four atoms, which looks like a small real charge, and sums to −0.0536
where the rule demands zero — so every bit of it is numerical error.
`--born` applies the correction before reporting anything, and uncorrected
that number would have been used to explain a 1.5 % error.

A vanishing Born charge is **necessary but not sufficient** for φ^LM = 0:
graphene's published φ^LM is 0.0000 but phosphorene's is −0.0105 (zigzag).
Graphene is flat and has σ_h; phosphorene is puckered and does not, so
bending displaces its sublattices inequivalently and polarizes it with no
static charges to move.

### Measured sheet lattice constants

`--lattice` runs a 7-point E(a) scan around each sheet's own constant and
reports both the energy minimum and the σ = 0 crossing; the gap between them
is the Pulay stress.

| | residual strain | sheet stress | Pulay |
|---|---|---|---|
| graphene | +0.014 % | +0.058 N/m | −1.14 kB |
| phosphorene | +0.034 % (a), −0.082 % (b) | — | −0.01 kB both axes |
| MoS₂ | −0.141 % | −0.243 N/m | −0.05 kB |
| h-BN | −0.360 % | −1.234 N/m | −0.47 kB |

Every row is at **ENCUT 700**, which is the point of running the scan above
the production cutoff. Graphene, h-BN and MoS₂ have since been re-measured at
450 eV as well — see "The production cutoff" below.

MoS₂'s and phosphorene's scans **relax** at every `a`, because the chalcogen
height and the pucker are free internal coordinates: a static scan would
measure a constrained curve whose minimum sits at the wrong `a`, and would
converge perfectly well while doing it. For MoS₂, `dh/da = −0.3316` with `h`
moving 11.94 mÅ across the bracket, so the relaxation was not optional.

One semantic trap worth stating: a **biaxial** scan's slope is E/(1−ν), while
a one-axis scan with the other held gives C_kk = E/(1−ν²). Confusing them is
its own error class.

### The production cutoff

Every sheet here was relaxed at **ENCUT 700** while every tube SCF runs at the
production **450**. So "rolled from the relaxed primitive cell" was a claim
about a cutoff the tubes do not use, and nothing had measured the gap. For a
quantity as insensitive as a bond length that would be pedantry; for this one
it is not, because φ^CI amplifies `a` by a factor of ~28. Both
h-BN and MoS₂ have now been scanned at both cutoffs, in `<mat>/dft/lattice/`
and `<mat>/dft/lattice_encut450/`, each with a `relax_450/` cross-check;
graphene has since been scanned at both cutoffs too.

| | `a` at min E(a) | `a` at σ_xx = 0 | gap |
|---|---|---|---|
| ENCUT 700 | 2.51305 Å | 2.51252 Å | −0.53 mÅ |
| ENCUT 450 | **2.51378 Å** | 2.51103 Å | **−2.75 mÅ** |

Both parabolas fit seven points to a maximum residual of ~3×10⁻⁵ eV.

**The equilibrium moves by +0.73 mÅ, which is +0.029 % in `a`.** The sheet on
disk, `hBN/POSCAR` at 2.51297 Å, therefore sits 0.003 % below the
700 eV equilibrium it came from and 0.032 % below the 450 eV one the tubes
see.

**Propagated to φ^CI, that is −0.9 pp, and the measurement cannot resolve it.**
The sensitivity is measured rather than assumed: re-rolling h-BN from 2.5040 Å
to 2.51297 Å moved its error against the published value from +9.2 % to −0.8 %,
a slope of **−27.9 pp per % in `a`**. Adding the remaining +0.032 % would move
it to about −1.7 % — *further* from the reference, not nearer, since both
sheets sit below their 450 eV equilibrium and compression drives the error
positive. Against the set's own 2.2 % leave-one-out spread on the intercept,
0.9 pp is not a result. **The sheet is final at the precision this method has,
the residual −0.8 % is not a cutoff artifact, and no re-roll is warranted.**
The same holds for MoS₂, for a different reason:
its sulphur PAW puts 450 eV well above the usual `ENCUT ≥ 1.3 × ENMAX`
guideline where nitrogen's puts h-BN below it, and its equilibrium moves
five times less. **The question to ask of a new sheet is what multiple of
`ENMAX` the production cutoff is** — one `grep` per POTCAR.

This is the null result the scan was run to get, and it is what licenses the
standard practice the package follows: **relax the small cell at the high
cutoff, then run the large systems at the production one.** The reason to
relax high is Pulay stress — a scan that changes the cell at fixed cutoff
changes the number of plane waves with it, and the directly-computed stress
carries that offset where the energy curve does not. The table shows the size
of it: the σ = 0 crossing sits 2.75 mÅ from the energy minimum at 450 eV
against 0.53 mÅ at 700, so a cell relaxed to σ = 0 at the production cutoff
would land ~0.11 % small. What was *not* established until now is the other
half of the argument — that the equilibrium geometry itself is cutoff-stable
enough to transport. For h-BN it is, to 0.029 %.


Graphene was scanned at both cutoffs too, and came back null as well: three
materials, three nulls.

### The pre-registered test: WSe₂ and SnS₂

Before these two were run, the +9.2 % clamped-ion excess that h-BN and MoS₂
then shared was used to predict them. The predictions are recorded in
`PREREGISTERED` in `analyse_dft_sets.py` and recomputed from the published
table by the test suite, so they could not be adjusted after the fact.

| material | φ^CI predicted from the excess | measured | published (GGA) | error |
|---|---|---|---|---|
| WSe₂ | −0.4084 | **−0.3784** | −0.3739 | **+1.2 %** |
| SnS₂ | +0.1925 multiplicative, +0.1601 directional | **+0.1746** | +0.1763 | **−1.0 %** |

These are six-tube fits to the charge density, in nV·m, with leave-one-out
spreads of 1.1 % for WSe₂ and 3.5 % for SnS₂. Every prediction made from the
excess missed by 7 % or more. Both sheets are heteropolar and neither shows
it, so it does not belong to heteropolar sheets as a class.

The relaxed series of both were seeded from an MLIP, so each has a control:
the tightest tube relaxed again from the rigid roll. WSe₂'s two tubes agree to
0.002 Å. SnS₂'s differ by up to 0.020 Å, which lies between the 0.005 Å pass
mark and the 0.05 Å fail mark. Nearly all of that is a uniform change of
radius of about 0.2 %, and atoms move at most 0.004 Å around or along the
tube, so it shows no sign of a 1T′ distortion. A tighter `EDIFFG` would settle
it.

### What is not yet run

WSe₂'s relaxed tube `05` has not finished, so its relaxed series has five
tubes where the clamped-ion one has six.

One cheap calculation is outstanding, and it is primitive-cell work, not
tubes. The two that stood here with it have both been run -- graphene's
450 eV scan and h-BN's Born charges at the relaxed cell -- and both came
back null.

* **MoS₂'s Born charges at the relaxed lattice constant.** h-BN's are run
  and settled the question; MoS₂'s `BEC_relaxed_cell/` holds the inputs and
  has not been submitted. It is now a consistency check on the slope, not a
  test of the hypothesis.

## Caveats worth knowing

* **Raw population-analysis charges are noisy.** Per-atom Bader charges leave
  each local unit slightly non-neutral and carry noise comparable to the dipole
  signal; on this dataset they make `f3131` drift by a factor of 5 across the
  series. Neutralise them (`charges.neutralize`) and smooth them
  (`charges.fourier_smooth`) before use, or use averaged charges. Non-neutral
  units are not silently accepted: their dipoles are referred to the unit's own
  centroid and a warning says so.
* **This is a rigid point-charge model.** With `FixedCharges` the polarization
  responds only to ionic displacement; electronic polarizability and charge
  transfer between units are not included. Applied to graphene it returns
  identically zero, because all Bader charges vanish by symmetry — while
  graphene's real flexoelectric response comes entirely from π–σ
  rehybridization. See TODO.md P1/P3.
* **Three numbers this package prints are not coefficients.** The first
  radial moment, the point-charge probe, and anything the retired harmonic
  ripple route produced. The README's
  [*What is a result here*](../README.md#what-is-a-result-here-and-what-is-not)
  says which, and why they are kept anyway.

The caveats specific to the harmonic ripple route -- `e331` being
symmetry-forbidden, the extrapolation-degree sensitivity of `f1111` and
`e111`, and the kinematic character of the in-plane fit parameters -- moved
with that route to
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem), whose
`docs/harmonic-derivation.md` states them beside the derivation they bear on.

## Figures

```
python examples/analyse_dft_sets.py --density --figures
```

writes a set of PNGs to `examples/figures/`. They are checks as much as
pictures, and each one answers a question the tables answer only if you do the
arithmetic yourself:

| figure | what it settles |
|---|---|
| `<name>_polarization.png` | the result. Upper panel: polarization against curvature for every route, all on one axis, in absolute units. Lower panel: each route's `P/κ` against **its own mean**, in percent, so a pure `1/R` response is a flat line. h-BN scatters by ±0.5 %; phosphorene falls monotonically, which is what forced the `a/R + c/R³` fit. The density curve is the **log** moment — the potential step — not the first radial moment. |
| `<name>_ripple_retention.png` | relaxed ripple amplitude against imposed, with the diagonal. This is how the phosphorene collapse was caught: 2% retained at the deepest amplitude against h-BN's 101%. |
| `<name>_bending.png` | strain energy against `1/R²`, with no charges anywhere in it. If the tubes were built wrong, the points do not lie on a line through the origin. |
| `<name>_born_charges.png` | `Z*_∥` and `Z*_⊥` per element beside the Bader charge. The gap between the second bar and the third is why the Bader number overstates `f3131` by 4.11× for h-BN. |
| `<name>_f3131.png` | every route and charge model on one ranked axis with the zero rule, so a sign disagreement is impossible to miss. |
| `<name>_geometry.png` | the deepest ripple (imposed as a line, relaxed as markers) and the tightest tube end-on, both at true aspect ratio. |
| `<name>_density_profile.png` | upper panel: where the valence electrons sit relative to the reference radius, normalized so tubes of different size compare. Lower panel: the log moment accumulated outwards, which **ends on the number the table printed** — the log is applied per grid point before binning, so the bins sum to the moment exactly at any resolution. Binning the electron counts first and taking the log of the bin centre afterwards is biased by 40 % at 240 bins, more than the signal. |

Two things in there are deliberate and worth not undoing. Routes keep their
colour across every figure, so "the blue one" means one thing in all of them.
And curves that coincide exactly — two scalar charge models give the *same*
`P_r/κ`, since `f3131` is linear in the charges — are merged into one labelled
with both names, rather than one hiding under the other and reading as a
series that went missing.

`--theme dark` draws the same figures for a dark surface, stepped for it
rather than inverted.

Everything lives in `flexo2d.plots`, takes plain arrays, and returns a
`matplotlib` figure, so a figure can be rebuilt from saved numbers without
re-reading a CHGCAR. The four per-result panels that the harmonic route's
`mos2.py --figure` drew belong to that route and left with it, to
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem). They were importing nine *private* helpers from this
module across a package boundary; the vendored copy there promotes all nine
to public names, so the split also removed a private-API dependency that any
refactor here would have broken silently.
