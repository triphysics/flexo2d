<!-- historical-record-banner -->
> **This is a finished record, not a description of the tree as it stands.**
> These runs are centred on a = 3.1800 A, the superseded sheet, now in example_old_cell_not_relaxed/
> Everything below was written when that sheet was `examples/MoS2/POSCAR`; it is
> now the relaxed cell, and re-rolling from it moved h-BN's clamped-ion error from
> +9.2 % to -0.8 % and MoS2's from +9.3 % to +1.8 %. The scan itself stands: its
> `E(a)` minimum is what the relaxed sheet was taken from.

# MoS2 — lattice constant check

Total energy and stress against `a` with the ions relaxed inside each fixed cell, around the **3.1800 A** that
`examples/MoS2/POSCAR` gives. 7 runs, a couple of atoms each, and a few minutes apiece because each one relaxes.

## What this one was for, and what it found

**The strain model is dead, and this directory is part of what killed it.**

The model: a common method offset plus a strain-driven part. Curvature breaks the
sheet's mirror plane, so a strain held constant across a series enters the
flexovoltage at *first order in curvature* — algebraically indistinguishable from the
coefficient itself, and it survives the `kappa -> 0` extrapolation. A real mechanism,
and the leading suspect for years.

Against the correct (GGA) reference the four measured sheets are:

| | residual strain | `phi^CI` error |
|---|---|---|
| graphene | `+0.014 %` | `-1.1 %` |
| phosphorene (zigzag) | `+0.034 %` / `-0.082 %` | `+1.5 %` |
| MoS2 | `-0.141 %` | `+9.3 %` |
| h-BN | `-0.360 %` | `+9.2 %` |

One strain sensitivity has to fit all of that, and the pairs demand:

| pair | pp of error per 1 % compression |
|---|---|
| graphene -> MoS2 | **+67** |
| MoS2 -> h-BN | **-0.5** |
| graphene -> h-BN | +28 |

Not a factor of 3.4, which is how this read against the LDA table — **the sign
changes**, and the one pair that varies strain most needs a sensitivity of essentially
zero. h-BN is **2.6x more compressed** than MoS2 and its error is 0.1 pp *lower*. Across
all four, `|strain|` spans **26x** while the error takes exactly two values.

**What this directory contributed.** `E(a)` minimum at **3.18448 A**, so the sheet at
3.1800 A carries **`-0.141 %` strain and `-0.243 N/m`**. The relaxation was not
optional: `dh/da = -0.3316` with `h` moving 11.94 mA across the bracket, so a static
scan would have found a constrained minimum at the wrong `a` and converged perfectly
well doing it.

It also killed the model by a **failed prediction**, which is the part worth keeping as
method rather than as arithmetic. The two-parameter model, fitted on graphene and
h-BN, pre-registered this sheet at `-0.25 %` compression — an equilibrium near
3.1881 A — and it measured `-0.141 %`, 1.8x less. Those fitted ratios were LDA-era
(`x1.438` h-BN, `x1.334` MoS2, `+8.7 %` graphene), so the prediction is a historical
artifact of the wrong published table; what made it count is that it was on record
before the scan ran. Under the right table the model dies without it, on the
heteropolar pair alone.

**What the error does order by.** Not a slope in anything — a category:

| | in-plane `|Z*|` | strain | `phi^CI` error |
|---|---|---|---|
| graphene | 0, exact by symmetry | `+0.014 %` | `-1.1 %` |
| phosphorene (zigzag) | 0, exact by symmetry | `+0.034 %` | `+1.5 %` |
| MoS2 | `0.95489` (`MoS2/BEC/OUTCAR`) | `-0.141 %` | `+9.3 %` |
| h-BN | `2.70547` (`hBN/BEC/OUTCAR`) | `-0.360 %` | `+9.2 %` |

The two sheets with `Z* = 0` **bracket** the reference, 2.6 pp apart. The two with
`Z* != 0` agree to **0.1 pp** while their charges differ **2.8x** — so it is not linear
in `|Z*|` either: per unit charge the error is 9.7 for MoS2 against 3.4 for h-BN, and
fitting the law on MoS2 predicts h-BN at 26.0 % against 9.2 % measured. What survives
is homopolar against heteropolar. `analyse_dft_sets.py --born` prints the arithmetic.

## Why

h-BN's flat sheet is the known bad case, and the point of a scan like this one is to
measure that rather than infer it. `examples/hBN/dft/lattice/` has now done so: its
`E(a)` minimum is at **2.51304 A** while `examples/hBN/POSCAR` sits at 2.5040 A, so that
sheet is **compressed by -0.360 %** and carries **-1.234 N/m**.

The inferred number it replaces was -0.282 % / -0.966 N/m, read off `sigma_xx = +4.82844 kB`
in `hBN/dft/ripples/00.vasp` at ENCUT 450. In VASP's convention a positive stress is a
*pressure* — the cell is compressed and pushes outward — so the sign was right, and `a =
2.504` A sitting below the PBE equilibrium is what it has to mean. But the magnitude was
**under**-stated by 22 %: the scan reports +6.0148 kB at the same `a`. That +1.19 kB gap
mixes the 450 eV Pulay stress with a 3.4x coarser b-mesh in a 5*sqrt(3) ripple supercell,
and `INCAR_encut450` here is what separates them. Note which way it went: the scan this
file's earlier version expected might *weaken* the lead found the sheet more compressed,
not less.

Every tube rolled from that sheet inherits the strain along its axis. A strain that
does **not** vanish as `kappa -> 0` survives the extrapolation, so it is a candidate for
the offset against the published flexovoltages — and a sheet is only a clean test of
the clamped-ion term if it does not carry one. "Relaxed" is a claim about some
particular cutoff, POTCAR and k-mesh, and those may not be these, so this directory
measures it instead of assuming it.

| file | a (A) | offset |
|---|---|---|
| POSCAR_00.vasp | 3.1620 | -0.566% |
| POSCAR_01.vasp | 3.1680 | -0.377% |
| POSCAR_02.vasp | 3.1740 | -0.189% |
| POSCAR_03.vasp | 3.1800 | +0.000% |
| POSCAR_04.vasp | 3.1860 | +0.189% |
| POSCAR_05.vasp | 3.1920 | +0.377% |
| POSCAR_06.vasp | 3.1980 | +0.566% |

Each cell is the sheet POSCAR with its in-plane vectors scaled and nothing else
touched — same basis, same vacuum, same atom order. `EDIFF = 1E-08`, because what is
wanted is a difference of order 1 meV between neighbouring points, not an absolute
energy.

### The ions relax, and they have to

This is the one scan in the project that is not static, and the difference matters.
In h-BN and graphene every site is pinned by symmetry in a 2-atom cell, so `E(a)` at
`NSW = 0` is already the Born-Oppenheimer curve. In 1H-MoS2 the S height above the
Mo plane is a **free internal coordinate**, and it moves when `a` moves. Holding it at
its value for the wrong `a` would measure the energy of a *constrained* cell, whose
minimum sits off by however strongly the two coordinates are coupled — and it would do
so silently, because such a run converges perfectly well.

The fix is not a 2D scan over `(a, z_S)`. `ISIF = 2` holds the cell exactly as given and
relaxes the ions inside it, which is precisely the constrained minimisation
`E(a) = min_z E(a, z)` that the curve is supposed to be. Symmetry does the rest: `ISYM`
leaves Mo at the origin and keeps the two S mirror images together, so the only
coordinate with anywhere to go is the one that should move. **The stress is then read
at the relaxed internal geometry**, which is the only place `sigma_xx(a) = 0` means
anything.

`EDIFFG = -1E-03` is a force criterion, not an energy one, and it is well below the
force a 0.006 A step in `a` induces, so the relaxation is not what limits the scan.
Check it converged: every OUTCAR must contain `reached required accuracy`, which for a
relaxation is the *ionic* message and genuinely applies here — unlike in the static
sets, where grepping for it would flag every good run.

## Two cutoffs, on purpose

`INCAR` uses **ENCUT = 700**, not the production 450. A scan that changes the cell at
a fixed cutoff changes the number of plane waves with it — Pulay stress — and the
directly-computed stress carries that offset where the energy curve does not. So the
two readings of the same runs disagree, and *their difference is the Pulay stress*:

```
a at the minimum of E(a)   <- reliable at fixed cutoff
a at sigma_xx = 0          <- offset by the Pulay stress
```

`INCAR_encut450` is the same scan at the production cutoff. Running it is what makes
the comparison with h-BN's `+4.83 kB` apples-to-apples, because that figure was
measured at 450 eV and therefore carries the 450 eV Pulay stress too. If the Pulay
stress at 450 eV turns out to be a large fraction of 4.83 kB, then h-BN's sheet is
not as strained as the record says and the whole lead weakens — which is worth
knowing before it is quoted again.

### Convert before comparing

VASP reports stress in kB over the **whole cell volume, vacuum included**, so a kB
number for a 2D sheet is a property of the box as much as of the material. This cell
has `c = 20.0` A where h-BN's has 20.0 A, so the two kB figures are not comparable
as printed:

```
sigma_2D [N/m] = -sigma [kB] * 1e8 [Pa/kB] * c [m]
               = -sigma [kB] * 0.2        for c = 20.0 A   (this cell)
               = -sigma [kB] * 0.200        for c = 20.0 A   (h-BN's)
```

The leading minus turns VASP's pressure into a mechanical stress, so **positive is
tension**. Quote N/m, not kB.

## Run it

`run_vasp` loops over the POSCARs and copies `../POTCAR` into each run, so that file
has to exist first. It is not in the repository and never will be — VASP's PAW
potentials are licensed and must not be redistributed — so build it from your own
installation, in the order the POSCAR's species line gives:

```sh
cat Mo_sv/POTCAR S/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
sbatch run_vasp
```

`run_vasp` is written once and then left alone on regeneration: a queue script is
site-specific. The same goes for `NCORE` in the INCAR, which the generator reports but
does not reset.

## After

```sh
python examples/analyse_dft_sets.py --lattice --only MoS2
```

It fits `E(a)` and `sigma_xx(a)`, reports both equilibria and the Pulay stress between
them, and gives the residual strain and tension the production sheet carries. It also
checks `d(sigma_2D)/d(strain)` against the material's biaxial modulus, which is an
independent test that the scan measured an elastic constant and not noise.

If the minimum is at 3.1800 A to within ~0.1 %, nothing moves and the tube set as
written is correct. If it is not, put the right value in `examples/MoS2/POSCAR` and
re-run `python examples/generate_ci_sets.py --only MoS2` — tube radii scale with `a`,
so every POSCAR in `nanotubes_CI/` changes, which is why this check comes first.
