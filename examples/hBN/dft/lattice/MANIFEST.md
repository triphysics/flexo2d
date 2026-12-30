<!-- historical-record-banner -->
> **This is a finished record, not a description of the tree as it stands.**
> These runs are centred on a = 2.5040 A, the superseded sheet, now in example_old_cell_not_relaxed/
> Everything below was written when that sheet was `examples/hBN/POSCAR`; it is
> now the relaxed cell, and re-rolling from it moved h-BN's clamped-ion error from
> +9.2 % to -0.8 % and MoS2's from +9.3 % to +1.8 %. The scan itself stands: its
> `E(a)` minimum is what the relaxed sheet was taken from.

# hBN — lattice constant check

Static total energy and stress against `a`, around the **2.5040 A** that
`examples/hBN/POSCAR` gives. 7 runs, a couple of atoms each, a minute apiece.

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
| POSCAR_00.vasp | 2.4860 | -0.719% |
| POSCAR_01.vasp | 2.4920 | -0.479% |
| POSCAR_02.vasp | 2.4980 | -0.240% |
| POSCAR_03.vasp | 2.5040 | +0.000% |
| POSCAR_04.vasp | 2.5100 | +0.240% |
| POSCAR_05.vasp | 2.5160 | +0.479% |
| POSCAR_06.vasp | 2.5220 | +0.719% |

Each cell is the sheet POSCAR with its in-plane vectors scaled and nothing else
touched — same basis, same vacuum, same atom order. `EDIFF = 1E-08`, because what is
wanted is a difference of order 1 meV between neighbouring points, not an absolute
energy.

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
cat B/POTCAR N/POTCAR > POTCAR    # VASP-licensed, never committed, never redistributed
sbatch run_vasp
```

`run_vasp` is written once and then left alone on regeneration: a queue script is
site-specific. The same goes for `NCORE` in the INCAR, which the generator reports but
does not reset.

## After

```sh
python examples/analyse_dft_sets.py --lattice --only hBN
```

It fits `E(a)` and `sigma_xx(a)`, reports both equilibria and the Pulay stress between
them, and gives the residual strain and tension the production sheet carries. It also
checks `d(sigma_2D)/d(strain)` against the material's biaxial modulus, which is an
independent test that the scan measured an elastic constant and not noise.

If the minimum is at 2.5040 A to within ~0.1 %, nothing moves and the tube set as
written is correct. If it is not, put the right value in `examples/hBN/POSCAR` and
re-run `python examples/generate_ci_sets.py --only hBN` — tube radii scale with `a`,
so every POSCAR in `nanotubes_CI/` changes, which is why this check comes first.
