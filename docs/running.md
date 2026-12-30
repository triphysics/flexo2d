# Running flexo2d

There is no console script. flexo2d is used two ways: as a library
(`import flexo2d`), and through the eight scripts under `examples/`, which
are the project's own command line and are run from the repository root.

## The shape of the workflow

```
    a relaxed primitive cell            make_sheet_from_relax.py
              |
         a sheet POSCAR                 the single source of truth
              |
      which tubes it admits             nanotubes.py --candidates
              |
         input sets on disk             generate_ci_sets.py
              |
       >>>  you run VASP  <<<           not this package's job
              |
     a flexovoltage, and figures        analyse_dft_sets.py
```

Everything above the VASP line is cheap and reversible. Everything below it
reads what your run produced. flexo2d never launches a calculation and never
writes into a directory whose run has finished.

[tutorial-hbn.md](tutorial-hbn.md) walks this whole chain on one material.

## The scripts

| script | what it does |
|---|---|
| `analyse_dft_sets.py` | **the main entry point.** Reads the DFT output and produces the result |
| `generate_ci_sets.py` | **the main generator.** Every clamped-ion set, relaxed counterpart, lattice scan and DFPT run |
| `generate_dft_sets.py` | matched ripple and nanotube POSCAR sets for a like-for-like comparison |
| `generate_ripples.py` | a rippled deformation series, written out for DFT |
| `make_sheet_from_relax.py` | a converged primitive-cell relaxation → a canonical sheet POSCAR |
| `nanotubes.py` | nanotubes from any 2D sheet: enumerate, write POSCARs, or read the coefficient off `1/R` |
| `validate_mlip.py` | score a machine-learned potential against the DFT already on disk |
| `prescreen_relaxed_primcell.py` | MLIP pre-screen of a re-rolled series before the DFT |

### Reading the result

`analyse_dft_sets.py` is where a finished calculation becomes a number.

```sh
python examples/analyse_dft_sets.py --only hBN --density --figures
python examples/analyse_dft_sets.py --clamped        # phi^CI, and the split
python examples/analyse_dft_sets.py --lattice        # residual sheet strain
python examples/analyse_dft_sets.py --born           # in-plane Born charges
```

| flag | what it reports |
|---|---|
| `--density` | the flexovoltage from the charge density: the total |
| `--clamped` | the clamped-ion term, and the clamped-ion / lattice-mediated split |
| `--lattice` | how far the sheet you rolled from sits from its own equilibrium |
| `--born` | the in-plane Born effective charges from the DFPT runs |
| `--figures` | write the figures to `examples/figures/` |
| `--only <Material>` | restrict to one material |
| `--theme <name>` | the plotting style |

`--only` takes the directory name under `examples/`: `hBN`, `MoS2`,
`Graphene`, `Phosphorene`, and so on.

### Generating what you will run

The generators are covered in depth in
[input-builder.md](input-builder.md). The shared contract:

* **`--check` writes nothing.** It verifies that what is on disk is what
  this script would produce, and reports every disagreement. It is safe to
  run at any time, and it is the right thing to run after pulling.
* **A finished run is never overwritten.** The input files of a completed
  calculation are the record of what was run, so rewriting them would make
  the result unreproducible. `--force` is required and says so.
* **`--only <Material>`** restricts to one material, in every generator.

```sh
python examples/generate_ci_sets.py --check          # verify, write nothing
python examples/generate_ci_sets.py                  # write every input set
python examples/generate_ci_sets.py --only Graphene
```

### Working with a sheet directly

`nanotubes.py` is the geometry route for any 2D sheet, including one this
package has never seen:

```sh
python examples/nanotubes.py --poscar examples/hBN/POSCAR --candidates
python examples/nanotubes.py --poscar examples/hBN/POSCAR \
    --chiralities 5,6,7,8 --center B --shell N --write tubes/
```

With no `--poscar` it runs on the shipped MoS₂ dataset.

| flag | what it does |
|---|---|
| `--poscar PATH` | the sheet to work from; goes through `read_sheet`, which reorients and reduces the cell |
| `--candidates` | list the chiralities the lattice admits |
| `--max-index N` | how far to search for them |
| `--chiralities` | a comma-separated list of indices to build |
| `--write DIR` | write the POSCARs there |
| `--vacuum`, `--vacuum-axis` | the padding, and which axis it is on |
| `--center EL`, `--shell EL` | the species defining the wall, for the bond-length report |
| `--charge EL=Q` | run the point-charge probe (a geometry fingerprint, **not** a coefficient) |
| `--no-prepare` | take the cell exactly as given |

[lattices.md](lattices.md) is the page to read before applying any of this
to a material the package has not seen; it covers what `read_sheet` quietly
fixes about someone else's cell.

### The MLIP scripts

These relax geometries and nothing else. **No MLIP number enters any
result**: what is taken from one is a starting geometry, which the DFT then
relaxes.

```sh
python examples/validate_mlip.py --sheet --only hBN       # the element gate
python examples/prescreen_relaxed_primcell.py --only MoS2 --dry-run
```

The two that drive a potential -- `validate_mlip.py` and
`prescreen_relaxed_primcell.py` -- each take
`--backend` (`mace`, `orb` or `uma`), `--model`, `--device`, `--optimizer`,
`--fmax` and `--steps`.  `validate_mlip.py --sheet` is the
three-atom gate to run before trusting a backend on a new element.
[mlip.md](mlip.md) says what it measures and what it has caught.

## Which commands are safe to repeat

| safe to run repeatedly | writes |
|---|---|
| anything with `--check` | nothing |
| `analyse_dft_sets.py` without `--figures` | nothing |
| `prescreen_relaxed_primcell.py --dry-run` | nothing |
| `nanotubes.py` without `--write` | nothing |
| `analyse_dft_sets.py --figures` | `examples/figures/` only |
| a generator without `--check` | input sets, refusing any finished run |
