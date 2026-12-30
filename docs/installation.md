# Installation

## Requirements

Python 3.9 or newer, and numpy. That is the whole requirement for the
flexovoltage route, which is pure numpy.

There are no releases on PyPI yet, so installation is from a checkout.

```sh
git clone https://github.com/triphysics/flexo2d.git
cd flexo2d
pip install -e .
```

`-e` (editable) is the sensible mode here: the `examples/` scripts and the
shipped DFT output are part of how the package is used, and they live in the
checkout rather than in the installed package.

There is **no console script**. Everything is either `import flexo2d` or one
of the scripts under `examples/` -- see [running.md](running.md).

## Extras

| extra | pulls | needed for |
|---|---|---|
| `test` | pytest | running the test suite |
| `plotting` | matplotlib | `flexo2d.plots`, and `--figures` |
| `mlip` | ASE | `flexo2d.mlip`, plus one backend of your own choosing |
| `docs` | sphinx, myst-parser, numpydoc, the Breeze theme | building these pages |

Install one or several:

```sh
pip install -e ".[test]"
pip install -e ".[plotting,test]"
```

`pip install -e .` alone installs the package but not pytest, so a `pytest`
line would not run afterwards.

**The package is importable without matplotlib, ASE or torch.**
`flexo2d.plots` is the only module needing the first, `flexo2d.mlip` the only
one needing the others, and `import flexo2d` pulls none of them. That is
deliberate and is checked by the test suite: a flexovoltage should not
require a plotting stack.

## The MLIP backend

The `mlip` extra installs ASE, which is the calculator interface. It does
**not** install a model, because the choice is yours and the three are
mutually large. Install exactly one beside it:

| backend | package | version | extra |
|---|---|---|---|
| MACE | `mace-torch` | — | `mlip` |
| ORB | `orb-models` | **>= 0.7.0** | `orb` |
| UMA | `fairchem-core` | — | `mlip` |

```sh
pip install -e ".[orb]"         # ase + orb-models >= 0.7.0
pip install -e ".[mlip]"        # ase only
pip install mace-torch torch-dftd
```

`orb-models` 0.7.0 moved `ORBCalculator`, changed the pretrained builders to
return a `(model, adapter)` pair, and made the adapter a required argument.
`flexo2d.mlip.orb_calculator` targets that API and **does not support 0.5.x** —
on an older version it raises `ImportError` at the import rather than failing
later on a tuple. `torch-dftd` is what
`dispersion=True` needs, on every backend.

MACE and ORB install together; **UMA does not join them**. `fairchem-core`
requires `e3nn>=0.5` while `mace-torch` pins `e3nn==0.4.4` exactly, and it caps
`nvalchemi-toolkit-ops` on the other side of ORB's cap. pip reports
`ResolutionImpossible`. Give UMA its own environment.

Before trusting any of them on a new material, run the gates in
[mlip.md](mlip.md). They are cheap and they have caught a backend that
agreed on the bending modulus and was wrong about the charge geometry.

## Checking the installation

```sh
pip install -e ".[test]"
pytest tests -q
```

The suite needs no DFT output and no network: the checks that would need a
`CHGCAR` run against synthetic densities with planted coefficients, and the
checks that would need a web lookup are not there.

A quick import check, which needs nothing but the package:

```python
import flexo2d as fx

sheet = fx.prepare_sheet(fx.read_poscar("examples/hBN/POSCAR"))
info = fx.classify_lattice(sheet.cell[0][:2], sheet.cell[1][:2])
print(f"flexo2d {fx.__version__}: hBN sheet, {sheet.n_atoms} atoms, "
      f"{info.kind}, a = {info.a:.5f} nm")
```

<!-- docs-test: output -->

```
flexo2d 0.1.0: hBN sheet, 2 atoms, hexagonal, a = 0.25130 nm
```

## Building these pages

The prose here is Markdown and reads perfectly well as files. Rendered, with
the API reference generated from the docstrings:

```sh
pip install -e ".[docs]"
sphinx-build -b html -W docs docs/_build/html
```

`-W` turns warnings into errors, which is what `.readthedocs.yaml` does and
what CI should do. The build is warning-free; `docs/conf.py` records the one
warning class that is suppressed and why.

The theme is [Breeze](https://pypi.org/project/sphinx-breeze-theme/), pulled
in by the `docs` extra. If it is missing, `conf.py` falls back to Sphinx's
bundled theme so a build still completes -- but the test suite asserts that
whatever `conf.py` names is both declared in the extra and importable,
because a silent fallback once hid a theme that was never installed.
