import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Flat 1H-MoS2 for the `mos2` fixture, in nm: the lattice constant, and the
#: height of each sulfur plane above and below the molybdenum plane.
MOS2_A = 0.3150002
MOS2_H = 0.15047


def rectangular_mos2(n_columns=8):
    """Flat MoS2 in the rectangular setting, ``n_columns`` two-cells along x.

    Deliberately not a tidy input. The cell is a *centred* setting of the
    hexagonal lattice, so it looks primitive and is not, and the sheet sits at
    z = 0, straddling the periodic boundary, so code that forgets to centre or
    wrap it has something to get wrong.
    """
    from flexo2d import Structure

    ax = MOS2_A * np.sqrt(3.0)
    species, pos = [], []
    for sp, x0, z in (("Mo", ax / 3, 0.0), ("S", 0.0, -MOS2_H),
                      ("S", 0.0, MOS2_H)):
        for i in range(2 * n_columns):
            species.append(sp)
            pos.append([x0 + i * ax / 2, MOS2_A * (0.5 if i % 2 else 1.0), z])
    return Structure(
        species=species,
        positions=np.array(pos),
        cell=np.diag([n_columns * ax, MOS2_A, 2.8150002]),
        pbc=(True, True, False),
        label="MoS2",
    )


@pytest.fixture(scope="session")
def mos2():
    """A flat MoS2 sheet, ten ripples of it, and a neutral charge table.

    Built here rather than read from a file, so no test depends on a dataset
    being present. The charges are arbitrary but differ atom by atom, which is
    what a round trip through a file has to preserve.
    """
    from flexo2d import ConfigSeries
    from flexo2d.build import ripple_series

    flat = rectangular_mos2()
    amplitudes = 0.02 * np.arange(11)
    bent = ripple_series(flat, amplitudes, center=False)
    series = ConfigSeries([flat] + list(bent)[1:], amplitudes=amplitudes,
                          name="MoS2")

    base = np.where(np.asarray(flat.species) == "Mo", 1.083, -0.5415)
    noise = np.random.default_rng(0).normal(
        scale=0.005, size=(len(series), flat.n_atoms))
    charges = base + noise - noise.mean(axis=1, keepdims=True)
    return series, charges


def square_sheet(n=6, a=0.25, charge=1.0):
    """A toy two-species square sheet, for cluster/charge tests."""
    from flexo2d import Structure

    species, pos = [], []
    for i in range(n):
        species.append("A")
        pos.append([i * a, 0.0, 0.0])
        species.append("B")
        pos.append([(i + 0.5) * a, 0.0, 0.0])
    return Structure(
        species=species,
        positions=np.array(pos),
        cell=np.diag([n * a, 10.0, 10.0]),
        pbc=(True, False, False),
    )


# --------------------------------------------------------------------------
# No test may write into examples/
# --------------------------------------------------------------------------
#: Input files under `examples/` that are a *record* of what was run or what
#: will be run. A test that rewrites one of these is not merely impolite: it
#: silently changes what the next DFT run computes, and the damage outlives
#: the test run.
#:
#: This guard exists because it already happened. A test called
#: `write_relaxed_set` on `examples/` itself to assert that a plain
#: regeneration does not undo an MLIP seeding. It passed -- and then, with
#: the one-line mutation it was written to catch live during a
#: mutation-testing round, it un-seeded WSe2 and SnS2 for real. It caught the
#: mutation exactly as designed; reverting the source file did not revert the
#: data, and both materials were left with a PROVENANCE.md describing
#: geometries that were no longer on disk. Mutation testing turns every
#: repository-writing test into a loaded gun.
#:
#: So: hash them before the session and after, and name whatever moved.
_GUARDED = ("POSCAR", "POSCAR_*.vasp", "CONTCAR", "INCAR", "INCAR_*",
            "KPOINTS", "PROVENANCE.md")


def _input_fingerprint():
    import glob
    import hashlib
    import os

    root = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "examples")
    out = {}
    for pat in _GUARDED:
        for p in glob.glob(os.path.join(root, "**", pat), recursive=True):
            if not os.path.isfile(p):
                continue
            with open(p, "rb") as fh:
                out[p] = hashlib.md5(fh.read()).hexdigest()
    return out


@pytest.fixture(scope="session", autouse=True)
def _examples_are_read_only():
    """Fail the session if any test changed an input file under examples/."""
    before = _input_fingerprint()
    yield
    after = _input_fingerprint()
    changed = sorted(p for p in set(before) & set(after)
                     if before[p] != after[p])
    gone = sorted(set(before) - set(after))
    assert not (changed or gone), (
        "tests modified input files under examples/, which are the record of "
        "what was run:\n  "
        + "\n  ".join([f"changed: {p}" for p in changed]
                      + [f"deleted: {p}" for p in gone])
        + "\nUse tmp_path and monkeypatch the generator's HERE instead. "
          "Writing into\nthe repository from a test destroys it the moment "
          "the test runs under mutation.")
