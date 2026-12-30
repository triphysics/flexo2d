"""The MLIP pre-screen must not mistake a dilation for a dipole.

`prescreen_relaxed_primcell.py` decides whether a DFT relaxation costing up
to 58 h is worth submitting, so the two ways it can be wrong both matter:

* It can say *resolved* about a change no DFT would see, by reading a norm.
  The internal relaxation of a tube rolled from a strained sheet is dominated
  by a uniform radial dilation, which separates no charge and cannot move
  `phi^LM` at all. On h-BN that dilation is 99.8 % of the change. A verdict
  read off the rms alone would have called that a 4.4x signal and been
  entirely wrong about what it meant.
* It can fit the polarization against the wrong curvature. The tube
  geometries are read from disk and are therefore always right; the *cells*
  are rebuilt here, and every POSCAR in `examples/` is written at
  `gamma = 120 deg`, where `(n,n)` is a different tube from the textbook
  60 deg convention. Skipping `prepare_sheet` gives radii a factor of
  `sqrt(3)` small, silently, because a perfectly valid tube is the result.

Both were live defects in the first version of that script. These tests are
what makes their return loud.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")
SCRIPT = os.path.join(EXAMPLES, "prescreen_relaxed_primcell.py")

needs_script = pytest.mark.skipif(not os.path.exists(SCRIPT),
                                  reason=f"missing {SCRIPT}")


@pytest.fixture(scope="module")
def ps():
    """`prescreen_relaxed_primcell.py` as a module, without running main()."""
    if EXAMPLES not in sys.path:
        sys.path.insert(0, EXAMPLES)
    spec = importlib.util.spec_from_file_location("prescreen_rpc", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prescreen_rpc"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ring(n: int, radius: float, sep: float, centre="Mo", shell="S"):
    """A toy tube: `n` centre atoms at `radius`, `n` shell atoms at `+sep`.

    Not a real structure -- it exists so that a planted dilation and a planted
    buckling can be recovered exactly, which a real relaxation never lets you
    do.
    """
    import flexo2d as fx
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    pos, sp = [], []
    for r, el in ((radius, centre), (radius + sep, shell)):
        for t in th:
            pos.append([5.0 + r * np.cos(t), 5.0 + r * np.sin(t), 0.0])
            sp.append(el)
    return fx.Structure(species=sp, positions=np.array(pos),
                        cell=np.diag([10.0, 10.0, 0.25]),
                        pbc=(False, False, True))


# ---------------------------------------------------------------------------
# the split the verdict rests on
# ---------------------------------------------------------------------------


@needs_script
def test_a_pure_dilation_carries_no_buckling(ps):
    """The claim the recommendation is built on, stated as a test.

    A uniform radial expansion moves both sublattices outward by the same
    amount. If `split_relaxation` reported any buckling for it, the pre-screen
    would attribute a dipole to a motion that cannot make one.
    """
    roll = _ring(12, 1.0, 0.05)
    grown = _ring(12, 1.08, 0.05)          # +0.08 nm on everything
    breath, buck = ps.split_relaxation(roll, grown, "Mo", ["S"])
    assert breath == pytest.approx(1e4 * 0.08, rel=1e-9)
    assert buck == pytest.approx(0.0, abs=1e-6), (
        "a uniform dilation was reported as buckling, so the pre-screen "
        "would see a dipole in a motion that separates no charge")


@needs_script
def test_a_pure_buckling_carries_no_breathing_of_its_own_sign(ps):
    """Moving only the shell out is buckling, and is reported as such."""
    roll = _ring(12, 1.0, 0.05)
    bent = _ring(12, 1.0, 0.07)            # shell out by 0.02, centre fixed
    breath, buck = ps.split_relaxation(roll, bent, "Mo", ["S"])
    assert buck == pytest.approx(1e4 * 0.02, rel=1e-9)
    # half the atoms moved by 0.02 and half by nothing, so the mean radial
    # change is 0.01 -- real, and not a defect: this is why both numbers are
    # reported rather than one being called "the" displacement.
    assert breath == pytest.approx(1e4 * 0.01, rel=1e-9)


@needs_script
def test_the_two_parts_are_not_the_same_number(ps):
    """A norm cannot tell them apart; that is the whole point of the split."""
    roll = _ring(12, 1.0, 0.05)
    both = _ring(12, 1.08, 0.07)
    breath, buck = ps.split_relaxation(roll, both, "Mo", ["S"])
    assert breath == pytest.approx(1e4 * 0.09, rel=1e-9)
    assert buck == pytest.approx(1e4 * 0.02, rel=1e-9)
    rms, _ = ps.displacement(roll, both)
    # the rms is dominated by the dilation and says nothing about the dipole
    assert rms > 1e-4
    assert abs(breath) > 4 * abs(buck)


# ---------------------------------------------------------------------------
# the curvature axis
# ---------------------------------------------------------------------------


@needs_script
@pytest.mark.parametrize("mat", ["hBN", "MoS2"])
def test_the_sheet_is_standardized_before_a_tube_is_indexed(ps, mat):
    """Without `prepare_sheet` the radius is sqrt(3) wrong and valid.

    This is the defect, reproduced: the raw POSCAR is at `gamma = 120 deg`
    and rolling `(10,10)` on it gives a real tube at the wrong radius. The
    test asserts the two differ, so that a future edit dropping
    `prepare_sheet` cannot pass by accident.
    """
    import flexo2d as fx
    raw = fx.read_poscar(os.path.join(EXAMPLES, mat, "POSCAR"))
    prepared = ps.read_sheet(f"{mat}/POSCAR")
    r_raw = fx.chiral_cell(raw.cell[0], raw.cell[1], 10, 10).radius
    r_ok = fx.chiral_cell(prepared.cell[0], prepared.cell[1], 10, 10).radius
    assert r_ok / r_raw == pytest.approx(math.sqrt(3), rel=1e-3), (
        "the raw and standardized sheets no longer differ by sqrt(3); if the "
        "POSCAR convention changed, this test is the thing to re-derive")
    assert r_ok > r_raw


@needs_script
@pytest.mark.parametrize("mat", ["hBN", "MoS2"])
def test_the_cells_match_the_generator_that_wrote_the_poscars(ps, mat):
    """`check_radii` passes on the real config and fails on a wrong cell."""
    import flexo2d as fx
    import analyse_dft_sets as A
    chis = A.CLAMPED_SETS[mat]["chiralities"]
    rel = f"{mat}/POSCAR"
    sheet = ps.read_sheet(rel)
    good = [fx.chiral_cell(sheet.cell[0], sheet.cell[1], n, m)
            for n, m in chis]
    ps.check_radii(mat, rel, chis, good)          # must not raise

    raw = fx.read_poscar(os.path.join(EXAMPLES, rel))
    bad = [fx.chiral_cell(raw.cell[0], raw.cell[1], n, m) for n, m in chis]
    with pytest.raises(AssertionError, match="wrong curvature"):
        ps.check_radii(mat, rel, chis, bad)


# ---------------------------------------------------------------------------
# reuse, and what a reused row is allowed to claim
# ---------------------------------------------------------------------------


@needs_script
def test_a_reused_geometry_does_not_invent_a_step_count(ps, tmp_path):
    """Reuse must be visible, not dressed up as a converged relaxation.

    A reused row has no optimizer history. Reporting `steps = 0, fmax = 0`
    would read as a relaxation that converged instantly.
    """
    import flexo2d as fx
    st = _ring(6, 1.0, 0.05)
    d = tmp_path / "old"
    d.mkdir()
    from flexo2d import mlip
    mlip.write_poscar(str(d / "CONTCAR_00.vasp"), st)

    class _Args:
        reuse = True
        fmax = 0.005
        steps = 500
        optimizer = "lbfgs"

    r = ps.reuse_or_relax(str(d), 0, st, None, _Args())
    assert r.steps == -1, "a reused geometry claims a step count"
    assert math.isnan(r.fmax), "a reused geometry claims a residual force"
    assert list(r.structure.species) == list(st.species)


@needs_script
def test_reuse_falls_through_to_a_relaxation_when_there_is_nothing_to_reuse(
        ps, tmp_path):
    """Missing file with --reuse must relax, not silently skip the tube."""
    class _Args:
        reuse = True
        fmax = 0.005
        steps = 500
        optimizer = "lbfgs"

    st = _ring(6, 1.0, 0.05)
    called = {}

    class _Calc:
        pass

    real = ps.mlip.relax
    ps.mlip.relax = lambda *a, **k: called.setdefault("yes", True)
    try:
        ps.reuse_or_relax(str(tmp_path / "absent"), 0, st, _Calc(), _Args())
    finally:
        ps.mlip.relax = real
    assert called.get("yes"), (
        "--reuse with no file on disk skipped the relaxation, so the tube "
        "would be missing from the series without a word")


# ---------------------------------------------------------------------------
# what is written
# ---------------------------------------------------------------------------


@needs_script
@pytest.mark.parametrize("mat", ["hBN", "MoS2"])
def test_the_written_json_is_json(mat):
    """`NaN` is a Python token, not a JSON one. A reused row must write null."""
    p = os.path.join(EXAMPLES, mat, "dft", "nanotubes",
                     "mlip_prescreen", "prescreen.json")
    if not os.path.exists(p):
        pytest.skip(f"no pre-screen written for {mat} yet")
    with open(p) as fh:
        text = fh.read()
    assert "NaN" not in text and "Infinity" not in text, (
        "the JSON holds a Python float token no strict parser accepts")
    json.loads(text, parse_constant=lambda c: pytest.fail(
        f"non-JSON constant {c!r} in {p}"))


@needs_script
@pytest.mark.parametrize("mat", ["hBN", "MoS2"])
def test_the_readme_says_it_is_not_dft(mat):
    """The directory holds MLIP geometries and must announce it first.

    `examples/*/MLP_*/README.md` leads with the same banner. A reader who
    finds CONTCARs in a `dft/` tree has every reason to assume DFT wrote them.
    """
    p = os.path.join(EXAMPLES, mat, "dft", "nanotubes",
                     "mlip_prescreen", "README.md")
    if not os.path.exists(p):
        pytest.skip(f"no pre-screen written for {mat} yet")
    head = open(p).read()[:400]
    assert "NOT DFT" in head, (
        "MLIP geometries sit inside a dft/ tree with no warning at the top")
