"""In-plane cross products must not go through ``np.cross``.

numpy deprecated ``np.cross`` on 2-vectors in 2.0 and **removed** it by 2.5:

    ValueError: Both input arrays must be (arrays of) 3-dimensional vectors,
    but they are 2 and 2 dimensional instead.

That removal took out 200 tests at once in an environment with numpy 2.5.5,
while the same tree was green on numpy 1.26.4 -- so nothing in this suite
noticed until a second environment existed. These checks hold on either
numpy: the first proves the code paths do not reach ``np.cross`` with a
2-vector whatever numpy allows, and the second refuses the call shape in
source.
"""
import ast
import pathlib
import warnings

import numpy as np
import pytest

import flexo2d as fx
from flexo2d.lattice import cross2

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_cross2_is_the_scalar_cross_product():
    """Against numpy's own 3-vector answer, which is not going away."""
    rng = np.random.default_rng(0)
    for _ in range(8):
        u, v = rng.normal(size=2), rng.normal(size=2)
        want = float(np.cross(np.append(u, 0.0), np.append(v, 0.0))[2])
        assert cross2(u, v) == pytest.approx(want, abs=1e-12)
    # the properties that the call sites actually rely on
    assert cross2([1, 0], [0, 1]) == pytest.approx(1.0)
    assert cross2([0, 1], [1, 0]) == pytest.approx(-1.0)   # handedness
    assert cross2([2, 1], [4, 2]) == pytest.approx(0.0)    # collinear


@pytest.fixture
def no_2d_cross(monkeypatch):
    """Make ``np.cross`` refuse a 2-vector, on any numpy.

    Narrower than numpy's own removal: 3-vector calls still work, so a false
    failure cannot come from the legitimate uses in ``_frame_rotation`` and
    ``flexo2d.clusters``.
    """
    real = np.cross

    def strict(a, b, *args, **kw):
        a_arr, b_arr = np.asarray(a), np.asarray(b)
        if a_arr.shape[-1] == 2 or b_arr.shape[-1] == 2:
            raise AssertionError(
                f"np.cross was called with a 2-vector (shapes "
                f"{a_arr.shape} and {b_arr.shape}). numpy >= 2.5 raises here. "
                f"Use flexo2d.lattice.cross2.")
        return real(a, b, *args, **kw)

    monkeypatch.setattr(np, "cross", strict)
    return strict


def test_the_fixture_can_actually_fire(no_2d_cross):
    """A guard whose trigger is never tested is not a guard."""
    with pytest.raises(AssertionError, match="2-vector"):
        np.cross([1.0, 0.0], [0.0, 1.0])
    # and the 3-vector path is untouched
    assert np.cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])[2] == pytest.approx(1.0)


def test_classify_lattice_takes_in_plane_vectors_without_np_cross(no_2d_cross):
    info = fx.classify_lattice([0.2513, 0.0], [-0.12565, 0.21763])
    assert info.kind == "hexagonal"


def test_a_left_handed_pair_is_still_righted_without_np_cross(no_2d_cross):
    """lattice.py reverses b when the pair is left handed; that reads a sign."""
    info = fx.classify_lattice([0.2513, 0.0], [-0.12565, -0.21763])
    assert info.right_handed is False


def test_collinear_vectors_are_still_refused_without_np_cross(no_2d_cross):
    with pytest.raises(ValueError, match="collinear"):
        fx.classify_lattice([0.2513, 0.0], [0.5026, 0.0])


def test_chiral_cell_builds_without_np_cross(no_2d_cross):
    """tube.py's area and handedness checks."""
    a1 = np.array([0.2513, 0.0, 0.0])
    a2 = np.array([-0.12565, 0.21763, 0.0])
    cell = fx.chiral_cell(a1, a2, 10, 0)
    assert cell.n_cells > 0


def _two_slice(node: ast.AST) -> bool:
    """True if this expression contains a ``[..., :2]`` style slice."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Slice) and isinstance(sub.upper, ast.Constant) \
                and sub.upper.value == 2 and sub.lower is None:
            return True
    return False


def test_no_source_file_calls_np_cross_on_a_two_slice():
    """The static half: the call shape that numpy 2.5 refuses.

    A behavioural test only covers the paths it exercises. This one reads
    every tracked source file, so a new in-plane cross product added to a
    script nobody runs under pytest is still caught.
    """
    offenders = []
    for path in sorted(list((ROOT / "flexo2d").rglob("*.py"))
                       + list((ROOT / "examples").rglob("*.py"))
                       + list((ROOT / "tests").rglob("*.py"))):
        if path.name == pathlib.Path(__file__).name:
            continue        # this file calls np.cross on purpose, to compare
        tree = ast.parse(path.read_text())
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if not (isinstance(func, ast.Attribute) and func.attr == "cross"):
                continue
            if any(_two_slice(arg) for arg in call.args):
                offenders.append(
                    f"{path.relative_to(ROOT)}:{call.lineno}")
    assert not offenders, (
        "these call np.cross on an in-plane (2-component) slice, which "
        "numpy >= 2.5 refuses with 'Both input arrays must be (arrays of) "
        "3-dimensional vectors'. Use flexo2d.lattice.cross2:\n  "
        + "\n  ".join(offenders))


# --- the wider lesson: names numpy 2.0 took away ---------------------------

#: Removed in numpy 2.0. Each raises ``AttributeError`` on numpy >= 2, and
#: each still works on 1.26, so a tree tested on one numpy says nothing about
#: the other. ``np.trapz`` is the one that was here: it took out 18 tests.
REMOVED_FUNCTIONS = frozenset({
    "trapz", "float_", "int_", "complex_", "unicode_", "NaN", "Inf", "infty",
    "alltrue", "sometrue", "cumproduct", "product", "round_", "issctype",
    "asfarray", "in1d", "row_stack", "mat", "bool8", "object0", "str0",
    "set_string_function", "safe_eval", "byte_bounds", "msort", "lookfor",
    "source", "who", "disp",
})

#: Removed as *methods* on ndarray, though the free function survives:
#: ``arr.ptp()`` raises while ``np.ptp(arr)`` is fine. This one was here too.
REMOVED_METHODS = frozenset({"ptp", "itemset", "newbyteorder"})

def _numpy_aliases(tree: ast.AST) -> frozenset[str]:
    """What this file calls numpy.

    Hard-coding {"np", "numpy"} reported ``_np.ptp(...)`` in
    examples/validate_mlip.py as a removed *method* call, because the alias
    was not recognised as numpy. The file says what it imported; read that.
    """
    names = {"numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy":
                    names.add(alias.asname or "numpy")
    return frozenset(names)


def _python_files():
    for folder in ("flexo2d", "examples", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if path.name != pathlib.Path(__file__).name:
                yield path


def test_no_source_file_uses_a_name_numpy_2_removed():
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text())
        aliases = _numpy_aliases(tree)
        for node in ast.walk(tree):
            # np.trapz, numpy.float_, ...
            if isinstance(node, ast.Attribute) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id in aliases \
                    and node.attr in REMOVED_FUNCTIONS:
                offenders.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: "
                    f"{node.value.id}.{node.attr}")
            # arr.ptp(), but not np.ptp(arr)
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in REMOVED_METHODS \
                    and not (isinstance(node.func.value, ast.Name)
                             and node.func.value.id in aliases):
                offenders.append(
                    f"{path.relative_to(ROOT)}:{node.lineno}: "
                    f".{node.func.attr}() as a method")
    assert not offenders, (
        "numpy 2.0 removed these, and they still work on 1.26 -- so whichever "
        "numpy this suite ran on, the other one is broken:\n  "
        + "\n  ".join(offenders))


def test_the_trapezoid_shim_resolves_on_this_numpy():
    """Both halves of the shim cannot be exercised in one environment.

    So check the half that is live here actually integrates, rather than only
    that the import succeeded.
    """
    from flexo2d.build import _trapezoid
    x = np.linspace(0.0, 1.0, 1001)
    assert _trapezoid(x, x) == pytest.approx(0.5, abs=1e-6)
    assert _trapezoid(np.ones_like(x), x) == pytest.approx(1.0, abs=1e-12)


def test_a_chgcar_with_an_augmentation_block_still_parses(tmp_path):
    """The grid parser must not lean on ``np.fromstring`` stopping early.

    It used to: it handed the whole tail to ``np.fromstring`` and silenced the
    DeprecationWarning about trailing non-numeric text. numpy 2.0 made that a
    ``ValueError``, so on numpy >= 2 **no CHGCAR could be read at all** --
    which no test noticed, because the only environment with real CHGCAR data
    had numpy 1.26.

    A real CHGCAR carries an augmentation-occupancies block after the grid,
    and no test exercised one.
    """
    from flexo2d.vasp import read_chgcar

    nx, ny, nz = 2, 2, 2
    values = [float(i) for i in range(nx * ny * nz)]
    chgcar = "\n".join([
        "synthetic",
        "1.0",
        "  2.0 0.0 0.0",
        "  0.0 2.0 0.0",
        "  0.0 0.0 2.0",
        "  H",
        "  1",
        "Direct",
        "  0.0 0.0 0.0",
        "",
        f"  {nx} {ny} {nz}",
        "  " + " ".join(f"{v:.8E}" for v in values),
        "augmentation occupancies 1 4",
        "  0.1000000E+00 0.2000000E+00 0.3000000E+00 0.4000000E+00",
        "",
    ])
    path = tmp_path / "CHGCAR"
    path.write_text(chgcar)

    # Warnings as errors: on numpy 1.26 the old code only *warned* about the
    # trailing text, so without this the check passes there and fails only on
    # numpy 2 -- environment-dependent, which is the defect being fixed.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structure, grid = read_chgcar(str(path))
    assert grid.shape == (nx, ny, nz)
    # x fastest, then y, then z -- Fortran order, as the reader documents
    assert grid.ravel(order="F").tolist() == values, (
        "the augmentation block leaked into the grid, or the grid was "
        "truncated by it")
    assert structure.n_atoms == 1


def test_a_truncated_grid_is_still_refused(tmp_path):
    """The size check is the only thing standing between a short file and
    uninitialised memory, and the rewrite must not have dropped it."""
    from flexo2d.vasp import read_chgcar

    chgcar = "\n".join([
        "synthetic", "1.0",
        "  2.0 0.0 0.0", "  0.0 2.0 0.0", "  0.0 0.0 2.0",
        "  H", "  1", "Direct", "  0.0 0.0 0.0", "",
        "  2 2 2",
        "  1.0 2.0 3.0",            # three values where eight are promised
        "augmentation occupancies 1 4",
        "  0.1 0.2 0.3 0.4", "",
    ])
    path = tmp_path / "CHGCAR"
    path.write_text(chgcar)
    with pytest.raises(ValueError, match="truncated"):
        read_chgcar(str(path))


def test_the_parser_does_not_silence_the_trailing_data_warning():
    """The belt to the behavioural check's braces.

    A revert that re-adds ``warnings.filterwarnings`` around the parse would
    defeat the ``simplefilter("error")`` above, because an inner
    ``catch_warnings`` wins. The suppression itself is the thing to refuse:
    it is what hid, for the whole campaign, that the reader was relying on
    behaviour numpy had already deprecated.
    """
    # ast.unparse drops comments and keeps string literals, which is exactly
    # the distinction wanted: the suppression passes that message as a string,
    # while the comment explaining *why* it was removed is only a comment.
    # Searching raw text fails on the comment -- it did.
    code = ast.unparse(ast.parse((ROOT / "flexo2d" / "vasp.py").read_text()))
    assert "could not be read to its end" not in code, (
        "flexo2d/vasp.py suppresses numpy's 'could not be read to its end' "
        "warning again. That warning became a ValueError in numpy 2.0: "
        "silencing it does not make the read work, it only makes the failure "
        "arrive somewhere less informative.")


# --- comparing POSCARs across numpy/BLAS builds ----------------------------

def _poscar(positions, *, comment="probe", species="B N", counts="1 1",
            mode="Direct", cell=(2.0, 2.0, 2.0)):
    rows = "\n".join("  " + "  ".join(f"{v:.16f}" for v in p)
                     for p in positions)
    return "\n".join([
        comment, "   1.0",
        f"    {cell[0]:.16f}    0.0000000000000000    0.0000000000000000",
        f"     0.0000000000000000    {cell[1]:.16f}    0.0000000000000000",
        f"     0.0000000000000000    0.0000000000000000    {cell[2]:.16f}",
        f"     {species}", f"    {counts}", mode, rows, "",
    ])


BASE = [(0.25, 0.25, 0.25), (0.75, 0.75, 0.75)]


def test_an_identical_poscar_is_the_same_poscar():
    from flexo2d.io import poscar_difference
    text = _poscar(BASE)
    assert poscar_difference(text, text) is None


def test_a_coordinate_on_the_boundary_is_the_same_atom():
    """5e-16 and 1.0 are the two faces of one cell. WSe2 and SnS2 each have
    one, and byte comparison called it an edited geometry."""
    from flexo2d.io import poscar_difference
    a = _poscar([(0.5, 0.5, 5e-16), BASE[1]])
    b = _poscar([(0.5, 0.5, 1.0), BASE[1]])
    assert poscar_difference(a, b) is None


def test_the_measured_cross_build_drift_is_tolerated():
    """1.4e-8 fractional, the worst seen between MKL and OpenBLAS on hBN."""
    from flexo2d.io import poscar_difference
    a = _poscar(BASE)
    b = _poscar([(0.25 + 1.4e-8, 0.25 + 1.5e-9, 0.25), BASE[1]])
    assert poscar_difference(a, b) is None


def test_a_hand_edited_digit_is_still_caught():
    """A fourth-decimal edit: two orders above the tolerance."""
    from flexo2d.io import poscar_difference
    a = _poscar(BASE)
    b = _poscar([(0.2501, 0.25, 0.25), BASE[1]])
    why = poscar_difference(a, b)
    assert why is not None and "atom 0" in why


def test_a_relaxed_geometry_is_still_caught():
    """0.035 Angstrom is the MLIP seeding displacement the gate measured;
    in a 2 nm cell that is ~1.75e-3 fractional."""
    from flexo2d.io import poscar_difference
    a = _poscar(BASE)
    b = _poscar([(0.25 + 1.75e-3, 0.25, 0.25), BASE[1]])
    assert poscar_difference(a, b) is not None


@pytest.mark.parametrize("kwargs,needle", [
    ({"species": "N B"}, "species"),
    ({"counts": "2 0"}, "atom counts"),      # same two rows, different split
    ({"comment": "something else"}, "comment"),
    ({"mode": "Cartesian"}, "coordinate mode"),
    ({"cell": (2.0, 2.0, 2.5)}, "lattice"),
])
def test_everything_that_is_not_a_float_is_compared_exactly(kwargs, needle):
    from flexo2d.io import poscar_difference
    why = poscar_difference(_poscar(BASE), _poscar(BASE, **kwargs))
    assert why is not None and needle in why, (
        f"expected {needle!r} in the reason, got {why!r}")


def test_a_file_that_is_not_a_poscar_reports_rather_than_crashes():
    from flexo2d.io import poscar_difference
    why = poscar_difference(_poscar(BASE), "not a POSCAR at all\n")
    assert why is not None and "could not be parsed" in why


def test_cartesian_coordinates_are_not_wrapped():
    """Wrapping is a statement about fractional coordinates. Applying it to
    Cartesian nm would call two atoms 1 nm apart the same atom."""
    from flexo2d.io import poscar_difference
    a = _poscar([(0.0, 0.0, 0.0), BASE[1]], mode="Cartesian")
    b = _poscar([(0.0, 0.0, 1.0), BASE[1]], mode="Cartesian")
    assert poscar_difference(a, b) is not None
