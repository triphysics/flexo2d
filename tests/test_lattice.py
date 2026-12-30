"""Lattice classification, primitive-cell reduction, and reading a unit cell.

The point of this module is that an input POSCAR can be perfectly valid and
still not be the cell the chiral indices are conventionally taken on. These
tests pin down the three ways that happens -- wrong frame, supercell, wrong
setting -- and the invariant that matters: whichever of them is thrown at the
reader, the tube coefficient that comes out is the same number.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import flexo2d as fx
from flexo2d.lattice import cross2


A = 0.3160                 # a hexagonal lattice constant, nm
H = 0.1565                 # half the S-S separation, nm
CHARGES = {"Mo": 1.083, "S": -0.5415}
SQRT3 = float(np.sqrt(3.0))


# --------------------------------------------------------------- helpers
def hex_sheet(gamma: float = 60.0, a: float = A) -> fx.Structure:
    """1H-MoS2 on a hexagonal lattice, in either the 60 or 120 setting."""
    a1 = np.array([a, 0.0, 0.0])
    sign = 1.0 if gamma == 60.0 else -1.0
    a2 = np.array([sign * a / 2, a * SQRT3 / 2, 0.0])
    s = a1 / 3.0 + a2 / 3.0
    return fx.Structure(
        species=["Mo", "S", "S"],
        positions=np.array([np.zeros(3), s + [0, 0, H], s - [0, 0, H]]),
        cell=np.array([a1, a2, [0.0, 0.0, 2.0]]),
        label=f"MoS2-hex-{gamma:.0f}",
    )


def bare_sheet(a1, a2, z: float = 2.0) -> fx.Structure:
    """A one-atom sheet on an arbitrary lattice, for metric-only tests."""
    cell = np.zeros((3, 3))
    cell[0, :2] = a1
    cell[1, :2] = a2
    cell[2, 2] = z
    return fx.Structure(species=["C"], positions=[[0.0, 0.0, 0.0]], cell=cell)


def rotation(axis, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * (kx @ kx)


def rigidly_moved(structure: fx.Structure, *, order=(2, 0, 1)) -> fx.Structure:
    """The same crystal, rotated in space and with its vectors renamed.

    A rotation applied to both the cell and the positions is a rigid motion:
    the physics cannot change. Permuting the rows then renames which vector is
    called the vacuum. Anything that reads this file must recover the original.
    """
    rot = rotation([0.3, 0.5, 0.81], 0.7)
    return fx.Structure(
        species=structure.species,
        positions=structure.positions @ rot.T,
        cell=(structure.cell @ rot.T)[list(order)],
        label="rigidly moved",
    )


def bond_shells(sheet: fx.Structure, nx: int = 4, ny: int = 4):
    """Mo-S neighbour shells of a tiled sheet, as ``(distance, count)`` pairs.

    Tiling a cell and looking at the bonds is the only check that catches a
    cell which is self-consistent but not the crystal: the algebra of a wrong
    cell is perfectly happy, the chemistry is not.
    """
    shells = fx.NeighbourShell("Mo", "S", cutoff=0.30).report_shells(
        fx.supercell(sheet, nx, ny, 1), max_distance=0.35, n=8
    )
    return [(float(d), float(c)) for d, c, *_ in shells]


# ----------------------------------------------------------- classification
@pytest.mark.parametrize("kind,a1,a2", [
    ("hexagonal", [A, 0], [A / 2, A * SQRT3 / 2]),
    ("hexagonal", [A, 0], [-A / 2, A * SQRT3 / 2]),
    ("square", [0.4, 0], [0, 0.4]),
    ("rectangular", [0.330, 0], [0, 0.453]),
    ("rectangular", [0.315, 0], [0, 0.315 * SQRT3]),
    ("centred-rectangular", [0.4, 0],
     [0.4 * np.cos(np.radians(100)), 0.4 * np.sin(np.radians(100))]),
    ("oblique", [0.4, 0],
     [0.548 * np.cos(np.radians(71.3)), 0.548 * np.sin(np.radians(71.3))]),
])
def test_classify_five_bravais_lattices(kind, a1, a2):
    assert fx.classify_lattice(a1, a2).kind == kind


def test_hexagonal_angle_is_canonical_in_both_settings():
    """The reduced angle is 60 for a hexagonal lattice, never 120.

    Both settings are equally reduced, so the reduction has an exact tie and
    the floating-point rounding of a quantity that is exactly 1/2 would
    otherwise decide the answer. Anything keyed on the angle -- the
    zigzag/armchair naming, the meaning of (n,m) -- would then flip at random.
    """
    for gamma in (60.0, 120.0):
        info = fx.classify_lattice(*hex_sheet(gamma).cell[:2])
        assert info.kind == "hexagonal"
        assert info.gamma == pytest.approx(60.0, abs=1e-6)
        assert info.reduced


@pytest.mark.parametrize("matrix", [
    [[1, 0], [0, 1]], [[1, 1], [0, 1]], [[3, 1], [2, 1]],
    [[1, 0], [5, 1]], [[-2, -1], [1, 1]], [[0, 1], [-1, 0]],
])
def test_classification_is_basis_independent(matrix):
    """The same lattice on any unimodular basis must classify the same way.

    This is the property that makes classification meaningful at all: a
    hexagonal lattice has infinitely many primitive bases and a user's POSCAR
    may be on any of them.
    """
    mat = np.array(matrix)
    assert abs(round(float(np.linalg.det(mat)))) == 1
    lat = mat @ np.array([[A, 0.0], [A / 2, A * SQRT3 / 2]])
    info = fx.classify_lattice(lat[0], lat[1])
    assert info.kind == "hexagonal"
    assert info.gamma == pytest.approx(60.0, abs=1e-9)
    assert info.a == pytest.approx(A, rel=1e-12)


def test_hexagonal_angle_is_deterministic_under_rotation_and_scale():
    """Sweep the tie, which falls at mu = 1/2 exactly, in floating point."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = float(rng.uniform(0.2, 0.6))
        theta = float(rng.uniform(0.0, 2 * np.pi))
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        for sign in (1.0, -1.0):
            info = fx.classify_lattice(
                rot @ np.array([a, 0.0]),
                rot @ np.array([sign * a / 2, a * SQRT3 / 2]),
            )
            assert info.kind == "hexagonal"
            assert info.gamma == pytest.approx(60.0, abs=1e-6)


def test_reduced_flag_is_false_for_a_skew_basis():
    a1 = np.array([A, 0.0])
    a2 = np.array([A / 2 + 2 * A, A * SQRT3 / 2])     # a2 + 2 a1
    info = fx.classify_lattice(a1, a2)
    assert info.kind == "hexagonal"                   # still the same lattice
    assert not info.reduced
    assert info.a == pytest.approx(A, rel=1e-12)
    assert info.b == pytest.approx(A, rel=1e-12)


def test_right_handed_flag():
    assert fx.classify_lattice([A, 0], [A / 2, A * SQRT3 / 2]).right_handed
    assert not fx.classify_lattice([A, 0], [A / 2, -A * SQRT3 / 2]).right_handed


@pytest.mark.parametrize("a1,a2,r1,r2,every", [
    ([A, 0], [A / 2, A * SQRT3 / 2], Fraction(1, 2), Fraction(1), True),
    ([0.4, 0], [0, 0.4], Fraction(0), Fraction(1), True),
    ([0.3, 0], [0, 0.6], Fraction(0), Fraction(4), True),
    ([0.315, 0], [0, 0.315 * SQRT3], Fraction(0), Fraction(3), True),
    ([0.330, 0], [0, 0.453], Fraction(0), None, False),
])
def test_metric_rationality_decides_commensurability(a1, a2, r1, r2, every):
    """Every (n,m) is commensurate exactly when r1 and r2 are both rational."""
    info = fx.classify_lattice(a1, a2)
    assert info.r1_exact == r1
    assert info.r2_exact == r2
    assert info.all_chiralities is every


def test_irrational_metric_is_not_mistaken_for_rational():
    """The denominator ceiling has to be small or everything looks rational.

    The best rational approximation with denominator <= D sits within about
    1/D^2 of any real number, so a generous ceiling would accept irrational
    ratios. pi is the honest test case.
    """
    info = fx.classify_lattice([0.3, 0], [0, 0.3 * np.pi ** 0.5])
    assert info.r2 == pytest.approx(np.pi, rel=1e-12)
    assert info.r2_exact is None


# --------------------------------------------------------------- reduction
def test_gauss_reduce_is_unimodular_and_preserves_the_lattice():
    a1 = np.array([A, 0.0])
    a2 = np.array([A / 2 + 3 * A, A * SQRT3 / 2 - 0.0])
    transform, lat = fx.gauss_reduce(a1, a2)
    assert abs(round(float(np.linalg.det(transform)))) == 1
    # the reduced basis is an integer combination of the given one ...
    assert np.allclose(lat, transform @ np.array([a1, a2]))
    # ... and the given one is an integer combination of the reduced one
    back = np.array([a1, a2]) @ np.linalg.inv(lat)
    assert np.allclose(back, np.round(back), atol=1e-9)
    assert np.linalg.norm(lat[0]) <= np.linalg.norm(lat[1]) + 1e-12


def test_gauss_reduce_rejects_a_collinear_pair():
    with pytest.raises(ValueError, match="collinear"):
        fx.gauss_reduce([1.0, 0.0], [2.0, 0.0])


def test_transform_sheet_preserves_the_crystal():
    sheet = hex_sheet()
    out = fx.transform_sheet(sheet, [[1, 0], [1, 1]])
    assert out.n_atoms == sheet.n_atoms
    assert out.in_plane_area == pytest.approx(sheet.in_plane_area, rel=1e-12)
    assert np.allclose(bond_shells(out), bond_shells(sheet), rtol=1e-9)


def test_transform_sheet_refuses_a_non_unimodular_matrix():
    with pytest.raises(ValueError, match="determinant"):
        fx.transform_sheet(hex_sheet(), [[2, 0], [0, 1]])


@pytest.mark.parametrize("given", [60.0, 120.0])
@pytest.mark.parametrize("target", [60.0, 120.0])
def test_standardize_sheet_sets_the_hexagonal_convention(given, target):
    out = fx.standardize_sheet(hex_sheet(given), hexagonal_gamma=target)
    v1, v2 = out.cell[0, :2], out.cell[1, :2]
    gamma = np.degrees(np.arccos(
        v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))
    ))
    assert gamma == pytest.approx(target, abs=1e-6)
    assert cross2(v1, v2) > 0                               # right handed
    assert abs(out.cell[0, 1]) < 1e-12                      # a1 along x
    assert out.n_atoms == 3


def test_standardize_sheet_fixes_a_left_handed_basis():
    a1 = np.array([A, 0.0, 0.0])
    a2 = np.array([A / 2, -A * SQRT3 / 2, 0.0])             # left handed
    s = a1 / 3.0 + a2 / 3.0
    sheet = fx.Structure(
        species=["Mo", "S", "S"],
        positions=np.array([np.zeros(3), s + [0, 0, H], s - [0, 0, H]]),
        cell=np.array([a1, a2, [0.0, 0.0, 2.0]]),
    )
    assert not fx.classify_lattice(a1, a2).right_handed
    out = fx.standardize_sheet(sheet)
    assert fx.classify_lattice(out.cell[0], out.cell[1]).right_handed


def test_standardize_sheet_rejects_a_nonsense_angle():
    with pytest.raises(ValueError, match="60 or 120"):
        fx.standardize_sheet(hex_sheet(), hexagonal_gamma=90.0)


# -------------------------------------------------------------- primitivity
def test_centring_translations_finds_none_in_a_primitive_cell():
    assert fx.centring_translations(hex_sheet()) == []


def test_shipped_cell_is_a_sixteen_fold_supercell(mos2):
    """The shipped MoS2 cell is a centred rectangular setting, not primitive.

    This is the trap the whole module exists for: the cell looks like a plain
    rectangle, and the repeat along x spans two Mo columns rather than one.
    """
    series, _ = mos2
    flat = series.reference
    shifts = fx.centring_translations(flat)
    assert len(shifts) == 15                     # 16 cells, minus the identity

    prim, n_copies = fx.primitive_sheet(flat)
    assert n_copies == 16
    assert prim.n_atoms == 3
    assert prim.in_plane_area == pytest.approx(flat.in_plane_area / 16, rel=1e-9)

    info = fx.classify_lattice(prim.cell[0], prim.cell[1])
    assert info.kind == "hexagonal"
    assert info.a == pytest.approx(0.3150, rel=1e-4)


def test_reduced_cell_tiles_into_real_bonds(mos2):
    """The reduction has to be checked against the chemistry, not the algebra.

    A cell can tile perfectly and still be wrong: cutting one Mo column out of
    the shipped rectangle gives a cell whose images sit 0.176 nm apart instead
    of 0.236 nm. Coordination number and bond length catch that; nothing about
    the cell itself does.
    """
    series, _ = mos2
    prim, _ = fx.primitive_sheet(series.reference)
    shells = bond_shells(prim)
    assert len(shells) == 1, f"more than one Mo-S shell below 0.35 nm: {shells}"
    distance, count = shells[0][0], shells[0][1]
    assert distance == pytest.approx(0.2360, abs=5e-4)
    assert count == pytest.approx(6.0)


def test_primitive_sheet_is_idempotent(mos2):
    series, _ = mos2
    prim, _ = fx.primitive_sheet(series.reference)
    again, n_copies = fx.primitive_sheet(prim)
    assert n_copies == 1
    assert again is prim


@pytest.mark.parametrize("nm,pq,n_cells", [
    ((2, 0), (0, 2), 4),            # a diagonal supercell
    ((2, 1), (-1, 2), 5),           # a non-diagonal one, denominator 5
    ((3, 1), (-1, 3), 10),
])
def test_primitive_sheet_undoes_a_general_supercell(nm, pq, n_cells):
    """Reduction has to work for a skew supercell, not just a diagonal one."""
    prim = hex_sheet()
    big = fx.planar_supercell(prim, nm, pq)
    assert big.n_atoms == n_cells * prim.n_atoms

    back, n_copies = fx.primitive_sheet(big)
    assert n_copies == n_cells
    assert back.n_atoms == prim.n_atoms
    assert back.in_plane_area == pytest.approx(prim.in_plane_area, rel=1e-9)
    assert fx.classify_lattice(back.cell[0], back.cell[1]).kind == "hexagonal"


def test_hand_cut_two_cell_is_itself_reducible(mos2):
    """The 6-atom cell used in test_tube.py is the orthorhombic 2-cell.

    It is a valid cell -- it tiles, and the tube results from it are right --
    but it is not primitive, which is exactly the distinction this module
    draws. Cutting *one* Mo column instead of two, which is the obvious thing
    to do by eye, gives a cell that is not valid at all.
    """
    series, _ = mos2
    flat = series.reference
    ax = flat.cell[0, 0] / 8.0
    sel = np.nonzero(
        (flat.positions[:, 0] >= -1e-6) & (flat.positions[:, 0] < ax - 1e-6)
    )[0]
    hand_cut = fx.Structure(
        species=flat.species[sel], positions=flat.positions[sel],
        cell=np.diag([ax, flat.cell[1, 1], flat.cell[2, 2]]),
    )
    assert hand_cut.n_atoms == 6

    prim, n_copies = fx.primitive_sheet(hand_cut)
    assert n_copies == 2
    assert prim.n_atoms == 3
    assert fx.classify_lattice(prim.cell[0], prim.cell[1]).kind == "hexagonal"
    assert bond_shells(prim)[0][0] == pytest.approx(0.2360, abs=5e-4)

    # half that cell, which is what "one column" looks like, tiles into bonds
    # no MoS2 has: 0.176 nm instead of 0.236 nm.
    half = fx.Structure(
        species=hand_cut.species[:3], positions=hand_cut.positions[:3],
        cell=np.diag([ax / 2, flat.cell[1, 1], flat.cell[2, 2]]),
    )
    assert bond_shells(half)[0][0] < 0.20


# ------------------------------------------------------------------- frame
def test_reorient_sheet_recovers_a_rotated_renamed_cell(mos2):
    series, _ = mos2
    flat = series.reference
    moved = rigidly_moved(flat)
    assert abs(moved.cell[2, 2]) < np.linalg.norm(moved.cell[2])   # not along z

    out = fx.reorient_sheet(moved)
    assert np.allclose(out.cell[0, 2], 0.0, atol=1e-9)
    assert np.allclose(out.cell[1, 2], 0.0, atol=1e-9)
    assert np.allclose(out.cell[2, :2], 0.0, atol=1e-9)
    assert out.cell[2, 2] > 0
    assert cross2(out.cell[0, :2], out.cell[1, :2]) > 0
    # the in-plane lattice is the original one, up to the rotation
    assert out.in_plane_area == pytest.approx(flat.in_plane_area, rel=1e-9)


def test_reorient_sheet_honours_an_explicit_vacuum_axis(mos2):
    series, _ = mos2
    moved = rigidly_moved(series.reference)         # vacuum is vector 0
    out = fx.reorient_sheet(moved, vacuum_axis=0)
    assert out.cell[2, 2] == pytest.approx(
        np.linalg.norm(moved.cell[0]), rel=1e-9
    )


def test_reorient_sheet_refuses_a_cell_with_no_vacuum():
    """A bulk-like cell has no thin direction, and guessing one would be wrong."""
    grid = np.array([[i, j, k] for i in range(3) for j in range(3)
                     for k in range(3)], dtype=float) / 3.0
    bulk = fx.Structure(
        species=["C"] * len(grid),
        positions=grid @ np.diag([0.5, 0.5, 0.5]),
        cell=np.diag([0.5, 0.5, 0.5]),
    )
    with pytest.raises(ValueError, match="vacuum"):
        fx.reorient_sheet(bulk)


def test_reorient_sheet_warns_about_a_slanted_vacuum_vector(mos2):
    series, _ = mos2
    flat = series.reference
    cell = flat.cell.copy()
    cell[2] = cell[2] + 0.25 * cell[0]              # lean the vacuum in plane
    slanted = fx.Structure(species=flat.species, positions=flat.positions,
                           cell=cell)
    with pytest.warns(RuntimeWarning, match="not perpendicular"):
        out = fx.reorient_sheet(slanted)
    assert np.allclose(out.cell[2, :2], 0.0, atol=1e-12)


# ---------------------------------------------------------------- pipeline
def test_prepare_sheet_warns_and_reduces(mos2):
    series, _ = mos2
    with pytest.warns(RuntimeWarning, match="supercell"):
        sheet = fx.prepare_sheet(series.reference)
    assert sheet.n_atoms == 3
    info = fx.classify_lattice(sheet.cell[0], sheet.cell[1])
    assert info.kind == "hexagonal"
    assert info.reduced and info.right_handed
    # the neutral plane sits at z = 0, which is what roll() preserves
    w = sheet.masses
    assert float(np.sum(w * sheet.positions[:, 2]) / np.sum(w)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_prepare_sheet_leaves_a_prepared_sheet_alone():
    sheet = hex_sheet().centered_on_mass_plane()
    out = fx.prepare_sheet(sheet)
    assert out.n_atoms == sheet.n_atoms
    assert np.allclose(np.abs(out.cell), np.abs(sheet.cell), atol=1e-12)


def test_read_sheet_round_trips_an_awkward_poscar(mos2, tmp_path):
    """Rotated, renamed, and a 16-fold supercell -- and still the same cell.

    This is the invariant that matters for reading someone else's POSCAR: the
    file can be awkward in every way at once and the prepared sheet is the
    same one.
    """
    series, _ = mos2
    path = tmp_path / "POSCAR.awkward"
    fx.write_poscar(str(path), rigidly_moved(series.reference))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        from_file = fx.read_sheet(str(path))
        direct = fx.prepare_sheet(series.reference)

    assert from_file.n_atoms == direct.n_atoms == 3
    for sheet in (from_file, direct):
        info = fx.classify_lattice(sheet.cell[0], sheet.cell[1])
        assert info.kind == "hexagonal"
        assert info.a == pytest.approx(0.3150, rel=1e-4)
        assert info.gamma == pytest.approx(60.0, abs=1e-5)
    assert np.allclose(bond_shells(from_file), bond_shells(direct), rtol=1e-6)


def test_read_sheet_gives_the_same_coefficient_as_the_clean_path(mos2, tmp_path):
    """The whole point: an awkward input file changes the answer by nothing."""
    series, _ = mos2
    path = tmp_path / "POSCAR.awkward"
    fx.write_poscar(str(path), rigidly_moved(series.reference))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sheets = [fx.read_sheet(str(path)), fx.prepare_sheet(series.reference)]
        values = []
        for sheet in sheets:
            tubes = fx.tube_series(sheet, [(8, 0), (12, 0), (16, 0)])
            values.append(fx.tube_flexo(
                tubes, fx.FixedCharges(CHARGES),
                fx.NeighbourShell("Mo", "S", cutoff=0.30),
            ).f_curvature)
    assert values[0] == pytest.approx(values[1], rel=1e-9)


def test_lattice_report_says_the_useful_things(mos2):
    series, _ = mos2
    text = fx.lattice_report(series.reference)
    assert "primitive  : no" in text
    assert "centring" in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prepared = fx.prepare_sheet(series.reference)
    text = fx.lattice_report(prepared)
    assert "hexagonal" in text
    assert "primitive  : yes" in text
    assert "every (n, m) is commensurate" in text
    assert "zigzag" in text


# ------------------------------------------------------ what tubes are allowed
def test_candidates_on_a_hexagonal_lattice():
    cands = {(c.n, c.m): c for c in fx.tube_candidates(hex_sheet(), max_index=2)}
    assert (1, 0) in cands and cands[(1, 0)].kind == "zigzag"
    assert (1, 1) in cands and cands[(1, 1)].kind == "armchair"
    # the achiral families are the only ones with a short axial period
    assert cands[(1, 0)].length == pytest.approx(A * SQRT3, rel=1e-9)
    assert cands[(1, 1)].length == pytest.approx(A, rel=1e-9)


def test_candidates_collapse_to_the_axes_on_a_generic_rectangle():
    """An irrational (b/a)^2 leaves only the two directions already at 90 deg."""
    sheet = bare_sheet([0.330, 0], [0, 0.453])
    pairs = {(c.n, c.m) for c in fx.tube_candidates(sheet, max_index=3)}
    assert pairs == {(1, 0), (0, 1)}


def test_candidates_on_a_rhombic_lattice_are_its_rectangular_axes():
    """|a1| = |a2| makes (1,1) and (1,-1) perpendicular at any angle.

    So commensurability is not simply "is the metric rational": specific
    directions can survive an irrational metric, which is why the candidates
    are enumerated rather than deduced.
    """
    g = np.radians(100.0)
    sheet = bare_sheet([0.4, 0], [0.4 * np.cos(g), 0.4 * np.sin(g)])
    info = fx.classify_lattice(sheet.cell[0], sheet.cell[1])
    assert not info.all_chiralities
    pairs = {(c.n, c.m) for c in fx.tube_candidates(sheet, max_index=3)}
    assert pairs == {(1, 1), (1, -1)}


def test_candidates_are_empty_on_an_oblique_lattice():
    g = np.radians(71.3)
    sheet = bare_sheet([0.4, 0], [0.548 * np.cos(g), 0.548 * np.sin(g)])
    assert fx.tube_candidates(sheet, max_index=3, max_cells=40) == []


def test_candidates_are_ordered_by_cost():
    sizes = [c.n_cells for c in fx.tube_candidates(hex_sheet(), max_index=3)]
    assert sizes == sorted(sizes)


# ---------------------------------------------------- naming the achiral sets
@pytest.mark.parametrize("n,m,kind", [
    (1, 0, "zigzag"), (0, 1, "zigzag"), (1, -1, "zigzag"), (9, 0, "zigzag"),
    (1, 1, "armchair"), (2, -1, "armchair"), (1, -2, "armchair"),
    (5, 5, "armchair"), (2, 1, "chiral"), (7, 3, "chiral"),
])
def test_achiral_families_in_the_60_setting(n, m, kind):
    """(n,0) and (n,n) are not the whole story: the families have six members.

    Each is an orbit of the hexagonal point group, so the zigzag set is
    m = 0, n = 0, n + m = 0 and the armchair set is n = m, 2n + m = 0,
    n + 2m = 0. The geometric check is the length: |C| is an integer multiple
    of a for zigzag and of sqrt(3) a for armchair.
    """
    cell = fx.chiral_cell(*hex_sheet(60.0).cell[:2], n, m)
    assert cell.lattice == "hexagonal-60"
    assert cell.kind == kind
    ratio = cell.circumference / A
    if kind == "zigzag":
        assert ratio == pytest.approx(round(ratio), abs=1e-9)
    elif kind == "armchair":
        assert ratio / SQRT3 == pytest.approx(round(ratio / SQRT3), abs=1e-9)


@pytest.mark.parametrize("n,m,kind", [
    (1, 0, "zigzag"), (1, 1, "zigzag"), (5, 5, "zigzag"),
    (1, -1, "armchair"), (1, 2, "armchair"), (2, 1, "armchair"),
    (3, 1, "chiral"),
])
def test_achiral_families_swap_in_the_120_setting(n, m, kind):
    """Half of each family changes name between the two settings.

    (n,n) is armchair at gamma = 60 and zigzag at gamma = 120. Both settings
    are reduced and both are used in practice, so the setting has to travel
    with the indices.
    """
    cell = fx.chiral_cell(*hex_sheet(120.0).cell[:2], n, m)
    assert cell.lattice == "hexagonal-120"
    assert cell.kind == kind


def test_kind_declines_to_guess_on_a_skew_basis():
    a1 = np.array([A, 0.0])
    a2 = np.array([A / 2 + 2 * A, A * SQRT3 / 2])
    cell = fx.chiral_cell(a1, a2, 9, 0)
    assert cell.lattice == "hexagonal"
    assert cell.kind == "unknown"


def test_kind_on_a_non_hexagonal_lattice_is_axial_or_chiral():
    a1, a2 = np.array([0.4, 0.0]), np.array([0.0, 0.4])
    assert fx.chiral_cell(a1, a2, 3, 0).kind == "axial"
    assert fx.chiral_cell(a1, a2, 2, 1).kind == "chiral"


# ------------------------------------------------------------------ guards
def test_check_sheet_lattice_warns_about_a_supercell(mos2):
    series, _ = mos2
    with pytest.warns(RuntimeWarning, match="supercell"):
        fx.check_sheet_lattice(series.reference)


def test_check_sheet_lattice_warns_about_a_skew_basis():
    sheet = fx.transform_sheet(hex_sheet(), [[1, 0], [2, 1]])
    with pytest.warns(RuntimeWarning, match="not reduced"):
        fx.check_sheet_lattice(sheet)


def test_check_sheet_lattice_warns_about_the_120_setting():
    with pytest.warns(RuntimeWarning, match="gamma = 120"):
        fx.check_sheet_lattice(hex_sheet(120.0))


def test_check_sheet_lattice_is_quiet_on_a_prepared_sheet():
    sheet = fx.prepare_sheet(hex_sheet())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fx.check_sheet_lattice(sheet)


def test_tube_series_checks_the_lattice_once_not_per_tube(mos2):
    """A series must not emit one identical warning per tube."""
    series, _ = mos2
    with pytest.warns(RuntimeWarning) as record:
        fx.tube_series(series.reference, [(1, 0), (2, 0), (3, 0)])
    supercell_warnings = [
        w for w in record if "supercell" in str(w.message)
    ]
    assert len(supercell_warnings) == 1


# ------------------------------------------- real files, real round-off
#
# The three tests below came out of feeding the module two unit cells written
# by someone else -- an h-BN primitive cell in the 120 setting and a
# phosphorene cell with b/a = 1.4 -- rather than cells built here from exact
# arithmetic. Both broke it, and neither looks remarkable in a text editor.

@pytest.mark.parametrize("noise", [0.0, 1e-9, 3e-7, 1e-5, 1e-4])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_hexagonal_setting_does_not_depend_on_file_round_off(sign, noise):
    """The 60-vs-120 tie must be broken by rule, not by the last digits.

    A hexagonal lattice has a 60 and a 120 setting that are the same lattice,
    so the reduction is exactly tied and something has to break it. An
    h-BN POSCAR written to sixteen digits had ``|a2|`` short of ``|a1|`` by
    4e-8 relative -- the author had rounded ``a*sqrt(3)/2`` somewhere -- which
    is enormous next to a tie resolved at 1e-12. The setting that came back
    was therefore decided by that round-off, and with it which ``(n,m)`` the
    report called zigzag.
    """
    a = 0.2504
    a2y = a * SQRT3 / 2 * (1.0 - noise)
    info = fx.classify_lattice([a, 0.0], [sign * a / 2, a2y])
    assert info.kind == "hexagonal"
    assert info.gamma == pytest.approx(60.0, abs=0.02)
    assert info.r1_exact == Fraction(1, 2)
    assert info.r2_exact == Fraction(1)
    assert info.all_chiralities


def test_a_hexagonal_cell_in_the_120_setting_is_standardized_once():
    """`prepare_sheet` must be a fixed point after one application.

    While the tie was decided by round-off, `classify_lattice` reported 120
    for a cell that was already at 60 and handed out a transform that put it
    back to 120; `standardize_sheet` then flipped it to 60 again. The geometry
    was right by cancellation, and the report contradicted it.
    """
    a = 0.2504
    sheet = bare_sheet([a, 0.0], [-a / 2, a * SQRT3 / 2 * (1.0 - 3e-7)])
    first = fx.standardize_sheet(sheet)
    info = fx.classify_lattice(first.cell[0], first.cell[1])
    assert info.gamma == pytest.approx(60.0, abs=0.02)
    assert info.transform.tolist() == [[1, 0], [0, 1]]
    second = fx.standardize_sheet(first)
    assert np.allclose(second.cell, first.cell, atol=1e-12)


def test_a_denominator_of_25_is_still_a_rational_metric():
    """b/a = 1.4 gives r2 = 49/25: every chirality really is commensurate.

    The ceiling on the denominator was 12, which called this cell irrational
    while `tube_candidates` went on finding chiral tubes on it -- the verdict
    and the enumeration disagreed. The ceiling has to clear the denominators
    that real tabulated cells produce.
    """
    sheet = bare_sheet([0.330, 0.0], [0.0, 0.462])
    info = fx.classify_lattice(sheet.cell[0], sheet.cell[1])
    assert info.r2_exact == Fraction(49, 25)
    assert info.all_chiralities
    pairs = {(c.n, c.m) for c in fx.tube_candidates(sheet, max_index=2,
                                                    max_cells=4000)}
    assert {(1, 0), (0, 1), (1, 1), (1, -1)} <= pairs
    report = fx.lattice_report(sheet)
    assert "every (n, m) is commensurate" in report
    assert "denominator of 25" in report


def test_the_rational_ceiling_still_rejects_an_irrational_metric():
    """Raising the ceiling must not make everything look rational."""
    for ratio in (np.pi ** 0.5, 0.453 / 0.330, 2.0 ** 0.25, 1.0 + 5.0 ** 0.5):
        info = fx.classify_lattice([0.3, 0.0], [0.0, 0.3 * ratio])
        assert info.r2_exact is None, f"b/a = {ratio} accepted as rational"
        assert not info.all_chiralities


def test_report_names_the_families_for_the_basis_as_given():
    """A cell handed over at 120 must be described at 120, not canonically.

    `classify_lattice` canonicalises a hexagonal lattice to the 60 setting, so
    `info.gamma` is 60 whichever setting came in. The report printed that
    number and then named the achiral families for it -- telling the holder of
    a 120-setting cell that `(n,n)` is armchair, when on their basis it is
    zigzag. `ChiralCell.kind` had it right all along, so the report
    contradicted the thing it was describing.
    """
    given = fx.lattice_report(hex_sheet(120.0))
    assert "the basis as given: 120" in given
    assert "gamma = 120.0 deg as given" in given
    assert "armchair is (n,-n)" in given

    standard = fx.lattice_report(hex_sheet(60.0))
    assert "as given" in standard
    assert "the basis as given:" not in standard
    assert "(n,n) is armchair" in standard

    # and the naming agrees with what roll() will actually build
    for gamma, armchair in [(60.0, (3, 3)), (120.0, (3, -3))]:
        sheet = hex_sheet(gamma)
        cell = fx.chiral_cell(sheet.cell[0], sheet.cell[1], *armchair)
        assert cell.kind == "armchair"
        assert f"{gamma:.1f} deg as given" in fx.lattice_report(sheet)
