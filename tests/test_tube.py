"""Nanotube construction and the 1/R route to the transverse coefficient."""

import warnings

import numpy as np
import pytest

import flexo2d as fx
from flexo2d.lattice import cross2
from flexo2d.tube import _check_sheet_frame


A_MOS2 = 0.3160           # hexagonal lattice constant used in the hex tests
CHARGES = {"Mo": 1.083, "S": -0.5415}


@pytest.fixture(scope="module")
def hex_lattice():
    """Hexagonal lattice vectors, 60 degrees apart."""
    a1 = np.array([A_MOS2, 0.0])
    a2 = np.array([A_MOS2 / 2, A_MOS2 * np.sqrt(3) / 2])
    return a1, a2


@pytest.fixture(scope="module")
def mos2_primitive(mos2):
    """One primitive cell of flat MoS2, cut out of the shipped supercell.

    The shipped cell is a rectangular setting of the hexagonal lattice: rows of
    atoms alternate between y = 0.1575 and y = 0.3150 nm, so the true repeat
    along x is **two** Mo columns, not one. Slicing out a single column gives a
    cell that tiles into a structure with 0.176 nm Mo-S bonds instead of
    0.236 nm -- wrong, and quiet about it. The coordination assertion below is
    the guard.
    """
    series, _ = mos2
    flat = series.reference
    ax = flat.cell[0, 0] / 8.0
    sel = np.nonzero(
        (flat.positions[:, 0] >= -1e-6) & (flat.positions[:, 0] < ax - 1e-6)
    )[0]
    prim = fx.Structure(
        species=flat.species[sel],
        positions=flat.positions[sel],
        cell=np.diag([ax, flat.cell[1, 1], flat.cell[2, 2]]),
        label="MoS2",
    )
    shells = fx.NeighbourShell("Mo", "S", cutoff=0.30).report_shells(
        fx.supercell(prim, 8, 1, 1), max_distance=0.35, n=8
    )
    assert len(shells) == 1, f"primitive cell does not tile: shells {shells}"
    assert shells[0][1] == pytest.approx(6.0), "Mo should be 6-fold coordinated"
    return prim


@pytest.fixture(scope="module")
def mos2_hex():
    """1H-MoS2 on a genuine hexagonal lattice, built analytically.

    The shipped dataset uses a rectangular setting, whose awkward axis ratio
    makes chiral cells enormous. A hexagonal setting is what real chirality
    tests need, and it is what most 2D materials come in.
    """
    a, h = 0.3160, 0.1565
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a / 2, a * np.sqrt(3) / 2, 0.0])
    mo = np.zeros(3)
    s = a1 / 3.0 + a2 / 3.0
    return fx.Structure(
        species=["Mo", "S", "S"],
        positions=np.array([mo, s + [0, 0, h], s - [0, 0, h]]),
        cell=np.array([a1, a2, [0.0, 0.0, 2.0]]),
        label="MoS2-hex",
    )


# ------------------------------------------------------------------ chirality
@pytest.mark.parametrize(
    "n,m,kind,length_factor,n_cells",
    [
        (5, 5, "armchair", 1.0, 10),             # |T| = a
        (10, 10, "armchair", 1.0, 20),
        (9, 0, "zigzag", np.sqrt(3), 18),        # |T| = sqrt(3) a
        (18, 0, "zigzag", np.sqrt(3), 36),
    ],
)
def test_textbook_chiralities(hex_lattice, n, m, kind, length_factor, n_cells):
    """Armchair and zigzag reproduce the standard axial periods exactly."""
    a1, a2 = hex_lattice
    c = fx.chiral_cell(a1, a2, n, m)
    assert c.kind == kind
    assert c.n_cells == n_cells
    assert c.length == pytest.approx(length_factor * A_MOS2, rel=1e-12)
    assert c.circumference == pytest.approx(
        np.linalg.norm(n * a1 + m * a2), rel=1e-12
    )
    assert c.radius == pytest.approx(c.circumference / (2 * np.pi), rel=1e-12)


@pytest.mark.parametrize("n,m,n_cells", [(7, 3, 158), (6, 4, 76), (13, 7, 206)])
def test_chiral_cell_counts(hex_lattice, n, m, n_cells):
    """Genuinely chiral indices give the textbook cell counts."""
    a1, a2 = hex_lattice
    assert fx.chiral_cell(a1, a2, n, m).n_cells == n_cells


def test_chiral_vectors_are_perpendicular_to_machine_precision(hex_lattice):
    a1, a2 = hex_lattice
    for n, m in [(5, 5), (9, 0), (7, 3), (12, 3), (13, 7), (8, 2)]:
        c = fx.chiral_cell(a1, a2, n, m)
        assert c.residual < 1e-12
        assert abs(float(c.chiral_vector @ c.axial_vector)) < 1e-12


def test_chiral_cell_is_right_handed(hex_lattice):
    """A left-handed pair would silently mirror the tube."""
    a1, a2 = hex_lattice
    for n, m in [(5, 5), (9, 0), (7, 3), (3, 7)]:
        c = fx.chiral_cell(a1, a2, n, m)
        assert cross2(c.chiral_vector, c.axial_vector) > 0


def test_zero_indices_rejected(hex_lattice):
    a1, a2 = hex_lattice
    with pytest.raises(ValueError, match="must not both be zero"):
        fx.chiral_cell(a1, a2, 0, 0)


def test_collinear_lattice_rejected():
    with pytest.raises(ValueError, match="collinear"):
        fx.chiral_cell([1.0, 0.0], [2.0, 0.0], 5, 0)


# -------------------------------------------------- the incommensurate refusal
@pytest.mark.parametrize("n,m", [(10, 0), (0, 10), (8, 3), (7, 5)])
def test_oblique_lattice_is_refused_not_approximated(n, m):
    """An oblique lattice admits no commensurate tube.

    The best rational fit needs thousands of cells and is not perpendicular;
    returning it would hand the user a silently wrong 30,000-atom structure.
    """
    a1 = np.array([1.0, 0.0])
    theta = np.deg2rad(71.3)
    a2 = 1.37 * np.array([np.cos(theta), np.sin(theta)])
    with pytest.raises(ValueError, match="no exactly perpendicular|above max_cells"):
        fx.chiral_cell(a1, a2, n, m)


def test_max_cells_guard_can_be_raised_deliberately(hex_lattice):
    a1, a2 = hex_lattice
    with pytest.raises(ValueError, match="above max_cells"):
        fx.chiral_cell(a1, a2, 13, 7, max_cells=100)
    assert fx.chiral_cell(a1, a2, 13, 7, max_cells=300).n_cells == 206


# ------------------------------------------------------- general supercell
def test_planar_supercell_atom_count(mos2_primitive):
    """|det M| * N_basis atoms, no duplicates and none missed."""
    for nm, pq in [((4, 0), (0, 1)), ((6, 0), (0, 2)), ((5, 1), (-1, 5))]:
        sup = fx.planar_supercell(mos2_primitive, nm, pq)
        det = abs(nm[0] * pq[1] - nm[1] * pq[0])
        assert sup.n_atoms == det * mos2_primitive.n_atoms


def test_planar_supercell_matches_diagonal_supercell(mos2_primitive):
    """For a diagonal transformation it must agree with build.supercell."""
    general = fx.planar_supercell(mos2_primitive, (6, 0), (0, 1))
    diagonal = fx.supercell(mos2_primitive, 6, 1, 1)
    assert general.n_atoms == diagonal.n_atoms
    np.testing.assert_allclose(general.cell, diagonal.cell, atol=1e-12)

    # Same point set modulo the lattice, independent of atom ordering. The
    # comparison has to be modular: the shipped cell reports one coordinate as
    # -2e-7, so the two routines legitimately place that atom one lattice
    # vector apart.
    def wrapped(structure):
        """Point set keyed by lattice phase, which has no cell boundary.

        Plain fractional coordinates will not do: the atoms sit *on* the y = 0
        face (y/L = 0.4999997 and 0.9999994), so the two routines legitimately
        pick representatives one lattice vector apart. exp(2 pi i f) is
        continuous across the face and identifies them.
        """
        inv = np.linalg.inv(structure.cell[:2, :2])
        f = structure.positions[:, :2] @ inv
        phase = np.column_stack([
            np.cos(2 * np.pi * f[:, 0]), np.sin(2 * np.pi * f[:, 0]),
            np.cos(2 * np.pi * f[:, 1]), np.sin(2 * np.pi * f[:, 1]),
            structure.positions[:, 2],
        ])
        return np.array(sorted(map(tuple, np.round(phase, 5))))

    np.testing.assert_allclose(wrapped(general), wrapped(diagonal), atol=1e-5)


def test_planar_supercell_requires_a_clean_frame(mos2_primitive):
    skew = mos2_primitive.copy()
    skew.cell[0, 2] = 0.05                      # tilt a periodic vector out of plane
    with pytest.raises(ValueError, match="out-of-plane component"):
        _check_sheet_frame(skew)

    tilted = mos2_primitive.copy()
    tilted.cell[2, 0] = 0.5                     # vacuum vector no longer along z
    with pytest.raises(ValueError, match="must be along z"):
        _check_sheet_frame(tilted)


# ----------------------------------------------------------------- the roll
def test_roll_geometry(mos2_primitive):
    tube, cell = fx.roll(mos2_primitive, 48, 0, vacuum=1.0)
    assert tube.pbc == (False, False, True)
    assert tube.n_atoms == cell.n_cells * mos2_primitive.n_atoms
    # the axial repeat is the cell vector along z
    assert tube.cell[2, 2] == pytest.approx(cell.length, rel=1e-12)
    # radius recovered from the atoms themselves
    axis = np.array([tube.cell[0, 0] / 2, tube.cell[1, 1] / 2])
    r = np.linalg.norm(tube.positions[:, :2] - axis, axis=1)
    mo = tube.species == "Mo"
    assert r[mo].mean() == pytest.approx(cell.radius, rel=2e-3)
    assert r[mo].std() < 1e-9                   # Mo all on one cylinder


def test_roll_preserves_neutral_surface_arc_length(mos2_primitive):
    """The circumference equals the flat cell length -- an isometric bend."""
    for n in (24, 48, 96):
        _, cell = fx.roll(mos2_primitive, n, 0)
        flat_length = n * mos2_primitive.cell[0, 0]
        assert cell.circumference == pytest.approx(flat_length, rel=1e-12)
        assert 2 * np.pi * cell.radius == pytest.approx(flat_length, rel=1e-12)


def test_tube_is_centred_in_its_box(mos2_primitive):
    tube, cell = fx.roll(mos2_primitive, 48, 0, vacuum=1.0)
    axis = np.array([tube.cell[0, 0] / 2, tube.cell[1, 1] / 2])
    r = np.linalg.norm(tube.positions[:, :2] - axis, axis=1)
    gap_x = tube.cell[0, 0] / 2 - r.max()
    assert gap_x == pytest.approx(1.0, abs=1e-9)        # requested vacuum
    for col in (0, 1):
        lo = tube.positions[:, col].min()
        hi = tube.cell[col, col] - tube.positions[:, col].max()
        assert lo == pytest.approx(hi, abs=1e-9)        # symmetric


def test_tube_atoms_lie_inside_the_axial_cell(mos2_primitive):
    tube, cell = fx.roll(mos2_primitive, 32, 0)
    z = tube.positions[:, 2]
    assert z.min() >= -1e-9
    assert z.max() < cell.length + 1e-9


def test_tube_axial_periodicity(mos2_primitive):
    """Tiling along the axis must reproduce a seamless lattice.

    This is the periodic-boundary check: shift every atom by one axial period
    and the point set must be unchanged modulo the cell.
    """
    tube, cell = fx.roll(mos2_primitive, 32, 0)
    shifted = tube.positions.copy()
    shifted[:, 2] = np.mod(shifted[:, 2] + cell.length, cell.length)
    a = np.array(sorted(map(tuple, np.round(tube.positions, 7))))
    b = np.array(sorted(map(tuple, np.round(shifted, 7))))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_too_tight_a_tube_is_refused(mos2_primitive):
    """|h/R| >= 1 folds the inner wall through the axis."""
    with pytest.raises(ValueError, match="folds through the axis|h/R"):
        fx.roll(mos2_primitive, 1, 0)


def test_tight_tube_warns_about_bending_strain(mos2_primitive):
    with pytest.warns(RuntimeWarning, match="bending strain"):
        fx.roll(mos2_primitive, 4, 0, max_bending_strain=0.1)


# ------------------------------------------- clustering survives the curvature
def test_neighbour_shell_works_unchanged_on_a_tube(mos2_primitive):
    """The existing partition machinery needs no tube-specific code."""
    flat = fx.supercell(mos2_primitive, 48, 1, 1)
    tube, _ = fx.roll(mos2_primitive, 48, 0)
    shell = fx.NeighbourShell("Mo", "S", cutoff=0.30)

    flat_clusters = shell.clusters(flat)
    tube_clusters = shell.clusters(tube)
    assert len(tube_clusters) == len(flat_clusters)
    assert {len(c.members) for c in tube_clusters} == {7}       # Mo + 6 S


def test_curvature_splits_the_bond_shell(mos2_primitive):
    """Outer bonds stretch, inner bonds compress -- the signature of bending."""
    flat = fx.supercell(mos2_primitive, 32, 1, 1)
    tube, _ = fx.roll(mos2_primitive, 32, 0)
    shell = fx.NeighbourShell("Mo", "S", cutoff=0.30)

    flat_shells = shell.report_shells(flat, max_distance=0.32, n=6)
    tube_shells = shell.report_shells(tube, max_distance=0.32, n=6)
    assert len(flat_shells) == 1                      # one 6-fold shell
    assert len(tube_shells) > 1                       # split by curvature
    flat_d = flat_shells[0][0]
    tube_d = [s[0] for s in tube_shells]
    assert min(tube_d) < flat_d < max(tube_d)


# --------------------------------------------------------------- the physics
def test_areal_polarization_scales_as_one_over_R(mos2_primitive):
    """P_r * R is a constant: the response is linear in curvature."""
    series = fx.tube_series(
        mos2_primitive, [(32, 0), (48, 0), (64, 0), (96, 0), (128, 0)]
    )
    shell = fx.NeighbourShell("Mo", "S", cutoff=0.30)
    charges = fx.FixedCharges(CHARGES)
    products = []
    for i, (tube, cell) in enumerate(series):
        p_r, _ = fx.radial_polarization(
            tube, cell, charges.charges(tube, i), shell
        )
        products.append(p_r * cell.radius)
    products = np.array(products)
    assert np.ptp(products) / abs(products.mean()) < 1e-3


def test_tube_flexo_reproduces_the_reference_value(mos2_primitive):
    """Rigid-ion transverse coefficient of MoS2 from the 1/R route.

    Reference value from an independent implementation of the same model
    (radial dipole of each Mo-centred unit, summed, over the tube area).
    """
    series = fx.tube_series(
        mos2_primitive, [(16, 0), (24, 0), (32, 0), (48, 0), (64, 0), (96, 0)]
    )
    result = fx.tube_flexo(
        series, fx.FixedCharges(CHARGES), fx.NeighbourShell("Mo", "S", cutoff=0.30)
    )
    assert result.f_curvature == pytest.approx(0.104138, rel=2e-3)
    assert abs(result.intercept) < 1e-3


def test_the_factor_of_two_convention_is_explicit(mos2_primitive):
    """f3131 (modes.py) = -2 * f_curvature, by definition, not by accident.

    `modes.py` responds to d/dx of u_zx = (1/2) dU_z/dx, while this module
    responds to the curvature kappa = -d2U_z/dx2.
    """
    series = fx.tube_series(mos2_primitive, [(48, 0), (96, 0)])
    result = fx.tube_flexo(
        series, fx.FixedCharges(CHARGES), fx.NeighbourShell("Mo", "S", cutoff=0.30)
    )
    assert result.f_modes_convention == pytest.approx(-2.0 * result.f_curvature)
    # and the sign is opposite to the curvature-convention value
    assert np.sign(result.f_modes_convention) == -np.sign(result.f_curvature)


def test_coefficient_is_insensitive_to_chirality(mos2_hex):
    """The transverse coefficient is a material property, not an edge property.

    An armchair and a zigzag tube of nearly equal radius must give essentially
    the same coefficient. Their radii differ by ~2% here, so a few percent of
    spread is curvature-squared, not anisotropy.
    """
    shell = fx.NeighbourShell("Mo", "S", cutoff=0.30)
    charges = fx.FixedCharges(CHARGES)
    values = {}
    for nm in [(10, 10), (17, 0)]:
        tube, cell = fx.roll(mos2_hex, *nm)
        p_r, _ = fx.radial_polarization(tube, cell, charges.charges(tube, 0), shell)
        values[nm] = p_r * cell.radius
    assert values[(10, 10)] == pytest.approx(values[(17, 0)], rel=0.05)


def test_hexagonal_sheet_rolls_with_correct_coordination(mos2_hex):
    """A genuine hexagonal lattice, armchair and zigzag and chiral alike."""
    shell = fx.NeighbourShell("Mo", "S", cutoff=0.30)
    for nm in [(10, 10), (17, 0), (8, 2)]:
        tube, cell = fx.roll(mos2_hex, *nm, max_bending_strain=0.5)
        clusters = shell.clusters(tube)
        assert len(clusters) == cell.n_cells
        assert {len(c.members) for c in clusters} == {7}


def test_single_tube_gives_a_slope_through_the_origin(mos2_primitive):
    series = fx.tube_series(mos2_primitive, [(64, 0)])
    result = fx.tube_flexo(
        series, fx.FixedCharges(CHARGES), fx.NeighbourShell("Mo", "S", cutoff=0.30)
    )
    assert result.intercept == 0.0
    assert result.f_curvature == pytest.approx(
        result.polarizations[0] * result.radii[0], rel=1e-12
    )


# ------------------------------------------------------------ the area trap
def test_in_plane_area_is_the_wrong_area_for_a_tube(mos2_primitive):
    """Regression guard for a trap that fails silently.

    `Structure.in_plane_area` returns the vacuum box cross-section, which for
    a tube is an order of magnitude larger than the wall area. Anything
    computing intensive units for a tube must use `tube_surface_area`.
    """
    tube, cell = fx.roll(mos2_primitive, 48, 0, vacuum=1.0)
    true_area = fx.tube_surface_area(cell.radius, cell.length)
    assert true_area == pytest.approx(2 * np.pi * cell.radius * cell.length)
    assert tube.in_plane_area / true_area > 5.0


# --------------------------------------------------------------------- series
def test_tube_series_is_ordered_by_decreasing_curvature(mos2_primitive):
    series = fx.tube_series(mos2_primitive, [(96, 0), (32, 0), (64, 0)])
    assert list(series.radii) == sorted(series.radii)
    assert np.all(np.diff(series.curvatures) < 0)
    np.testing.assert_allclose(series.curvatures, 1.0 / series.radii, rtol=1e-12)


def test_tube_series_accepts_bare_integers(mos2_primitive):
    series = fx.tube_series(mos2_primitive, [32, 48])
    assert [(c.n, c.m) for c in series.cells] == [(32, 0), (48, 0)]


def test_tube_series_areas(mos2_primitive):
    series = fx.tube_series(mos2_primitive, [(32, 0), (64, 0)])
    for area, cell in zip(series.areas, series.cells):
        assert area == pytest.approx(2 * np.pi * cell.radius * cell.length)


def test_write_tube_poscars_round_trip(mos2_primitive, tmp_path):
    series = fx.tube_series(mos2_primitive, [(32, 0), (48, 0)])
    paths = fx.write_tube_poscars(str(tmp_path), series)
    assert [p.split("/")[-1] for p in paths] == ["POSCAR_00.vasp", "POSCAR_01.vasp"]

    back = fx.read_poscar(paths[0])
    tube, cell = series[0]
    assert back.n_atoms == tube.n_atoms
    np.testing.assert_allclose(back.cell, tube.cell, atol=1e-9)
    # the comment line carries the chirality, so the file is self-describing
    assert f"({cell.n},{cell.m})" in open(paths[0]).readline()


def test_tube_series_rejects_mismatched_inputs(mos2_primitive):
    tube, cell = fx.roll(mos2_primitive, 32, 0)
    with pytest.raises(ValueError, match="tubes but"):
        fx.TubeSeries(tubes=[tube, tube], cells=[cell])
    with pytest.raises(ValueError, match="at least one tube"):
        fx.TubeSeries(tubes=[], cells=[])


def test_the_probe_report_refuses_to_call_itself_a_coefficient(mos2_primitive):
    """It is a geometry fingerprint, and the report has to say so.

    The number is +0.273 nV.m for h-BN where the true flexovoltage is
    -0.2009 -- wrong sign -- so a report that reads like a coefficient is
    actively misleading. It must name the alternative too, or the reader is
    told what not to use without being told what to use.
    """
    series = fx.tube_series(mos2_primitive, [(48, 0), (96, 0)])
    text = fx.tube_flexo(
        series, fx.FixedCharges(CHARGES), fx.NeighbourShell("Mo", "S", cutoff=0.30)
    ).report()
    assert "NOT the flexoelectric coefficient" in text
    assert "radial_moment" in text
    # Both conventions are still printed, so the two routes stay comparable.
    assert "-2f convention" in text
    assert "slope" in text


# --------------------------------------------- a puckered rectangular sheet
#
# Everything above is a hexagonal trilayer, in which no atom sits on a cell
# face and the two chalcogens are the only coincident pair in projection. A
# phosphorene cell is neither: its atoms sit at x = 0 and x = 1/2 exactly, and
# it is 0.21 nm thick. Both of those broke the code that the MoS2 tests pass.

@pytest.fixture(scope="module")
def phosphorene():
    """Puckered rectangular sheet, Pmna, a = 0.33 nm, b = 0.462 nm."""
    a, b, t = 0.330, 0.462, 0.105
    frac = [(0.0, 0.0893), (0.0, 0.9107), (0.5, 0.4107), (0.5, 0.5893)]
    z = [t, -t, t, -t]
    pos = np.array([[fx_ * a, fy * b, zz] for (fx_, fy), zz in zip(frac, z)])
    return fx.Structure(
        species=["P"] * 4,
        positions=pos,
        cell=np.array([[a, 0, 0], [0, b, 0], [0, 0, 2.0]]),
        label="P",
    )


@pytest.mark.parametrize("nm,pq", [
    ((0, 8), (-1, 0)), ((8, 0), (0, 1)), ((0, 4), (-1, 0)),
    ((1, 1), (-1, 1)), ((2, 0), (0, 3)),
])
def test_planar_supercell_counts_atoms_on_a_cell_face(phosphorene, nm, pq):
    """Atoms at x = 0 and x = 1/2 exactly must not be double counted.

    The supercell used to wrap every lattice image into the new cell and
    deduplicate on a 1e-6 integer grid. A coordinate that lands on a half-grid
    tie -- which x = 0 and x = 1/2 of a centrosymmetric cell do -- rounds up
    or down according to the last bit of a sum, so the same physical site got
    two different keys and the supercell came out with 34 atoms instead of 32.
    Which cells to tile is now decided in exact integer arithmetic.
    """
    sup = fx.planar_supercell(phosphorene, nm, pq)
    n_cells = abs(nm[0] * pq[1] - nm[1] * pq[0])
    assert sup.n_atoms == n_cells * phosphorene.n_atoms
    # and no two atoms coincide
    d = sup.positions[:, None, :] - sup.positions[None, :, :]
    r = np.linalg.norm(d, axis=2)
    np.fill_diagonal(r, np.inf)
    assert r.min() > 0.1, "the supercell contains coincident atoms"


def test_planar_supercell_rejects_a_cell_with_two_atoms_in_one_place():
    """A duplicate in the input would be repeated n_cells times over."""
    s = fx.Structure(
        species=["C", "C"],
        positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        cell=np.array([[0.25, 0, 0], [0, 0.25, 0], [0, 0, 2.0]]),
    )
    with pytest.raises(ValueError, match="coincide"):
        fx.planar_supercell(s, (2, 0), (0, 2))


def test_planar_supercell_keeps_a_trilayer_that_is_coincident_in_projection():
    """Mo with S above and below is not a duplicate: the test is in 3D."""
    a = A_MOS2
    s = fx.Structure(
        species=["Mo", "S", "S"],
        positions=np.array([[0, 0, 0], [0, 0, 0.1565], [0, 0, -0.1565]]),
        cell=np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 2.0]]),
    )
    assert fx.planar_supercell(s, (3, 0), (0, 2)).n_atoms == 18


@pytest.mark.parametrize("nm", [(12, 0), (16, 0), (0, 12), (0, 16)])
def test_roll_preserves_the_bond_graph_of_a_puckered_sheet(phosphorene, nm):
    """Three neighbours per atom, with a clear gap to the fourth.

    A fixed cutoff cannot test this: rolling contracts the inner-wall bonds
    and stretches the outer ones, so any single cutoff slices the distribution
    and produces coordination numbers that say nothing. The cutoff-free
    statement is that the gap between the third and fourth neighbour survives.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tube, cell = fx.roll(phosphorene, *nm, vacuum=1.0)
    assert tube.n_atoms == cell.n_cells * phosphorene.n_atoms

    reps = np.arange(-1, 2)
    d = np.concatenate([
        np.linalg.norm(
            tube.positions[None, :, :] + k * tube.cell[2] - tube.positions[:, None, :],
            axis=2,
        ) + (np.diag(np.full(tube.n_atoms, np.inf)) if k == 0 else 0.0)
        for k in reps
    ], axis=1)
    d.sort(axis=1)
    assert (d[:, 2] < 0.26).all(), "a third neighbour is missing"
    assert (d[:, 3] / d[:, 2] > 1.15).all(), "the bond graph has merged"


def test_a_thick_sheet_rolled_tight_is_warned_about(phosphorene):
    """h/R = 0.25 already breaks the bond graph, so 0.3 was too permissive."""
    with pytest.warns(RuntimeWarning, match="bending strain"):
        fx.roll(phosphorene, 8, 0, vacuum=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fx.roll(phosphorene, 16, 0, vacuum=1.0)      # h/R = 0.125, no warning


# ------------------------------------------- the point group, as an invariant
@pytest.mark.parametrize("orbit,kind", [
    ([(1, 0), (0, 1), (1, -1), (-1, 0), (0, -1), (-1, 1)], "zigzag"),
    ([(1, 1), (2, -1), (1, -2), (-1, -1), (-2, 1), (-1, 2)], "armchair"),
    ([(3, 0), (0, 3), (3, -3), (-3, 0), (0, -3), (-3, 3)], "zigzag"),
    ([(2, 2), (4, -2), (2, -4), (-2, -2), (-4, 2), (-2, 4)], "armchair"),
])
def test_achiral_orbits_are_geometrically_identical(hex_lattice, orbit, kind):
    """The six members of an achiral family must give the *same* tube.

    This is the test that caught the real failure. Half of each orbit makes
    one of ``C.a1``, ``C.a2`` vanish exactly, and the vanishing one was
    detected with a 1e-12 threshold. On a lattice read from a file the
    quantity is 1e-7 rather than 0, so the ratio that fixes the axial vector
    diverged: ``(2,-1)`` came out at 2 primitive cells and its partner
    ``(1,-2)`` at 9405023, with an axial period of 1.2 mm. Nothing was
    inconsistent enough to raise -- the direction was simply dropped from
    `tube_candidates` and would have been dropped from a user's series.
    """
    a1, a2 = hex_lattice
    # a lattice as a file gives it: a2 a few 1e-7 short of the ideal hexagon
    a2 = a2 * (1.0 - 3e-7)
    cells = [fx.chiral_cell(a1, a2, n, m) for n, m in orbit]
    for c in cells:
        assert c.kind == kind, f"({c.n},{c.m}) called {c.kind}, not {kind}"
    assert len({c.n_cells for c in cells}) == 1, \
        f"cell counts differ: {[(c.n, c.m, c.n_cells) for c in cells]}"
    radii = np.array([c.radius for c in cells])
    lengths = np.array([c.length for c in cells])
    assert radii == pytest.approx(radii[0], rel=1e-6)
    assert lengths == pytest.approx(lengths[0], rel=1e-6)


# ----------------------------------------------- reading a tube back from disk
def test_read_poscar_can_be_told_the_periodicity(tmp_path, mos2_hex):
    """A POSCAR does not record pbc, so the reader has to be able to be told."""
    tube, _ = fx.roll(mos2_hex, 12, 12, vacuum=1.0)
    assert tuple(tube.pbc) == (False, False, True)
    path = str(tmp_path / "POSCAR")
    fx.write_poscar(path, tube)

    assert tuple(fx.read_poscar(path).pbc) == (True, True, False)
    back = fx.read_poscar(path, pbc=(False, False, True))
    assert tuple(back.pbc) == (False, False, True)
    assert np.allclose(np.sort(back.positions, axis=0),
                       np.sort(tube.positions, axis=0), atol=1e-6)


def test_tube_flexo_refuses_a_tube_that_came_back_as_a_slab(tmp_path, mos2_hex):
    """The pbc trap, caught rather than documented.

    `read_poscar` must assume a slab, because the format carries no
    periodicity. For a tube that is wrong in the one direction that matters:
    the neighbour search stops wrapping along the axis, so every atom within a
    bond length of the axial seam loses a neighbour and its cluster is built
    short. Nothing about the geometry is wrong and nothing warns -- the
    polarization is simply off by about 10%, which is the same size as the
    quantity being measured. This showed up in a real h-BN analysis.
    """
    tube, cell = fx.roll(mos2_hex, 12, 12, vacuum=1.0)
    path = str(tmp_path / "POSCAR")
    fx.write_poscar(path, tube)
    charges = fx.FixedCharges(CHARGES)
    shell = fx.NeighbourShell("Mo", ["S"], cutoff=0.30)

    as_slab = fx.read_poscar(path)
    with pytest.raises(ValueError, match="periodic along z only"):
        fx.tube_flexo(
            fx.TubeSeries(tubes=[as_slab], cells=[cell], sheet=mos2_hex),
            charges, shell)

    as_tube = fx.read_poscar(path, pbc=(False, False, True))
    from_disk = fx.tube_flexo(
        fx.TubeSeries(tubes=[as_tube], cells=[cell], sheet=mos2_hex),
        charges, shell)
    in_memory = fx.tube_flexo(
        fx.TubeSeries(tubes=[tube], cells=[cell], sheet=mos2_hex),
        charges, shell)
    assert from_disk.polarizations[0] == pytest.approx(
        in_memory.polarizations[0], rel=1e-9)


def test_the_slab_default_really_does_change_the_answer(tmp_path, mos2_hex):
    """Pin the size of the error the guard exists to prevent.

    If this ever comes out negligible, the guard can be relaxed to a warning.
    While it is tens of percent, it has to be an error.
    """
    tube, cell = fx.roll(mos2_hex, 12, 12, vacuum=1.0)
    path = str(tmp_path / "POSCAR")
    fx.write_poscar(path, tube)
    shell = fx.NeighbourShell("Mo", ["S"], cutoff=0.30)
    q = fx.FixedCharges(CHARGES)

    good = fx.read_poscar(path, pbc=(False, False, True))
    bad = fx.read_poscar(path)
    p_good, _ = fx.radial_polarization(good, cell, q.charges(good), shell)
    p_bad, _ = fx.radial_polarization(bad, cell, q.charges(bad), shell)
    assert abs(p_bad / p_good - 1.0) > 0.02, (
        f"the slab default now costs only {100*abs(p_bad/p_good-1):.2f}%"
    )
