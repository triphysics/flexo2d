"""Unit tests for the generic machinery, with no reference to MoS2."""

import numpy as np
import pytest
import sympy as sp

from conftest import square_sheet


# ----------------------------------------------------------------- structure
def test_structure_validates_shapes():
    from flexo2d import Structure

    with pytest.raises(ValueError, match=r"positions must be"):
        Structure(["A"], np.zeros((1, 2)), np.eye(3))
    with pytest.raises(ValueError, match=r"cell must be"):
        Structure(["A"], np.zeros((1, 3)), np.eye(2))
    with pytest.raises(ValueError, match="species but"):
        Structure(["A", "B"], np.zeros((1, 3)), np.eye(3))


def test_series_rejects_inconsistent_configurations():
    from flexo2d import ConfigSeries, Structure

    a = Structure(["A", "B"], np.zeros((2, 3)), np.eye(3))
    b = Structure(["B", "A"], np.zeros((2, 3)), np.eye(3))
    c = Structure(["A"], np.zeros((1, 3)), np.eye(3))
    with pytest.raises(ValueError, match="different species order"):
        ConfigSeries([a, b])
    with pytest.raises(ValueError, match="same number of atoms"):
        ConfigSeries([a, c])
    with pytest.raises(ValueError, match="amplitudes for"):
        ConfigSeries([a, a], amplitudes=[0.0])


def test_wavevector_follows_cell_length():
    from flexo2d import ConfigSeries, Structure

    s = [
        Structure(["A"], np.zeros((1, 3)), np.diag([L, 1.0, 1.0]))
        for L in (2.0, 4.0)
    ]
    k = ConfigSeries(s).wavevectors()
    np.testing.assert_allclose(k, [np.pi, np.pi / 2])
    k2 = ConfigSeries(s).wavevectors(n_periods=3)
    np.testing.assert_allclose(k2, 3 * k)


def test_in_plane_area_and_mass_plane():
    from flexo2d import Structure

    s = Structure(
        ["C", "C"], np.array([[0.0, 0, 0.0], [0.0, 0, 2.0]]),
        np.diag([3.0, 4.0, 10.0]),
    )
    assert s.in_plane_area == pytest.approx(12.0)
    assert s.centered_on_mass_plane().positions[:, 2].tolist() == [-1.0, 1.0]


# ------------------------------------------------------------------ clusters
def test_neighbour_shell_shares_weights_and_tiles_once():
    from flexo2d import NeighbourShell

    sheet = square_sheet(n=6, a=0.25)
    cl = NeighbourShell("A", "B", cutoff=0.2).clusters(sheet)
    assert len(cl) == 6
    for c in cl:
        assert len(c.members) == 3                 # centre + two B neighbours
        np.testing.assert_allclose(c.weights, [1.0, 0.5, 0.5])
    # every B atom is accounted for exactly once across all clusters
    total = np.zeros(sheet.n_atoms)
    for c in cl:
        np.testing.assert_array_equal(
            c.offsets[0], np.zeros(3)
        )
        for m, w in zip(c.members, c.weights):
            total[m] += w
    np.testing.assert_allclose(total, 1.0)


def test_neighbour_shell_uses_periodic_images():
    from flexo2d import NeighbourShell

    sheet = square_sheet(n=4, a=0.25)
    cl = NeighbourShell("A", "B", cutoff=0.2).clusters(sheet)
    # the last A must bond across the x boundary, i.e. use a non-zero offset
    assert any(np.abs(c.offsets).max() > 0 for c in cl)


def test_cutoff_too_small_is_an_error():
    from flexo2d import NeighbourShell

    with pytest.raises(ValueError, match="cutoff is too small"):
        NeighbourShell("A", "B", cutoff=0.01).clusters(square_sheet())


def test_missing_centre_species_is_an_error():
    from flexo2d import NeighbourShell

    with pytest.raises(ValueError, match="no atoms of species"):
        NeighbourShell("Zz", "B", cutoff=0.2).clusters(square_sheet())


def test_report_shells_groups_and_counts():
    from flexo2d import NeighbourShell

    rows = NeighbourShell("A", "B", cutoff=0.2).report_shells(
        square_sheet(n=6, a=0.25), max_distance=0.5, n=6
    )
    d = [r[0] for r in rows]
    assert d == sorted(d)
    # first shell: two B at half the A spacing, per A centre
    assert rows[0][0] == pytest.approx(0.125)
    assert rows[0][1] == pytest.approx(2.0)
    assert rows[0][2:] == ("A", "B")


# ------------------------------------------------------------------- charges
def test_fixed_charges_reports_missing_species():
    from flexo2d import FixedCharges

    with pytest.raises(KeyError, match="no charge given"):
        FixedCharges({"A": 1.0}).charges(square_sheet())


def test_neutralize_removes_net_charge():
    from flexo2d import neutralize

    table = np.array([[1.0, 1.0, -1.0], [0.5, 0.5, 0.5]])
    out = neutralize(table)
    np.testing.assert_allclose(out.sum(axis=1), 0.0, atol=1e-14)
    # relative differences within a configuration are preserved
    np.testing.assert_allclose(np.diff(out[0]), np.diff(table[0]))


def test_neutralize_with_groups():
    from flexo2d import neutralize

    table = np.array([[1.0, 1.0, 1.0, 1.0]])
    out = neutralize(table, groups=[[0, 1], [2, 3]])
    np.testing.assert_allclose(out.sum(axis=1), 0.0, atol=1e-14)


def test_fourier_smooth_keeps_the_leading_harmonic():
    from flexo2d import fourier_smooth

    n = 64
    x = np.arange(n) * 2 * np.pi / n
    clean = 0.7 * np.cos(x)
    rng = np.random.default_rng(0)
    noisy = clean + 0.05 * rng.standard_normal(n)
    out = fourier_smooth(noisy, n_harmonics=3)
    assert np.std(out - clean) < np.std(noisy - clean)


def test_fourier_smooth_rejects_bad_input():
    from flexo2d import fourier_smooth

    with pytest.raises(ValueError, match="n_harmonics"):
        fourier_smooth(np.zeros(8), n_harmonics=0)
    with pytest.raises(ValueError, match="1D or 2D"):
        fourier_smooth(np.zeros((2, 2, 2)))


def test_atom_is_not_its_own_neighbour():
    """Centre and shell may be the same element (homonuclear sheets)."""
    import numpy as np

    from flexo2d import NeighbourShell, Structure

    # a 1D chain of one element: each atom has exactly two neighbours
    a = 0.142
    n = 8
    s = Structure(
        ["C"] * n,
        np.column_stack([np.arange(n) * a, np.zeros(n), np.zeros(n)]),
        np.diag([n * a, 10.0, 10.0]),
        pbc=(True, False, False),
    )
    cl = NeighbourShell("C", "C", cutoff=0.15).clusters(s)
    assert len(cl) == n
    for c in cl:
        assert len(c.members) == 3          # centre + two neighbours
        assert c.members[0] == c.center
        # the centre must not appear again at zero offset
        repeats = [
            i for i in range(1, len(c.members))
            if c.members[i] == c.center and not c.offsets[i].any()
        ]
        assert not repeats
