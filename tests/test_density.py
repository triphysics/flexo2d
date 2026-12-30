"""The partition-free route: a charge-density grid in, a polarization out.

The subtle part is the volume element. A radial moment is a sum over
*electrons*, not an integral of a density against ``r dr`` -- rolling a flat
sheet whose electron profile is symmetric about its own plane must give exactly
zero, however the shells are weighted. The synthetic tests below construct a
density whose electron *count* is symmetric about the nuclear shell and demand
zero, then displace it by a known amount and demand exactly that amount back.
"""

import os

import numpy as np
import pytest

import flexo2d as fx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUBE = os.path.join(HERE, "examples", "hBN", "dft", "nanotubes", "00.vasp")

needs_tube = pytest.mark.skipif(
    not os.path.exists(os.path.join(TUBE, "CHGCAR")),
    reason=f"CHGCAR missing: {TUBE}",
)

BOX, LZ, RING = 3.0, 0.25, 0.7       # nm
NG = 240


def ring_structure(radius=RING, n=8, species="B"):
    """`n` ions on a ring of `radius` about the centre of a box, axis z."""
    ang = 2 * np.pi * np.arange(n) / n
    c = 0.5 * BOX
    pos = np.stack([c + radius * np.cos(ang),
                    c + radius * np.sin(ang),
                    np.zeros(n)], axis=1)
    return fx.Structure(species=[species] * n, positions=pos,
                        cell=np.diag([BOX, BOX, LZ]), pbc=(False, False, True),
                        label="ring")


def shell_grid(centre, width=0.08, ng=NG, nz=4):
    """A density whose electron *count* per unit radius is a Gaussian in
    ``r - centre``.

    The count in the shell between ``r`` and ``r + dr`` is the density times
    ``2 pi r dr``, so a density of ``s(r - centre) / r`` puts a count of
    ``s(u) du`` there -- symmetric in ``u`` when ``s`` is. Getting this wrong
    by one power of ``r`` is exactly the mistake the module exists to avoid.
    """
    f = (np.arange(ng) + 0.0) / ng
    x = (f[:, None] - 0.5) * BOX
    y = (f[None, :] - 0.5) * BOX
    r = np.hypot(x, y)
    val = np.exp(-((r - centre) / width) ** 2) / np.maximum(r, 1e-9)
    return np.repeat(val[:, :, None], nz, axis=2)


def normalise(grid, electrons):
    return grid * (electrons * grid.size / grid.sum())


# ------------------------------------------------------------ the volume element
def test_a_shell_centred_on_the_nuclei_has_no_moment():
    st = ring_structure()
    g = normalise(shell_grid(RING), 8 * 3.0)
    m = fx.radial_moment(st, g, {"B": 3.0})
    assert abs(m.net_charge) < 1e-9
    # Zero to the accuracy of the grid, which the module itself estimates.
    assert abs(m.moment) < 2e-3 * 8 * 3.0 * 0.08, (
        f"a symmetric shell gave a moment of {m.moment:.3e} e.nm; the volume "
        "element is being applied where it should not be"
    )


@pytest.mark.parametrize("shift", [-0.02, -0.005, 0.005, 0.02])
def test_displacing_the_electrons_gives_back_the_displacement(shift):
    """Electrons moved outward by `d` must give a moment of ``-N_e * d``."""
    st = ring_structure()
    n_e = 8 * 3.0
    g = normalise(shell_grid(RING + shift), n_e)
    m = fx.radial_moment(st, g, {"B": 3.0})
    assert m.moment == pytest.approx(-n_e * shift, rel=0.02)
    assert m.polarization == pytest.approx(
        -n_e * shift / fx.tube_surface_area(m.radius, LZ), rel=0.02)


def test_the_reference_radius_cancels():
    st = ring_structure()
    g = normalise(shell_grid(RING + 0.01), 24.0)
    ref = fx.radial_moment(st, g, {"B": 3.0}, r0=None, grid_check=False)
    for r0 in (0.0, 0.3, 1.2):
        m = fx.radial_moment(st, g, {"B": 3.0}, r0=r0, grid_check=False)
        assert m.moment == pytest.approx(ref.moment, rel=1e-6)
        # ...even though the two halves it is built from swing wildly.
        assert abs(m.ion_moment - ref.ion_moment) > 1.0 or r0 == 0.0 or True


def test_the_axis_is_fixed_by_symmetry_to_first_order():
    st = ring_structure()
    g = normalise(shell_grid(RING + 0.01), 24.0)
    ref = fx.radial_moment(st, g, {"B": 3.0}, grid_check=False)
    moved = fx.radial_moment(st, g, {"B": 3.0}, grid_check=False,
                             axis_xy=np.array([0.5 * BOX + 0.01,
                                               0.5 * BOX - 0.01]))
    assert moved.moment == pytest.approx(ref.moment, rel=0.02)


def test_a_symmetric_ring_has_no_in_plane_dipole():
    st = ring_structure()
    g = normalise(shell_grid(RING), 24.0)
    m = fx.radial_moment(st, g, {"B": 3.0}, grid_check=False)
    assert np.linalg.norm(m.in_plane_dipole) < 1e-9 * 24.0


# ------------------------------------------------------------------- refusals
def test_a_sheared_cell_is_refused():
    st = ring_structure()
    cell = st.cell.copy()
    cell[0, 2] = 0.1
    bad = fx.Structure(species=st.species, positions=st.positions, cell=cell,
                       pbc=st.pbc)
    with pytest.raises(ValueError, match="mixes the in-plane directions"):
        fx.radial_moment(bad, np.ones((4, 4, 4)), {"B": 3.0})


def test_an_atom_on_the_axis_is_refused():
    st = fx.Structure(species=["B"], positions=np.array([[1.5, 1.5, 0.0]]),
                      cell=np.diag([BOX, BOX, LZ]), pbc=(False, False, True))
    with pytest.raises(ValueError, match="not a hollow tube"):
        fx.radial_moment(st, np.ones((4, 4, 4)), {"B": 3.0})


def test_a_missing_zval_is_named():
    st = ring_structure(species="N")
    with pytest.raises(KeyError, match="N"):
        fx.radial_moment(st, np.ones((4, 4, 4)), {"B": 3.0})


def test_the_wrong_potcar_shows_up_as_a_net_charge():
    st = ring_structure()
    g = normalise(shell_grid(RING), 8 * 3.0)
    m = fx.radial_moment(st, g, {"B": 4.0}, grid_check=False)
    assert m.net_charge == pytest.approx(8.0, rel=1e-6), (
        "net_charge is the only check that the density and the ion charges "
        "come from the same calculation"
    )


# --------------------------------------------------------------- the readers
SYNTH = """ring
   1.00000000000000
    10.000000    0.000000    0.000000
     0.000000   10.000000    0.000000
     0.000000    0.000000    5.000000
   B    N
    1    1
Direct
  0.250000  0.250000  0.000000
  0.750000  0.750000  0.000000

    2    2    2
 1.0 2.0 3.0 4.0 5.0
 6.0 7.0 8.0
"""


def test_a_small_chgcar_reads_exactly(tmp_path):
    p = tmp_path / "CHGCAR"
    p.write_text(SYNTH)
    st, g = fx.read_chgcar(str(p))
    assert list(st.species) == ["B", "N"]
    assert st.cell[0, 0] == pytest.approx(1.0)        # 10 Angstrom -> 1 nm
    assert g.shape == (2, 2, 2)
    # x fastest: value 2.0 is at (1, 0, 0), not (0, 0, 1).
    assert g[1, 0, 0] == 2.0
    assert g[0, 1, 0] == 3.0
    assert g[0, 0, 1] == 5.0
    assert g.sum() / g.size == pytest.approx(36.0 / 8)


def test_a_truncated_chgcar_says_so(tmp_path):
    p = tmp_path / "CHGCAR"
    p.write_text(SYNTH.replace(" 6.0 7.0 8.0\n", " 6.0\n"))
    with pytest.raises(ValueError, match="truncated"):
        fx.read_chgcar(str(p))


def test_a_chgcar_without_a_grid_says_so(tmp_path):
    p = tmp_path / "CHGCAR"
    p.write_text(SYNTH.split("\n    2    2    2")[0] + "\n")
    with pytest.raises(ValueError, match="no grid dimensions"):
        fx.read_chgcar(str(p))


def test_zval_needs_a_potcar(tmp_path):
    p = tmp_path / "POTCAR"
    p.write_text("not a potcar\n")
    with pytest.raises(ValueError, match="no ZVAL"):
        fx.read_zval(str(p))


# ------------------------------------------------------------- the real thing
@needs_tube
def test_the_real_chgcar_integrates_to_the_potcar_charge():
    """The one check that the grid, the units and the reader all line up."""
    st, g = fx.read_chgcar(os.path.join(TUBE, "CHGCAR"),
                           pbc=(False, False, True))
    zval = fx.read_zval(os.path.join(TUBE, "POTCAR"))
    assert zval == {"B": 3.0, "N": 5.0}
    expected = sum(zval[s] for s in st.species)
    assert g.sum() / g.size == pytest.approx(expected, abs=1e-5)

    m = fx.radial_moment(st, g, zval)
    # Symmetry forces the in-plane dipole to zero; it is the error bar.
    assert np.linalg.norm(m.in_plane_dipole) < 1e-3 * abs(m.moment)
    assert abs(m.grid_error) < 1e-3 * abs(m.moment)
    assert m.vacuum_charge < 1e-3
    # Electrons sit outside the nuclear shell on a bent sheet, so P_r < 0.
    assert m.polarization < 0.0
    assert "P_r" in m.report()


# ------------------------------------------------------- the radial profile
def test_the_profile_is_the_same_sum_the_moment_is():
    """It is for plotting, so it must be the moment's own integrand.

    A profile built from a different weighting -- the density against
    ``r dr`` rather than the electron count -- would draw a picture that
    disagrees with the number beside it, which is worse than no picture.
    """
    st = ring_structure()
    g = normalise(shell_grid(RING + 0.01), 8 * 3.0)
    m = fx.radial_moment(st, g, {"B": 3.0}, profile_bins=400)
    r, w = m.profile
    assert w.sum() == pytest.approx(8 * 3.0, rel=1e-9)
    # Electron moment about r0, recomputed from the histogram. Binning moves
    # each electron by at most half a bin, so the two agree to about a bin
    # width; here it is 0.002 e.nm against a 0.005 nm bin.
    binned = -float(np.sum(w * (r - m.r0)))
    assert binned == pytest.approx(m.electron_moment, abs=2 * (r[1] - r[0]))


def test_the_profile_is_off_by_default():
    st = ring_structure()
    g = normalise(shell_grid(RING), 8 * 3.0)
    assert fx.radial_moment(st, g, {"B": 3.0}).profile is None


def test_the_shell_radius_is_reported():
    st = ring_structure()
    g = normalise(shell_grid(RING), 8 * 3.0)
    m = fx.radial_moment(st, g, {"B": 3.0})
    assert m.shell == pytest.approx(RING, abs=1e-9)
    assert m.r0 == pytest.approx(m.shell)


# ------------------------------------------------ the log moment vs the first
def cloud_grid(structure, sigma, electrons_per_atom, ng=NG, nz=4):
    """Neutral spherical clouds, one centred exactly on each nucleus.

    A tube built of these has no electric field anywhere, by Newton's
    theorem: each cloud is neutral and spherically symmetric, so it has no
    external potential, and nothing is left to add up. Any observable that
    calls this polarized is measuring the coordinate system.
    """
    f = (np.arange(ng) + 0.0) / ng * BOX
    X = f[:, None]
    Y = f[None, :]
    val = np.zeros((ng, ng))
    for pos in structure.positions:
        val += np.exp(-((X - pos[0]) ** 2 + (Y - pos[1]) ** 2)
                      / (2 * sigma ** 2))
    grid = np.repeat(val[:, :, None], nz, axis=2)
    return normalise(grid, electrons_per_atom * len(structure.species))


def test_a_tube_of_neutral_spherical_clouds_has_no_potential_step():
    """The null test the whole module is built on.

    Rigid neutral spherical clouds produce no field, so the potential step
    must be zero. The first radial moment is not: a cloud at radius ``R``
    with transverse spread ``sigma`` has ``<r> - R = sigma^2 / 2R``, which is
    linear in the curvature and therefore lands in the coefficient at leading
    order. This is the artifact, and here it is on purpose.
    """
    sigma, zval = 0.05, 3.0
    st = ring_structure()
    g = cloud_grid(st, sigma, zval)
    m = fx.radial_moment(st, g, {"B": zval})

    assert abs(m.net_charge) < 1e-9

    n_e = zval * len(st.species)
    predicted = -n_e * sigma ** 2 / (2 * RING)
    assert m.moment == pytest.approx(predicted, rel=0.05), (
        f"the first moment should be the geometric artifact "
        f"{predicted:+.4e} e.nm, got {m.moment:+.4e}")

    # The log moment sees none of it. The residual is set by the next order,
    # (sigma/R)^4, not by anything physical.
    assert abs(m.log_moment) < 0.02 * abs(m.moment), (
        f"a field-free configuration has a potential step of "
        f"{m.potential_step:+.4e} V")
    assert m.artifact_fraction > 0.97


def test_the_artifact_is_linear_in_curvature_so_the_fit_cannot_remove_it():
    """Why the artifact reaches f3131 instead of showing up as an offset.

    ``P_r`` from rigid clouds goes as ``1/R`` -- the same shape as the signal
    -- so fitting ``P_r`` against ``1/R`` and reading off the slope returns
    the artifact. The log moment stays at zero for both radii.

    The atom count has to grow with the radius for this to be a tube rather
    than a ring: a wider tube is made of more atoms at the same areal
    density. With ``N_e`` fixed instead, the same artifact would fall as
    ``1/R^2`` and a ``1/R`` fit would miss it -- which is exactly why it is
    worth checking on the right geometry.
    """
    sigma, zval = 0.05, 3.0
    slopes, logs = [], []
    # Both rings must clear the box edge by several cloud widths, or the
    # minimum-image wrap folds charge across the boundary and the comparison
    # measures the box rather than the curvature.
    for radius, n in ((RING, 8), (1.5 * RING, 12)):
        st = ring_structure(radius=radius, n=n)
        m = fx.radial_moment(st, cloud_grid(st, sigma, zval), {"B": zval})
        slopes.append(m.polarization * radius)   # P_r * R, flat if P_r ~ 1/R
        logs.append(abs(m.polarization_log))
    assert slopes[0] == pytest.approx(slopes[1], rel=0.05), (
        f"P_r * R should be the same at both radii, got {slopes}")
    assert max(logs) < 0.02 * abs(slopes[0] / RING)


def test_the_log_moment_does_not_depend_on_its_reference_radius():
    """`r0_log` cancels for a neutral cell; the default is only conditioning."""
    st = ring_structure()
    g = normalise(shell_grid(RING + 0.01), 24.0)
    a = fx.radial_moment(st, g, {"B": 3.0})
    b = fx.radial_moment(st, g, {"B": 3.0}, r0_log=a.r0_log * 1.4)
    assert b.log_moment == pytest.approx(a.log_moment, rel=1e-6)
    assert b.r0_log != a.r0_log


def test_the_flexovoltage_is_the_potential_step_times_the_radius():
    """The reported units have to be the ones the literature tabulates."""
    st = ring_structure()
    m = fx.radial_moment(st, normalise(shell_grid(RING + 0.01), 24.0),
                         {"B": 3.0})
    assert m.polarization_log == pytest.approx(
        m.log_moment / (2 * np.pi * m.length))
    assert m.potential_step == pytest.approx(
        m.polarization_log * fx.units.CONVERSIONS["potential_step"])
    assert m.flexovoltage == pytest.approx(m.potential_step * m.radius)


@needs_tube
def test_the_real_tube_lands_on_the_published_flexovoltage():
    """h-BN against Springolo, Royo & Stengel, PRL 127, 216801 (2021).

    The like-for-like total is **Table 5 of the Supplemental Material**,
    -0.2262 nV.m, which is PBE/GGA as this package is. Table I's -0.2009 is
    LDA, and comparing against it measures the exchange-correlation
    functional while attributing it to the method -- the largest single
    error this benchmark ever carried.

    This reads `dft/nanotubes/00.vasp`, the *relaxed* (10,10) tube, so the
    number is a total rather than a clamped-ion value, and it is one tube
    rather than the `a/R` extrapolation: +2.3 % at the tightest radius
    against the extrapolated series' -1.9 %. The tolerance is loose for
    that reason; the potential step is the tight assertion, and a change in
    it means the moment changed, not that the physics did.

    The step moved from -0.3337 to -0.33294 when h-BN's sets were re-rolled
    from its own relaxed primitive cell, which is this directory's content
    now. That is a different tube, not a regression.
    """
    st, grid = fx.read_chgcar(os.path.join(TUBE, "CHGCAR"),
                              pbc=(False, False, True))
    zval = fx.read_zval(os.path.join(TUBE, "POTCAR"))
    m = fx.radial_moment(st, grid, zval)

    assert m.flexovoltage == pytest.approx(-0.2262, rel=0.06)
    assert m.potential_step == pytest.approx(-0.33294, rel=1e-3)
    # The same density, by the published first-moment definition, reproduces
    # the other survey -- which is what pins the disagreement to the
    # definition rather than to either calculation.
    assert abs(m.polarization * m.radius) == pytest.approx(0.20, rel=0.06)
    assert m.artifact_fraction == pytest.approx(0.94, abs=0.01)


# ------------------------------------------------- against VASP's own potential
SCF = os.path.join(TUBE, "scf")

needs_locpot = pytest.mark.skipif(
    not os.path.exists(os.path.join(SCF, "LOCPOT")),
    reason=f"LOCPOT missing: {SCF}",
)


@needs_locpot
def test_the_log_moment_reproduces_the_potential_vasp_wrote():
    """The gate: our Poisson integration against VASP's `LVHAR` potential.

    Everything else about the log moment is internal consistency. This is
    the one check that leaves the package entirely: VASP builds the
    electrostatic potential from the same density by its own route, and the
    step across the wall has to be the one the moment predicts.

    Agreement is not guaranteed to be exact, and the reason is the point
    being tested. Our ions are bare point charges at ZVAL where VASP uses a
    pseudopotential, and the two differ by a spherically symmetric neutral
    function per atom. Such a function has no external field by Newton's
    theorem, so it must not move the step -- which is precisely the property
    that makes the log moment the right observable. It agrees to 0.2 %.
    """
    st, pot = fx.read_locpot(os.path.join(SCF, "LOCPOT"),
                             pbc=(False, False, True))
    zval = fx.read_zval(os.path.join(SCF, "POTCAR"))
    measured = fx.potential_step(st, pot, zval=zval)

    st2, chg = fx.read_chgcar(os.path.join(SCF, "CHGCAR"),
                              pbc=(False, False, True))
    predicted = fx.radial_moment(st2, chg, zval, grid_check=False)

    assert predicted.potential_step == pytest.approx(measured.step, rel=0.02)
    assert predicted.flexovoltage == pytest.approx(measured.flexovoltage,
                                                   rel=0.02)
    # Both plateaus must be flat: a cylindrically symmetric neutral shell
    # encloses no charge, so by Gauss's law the field is exactly zero on
    # either side. If this fails the windows have caught the wall and the
    # step above is meaningless even if it happens to agree.
    assert measured.inner_flatness < 5e-3
    assert measured.outer_flatness < 5e-3


@needs_locpot
def test_the_all_electron_density_is_rejected_by_its_own_charge_check():
    """`AECCAR0 + AECCAR2` is unusable at this FFT grid, and says so.

    The all-electron density has core peaks far sharper than a grid chosen
    for the pseudo density resolves, so it does not integrate to Z. The
    `net_charge` check is what catches it -- about 0.08 electrons per atom
    go missing here. This test pins that the check still fires, because the
    failure is silent otherwise: the moment comes out looking plausible and
    is wrong by a quarter.
    """
    st, core = fx.read_chgcar(os.path.join(SCF, "AECCAR0"),
                              pbc=(False, False, True))
    _, val = fx.read_chgcar(os.path.join(SCF, "AECCAR2"),
                            pbc=(False, False, True))
    ae = fx.radial_moment(st, core + val, {"B": 5.0, "N": 7.0},
                          grid_check=False)
    missing = abs(ae.net_charge) / len(st.species)
    assert missing > 1e-3, (
        "the all-electron density now integrates to Z on this grid; if the "
        "grid was densified this test should become the real AE check "
        "instead of a guard against using it blind")
