"""Born effective charges: reading them, and using them without getting the
frame wrong.

The point of this file is the second half. A Born charge tensor is defined in
the crystal frame of the flat cell, and a bent sheet rotates that frame from
place to place. Getting the rotation wrong does not produce a small error: for
h-BN, giving every atom its own frame instead of one frame per dipole cluster
inflates the flexoelectric coefficient by a factor of thirty, because the
0.15 nm bond vectors leak into the normal direction and swamp the 0.01 nm
bending displacement that carries the signal.
"""

import os
import warnings

import numpy as np
import pytest

import flexo2d as fx
from flexo2d.charges import BornCharges, atom_charges
from flexo2d.clusters import frames_from_normals, local_normals
from flexo2d.fields import cluster_centroid, cluster_dipole, cluster_net_charge

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Where the LEPSILON run lives. `examples/hBN/BEC/` is the convention the
#: other materials follow (`MoS2/BEC/`, `Phosphorene/BEC/`); `hBN/dft/BEC/`
#: is where an earlier one sat. Both are checked, because hard-coding one of
#: them is how five tests in this file silently started skipping when the run
#: moved -- the suite went from "1 skipped" to "6 skipped" and still said
#: "passed", which is the failure mode a skip has and an assert does not.
_BEC_CANDIDATES = (
    os.path.join(HERE, "examples", "hBN", "BEC"),
    os.path.join(HERE, "examples", "hBN", "dft", "BEC"),
)
BEC = next((d for d in _BEC_CANDIDATES
            if os.path.exists(os.path.join(d, "OUTCAR"))),
           _BEC_CANDIDATES[0])
OUTCAR = os.path.join(BEC, "OUTCAR")

needs_bec = pytest.mark.skipif(
    not os.path.exists(OUTCAR),
    reason="LEPSILON run missing, looked in: "
           + ", ".join(os.path.relpath(d, HERE) for d in _BEC_CANDIDATES),
)

# h-BN from the LEPSILON run, hard-coded so the physics tests below do not
# depend on the example files being present.
Z_PAR, Z_PERP = 2.70543, 0.26844
BN_TENSORS = {
    "B": np.diag([Z_PAR, Z_PAR, Z_PERP]),
    "N": np.diag([-Z_PAR, -Z_PAR, -Z_PERP]),
}


@pytest.fixture(scope="module")
def hbn_sheet():
    a = 0.2504
    cell = np.array([[a, 0.0, 0.0],
                     [-a / 2, a * np.sqrt(3) / 2, 0.0],
                     [0.0, 0.0, 2.0]])
    frac = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    return fx.Structure(species=["B", "N"], positions=frac @ cell, cell=cell,
                        pbc=(True, True, False), label="h-BN")


@pytest.fixture(scope="module")
def hbn_tube(hbn_sheet):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fx.roll(hbn_sheet, 10, 10)


# --------------------------------------------------------- reading the OUTCAR
@needs_bec
def test_born_charges_are_read_and_the_sum_rule_enforced():
    z = fx.read_born_charges(OUTCAR)
    assert z.shape == (2, 3, 3)
    assert z[0, 0, 0] == pytest.approx(2.7054, abs=2e-3)
    assert z[0, 1, 1] == pytest.approx(2.7054, abs=2e-3)
    assert z[0, 2, 2] == pytest.approx(0.2684, abs=2e-3)
    # N is B reversed, and the pair sums to zero exactly after the correction.
    assert np.abs(z.sum(axis=0)).max() < 1e-12


@needs_bec
def test_the_uncorrected_sum_rule_is_violated_only_slightly():
    raw = fx.read_born_charges(OUTCAR, enforce_sum_rule=False)
    worst = np.abs(raw.sum(axis=0)).max()
    assert 0.0 < worst < 0.01, (
        "a converged LEPSILON run should miss the acoustic sum rule by well "
        f"under 0.01 e; this one misses by {worst:.4f}"
    )


@needs_bec
def test_the_out_of_plane_born_charge_is_an_order_of_magnitude_smaller():
    """The fact the whole analysis turns on, pinned against the real file."""
    z = fx.read_born_charges(OUTCAR)
    assert z[0, 0, 0] / z[0, 2, 2] > 9.0


def test_a_large_sum_rule_violation_is_warned_about(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(
        " BORN EFFECTIVE CHARGES (in e, cummulative output)\n"
        " -------------------------------------------------\n"
        " ion    1\n"
        "    1     2.00000     0.00000     0.00000\n"
        "    2     0.00000     2.00000     0.00000\n"
        "    3     0.00000     0.00000     2.00000\n"
        " ion    2\n"
        "    1    -1.50000     0.00000     0.00000\n"
        "    2     0.00000    -1.50000     0.00000\n"
        "    3     0.00000     0.00000    -1.50000\n"
        "\n"
    )
    with pytest.warns(RuntimeWarning, match="acoustic sum rule"):
        z = fx.read_born_charges(str(p))
    assert np.abs(z.sum(axis=0)).max() < 1e-12


def test_a_run_without_lepsilon_says_so(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text("a perfectly ordinary relaxation\nenergy(sigma->0) =  -1.0\n")
    with pytest.raises(ValueError, match="LEPSILON"):
        fx.read_born_charges(str(p))


@needs_bec
def test_species_averaging_checks_the_atom_count():
    sp = fx.read_poscar(os.path.join(BEC, "POSCAR")).species
    by = fx.born_charges_by_species(OUTCAR, sp)
    assert set(by) == {"B", "N"}
    assert by["B"][2, 2] == pytest.approx(-by["N"][2, 2])
    with pytest.raises(ValueError, match="Born tensors but"):
        fx.born_charges_by_species(OUTCAR, ["B", "N", "B"])


@needs_bec
def test_the_other_lepsilon_outputs_parse():
    eps = fx.read_dielectric_tensor(OUTCAR)
    assert eps.shape == (3, 3)
    # Vacuum-diluted, so barely above 1, and in-plane above out-of-plane.
    assert 1.0 < eps[2, 2] < eps[0, 0] < 3.0
    piezo = fx.read_piezoelectric_tensor(OUTCAR)
    assert piezo.shape == (3, 6)
    # D3h: e_y,XX = -e_y,YY = e_x,XY, and nothing out of plane.
    assert piezo[1, 0] == pytest.approx(-piezo[1, 1], rel=1e-3)
    assert piezo[1, 0] == pytest.approx(piezo[0, 3], rel=1e-3)
    assert np.abs(piezo[2]).max() < 1e-4
    assert fx.read_energy(OUTCAR) == pytest.approx(-17.59604, abs=1e-4)
    # A single-point run never claims to have converged a relaxation.
    assert fx.reached_required_accuracy(OUTCAR) is False


# ------------------------------------------------------ what the model refuses
def test_an_anisotropic_in_plane_tensor_is_refused():
    with pytest.raises(ValueError, match="TabulatedCharges"):
        BornCharges({"P": np.diag([1.0, 1.4, 0.2])})


def test_a_tensor_that_mixes_in_plane_with_the_normal_is_refused():
    z = np.diag([1.0, 1.0, 0.2])
    z[0, 2] = z[2, 0] = 0.5
    with pytest.raises(ValueError, match="not the sheet normal"):
        BornCharges({"B": z})


def test_a_tensor_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        BornCharges({"B": np.eye(2)})


def test_a_missing_species_is_named(hbn_sheet):
    with pytest.raises(KeyError, match="N"):
        BornCharges({"B": np.eye(3)}).charge_tensors(hbn_sheet)


# ------------------------------------------------------------- local normals
def test_a_flat_sheet_has_normals_along_z(hbn_sheet):
    n = local_normals(hbn_sheet)
    assert np.abs(n[:, :2]).max() < 1e-12
    assert np.allclose(np.abs(n[:, 2]), 1.0)


def test_a_tubes_normals_are_radial(hbn_tube):
    tube, _ = hbn_tube
    n = local_normals(tube)
    radial = tube.positions - tube.positions.mean(axis=0)
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    assert np.abs(np.einsum("ij,ij->i", n, radial)).min() > 0.999


def test_a_trilayer_says_its_own_sublattice_is_not_planar(mos2):
    """The S sublattice of MoS2 has no normal, and no cutoff can give it one.

    In-plane S-S is 0.316 nm and S-S across the layer is 0.313 nm -- equal to
    one percent -- so the neighbour set is a prism, not a ring. The Mo
    sublattice is a genuine plane, hence `reference_species`.
    """
    series, _ = mos2
    flat = series.reference
    with pytest.warns(RuntimeWarning, match="not planar"):
        local_normals(flat)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        n = local_normals(flat, reference_species="Mo")
    assert np.abs(np.abs(n[:, 2]) - 1.0).max() < 1e-6


def test_too_few_neighbours_for_a_plane_is_an_error(hbn_sheet):
    with pytest.raises(ValueError, match="at least three"):
        local_normals(hbn_sheet, cutoff=0.05)


def test_frames_are_orthonormal_and_put_the_normal_third():
    rng = np.random.default_rng(0)
    n = rng.normal(size=(20, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    f = frames_from_normals(n)
    assert np.allclose(np.einsum("nij,nkj->nik", f, f), np.eye(3), atol=1e-12)
    assert np.allclose(f[:, :, 2], n)
    # A normal that is nearly parallel to x must still give a usable frame.
    f = frames_from_normals(np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(f[0].T @ f[0], np.eye(3), atol=1e-12)


# ------------------------------------------------------------- the physics
def test_an_isotropic_born_tensor_reproduces_the_scalar_model(hbn_tube):
    """A tensor model that is `q` times the identity must be the scalar model.

    This is the only guarantee that the tensor code path is not computing
    something else entirely.
    """
    tube, cell = hbn_tube
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    q = 1.37
    scalar = fx.FixedCharges({"B": q, "N": -q})
    tensor = BornCharges({"B": q * np.eye(3), "N": -q * np.eye(3)})
    p_s, _ = fx.radial_polarization(tube, cell, scalar.charges(tube), shell)
    p_t, _ = fx.radial_polarization(
        tube, cell, tensor.charge_tensors(tube), shell)
    assert p_t == pytest.approx(p_s, rel=1e-12)


def test_only_the_out_of_plane_born_charge_reaches_a_tubes_polarization(hbn_tube):
    """``P_r`` scales with ``Z_perp`` alone, exactly.

    With one frame per cluster the tensor dipole is ``Z_par`` times the part of
    the unit-charge dipole in the tangent plane plus ``Z_perp`` times the part
    along the normal. A tube's radial polarization reads off only the second,
    so changing the in-plane Born charge must not move it at all -- and the
    answer must be ``Z_perp`` times the unit-charge result.

    This is the regression test for getting the frame wrong. A per-atom frame
    lets the in-plane charge in through the back door and inflates the h-BN
    coefficient by a factor of 31.
    """
    tube, cell = hbn_tube
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    unit = fx.FixedCharges({"B": 1.0, "N": -1.0})
    p_unit, _ = fx.radial_polarization(tube, cell, unit.charges(tube), shell)

    p_born, _ = fx.radial_polarization(
        tube, cell, BornCharges(BN_TENSORS).charge_tensors(tube), shell)
    assert p_born == pytest.approx(Z_PERP * p_unit, rel=1e-10)

    doubled = {"B": np.diag([2 * Z_PAR, 2 * Z_PAR, Z_PERP]),
               "N": np.diag([-2 * Z_PAR, -2 * Z_PAR, -Z_PERP])}
    p_doubled, _ = fx.radial_polarization(
        tube, cell, BornCharges(doubled).charge_tensors(tube), shell)
    assert p_doubled == pytest.approx(p_born, rel=1e-10)


def test_born_charges_shrink_the_hbn_coefficient_fourfold(hbn_tube):
    """Against the formal/Bader charge of 1.1 e, the real answer is 4.1x smaller."""
    tube, cell = hbn_tube
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    bader = fx.FixedCharges({"B": 1.10, "N": -1.10})
    p_bader, _ = fx.radial_polarization(tube, cell, bader.charges(tube), shell)
    p_born, _ = fx.radial_polarization(
        tube, cell, BornCharges(BN_TENSORS).charge_tensors(tube), shell)
    assert abs(p_bader / p_born) == pytest.approx(1.10 / Z_PERP, rel=1e-6)


def test_the_tensor_dipole_does_not_depend_on_where_the_origin_is(hbn_tube):
    tube, cell = hbn_tube
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    z = BornCharges(BN_TENSORS).charge_tensors(tube)
    shifted = fx.Structure(species=tube.species,
                           positions=tube.positions + np.array([0.3, -0.2, 0.1]),
                           cell=tube.cell, pbc=tube.pbc, label=tube.label)
    p0, _ = fx.radial_polarization(tube, cell, z, shell)
    p1, _ = fx.radial_polarization(shifted, cell, z, shell)
    assert p1 == pytest.approx(p0, rel=1e-10)


def test_flipping_a_normal_does_not_change_the_dipole(hbn_sheet):
    """Only the projector ``n n^T`` enters, so the sign of the normal is free."""
    bend = fx.Structure(
        species=hbn_sheet.species,
        positions=hbn_sheet.positions + np.array([[0, 0, 0.0], [0, 0, 0.01]]),
        cell=hbn_sheet.cell, pbc=hbn_sheet.pbc)
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    cl = shell.clusters(bend)[0]
    z = BornCharges(BN_TENSORS).charge_tensors(bend)
    n = np.array([0.1, -0.2, 0.97])
    n /= np.linalg.norm(n)
    c = cluster_centroid(bend, cl)
    up = cluster_dipole(bend, cl, z, c, frame=frames_from_normals(n[None])[0])
    dn = cluster_dipole(bend, cl, z, c, frame=frames_from_normals(-n[None])[0])
    assert np.allclose(up, dn, atol=1e-14)


def test_a_neutral_cluster_is_neutral_in_the_tensor_sense(hbn_tube):
    tube, _ = hbn_tube
    shell = fx.NeighbourShell("B", ["N"], cutoff=0.19)
    z = BornCharges(BN_TENSORS).charge_tensors(tube)
    worst = max(cluster_net_charge(c, z) for c in shell.clusters(tube))
    assert worst < 1e-12, (
        "the crystal-frame tensors must sum to zero over a cluster whatever "
        "the curvature; if they do not, the dipole is origin-dependent"
    )


def test_atom_charges_dispatches_on_the_model(hbn_sheet):
    scalar = atom_charges(fx.FixedCharges({"B": 1.0, "N": -1.0}), hbn_sheet, 0)
    tensor = atom_charges(BornCharges(BN_TENSORS), hbn_sheet, 0)
    assert scalar.shape == (2,)
    assert tensor.shape == (2, 3, 3)


def test_check_series_handles_a_tensor_model(mos2):
    series, _ = mos2
    model = BornCharges({"Mo": np.diag([1.0, 1.0, 0.3]),
                         "S": np.diag([-0.5, -0.5, -0.15])},
                        normal_species="Mo")
    net = fx.charges.check_series(model, series)
    assert net.shape == (len(series),)
    assert np.abs(net).max() < 1e-12


# ---------------------------------------------- inequivalent sites of one element
PHOS = os.path.join(HERE, "examples", "Phosphorene", "BEC", "OUTCAR")
MOS2_BEC = os.path.join(HERE, "examples", "MoS2", "BEC", "OUTCAR")

TWO_SITE = (
    " BORN EFFECTIVE CHARGES (in e, cummulative output)\n"
    " -------------------------------------------------\n"
    " ion    1\n"
    "    1     0.00000     0.00000     0.00000\n"
    "    2     0.00000     0.00000    -0.28000\n"
    "    3     0.00000    -0.28000     0.00000\n"
    " ion    2\n"
    "    1     0.00000     0.00000     0.00000\n"
    "    2     0.00000     0.00000     0.28000\n"
    "    3     0.00000     0.28000     0.00000\n"
    "\n"
)


def test_averaging_inequivalent_sites_of_one_element_is_refused(tmp_path):
    """Two sites of one element whose tensors cancel must not average to zero.

    A zero tensor passes every check BornCharges makes and then reports a
    flexoelectric coefficient of exactly zero. Without this guard that silent
    zero is the answer, which is the worst possible failure mode: it looks like
    a result.
    """
    p = tmp_path / "OUTCAR"
    p.write_text(TWO_SITE)
    with pytest.raises(ValueError, match="not symmetry-equivalent"):
        fx.born_charges_by_species(str(p), ["P", "P"])
    # The escape hatch exists, and shows what it would have returned.
    z = fx.born_charges_by_species(str(p), ["P", "P"], equivalence_tol=10.0)
    assert np.abs(z["P"]).max() < 1e-12


def test_one_atom_per_element_needs_no_equivalence_check(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(TWO_SITE)
    z = fx.born_charges_by_species(str(p), ["P", "As"])
    assert z["P"][1, 2] == pytest.approx(-0.28, abs=1e-6)
    assert z["As"][1, 2] == pytest.approx(+0.28, abs=1e-6)


@pytest.mark.skipif(not os.path.exists(PHOS), reason="phosphorene BEC missing")
def test_phosphorene_born_tensors_are_off_diagonal_and_do_not_average():
    """The real file: Z*_yz = -+0.283 e, every diagonal component zero."""
    z = fx.read_born_charges(PHOS)
    assert z.shape == (4, 3, 3)
    assert np.abs(np.diagonal(z, axis1=1, axis2=2)).max() < 2e-3
    assert np.abs(z[:, 1, 2]).min() > 0.28
    assert sorted(np.sign(z[:, 1, 2])) == [-1.0, -1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="Phosphorene is the case to beware"):
        fx.born_charges_by_species(PHOS, ["P"] * 4)


@pytest.mark.skipif(not os.path.exists(PHOS), reason="phosphorene BEC missing")
def test_a_pucker_coupled_tensor_is_refused_by_the_model():
    """`BornCharges` cannot carry a tensor whose only entry is Z*_yz."""
    z = fx.read_born_charges(PHOS)
    with pytest.raises(ValueError, match="couples in-plane motion to the normal"):
        BornCharges({"P": z[0]})


@pytest.mark.skipif(not os.path.exists(MOS2_BEC), reason="MoS2 BEC missing")
def test_the_mos2_born_charge_is_anomalous_and_flips_the_sign():
    """Mo's Born charge is *negative* where its Bader charge is positive.

    This inverts the rigid-ion flexoelectric coefficient rather than merely
    rescaling it, so it is the one case where the charge model changes the
    conclusion and not just the magnitude.
    """
    sp = fx.read_poscar(os.path.join(HERE, "examples", "MoS2", "BEC",
                                     "POSCAR")).species
    z = fx.born_charges_by_species(MOS2_BEC, sp)
    born = BornCharges(z, normal_species="Mo")
    par, perp = born.pairs["Mo"]
    assert par < 0.0 and perp < 0.0, "Mo's Born charge should be anomalous"
    assert fx.REFERENCE_CHARGE_SETS["MoS2-bader"]["Mo"] > 0.0
    # Charge neutrality still holds, so the tensors are self-consistent.
    assert par + 2 * born.pairs["S"][0] == pytest.approx(0.0, abs=1e-3)
