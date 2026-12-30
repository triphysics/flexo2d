"""Rolling a 2D sheet into a nanotube, and reading the coefficient off 1/R.

Why tubes
---------
A nanotube carries **uniform** curvature, ``kappa = 1/R``. That removes almost
everything that makes the rippled-sheet route delicate: there is no harmonic
ansatz, no Fourier fit, no phase to chase, no amplitude-to-wavevector confound,
and no Lagrangian/Eulerian mismatch. The radial dipole per unit area is simply
linear in 1/R, and its slope is the transverse flexoelectric coefficient.

Sign and factor conventions
---------------------------
This module reports ``f_transverse`` as the response to the **curvature**:

.. code-block:: text

    P_r = f_transverse * (1 / R)

The harmonic ripple route instead declares ``u_zx = (1/2) dU_z/dx`` and
reports the response to ``d(u_zx)/dx``. Because ``kappa = -d2U_z/dx2``, the two
differ by a fixed factor::

    f3131 (harmonic convention)  =  -2 * f_transverse (curvature convention)

:func:`tube_flexo` returns both, so a comparison against a number quoted in
that convention is explicit rather than implied; the attribute carrying it is
named :attr:`TubeFlexoResult.f_modes_convention` after ``modes.py``, which is
not in this package -- it is in flexo2d-fem, where the harmonic route lives
(https://github.com/triphysics/flexo2d-fem). This is the classic
factor-of-two trap in the flexoelectricity literature, and a tube makes it
unmissable because 1/R is unambiguously a curvature.

What a tube cannot give you
---------------------------
The **net** dipole of a nanotube is exactly zero by C_n symmetry, so the answer
cannot be read out of a VASP ``LCALCPOL`` run or a dipole correction. What is
nonzero, and rotationally invariant, is the radial first moment of the charge
distribution. :func:`radial_polarization` evaluates it from point charges and a
cluster partition; the partition-free version needs the DFT charge density and
is not implemented here.

Commensurability
----------------
A tube exists only when the chiral vector ``C = n a1 + m a2`` admits a lattice
vector ``T`` exactly perpendicular to it. For a lattice whose metric is rational
in ``a^2`` -- hexagonal, square, rectangular, which covers essentially every 2D
material of interest -- such a ``T`` always exists and is short. For a general
oblique lattice it does not, and the best rational approximation needs a
ruinously long cell; :func:`chiral_cell` refuses rather than silently returning
a thirty-thousand-atom structure.

Rolling a series, start to finish
---------------------------------
.. code-block:: python

    from flexo2d import (read_poscar, prepare_sheet, tube_series,
                         write_tube_poscars, tube_flexo, FixedCharges,
                         NeighbourShell)

    sheet = prepare_sheet(read_poscar("examples/MoS2/POSCAR"))
    series = tube_series(sheet, [(16, 16), (24, 24), (32, 32), (48, 48)])
    write_tube_poscars("tubes/", series)
    # ... relax in VASP, read the CONTCARs back, then:
    result = tube_flexo(series, FixedCharges({"Mo": 1.083, "S": -0.5415}),
                        NeighbourShell("Mo", "S", cutoff=0.30))
    print(result.report())
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd

import numpy as np

from .charges import ChargeModel, atom_charges
from .clusters import ClusterScheme, frames_from_normals
from .fields import cluster_centroid, cluster_dipole
from .io import write_poscar
from .lattice import centring_translations, classify_lattice, cross2
from .structure import Structure

__all__ = [
    "ChiralCell",
    "chiral_cell",
    "check_sheet_lattice",
    "planar_supercell",
    "roll",
    "TubeSeries",
    "tube_series",
    "tube_candidates",
    "tube_surface_area",
    "write_tube_poscars",
    "radial_polarization",
    "TubeFlexoResult",
    "tube_flexo",
]


# --------------------------------------------------------------------------
# the chiral cell
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ChiralCell:
    """The rectangular sheet cell that rolls up into an ``(n, m)`` tube.

    The chiral vector ``C = n a1 + m a2`` becomes the circumference; the axial
    vector ``T = p a1 + q a2`` is perpendicular to it and becomes the tube's
    periodic repeat.

    Attributes
    ----------
    n, m
        Chiral indices.
    p, q
        Integer coefficients of the axial vector, found by this module.
    chiral_vector, axial_vector
        In-plane Cartesian vectors in nm, shape ``(2,)``.
    n_cells
        How many primitive sheet cells the rectangle contains.
    residual
        ``|C.T| / (|C| |T|)``: how far from perpendicular the pair is. Zero to
        machine precision for a commensurate lattice.
    lattice
        Tag for the lattice the indices were taken on, filled in by
        :func:`chiral_cell`: ``hexagonal-60``, ``hexagonal-120``, ``square``,
        ``rectangular``, ``centred-rectangular``, ``oblique``, or ``""`` when
        unknown. :attr:`kind` needs it, because the words *zigzag* and
        *armchair* mean nothing without it.
    """

    n: int
    m: int
    p: int
    q: int
    chiral_vector: np.ndarray
    axial_vector: np.ndarray
    n_cells: int
    residual: float
    lattice: str = ""

    @property
    def circumference(self) -> float:
        return float(np.linalg.norm(self.chiral_vector))

    @property
    def length(self) -> float:
        """Periodic repeat along the tube axis, in nm."""
        return float(np.linalg.norm(self.axial_vector))

    @property
    def radius(self) -> float:
        """Radius of the neutral surface, in nm."""
        return self.circumference / (2.0 * np.pi)

    @property
    def curvature(self) -> float:
        """``1 / radius``, in nm^-1 -- the quantity the coefficient divides by."""
        return 1.0 / self.radius

    @property
    def kind(self) -> str:
        """``zigzag`` / ``armchair`` / ``chiral``, or ``axial`` / ``chiral``.

        On a hexagonal lattice the two achiral families are the six shortest
        lattice directions (zigzag) and the six directions 30 degrees from
        them (armchair), so the test is not simply ``m == 0`` and ``n == m``:
        at ``gamma = 60`` the zigzag family is ``m = 0``, ``n = 0``,
        ``n + m = 0`` and the armchair family is ``n = m``, ``2n + m = 0``,
        ``n + 2m = 0``. The two families **exchange** half their members
        between the 60 and 120 degree settings of the same lattice, which is
        why :attr:`lattice` records the setting.

        On any other lattice these words have no meaning, and this returns
        ``axial`` for an index pair along a lattice vector and ``chiral``
        otherwise. For a hexagonal lattice given on a skew (non-reduced)
        basis, and when :attr:`lattice` is unset, it returns ``unknown``
        rather than guessing: ``(1, 0)`` is zigzag only if ``a1`` is a shortest
        lattice vector, which a skew basis does not guarantee.
        """
        n, m = self.n, self.m
        if self.lattice in ("hexagonal", ""):
            return "unknown"
        if self.lattice == "hexagonal-60":
            if m == 0 or n == 0 or n + m == 0:
                return "zigzag"
            if n == m or 2 * n + m == 0 or n + 2 * m == 0:
                return "armchair"
            return "chiral"
        if self.lattice == "hexagonal-120":
            if m == 0 or n == 0 or n == m:
                return "zigzag"
            if n + m == 0 or m == 2 * n or n == 2 * m:
                return "armchair"
            return "chiral"
        return "axial" if (n == 0 or m == 0) else "chiral"

    def __str__(self) -> str:
        return (
            f"({self.n},{self.m}) {self.kind}: R = {self.radius:.4f} nm, "
            f"T = {self.length:.4f} nm, {self.n_cells} cells"
        )


@lru_cache(maxsize=32)
def _lattice_tag_cached(key: tuple[float, ...]) -> str:
    return _lattice_tag_uncached(key[:2], key[2:])


def _lattice_tag(a1, a2) -> str:
    """Cached front end to :func:`_lattice_tag_uncached`.

    The tag depends only on the basis, not on ``(n, m)``, but
    :func:`classify_lattice` was being re-derived on every single
    :func:`chiral_cell` call -- 59 % of its runtime, and pure waste in any
    loop over chiral indices.

    The key is the basis itself, rounded only enough to be hashable without
    float noise. It is deliberately **not** normalised: `classify_lattice`
    is entitled to use absolute tolerances, so it must see the vectors at
    their true scale.
    """
    v1 = np.asarray(a1, dtype=float)[:2]
    v2 = np.asarray(a2, dtype=float)[:2]
    return _lattice_tag_cached(
        tuple(round(float(x), 12) for x in (*v1, *v2)))


def _lattice_tag_uncached(a1, a2) -> str:
    """Lattice name for :attr:`ChiralCell.lattice`, with the hexagonal setting.

    The 60 and 120 degree settings of a hexagonal lattice are both reduced and
    both legitimate, but they name the achiral families differently, so the
    angle has to travel with the type.
    """
    try:
        info = classify_lattice(a1, a2)
    except ValueError:                              # pragma: no cover
        return ""
    if info.kind != "hexagonal":
        return info.kind
    # The setting of the basis as *given*, which is the one the indices are
    # taken on. classify_lattice reports the angle of the reduced basis, which
    # is canonicalised to 60 degrees and so cannot answer this.
    v1 = np.asarray(a1, dtype=float)[:2]
    v2 = np.asarray(a2, dtype=float)[:2]
    cos_g = float(v1 @ v2) / float(np.linalg.norm(v1) * np.linalg.norm(v2))
    gamma = float(np.degrees(np.arccos(np.clip(cos_g, -1.0, 1.0))))
    if abs(gamma - 60.0) <= 0.25:
        return "hexagonal-60"
    if abs(gamma - 120.0) <= 0.25:
        return "hexagonal-120"
    return "hexagonal"              # a skew basis: the names do not apply


def chiral_cell(
    a1,
    a2,
    n: int,
    m: int,
    *,
    max_denominator: int = 400,
    max_cells: int = 4000,
    perpendicular_tol: float = 1e-6,
    degenerate_tol: float = 1e-6,
) -> ChiralCell:
    """Find the rectangular cell that rolls into an ``(n, m)`` tube.

    Solves ``p (C.a1) + q (C.a2) = 0`` over the integers, which is exact
    whenever the lattice metric is rational in ``a^2`` (hexagonal, square,
    rectangular).

    Parameters
    ----------
    a1, a2
        In-plane lattice vectors; 2- or 3-component, the z part ignored.
    n, m
        Chiral indices, not both zero.
    max_denominator
        Largest denominator allowed when rationalising ``-(C.a2)/(C.a1)``.
    max_cells
        Refuse a cell containing more primitive cells than this. This is what
        catches an incommensurate lattice, where the axial period is enormous.
    perpendicular_tol
        Largest tolerated ``|C.T| / (|C| |T|)``.
    degenerate_tol
        When one of ``C.a1``, ``C.a2`` is this small relative to the other,
        treat it as the zero it is in exact arithmetic. It must be a real
        tolerance and not of order the machine epsilon. Half the achiral
        directions of a hexagonal lattice make one of the two vanish exactly
        -- ``C.a1 = 0`` for ``(1,-2)``, ``C.a2 = 0`` for ``(2,-1)`` -- and a
        lattice vector read from a file misses the ideal hexagon by about
        1e-7, which is enough to make the quantity merely small instead of
        zero. The ratio ``-(C.a2)/(C.a1)`` then diverges, ``limit_denominator``
        returns a fraction with a seven-digit numerator, and the direction is
        reported as needing nine million primitive cells while its
        point-group partner needs two. `perpendicular_tol` remains the arbiter
        of whether the result is really perpendicular.

    Raises
    ------
    ValueError
        If the indices are degenerate, or the lattice admits no short
        perpendicular lattice vector.
    """
    a1 = np.asarray(a1, dtype=float)[:2]
    a2 = np.asarray(a2, dtype=float)[:2]
    n, m = int(n), int(m)
    if n == 0 and m == 0:
        raise ValueError("chiral indices (n, m) must not both be zero")
    base_area = cross2(a1, a2)
    if abs(base_area) < 1e-12:
        raise ValueError("a1 and a2 are collinear: not a 2D lattice")

    chiral = n * a1 + m * a2
    g1 = float(chiral @ a1)
    g2 = float(chiral @ a2)

    scale = max(abs(g1), abs(g2))
    if abs(g1) <= degenerate_tol * scale:
        p, q = 1, 0
    elif abs(g2) <= degenerate_tol * scale:
        p, q = 0, 1
    else:
        frac = Fraction(-g2 / g1).limit_denominator(max_denominator)
        p, q = frac.numerator, frac.denominator
    d = gcd(abs(p), abs(q)) or 1
    p, q = p // d, q // d

    axial = p * a1 + q * a2
    if np.linalg.norm(axial) < 1e-12:
        raise ValueError(
            f"no perpendicular lattice vector found for ({n},{m})"
        )

    # keep (C, T) right handed, so the rolled tube is not mirrored
    if cross2(chiral, axial) < 0:
        p, q, axial = -p, -q, -axial

    residual = abs(float(chiral @ axial)) / (
        np.linalg.norm(chiral) * np.linalg.norm(axial)
    )
    n_cells_f = abs(cross2(chiral, axial) / base_area)
    n_cells = int(round(n_cells_f))

    if residual > perpendicular_tol:
        raise ValueError(
            f"({n},{m}) on this lattice has no exactly perpendicular lattice "
            f"vector: the best rational fit leaves |C.T|/(|C||T|) = "
            f"{residual:.2e} (tolerance {perpendicular_tol:g}) with "
            f"{n_cells_f:.1f} cells. The lattice metric is not rational in "
            "a^2 -- an oblique lattice -- so no commensurate tube exists. Use "
            "a hexagonal, square or rectangular setting of the cell."
        )
    if abs(n_cells_f - n_cells) > 1e-6:
        raise ValueError(
            f"({n},{m}) spans {n_cells_f:.6f} primitive cells, which is not an "
            "integer; the chiral and axial vectors do not span a lattice "
            "supercell. Check that a1 and a2 are primitive."
        )
    if n_cells > max_cells:
        raise ValueError(
            f"({n},{m}) needs a cell of {n_cells} primitive cells "
            f"(axial period {np.linalg.norm(axial):.2f} nm), above max_cells="
            f"{max_cells}. This is the signature of a nearly incommensurate "
            "lattice; pick indices closer to a symmetry direction (m = 0 or "
            "m = n for a hexagonal lattice), or raise max_cells deliberately."
        )

    return ChiralCell(
        n=n, m=m, p=int(p), q=int(q),
        chiral_vector=chiral, axial_vector=axial,
        n_cells=n_cells, residual=residual,
        lattice=_lattice_tag(a1, a2),
    )


# --------------------------------------------------------------------------
# general (non-diagonal) in-plane supercell
# --------------------------------------------------------------------------
def check_sheet_lattice(sheet: Structure, *, tol: float = 1e-3) -> None:
    """Warn about the three ways an input cell silently changes ``(n, m)``.

    A cell can be perfectly valid and still not be the one the chiral indices
    are conventionally taken on. Rolling it produces a real tube at the wrong
    radius, with no error anywhere. The three cases:

    * the cell is a **supercell** -- it contains centring translations, so
      ``a1`` is a multiple of the true repeat;
    * the basis is **not reduced** -- ``|a1| > |a2|``, or an angle outside
      ``[60, 120]`` degrees;
    * the lattice is hexagonal but set at **gamma = 120** rather than 60,
      where ``(n, n)`` is zigzag and armchair is ``(n, -n)``, so an index pair
      copied from the literature means a different tube.

    :func:`flexo2d.lattice.prepare_sheet` fixes all three. This function only
    reports; it never alters the sheet, and a warning is not necessarily a
    mistake -- it may be exactly what you meant.
    """
    shifts = centring_translations(sheet, tol=tol)
    if shifts:
        warnings.warn(
            f"the sheet is a supercell: {len(shifts) + 1} centring "
            "translations map it onto itself, so its lattice vectors are "
            "multiples of the primitive ones and the radius of an (n,m) tube "
            "is correspondingly larger. Use flexo2d.lattice.prepare_sheet() "
            "if you meant the conventional indices.",
            RuntimeWarning, stacklevel=3,
        )
    info = classify_lattice(sheet.cell[0], sheet.cell[1])
    if not info.reduced:
        warnings.warn(
            f"the in-plane basis is not reduced (a = {info.a:.4f} nm, "
            f"b = {info.b:.4f} nm, gamma = {info.gamma:.2f} deg after "
            "reduction), so chiral indices on it are not the conventional "
            "ones. Use flexo2d.lattice.standardize_sheet().",
            RuntimeWarning, stacklevel=3,
        )
    elif _lattice_tag(sheet.cell[0], sheet.cell[1]) == "hexagonal-120":
        warnings.warn(
            "this hexagonal cell is given in the gamma = 120 setting. The "
            "achiral families are labelled correctly for it -- (n,n) is "
            "zigzag here and armchair is (n,-n) -- but that is not the "
            "textbook gamma = 60 indexing, so an (n,m) copied from a paper "
            "is not the tube you will get. Use "
            "flexo2d.lattice.standardize_sheet().",
            RuntimeWarning, stacklevel=3,
        )


def _check_sheet_frame(sheet: Structure) -> None:
    """The two in-plane vectors must be in-plane and the third along z."""
    for i in (0, 1):
        if abs(sheet.cell[i, 2]) > 1e-8 * max(np.linalg.norm(sheet.cell[i]), 1.0):
            raise ValueError(
                f"lattice vector {i} = {sheet.cell[i]} has an out-of-plane "
                "component; flexo2d.tube needs the sheet's two periodic "
                "vectors in the xy plane and the vacuum vector along z"
            )
    c = sheet.cell[2]
    if np.linalg.norm(c[:2]) > 1e-8 * max(np.linalg.norm(c), 1.0):
        raise ValueError(
            f"the vacuum vector {c} must be along z; reorient the cell first"
        )


def planar_supercell(sheet: Structure, nm: tuple[int, int],
                     pq: tuple[int, int], *, tol: float = 1e-6) -> Structure:
    """Build the in-plane supercell spanned by ``n a1 + m a2`` and ``p a1 + q a2``.

    :func:`flexo2d.build.supercell` only tiles along the lattice vectors
    themselves; a chiral tube needs this general, non-diagonal transformation.

    The returned structure has lattice vectors ``(C, T, vacuum)`` in that
    order, so ``cell[0]`` is the direction that becomes the circumference.

    Parameters
    ----------
    sheet
        A flat sheet: two periodic vectors in the xy plane, vacuum along z.
    nm, pq
        Integer coefficients of the two new in-plane vectors.
    tol
        Resolution of the coincident-atom test on the *input* basis, as a
        fraction of the input cell. Two basis atoms closer than this are an
        error: they would be duplicated `n_cells` times over.

    Notes
    -----
    Which parent cells to tile is decided in exact integer arithmetic, not by
    rounding wrapped coordinates onto a fine grid. The parent cells that make
    up the supercell are the cosets of the parent lattice modulo the
    superlattice, and for a translation ``(i, j)`` the coset label

    .. code-block:: text

        (i, j) @ adj(mat)  (mod det)

    is an *integer* vector, because ``mat^-1 = adj(mat) / det``. A grid key
    cannot do this job: a coordinate that falls on a half-grid tie -- which is
    what ``x = 0`` and ``x = 1/2`` in a cell of a centrosymmetric material do
    -- rounds up or down according to the last bit of a sum, so one physical
    site acquires two keys and the supercell comes out with too many atoms.
    """
    _check_sheet_frame(sheet)
    n, m = int(nm[0]), int(nm[1])
    p, q = int(pq[0]), int(pq[1])
    mat = np.array([[n, m], [p, q]], dtype=float)
    det = float(np.linalg.det(mat))
    if abs(det) < 1e-9:
        raise ValueError(f"singular supercell matrix [[{n},{m}],[{p},{q}]]")
    n_cells = int(round(abs(det)))

    lat = sheet.cell[:2, :2]                      # rows a1, a2
    new_lat = mat @ lat                           # rows C, T
    inv_mat = np.linalg.inv(mat)

    # Basis atoms in old fractional coordinates, wrapped into [0, 1).
    # Wrapping matters: a relaxed cell often reports a coordinate as a tiny
    # negative number, and without this an atom lands in two images at once.
    basis = sheet.positions[:, :2] @ np.linalg.inv(lat)
    basis = basis - np.floor(basis)
    heights = sheet.positions[:, 2]

    corners = np.array([[0, 0], [n, m], [p, q], [n + p, m + q]])
    lo = corners.min(axis=0) - 1
    hi = corners.max(axis=0) + 1

    # No two basis atoms may coincide: each is about to be repeated n_cells
    # times, so a duplicate in the input is a duplicate in every parent cell.
    # The test is in three dimensions. Two atoms at the same (x, y) and
    # different z are the normal state of affairs -- in a trilayer such as
    # 1H-MoS2 the two chalcogens sit directly above and below the metal -- so
    # an in-plane-only test would reject every sheet that is not a single
    # atomic plane.
    d_basis = basis[:, None, :] - basis[None, :, :]
    d_basis -= np.round(d_basis)
    dz = heights[:, None] - heights[None, :]
    r_basis = np.linalg.norm(
        np.concatenate([d_basis @ lat, dz[:, :, None]], axis=2), axis=2
    )
    np.fill_diagonal(r_basis, np.inf)
    span = float(np.linalg.norm(lat[0]) + np.linalg.norm(lat[1]))
    close = np.argwhere(r_basis < tol * span)
    if close.size:
        i0, j0 = close[0]
        raise ValueError(
            f"atoms {i0} and {j0} of the input cell coincide "
            f"({r_basis[i0, j0]:.3e} nm apart): the supercell would repeat "
            "the pair n_cells times. Call flexo2d.primitive_sheet() or "
            "flexo2d.prepare_sheet() first."
        )

    # Which parent cells to tile: one per coset of the parent lattice modulo
    # the superlattice. The label is exact integer arithmetic (see Notes), so
    # there is no rounding and no boundary tolerance anywhere in this step.
    adj = np.array([[q, -m], [-p, n]], dtype=np.int64)
    det_i = n * q - m * p
    mod = abs(det_i)
    cosets: dict[tuple[int, int], tuple[int, int]] = {}
    for i in range(int(lo[0]), int(hi[0]) + 1):
        for j in range(int(lo[1]), int(hi[1]) + 1):
            v = (i * adj[0, 0] + j * adj[1, 0], i * adj[0, 1] + j * adj[1, 1])
            key = (v[0] % mod, v[1] % mod)
            if key not in cosets:
                cosets[key] = (i, j)
    if len(cosets) != n_cells:                      # pragma: no cover
        raise RuntimeError(
            f"found {len(cosets)} cosets for |det| = {n_cells}; the search box "
            "did not cover a fundamental domain"
        )

    species: list = []
    frac: list[np.ndarray] = []
    zs: list[float] = []
    masses: list[float] = []
    src_mass = sheet.atom_masses

    for i, j in cosets.values():
        f_all = (basis + np.array([i, j], dtype=float)) @ inv_mat
        f_all = f_all - np.floor(f_all)
        for a in range(sheet.n_atoms):
            species.append(sheet.species[a])
            frac.append(f_all[a])
            zs.append(heights[a])
            if src_mass is not None:
                masses.append(float(src_mass[a]))

    assert len(species) == n_cells * sheet.n_atoms

    frac_arr = np.asarray(frac, dtype=float)
    xy = frac_arr @ new_lat
    positions = np.column_stack([xy, np.asarray(zs, dtype=float)])

    cell = np.zeros((3, 3))
    cell[0, :2] = new_lat[0]
    cell[1, :2] = new_lat[1]
    cell[2] = sheet.cell[2]

    return Structure(
        species=species,
        positions=positions,
        cell=cell,
        pbc=(True, True, False),
        label=f"{sheet.label} [[{n},{m}],[{p},{q}]]".strip(),
        atom_masses=(np.asarray(masses) if src_mass is not None else None),
    )


# --------------------------------------------------------------------------
# the roll
# --------------------------------------------------------------------------
def tube_surface_area(radius: float, length: float) -> float:
    """``2 pi R L`` in nm^2 -- the area a tube's polarization is measured per.

    Use this, never :attr:`flexo2d.structure.Structure.in_plane_area`, which
    for a tube returns the cross-section of the surrounding vacuum box and is
    wrong by an order of magnitude.
    """
    return 2.0 * np.pi * float(radius) * float(length)


def roll(
    sheet: Structure,
    n: int,
    m: int = 0,
    *,
    vacuum: float = 1.0,
    neutral_plane: float | None = None,
    max_bending_strain: float = 0.15,
    max_denominator: int = 400,
    max_cells: int = 4000,
    check_lattice: bool = True,
    label: str | None = None,
) -> tuple[Structure, ChiralCell]:
    """Roll `sheet` into an ``(n, m)`` nanotube.

    The map is the same offset-surface construction as
    :func:`flexo2d.build.isometric_ripple`, with constant curvature: the
    neutral surface keeps its arc length exactly, atoms a height ``h`` above it
    land at radius ``R + h``, and the layers therefore stretch and compress as
    ``h / R`` -- the physics of bending.

    Parameters
    ----------
    sheet
        A flat sheet, periodic in-plane, vacuum along z. Usually one primitive
        cell; it is tiled internally.
    n, m
        Chiral indices.
    vacuum
        Vacuum between the tube wall and the box edge, in nm, on each side.
    neutral_plane
        z of the surface whose arc length is preserved. Defaults to the
        mass-weighted mean plane, consistent with `isometric_ripple`.
    max_bending_strain
        Warn when ``h_max / R`` exceeds this. The construction is refused
        outright at ``h_max / R >= 1``, where the offset surface
        self-intersects.
    check_lattice
        Run :func:`check_sheet_lattice` first, which warns when the cell is a
        supercell or is not in the setting the conventional ``(n, m)`` are
        defined on. :func:`tube_series` does this once for the whole series
        and then switches it off.
    label
        Overrides the structure label.

    Returns
    -------
    (Structure, ChiralCell)
        The tube -- periodic along z only -- and its geometry. The tube is
        centred in its vacuum box.
    """
    if check_lattice:
        check_sheet_lattice(sheet)
    cell = chiral_cell(
        sheet.cell[0], sheet.cell[1], n, m,
        max_denominator=max_denominator, max_cells=max_cells,
    )
    flat = planar_supercell(sheet, (cell.n, cell.m), (cell.p, cell.q))

    if neutral_plane is None:
        w = flat.masses
        neutral_plane = float(np.sum(w * flat.positions[:, 2]) / np.sum(w))

    radius = cell.radius
    height = flat.positions[:, 2] - neutral_plane
    h_max = float(np.abs(height).max())
    strain = h_max / radius

    if strain >= 1.0:
        raise ValueError(
            f"({n},{m}) gives radius {radius:.4f} nm, so the outermost layer "
            f"(h = {h_max:.5f} nm) would be bent through |h/R| = {strain:.3g} "
            ">= 1: the inner surface folds through the axis and the structure "
            "is nonsense. Use larger indices."
        )
    if strain > max_bending_strain:
        warnings.warn(
            f"({n},{m}): bending strain in the outermost layer is "
            f"{strain:.1%} (h_max = {h_max:.5f} nm, R = {radius:.4f} nm). "
            "The linear-response coefficient is extracted as 1/R -> 0, so a "
            "tube this tight mostly contributes curvature-squared terms, and "
            "above about |h/R| = 0.2 the bond graph itself stops matching the "
            "flat sheet: inner-wall bonds contract towards 1 - h/R and second "
            "neighbours close in. Relax such a tube before trusting it, or "
            "use larger indices.",
            RuntimeWarning,
            stacklevel=2,
        )

    # in-plane orthonormal frame: around the circumference, along the axis
    e_circ = cell.chiral_vector / cell.circumference
    e_axis = cell.axial_vector / cell.length

    xy = flat.positions[:, :2]
    arc = xy @ e_circ                      # [0, circumference)
    along = xy @ e_axis                    # [0, length)
    along = np.mod(along, cell.length)

    theta = arc / radius                   # [0, 2 pi)
    r = radius + height
    box = 2.0 * (radius + h_max) + 2.0 * vacuum

    positions = np.column_stack([
        r * np.cos(theta) + 0.5 * box,
        r * np.sin(theta) + 0.5 * box,
        along,
    ])

    tube = Structure(
        species=flat.species,
        positions=positions,
        cell=np.diag([box, box, cell.length]),
        pbc=(False, False, True),
        label=(
            label if label is not None
            else f"{sheet.label} ({n},{m}) tube R={radius:.4f} nm".strip()
        ),
        atom_masses=flat.atom_masses,
    )
    return tube, cell


# --------------------------------------------------------------------------
# a series of tubes
# --------------------------------------------------------------------------
@dataclass
class TubeSeries:
    """Tubes of several radii cut from the same sheet.

    This is deliberately *not* a :class:`flexo2d.structure.ConfigSeries`: that
    class requires every configuration to hold the same atoms in the same
    order, which tubes of different radii cannot. The analysis path is
    correspondingly separate -- a straight line in 1/R rather than a harmonic
    fit.
    """

    tubes: list[Structure]
    cells: list[ChiralCell]
    sheet: Structure | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.tubes) != len(self.cells):
            raise ValueError(
                f"{len(self.tubes)} tubes but {len(self.cells)} chiral cells"
            )
        if not self.tubes:
            raise ValueError("TubeSeries needs at least one tube")

    def __len__(self) -> int:
        return len(self.tubes)

    def __iter__(self):
        return iter(zip(self.tubes, self.cells))

    def __getitem__(self, i):
        return self.tubes[i], self.cells[i]

    @property
    def radii(self) -> np.ndarray:
        return np.array([c.radius for c in self.cells])

    @property
    def curvatures(self) -> np.ndarray:
        """``1/R`` per tube, in nm^-1."""
        return np.array([c.curvature for c in self.cells])

    @property
    def areas(self) -> np.ndarray:
        return np.array(
            [tube_surface_area(c.radius, c.length) for c in self.cells]
        )


def tube_series(
    sheet: Structure,
    chiralities,
    **kwargs,
) -> TubeSeries:
    """Roll `sheet` into every ``(n, m)`` in `chiralities`.

    `chiralities` is a sequence of ``(n, m)`` pairs, or of bare integers
    meaning ``(n, 0)``. Extra keyword arguments go to :func:`roll`.

    The series is returned in order of **decreasing** curvature, so that index
    0 is the tightest tube and the last entry is closest to the flat limit.
    """
    pairs = []
    for ch in chiralities:
        if np.isscalar(ch):
            pairs.append((int(ch), 0))
        else:
            n, m = ch
            pairs.append((int(n), int(m)))

    # Check the lattice once for the whole series rather than once per tube.
    if kwargs.pop("check_lattice", True):
        check_sheet_lattice(sheet)
    kwargs["check_lattice"] = False

    tubes, cells = [], []
    for n, m in pairs:
        tube, cell = roll(sheet, n, m, **kwargs)
        tubes.append(tube)
        cells.append(cell)

    order = np.argsort([-c.curvature for c in cells])
    return TubeSeries(
        tubes=[tubes[i] for i in order],
        cells=[cells[i] for i in order],
        sheet=sheet,
        name=sheet.label,
    )


def tube_candidates(
    sheet: Structure,
    *,
    max_index: int = 6,
    max_cells: int = 400,
    max_denominator: int = 400,
) -> list[ChiralCell]:
    """List the chirality *directions* this sheet's lattice actually allows.

    Commensurability is a property of the direction, not of the size: if
    ``(n, m)`` with ``gcd(n, m) = 1`` admits a perpendicular lattice vector,
    so does every multiple of it, at proportionally larger radius and the same
    axial period. So this enumerates primitive index pairs only, and the answer
    is the menu you pick radii from.

    For a hexagonal or square lattice every pair works and the list is simply
    long. For a rectangular lattice with an irrational ``(b/a)^2`` it collapses
    to ``(1, 0)`` and ``(0, 1)``; for a rhombic one, to ``(1, 1)`` and
    ``(1, -1)``; for an oblique one it is empty. That is the honest answer to
    "which tubes can I build from this cell", and it is cheap to ask before
    committing to a DFT campaign.

    Parameters
    ----------
    max_index
        Largest ``|n|``, ``|m|`` to try.
    max_cells
        Reject a direction whose rectangular cell needs more primitive cells
        than this. Lower than :func:`roll`'s default on purpose: a direction
        needing hundreds of cells per unit length is not a practical tube, and
        including it would bury the useful entries.

    Returns
    -------
    list of ChiralCell
        Ordered by cell size, cheapest first.
    """
    found: list[ChiralCell] = []
    for n in range(0, int(max_index) + 1):
        for m in range(-int(max_index), int(max_index) + 1):
            if n == 0 and m <= 0:
                continue                       # (0,0), and the sign twin
            if gcd(abs(n), abs(m)) != 1:
                continue                       # not a primitive direction
            try:
                found.append(chiral_cell(
                    sheet.cell[0], sheet.cell[1], n, m,
                    max_denominator=max_denominator, max_cells=max_cells,
                ))
            except ValueError:
                continue
    found.sort(key=lambda c: (c.n_cells, abs(c.n) + abs(c.m)))
    return found


def write_tube_poscars(directory: str, series: TubeSeries, *,
                       prefix: str = "POSCAR", suffix: str = ".vasp",
                       direct: bool = True) -> list[str]:
    """Write one POSCAR per tube into `directory`.

    Named ``<prefix>_<index><suffix>`` with a zero-padded index, matching
    :func:`flexo2d.io.write_poscar_series`, so plain filename sorting keeps the
    series in order. The chirality and radius go in the POSCAR comment line.
    """
    os.makedirs(directory, exist_ok=True)
    written = []
    for i, (tube, cell) in enumerate(series):
        path = os.path.join(directory, f"{prefix}_{i:02d}{suffix}")
        write_poscar(path, tube, direct=direct, comment=str(cell))
        written.append(path)
    return written


# --------------------------------------------------------------------------
# analysis: radial polarization, then a straight line in 1/R
# --------------------------------------------------------------------------
def radial_polarization(
    tube: Structure,
    cell: ChiralCell,
    charges: np.ndarray,
    cluster_scheme: ClusterScheme,
) -> tuple[float, np.ndarray]:
    """Radial dipole per unit area of a tube, in e/nm.

    Each local unit's dipole is taken about its own centroid and projected onto
    the outward radial direction *at that centroid*, then summed and divided by
    the tube's surface area. The axis is taken as z through the centre of mass
    of the wall.

    Returns
    -------
    (float, ndarray)
        The areal radial polarization, and the per-cluster radial dipole in
        e.nm.
    """
    clusters = cluster_scheme.clusters(tube)
    w = tube.masses
    axis_xy = np.array([
        float(np.sum(w * tube.positions[:, 0]) / np.sum(w)),
        float(np.sum(w * tube.positions[:, 1]) / np.sum(w)),
    ])

    tensors = np.asarray(charges).ndim == 3
    per_cluster = np.zeros(len(clusters))
    for i, c in enumerate(clusters):
        centroid = cluster_centroid(tube, c)
        radial = centroid[:2] - axis_xy
        norm = float(np.linalg.norm(radial))
        if norm < 1e-9:
            raise ValueError(
                f"cluster {i} sits on the tube axis; the radial direction is "
                "undefined. Is this really a tube?"
            )
        e_r = np.array([radial[0] / norm, radial[1] / norm, 0.0])
        # On a rolled sheet the local normal *is* the radial direction, so the
        # frame a Born tensor has to be rotated by is already in hand -- no
        # plane fitting, and exact rather than approximate.
        frame = frames_from_normals(e_r[None])[0] if tensors else None
        dipole = cluster_dipole(tube, c, charges, origin=centroid, frame=frame)
        per_cluster[i] = float(dipole @ e_r)

    area = tube_surface_area(cell.radius, cell.length)
    return float(per_cluster.sum() / area), per_cluster


@dataclass
class TubeFlexoResult:
    """A rigid point-charge probe of a tube series' geometry.

    .. warning::

       **This is not the flexoelectric coefficient**, and the number it
       reports should not be quoted as one. It assigns charge to atoms and
       carries the flat cell's charges rigidly onto the bent one, so it sees
       neither the electronic response nor the curved-space geometry
       correctly. For h-BN it gives +0.273 nV.m where the true flexovoltage
       is -0.2009, and it matches neither the clamped-ion (-0.0381) nor the
       lattice-mediated (-0.1628) term of the standard decomposition. The
       observable is :func:`flexo2d.radial_moment`.

    What it is good for is geometry. The number is acutely sensitive to
    bending-induced buckling -- internal relaxation moves it by 35-40 % --
    so it turns a ~0.01 nm difference between two relaxed structures into
    one comparable scalar. That is how ORB (-3.1 %) was separated from
    MACE-MP-0 (+22.4 %) on h-BN, where the bending modulus and the ripple
    retention agreed to three figures and discriminated nothing. Use it as a
    fingerprint, not as physics.
    """

    curvatures: np.ndarray          # 1/R, nm^-1
    radii: np.ndarray               # nm
    polarizations: np.ndarray       # P_r, e/nm
    f_curvature: float              # slope dP_r / d(1/R), in e
    intercept: float                # free-fit intercept; should be ~0
    cells: list[ChiralCell] = None  # type: ignore[assignment]
    through_origin: bool = True

    @property
    def f_modes_convention(self) -> float:
        """The same number in the harmonic pipeline's convention: ``-2 f``.

        ``flexo2d_fem.harmonic.modes`` (split out to
        flexo2d-fem) defined the bending measure as ``d/dx``
        of ``u_zx = (1/2) dU_z/dx``, and ``kappa = -d2U_z/dx2``; hence the
        factor ``-2``. Kept so the two routes can be compared on equal
        terms. It is still a geometry probe, not a coefficient -- see the
        class docstring.
        """
        return -2.0 * self.f_curvature

    @property
    def per_tube(self) -> np.ndarray:
        """``P_r * R`` per tube -- constant if the response is linear in 1/R."""
        return self.polarizations * self.radii

    def report(self) -> str:
        lines = [
            "Rigid point-charge probe of the tube geometry",
            "NOT the flexoelectric coefficient -- see TubeFlexoResult",
            "-" * 62,
            f"{'(n,m)':>10} {'R nm':>8} {'1/R 1/nm':>10} "
            f"{'P_r e/nm':>13} {'P_r*R e':>13}",
        ]
        labels = (
            [f"({c.n},{c.m})" for c in self.cells]
            if self.cells else [""] * len(self.radii)
        )
        for lab, R, k, P, f in zip(
            labels, self.radii, self.curvatures, self.polarizations,
            self.per_tube,
        ):
            lines.append(f"{lab:>10} {R:8.4f} {k:10.4f} {P:13.5e} {f:13.5e}")
        spread = (
            float(np.ptp(self.per_tube) / abs(np.mean(self.per_tube)))
            if len(self.per_tube) > 1 and np.mean(self.per_tube) != 0
            else 0.0
        )
        lines += [
            "-" * 62,
            f"slope (P_r = f / R)             = {self.f_curvature:+.6e} e",
            f"same in the -2f convention      = "
            f"{self.f_modes_convention:+.6e} e",
            f"fit                             = "
            f"{'through the origin' if self.through_origin else 'free intercept'}",
            f"free-fit intercept at 1/R = 0   = {self.intercept:+.3e} e/nm"
            "   (should be ~0)",
            f"spread of P_r*R across tubes    = {spread:.2%}"
            "   (should be small if linear)",
            "",
            "For the coefficient, use flexo2d.radial_moment: the potential",
            "step needs no charges and is checked against VASP's own LVHAR",
            "potential to 0.17%.",
        ]
        return "\n".join(lines)


def tube_flexo(
    series: TubeSeries,
    charge_model: ChargeModel,
    cluster_scheme: ClusterScheme,
    *,
    through_origin: bool = True,
) -> TubeFlexoResult:
    """Transverse flexoelectric coefficient from the slope of ``P_r`` vs ``1/R``.

    No ansatz and no harmonic fit: one straight line.

    Parameters
    ----------
    through_origin
        Constrain the fit to pass through ``P_r = 0`` at ``1/R = 0``, which is
        what a flat sheet must give. On by default, because a free intercept
        lets the tightest (most anharmonic) tube tilt the line and bias the
        linear-response coefficient. The unconstrained intercept is computed
        either way and reported as a diagnostic -- if it is not small compared
        with the data, the response is not linear in 1/R over this range.
    """
    # A tube is periodic along its axis and isolated across it. Reading one
    # back from a POSCAR loses that -- the format does not record it, so
    # `read_poscar` has to assume a slab -- and the consequence is silent: the
    # neighbour search stops wrapping along the axis, so every atom within a
    # bond length of the axial boundary loses a neighbour and its cluster is
    # incomplete. For an h-BN tube that is an 11% error in P_r with nothing
    # to show for it, which is why this is checked rather than documented.
    for tube, _ in series:
        if tuple(tube.pbc) != (False, False, True):
            raise ValueError(
                f"tube '{tube.label}' has pbc={tuple(tube.pbc)}, but a tube is "
                "periodic along z only: pbc=(False, False, True). A POSCAR "
                "does not record periodicity, so a tube read from disk comes "
                "back as a slab (True, True, False) and the clusters at the "
                "axial seam are then built without their neighbours across "
                "it. Pass pbc=(False, False, True) to flexo2d.read_poscar()."
            )

    pol = []
    for i, (tube, cell) in enumerate(series):
        q = atom_charges(charge_model, tube, i)
        p_r, _ = radial_polarization(tube, cell, q, cluster_scheme)
        pol.append(p_r)

    curv = series.curvatures
    pol = np.asarray(pol, dtype=float)

    if len(series) == 1:
        free_slope, intercept = float(pol[0] / curv[0]), 0.0
    else:
        free_slope, intercept = (float(v) for v in np.polyfit(curv, pol, 1))

    if through_origin:
        slope = float(np.dot(curv, pol) / np.dot(curv, curv))
    else:
        slope = free_slope

    return TubeFlexoResult(
        curvatures=curv,
        radii=series.radii,
        polarizations=pol,
        f_curvature=slope,
        intercept=intercept,
        cells=list(series.cells),
        through_origin=through_origin,
    )
