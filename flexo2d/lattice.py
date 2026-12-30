"""What kind of 2D lattice is this, is it primitive, and which tubes does it allow?

Rolling a sheet into an ``(n, m)`` nanotube is an operation on the *lattice*,
not on the file you happened to be handed. Three things about an input cell
decide whether the result means what you think it does, and none of them are
visible by eye in a POSCAR:

**1. The frame.** :mod:`flexo2d.tube` needs the two periodic vectors in the xy
plane and the vacuum along z. A POSCAR written by someone else may have the
vacuum along a or b, or the sheet tilted out of the xy plane.
:func:`reorient_sheet` finds the vacuum direction from the atom distribution
and rotates the cell into the required frame.

**2. Primitivity.** A cell that contains two formula units related by a
translation is a *supercell*, and ``(n, m)`` indices on its basis mean
something different from ``(n, m)`` on the primitive basis. This is not a
corner case: the usual rectangular setting of a hexagonal monolayer is exactly
this -- a two-point centred cell with ``b/a = sqrt(3)``. Taking "the obvious
primitive cell" out of such a file by slicing one column of atoms produces a
structure that tiles into nonsense bond lengths and says nothing about it.
:func:`primitive_sheet` finds the centring translations from the atoms
themselves and divides them out.

**3. Commensurability.** A tube needs a lattice vector ``T`` exactly
perpendicular to ``C = n a1 + m a2``. Writing

.. code-block:: text

    r1 = (a1 . a2) / |a1|^2        r2 = |a2|^2 / |a1|^2

*every* chirality is commensurate if and only if ``r1`` and ``r2`` are both
rational -- which covers hexagonal (``-1/2, 1``), square (``0, 1``) and the
centred-hexagonal rectangle (``0, 3``). A general rectangular lattice has
``r2 = (b/a)^2`` irrational, and then only special families survive: ``(n, 0)``
and ``(0, m)`` always do, because the axes are already perpendicular, while a
chiral index pair generally does not. A rhombic (centred-rectangular) lattice
with an arbitrary angle allows ``(1, 1)`` and ``(1, -1)`` -- its rectangular
axes -- and little else. An oblique lattice allows nothing.

:func:`classify_lattice` reports all of this; :func:`flexo2d.tube.tube_candidates`
answers the practical form of the question by enumerating what actually works.

Because classification is only well defined on a reduced basis, every test here
is performed on the Gauss-reduced basis (:func:`gauss_reduce`), and
:class:`LatticeInfo` records whether the basis you supplied was already reduced.

Working out a cell, start to finish
-----------------------------------
.. code-block:: python

    from flexo2d import read_sheet, lattice_report, tube_series

    sheet = read_sheet("examples/MoS2/POSCAR")   # reorient, reduce, standardise
    print(lattice_report(sheet))
    series = tube_series(sheet, [(24, 0), (32, 0), (48, 0)])

:func:`read_sheet` is the entry point to prefer over a bare
:func:`flexo2d.io.read_poscar` whenever the file is going to be rolled.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from fractions import Fraction
from math import degrees, gcd, lcm

import numpy as np

from .io import read_poscar
from .structure import Structure

__all__ = [
    "LatticeInfo",
    "classify_lattice",
    "gauss_reduce",
    "transform_sheet",
    "centring_translations",
    "primitive_sheet",
    "standardize_sheet",
    "reorient_sheet",
    "prepare_sheet",
    "read_sheet",
    "lattice_report",
]

# Denominator ceiling for the metric-rationality verdict, squeezed from both
# sides. It cannot be loose: the best rational approximation with denominator
# <= D sits within about 1/D^2 of anything, so a high ceiling starts calling
# irrational ratios rational by accident -- at D = 400 roughly one random
# ratio in six would be accepted at ``RATIONAL_TOL``. It cannot be tight
# either: a rectangular cell with b/a = 1.4 (phosphorene as usually tabulated)
# has r2 = 49/25, every chirality really is commensurate, and a ceiling of 12
# would report the opposite while
# :func:`flexo2d.tube.tube_candidates` went on finding the tubes -- the report
# and the enumeration must not contradict each other. 100 accepts 49/25 and
# still rejects pi and (0.453/0.330)^2 by two orders of magnitude.
#
# This is a different quantity from ``chiral_cell(max_denominator=...)``,
# which rationalises one specific ratio per chirality and legitimately needs
# denominators of order n.
RATIONAL_DENOMINATOR = 100
RATIONAL_TOL = 1e-6


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LatticeInfo:
    """What the in-plane lattice of a sheet is.

    Attributes
    ----------
    kind
        ``hexagonal``, ``square``, ``rectangular``, ``centred-rectangular`` or
        ``oblique`` -- the five 2D Bravais lattices. In the language of 3D
        settings, ``rectangular`` is primitive orthorhombic,
        ``centred-rectangular`` is C-centred orthorhombic (also called
        rhombic), and ``square`` is tetragonal.
    a, b, gamma
        Lengths in nm and the angle between them in degrees, **of the reduced
        basis**, not necessarily of the basis you passed in.
    reduced
        Whether the supplied basis is itself reduced, i.e. ``|a1| <= |a2|``
        with the angle between them in ``[60, 120]`` degrees. When this is
        ``False``, ``(n, m)`` on your basis does not mean what ``(n, m)``
        means in the literature. Tested on the shape of the basis you passed,
        not on `transform`, which is not unique when two reductions tie.
    right_handed
        Whether ``a1 x a2`` points along ``+z`` in the basis you passed. A
        left-handed pair rolls into a mirrored tube, which matters only for a
        chiral material.
    transform
        An integer ``2 x 2`` matrix taking your basis to a reduced one:
        ``reduced = transform @ given``.
    r1, r2
        ``(a1.a2)/|a1|^2`` and ``|a2|^2/|a1|^2`` of the reduced basis.
    r1_exact, r2_exact
        Those ratios as exact fractions, or ``None`` when no small-denominator
        rational fits. Both non-``None`` means every chirality is
        commensurate.
    """

    kind: str
    a: float
    b: float
    gamma: float
    reduced: bool
    right_handed: bool
    transform: np.ndarray
    r1: float
    r2: float
    r1_exact: Fraction | None
    r2_exact: Fraction | None

    @property
    def all_chiralities(self) -> bool:
        """True when every ``(n, m)`` admits an exactly perpendicular ``T``."""
        return self.r1_exact is not None and self.r2_exact is not None

    @property
    def area(self) -> float:
        """Area of the primitive 2D cell, in nm^2."""
        return self.a * self.b * float(np.sin(np.radians(self.gamma)))

    def __str__(self) -> str:
        return (
            f"{self.kind}: a = {self.a:.5f} nm, b = {self.b:.5f} nm, "
            f"gamma = {self.gamma:.3f} deg"
        )


def _as_fraction(x: float, *, max_denominator: int = RATIONAL_DENOMINATOR,
                 tol: float = RATIONAL_TOL) -> Fraction | None:
    """`x` as an exact small fraction, or None if it is not rational enough."""
    frac = Fraction(float(x)).limit_denominator(max_denominator)
    if abs(float(frac) - float(x)) <= tol * max(abs(float(x)), 1.0):
        return frac
    return None


def gauss_reduce(a1, a2, *, tol: float = 1e-6
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange-Gauss reduction of a 2D basis.

    Returns ``(transform, lattice)``: an integer matrix with determinant
    ``+-1`` and the reduced row-wise basis ``transform @ [[a1], [a2]]``, in
    which ``|a1| <= |a2|`` and the angle lies in ``[60, 90]`` degrees. The
    reduction is applied to the metric only -- the Cartesian frame is
    untouched -- and ``a2`` is negated if needed to keep the pair right handed
    about ``+z``.

    The reduced range is usually quoted as ``[60, 120]``; its two ends are the
    same lattice when ``|a1| = |a2|``, so for a hexagonal lattice both are
    equally reduced and the tie is resolved towards 60 degrees. Without that
    rule the floating-point rounding of a quantity that is exactly 1/2 would
    decide which setting came back.

    `tol` is the relative slack on that tie, applied to squared lengths. It
    must not be of order the machine epsilon: a lattice vector written out to
    sixteen digits by someone else's code still misses the ideal hexagon by
    about 1e-7, which is enough to break the tie by numerical noise instead of
    by rule. The default covers file round-off and is still some thousand
    times tighter than the smallest genuine departure from 120 degrees that
    :func:`classify_lattice` would call hexagonal.

    Reduction is what makes "is this lattice hexagonal?" a well-posed
    question: a hexagonal lattice has infinitely many primitive bases, and only
    the reduced one shows ``|a1| = |a2|`` with a 60 degree angle.
    """
    lat = np.array([np.asarray(a1, dtype=float)[:2],
                    np.asarray(a2, dtype=float)[:2]])
    if abs(cross2(lat[0], lat[1])) < 1e-14:
        raise ValueError("a1 and a2 are collinear: not a 2D lattice")

    t = np.eye(2, dtype=np.int64)
    if lat[0] @ lat[0] > lat[1] @ lat[1]:
        lat = lat[::-1].copy()
        t = t[::-1].copy()
    for _ in range(200):
        mu = int(round(float(lat[1] @ lat[0]) / float(lat[0] @ lat[0])))
        if mu != 0:
            lat[1] -= mu * lat[0]
            t[1] -= mu * t[0]
        if lat[1] @ lat[1] >= lat[0] @ lat[0] - 1e-14:
            break
        lat = lat[::-1].copy()
        t = t[::-1].copy()
    else:                                           # pragma: no cover
        raise RuntimeError("Gauss reduction did not converge")

    if cross2(lat[0], lat[1]) < 0:                  # keep it right handed
        lat[1] = -lat[1]
        t[1] = -t[1]

    # Tie-break. At mu = +-1/2 exactly -- which is precisely the hexagonal
    # case -- two reductions are equally short and differ by gamma = 60 versus
    # 120 degrees. Without a rule the floating-point rounding of mu decides
    # which one comes out, so the same lattice is reported either way from one
    # call to the next, and everything keyed on the angle (the zigzag/armchair
    # naming, the meaning of the indices) becomes non-deterministic. Resolve
    # it towards gamma <= 90.
    if float(lat[0] @ lat[1]) < 0.0:
        cand = lat[1] + lat[0]
        if float(cand @ cand) <= float(lat[1] @ lat[1]) * (1.0 + tol):
            lat[1] = cand
            t[1] = t[1] + t[0]
    return t, lat


def classify_lattice(a1, a2, *, tol_length: float = 1e-3,
                     tol_angle: float = 0.25) -> LatticeInfo:
    """Name the 2D Bravais lattice spanned by `a1` and `a2`.

    Parameters
    ----------
    a1, a2
        In-plane lattice vectors, 2- or 3-component; the z part is ignored.
    tol_length
        Relative tolerance on ``|a| == |b|``.
    tol_angle
        Tolerance in degrees on the special angles 60, 90 and 120.
    """
    given = np.array([np.asarray(a1, dtype=float)[:2],
                      np.asarray(a2, dtype=float)[:2]])
    transform, lat = gauss_reduce(given[0], given[1])

    a = float(np.linalg.norm(lat[0]))
    b = float(np.linalg.norm(lat[1]))
    cos_g = float(lat[0] @ lat[1]) / (a * b)
    gamma = degrees(float(np.arccos(np.clip(cos_g, -1.0, 1.0))))

    equal = abs(b - a) <= tol_length * a
    is_90 = abs(gamma - 90.0) <= tol_angle
    is_hex = min(abs(gamma - 60.0), abs(gamma - 120.0)) <= tol_angle

    if equal and is_hex:
        kind = "hexagonal"
    elif equal and is_90:
        kind = "square"
    elif is_90:
        kind = "rectangular"
    elif equal:
        kind = "centred-rectangular"
    else:
        kind = "oblique"

    # A hexagonal lattice has a 60 and a 120 setting that are the same
    # lattice, and `gauss_reduce` can only break that tie to within numerical
    # noise. Here the tie is already decided -- the lattice has been *called*
    # hexagonal, within `tol_length` and `tol_angle` -- so convert to the 60
    # setting by rule rather than by rounding. Everything keyed on the angle
    # (which (n,m) is zigzag, which is armchair, what `standardize_sheet`
    # does) then stops depending on the last digits of the input file.
    if kind == "hexagonal" and gamma > 90.0:
        lat = np.array([lat[0], lat[1] + lat[0]])
        transform = np.array([transform[0], transform[1] + transform[0]])
        b = float(np.linalg.norm(lat[1]))
        cos_g = float(lat[0] @ lat[1]) / (a * b)
        gamma = degrees(float(np.arccos(np.clip(cos_g, -1.0, 1.0))))

    r1 = float(lat[0] @ lat[1]) / float(lat[0] @ lat[0])
    r2 = float(lat[1] @ lat[1]) / float(lat[0] @ lat[0])

    # Whichever of r1, r2 the symmetry fixes, take from the symmetry rather
    # than from the floats. A hexagonal lattice has r1 = 1/2 and r2 = 1 by
    # definition of being hexagonal, and that decision has already been made
    # here with a physical tolerance (`tol_length`, `tol_angle`). Reading them
    # back off the lattice vectors instead means a cell written to five or six
    # significant figures -- an ordinary POSCAR -- misses 1/2 by more than
    # `RATIONAL_TOL` and gets reported as not commensurate, which for h-BN or
    # graphene is simply false. Only the ratio the symmetry leaves free is
    # decided numerically.
    fixed: dict[str, Fraction] = {}
    if kind == "hexagonal":
        fixed = {"r1": Fraction(1, 2), "r2": Fraction(1)}
    elif kind == "square":
        fixed = {"r1": Fraction(0), "r2": Fraction(1)}
    elif kind == "rectangular":
        fixed = {"r1": Fraction(0)}
    elif kind == "centred-rectangular":
        fixed = {"r2": Fraction(1)}
    r1_exact = fixed.get("r1", _as_fraction(r1))
    r2_exact = fixed.get("r2", _as_fraction(r2))

    # Is the basis as given already reduced? Test the shape of that basis
    # directly rather than looking at `transform`: when the reduction has a
    # tie (mu = +-1/2 exactly, which is the hexagonal case) two different
    # transforms are equally valid and the floating-point rounding decides
    # which one comes out, so a transform-based test is not deterministic.
    g_a = float(np.linalg.norm(given[0]))
    g_b = float(np.linalg.norm(given[1]))
    g_cos = float(given[0] @ given[1]) / (g_a * g_b)
    g_gamma = degrees(float(np.arccos(np.clip(g_cos, -1.0, 1.0))))
    reduced = bool(
        g_b >= g_a * (1.0 - tol_length)
        and 60.0 - tol_angle <= g_gamma <= 120.0 + tol_angle
    )

    return LatticeInfo(
        kind=kind, a=a, b=b, gamma=gamma, reduced=reduced,
        right_handed=bool(cross2(given[0], given[1]) > 0.0),
        transform=transform,
        r1=r1, r2=r2,
        r1_exact=r1_exact, r2_exact=r2_exact,
    )


# --------------------------------------------------------------------------
# frame: vacuum along z, sheet in xy
# --------------------------------------------------------------------------
def _periodic_spread(f: np.ndarray) -> float:
    """Circular range of fractional coordinates `f`, in ``[0, 1)``.

    ``1 - (largest gap)``. A thin slab gives a small value wherever it sits in
    the cell, which a plain min-to-max range does not: a layer straddling
    ``z = 0`` would look as if it filled the cell.
    """
    s = np.sort(np.asarray(f, dtype=float))
    if s.size < 2:
        return 0.0
    gaps = np.diff(np.concatenate([s, [s[0] + 1.0]]))
    return float(1.0 - gaps.max())


def cross2(u, v) -> float:
    """``u x v`` for two in-plane vectors, as the scalar it is.

    Two reasons, and the second is the one that bites. ``np.cross`` on a pair
    of 2-vectors costs about 160 us -- it normalises axes and moves them about
    -- which dominates :func:`flexo2d.tube.chiral_cell` once the lattice tag
    is cached, and that is called tens of thousands of times by a
    commensuration search.

    And **numpy removed the 2-vector case**. It was deprecated in numpy 2.0
    and is gone by 2.5, where ``np.cross`` on 2-vectors raises ``ValueError:
    Both input arrays must be (arrays of) 3-dimensional vectors``. Every
    in-plane cross product in this package goes through here so that there is
    one place for that, rather than a failure per call site on whichever
    numpy the reader happens to have.
    """
    return float(u[0]) * float(v[1]) - float(u[1]) * float(v[0])


def _frame_rotation(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Rotation whose rows send `a1` to +x and ``a1 x a2`` to +z."""
    e1 = a1 / np.linalg.norm(a1)
    e3 = np.cross(a1, a2)
    e3 = e3 / np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return np.array([e1, e2, e3])


def reorient_sheet(structure: Structure, *, vacuum_axis: int | None = None,
                   tol: float = 1e-6) -> Structure:
    """Rotate and permute `structure` into the frame :mod:`flexo2d.tube` needs.

    On return, lattice vectors 0 and 1 are the periodic in-plane pair (right
    handed, with vector 0 along +x), and vector 2 is the vacuum, along +z.

    Parameters
    ----------
    vacuum_axis
        Which lattice vector is the vacuum. By default it is identified from
        the atoms: the direction along which they occupy the smallest fraction
        of the cell. ``pbc`` is deliberately *not* used as the hint, because
        :func:`flexo2d.io.read_poscar` has no way to know and always reports
        ``(True, True, False)``.
    tol
        Relative tolerance for calling the vacuum vector perpendicular to the
        sheet.

    Raises
    ------
    ValueError
        If no direction looks like vacuum. Pass `vacuum_axis` explicitly for a
        cell with so few atoms that the test is inconclusive.
    """
    cell = np.asarray(structure.cell, dtype=float)
    if abs(float(np.linalg.det(cell))) < 1e-14:
        raise ValueError("cell is singular")

    if vacuum_axis is None:
        frac = structure.positions @ np.linalg.inv(cell)
        frac = frac - np.floor(frac)
        spreads = np.array([_periodic_spread(frac[:, k]) for k in range(3)])
        k = int(np.argmin(spreads))
        # Ties happen for a cell with one or two atoms, where the atoms occupy
        # a single point along every direction; the vacuum is then the long one.
        near = [q for q in range(3) if spreads[q] <= spreads[k] + 0.05]
        k = max(near, key=lambda q: float(np.linalg.norm(cell[q])))
        if spreads[k] > 0.5:
            raise ValueError(
                "could not identify a vacuum direction: the atoms fill "
                f"{spreads[k]:.0%} of the cell along every lattice vector "
                f"(spreads {np.round(spreads, 3).tolist()}). This does not "
                "look like a 2D sheet with vacuum; pass vacuum_axis= to say "
                "which vector it is."
            )
    else:
        k = int(vacuum_axis)
        if k not in (0, 1, 2):
            raise ValueError(f"vacuum_axis must be 0, 1 or 2, got {k}")

    i, j = [q for q in range(3) if q != k]
    if float(np.cross(cell[i], cell[j]) @ cell[k]) < 0:
        i, j = j, i

    rot = _frame_rotation(cell[i], cell[j])
    new_cell = np.array([cell[i] @ rot.T, cell[j] @ rot.T, cell[k] @ rot.T])
    positions = structure.positions @ rot.T

    # The in-plane pair is now exactly in xy by construction; the vacuum vector
    # need not be along z. For a monolayer the vacuum direction is discarded
    # the moment the sheet is rolled, so a slanted c is projected rather than
    # refused -- but it is worth saying out loud.
    slant = float(np.linalg.norm(new_cell[2, :2]))
    if slant > tol * float(np.linalg.norm(new_cell[2])):
        warnings.warn(
            f"the vacuum vector is not perpendicular to the sheet: it leans "
            f"{slant:.4f} nm in plane. Using its perpendicular component "
            f"({new_cell[2, 2]:.4f} nm); this changes the periodic images "
            "along the vacuum direction, which is harmless for a monolayer "
            "with real vacuum and wrong for anything stacked.",
            RuntimeWarning,
            stacklevel=2,
        )
    new_cell[2, :2] = 0.0
    new_cell[0, 2] = new_cell[1, 2] = 0.0

    return Structure(
        species=structure.species.copy(),
        positions=positions,
        cell=new_cell,
        pbc=(True, True, False),
        label=structure.label,
        atom_masses=(None if structure.atom_masses is None
                     else structure.atom_masses.copy()),
    )


# --------------------------------------------------------------------------
# primitivity
# --------------------------------------------------------------------------
def _species_codes(species) -> np.ndarray:
    return np.unique(np.asarray(species, dtype=object).astype(str),
                     return_inverse=True)[1]


def centring_translations(structure: Structure, *,
                          tol: float = 1e-3) -> list[np.ndarray]:
    """In-plane fractional translations that map the crystal onto itself.

    A non-empty result means the cell is a supercell: it contains
    ``len(result) + 1`` copies of a smaller cell, and ``(n, m)`` indices on its
    basis are not the ones in the literature.

    Only pure in-plane translations are considered, which is the complete set
    for a sheet: there is no periodicity along z to translate by.

    Parameters
    ----------
    tol
        Distance in nm within which two atoms count as the same site. The
        default, 0.001 nm = 0.01 Angstrom, is loose enough for POSCAR rounding
        and tight enough not to merge distinct sites.
    """
    lat = np.asarray(structure.cell, dtype=float)[:2, :2]
    if abs(float(np.linalg.det(lat))) < 1e-14:
        raise ValueError("in-plane lattice is singular; reorient_sheet first")

    frac = structure.positions[:, :2] @ np.linalg.inv(lat)
    frac = frac - np.floor(frac)
    z = structure.positions[:, 2]
    codes = _species_codes(structure.species)
    same = codes[:, None] == codes[None, :]

    def maps_onto(t: np.ndarray) -> bool:
        d = (frac + t)[:, None, :] - frac[None, :, :]
        d = d - np.round(d)                       # minimum image, fractional
        dist = np.linalg.norm(d @ lat, axis=2)
        ok = same & (dist <= tol) & (np.abs(z[:, None] - z[None, :]) <= tol)
        return bool(np.all(ok.sum(axis=1) == 1))

    # Candidates: differences to same-species atoms at the same height. A pure
    # in-plane translation preserves z, so this list is complete.
    vals, counts = np.unique(codes, return_counts=True)
    idx = np.nonzero(codes == vals[int(np.argmin(counts))])[0]
    i0 = int(idx[0])

    found: list[np.ndarray] = []
    for j in idx[1:]:
        if abs(z[j] - z[i0]) > tol:
            continue
        t = frac[j] - frac[i0]
        t = t - np.floor(t)
        if float(np.linalg.norm((t - np.round(t)) @ lat)) <= tol:
            continue                              # the identity
        if maps_onto(t):
            found.append(t)
    return found


def _row_hnf_2d(rows) -> np.ndarray:
    """Basis of the 2D integer lattice generated by `rows`, in Hermite form.

    Each step replaces a pair of generators by another pair spanning the same
    lattice, so the generated lattice is invariant throughout.
    """
    pivot = (0, 0)
    rest: list[tuple[int, int]] = []
    for row in np.asarray(rows, dtype=np.int64):
        r = (int(row[0]), int(row[1]))
        while r[0] != 0:
            if pivot[0] == 0:
                pivot, r = r, pivot
                continue
            if abs(pivot[0]) > abs(r[0]):
                pivot, r = r, pivot
            k = r[0] // pivot[0]
            r = (r[0] - k * pivot[0], r[1] - k * pivot[1])
        rest.append(r)
    if pivot[0] == 0:
        raise ValueError("generators span no full-rank lattice")
    if pivot[0] < 0:
        pivot = (-pivot[0], -pivot[1])

    second = 0
    for r in rest:
        second = gcd(second, abs(r[1]))
    if second == 0:
        raise ValueError("generators span no full-rank lattice")
    return np.array([[pivot[0], pivot[1] % second], [0, second]],
                    dtype=np.int64)


def primitive_sheet(structure: Structure, *, tol: float = 1e-3
                    ) -> tuple[Structure, int]:
    """Divide out any centring translations, returning the primitive sheet.

    Returns ``(sheet, n_copies)``, where `n_copies` is how many primitive cells
    the input contained. ``n_copies == 1`` returns the input unchanged.

    This is the guard against the commonest way to get a wrong answer from a
    correct-looking POSCAR. The standard rectangular setting of a hexagonal
    monolayer is a two-point centred cell: its atoms form two interleaved rows,
    so the repeat along ``a`` spans *two* columns. Cutting out "one column"
    by hand gives a cell that tiles into bond lengths shorter than any real
    bond -- and nothing about it looks wrong until you check the coordination.

    The basis that comes back is the Hermite normal form of the translation
    group, which spans the right lattice but is not reduced -- it can be
    noticeably skew. Follow with :func:`standardize_sheet`, or just use
    :func:`prepare_sheet`, which does both.

    Parameters
    ----------
    tol
        Site-matching distance in nm, as in :func:`centring_translations`.
    """
    shifts = centring_translations(structure, tol=tol)
    if not shifts:
        return structure, 1

    lat = np.asarray(structure.cell, dtype=float)[:2, :2]
    n_atoms = structure.n_atoms

    # Common denominator of the translations, exactly. Their denominators
    # divide the order of the translation group, which divides n_atoms.
    den = 1
    for t in shifts:
        for x in t:
            frac = Fraction(float(x)).limit_denominator(n_atoms)
            if abs(float(frac) - float(x)) > 1e-4:
                warnings.warn(
                    f"centring translation {np.round(t, 6).tolist()} is not a "
                    "simple fraction of the cell; leaving the cell as it is. "
                    "The structure may be distorted, or tol may be too loose.",
                    RuntimeWarning, stacklevel=2,
                )
                return structure, 1
            den = lcm(den, frac.denominator)

    rows = [[int(round(t[0] * den)), int(round(t[1] * den))] for t in shifts]
    rows += [[den, 0], [0, den]]
    basis = _row_hnf_2d(rows)
    n_copies = int(round(den * den / float(np.linalg.det(basis))))
    if n_copies < 1 or n_atoms % n_copies:
        raise ValueError(
            f"centring translations imply {n_copies} primitive cells, which "
            f"does not divide {n_atoms} atoms; try a tighter tol"
        )

    prim_lat = (basis.astype(float) / den) @ lat
    inv_prim = np.linalg.inv(prim_lat)
    new_frac = structure.positions[:, :2] @ inv_prim
    new_frac = new_frac - np.floor(new_frac)
    z = structure.positions[:, 2]
    codes = _species_codes(structure.species)

    keep: list[int] = []
    for i in range(n_atoms):
        duplicate = False
        for j in keep:
            d = new_frac[i] - new_frac[j]
            d = d - np.round(d)
            if (codes[i] == codes[j]
                    and float(np.linalg.norm(d @ prim_lat)) <= tol
                    and abs(z[i] - z[j]) <= tol):
                duplicate = True
                break
        if not duplicate:
            keep.append(i)

    if len(keep) * n_copies != n_atoms:
        raise ValueError(
            f"reduction kept {len(keep)} of {n_atoms} atoms, which is not "
            f"1/{n_copies} of them; the structure is probably distorted or "
            "tol is too loose"
        )

    sel = np.array(keep, dtype=int)
    xy = (new_frac[sel] - np.floor(new_frac[sel])) @ prim_lat
    cell = np.zeros((3, 3))
    cell[0, :2] = prim_lat[0]
    cell[1, :2] = prim_lat[1]
    cell[2] = structure.cell[2]

    sheet = Structure(
        species=structure.species[sel],
        positions=np.column_stack([xy, z[sel]]),
        cell=cell,
        pbc=(True, True, False),
        label=structure.label,
        atom_masses=(None if structure.atom_masses is None
                     else structure.atom_masses[sel]),
    )
    return sheet, n_copies


# --------------------------------------------------------------------------
# standard setting
# --------------------------------------------------------------------------
def transform_sheet(structure: Structure, matrix) -> Structure:
    """Re-express `structure` on the in-plane basis ``matrix @ (a1, a2)``.

    `matrix` must be a ``2 x 2`` integer matrix of determinant ``+-1``, so the
    lattice -- and therefore the crystal -- is unchanged; only the names of the
    two vectors are. Atoms are re-wrapped into the new cell.
    """
    mat = np.asarray(matrix, dtype=float)
    if mat.shape != (2, 2):
        raise ValueError(f"matrix must be (2, 2), got {mat.shape}")
    det = float(np.linalg.det(mat))
    if abs(abs(det) - 1.0) > 1e-9:
        raise ValueError(
            f"matrix determinant is {det:.6g}; transform_sheet only applies "
            "unimodular changes of basis. Use flexo2d.tube.planar_supercell "
            "to enlarge a cell."
        )

    lat = np.asarray(structure.cell, dtype=float)[:2, :2]
    new_lat = mat @ lat
    frac = structure.positions[:, :2] @ np.linalg.inv(new_lat)
    frac = frac - np.floor(frac)

    cell = np.zeros((3, 3))
    cell[0, :2] = new_lat[0]
    cell[1, :2] = new_lat[1]
    cell[2] = structure.cell[2]

    return Structure(
        species=structure.species.copy(),
        positions=np.column_stack([frac @ new_lat, structure.positions[:, 2]]),
        cell=cell,
        pbc=(True, True, False),
        label=structure.label,
        atom_masses=(None if structure.atom_masses is None
                     else structure.atom_masses.copy()),
    )


def standardize_sheet(structure: Structure, *, hexagonal_gamma: float = 60.0,
                      align_x: bool = True, tol_angle: float = 0.25
                      ) -> Structure:
    """Put the in-plane basis in its reduced, conventional setting.

    Gauss-reduces the basis, keeps the pair right handed, and -- for a
    hexagonal lattice -- fixes the angle between the two vectors, because the
    meaning of ``(n, m)`` depends on it. With the default 60 degrees the
    indices are the textbook nanotube ones: ``(n, 0)`` is zigzag and ``(n, n)``
    is armchair. At 120 degrees those two swap.

    Parameters
    ----------
    hexagonal_gamma
        ``60`` or ``120``. Ignored for a non-hexagonal lattice, where the angle
        is not ours to choose.
    align_x
        Also rotate the cell so ``a1`` lies along ``+x``, which is what VASP
        and most viewers expect.
    """
    if hexagonal_gamma not in (60.0, 120.0):
        raise ValueError(
            f"hexagonal_gamma must be 60 or 120, got {hexagonal_gamma}"
        )

    info = classify_lattice(structure.cell[0], structure.cell[1])
    out = transform_sheet(structure, info.transform)

    if info.kind == "hexagonal":
        # 60 -> 120 by a2 - a1, and 120 -> 60 by a1 + a2; both keep |a2| and
        # the handedness, and both have determinant +1.
        if abs(info.gamma - hexagonal_gamma) > tol_angle:
            flip = ([[1, 0], [-1, 1]] if hexagonal_gamma == 120.0
                    else [[1, 0], [1, 1]])
            out = transform_sheet(out, flip)

    if align_x:
        rot = _frame_rotation(out.cell[0], out.cell[1])
        cell = out.cell @ rot.T
        cell[2, :2] = 0.0
        cell[0, 2] = cell[1, 2] = 0.0
        out = Structure(
            species=out.species, positions=out.positions @ rot.T, cell=cell,
            pbc=out.pbc, label=out.label, atom_masses=out.atom_masses,
        )
    return out


# --------------------------------------------------------------------------
# the whole pipeline, and the reader
# --------------------------------------------------------------------------
def prepare_sheet(structure: Structure, *, reorient: bool = True,
                  primitive: bool = True, standardize: bool = True,
                  center: bool = True, hexagonal_gamma: float = 60.0,
                  vacuum_axis: int | None = None, tol: float = 1e-3
                  ) -> Structure:
    """Get an arbitrary input cell into the state :func:`roll` expects.

    In order: reorient into the xy/z frame, divide out centring translations,
    reduce to the conventional setting, and shift the mass-weighted mean plane
    to ``z = 0`` (which is the neutral surface the roll preserves).

    Warns -- rather than failing -- when the input turns out to be a supercell,
    because that silently changes what ``(n, m)`` means.

    Every step can be switched off, but switching one off is a claim that the
    input already satisfies it.
    """
    out = structure
    if reorient:
        out = reorient_sheet(out, vacuum_axis=vacuum_axis)
    if primitive:
        out, n_copies = primitive_sheet(out, tol=tol)
        if n_copies > 1:
            warnings.warn(
                f"the input cell is a supercell: it holds {n_copies} primitive "
                f"cells ({structure.n_atoms} atoms reduced to {out.n_atoms}). "
                "Chiral indices are taken on the primitive basis, which is "
                "the convention in the literature but not the one the input "
                "file implied.",
                RuntimeWarning, stacklevel=2,
            )
    if standardize:
        out = standardize_sheet(out, hexagonal_gamma=hexagonal_gamma)
    if center:
        out = out.centered_on_mass_plane()
    return out


def read_sheet(path: str, **kwargs) -> Structure:
    """Read a POSCAR/CONTCAR and prepare it for rolling.

    ``read_sheet(path)`` is :func:`flexo2d.io.read_poscar` followed by
    :func:`prepare_sheet`, and is the reader to use when the file is going to
    become a tube. Keyword arguments go to :func:`prepare_sheet`.

    The file may hold any of the five 2D lattices, in any orientation, and may
    be a supercell; what comes back is one primitive cell in the conventional
    setting, in the xy plane, with vacuum along z and the neutral plane at
    ``z = 0``.
    """
    return prepare_sheet(read_poscar(path), **kwargs)


def lattice_report(structure: Structure, *, tol: float = 1e-3) -> str:
    """A short human-readable account of a sheet's lattice, as text.

    Prints the lattice type, the two in-plane lengths and the angle
    between them, the cell area and atom count, whether the cell is
    primitive, the metric ratios, which chiralities the lattice admits,
    and which setting the indices are being read on.

    The ``metric`` line is the one that matters: with ``r1 = (a1.a2)/|a1|^2``
    and ``r2 = |a2|^2/|a1|^2``, every ``(n, m)`` is commensurate if and
    only if both are rational, and when they are not only specific
    families survive. The ``convention`` line exists because the 60 and
    120 degree settings of the same hexagonal lattice exchange half the
    members of the zigzag and armchair families, so ``(n, 0)`` does not
    mean the same tube in both.
    """
    info = classify_lattice(structure.cell[0], structure.cell[1])
    shifts = centring_translations(structure, tol=tol)

    # The angle of the basis as given, which is not info.gamma: a hexagonal
    # lattice is canonicalised to the 60 setting, and for a cell handed over
    # at 120 the two differ by exactly the flip that swaps zigzag and
    # armchair. Reporting only the canonical angle while naming the families
    # for it would describe a cell the caller does not have.
    u, v = np.asarray(structure.cell[0])[:2], np.asarray(structure.cell[1])[:2]
    given_gamma = degrees(float(np.arccos(np.clip(
        float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))
    flipped = abs(given_gamma - info.gamma) > 1.0

    gamma_line = f"  gamma      : {info.gamma:.3f} deg"
    if flipped:
        gamma_line += (f"  (the basis as given: {given_gamma:.3f} deg -- the "
                       "same lattice in the other setting)")

    lines = [
        f"lattice      : {info.kind}",
        f"  a, b       : {info.a:.5f}, {info.b:.5f} nm  "
        f"(b/a = {info.b / info.a:.5f})",
        gamma_line,
        f"  cell area  : {info.area:.6f} nm^2, {structure.n_atoms} atoms",
    ]
    if not info.reduced:
        lines.append(
            "  basis      : NOT reduced; a reduced basis is "
            f"{info.transform.tolist()} @ (a1, a2). Chiral indices on the "
            "basis as given are not the conventional ones."
        )
    if not info.right_handed:
        lines.append(
            "  handedness : left handed (a1 x a2 points along -z); the rolled "
            "tube would be mirrored. standardize_sheet() fixes this."
        )
    if shifts:
        lines.append(
            f"  primitive  : no -- {len(shifts) + 1} centring translations, "
            f"e.g. {np.round(shifts[0], 4).tolist()}. Call prepare_sheet()."
        )
    else:
        lines.append("  primitive  : yes (no centring translation found)")

    r1 = "irrational" if info.r1_exact is None else str(info.r1_exact)
    r2 = "irrational" if info.r2_exact is None else str(info.r2_exact)
    lines.append(f"  metric     : r1 = {r1}, r2 = {r2}")
    if info.all_chiralities:
        lines.append("  tubes      : every (n, m) is commensurate")
        den = max(info.r1_exact.denominator, info.r2_exact.denominator)
        if den > 4:
            lines.append(
                f"               but the metric needs a denominator of {den}, "
                "so the axial period of a chiral tube is long and its cell "
                "has many hundreds of atoms. tube_candidates() prints the "
                "cost of each direction."
            )
    else:
        lines.append(
            "  tubes      : only special directions are commensurate "
            "(the metric is not rational in a^2); "
            "use tube_candidates() to list them"
        )
    if info.kind == "hexagonal":
        # Named for the basis the caller actually holds, not the canonical one.
        if given_gamma < 90.0:
            names = ("(n,0) is zigzag and (n,n) is armchair -- "
                     "the textbook setting")
        else:
            names = ("(n,0) is zigzag but so is (n,n); armchair is (n,-n). "
                     "standardize_sheet() converts to the 60 deg setting")
        lines.append(
            f"  convention : gamma = {given_gamma:.1f} deg as given, so {names}"
        )
    return "\n".join(lines)
