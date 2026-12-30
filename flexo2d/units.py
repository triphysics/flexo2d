"""Unit conventions and conversions.

Internally **everything** is kept in a single consistent set of units:

======================  =========================
quantity                internal unit
======================  =========================
length                  nanometre (nm)
charge                  elementary charge (e)
mass                    atomic mass unit (u)
dipole moment           e.nm
wavevector              1/nm
======================  =========================

Flexoelectric and piezoelectric coefficients therefore come out *per cluster*
(per formula unit) as

* ``f_ijkl``  ->  e.nm^2
* ``e_ijk``   ->  e.nm

Dividing by the in-plane area of one cluster turns these into the intensive 2D
coefficients usually quoted in the literature; :func:`to_si` and
:func:`per_area` do that for you.
"""

from __future__ import annotations

ELEMENTARY_CHARGE = 1.602176634e-19   # C
NM = 1e-9                             # m
VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m

#: ``value_in_SI = value_internal * CONVERSIONS[name]``
CONVERSIONS = {
    # dipole moment: e.nm -> C.m
    "dipole": ELEMENTARY_CHARGE * NM,
    # piezoelectric-like, per cluster: e.nm -> C.m
    "piezo_per_cluster": ELEMENTARY_CHARGE * NM,
    # flexoelectric, per cluster: e.nm^2 -> C.m^2
    "flexo_per_cluster": ELEMENTARY_CHARGE * NM**2,
    # 2D polarization: e/nm -> C/m
    "polarization_2d": ELEMENTARY_CHARGE / NM,
    # 2D piezoelectric coefficient: e/nm * nm = e -> C
    "piezo_2d": ELEMENTARY_CHARGE,
    # 2D flexoelectric coefficient: e.nm -> C.m  (often quoted in nC/m * nm)
    "flexo_2d": ELEMENTARY_CHARGE * NM,
    # The log moment is eps0 times a potential, so dividing it by eps0 gives
    # back the potential step across the wall: e/nm -> V.
    "potential_step": ELEMENTARY_CHARGE / (NM * VACUUM_PERMITTIVITY),
}

#: Flexovoltage in the units of Springolo, Royo & Stengel, PRL 127, 216801
#: (2021), Table I: ``phi = Delta_V * R`` in nV.m. With ``Delta_V`` in volts
#: and ``R`` in nm the product is already nV.m, so a slope ``a`` in e (that is,
#: ``p[e/nm] = a * kappa[1/nm]``) converts straight across.
FLEXOVOLTAGE_PER_E = CONVERSIONS["potential_step"]


def to_si(value, kind: str):
    """Convert an internal-unit `value` of the given `kind` to SI.

    Internally everything is in nm and elementary charges, which keeps the
    numbers near unity and the arithmetic readable. `kind` selects the
    factor: ``dipole``, ``polarization_2d``, ``flexo_2d``,
    ``flexo_per_cluster``, ``piezo_2d``, ``piezo_per_cluster`` or
    ``potential_step``.

    Reach for this at the point of reporting, not inside a calculation. A
    coefficient converted early and then combined with an unconverted one
    is the kind of mistake no test catches, because both numbers look
    plausible.
    """
    try:
        return value * CONVERSIONS[kind]
    except KeyError as exc:  # pragma: no cover - programming error
        raise KeyError(
            f"unknown unit kind {kind!r}; known: {sorted(CONVERSIONS)}"
        ) from exc


def per_area(value, area_nm2: float):
    """Make a per-cluster coefficient intensive by dividing by a cluster area.

    Parameters
    ----------
    value
        Coefficient per cluster (``e.nm^2`` for flexoelectric, ``e.nm`` for
        piezoelectric).
    area_nm2
        In-plane area belonging to one cluster, in nm^2.
    """
    if area_nm2 <= 0:
        raise ValueError("area_nm2 must be positive")
    return value / area_nm2


def flexo_2d_to_nC_per_m(value_e_nm: float) -> float:
    """``e.nm`` (2D flexoelectric coefficient) -> ``nC/m`` times nm.

    This is the combination most papers tabulate for 2D flexoelectricity, i.e.
    a transverse flexoelectric coefficient with dimensions of
    polarization/curvature.
    """
    return value_e_nm * ELEMENTARY_CHARGE / NM * 1e9 * NM  # = value * e/nm * nm

