"""flexo2d -- the flexoelectric response of a 2D material, from DFT output.

**Given nanotube DFT output for a 2D material, produce its flexovoltage.**

The observable is the electrostatic potential step across the bent sheet's
wall. For a neutral cell with cylindrical symmetry, Poisson's equation gives

    ``p = eps0 * dphi = (1 / 2 pi L) * integral rho ln(r / r0) dV``   [e/nm]

and ``phi = dV * R`` in nV.m is what Springolo, Royo & Stengel, PRL **127**,
216801 (2021) tabulate. It needs no charges assigned to any atom, and it is
the only quantity here that has been checked against anything outside this
package:

* against VASP's own ``LVHAR`` potential, on all six h-BN tubes: **0.17 %**
  on average, 0.33 % at worst;
* against that paper's Table I: -0.223 nV.m against their -0.2009 for h-BN,
  -0.395 against -0.3269 for MoS2 -- the accuracy they state the direct
  nanotube route allows.

Quick start
-----------
.. code-block:: python

    import flexo2d as fx

    st, grid = fx.read_chgcar("CHGCAR", pbc=(False, False, True))
    m = fx.radial_moment(st, grid, fx.read_zval("POTCAR"))
    print(m.report())        # potential step, flexovoltage, the checks

    # and, where a LVHAR run exists, the same number read off VASP:
    st, pot = fx.read_locpot("LOCPOT", pbc=(False, False, True))
    print(fx.potential_step(st, pot).report())

Fit ``p`` against ``1/R`` across a series of tubes for the coefficient;
``examples/analyse_dft_sets.py`` does that and prints the published
comparisons beside it.

What is a result here, and what is not
--------------------------------------
Only the log moment is a result. Two other things are computed and reported,
and neither is a coefficient:

* **The first radial moment** (:attr:`RadialMoment.polarization`) is the
  definition used by the published fifty-monolayer survey of Kumar, Codony
  *et al.*, and this package reproduces it to 3 %. It is kept because that
  reproduction is what pins the disagreement in the literature to the
  definition rather than to anybody's numerics -- but 94 % of it for h-BN,
  96 % for MoS2 and 99.8 % for phosphorene is a geometric artifact that a
  neutral spherical charge cloud contributes to at leading order in
  curvature. :attr:`RadialMoment.artifact_fraction` says how much.

* **The point-charge routes** (:func:`tube_flexo` with
  :class:`BornCharges` or :class:`FixedCharges`) assign charge to atoms. For
  h-BN that gives +0.273 nV.m where the truth is -0.2009 -- wrong sign -- and
  it matches neither term of the standard clamped-ion / lattice-mediated
  decomposition. Keep using it for what it is good at: it amplifies ~0.01 nm
  differences in buckling into one number, which is a sensitive geometric
  fingerprint for validating a machine-learned potential, and is how ORB
  (-3.1 %) was separated from MACE (+22.4 %) on h-BN.

Ripples live in :mod:`flexo2d.build` and are **not** re-exported here. They
are a stability diagnostic, a check on a machine-learned potential and the
flat energy reference a bending modulus needs -- not a route to a
coefficient, and for MoS2 and phosphorene not capable of being one. h-BN
retains 101 % of an imposed amplitude; phosphorene collapses monotonically to
2.0 % at the deepest; MoS2 is worse than either, at 8.4, 2.0, 12.3, 27.0 and
70.4 % across its series, so its relaxed configurations are not a series of
controlled amplitudes at all. `docs/structures.md` has the full reasoning in
one place; the harmonic pipeline that used to fit coefficients to them now
lives at https://github.com/triphysics/flexo2d-fem.

Layout
------
:mod:`~flexo2d.density` is the observable; :mod:`~flexo2d.vasp` reads VASP;
:mod:`~flexo2d.tube` rolls sheets into tubes;
:mod:`~flexo2d.lattice` works
out what someone else's unit cell is and which chiralities it admits;
:mod:`~flexo2d.build` makes ripples; :mod:`~flexo2d.mlip` relaxes geometry
with a machine-learned potential; :mod:`~flexo2d.plots` draws.

:mod:`flexo2d.plots` is the only module needing matplotlib and
:mod:`flexo2d.mlip` the only one needing ASE; ``import flexo2d`` pulls
neither. Import them by name.

Names not in ``__all__`` are still importable from their own module; what is
listed is what this package is *for*.
"""

# `supercell` only. The ripple constructors live in :mod:`flexo2d.build` and
# are deliberately **not** re-exported here -- see `_MOVED_TO_BUILD` below.
from .build import supercell
from .charges import (
    BornCharges,
    ChargeModel,
    FixedCharges,
    TabulatedCharges,
    atom_charges,
    charges_from_reference_set,
    fourier_smooth,
    neutralize,
)
from .clusters import (
    Cluster,
    ClusterScheme,
    ExplicitGroups,
    NeighbourShell,
    local_normals,
)
from .fields import FieldSet, build_fields
from .io import (
    read_extxyz_series,
    read_npz,
    read_poscar,
    read_poscar_series,
    series_from_layer_arrays,
    write_extxyz,
    write_npz,
    write_poscar,
    write_poscar_series,
)
from .density import (PotentialStep, RadialMoment,
                      potential_step, radial_moment)
from .vasp import (
    acoustic_sum_rule,
    read_chgcar,
    read_locpot,
    read_zval,
    born_charges_by_species,
    read_born_charges,
    read_dielectric_tensor,
    read_energy,
    read_piezoelectric_tensor,
    reached_required_accuracy,
)
from .lattice import (
    LatticeInfo,
    centring_translations,
    classify_lattice,
    gauss_reduce,
    lattice_report,
    prepare_sheet,
    primitive_sheet,
    read_sheet,
    reorient_sheet,
    standardize_sheet,
    transform_sheet,
)
from .species import ATOMIC_MASSES, REFERENCE_CHARGE_SETS, mass
from .structure import ConfigSeries, Structure
from .tube import (
    ChiralCell,
    TubeFlexoResult,
    TubeSeries,
    check_sheet_lattice,
    chiral_cell,
    planar_supercell,
    radial_polarization,
    roll,
    tube_candidates,
    tube_flexo,
    tube_series,
    tube_surface_area,
    write_tube_poscars,
)
from .units import per_area, to_si

__version__ = "0.1.0"

#: Ripple constructors that used to be re-exported here, and now are not.
#:
#: Nothing about them changed; where they *appear* did. A rippled sheet is a
#: stability diagnostic and a check on a machine-learned potential -- it is
#: not a route to a flexoelectric coefficient in this package, and for MoS2
#: and phosphorene it cannot be, because only 2 % of an imposed amplitude
#: survives relaxation. Meeting `flexo2d.isometric_ripple` beside
#: `flexo2d.radial_moment` in one namespace invited the opposite reading, and
#: the documentation had grown four separate disclaimers to push back on it.
#: Removing the name is a better fix than repeating the disclaimer.
#:
#: They are one import away, and :mod:`flexo2d.build`'s docstring says what
#: they are for.
_MOVED_TO_BUILD = ("isometric_ripple", "ripple_series", "arc_length",
                   "max_amplitude", "projected_length")


def __getattr__(name: str):
    """A pointer rather than a bare `AttributeError` for the moved names."""
    if name in _MOVED_TO_BUILD:
        raise AttributeError(
            f"flexo2d.{name} has moved to flexo2d.build.{name}.\n\n"
            f"    from flexo2d.build import {name}\n\n"
            f"Nothing about it changed. It is no longer re-exported at the "
            f"top level because a\nrippled sheet is a stability diagnostic "
            f"and an MLIP check in this package, not a\nroute to a "
            f"coefficient -- for MoS2 and phosphorene only 2 % of an "
            f"imposed amplitude\nsurvives relaxation. See "
            f"docs/structures.md.")
    raise AttributeError(f"module 'flexo2d' has no attribute {name!r}")

__all__ = [
    # -- The result ---------------------------------------------------------
    "RadialMoment", "radial_moment", "PotentialStep", "potential_step",

    # -- Reading VASP -------------------------------------------------------
    "read_chgcar", "read_locpot", "read_zval", "read_energy",
    "reached_required_accuracy", "read_born_charges",
    "born_charges_by_species", "acoustic_sum_rule",
    "read_dielectric_tensor", "read_piezoelectric_tensor",

    # -- Building the tubes -------------------------------------------------
    "roll", "chiral_cell", "ChiralCell", "tube_candidates", "tube_series",
    "TubeSeries", "write_tube_poscars", "tube_surface_area",
    "planar_supercell", "check_sheet_lattice",

    # -- Working out what someone else's cell is ----------------------------
    "read_sheet", "prepare_sheet", "standardize_sheet", "primitive_sheet",
    "reorient_sheet", "transform_sheet", "classify_lattice",
    "lattice_report", "LatticeInfo",

    # -- Structures and files -----------------------------------------------
    "Structure", "ConfigSeries", "read_poscar", "read_poscar_series",
    "write_poscar", "write_poscar_series", "read_npz", "write_npz",
    "read_extxyz_series", "write_extxyz", "supercell", "to_si", "per_area",

    # Ripple constructors are NOT here. They are in flexo2d.build, and
    # `_MOVED_TO_BUILD` above says why.

    # -- Geometry probe. NOT a coefficient; see the module docstring. -------
    "tube_flexo", "TubeFlexoResult", "radial_polarization",
    "BornCharges", "FixedCharges", "TabulatedCharges",
    "REFERENCE_CHARGE_SETS", "NeighbourShell",
]
