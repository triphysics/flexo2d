"""Polarization from a charge-density grid, with no charges assigned to atoms.

Every other route in this package has to decide how much charge belongs to
which atom -- a Bader partition, a formal charge, a Born tensor. That decision
is the largest uncertainty in the answer: for h-BN, moving from a Bader charge
of 1.1 e to the Born ``Z*_perp`` of 0.268 e changes the flexoelectric
coefficient by a factor of four, and no partition-based argument can settle
which is right. Worse, a point-charge model of any kind omits the *clamped-ion*
response entirely: the electron density redistributes under curvature even with
the ions held still. Graphene is the clean demonstration -- its Born charges
vanish by symmetry, so every point-charge model predicts exactly zero
flexoelectricity, and graphene's flexoelectric response is perfectly real.

This module takes the other road. Given the self-consistent density on its grid
and the valence charges of the ion cores, the answer is a moment of the total
charge density and there is nothing left to choose.

Which moment, though, is the whole question.

The observable: the potential step
----------------------------------
For a neutral cell with cylindrical symmetry, Poisson's equation integrates in
closed form, and the potential difference between the tube's axis and its
exterior is

    ``Delta_phi = (1 / 2 pi eps0 L) * integral rho(r) ln(r / r0) dV``

so that, writing ``p = eps0 * Delta_phi`` to put it in the same units as a 2D
polarization,

    ``p = (1 / 2 pi L) * integral rho(r) ln(r / r0) dV``   [e/nm]

This is the quantity :attr:`RadialMoment.polarization_log` returns, and
:attr:`RadialMoment.flexovoltage` reports it as ``phi = Delta_V * R`` in nV.m,
the units of Table I of Springolo, Royo & Stengel, *Direct and converse
flexoelectricity in two-dimensional materials*, PRL **127**, 216801 (2021).
``r0`` cancels for a neutral cell; it is chosen as the **geometric** mean of
the nuclear radii so that the ion term vanishes in closed form, leaving one
grid sum rather than a difference of two large numbers.

The trap: the first radial moment
---------------------------------
The obvious thing to write down instead is the first radial moment,

    ``P_r = (1 / 2 pi R L) * integral rho(r) (r - r0) dV``   [e/nm]

and it is wrong -- not inaccurate, but measuring something that is not a
polarization. The reason is geometric. For charge sitting a small offset
``(s_r, s_t)`` from a nucleus at radius ``R0``,

    ``r  = R0 + s_r + s_t**2 / 2 R0 + O(s**3 / R**2)``
    ``ln r = ln R0 + s_r / R0 + (s_t**2 - s_r**2) / 2 R0**2 + ...``

A **neutral, spherically symmetric** cloud averages ``s_r`` to zero but
``s_t**2`` to a positive number, so it contributes ``<s_t**2> / 2 R0`` to the
first moment -- linear in the curvature ``1/R0``, and therefore straight into
the flexoelectric coefficient at leading order. The ``ln`` form has the two
second-order terms cancel against each other instead, and a spherical cloud
contributes nothing.

Physically: a tube built of neutral spherical clouds has no field anywhere, by
Newton's theorem. The log moment says so. The first radial moment calls it
polarized. :func:`radial_moment` reports both, and
:attr:`RadialMoment.artifact_fraction` is how much of the first moment is this
artifact -- 94% for h-BN, 96% for MoS2, 99.8% for phosphorene.

This is not our finding. Springolo *et al.* identified it in 2021 by the same
null test (a layer of well-spaced rare-gas atoms, where "no response should
occur, as an arbitrary mechanical deformation consists in the trivial
displacement of non-interacting (and spherically symmetric) neutral atoms"),
called it "a mathematical artefact" of the coordinate transformation, and
traced the published first-moment coefficients to "the neglect of the metric
term". Their values are "almost two orders of magnitude smaller". The first
moment is kept here because it reproduces the published survey of Kumar,
Codony *et al.* (arXiv:2010.13899) to 3% across h-BN, MoS2 and phosphorene,
which is what establishes that the disagreement in the literature is the
definition and not the numerics -- and because a number you can reproduce is
easier to argue with than one you cannot.

Properties of the log moment worth knowing
------------------------------------------
* **The reference radius cancels**, because the cell is neutral. The default is
  chosen for conditioning, not physics, and changing it must move nothing.
* **The axis is fixed by symmetry.** Moving it by ``d`` changes the moment at
  first order by a term proportional to the in-plane dipole, which vanishes for
  a tube with three-fold or higher symmetry. :func:`radial_moment` reports that
  dipole so you can see that it does.
* **A flat sheet gives zero**, by the mirror symmetry of the flat monolayer, so
  the bent tube's moment *is* the induced one and needs no reference
  subtraction. This is not true of a Janus sheet, which has a spontaneous
  moment to subtract.
* **Convergence in R is slow.** Springolo *et al.* report that the direct
  nanotube route is still about 10% from the converged value at their largest
  tube (a 128-atom primitive cell), so a single radius is not a coefficient.
  Fit a series, and quote the fit.

The PAW caveat
--------------
The one systematic that does **not** show up in any of the checks
:class:`RadialMoment` reports is the PAW pseudo-density. Inside each sphere it
carries the right charge but not the right radial profile. For the *first*
moment this is severe: a spherical on-site error of second moment ``S``
survives as ``S / 3R``, proportional to ``1/R``, exactly the shape of the
signal, so it cannot be separated from the answer by the fit. For the **log**
moment the same spherical error cancels at leading order -- that is the
property the whole construction is built on -- so the log route is far less
exposed to it, though not formally free of it.

To remove it, re-run non-self-consistently with ``LAECHG = .TRUE.``
(``ICHARG = 11, NSW = 0``, no new SCF) and pass the all-electron density
instead::

    core = fx.read_chgcar("AECCAR0")[1]
    val  = fx.read_chgcar("AECCAR2")[1]
    m = fx.radial_moment(structure, core + val, ATOMIC_NUMBER)

with ``ATOMIC_NUMBER = {"B": 5, "N": 7}`` -- bare nuclei, since the core
electrons are now in the grid. :func:`radial_moment` does not care which
convention it is handed; its ``net_charge`` check is what catches a mismatched
pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import numpy as np

from .structure import Structure
from .tube import tube_surface_area
from .units import CONVERSIONS

__all__ = ["RadialMoment", "radial_moment", "PotentialStep",
           "potential_step"]

#: e/nm of log moment -> volts of potential step across the wall.
_VOLTS_PER_E_PER_NM = CONVERSIONS["potential_step"]


class _ElectronMoments(NamedTuple):
    """Both moments of one density grid, plus the diagnostics."""

    radial: float          # integral rho_e (r - r0_linear), e.nm
    log: float             # integral rho_e ln(r / r0_log), e
    dipole: np.ndarray     # in-plane dipole, e.nm
    electrons: float
    vacuum: float
    max_r: float
    profile: tuple[np.ndarray, np.ndarray] | None
    log_profile: tuple[np.ndarray, np.ndarray] | None


@dataclass
class RadialMoment:
    """What :func:`radial_moment` found.

    The attribute to use is :attr:`polarization_log` (or
    :attr:`flexovoltage`). :attr:`polarization` is the first radial moment,
    kept for comparison with the published surveys that use it; it is
    dominated by a geometric artifact and is **not** a polarization. See the
    module docstring.

    Attributes
    ----------
    polarization_log
        ``p = eps0 * Delta_phi`` in e/nm: the potential step across the wall,
        written as an areal polarization so it can be fitted against ``1/R``
        exactly like :func:`flexo2d.tube.radial_polarization`. **This is the
        observable.**
    log_moment
        ``integral rho ln(r / r0_log) dV`` in e, the dimensionless moment
        behind it.
    potential_step
        ``Delta_V`` in volts, the same thing as a potential difference between
        the tube's inside and outside. Directly comparable with a ``LVHAR``
        LOCPOT.
    flexovoltage
        ``phi = Delta_V * R`` in nV.m -- the units of Table I of Springolo,
        Royo & Stengel, PRL 127, 216801 (2021), for direct comparison with
        their values. For a response linear in curvature this is independent
        of ``R``, so its drift across a series is the convergence error.
    r0_log
        Reference radius the log moment is taken about, in nm: the
        valence-weighted *geometric* mean of the nuclear radii, which makes
        the ion term vanish identically.
    log_grid_error
        Change in `log_moment` when every second grid point is used instead,
        in e: an estimate of the discretization error.
    polarization
        Areal first radial moment ``P_r`` in e/nm. **Not a polarization** --
        this is the quantity of Kumar, Codony *et al.*, which a neutral
        spherical charge cloud contributes to at leading order in curvature.
        Reported because reproducing it is what pins the literature
        disagreement to the definition.
    moment
        The first radial moment of the total charge density, in e.nm.
    ion_moment, electron_moment
        Its two halves, both taken about `r0`, in e.nm. They are of opposite
        sign and similar size; their difference is the signal.
    radius, length, area
        The geometry the polarization was divided by, in nm and nm^2.
    r0
        The reference radius the *first* moment was taken about, in nm.
    net_charge
        ``sum(ZVAL) - electrons on the grid``, in e. Should be zero to many
        digits; anything else means the CHGCAR and the POTCAR disagree.
    in_plane_dipole
        The in-plane dipole of the same density, in e.nm. Symmetry forces it to
        zero, so its size is an honest error bar on the whole calculation --
        it absorbs grid discretization, the PAW pseudo-density and any error in
        the axis at once.
    grid_error
        Change in `moment` when every second grid point is used instead, in
        e.nm: an estimate of the discretization error.
    vacuum_charge
        Valence charge further from the axis than 90% of the half-box, in e.
        The first moment weights the far field by ``r``, so a tube that is
        leaking into its periodic image shows up here. The log moment weights
        it by ``ln r`` and is correspondingly less exposed.
    shape
        The grid shape.
    shell
        The valence-weighted *arithmetic* mean distance of the nuclei from the
        axis, in nm -- where the sheet "is", as far as the ions are concerned.
        This is the reference the first moment uses.
    profile
        ``(r_centres, electrons_per_bin)`` in nm and e, if `profile_bins` was
        asked for: the radial distribution of the valence electrons. Carries
        no information the moment does not, but the moment is one number and
        this is the shape behind it -- see :func:`flexo2d.plots.density_profile`.
    log_profile
        ``(r_centres, electron_log_moment_per_bin)``, if `profile_bins` was
        asked for. The log is taken per grid point before binning, so these
        bins sum to ``-log_moment`` exactly whatever the resolution -- which
        the electron counts in `profile` do not, since the log of a bin
        centre is not the bin's mean log.
    """

    polarization: float
    moment: float
    ion_moment: float
    electron_moment: float
    radius: float
    length: float
    area: float
    r0: float
    net_charge: float
    in_plane_dipole: np.ndarray
    grid_error: float
    vacuum_charge: float
    shape: tuple[int, int, int]
    shell: float = 0.0
    profile: tuple[np.ndarray, np.ndarray] | None = None
    log_profile: tuple[np.ndarray, np.ndarray] | None = None
    log_moment: float = 0.0
    r0_log: float = 0.0
    log_grid_error: float = 0.0

    @property
    def polarization_log(self) -> float:
        """``eps0 * Delta_phi`` in e/nm -- the observable."""
        return self.log_moment / (2.0 * np.pi * self.length)

    @property
    def potential_step(self) -> float:
        """Potential difference across the wall, in volts."""
        return self.polarization_log * _VOLTS_PER_E_PER_NM

    @property
    def flexovoltage(self) -> float:
        """``phi = Delta_V * R`` in nV.m, as Springolo et al. tabulate it."""
        return self.potential_step * self.radius

    @property
    def artifact_fraction(self) -> float:
        """How much of the first radial moment the log moment does *not* see.

        ``1 - |p_log / P_r|``. Near one means the first moment is almost
        entirely the geometric artifact described in the module docstring.
        """
        if not self.polarization:
            return float("nan")
        return 1.0 - abs(self.polarization_log / self.polarization)

    def report(self) -> str:
        d = float(np.linalg.norm(self.in_plane_dipole))
        rel = abs(self.log_grid_error) / max(abs(self.log_moment), 1e-30)
        return "\n".join([
            f"grid {self.shape[0]}x{self.shape[1]}x{self.shape[2]}, "
            f"R = {self.radius:.4f} nm, L = {self.length:.4f} nm",
            f"  log moment      {self.log_moment:+.6e} e   (about "
            f"r0 = {self.r0_log:.4f} nm, the geometric mean)",
            f"  p = eps0.dV     {self.polarization_log:+.6e} e/nm",
            f"  potential step  {self.potential_step:+.4f} V",
            f"  flexovoltage    {self.flexovoltage:+.4f} nV.m   "
            f"(phi = dV * R)",
            f"  checks: net charge {self.net_charge:+.2e} e, grid error "
            f"{rel:.2e} relative, in-plane dipole {d:.2e} e.nm",
            f"  --- the first radial moment, for comparison only: it is not a "
            f"polarization ---",
            f"  P_r             {self.polarization:+.6e} e/nm   "
            f"({100 * self.artifact_fraction:.1f}% of it is the geometric "
            f"artifact)",
        ])


def _electron_moments(grid: np.ndarray, cell: np.ndarray,
                      axis_xy: np.ndarray, r0: float, r0_log: float, *,
                      profile_bins: int = 0) -> _ElectronMoments:
    """Both radial moments and the in-plane dipole of a density grid.

    Taken about `axis_xy`, with the first moment referenced to `r0` and the
    log moment to `r0_log`. The histogram in `profile` is over the same
    weights the moments sum, so it integrates to the electron count. The
    density is collapsed along z first: the radial distance does not depend on
    z, so one sum over the axial index turns a three-dimensional problem into
    a two-dimensional one.
    """
    ngx, ngy, _ = grid.shape
    # Electrons per (x, y) column.
    column = grid.sum(axis=2) / grid.size

    fi = (np.arange(ngx) / ngx)[:, None] - 0.0
    fj = (np.arange(ngy) / ngy)[None, :] - 0.0
    basis = cell[:2, :2]
    axis_frac = axis_xy @ np.linalg.inv(basis)

    df_i = fi - axis_frac[0]
    df_j = fj - axis_frac[1]
    # Nearest periodic image of each grid point to the axis. The moment is
    # over one cell around *this* tube, not over the whole box.
    df_i = df_i - np.round(df_i)
    df_j = df_j - np.round(df_j)
    dx = df_i * basis[0, 0] + df_j * basis[1, 0]
    dy = df_i * basis[0, 1] + df_j * basis[1, 1]
    r = np.sqrt(dx ** 2 + dy ** 2)

    electrons = float(column.sum())
    radial = float(np.sum(column * (r - r0)))
    # ln diverges on the axis. Clamp at half the in-plane grid spacing, the
    # smallest distance the grid resolves at all; for a hollow tube the
    # density there is vacuum-level, so the clamped cells carry no weight.
    floor = 0.5 * min(float(np.linalg.norm(basis[0])) / ngx,
                      float(np.linalg.norm(basis[1])) / ngy)
    log = float(np.sum(column * np.log(np.maximum(r, floor) / r0_log)))
    dipole = np.array([float(np.sum(column * dx)), float(np.sum(column * dy))])

    half = 0.5 * min(np.linalg.norm(basis[0]), np.linalg.norm(basis[1]))
    vacuum = float(column[r > 0.9 * half].sum())

    profile = log_profile = None
    if profile_bins:
        edges = np.linspace(0.0, float(r.max()), int(profile_bins) + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        w, _ = np.histogram(r, bins=edges, weights=column)
        # The log is applied to each grid point *before* binning. Binning the
        # electron count first and taking the log of the bin centre afterwards
        # is biased by however the density varies inside a bin, which for a
        # sharply peaked atomic density is a 40% error at 240 bins -- more
        # than the signal. This way the bins sum to the moment exactly, at
        # any resolution.
        lw, _ = np.histogram(
            r, bins=edges,
            weights=column * np.log(np.maximum(r, floor) / r0_log))
        profile = (centres, w)
        log_profile = (centres, lw)
    return _ElectronMoments(radial, log, dipole, electrons, vacuum,
                            float(r.max()), profile, log_profile)


def radial_moment(structure: Structure, grid: np.ndarray,
                  zval: Mapping[str, float], *,
                  axis_xy: np.ndarray | None = None,
                  radius: float | None = None,
                  r0: float | None = None,
                  r0_log: float | None = None,
                  grid_check: bool = True,
                  profile_bins: int = 0) -> RadialMoment:
    """Radial moments of a tube's total charge density.

    Returns both the **log moment** -- the potential step across the wall,
    which is the observable -- and the first radial moment, which is not. See
    the module docstring for why.

    Parameters
    ----------
    structure
        The tube, as :func:`flexo2d.read_chgcar` returned it. Its axis must be
        **z** and its cell must have no xy-z mixing, which is what
        :func:`flexo2d.tube.roll` writes.
    grid
        The valence density, shape ``(ngx, ngy, ngz)``, as VASP wrote it:
        ``grid.sum() / grid.size`` is the electron count.
    zval
        ``{symbol: valence charge}`` from :func:`flexo2d.read_zval`. These must
        be the POTCARs the density was computed with.
    axis_xy
        Tube axis in the xy plane, in nm. Defaults to the ZVAL-weighted
        centroid of the nuclei, which for a tube is the axis by symmetry.
    radius
        Radius to divide the first moment by, and to multiply the potential
        step by for :attr:`RadialMoment.flexovoltage`, in nm. Defaults to the
        ZVAL-weighted mean distance of the nuclei from the axis. Pass
        ``chiral_cell(...).radius`` to match
        :func:`flexo2d.tube.radial_polarization` exactly; the two differ by a
        fraction of a percent after relaxation, and the choice must be the same
        across a series or it shows up as curvature in the ``1/R`` fit.
    r0
        Reference radius the *first* moment is taken about, in nm. The result
        does not depend on it for a neutral cell, so the default -- the
        arithmetic nuclear shell radius -- is chosen purely to keep the
        arithmetic well conditioned.
    r0_log
        Reference radius the *log* moment is taken about, in nm. Defaults to
        the valence-weighted **geometric** mean of the nuclear radii, which is
        what makes the ion term vanish identically. Also r0-independent for a
        neutral cell; changing it is a useful check and should move
        `log_moment` by nothing.
    grid_check
        Also evaluate both moments on every second grid point, to estimate the
        discretization error. Doubles the (small) cost of the reduction.
    profile_bins
        If non-zero, also return the radial distribution of the valence
        electrons in this many bins, for plotting. Does not affect any number
        the moments are computed from.

    Returns
    -------
    RadialMoment
    """
    cell = np.asarray(structure.cell, dtype=float)
    if max(abs(cell[0, 2]), abs(cell[1, 2]),
           abs(cell[2, 0]), abs(cell[2, 1])) > 1e-9 * abs(cell[2, 2]):
        raise ValueError(
            "the cell mixes the in-plane directions with z, so 'distance from "
            "the z axis' is not a function of the two in-plane indices alone. "
            "A tube from flexo2d.tube.roll has a block-diagonal cell."
        )
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 3:
        raise ValueError(f"grid must be 3D, got shape {grid.shape}")

    missing = sorted(set(structure.species) - set(zval))
    if missing:
        raise KeyError(
            f"no ZVAL for {missing}; the POTCAR gives {sorted(zval)}. Pass the "
            "POTCAR the density was computed with."
        )
    q = np.array([float(zval[s]) for s in structure.species])
    xy = structure.positions[:, :2]

    if axis_xy is None:
        axis_xy = (q @ xy) / q.sum()
    axis_xy = np.asarray(axis_xy, dtype=float)

    d = xy - axis_xy
    r_ion = np.linalg.norm(d, axis=1)
    if r_ion.min() < 1e-6:
        raise ValueError(
            "an ion sits on the axis, so this is not a hollow tube and a "
            "radial moment is not the right observable for it."
        )
    shell = float((q @ r_ion) / q.sum())
    # The geometric mean is to ln what the arithmetic mean is to the identity:
    # the reference that makes the ion term vanish in closed form.
    shell_log = float(np.exp((q @ np.log(r_ion)) / q.sum()))
    if r0 is None:
        r0 = shell
    r0 = float(r0)
    if r0_log is None:
        r0_log = shell_log
    r0_log = float(r0_log)

    ion_radial = float(np.sum(q * (r_ion - r0)))
    ion_log = float(np.sum(q * np.log(r_ion / r0_log)))
    ion_dipole = q @ d

    e = _electron_moments(grid, cell, axis_xy, r0, r0_log,
                          profile_bins=profile_bins)

    moment = ion_radial - e.radial
    log_moment = ion_log - e.log
    length = float(cell[2, 2])
    r_used = shell if radius is None else float(radius)
    area = tube_surface_area(r_used, length)

    err = log_err = 0.0
    if grid_check and min(grid.shape) >= 4:
        coarse = _electron_moments(grid[::2, ::2, ::2], cell, axis_xy,
                                   r0, r0_log)
        err = (ion_radial - coarse.radial) - moment
        log_err = (ion_log - coarse.log) - log_moment

    return RadialMoment(
        polarization=moment / area,
        moment=moment,
        ion_moment=ion_radial,
        electron_moment=-e.radial,
        radius=r_used,
        length=length,
        area=area,
        r0=r0,
        net_charge=float(q.sum() - e.electrons),
        in_plane_dipole=ion_dipole - e.dipole,
        grid_error=float(err),
        vacuum_charge=e.vacuum,
        shape=tuple(int(v) for v in grid.shape),
        shell=shell,
        profile=e.profile,
        log_profile=e.log_profile,
        log_moment=log_moment,
        r0_log=r0_log,
        log_grid_error=float(log_err),
    )


# ---------------------------------------------------------------------------
# Reading the answer back off VASP's own potential.
# ---------------------------------------------------------------------------

@dataclass
class PotentialStep:
    """What :func:`potential_step` measured from a LOCPOT.

    Attributes
    ----------
    step
        ``phi(outside) - phi(axis)`` in volts. Compare directly with
        :attr:`RadialMoment.potential_step`.
    flexovoltage
        ``step * wall_radius`` in nV.m, as Table I of Springolo, Royo &
        Stengel, PRL 127, 216801 (2021) tabulates it.
    inner, outer
        Mean of the raw LOCPOT over each plateau, in eV.
    inner_flatness, outer_flatness
        Standard deviation over each plateau, in volts. Both must be tiny:
        a cylindrically symmetric neutral shell encloses no net charge, so
        by Gauss's law the field -- and therefore the potential -- is
        *exactly* constant on both sides. Anything above a few mV means the
        window has caught the wall, or has run past the point where a full
        annulus still fits inside the cell.
    wall_radius
        Mean distance of the nuclei from the axis, in nm.
    r_max
        Largest radius at which a complete annulus fits in the cell (the
        Wigner-Seitz inscribed radius), in nm. The outer window stops here.
    profile
        ``(r, phi(r) - phi(axis))`` in nm and volts.
    """

    step: float
    inner: float
    outer: float
    inner_flatness: float
    outer_flatness: float
    wall_radius: float
    r_max: float
    profile: tuple[np.ndarray, np.ndarray]

    @property
    def flexovoltage(self) -> float:
        return self.step * self.wall_radius

    def report(self) -> str:
        return "\n".join([
            f"wall at R = {self.wall_radius:.4f} nm, full annulus out to "
            f"{self.r_max:.4f} nm",
            f"  potential step  {self.step:+.4f} V",
            f"  flexovoltage    {self.flexovoltage:+.4f} nV.m",
            f"  plateaus flat to {self.inner_flatness:.1e} V (inside) and "
            f"{self.outer_flatness:.1e} V (outside)",
        ])


def potential_step(structure: Structure, potential: np.ndarray, *,
                   axis_xy: np.ndarray | None = None,
                   zval: Mapping[str, float] | None = None,
                   wall_radius: float | None = None,
                   inner: tuple[float, float] = (0.15, 0.55),
                   outer: tuple[float, float] = (1.35, 1.0),
                   bins: int = 400) -> PotentialStep:
    """Measure the step across a tube wall from a VASP LOCPOT.

    The azimuthal and axial average of the potential is flat inside the
    hollow core and flat outside the wall, by Gauss's law, and the step
    between those two plateaus is what
    :attr:`RadialMoment.potential_step` predicts from the density alone.
    This reads it off the potential VASP wrote, so the two can be compared.

    Parameters
    ----------
    structure, potential
        As :func:`flexo2d.read_locpot` returned them. The potential must be
        from ``LVHAR = .TRUE.``; ``LVTOT`` adds exchange and correlation,
        which is not electrostatic and is not what Poisson's equation
        relates to a charge density.
    axis_xy
        Tube axis in the xy plane, in nm. Defaults to the centroid of the
        nuclei (valence-weighted if `zval` is given).
    zval
        Optional, only to weight the axis and wall radius the same way
        :func:`radial_moment` does. The step itself does not use it.
    wall_radius
        Mean radius of the wall, in nm. Defaults to the mean nuclear radius.
    inner, outer
        Plateau windows, as multiples of `wall_radius`. The defaults leave
        0.45 R clear on the inside and 0.35 R on the outside, because the
        potential needs roughly 0.2 nm to settle either side of the wall --
        stopping at the outermost nucleus is far too close and lands on the
        shoulder of the core spike. The outer window is additionally clipped
        at `r_max`.
    bins
        Radial bins for the average.

    Returns
    -------
    PotentialStep
    """
    cell = np.asarray(structure.cell, dtype=float)
    potential = np.asarray(potential, dtype=float)
    xy = structure.positions[:, :2]
    if zval is not None:
        w = np.array([float(zval[s]) for s in structure.species])
    else:
        w = np.ones(len(structure.species))
    if axis_xy is None:
        axis_xy = (w @ xy) / w.sum()
    axis_xy = np.asarray(axis_xy, dtype=float)
    r_ion = np.linalg.norm(xy - axis_xy, axis=1)
    rw = float((w @ r_ion) / w.sum()) if wall_radius is None \
        else float(wall_radius)

    a1, a2 = cell[0, :2], cell[1, :2]
    # A complete annulus only fits inside the Wigner-Seitz inscribed radius.
    # Past it the average samples cell corners and the periodic images of
    # the neighbouring tubes, and the "plateau" stops being one.
    r_max = 0.5 * float(min(np.linalg.norm(v)
                            for v in (a1, a2, a1 + a2, a1 - a2)))

    ng0, ng1 = potential.shape[0], potential.shape[1]
    f0 = (np.arange(ng0) / ng0)[:, None]
    f1 = (np.arange(ng1) / ng1)[None, :]
    basis = cell[:2, :2]
    af = axis_xy @ np.linalg.inv(basis)
    d0 = f0 - af[0]; d0 -= np.round(d0)
    d1 = f1 - af[1]; d1 -= np.round(d1)
    r = np.hypot(d0 * basis[0, 0] + d1 * basis[1, 0],
                 d0 * basis[0, 1] + d1 * basis[1, 1])

    edges = np.linspace(0.0, float(r.max()), int(bins) + 1)
    cent = 0.5 * (edges[:-1] + edges[1:])
    num, _ = np.histogram(r, bins=edges, weights=potential.mean(axis=2))
    cnt, _ = np.histogram(r, bins=edges)
    v = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)

    lo = (cent > inner[0] * rw) & (cent < inner[1] * rw)
    hi = (cent > outer[0] * rw) & (cent < min(outer[1] * r_max, r_max))
    if not lo.any() or not hi.any():
        raise ValueError(
            f"no plateau window: wall at {rw:.3f} nm, full annulus only out "
            f"to {r_max:.3f} nm. The cell has too little vacuum around the "
            "tube for an outside plateau to exist."
        )
    v_in = float(np.nanmean(v[lo]))
    v_out = float(np.nanmean(v[hi]))
    # VASP writes the potential ENERGY of an electron, so phi = -LOCPOT.
    return PotentialStep(
        step=-(v_out - v_in),
        inner=v_in,
        outer=v_out,
        inner_flatness=float(np.nanstd(v[lo])),
        outer_flatness=float(np.nanstd(v[hi])),
        wall_radius=rw,
        r_max=r_max,
        profile=(cent, -(v - v_in)),
    )
