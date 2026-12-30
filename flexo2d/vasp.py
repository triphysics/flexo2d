"""Readers for what VASP writes.

Everything here parses text VASP produced; nothing here does physics. The point
is that the quantities a flexoelectric calculation needs from a DFT run --
Born effective charges above all -- should be read by the library and not by a
hand-rolled ``grep`` in an example script.

What a ``LEPSILON = .TRUE.`` run gives, and what it is good for:

* :func:`read_born_charges` -- the Born effective charge tensors. These are the
  charges that actually determine polarization: ``dP_i = (1/V) sum_a Z*_a,ij
  u_a,j``. A Bader or Hirshfeld charge is a partition of the ground-state
  density and has no such property. Use these with
  :class:`flexo2d.charges.BornCharges`.
* :func:`read_dielectric_tensor` -- for a monolayer in a box this is **diluted
  by the vacuum** and is not the dielectric constant of the material. It is
  still useful as a convergence check between runs with the same box.
* :func:`read_chgcar` with :func:`read_zval` -- the self-consistent charge
  density on its grid, and the valence charge of each pseudopotential. Together
  these give a polarization that needs no charges assigned to atoms at all;
  see :mod:`flexo2d.density`.
* :func:`read_piezoelectric_tensor` -- the *clamped-ion* (purely electronic)
  piezoelectric response. The ionic part needs the internal-strain tensor,
  which this kind of run does not produce, so this is not the total ``e_11``
  and must not be compared with experiment on its own. For a sheet, divide by
  the in-plane cell area to get a 2D coefficient in e/nm; the ``C/m^2`` block
  VASP also prints divides by the whole box volume and is meaningless here.

A warning on the sign convention: VASP prints ``Z*[i][j]`` with ``i`` the
polarization direction and ``j`` the displacement direction. The tensor is
symmetric for every structure in this package, and :func:`read_born_charges`
symmetrizes by default, so the convention does not bite -- but it would for a
low-symmetry crystal.
"""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:                       # avoids a cycle: io imports nothing here
    from .structure import Structure

__all__ = [
    "read_chgcar",
    "read_zval",
    "read_born_charges",
    "born_charges_by_species",
    "acoustic_sum_rule",
    "read_dielectric_tensor",
    "read_piezoelectric_tensor",
    "read_energy",
    "reached_required_accuracy",
]

_BORN_HEADER = re.compile(r"BORN EFFECTIVE CHARGES")
_ION = re.compile(r"^\s*ion\s+(\d+)\s*$")
_ROW = re.compile(r"^\s*([123])\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _text(path: str) -> str:
    with open(path, errors="ignore") as fh:
        return fh.read()


def read_born_charges(path: str, *, symmetrize: bool = True,
                      enforce_sum_rule: bool = True,
                      sum_rule_tol: float = 0.05) -> np.ndarray:
    """Born effective charge tensors from an OUTCAR, shape ``(n_atoms, 3, 3)``, in e.

    Parameters
    ----------
    path
        Path to the OUTCAR of a ``LEPSILON = .TRUE.`` (or ``LCALCEPS``) run.
    symmetrize
        Replace each tensor by ``(Z + Z.T) / 2``. For every structure in this
        package the tensor is symmetric by point-group symmetry, so this only
        removes numerical noise; it also makes the result independent of
        whether VASP's row index is the field or the displacement direction.
    enforce_sum_rule
        Apply :func:`acoustic_sum_rule`. A translation of the whole crystal
        cannot polarize it, so ``sum_a Z*_a`` must vanish; a converged run
        misses it by a few times 1e-3 e and the residual is pure error. Leaving
        it in makes the dipole of a cluster depend on where its origin is put.
    sum_rule_tol
        Warn if the violation, per atom and per component, exceeds this before
        correction. A value much above 0.01 e usually means too few k-points,
        too small an ``ENCUT``, or an unconverged SCF.

    Returns
    -------
    numpy.ndarray
        ``(n_atoms, 3, 3)`` in the Cartesian frame of the cell, in units of e.
        Atom order is the OUTCAR's, which is the POSCAR's.

    Raises
    ------
    ValueError
        If the file contains no Born-charge block. The usual cause is that the
        run did not set ``LEPSILON = .TRUE.``.
    """
    lines = _text(path).splitlines()
    starts = [i for i, ln in enumerate(lines) if _BORN_HEADER.search(ln)]
    if not starts:
        raise ValueError(
            f"{path}: no 'BORN EFFECTIVE CHARGES' block. The run needs "
            "LEPSILON = .TRUE. (or LCALCEPS = .TRUE.) in the INCAR."
        )

    # The last block is the converged one.
    tensors: list[np.ndarray] = []
    current: list[list[float]] | None = None
    for ln in lines[starts[-1] + 1:]:
        if _ION.match(ln):
            if current is not None:
                tensors.append(np.array(current, dtype=float))
            current = []
            continue
        m = _ROW.match(ln)
        if m is not None and current is not None:
            current.append([float(m.group(2)), float(m.group(3)),
                            float(m.group(4))])
            continue
        if current is not None and len(current) == 3 and not ln.strip():
            # A blank line after a complete ion ends the block.
            tensors.append(np.array(current, dtype=float))
            current = None
            break
    if current is not None and len(current) == 3:
        tensors.append(np.array(current, dtype=float))

    if not tensors:
        raise ValueError(f"{path}: found the Born-charge header but no ion rows")
    z = np.stack(tensors)
    if z.shape[1:] != (3, 3):
        raise ValueError(f"{path}: parsed Born tensors of shape {z.shape[1:]}")

    if symmetrize:
        z = 0.5 * (z + np.transpose(z, (0, 2, 1)))
    if enforce_sum_rule:
        z = acoustic_sum_rule(z, tol=sum_rule_tol, source=path)
    return z


def acoustic_sum_rule(z: np.ndarray, *, tol: float = 0.05,
                      source: str = "") -> np.ndarray:
    """Make ``sum_a Z*_a`` vanish by subtracting its mean from every atom.

    Translating the whole crystal cannot change its polarization, so the Born
    charges of a cell must sum to zero. DFT misses this by a small amount. The
    residual is not harmless: an origin shift ``r -> r + c`` changes a cluster
    dipole by ``(sum_a Z*_a) . c``, so an uncorrected set makes the answer
    depend on where the cell origin sits.
    """
    z = np.asarray(z, dtype=float)
    violation = z.sum(axis=0) / len(z)
    worst = float(np.abs(violation).max())
    if worst > tol:
        where = f"{source}: " if source else ""
        warnings.warn(
            f"{where}the Born charges violate the acoustic sum rule by "
            f"{worst:.3f} e per atom, which is large. Check k-points, ENCUT "
            "and the SCF convergence of the LEPSILON run before using them.",
            RuntimeWarning,
            stacklevel=3,
        )
    return z - violation[None, :, :]


def born_charges_by_species(path: str, species: Sequence[str], *,
                            equivalence_tol: float = 0.1, **kwargs
                            ) -> dict[str, np.ndarray]:
    """One averaged Born tensor per element, ready for :class:`~flexo2d.charges.BornCharges`.

    Parameters
    ----------
    path
        OUTCAR of the ``LEPSILON`` run.
    species
        Element symbol of every atom, in the run's order -- i.e.
        ``read_poscar(".../POSCAR").species``.
    equivalence_tol
        Largest spread among the atoms of one element, as a fraction of their
        own magnitude, before the average is refused. See Notes.
    **kwargs
        Passed to :func:`read_born_charges`.

    Raises
    ------
    ValueError
        If the atoms of an element are not equivalent enough for their mean to
        stand for them. This is not a formality. In monolayer phosphorene the
        four phosphorus atoms carry tensors that are equal and opposite in
        pairs, so the mean is **exactly zero** -- and a zero tensor passes
        every check :class:`flexo2d.charges.BornCharges` makes and reports a
        flexoelectric coefficient of zero. Without this guard that silent zero
        is the answer you get.

    Notes
    -----
    Averaging over the atoms of an element is only meaningful when they are
    symmetry-equivalent. That holds in the primitive cell of h-BN or MoS2,
    where one element means one Wyckoff site. It fails whenever an element
    occupies several inequivalent sites, which for a monatomic crystal is
    always. It also fails in a rippled supercell, where each atom sits at a
    different curvature -- which is the whole reason the charges are read from
    the small flat cell and transported.
    """
    z = read_born_charges(path, **kwargs)
    if len(z) != len(species):
        raise ValueError(
            f"{path}: {len(z)} Born tensors but {len(species)} species given. "
            "Pass the species of the cell the LEPSILON run itself used."
        )
    out: dict[str, np.ndarray] = {}
    for s in dict.fromkeys(species):
        sel = [i for i, t in enumerate(species) if t == s]
        block = z[sel]
        mean = block.mean(axis=0)
        if len(sel) > 1:
            spread = float(np.sqrt(((block - mean) ** 2).sum(axis=(1, 2)).mean()))
            size = float(np.sqrt((block ** 2).sum(axis=(1, 2)).mean()))
            if spread > equivalence_tol * max(size, 1e-12):
                raise ValueError(
                    f"{path}: the {len(sel)} {s!r} atoms carry Born tensors "
                    f"that differ by {100 * spread / max(size, 1e-12):.0f}% of "
                    f"their own size, so they are not symmetry-equivalent and "
                    f"their mean (largest element {np.abs(mean).max():.4f} e) "
                    f"does not stand for them.\n"
                    f"Phosphorene is the case to beware: its four P tensors "
                    f"cancel in pairs, the mean is zero, a zero tensor passes "
                    f"every later check, and the reported coefficient is "
                    f"silently zero.\n"
                    f"Use read_born_charges() for the per-atom tensors, or -- "
                    f"with no charges assigned at all -- "
                    f"flexo2d.density.radial_moment."
                )
        out[s] = mean
    return out


def _tensor_block(path: str, header: str, n_rows: int = 3) -> np.ndarray:
    lines = _text(path).splitlines()
    starts = [i for i, ln in enumerate(lines) if header in ln]
    if not starts:
        raise ValueError(f"{path}: no block headed {header!r}")
    rows: list[list[float]] = []
    for ln in lines[starts[-1] + 1:]:
        parts = ln.split()
        if len(parts) >= n_rows and all(_is_float(p) for p in parts[-n_rows:]):
            rows.append([float(p) for p in parts[-n_rows:]])
            if len(rows) == n_rows:
                break
        elif rows:
            break
    if len(rows) != n_rows:
        raise ValueError(f"{path}: block {header!r} did not yield {n_rows} rows")
    return np.array(rows, dtype=float)


def _is_float(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def read_dielectric_tensor(path: str) -> np.ndarray:
    """Macroscopic static dielectric tensor (electronic, with local fields), ``(3, 3)``.

    For a monolayer in a vacuum box this is the tensor of the *box*, not of the
    material: raising the vacuum drives it towards 1. Treat it as a
    reproducibility check between runs that share a box, never as a material
    constant.
    """
    return _tensor_block(path, "MACROSCOPIC STATIC DIELECTRIC TENSOR")


def read_piezoelectric_tensor(path: str) -> np.ndarray:
    """Clamped-ion piezoelectric tensor in e.Angstrom, ``(3, 6)``.

    Rows are the polarization direction ``x, y, z``; columns are the strain
    components in VASP's order ``XX, YY, ZZ, XY, YZ, ZX``. This is the
    electronic response at frozen ions. The ionic part, which for h-BN is large
    and of the opposite sign, needs the internal-strain tensor from an
    ``IBRION = 6`` run; do not quote this as the total.
    """
    lines = _text(path).splitlines()
    starts = [i for i, ln in enumerate(lines)
              if "PIEZOELECTRIC TENSOR" in ln and "e  Angst" in ln
              and "IONIC" not in ln]
    if not starts:
        raise ValueError(f"{path}: no clamped-ion piezoelectric tensor block")
    rows = []
    for ln in lines[starts[-1] + 1:]:
        parts = ln.split()
        if len(parts) == 7 and parts[0] in ("x", "y", "z"):
            rows.append([float(p) for p in parts[1:]])
        if len(rows) == 3:
            break
    if len(rows) != 3:
        raise ValueError(f"{path}: piezoelectric block did not yield 3 rows")
    return np.array(rows, dtype=float)


def read_energy(path: str) -> float | None:
    """Last ``energy(sigma->0)`` in an OUTCAR, in eV, or ``None`` if absent.

    The **last** one, so an ionic relaxation gives the relaxed energy
    rather than the first step. ``None`` means the string never appeared,
    which is what an OUTCAR from a run that died before finishing its
    first electronic loop looks like -- so a ``None`` is a crashed run,
    not a missing feature.

    This is the smearing-extrapolated energy, not the free energy ``F``
    and not ``E0`` as VASP labels the other columns. For an insulator at
    ``SIGMA = 0.05`` the three agree to well under a meV; for a metal they
    do not, and this is the one to compare across structures.
    """
    e = None
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "energy(sigma->0)" in line:
                e = float(line.split()[-1])
    return e


def reached_required_accuracy(path: str) -> bool:
    """Whether the OUTCAR reports the ionic relaxation converged.

    A single-point run never prints this, so ``False`` does not by itself mean
    the run is bad -- only that VASP did not say it converged a relaxation.
    """
    return "reached required accuracy" in _text(path)


# ---------------------------------------------------------- the charge density
def read_zval(path: str) -> dict[str, float]:
    """Valence charge of each species in a POTCAR, as ``{symbol: ZVAL}``.

    These are the charges of the ion cores that the CHGCAR's valence density
    is to be balanced against: a VASP cell is neutral only when
    ``sum(ZVAL) == sum(valence density)``, so mixing a CHGCAR with the wrong
    POTCAR shows up immediately as a non-zero net charge.
    """
    names: list[str] = []
    zvals: list[float] = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            if line.startswith("   VRHFIN"):
                # "   VRHFIN =B: s2p1"
                names.append(line.split("=", 1)[1].split(":")[0].strip())
            elif "ZVAL" in line and "mass and valenz" in line:
                zvals.append(float(line.split("ZVAL")[1].split("=")[1].split()[0]))
    if not zvals:
        raise ValueError(f"{path}: no ZVAL lines; is this a POTCAR?")
    if len(names) != len(zvals):
        raise ValueError(
            f"{path}: {len(names)} species blocks but {len(zvals)} ZVAL lines"
        )
    return dict(zip(names, zvals))


def _read_grid_file(path: str, pbc: tuple[bool, bool, bool] | None
                    ) -> tuple[Structure, np.ndarray]:
    """Parse any VASP volumetric file: POSCAR header, then one grid.

    CHGCAR, CHG, LOCPOT, AECCAR* and ELFCAR all share this layout. What the
    numbers *mean* differs -- a CHGCAR holds ``rho * V_cell``, a LOCPOT holds
    a potential in eV -- so the public wrappers document that and this does
    the parsing only. Anything after the first grid (a CHGCAR's augmentation
    occupancies, a second spin block) is ignored.
    """
    from .io import structure_from_poscar_lines

    with open(path, errors="ignore") as fh:
        text = fh.read()

    def line_at(pos: int) -> tuple[str, int]:
        end = text.find("\n", pos)
        if end < 0:
            return text[pos:], len(text)
        return text[pos:end], end + 1

    header: list[str] = []
    pos = 0
    for _ in range(7):                       # comment, scale, 3 x cell, names, counts
        ln, pos = line_at(pos)
        header.append(ln)
    try:
        n_atoms = sum(int(v) for v in header[6].split())
    except ValueError as exc:
        raise ValueError(
            f"{path}: line 7 is not a list of atom counts ({header[6]!r}); "
            "a CHGCAR must start with a VASP-5 style POSCAR header"
        ) from exc
    ln, pos = line_at(pos)
    header.append(ln)
    if ln.strip()[:1].upper() == "S":        # selective dynamics
        ln, pos = line_at(pos)
        header.append(ln)
    for _ in range(n_atoms):
        ln, pos = line_at(pos)
        header.append(ln)
    structure = structure_from_poscar_lines(header, path, pbc)

    # Then blank line(s), then the grid dimensions.
    dims = None
    while pos < len(text):
        ln, pos = line_at(pos)
        tok = ln.split()
        if len(tok) == 3 and all(t.isdigit() for t in tok):
            dims = tuple(int(t) for t in tok)
            break
        if tok:
            raise ValueError(
                f"{path}: expected the grid dimensions after the coordinates, "
                f"found {ln!r}"
            )
    if dims is None:
        raise ValueError(f"{path}: no grid dimensions found")

    n = dims[0] * dims[1] * dims[2]
    # Parse without `count`: np.fromstring given a count it cannot satisfy
    # returns *uninitialised memory* for the shortfall rather than a shorter
    # array, so a truncated file would come back as plausible-looking garbage.
    # Reading to the end and checking the length afterwards is the only way to
    # notice.
    #
    # This used to lean on np.fromstring stopping at the first non-numeric
    # token -- the "augmentation occupancies" block -- and silence the
    # DeprecationWarning it emitted. numpy 2.0 made that a hard error
    # ("string or file could not be read to its end due to unmatched data"),
    # so on numpy >= 2 no CHGCAR could be read at all. Cut the numeric block
    # first and hand over only that: one regex scan, and the size check below
    # still catches a truncated file.
    tail = text[pos:]
    stop = re.search(r"[^\s0-9eE+\-.]", tail)
    grid = np.fromstring(tail if stop is None else tail[:stop.start()],
                         dtype=float, sep=" ")
    if grid.size < n:
        raise ValueError(
            f"{path}: grid is {dims} = {n} values but only {grid.size} could "
            "be read; the file is truncated"
        )
    grid = grid[:n]
    # x fastest, then y, then z.
    return structure, grid.reshape(dims, order="F")


def read_chgcar(path: str, *, pbc: tuple[bool, bool, bool] | None = None
                ) -> tuple[Structure, np.ndarray]:
    """A CHGCAR: its structure, and the valence density on its grid.

    Parameters
    ----------
    path
        CHGCAR (or CHG, which is the same format on a coarser grid and is not
        accurate enough for a first moment).
    pbc
        Passed to the structure, with the same trap and the same default as
        :func:`flexo2d.read_poscar` -- pass ``(False, False, True)`` for a tube.

    Returns
    -------
    (Structure, ndarray)
        The structure in nm, and the grid with shape ``(ngx, ngy, ngz)``.

    Notes
    -----
    VASP writes ``rho * V_cell``, with x running fastest. The array is returned
    exactly as written, which makes it unit-free and convenient: the number of
    valence electrons is ``grid.sum() / grid.size``, and the electron count in
    one voxel is ``grid[i, j, k] / grid.size``. Nothing here needs the cell
    volume, so there is no Angstrom-to-nm trap in the density itself.

    Only the first spin block is read. For ``ISPIN = 2`` that is the total
    density, which is what a polarization wants; the magnetization block that
    follows it is ignored.

    The density is the **pseudo** valence density. Inside each PAW sphere it
    differs from the true density by a one-centre term that carries the right
    charge but not the right shape. That term is spherical about its own
    nucleus, so it contributes nothing to a dipole taken about that nucleus --
    but a *radial* moment about a tube axis is curved on the scale of the
    sphere, so a little of it survives. Set ``LAECHG = .TRUE.`` on a
    non-self-consistent restart (``ICHARG = 11, NSW = 0``) and use AECCAR0 +
    AECCAR2 if that term needs to go.
    """
    return _read_grid_file(path, pbc)


def read_locpot(path: str, *, pbc: tuple[bool, bool, bool] | None = None
                ) -> tuple[Structure, np.ndarray]:
    """A LOCPOT: its structure, and the local potential on its grid, in eV.

    Parameters
    ----------
    path
        LOCPOT, from a run with ``LVHAR = .TRUE.`` (ionic + Hartree, the
        electrostatic potential) or ``LVTOT = .TRUE.`` (that plus exchange
        and correlation). **Use LVHAR.** Only the electrostatic part is what
        Poisson's equation relates to a charge density, and only it is
        comparable with :attr:`flexo2d.RadialMoment.potential_step`. This
        function cannot tell the two apart -- the layout is identical -- so
        check the INCAR.
    pbc
        As :func:`read_chgcar`; pass ``(False, False, True)`` for a tube.

    Returns
    -------
    (Structure, ndarray)
        The structure in nm, and the grid with shape ``(ngx, ngy, ngz)``.

    Notes
    -----
    Unlike a CHGCAR, the values are **not** scaled by the cell volume: each
    one is the local potential at that grid point, in eV.

    The sign is VASP's: the potential *energy of an electron*, so it is
    ``-phi`` with ``phi`` the electrostatic potential in volts. Somewhere
    electrons have accumulated, ``phi`` is higher and the LOCPOT value is
    therefore *lower*. Do not forget it when differencing two regions.

    The absolute zero is VASP's own -- the ``G = 0`` term is dropped -- so
    only differences within one file mean anything. That is all a potential
    step needs.
    """
    return _read_grid_file(path, pbc)
