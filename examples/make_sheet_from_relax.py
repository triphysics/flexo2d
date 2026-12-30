#!/usr/bin/env python3
"""Turn a converged primitive-cell relaxation into a canonical sheet POSCAR.

A sheet POSCAR is the input every tube in this package is rolled from, so an
error in it is an error in every number downstream and nothing later can
detect it. This script exists because that file was twice built by hand, and
because the two sheets built by hand *before* their relaxations existed --
h-BN at ``a = 2.504 A`` and MoS2 at ``3.1800 A`` with ``h = 3.1532 A`` -- are
the two whose clamped-ion flexovoltage misses the reference by +9.2 % while
the four sheets at their own equilibrium miss by at most 1.5 %.

What it does, and refuses to do:

1. **Checks the run.** The OUTCAR must report ionic convergence, and the
   residual in-plane stress must be no larger than the Pulay stress measured
   independently in that material's ``lattice/`` scan. A relaxation that
   stopped early produces a perfectly well-formed CONTCAR.
2. **Snaps only what is already symmetric.** In-plane fractional coordinates
   within ``--tol`` of a rational with denominator <= 6 are set to it
   exactly; everything else is left alone and reported. A coordinate that is
   *outside* the tolerance is never moved -- if the relaxation broke the
   symmetry, that is a result to look at, not noise to round away.
3. **Restores the vacuum without moving an atom.** ``ISIF = 4`` holds the
   volume, so a cell whose ``a`` grew comes back with ``c`` shrunk --
   19.79 A for MoS2, 19.67 A for h-BN. Rescaling ``c`` back to 20 A has to
   rescale the fractional ``z`` by the inverse ratio, or the sheet silently
   gets thicker. The Cartesian thickness is asserted unchanged afterwards.
4. **Symmetrizes z about the mirror plane, if there is one.** For a sheet
   with ``sigma_h`` the chalcogen heights are +-h/2 by symmetry. They come
   back equal to ~1e-16, and they are made exactly equal, after checking.

It writes nothing unless every gate passes, and ``--check`` writes nothing at
all -- it only reports whether the file on disk is what this would produce,
so a shipped sheet stays reproducible rather than historical.

    python examples/make_sheet_from_relax.py MoS2 hBN
    python examples/make_sheet_from_relax.py MoS2 hBN --check
"""

from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

#: Target vacuum spacing, matching every other sheet in examples/.
TARGET_C = 20.0

#: Largest denominator a fractional coordinate is snapped to. 1/2 and 1/3
#: cover every site in these sheets; 6 leaves room for 1/6 without admitting
#: the long rationals that would match almost any number.
MAX_DENOM = 6

#: Pulay stress measured in each material's own lattice/ scan, in kB. The
#: residual stress of a relaxation at the same ENCUT cannot be expected to
#: beat it, and requiring that it does would reject a correct run; requiring
#: nothing would accept one that stopped early. Sign ignored, 1.5x headroom.
PULAY_KB = {"MoS2": 0.05, "hBN": 0.47, "WSe2": 0.03, "SnS2": 0.01,
            "Graphene": 1.14, "Phosphorene": 0.01}

HEADERS = {
    "MoS2": "1H-MoS2 monolayer (PBE relaxed, ISIF=4 at ENCUT 700)",
    "hBN": "h-BN monolayer (PBE relaxed, ISIF=4 at ENCUT 700)",
    "WSe2": "1H-WSe2 monolayer (PBE relaxed, ISIF=4 at ENCUT 700)",
    "SnS2": "1T-SnS2 monolayer (PBE relaxed, ISIF=4 at ENCUT 700)",
}


def _read_poscar_raw(path: str):
    """(comment, scale, cell 3x3, species, counts, frac coords) from a POSCAR.

    Deliberately not `flexo2d.read_poscar`: that returns Cartesian nm and a
    `Structure`, and what has to be edited here is the *fractional* text and
    the cell separately. Round-tripping through Cartesian and back would
    reintroduce exactly the 1e-16 noise this script removes.
    """
    lines = open(path).read().splitlines()
    comment = lines[0]
    scale = float(lines[1].split()[0])
    cell = np.array([[float(v) for v in lines[2 + i].split()[:3]]
                     for i in range(3)]) * scale
    species = lines[5].split()
    counts = [int(v) for v in lines[6].split()]
    mode = lines[7].strip().lower()
    if not mode.startswith(("d", "c", "k")):
        raise ValueError(f"{path}: line 8 is {lines[7]!r}, expected "
                         f"Direct/Cartesian (Selective dynamics is not "
                         f"handled; a sheet has no fixed atoms)")
    if not mode.startswith("d"):
        raise ValueError(f"{path}: Cartesian coordinates; this script edits "
                         f"fractional ones")
    n = sum(counts)
    frac = np.array([[float(v) for v in lines[8 + i].split()[:3]]
                     for i in range(n)])
    return comment, cell, species, counts, frac


def _snap(frac: np.ndarray, tol: float):
    """Snap in-plane coordinates to small rationals. Returns (new, moved)."""
    out = frac.copy()
    moved = []
    for i in range(frac.shape[0]):
        for j in (0, 1):
            v = float(frac[i, j])
            best = Fraction(v).limit_denominator(MAX_DENOM)
            if abs(float(best) - v) <= tol and float(best) != v:
                out[i, j] = float(best)
                moved.append((i, "xy"[j], v, best, abs(float(best) - v)))
    return out, moved


def _mirror_symmetric(frac_z: np.ndarray, cart_c: float, tol_A: float):
    """Make z exactly symmetric about the mid-plane, or say why it is not.

    Returns (new_frac_z, note). The check is in Angstrom, not fractions,
    because the tolerance that matters is a distance.
    """
    z = frac_z - 0.5
    # A set is symmetric about 0 when its ascending sort equals the negated
    # sort read backwards. Comparing against `-np.sort(-z)` instead -- which
    # is just the descending sort -- makes a perfectly symmetric trilayer
    # look h apart, and MoS2 reported 3.12 A out when it was exact.
    paired = np.sort(z)
    flipped = -np.sort(z)[::-1]
    worst = float(np.abs(paired - flipped).max()) * cart_c
    if worst > tol_A:
        return frac_z, (f"z is NOT mirror-symmetric about the mid-plane "
                        f"(worst pair differs by {1000 * worst:.3f} mA); "
                        f"left exactly as relaxed")
    # Average each atom with its partner across the plane.
    order = np.argsort(z)
    sym = np.empty_like(z)
    for a, b in zip(order, order[::-1]):
        sym[a] = 0.5 * (z[a] - z[b])
    return sym + 0.5, (f"z symmetrized about the mid-plane "
                       f"(was off by {1000 * worst:.2e} mA)")


def build(mat: str, tol: float, verbose: bool = True) -> str:
    """The canonical sheet POSCAR text for `mat`, or raise with the reason."""
    rel = os.path.join(HERE, mat, "dft", "relax")
    contcar = os.path.join(rel, "CONTCAR")
    outcar = os.path.join(rel, "OUTCAR")
    for p in (contcar, outcar):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{os.path.relpath(p, HERE)} is missing")

    text = open(outcar, errors="ignore").read()
    if "reached required accuracy" not in text:
        raise ValueError(
            f"{mat}: the relaxation in {os.path.relpath(rel, HERE)}/ never "
            f"reported ionic convergence. Its CONTCAR is a geometry it was "
            f"still moving through, not a minimum.")
    stress = None
    for line in text.splitlines():
        if "in kB" in line:
            vals = [float(v) for v in line.split()[2:8]]
            if len(vals) == 6:
                stress = np.array(vals)
    if stress is None:
        raise ValueError(f"{mat}: the OUTCAR prints no stress, so the cell "
                         f"cannot be confirmed relaxed (needs ISIF >= 1)")
    inplane = float(np.abs(stress[:2]).max())
    limit = 1.5 * PULAY_KB.get(mat, 0.1)
    if inplane > limit:
        raise ValueError(
            f"{mat}: residual in-plane stress {inplane:.3f} kB exceeds "
            f"{limit:.3f} kB (1.5x the {PULAY_KB.get(mat)} kB Pulay stress "
            f"measured in its lattice/ scan). The cell is not at its "
            f"equilibrium, which is the one thing this sheet is for.")

    comment, cell, species, counts, frac = _read_poscar_raw(contcar)
    notes = [f"relaxed cell a = {np.linalg.norm(cell[0]):.5f} A, residual "
             f"in-plane stress {inplane:.3f} kB (Pulay "
             f"{PULAY_KB.get(mat)} kB)"]

    frac, moved = _snap(frac, tol)
    if moved:
        notes.append(f"{len(moved)} in-plane coordinate(s) snapped to exact "
                     f"rationals, worst by "
                     f"{max(m[4] for m in moved):.2e} (fractional)")
    kept = [(i, ax, v) for i in range(frac.shape[0]) for ax, v in
            (("x", float(frac[i, 0])), ("y", float(frac[i, 1])))
            if abs(float(Fraction(v).limit_denominator(MAX_DENOM)) - v) > tol]
    if kept:
        notes.append(f"{len(kept)} in-plane coordinate(s) left as relaxed "
                     f"(not near a small rational)")

    c_old = float(np.linalg.norm(cell[2]))
    thick_before = float((frac[:, 2].max() - frac[:, 2].min()) * c_old)
    frac[:, 2] = 0.5 + (frac[:, 2] - 0.5) * (c_old / TARGET_C)
    cell = cell.copy()
    cell[2] = cell[2] / c_old * TARGET_C
    thick_after = float((frac[:, 2].max() - frac[:, 2].min()) * TARGET_C)
    assert abs(thick_after - thick_before) < 1e-9, (
        f"{mat}: restoring c from {c_old:.4f} to {TARGET_C} A changed the "
        f"thickness from {thick_before:.6f} to {thick_after:.6f} A")
    notes.append(f"c restored {c_old:.4f} -> {TARGET_C:.1f} A, thickness "
                 f"{thick_before:.5f} A preserved")

    frac[:, 2], znote = _mirror_symmetric(frac[:, 2], TARGET_C, tol * TARGET_C)
    notes.append(znote)

    head = HEADERS.get(mat, f"{mat} monolayer (PBE relaxed)")
    a = np.linalg.norm(cell[0])
    out = [f"{head}, a = {a:.4f} A, vacuum = {TARGET_C:.1f} A", "1.0"]
    for row in cell:
        out.append("".join(f"{v:22.16f}" for v in row))
    out.append("  ".join(species))
    out.append("  ".join(str(c) for c in counts))
    out.append("Direct")
    for row in frac:
        out.append("".join(f"{v:22.16f}" for v in row))
    if verbose:
        for n in notes:
            print(f"      {n}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("materials", nargs="+",
                    help="material directory names under examples/")
    ap.add_argument("--out", default="POSCAR",
                    help="filename written inside examples/<Material>/ "
                         "(default POSCAR, which IS the sheet every set is "
                         "rolled from). Overwriting it needs --force, "
                         "because the sets on disk were rolled from the "
                         "current one and a silent change would leave every "
                         "finished run describing a sheet that no longer "
                         "exists.")
    ap.add_argument("--force", action="store_true",
                    help="allow an existing sheet to be overwritten. After "
                         "this, regenerate the sets (generate_ci_sets.py) "
                         "and expect --check to flag every finished run "
                         "whose inputs no longer match.")
    ap.add_argument("--check", action="store_true",
                    help="compare with what is on disk and write nothing")
    ap.add_argument("--tol", type=float, default=1e-5,
                    help="how close a coordinate must be to a small rational "
                         "before it is snapped (default 1e-5, fractional). "
                         "The relaxations land within 1e-14.")
    args = ap.parse_args()

    bad = 0
    for mat in args.materials:
        print(f"-- {mat}")
        try:
            text = build(mat, args.tol)
        except Exception as exc:
            print(f"   REFUSED: {exc}")
            bad += 1
            continue
        path = os.path.join(HERE, mat, args.out)
        rp = os.path.relpath(path, HERE)
        if args.check:
            if not os.path.exists(path):
                print(f"   {rp} does not exist")
                bad += 1
            elif open(path).read() != text:
                print(f"   {rp} DIFFERS from what this script builds")
                bad += 1
            else:
                print(f"   {rp} matches")
            continue
        if os.path.exists(path) and open(path).read() == text:
            print(f"   {rp} already current")
            continue
        if os.path.exists(path) and not args.force:
            print(f"   REFUSED: {rp} exists and differs. Every set under "
                  f"{mat}/dft/ was rolled from it,\n"
                  f"      so replacing it invalidates those inputs. "
                  f"Re-run with --force if that is\n"
                  f"      what you mean, then regenerate and expect "
                  f"generate_ci_sets.py --check to say so.")
            bad += 1
            continue
        with open(path, "w") as fh:
            fh.write(text)
        print(f"   wrote {rp}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
