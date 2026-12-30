#!/usr/bin/env python3
"""Nanotubes from any 2D sheet: generate POSCARs, or read the coefficient off 1/R.

A tube carries uniform curvature, so the transverse flexoelectric coefficient
is just the slope of the radial polarization against 1/R -- no harmonic fit, no
ansatz, no phase. This script runs that route and, for the shipped MoS2
dataset, compares it with the rippled-sheet route, taking care of the
factor-of-two convention that separates them.

The input cell may be any of the five 2D lattices (hexagonal, square,
rectangular, centred-rectangular, oblique), in any orientation, and may be a
supercell: ``--poscar`` goes through ``flexo2d.read_sheet``, which reorients it,
divides out any centring translations and puts it in the conventional setting
before anything is rolled. Which chiralities a given lattice admits is a
property of the lattice, not a choice -- ``--candidates`` lists them.

    python examples/nanotubes.py                       # shipped MoS2
    python examples/nanotubes.py --poscar POSCAR.unitcell --candidates
    python examples/nanotubes.py --poscar POSCAR.unitcell \
        --center Mo --shell S --charge Mo=1.083 --charge S=-0.5415 \
        --chiralities 16,24,32,48 --write tubes/

Two cells are shipped to try it on. h-BN is hexagonal, flat, and in the
gamma = 120 setting; phosphorene is rectangular, puckered, and 0.21 nm thick,
which is what limits how tightly it can be rolled (`h/R` in the table below):

    python examples/nanotubes.py --poscar examples/hBN/POSCAR \
        --center B --shell N --charge B=1.0 --charge N=-1.0 --cutoff 0.19 \
        --chiralities 10,14,20,10:10,14:14
    python examples/nanotubes.py --poscar examples/Phosphorene/POSCAR \
        --candidates --max-index 2

Phosphorene is monatomic, so --charge gives every atom the same value,
neutrality forces it to zero and the polarization is zero at every radius.
That is the charge model's limit, not the geometry's: it needs per-atom
charges from DFT (flexo2d.TabulatedCharges).
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexo2d as fx

DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "mos2_ripple.npz",
)

# ------------------------------------------------- defaults for shipped MoS2
MOS2_CHARGES = {"Mo": 1.083, "S": -0.5415}
DEFAULT_CHIRALITIES = [(8,0),(16, 0), (24, 0), (32, 0), (40, 0), (48,0)]


def shipped_mos2_sheet() -> fx.Structure:
    """One primitive cell of flat MoS2, reduced out of the shipped supercell.

    The shipped cell is a 48-atom rectangular supercell: a *centred* setting of
    the hexagonal lattice, with rows alternating in y, so the repeat along x
    spans two Mo columns. Slicing "one column" out of it by hand gives a cell
    that tiles into 0.176 nm Mo-S bonds instead of 0.236 nm, and nothing about
    the result looks wrong. :func:`flexo2d.prepare_sheet` finds the centring
    translations from the atoms and divides them out, which is the only way to
    do this that cannot be fooled.
    """
    series, _ = fx.read_npz(DATA)
    with warnings.catch_warnings():
        # The supercell warning is the expected outcome here, not news.
        warnings.simplefilter("ignore", RuntimeWarning)
        return fx.prepare_sheet(series.reference)


def parse_chiralities(text: str) -> list[tuple[int, int]]:
    out = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            n, m = tok.split(":")
            out.append((int(n), int(m)))
        else:
            out.append((int(tok), 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--poscar", metavar="PATH",
                    help="unit-cell POSCAR/CONTCAR to roll; any 2D lattice, "
                         "any orientation, supercell allowed "
                         "(default: the shipped MoS2 dataset)")
    ap.add_argument("--no-prepare", action="store_true",
                    help="take the --poscar cell exactly as given: no "
                         "reorientation, no reduction, no standard setting. "
                         "Chiral indices then refer to its own basis.")
    ap.add_argument("--vacuum-axis", type=int, choices=(0, 1, 2), default=None,
                    help="which lattice vector of the input is the vacuum "
                         "(default: detected from the atom distribution)")
    ap.add_argument("--chiralities", default=None,
                    help="comma-separated n for (n,0) tubes, or n:m pairs, "
                         "e.g. '16,24,10:10'")
    ap.add_argument("--candidates", action="store_true",
                    help="list the chirality directions this lattice admits, "
                         "then stop")
    ap.add_argument("--max-index", type=int, default=4,
                    help="largest |n|,|m| for --candidates (default: %(default)s)")
    ap.add_argument("--write", metavar="DIR", default=None,
                    help="write POSCARs for DFT instead of analysing")
    ap.add_argument("--vacuum", type=float, default=1.0,
                    help="vacuum between wall and box edge, nm (default: %(default)s)")
    ap.add_argument("--center", metavar="EL", default="Mo",
                    help="element at the centre of each dipole unit")
    ap.add_argument("--shell", metavar="EL", nargs="+", default=["S"],
                    help="elements allowed in the shell")
    ap.add_argument("--cutoff", type=float, default=0.30,
                    help="bond cutoff in nm (default: %(default)s)")
    ap.add_argument("--charge", action="append", default=[], metavar="EL=Q",
                    help="fixed charge per element, repeatable")
    args = ap.parse_args()

    # ----------------------------------------------------------- the sheet
    if args.poscar:
        if args.no_prepare:
            sheet = fx.read_poscar(args.poscar)
        else:
            sheet = fx.read_sheet(args.poscar, vacuum_axis=args.vacuum_axis)
        charges = {}
        for item in args.charge:
            el, _, q = item.partition("=")
            charges[el.strip()] = float(q)
        center, shell = args.center, args.shell
        is_shipped = False
    else:
        sheet = shipped_mos2_sheet()
        charges = dict(MOS2_CHARGES)
        center, shell = "Mo", ["S"]
        is_shipped = True

    print(f"sheet      : {sheet.n_atoms} atoms  "
          f"[{', '.join(sheet.unique_species())}]")
    print(fx.lattice_report(sheet))
    print()

    # ------------------------------------------------- what the lattice allows
    if args.candidates:
        cands = fx.tube_candidates(sheet, max_index=args.max_index)
        if not cands:
            raise SystemExit(
                "this lattice admits no commensurate tube at any index up to "
                f"{args.max_index}. That is a property of the lattice, not a "
                "limitation here: an oblique lattice has no vector exactly "
                "perpendicular to a chiral vector."
            )
        print(f"{len(cands)} commensurate directions up to index "
              f"{args.max_index}, cheapest first:")
        print(f"{'(n,m)':>10} {'kind':>9} {'cells':>6} {'T nm':>8} "
              f"{'R/unit nm':>10}")
        for c in cands:
            print(f"{f'({c.n},{c.m})':>10} {c.kind:>9} {c.n_cells:6d} "
                  f"{c.length:8.4f} {c.radius:10.4f}")
        print()
        print("Scale any of these up for a real tube: (k*n, k*m) has k times")
        print("the radius, the same axial period, and k times the atoms.")
        return

    # ------------------------------------------------------------- the tubes
    chir = (parse_chiralities(args.chiralities) if args.chiralities
            else DEFAULT_CHIRALITIES)
    series = fx.tube_series(sheet, chir, vacuum=args.vacuum)

    print(f"{'(n,m)':>10} {'kind':>9} {'R nm':>8} {'T nm':>7} "
          f"{'atoms':>6} {'box nm':>8} {'h/R':>7}")
    for tube, cell in series:
        axis = np.array([tube.cell[0, 0] / 2, tube.cell[1, 1] / 2])
        r = np.linalg.norm(tube.positions[:, :2] - axis, axis=1)
        half_thickness = 0.5 * float(r.max() - r.min())
        print(f"{f'({cell.n},{cell.m})':>10} {cell.kind:>9} "
              f"{cell.radius:8.4f} {cell.length:7.4f} {tube.n_atoms:6d} "
              f"{tube.cell[0, 0]:8.3f} {half_thickness / cell.radius:7.4f}")

    if args.write:
        paths = fx.write_tube_poscars(args.write, series)
        print()
        print(f"wrote {len(paths)} POSCARs to {args.write}/")
        print("  relax the ions with the cell fixed, then read the CONTCARs")
        print("  back and pass them to tube_flexo().")
        return

    if not charges:
        raise SystemExit(
            "no charges given, so there is nothing to analyse. Pass "
            "--charge EL=Q per element, or --write DIR to emit POSCARs for "
            "DFT and come back with the relaxed structures."
        )
    missing = set(sheet.unique_species()) - set(charges)
    if missing:
        raise SystemExit(f"no charge given for {sorted(missing)}")

    # ------------------------------------------------ the tube coefficient
    result = fx.tube_flexo(
        series,
        fx.FixedCharges(charges),
        fx.NeighbourShell(center, shell, cutoff=args.cutoff),
    )
    print()
    print(result.report())

    if not is_shipped:
        return

    # ------------------------------------------- the rippled-sheet route
    # Removed. This used to run the harmonic pipeline on a rigid-ion ripple
    # series and compare its f3131 against the tube's, in the harmonic
    # convention. That pipeline now lives in its own repository:
    #   https://github.com/triphysics/flexo2d-fem
    #
    # Nothing is lost but the convenience: the tube number it was compared
    # against is `result.f_modes_convention`, which the report above still
    # prints, so the comparison can be redone against a clone of that
    # package without changing anything here.


if __name__ == "__main__":
    main()
