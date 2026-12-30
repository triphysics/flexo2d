#!/usr/bin/env python3
"""Generate matched ripple and nanotube POSCAR sets for a DFT comparison.

The two routes to the transverse flexoelectric coefficient -- a rippled sheet
and a nanotube -- share no construction, so agreeing is a real check. For the
comparison to mean something, three things have to line up, and this script
is what enforces them:

1. **The same crystallographic direction is bent.** A ripple along x bends x;
   an ``(n, m)`` tube bends the direction of ``C = n a1 + m a2``. Those must be
   the same direction, or the two numbers are measuring different components of
   an anisotropic tensor. For each material below, the ripple axis and the
   chiral vector are the same lattice direction by construction.

2. **The ripple cell is orthogonal to the ripple axis.** A ripple is a function
   of one coordinate, so every lattice translation must run along the axis or
   leave it unchanged. The hexagonal primitive cell fails this -- its ``a2`` has
   an x-component of ``a/2`` -- and the failure is silent: bonds crossing the
   ``a2`` boundary span a step in ``u_z``, the cell no longer matches its own
   periodic image, and the extracted coefficient comes out ~25% wrong with
   nothing raised. Hence ``planar_supercell`` to the rectangular setting first.

3. **The curvature ranges overlap.** A tube of radius R has uniform curvature
   ``1/R``; a ripple ``A cos(2 pi x / L)`` reaches ``A (2 pi / L)^2`` at its
   crest. The amplitudes here are chosen so the ripple series spans
   ``[0, 1/R_min]`` of the tube series, so the tube range sits inside the
   ripple range. (A tube cannot reach zero curvature, so that is the best
   containment available.)

Both routes are extrapolated to zero curvature, so what is compared is two
intercepts, not two raw numbers.

    python examples/generate_dft_sets.py            # write everything
    python examples/generate_dft_sets.py --check    # verify only, write nothing
    python examples/generate_dft_sets.py --only hBN

Relax the ions of every structure with the cell held fixed, keep the atom
order unchanged, and use the *same* k-mesh across all members of a series --
not the same density, because the isometric ripple shortens the projected cell
by up to 8% at the largest amplitude.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexo2d as fx

HERE = os.path.dirname(os.path.abspath(__file__))

# Target amplitude-to-wavelength ratio for the deepest ripple. 0.08 is a
# little above the 0.049 of the shipped MoS2 dataset and keeps the projected
# cell within ~8% of the flat one, the bond lengths within ~5%, and the
# bending strain h*kappa below 0.15 for every material here.
TARGET_A_OVER_L = 0.08

# Which lattice direction to bend, as (C, T) in units of (a1, a2).
#
# All three bend the *armchair* direction. For MoS2 and h-BN that is a free
# choice -- the transverse coefficient of a hexagonal lattice is isotropic,
# and the two settings agree to 0.1% -- but it is the cheaper one: an (n,n)
# tube has sqrt(3) times the radius of an (n,0) tube with the same atom count,
# because its axial period is a instead of a*sqrt(3). For phosphorene the two
# directions are crystallographically inequivalent, so this is a real choice:
# the zigzag direction is a separate run, not a redundant one.
MATERIALS = {
    "MoS2": dict(
        poscar="MoS2/POSCAR",
        bend=((1, 1), (-1, 1)),          # armchair of the hexagonal cell
        chiralities=[(12, 12), (13, 13), (15, 15), (17, 17), (20, 20), (24, 24)],
        bond=("Mo", "S", 6),
        note="1H-MoS2, a = 3.18 A. Trilayer, so h = 0.158 nm sets the "
             "tightest usable tube.",
    ),
    "hBN": dict(
        poscar="hBN/POSCAR",
        bend=((1, 1), (-1, 1)),
        chiralities=[(10, 10), (11, 11), (13, 13), (14, 14), (17, 17), (20, 20)],
        bond=("B", "N", 3),
        note="h-BN, a = 2.504 A. Flat (h = 0), so no tube is too tight; the "
             "radii are set by wanting a factor of two in 1/R.",
    ),
    "Phosphorene": dict(
        poscar="Phosphorene/POSCAR",
        bend=((0, 1), (-1, 0)),          # the b = 4.62 A (armchair) axis
        chiralities=[(0, 10), (0, 11), (0, 13), (0, 14), (0, 17), (0, 20)],
        bond=("P", "P", 3),
        note="Puckered, h = 0.105 nm. Bending the armchair (b = 4.62 A) axis. "
             "The zigzag (a = 3.30 A) axis is inequivalent and is a separate "
             "run. Monatomic, so a per-element charge model gives exactly "
             "zero -- this needs per-atom charges from DFT.",
    ),
}


# --------------------------------------------------------------------------
def bond_stats(st, center, shell, nbond, in_plane_pbc=True):
    """(min, max, gap) of the `center`-`shell` bonds, under the cell's PBC.

    Species-resolved, and the neighbour search wraps in *both* in-plane
    directions when the cell is periodic in both. Taking the n-th neighbour
    over all species is meaningless in a trilayer -- an S atom's 5th, 6th and
    7th neighbours are all in-plane S at the lattice constant, so the gap is 1
    however perfect the structure is -- and wrapping only along the ripple
    axis is what hides a broken `a2` boundary.
    """
    sp = np.asarray(st.species)
    ci, si = np.nonzero(sp == center)[0], np.nonzero(sp == shell)[0]
    rng = range(-1, 2)
    cells = ([(i, j, 0) for i in rng for j in rng] if in_plane_pbc
             else [(0, 0, k) for k in rng])
    d = []
    for ijk in cells:
        dd = np.linalg.norm(
            st.positions[si][None, :, :] + np.array(ijk) @ st.cell
            - st.positions[ci][:, None, :], axis=2)
        if not any(ijk) and center == shell:
            np.fill_diagonal(dd, np.inf)
        d.append(dd)
    d = np.concatenate(d, axis=1)
    d.sort(axis=1)
    return (float(d[:, :nbond].min()), float(d[:, :nbond].max()),
            float((d[:, nbond] / d[:, nbond - 1]).min()))


def build(name: str, cfg: dict):
    """Return (sheet, ripple_series, tube_series, info dict)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sheet = fx.prepare_sheet(fx.read_poscar(os.path.join(HERE, cfg["poscar"])))

    # --- the orthogonal ripple cell, bending the chosen direction ---------
    nm, pq = cfg["bend"]
    rect = fx.reorient_sheet(fx.planar_supercell(sheet, nm, pq))
    lx1 = float(rect.cell[0, 0])
    assert abs(float(rect.cell[1, 0])) < 1e-6 * lx1, "ripple cell is not orthogonal"

    # --- tubes first: they set the curvature range ------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tubes = fx.tube_series(sheet, cfg["chiralities"], vacuum=1.0)
    kappa_max = max(1.0 / c.radius for _, c in tubes)

    # --- how many cells along the ripple axis -----------------------------
    # A/L = kappa * L / (4 pi^2), so L = 4 pi^2 (A/L) / kappa.
    l_target = 4 * np.pi ** 2 * TARGET_A_OVER_L / kappa_max
    reps = max(2, int(round(l_target / lx1)))
    long = fx.supercell(rect, reps, 1, 1)
    L = float(long.cell[0, 0])
    k = (2 * np.pi / L) ** 2
    a_max = kappa_max / k

    # --- raise the vacuum so the deepest ripple still has 1.6 nm of it ----
    h = 0.5 * float(sheet.positions[:, 2].max() - sheet.positions[:, 2].min())
    c_axis = max(float(long.cell[2, 2]), np.ceil((2 * (a_max + h) + 1.6) * 10) / 10)
    cell = long.cell.copy()
    cell[2, 2] = c_axis
    long = fx.Structure(species=long.species, positions=long.positions,
                        cell=cell, pbc=long.pbc, label=long.label)

    amplitudes = [a_max * i / 5 for i in range(6)]
    ripples = fx.build.ripple_series(long, amplitudes=amplitudes, axis=0,
                               name=f"{name}-ripple")
    return sheet, ripples, tubes, dict(
        rect=rect, long=long, L=L, k=k, a_max=a_max, h=h, reps=reps,
        c_axis=c_axis, kappa_max=kappa_max, amplitudes=amplitudes)


def report(name, cfg, sheet, ripples, tubes, info) -> str:
    """The manifest: everything needed to run the DFT and analyse it after."""
    center, shell, nbond = cfg["bond"]
    out = [f"# {name} — matched ripple / nanotube sets", ""]
    out += [cfg["note"], ""]
    out += ["## The sheet", "", "```", fx.lattice_report(sheet), "```", ""]
    nm, pq = cfg["bend"]
    out += [f"Bending direction: `C = {nm}` in units of (a1, a2), "
            f"`T = {pq}`. The ripple axis and the chiral vector are this same "
            f"direction, which is what makes the two sets comparable.", ""]

    flat_lo, flat_hi, flat_gap = bond_stats(info["long"], center, shell, nbond)
    out += ["## Ripples — `ripples/POSCAR_NN.vasp`", "",
            f"Cell: {info['long'].n_atoms} atoms, "
            f"{info['L']:.4f} x {float(info['long'].cell[1,1]):.4f} x "
            f"{info['c_axis']:.2f} nm "
            f"({info['rect'].n_atoms}-atom rectangular cell x {info['reps']}).",
            f"Flat {center}-{shell} bond: {flat_lo:.4f} nm.", "",
            "| file | A (nm) | A/L | curvature at crest (1/nm) | equivalent R (nm) "
            "| projected Lx (nm) | bond range (nm) | gap |",
            "|---|---|---|---|---|---|---|---|"]
    for i, (A, st) in enumerate(zip(info["amplitudes"], ripples.structures)):
        lo, hi, gap = bond_stats(st, center, shell, nbond)
        kap = A * info["k"]
        eq = f"{1/kap:.3f}" if kap > 1e-12 else "flat"
        out.append(f"| POSCAR_{i:02d}.vasp | {A:.4f} | {A/info['L']:.4f} | "
                   f"{kap:.4f} | {eq} | {float(st.cell[0,0]):.4f} | "
                   f"{lo:.4f}–{hi:.4f} | {gap:.3f} |")
    out += ["",
            "`gap` is the ratio of the (n+1)-th to the n-th neighbour distance, "
            "minimised over atoms: it stays well above 1, so the bond network is "
            "the flat one throughout. It is computed with the neighbour search "
            "wrapping in **both** in-plane directions, which is the test that "
            "catches a cell leaning along the ripple axis.", ""]

    out += ["## Nanotubes — `nanotubes/POSCAR_NN.vasp`", "",
            "| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) "
            "| atoms | box (nm) | bond range (nm) | gap |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (tube, chir) in enumerate(tubes):
        lo, hi, gap = bond_stats(tube, center, shell, nbond, in_plane_pbc=False)
        out.append(f"| POSCAR_{i:02d}.vasp | ({chir.n},{chir.m}) | {chir.kind} | "
                   f"{chir.radius:.4f} | {1/chir.radius:.4f} | "
                   f"{info['h']/chir.radius:.3f} | {chir.length:.4f} | "
                   f"{tube.n_atoms} | {float(tube.cell[0,0]):.3f} | "
                   f"{lo:.4f}–{hi:.4f} | {gap:.3f} |")
    kmin = min(1.0 / c.radius for _, c in tubes)
    out += ["",
            f"Tube curvatures span {kmin:.3f}–{info['kappa_max']:.3f} /nm; the "
            f"ripples span 0–{info['kappa_max']:.3f} /nm, so the tube range sits "
            f"inside the ripple range.",
            "",
            "The tube axis is **c** and the vacuum is along a and b, so only the "
            "c direction needs k-points. The ripple cells are the other way "
            "round: periodic in a and b, vacuum along c.", ""]

    out += ["## A third run you should also do", "",
            "The flat primitive cell once more with `LEPSILON = .TRUE.`, into "
            "`BEC/`. Two atoms for a\nmonolayer, a minute or two, and it is "
            "what sets the absolute scale: Born effective\ncharges are the "
            "only charges that turn a displacement into a dipole by "
            "definition.\nFor h-BN they move the coefficient by a factor of "
            "4.1 against a Bader partition,\nbecause the Born tensor is "
            "ten times smaller out of plane than in it and bending\n"
            "displaces atoms along the normal. `analyse_dft_sets.py` picks "
            "`BEC/OUTCAR` up\nautomatically and reports both charge models "
            "side by side.", "",
            "## After the DFT", "",
            "```python",
            "import flexo2d as fx",
            "",
            "ripples = fx.read_poscar_series(",
            "    [f'ripples/CONTCAR_{i:02d}' for i in range(6)],",
            f"    amplitudes={[round(a, 5) for a in info['amplitudes']]},",
            ")",
            "flat = fx.read_poscar('BEC/POSCAR')",
            "charges = fx.BornCharges(",
            "    fx.born_charges_by_species('BEC/OUTCAR', flat.species),",
            f"    normal_species={'None' if center == shell else repr(center)},"
            "   # name the mid-surface sublattice for a multilayer",
            ")",
            f"shell = fx.NeighbourShell('{center}', "
            f"{[shell] if shell != center else [center]}, cutoff=...)",
            "# The harmonic route lives in its own package now:",
            "#   https://github.com/triphysics/flexo2d-fem",
            "from flexo2d_fem.harmonic import FlexoCalculation",
            "r = FlexoCalculation(series=ripples, charge_model=charges,",
            "                     cluster_scheme=shell).run()",
            "print(r.report())",
            "f_ripple = r.intensive('f3131')",
            "",
            "tubes = fx.read_poscar_series([f'nanotubes/CONTCAR_{i:02d}' "
            "for i in range(6)])",
            "# rebuild the TubeSeries with the same chiralities, then:",
            "# t = fx.tube_flexo(series, charges, shell)",
            "# compare t.f_modes_convention against f_ripple",
            "```",
            "",
            "Both are rigid-ion estimates from the relaxed geometry. They "
            "should agree; the residual is the measure of how well either "
            "route has reached its zero-curvature limit. That residual is "
            "independent of the charge model as long as the charges are "
            "scalars, since the coefficient is linear in them -- so route "
            "agreement validates the geometry and says nothing about the "
            "charges.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[],
                    choices=sorted(MATERIALS), help="restrict to one material")
    ap.add_argument("--check", action="store_true",
                    help="verify and print, write nothing")
    args = ap.parse_args()
    names = args.only or sorted(MATERIALS)

    for name in names:
        cfg = MATERIALS[name]
        sheet, ripples, tubes, info = build(name, cfg)
        center, shell, nbond = cfg["bond"]

        print("=" * 78)
        print(f"{name}: ripple cell {info['long'].n_atoms} atoms, "
              f"L = {info['L']:.4f} nm, A_max = {info['a_max']:.4f} nm "
              f"(A/L = {info['a_max']/info['L']:.4f})")
        worst = 0.0
        for A, st in zip(info["amplitudes"], ripples.structures):
            lo, hi, gap = bond_stats(st, center, shell, nbond)
            worst = max(worst, gap and 0.0)
            assert gap > 1.15, f"{name} ripple A={A}: bond graph merged ({gap:.3f})"
        print(f"   6 ripples: bond graph intact at every amplitude "
              f"(all gaps > 1.15, both in-plane directions wrapped)")
        for tube, chir in tubes:
            lo, hi, gap = bond_stats(tube, center, shell, nbond, in_plane_pbc=False)
            assert gap > 1.15, f"{name} tube {chir.n},{chir.m}: gap {gap:.3f}"
        print(f"   6 tubes:   ({tubes[0][1].n},{tubes[0][1].m}) to "
              f"({tubes[-1][1].n},{tubes[-1][1].m}), R = "
              f"{tubes[0][1].radius:.3f}-{tubes[-1][1].radius:.3f} nm, "
              f"{tubes[0][0].n_atoms}-{tubes[-1][0].n_atoms} atoms")

        if args.check:
            continue
        base = os.path.join(HERE, name, "dft")
        rdir, tdir = os.path.join(base, "ripples"), os.path.join(base, "nanotubes")
        os.makedirs(rdir, exist_ok=True)
        os.makedirs(tdir, exist_ok=True)
        fx.write_poscar_series(rdir, ripples)
        fx.write_tube_poscars(tdir, tubes)
        with open(os.path.join(base, "MANIFEST.md"), "w") as fh:
            fh.write(report(name, cfg, sheet, ripples, tubes, info))
        print(f"   wrote {rdir}/POSCAR_00..05.vasp")
        print(f"   wrote {tdir}/POSCAR_00..05.vasp")
        print(f"   wrote {base}/MANIFEST.md")


if __name__ == "__main__":
    main()
