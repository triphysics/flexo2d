#!/usr/bin/env python3
"""Analyse the DFT output of the matched ripple / nanotube sets.

Companion to ``generate_dft_sets.py``. Expects, per material, the layout VASP
leaves behind when each input is run in its own directory:

    examples/<Material>/dft/ripples/POSCAR_NN.vasp     the input
    examples/<Material>/dft/ripples/NN.vasp/CONTCAR    the relaxed geometry
    examples/<Material>/dft/ripples/NN.vasp/OUTCAR     energies
    examples/<Material>/dft/nanotubes/...              likewise
    examples/<Material>/BEC/OUTCAR                     optional: LEPSILON run
      or examples/<Material>/dft/BEC/OUTCAR             on the flat primitive
                                                       cell, for Born charges.
                                                       Both layouts are read

What it does, in order, because each step would invalidate the next if it
failed:

1. **Convergence.** Every OUTCAR must say the ionic relaxation reached the
   required accuracy, and the atom order must be unchanged from the input --
   the per-atom charge model matches by index.
2. **Geometry.** How far the ions actually moved, after *unwrapping* the
   CONTCAR against the input. VASP folds fractional coordinates into [0,1),
   so an atom that sat at x = 0 comes back at x ~ 1; the structure is
   unchanged but the apparent displacement is a whole lattice vector.
3. **Elasticity.** The tube strain energy per atom should go as ``1/R^2``,
   with the constant giving the bending modulus. This is an independent check
   on the tube geometry that does not involve charges at all: if the tubes
   were built wrong, no sensible modulus comes out.
4. **Both flexoelectric routes**, on the unrelaxed and the relaxed geometry.
   The unrelaxed pair tests the construction; the relaxed pair is the result,
   and the difference between them is the internal-relaxation contribution.
5. **The partition-free route**, with ``--density``: the first radial moment
   of each tube's self-consistent charge density. This assigns no charge to any
   atom, and it contains the clamped-ion electronic response that no
   point-charge model can -- for h-BN that term dominates and opposes the
   ionic one. Reads every tube's CHGCAR, so it is opt-in.
6. **The charge model**, if a ``BEC/OUTCAR`` is there. Born effective charges
   are the only charges that convert a displacement into a dipole by
   definition; a Bader charge is a partition of the density and has no such
   property. For a 2D material the two answers are not close, because the
   Born tensor is strongly anisotropic and bending couples through its
   out-of-plane component.

    python examples/analyse_dft_sets.py
    python examples/analyse_dft_sets.py --only hBN
    python examples/analyse_dft_sets.py --density --figures

``--figures`` writes the figures of :mod:`flexo2d.plots` to
``examples/figures/``: the 1/R test of each route against its own mean, which
shows the leading systematic before it is big enough to see in a table; the
imposed-against-relaxed ripple amplitude, which is how the phosphorene ripple
collapse was caught; the charge-free 1/R^2 energy check; and the Born
anisotropy beside the Bader charge.

What this is *not*: a first-principles flexoelectric coefficient. DFT supplies
the relaxed geometry and, where a ``LEPSILON`` run is present, the charges --
but the charges are still those of the *flat* cell, transported to the bent
one. The change of the charges with curvature, which is a genuine part of the
response, is not in the model. Treat the agreement between the two routes as
the result, and the Born-charge number as the better-grounded of the two
absolute scales, not as the final answer.
"""

from __future__ import annotations

import argparse
import re
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexo2d as fx
from flexo2d.lattice import cross2

HERE = os.path.dirname(os.path.abspath(__file__))
TUBE_PBC = (False, False, True)

# Must match generate_dft_sets.py. The amplitudes are the nominal ones that
# were imposed; the measured ones differ by under 2% after relaxation and
# move the coefficient by 0.01%, so which is used does not matter.
MATERIALS = {
    "MoS2": dict(
        poscar="MoS2/POSCAR", bend=((1, 1), (-1, 1)),
        chiralities=[(12, 12), (13, 13), (15, 15), (17, 17), (20, 20), (24, 24)],
        charges="MoS2-bader", center="Mo", shell=["S"], cutoff=0.30,
        # MoS2 is a trilayer: the S sublattice is a trigonal prism, not a
        # plane, so the local normal has to come from the Mo one.
        normal_species="Mo",
    ),
    "hBN": dict(
        poscar="hBN/POSCAR", bend=((1, 1), (-1, 1)),
        chiralities=[(10, 10), (11, 11), (13, 13), (14, 14), (17, 17), (20, 20)],
        charges="BN-bader", center="B", shell=["N"], cutoff=0.19,
        normal_species=None,
    ),
    "Phosphorene": dict(
        poscar="Phosphorene/POSCAR", bend=((0, 1), (-1, 0)),
        chiralities=[(0, 10), (0, 11), (0, 13), (0, 14), (0, 17), (0, 20)],
        charges=None, center="P", shell=["P"], cutoff=0.25,
        # Rectangular: the in-plane Born tensor is anisotropic, which the
        # projector form cannot carry onto a tube. Needs per-atom charges.
        normal_species=None,
    ),
}


#: Total flexovoltages in nV.m from Table I of Springolo, Royo & Stengel,
#: PRL 127, 216801 (2021) -- the rigorous long-wave DFPT reference. Our log
#: moment is the same observable, so these are a direct check.
PUBLISHED_FLEXOVOLTAGE = {
    # GGA (supplement Table 5), to match what we compute. The LDA totals of
    # the main text are -0.2009 and -0.3269.
    "hBN": -0.2262,
    "MoS2": -0.3696,
    # Phosphorene is direction-dependent: +0.2170 zigzag, -0.0591 armchair,
    # and no total is listed here because this route reads the EXISTING
    # nanotubes/ series, which is (0,n) -- the armchair direction, and the
    # one this method cannot measure: its clamped-ion set has a vacuum
    # plateau of 79-140% of the potential step in four of six tubes, and the
    # published armchair phi^CI of +0.0372 nV.m (GGA) is below this own
    # absolute scatter of 0.010-0.090 nV.m.
    #
    # The zigzag direction is a different story and is NOT unresolved: see
    # `--clamped --only Phosphorene`, which agrees with the published
    # clamped-ion +0.2495 to 1.5% -- the best of the four materials. Any
    # statement that "phosphorene is unresolved" is about the armchair row.
}

#: Clamped-ion and lattice-mediated flexovoltages in nV.m, Table 1 of the
#: same paper. The two parts trade places between materials -- h-BN is 81%
#: lattice-mediated, MoS2 83% clamped-ion -- so comparing only the total
#: cannot say which half of a discrepancy is ours. Graphene's lattice-mediated
#: zero is exact, not rounded: its Born charges vanish by symmetry, so no
#: ionic displacement polarizes it and the total *is* the clamped-ion value.
#: Clamped-ion and lattice-mediated flexovoltages in nV.m.
#:
#: **These are the GGA values, from Table 5 of the Supplemental Material --
#: not Table I of the main text, which is LDA.** Everything this package
#: computes is PBE, so Table I is the wrong comparison and using it was the
#: largest error in this benchmark. The reference's own LDA -> PBE changes
#: are +9.8% (C), +7.5% (P zigzag), +31.8% (BN), +22.1% (MoS2), -49.2% (Si)
#: and a sign flip for P (armchair). Against Table I our clamped-ion ratios
#: were x1.086 / x1.091 / x1.438 / x1.334; against these they are x0.989 /
#: x1.015 / x1.092 / x1.093 -- the two homopolar sheets land within 1.5% and
#: the two heteropolar ones on a common +9.2%.
#:
#: The two parts trade places between materials -- h-BN is 78% lattice-
#: mediated, MoS2 89% clamped-ion -- so comparing only the total cannot say
#: which half of a discrepancy is ours. Graphene's and silicene's lattice-
#: mediated zeros are exact, not rounded: their two sites are a single
#: symmetry orbit, so the Born charges vanish and no ionic displacement
#: polarizes them at leading order.
#:
#: Phosphorene is BLACK (puckered) phosphorene, the same allotrope as
#: `examples/Phosphorene/POSCAR`. The paper never names it; Table 2 of the
#: supplement gives a = 3.267, b = 4.363, h = 1.055 A -- two distinct
#: in-plane constants -- and the text says "most systems considered in this
#: work (phosphorene is the only exception) are isotropic in plane". Blue
#: phosphorene is a buckled honeycomb with a = b.
PUBLISHED_SPLIT = {
    "hBN": (-0.0502, -0.1760),
    "MoS2": (-0.3301, -0.0395),
    "Graphene": (-0.1245, 0.0000),
    "Phosphorene": (0.2495, -0.0105),            # zigzag, our (n,0) set
    "Phosphorene_armchair": (0.0372, -0.0311),   # armchair, our (0,n) set
    # 1H-WSe2 and 1T-SnS2. Totals, for reference: -0.4269 and +0.3229.
    "WSe2": (-0.3739, -0.0531),
    "SnS2": (0.1763, 0.1467),
}

#: Table I of the main text, LDA. Kept because it is what a reader looks up,
#: and printed beside the GGA comparison so the functional difference is
#: visible rather than silently absorbed into our error.
PUBLISHED_SPLIT_LDA = {
    "hBN": (-0.0381, -0.1628),
    "MoS2": (-0.2704, -0.0565),
    "Graphene": (-0.1134, 0.0000),
    "Phosphorene": (0.2320, -0.0151),
    "Phosphorene_armchair": (-0.0130, -0.0461),
    "WSe2": (-0.3158, -0.0742),
    "SnS2": (0.1864, 0.1728),
}


#: The clamped-ion sets written by generate_ci_sets.py. Separate from
#: MATERIALS because the chiralities need not match the relaxed series':
#: graphene is run zigzag, since every armchair carbon tube is metallic and
#: would screen the very dipole being measured.
CLAMPED_SETS = {
    "hBN": dict(subdir="nanotubes_CI", relaxed="nanotubes",
                chiralities=[(n, n) for n in (10, 11, 13, 14, 17, 20)]),
    "MoS2": dict(subdir="nanotubes_CI", relaxed="nanotubes",
                 chiralities=[(n, n) for n in (12, 13, 15, 17, 20, 24)],
                 # NO drop_relaxed, and that is a change worth recording.
                 # The relaxed series this replaced had two settings
                 # defects: its (24,24) tube ran at KPOINTS 1 1 3 where the
                 # other five used 1 1 7, and its tubes 02-05 ran at
                 # EDIFF = 1E-05 against 1E-06 for 00-01. `drop_relaxed=(5,)`
                 # was live because of the k-mesh, which was unique to that
                 # tube; the looser SCF was not, and the other three were
                 # kept because their displacement from the rigid roll fell
                 # on a smooth curve with 00 and 01 where 05 broke it
                 # (0.0872 A against an extrapolated ~0.17).
                 #
                 # The series now on disk is uniformly 1 1 7 and 1E-06 and
                 # all six tubes reached required accuracy, so all six are
                 # fitted. The superseded series is in
                 # example_old_cell_not_relaxed/ if the comparison is ever
                 # wanted -- its tube 05 relaxed by 835 mA against this
                 # series' 1420 mA, which is what under-relaxation looks
                 # like.
                 ),
    "Graphene": dict(subdir="nanotubes_CI", relaxed=None,
                     chiralities=[(n, 0) for n in (17, 20, 23, 26, 29, 32)]),
    "Graphene_armchair": dict(subdir="nanotubes_CI_armchair", relaxed=None,
                              material="Graphene",
                              chiralities=[(10, 10), (20, 20)]),
    # Phosphorene zigzag: the |Z*| test. No relaxed counterpart -- the
    # existing nanotubes/ series is the *armchair* (0,n) tubes, which are
    # different structures, not these relaxed. That costs nothing here: the
    # published lattice-mediated part for zigzag is -0.0105 against a
    # clamped-ion +0.2495, so the clamped-ion term is 96 % of the total and
    # stands against the published value on its own.
    "Phosphorene": dict(subdir="nanotubes_CI", relaxed=None,
                        chiralities=[(n, 0) for n in (13, 15, 18, 20, 23, 26)]),
    # Phosphorene armchair: the same six geometries nanotubes/ already
    # relaxed, so that total can be split. Except index 01.
    "Phosphorene_armchair": dict(subdir="nanotubes_CI_armchair",
                                 relaxed="nanotubes",
                                 material="Phosphorene",
                                 chiralities=[(0, n) for n in
                                              (10, 11, 13, 14, 17, 20)],
                                 # (0,11): nanotubes/POSCAR_01.vasp is a
                                 # VASP-written file 0.081 A off the rigid
                                 # roll -- comment truncated at exactly 40
                                 # characters, VASP-formatted scale -- and
                                 # the relaxed run started from that, not
                                 # from the roll. So the clamped-ion run of
                                 # the roll is not the same geometry
                                 # relaxed, and the difference is neither
                                 # clamped nor relaxed. Re-running the
                                 # relaxed (0,11) from the roll restores it.
                                 drop_relaxed=(1,)),
    # The two TMDs, written by generate_ci_sets.py together with their
    # relaxed counterparts in one pass, from one tube_series call -- so the
    # clamped-ion and relaxed geometries are byte-identical by construction
    # rather than by a check afterwards. No drop_relaxed for either: there is
    # no pre-existing series for them to disagree with.
    "WSe2": dict(subdir="nanotubes_CI", relaxed="nanotubes",
                 chiralities=[(n, n) for n in (12, 13, 15, 17, 20, 24)]),
    "SnS2": dict(subdir="nanotubes_CI", relaxed="nanotubes",
                 chiralities=[(n, n) for n in (10, 11, 13, 14, 17, 20)]),
}

#: Set names that no longer exist, and the set that absorbed each.
#:
#: h-BN and MoS2 were once carried twice over: once rolled from the sheets
#: they shipped with, and once -- as `<mat>_relaxed_cell` -- from their own
#: relaxed primitive cells. The re-roll won; the sheets it replaced were
#: 0.358 % and 0.141 % compressed, and correcting them closed 109 % and 80 %
#: of the clamped-ion gap. The superseded sets were moved out of this
#: repository to `example_old_cell_not_relaxed/`, so each material now has
#: exactly one of everything and `<mat>_relaxed_cell` is simply `<mat>`.
#:
#: The old names survive HERE and nowhere else, because `PREREGISTERED` is
#: keyed by them. Those predictions were recorded before the re-rolls ran,
#: and re-keying a prediction after its result is in is the same failure as
#: retyping its value: it makes the record describe an experiment that was
#: never the one announced. So the key stays and this map resolves it.
RETIRED_SET_NAMES = {"MoS2_relaxed_cell": "MoS2", "hBN_relaxed_cell": "hBN"}


#: First-moment coefficients mu in e from Kumar, Codony et al.,
#: arXiv:2010.13899, Table 1, for the two principal bending directions. These
#: are the artifact-dominated definition; we reproduce them to 3%.
PUBLISHED_MU = {
    "hBN": (0.20, 0.20),
    "MoS2": (0.57, 0.58),
    "Phosphorene": (0.31, 0.33),
}


def unwrap_like(st: fx.Structure, ref: fx.Structure) -> fx.Structure:
    """Choose, per atom, the periodic image nearest `ref`.

    Only along directions the cell is actually periodic in. Relaxation moves
    ions by hundredths of a nm, so the nearest image is unambiguous.
    """
    inv = np.linalg.inv(st.cell)
    d = (st.positions - ref.positions) @ inv
    shift = np.where(np.asarray(st.pbc)[None, :], np.round(d), 0.0)
    return fx.Structure(species=st.species, positions=st.positions - shift @ st.cell,
                        cell=st.cell, pbc=st.pbc, label=st.label)


def read_outcar_energy(path: str) -> float | None:
    """Last ``energy(sigma->0)`` in an OUTCAR, in eV."""
    e = None
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "energy(sigma->0)" in line:
                e = float(line.split()[-1])
    return e


def converged(path: str) -> bool:
    with open(path, errors="ignore") as fh:
        return "reached required accuracy" in fh.read()


def load(kind: str, base: str, n: int, pbc):
    """Return (inputs, relaxed, energies) for one set, or None if absent."""
    ins, outs, energies = [], [], []
    for i in range(n):
        p_in = os.path.join(base, kind, f"POSCAR_{i:02d}.vasp")
        run = os.path.join(base, kind, f"{i:02d}.vasp")
        if not os.path.isdir(run):
            return None
        a = fx.read_poscar(p_in, pbc=pbc)
        b = fx.read_poscar(os.path.join(run, "CONTCAR"), pbc=pbc)
        if list(a.species) != list(b.species):
            raise ValueError(
                f"{run}: atom order differs from the input. The charge model "
                "matches atoms by index, so the two must agree."
            )
        if not converged(os.path.join(run, "OUTCAR")):
            warnings.warn(f"{run}: OUTCAR does not report reaching the "
                          "required accuracy", RuntimeWarning, stacklevel=2)
        ins.append(a)
        outs.append(unwrap_like(b, a))
        energies.append(read_outcar_energy(os.path.join(run, "OUTCAR")))
    return ins, outs, energies


def ripple_retention(ins, outs) -> np.ndarray:
    """Fraction of each imposed ripple amplitude that survived relaxation.

    The z-span of a configuration is the ripple's peak-to-peak plus the
    sheet's own thickness, so the thickness is removed by subtracting the flat
    configuration's span. A ripple that relaxes away leaves a retention near
    zero, and anything fitted to it is a fit to a flat sheet labelled with the
    amplitude it was supposed to have.
    """
    a_in = np.array([float(np.ptp(s.positions[:, 2])) for s in ins])
    a_out = np.array([float(np.ptp(s.positions[:, 2])) for s in outs])
    a_in, a_out = a_in - a_in[0], a_out - a_out[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a_in > 1e-6, a_out / a_in, 1.0)


def worst_retention(keep) -> tuple[float, int, float]:
    """``(worst fraction, which run, the deepest run's fraction)``.

    Separated from the message that reports it because the two are not the
    same number and were once conflated. The minimum over the series is what
    the 80% gate tests; the deepest amplitude is what a reader assumes a
    single reported figure refers to. Phosphorene's minimum *is* its deepest
    (2.0%), so the conflation was invisible there. MoS2's series runs 8.4,
    2.0, 12.3, 27.0, 70.4%, so its worst run is 02 while its deepest retains
    70.4% -- and a non-monotone series is the worse failure, because it means
    the relaxed configurations are not a series of controlled amplitudes at
    all, so the abscissa of any amplitude extrapolation is fiction.

    The flat configuration at index 0 is excluded: it has no amplitude to
    retain, and dividing by it is how a retention of exactly 1.0 gets
    manufactured.
    """
    keep = np.asarray(keep, dtype=float)
    if keep.size < 2:
        return 1.0, 0, 1.0
    rest = keep[1:]
    at = int(np.argmin(rest)) + 1
    return float(rest.min()), at, float(keep[-1])


def density_route(name: str, cfg: dict, base: str, cells,
                  profile_bins: int = 0) -> dict | None:
    """Potential step across each tube's wall: no charges assigned to atoms.

    The observable is the **log** moment, ``p = eps0 * Delta_phi``, which is
    what Poisson's equation gives for a neutral cell with cylindrical
    symmetry. The first radial moment is printed beside it for comparison
    only: a neutral spherical charge cloud contributes to it at leading order
    in curvature, so most of it is geometry rather than response. See
    :mod:`flexo2d.density`.

    Returns the fitted curve and the raw points, so the figures can be drawn
    from the same numbers the table was printed from rather than from a second
    pass over the grids.
    """
    paths = [os.path.join(base, "nanotubes", f"{i:02d}.vasp") for i in range(6)]
    have = [p for p in paths if os.path.exists(os.path.join(p, "CHGCAR"))]
    if not have:
        print(f"\nNo CHGCARs under {os.path.relpath(base, HERE)}/nanotubes; "
              "re-run with LCHARG = .TRUE. for the partition-free route.")
        return None
    print(f"\nPartition-free potential step across the wall "
          f"({len(have)} tubes):")
    print(f"  {'(n,m)':>9} {'R meas':>8} {'kappa':>8} {'p=eps0.dV':>13} "
          f"{'dV (V)':>8} {'phi nV.m':>9} {'|D_xy|':>8} {'grid':>8} "
          f"| {'P_r (artifact)':>14} {'art%':>6}")
    ks, ps, lins, phis = [], [], [], []
    profiles, log_profiles, shells, tags = [], [], [], []
    for p, cell in zip(paths, cells):
        if p not in have:
            continue
        st, grid = fx.read_chgcar(os.path.join(p, "CHGCAR"), pbc=TUBE_PBC)
        zval = fx.read_zval(os.path.join(p, "POTCAR"))
        m = fx.radial_moment(st, grid, zval, profile_bins=profile_bins)
        del grid
        if m.profile is not None:
            profiles.append(m.profile)
            log_profiles.append(m.log_profile)
            shells.append(m.r0_log)
            tags.append(f"({cell.n},{cell.m})  R = {m.radius:.2f} nm")
        if abs(m.net_charge) > 1e-4:
            warnings.warn(f"{p}: net charge {m.net_charge:+.2e} e -- the "
                          "CHGCAR and the POTCAR disagree", RuntimeWarning,
                          stacklevel=2)
        k = 1.0 / m.radius
        ks.append(k)
        ps.append(m.polarization_log)
        lins.append(m.polarization)
        phis.append(m.flexovoltage)
        d = float(np.linalg.norm(m.in_plane_dipole)) / abs(m.moment)
        g = abs(m.log_grid_error) / abs(m.log_moment)
        print(f"  {f'({cell.n},{cell.m})':>9} {m.radius:8.4f} {k:8.4f} "
              f"{m.polarization_log:13.5e} {m.potential_step:8.4f} "
              f"{m.flexovoltage:9.4f} {d:8.1e} {g:8.1e} "
              f"| {m.polarization:14.5e} {100 * m.artifact_fraction:5.1f}%")
    ks, ps = np.array(ks), np.array(ps)
    lins, phis = np.array(lins), np.array(phis)
    out = dict(curvatures=ks, polarizations=ps, cubic=0.0,
               profiles=profiles, log_profiles=log_profiles,
               shells=shells, labels=tags,
               linear=lins, flexovoltages=phis)
    if len(ks) < 2:
        return None
    slope = float(np.dot(ks, ps) / np.dot(ks, ks))
    free, inter = (float(v) for v in np.polyfit(ks, ps, 1))
    print(f"  through-origin slope {slope:+.6e} e/nm per 1/nm; free fit "
          f"{free:+.6e} with intercept {inter:+.2e}")
    print(f"  spread of p/kappa "
          f"{100 * (max(ps / ks) - min(ps / ks)) / abs(np.mean(ps / ks)):.2f}%"
          f"   (phi drifts {100 * (phis.max() - phis.min()) / abs(phis.mean()):.1f}% "
          f"across the series)")

    # p must be *odd* in curvature -- bending up and bending down are the
    # same structure seen from opposite sides for any sheet with a mirror or a
    # two-fold axis in its flat state, which covers every material here. A
    # free intercept is therefore fitting a symmetry-forbidden constant; the
    # allowed correction is cubic, and it is what a thick sheet needs.
    if len(ks) >= 3:
        design = np.vstack([ks, ks ** 3]).T
        a, c = (float(v) for v in
                np.linalg.lstsq(design, ps, rcond=None)[0])
        resid = float(np.abs(ps - design @ np.array([a, c])).max())
        kmax = float(ks.max())
        print(f"  odd fit p = a/R + c/R^3: a = {a:+.6e}, c = {c:+.3e}, "
              f"max resid {resid:.1e} e/nm")
        print(f"    cubic share at the tightest tube "
              f"{100 * abs(c * kmax ** 3) / abs(a * kmax):.2f}%; "
              f"a is {100 * (a / slope - 1):+.2f}% from the through-origin "
              f"slope")
        print(f"    -> f3131 = {-2 * a:+.6e} e = "
              f"{-2 * a * 1.602176634e-19:+.4e} C   "
              f"(f3131 = -2 dp/d(1/R), the harmonic convention -- see "
              f"docs/method.md)")
        print(f"    -> flexovoltage phi = {a * fx.units.FLEXOVOLTAGE_PER_E:+.4f}"
              f" nV.m, extrapolated to zero curvature")
        ref = PUBLISHED_FLEXOVOLTAGE.get(name)
        if ref is not None:
            got = a * fx.units.FLEXOVOLTAGE_PER_E
            print(f"       published total {ref:+.4f} nV.m "
                  f"(Springolo, Royo & Stengel, PRL 127, 216801 (2021), "
                  f"Table I)\n       we are {100 * (got / ref - 1):+.0f}% from "
                  f"it; they report the direct nanotube route is still ~10%\n"
                  f"       off at their largest tube, so this is the accuracy "
                  f"the method allows")
        slope = a
        out["cubic"] = c

    # The same fit on the first radial moment, which is the quantity the
    # published fifty-monolayer survey reports. Reproducing it is what shows
    # the disagreement in the literature is the definition, not the numerics.
    lin_slope = float(np.dot(ks, lins) / np.dot(ks, ks))
    print(f"  first radial moment, for comparison: mu = {abs(lin_slope):.3f} e"
          f"  (Kumar/Codony et al., arXiv:2010.13899, define this)")
    ref_mu = PUBLISHED_MU.get(name)
    if ref_mu is not None:
        print(f"    published {ref_mu}, we get {abs(lin_slope):.3f} -- "
              f"{100 * (abs(lin_slope) / ref_mu[0] - 1):+.1f}% from the first")
    print(f"    {100 * (1 - abs(slope / lin_slope)):.1f}% of it is the "
          f"geometric artifact a neutral spherical cloud contributes")
    print("  |D_xy| and grid are the error bars: symmetry forces the in-plane "
          "dipole to zero,\n  so its size absorbs grid, axis and "
          "pseudo-density error at once.")
    out["slope"] = slope
    out["linear_slope"] = lin_slope
    return out


def analyse(name: str, cfg: dict, want_density: bool = False,
            figdir: str | None = None, theme: str = "light") -> None:
    base = os.path.join(HERE, name, "dft")
    # Everything a figure needs, gathered as the analysis goes: the figures are
    # drawn from the numbers that were printed, not from a second pass.
    art: dict = {}
    slab = (True, True, False)
    rip = load("ripples", base, 6, slab)
    tub = load("nanotubes", base, 6, TUBE_PBC)
    if rip is None and tub is None:
        print(f"{name}: no DFT output found under {base}, skipping")
        return

    print("=" * 78)
    print(f"{name}")
    print("=" * 78)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sheet = fx.prepare_sheet(fx.read_poscar(os.path.join(HERE, cfg["poscar"])))
    cells = [fx.chiral_cell(sheet.cell[0], sheet.cell[1], n, m)
             for n, m in cfg["chiralities"]]
    if tub is not None:
        art["tube"] = tub[1][0]          # tightest, relaxed: the geometry figure

    # ------------------------------------------------------ 2. geometry
    print("\nIons moved (after unwrapping the CONTCAR against the input):")
    print(f"  {'run':>16} {'atoms':>6} {'max |dr| nm':>12} {'rms |dr| nm':>12}")
    for label, pack in (("ripple", rip), ("tube", tub)):
        if pack is None:
            continue
        for i, (a, b) in enumerate(zip(pack[0], pack[1])):
            dr = np.linalg.norm(b.positions - a.positions, axis=1)
            tag = (f"{label} {i:02d}" if label == "ripple"
                   else f"tube {cfg['chiralities'][i]}")
            print(f"  {tag:>16} {a.n_atoms:6d} {dr.max():12.5f} "
                  f"{np.sqrt((dr ** 2).mean()):12.5f}")

    if rip is not None:
        keep = ripple_retention(rip[0], rip[1])
        print("\nDid the imposed ripple survive relaxation?")
        print(f"  {'run':>9} {'A imposed nm':>13} {'A relaxed nm':>13} "
              f"{'retained':>9}")
        a_in = np.array([float(np.ptp(s.positions[:, 2])) for s in rip[0]])
        a_out = np.array([float(np.ptp(s.positions[:, 2])) for s in rip[1]])
        for i, f in enumerate(keep):
            print(f"  ripple {i:02d} {0.5 * (a_in[i] - a_in[0]):13.4f} "
                  f"{0.5 * (a_out[i] - a_out[0]):13.4f} {100 * f:8.1f}%")
        art["ripple"] = (0.5 * (a_in - a_in[0]), 0.5 * (a_out - a_out[0]))
        art["shape_in"] = rip[0][-1]
        art["shape_out"] = rip[1][-1]
        worst, at, deepest = worst_retention(keep)
        if worst < 0.8:
            ripple_ok = False
            print(f"\n  *** The ripple route is NOT usable for {name}: only "
                  f"{100 * worst:.0f}% survived at\n      ripple {at:02d}, its "
                  f"worst configuration, and {100 * deepest:.0f}% at the "
                  f"deepest amplitude. The isometric construction shortens the cell to "
                  "the\n      ripple's projected length, so flattening costs "
                  "in-plane compression and\n      saves bending. When the "
                  "sheet is in-plane soft and bending stiff, that\n      "
                  "trade favours flat, and the relaxed structures are flat "
                  "sheets under\n      uniaxial strain wearing the labels of "
                  "ripples. Any coefficient fitted to\n      them is "
                  "meaningless. Use the tube route, which cannot flatten, or "
                  "impose\n      the ripple at a longer wavelength so less "
                  "cell shortening is needed.")
        else:
            ripple_ok = True
    else:
        ripple_ok = False

    # ---------------------------------------------------- 3. elasticity
    if rip is not None and tub is not None:
        e_flat = rip[2][0] / rip[0][0].n_atoms
        apa = abs(cross2(sheet.cell[0, :2],
                         sheet.cell[1, :2])) / sheet.n_atoms
        print(f"\nStrain energy against 1/R^2  "
              f"(flat {e_flat:.6f} eV/atom, {apa:.6f} nm^2/atom):")
        print(f"  {'(n,m)':>9} {'R nm':>7} {'E_strain meV/at':>16} "
              f"{'E_s R^2':>9} {'D eV':>7}")
        Ds = []
        for c, E, st in zip(cells, tub[2], tub[1]):
            es = E / st.n_atoms - e_flat
            D = 2 * es * c.radius ** 2 / apa
            Ds.append(D)
            print(f"  {f'({c.n},{c.m})':>9} {c.radius:7.4f} {1000 * es:16.4f} "
                  f"{es * c.radius ** 2:9.6f} {D:7.4f}")
        print(f"  bending modulus D = {np.mean(Ds):.3f} +- {np.std(Ds):.3f} eV"
              "   (a charge-free check on the tube geometry)")
        art["bending"] = (
            np.array([c.radius for c in cells]),
            np.array([1000 * (E / st.n_atoms - e_flat)
                      for E, st in zip(tub[2], tub[1])]),
            float(np.mean(Ds)), float(np.std(Ds)))

    # ------------------------------------------------- 4. THE RESULT
    # Everything above this point is a check on the geometry and the
    # energetics; everything below it is a diagnostic. This is the only
    # number here that is an observable, and the only one checked against
    # anything outside the package.
    dens = (density_route(name, cfg, base, cells,
                          profile_bins=240 if figdir else 0)
            if want_density else None)
    if dens is None:
        print("\n*** No result: the flexovoltage needs the charge densities, "
              "and --density was\n    not given. Everything below is a "
              "diagnostic, not a coefficient.")
    else:
        art["routes"] = art.get("routes", []) + [
            ("density moment", dens["curvatures"], dens["polarizations"],
             dens["slope"], dens["cubic"])]
        art["coefficients"] = art.get("coefficients", {})
        art["coefficients"]["density moment, tube"] = -2 * dens["slope"]
        # A dict, not a tuple: this is unpacked by name at the far end of
        # the file, and positional indices into it have already gone wrong
        # once when a field was added in the middle.
        art["density_profiles"] = dict(
            profiles=dens["profiles"], log_profiles=dens["log_profiles"],
            shells=dens["shells"], labels=dens["labels"])

    # ----------------------------------- 5. the point-charge probe (diagnostic)
    monatomic = cfg["charges"] is None
    if monatomic:
        print(f"\n{name} is monatomic: a per-element charge model gives every "
              "atom the same\ncharge, neutrality forces it to zero, and so is "
              "the polarization -- identically,\nat every radius. No choice of "
              "charge rescues it. The charge-density route below\nneeds no "
              "charges at all and is the only one that works here.")
    scheme = fx.NeighbourShell(cfg["center"], cfg["shell"], cutoff=cfg["cutoff"])
    amps = np.array([0.5 * (s.positions[:, 2].max() - s.positions[:, 2].min())
                     for s in rip[0]])
    amps = amps - amps[0]

    def tube_probe(model, idx):
        """The point-charge probe on one charge model and one geometry.

        Tubes only. The ripple route used to produce a second number here,
        by fitting a harmonic ansatz to the rippled configurations; that
        path is retired, and split out to
        https://github.com/triphysics/flexo2d-fem, because the construction
        collapses for two of the three materials and the coefficient it
        produced was not the observable. Ripple *survival* is still measured
        above, because that measurement is what caught the collapse.
        """
        return fx.tube_flexo(fx.TubeSeries(tubes=tub[idx], cells=cells,
                                           sheet=sheet), model, scheme)

    models = {}
    bader = None
    bader_tag = None
    if not monatomic:
        bader = fx.REFERENCE_CHARGE_SETS[cfg["charges"]]
        bader_tag = f"Bader {cfg['charges']}"
        models[bader_tag] = fx.FixedCharges(bader)

    # ------------------------------------- 5a. Born charges, if available
    # The LEPSILON run may sit beside the deformation sets or beside the
    # material's own POSCAR; both layouts are in use.
    bec_dir = next(
        (d for d in (os.path.join(base, "BEC"),
                     os.path.join(HERE, name, "BEC"))
         if os.path.exists(os.path.join(d, "OUTCAR"))),
        os.path.join(base, "BEC"))
    bec = os.path.join(bec_dir, "OUTCAR")
    born = None
    if os.path.exists(bec):
        flat = fx.read_poscar(os.path.join(bec_dir, "POSCAR"))
        per_atom = fx.read_born_charges(bec)
        print(f"\nBorn effective charges from {os.path.relpath(bec, HERE)}:")
        print(f"  {'atom':>6} {'Z*_xx':>9} {'Z*_yy':>9} {'Z*_zz':>9} "
              f"{'Z*_yz':>9} {'Z*_xz':>9} {'Z*_xy':>9}")
        for i, (el, t) in enumerate(zip(flat.species, per_atom)):
            print(f"  {f'{i} {el}':>6} {t[0,0]:9.4f} {t[1,1]:9.4f} "
                  f"{t[2,2]:9.4f} {t[1,2]:9.4f} {t[0,2]:9.4f} {t[0,1]:9.4f}")
        try:
            z = fx.born_charges_by_species(bec, flat.species)
        except ValueError as exc:
            z = None
            print("  not reducible to one tensor per element:\n    "
                  + str(exc).split(": ", 1)[-1].replace("\n", "\n    "))
        try:
            eps = fx.read_dielectric_tensor(bec)
            print(f"  dielectric tensor {eps[0, 0]:.4f} (in-plane), "
                  f"{eps[2, 2]:.4f} (normal) -- diluted by the vacuum in the "
                  f"box,\n    so a box-to-box check only, not a material "
                  f"constant")
        except ValueError:
            pass
        try:
            piezo = fx.read_piezoelectric_tensor(bec)
            area = abs(cross2(flat.cell[0, :2], flat.cell[1, :2]))
            print(f"  clamped-ion piezoelectric e_11 = {piezo[1, 0]:.4f} "
                  f"e.Ang = {piezo[1, 0] / (10 * area):.4f} e/nm of sheet"
                  f"\n    (electronic only; the ionic part needs IBRION = 6, "
                  f"so this is not the total)")
        except ValueError:
            pass
        if z is not None:
            try:
                born = fx.BornCharges(z, normal_species=cfg["normal_species"])
                models["Born tensor"] = born
                art["born_pairs"] = dict(born.pairs)
                print("  reduces to (Z_parallel, Z_perp) per element: "
                      + ", ".join(f"{k} ({a:+.4f}, {b:+.4f})"
                                  for k, (a, b) in born.pairs.items()))
            except ValueError as exc:
                print("  not usable as a BornCharges model:\n    "
                      + str(exc).replace("\n", "\n    "))
    else:
        print(f"\nNo LEPSILON run at {os.path.relpath(bec, HERE)}, so the "
              "charges below are a\nBader partition, which is not a "
              "polarization response. Run the flat primitive\ncell with "
              "LEPSILON = .TRUE. to get the charges that are.")

    # ------------------------------------- 5b. the probe, tabulated
    table = {}
    if models:
        print("\nRigid point-charge probe, both routes, both geometries "
              "-- NOT the coefficient.")
        print("  It carries the flat cell's charges onto the bent one, so "
              "it sees neither the\n  electronic response nor the curved "
              "geometry. For h-BN it comes out at +0.27 nV.m\n  where the "
              "truth is -0.20. Read it as a sensitive fingerprint of the "
              "relaxed\n  geometry, which is what it is good for.")
        print(f"  {'charges':<22}{'geometry':<15}{'probe (e)':>14}"
              f"{'phi (nV.m)':>13}")
        for tag, model in models.items():
            for which, idx in (("as generated", 0), ("DFT relaxed", 1)):
                t = tube_probe(model, idx)
                table[(tag, which)] = t
                if which == "DFT relaxed":
                    # Short name: it is a direct label on the figure, and the
                    # colour slot keys off "Bader" / "Born" / "density".
                    art.setdefault("routes", []).append(
                        (tag.split()[0], np.asarray(t.curvatures),
                         np.asarray(t.polarizations), t.f_curvature))
                art.setdefault("coefficients", {})[
                    f"{tag}, {which}, tube"] = t.f_modes_convention
                phi = t.f_curvature * fx.units.FLEXOVOLTAGE_PER_E
                print(f"  {tag:<22}{which:<15}{t.f_modes_convention:>14.6e}"
                      f"{phi:>13.4f}")

    if bader_tag is not None:
        t0 = table[(bader_tag, "as generated")]
        t1 = table[(bader_tag, "DFT relaxed")]
        pr = np.array(t1.polarizations) * np.array(t1.radii)
        print(f"\n  internal relaxation moves the probe by "
              f"{100 * (t1.f_modes_convention / t0.f_modes_convention - 1):+.1f}%"
              f" -- which is why it is a useful geometry test")
        print(f"  fit: free intercept {t1.intercept:+.2e} e/nm, spread of "
              f"P_r*R {100 * (pr.max() - pr.min()) / abs(pr.mean()):.2f}%")
        art["bader"] = fx.REFERENCE_CHARGE_SETS[cfg["charges"]]

    if dens is not None and ("Born tensor", "DFT relaxed") in table:
        t_born = table[("Born tensor", "DFT relaxed")]
        c = np.array(t_born.curvatures)
        rigid = float(np.dot(c, np.array(t_born.polarizations)) / np.dot(c, c))
        phi_d = dens["slope"] * fx.units.FLEXOVOLTAGE_PER_E
        phi_b = rigid * fx.units.FLEXOVOLTAGE_PER_E
        print(f"\n  In flexovoltage units: density {phi_d:+.4f} nV.m, "
              f"rigid-ion Born {phi_b:+.4f} nV.m")
        print(f"  ratio {dens['slope'] / rigid:+.2f}. Do NOT read the Born "
              f"number as the lattice-mediated\n  term of the standard "
              f"decomposition -- for h-BN it comes out +0.27 nV.m where the "
              f"true\n  total is -0.20 and the published lattice-mediated "
              f"part is -0.16. A rigid Born tensor\n  carried onto a bent "
              f"tube is a geometric diagnostic, not a term in the response.")

    if born is not None and not monatomic and bader_tag is not None:
        # Compare the two charge models on whichever route survived. The
        # ripple one is nan wherever the imposed ripple relaxed away, and
        # that is exactly the material for which the comparison is most
        # interesting, so falling back to the tube is not a convenience.
        t_born = table[("Born tensor", "DFT relaxed")]
        route = "tube"
        a, b = t1.f_modes_convention, t_born.f_modes_convention
        rel = "smaller" if abs(b) < abs(a) else "larger"
        print(f"\n  Born vs Bader, on the {route} route: the probe is "
              f"{max(abs(a), abs(b)) / min(abs(a), abs(b)):.2f}x {rel} with "
              f"Born charges\n  ({a:+.4e} e Bader, {b:+.4e} e Born). Bending "
              f"displaces atoms along the local\n  normal, so it couples "
              f"through Z*_perp, and for this material that is far below "
              f"the\n  formal or Bader charge. A tube's radial polarization "
              f"scales with Z*_perp exactly --\n  the in-plane Born charge "
              f"does not enter it at all.")
        if a * b < 0:
            print("\n  *** The two charge models disagree on the SIGN, not "
                  "just the size. That is not\n      a numerical accident: "
                  "Z*_perp here has the opposite sign to the nominal and "
                  "Bader\n      charge of the same atom -- an anomalous Born "
                  "charge. A Bader partition cannot\n      produce a sign "
                  "the static charge does not have, so it cannot represent "
                  "this\n      material's bending response at all, and the "
                  "Born number is the one to quote.")

    if figdir:
        draw(name, art, figdir, theme)


def draw(name: str, art: dict, figdir: str, theme: str = "light") -> None:
    """Write the figures for one material from what `analyse` gathered.

    Importing matplotlib here and not at the top keeps the rest of the script
    runnable without it, which matters on the machines where the DFT runs.
    """
    import matplotlib
    matplotlib.use("Agg")
    from flexo2d import plots

    os.makedirs(figdir, exist_ok=True)
    made = []

    def out(fig, stem):
        made.append(plots.save(fig, os.path.join(figdir, f"{name}_{stem}.png")))

    if "ripple" in art:
        a_in, a_out = art["ripple"]
        out(plots.ripple_retention(a_in, a_out, name=name, theme=theme),
            "ripple_retention")
    if "bending" in art:
        R, es, D, sd = art["bending"]
        out(plots.bending_modulus(R, es, modulus=D, spread=sd, name=name,
                                  theme=theme), "bending")
    if art.get("routes"):
        routes = [plots.Route(label=r[0], curvatures=r[1], polarizations=r[2],
                              slope=r[3], cubic=(r[4] if len(r) > 4 else 0.0))
                  for r in art["routes"]]
        out(plots.polarization(routes, name=name, theme=theme), "polarization")
    if "born_pairs" in art:
        out(plots.born_charges(art["born_pairs"], reference=art.get("bader"),
                               name=name, theme=theme), "born_charges")
    if art.get("coefficients"):
        out(plots.coefficients(art["coefficients"], name=name, theme=theme),
            "f3131")
    if "shape_in" in art or "tube" in art:
        out(plots.shapes(ripple_in=art.get("shape_in"),
                         ripple_out=art.get("shape_out"),
                         tube=art.get("tube"), name=name, theme=theme),
            "geometry")
    dp = art.get("density_profiles")
    if dp and dp["profiles"]:
        out(plots.density_profile(dp["profiles"], dp["log_profiles"],
                                  shells=dp["shells"], labels=dp["labels"],
                                  name=name, theme=theme),
            "density_profile")
    print(f"\n{len(made)} figures written to "
          f"{os.path.relpath(figdir, HERE)}/:")
    for m in made:
        print(f"  {os.path.basename(m)}")


def _run_dir(path: str) -> str:
    """The directory to read a tube's grids from.

    The relaxed runs put a static `LVHAR` re-run in `scf/`, which has both a
    CHGCAR and a LOCPOT; the parent relaxation directory has only a CHGCAR,
    written at the last ionic step. Prefer `scf/` when it is complete, so the
    density and the potential come from the *same* SCF -- pairing the parent's
    CHGCAR with the child's LOCPOT would compare two different calculations
    and the 0.1 % agreement that comes out of it would mean nothing.
    """
    scf = os.path.join(path, "scf")
    if all(os.path.exists(os.path.join(scf, f))
           for f in ("CHGCAR", "LOCPOT", "POTCAR")):
        return scf
    # No `scf/`, or an incomplete one. Where `LVHAR` was set in the
    # relaxation itself -- which is how the WSe2 and SnS2 sets were run --
    # the parent directory's LOCPOT is written at the last ionic step, from
    # the same SCF as the CONTCAR, so it needs no re-run to be consistent.
    return path


def _grids(path: str) -> tuple[str | None, str | None]:
    """The CHGCAR and LOCPOT to read a tube from, either of which may be None.

    Both come from the same directory, which is the point: pairing one run's
    density with another's potential would compare two calculations and the
    0.1 % agreement that came out of it would mean nothing. Returning
    ``(None, None)`` means there is nothing to read.
    """
    p = _run_dir(path)
    if not os.path.exists(os.path.join(p, "POTCAR")):
        return None, None
    out = []
    for f in ("CHGCAR", "LOCPOT"):
        q = os.path.join(p, f)
        out.append(q if os.path.exists(q) and os.path.getsize(q) else None)
    return tuple(out)


def _has_grid(path: str) -> bool:
    """Whether a run has either grid, so there is an observable to measure.

    The density route is primary and the ``LVHAR`` potential is its
    cross-check, but the potential measures the same step on its own -- it is
    what VASP already solved Poisson's equation for. A set that came back
    with only LOCPOTs is therefore a complete measurement with no
    cross-check, not an unfinished one.
    """
    return any(_grids(path))


def _wall_series(paths, labels):
    """(kappa, p_log, p_locpot, rows) for a list of finished VASP runs.

    Two observables per run, from the same SCF: Poisson's equation applied to
    the CHGCAR, and the step read off the ``LVHAR`` LOCPOT. They are not
    independent physics -- both are the electrostatics of the same density --
    but they are independent *code*, and the pseudo-density route has to
    reconstruct what VASP's potential already knows. Where they disagree, the
    disagreement is the measurement error, which is why both are printed.
    """
    ks, ps, pls, rows = [], [], [], []
    for raw, lab in zip(paths, labels):
        p = _run_dir(raw)
        chg, lp = _grids(raw)
        if chg is None and lp is None:
            raise FileNotFoundError(
                f"{p}: neither a CHGCAR nor a LOCPOT -- nothing to measure")
        zval = fx.read_zval(os.path.join(p, "POTCAR"))
        row = dict(label=lab, p_loc=None, phi_loc=float("nan"),
                   flat=float("nan"), grid=float("nan"), dxy=float("nan"),
                   source="density")
        m = None
        if chg is not None:
            st, grid = fx.read_chgcar(chg, pbc=TUBE_PBC)
            m = fx.radial_moment(st, grid, zval)
            del grid
            if abs(m.net_charge) > 1e-4:
                warnings.warn(f"{p}: net charge {m.net_charge:+.2e} e -- the "
                              "CHGCAR and the POTCAR disagree",
                              RuntimeWarning, stacklevel=2)
            row.update(
                radius=m.radius, kappa=1.0 / m.radius,
                p_log=m.polarization_log, dV=m.potential_step,
                phi=m.flexovoltage,
                grid=abs(m.log_grid_error) / abs(m.log_moment),
                dxy=float(np.linalg.norm(m.in_plane_dipole)) / abs(m.moment))
        if lp is not None:
            st2, pot = fx.read_locpot(lp, pbc=TUBE_PBC)
            step = fx.potential_step(st2, pot, zval=zval)
            del pot
            # p = eps0 * dV in both routes, so dividing the LOCPOT's step by
            # the same constant the density route multiplies by puts the two
            # in one unit with no eps0 bookkeeping duplicated.
            row.update(p_loc=step.step / fx.units.FLEXOVOLTAGE_PER_E,
                       phi_loc=step.flexovoltage,
                       flat=max(step.inner_flatness, step.outer_flatness)
                       / abs(step.step))
            if m is None:
                # No density on disk, so the LVHAR potential is not a
                # cross-check here -- it is the measurement. Fitting it in
                # the primary column and blanking the cross-check column is
                # what keeps the printed comparison honest.
                row.update(radius=step.wall_radius,
                           kappa=1.0 / step.wall_radius,
                           p_log=row["p_loc"], dV=step.step,
                           phi=step.flexovoltage, phi_loc=float("nan"),
                           source="LVHAR")
        ks.append(row["kappa"])
        ps.append(row["p_log"])
        pls.append(row["p_loc"])
        rows.append(row)
    return np.array(ks), np.array(ps), pls, rows


def _odd_fit(k, p):
    """Intercept of p = a/R + c/R^3, in nV.m, plus the fit's diagnostics.

    p must be odd in curvature: bending up and bending down are the same
    structure seen from the other side. A free constant would be fitting a
    symmetry-forbidden term; the allowed correction is cubic.
    """
    k, p = np.asarray(k, float), np.asarray(p, float)
    slope = float(k @ p / (k @ k))
    if len(k) < 3:
        return slope * fx.units.FLEXOVOLTAGE_PER_E, 0.0, 0.0, 0.0
    X = np.vstack([k, k ** 3]).T
    a, c = (float(v) for v in np.linalg.lstsq(X, p, rcond=None)[0])
    resid = float(np.abs(p - X @ np.array([a, c])).max())
    loo = [float(np.linalg.lstsq(np.delete(X, i, 0), np.delete(p, i),
                                 rcond=None)[0][0])
           for i in range(len(k))]
    spread = (max(loo) - min(loo)) / abs(a)
    return (a * fx.units.FLEXOVOLTAGE_PER_E, c, resid, spread)


#: How flat the vacuum region has to be, as a fraction of the potential step,
#: before the step counts as measured. Chosen from what the good sets do: the
#: h-BN, MoS2 and graphene series all reach <=2.7% at their tightest tube and
#: <=0.1% at their loosest, and phosphorene's zigzag set reaches 4% from its
#: third tube on. Its armchair set sits at 79-140% on four of six, which is
#: not a worse measurement of the same thing -- it is the absence of a step
#: to measure.
PLATEAU_LIMIT = 0.20


def _print_sources(rows) -> None:
    """Say which observable the primary column is, when it is not the density.

    The two routes agree to 0.17 % on h-BN, so substituting one for the other
    costs little -- but it costs the cross-check, and a series with no
    cross-check must not print like one that has it. A series that *mixes*
    the two is worse than either: the fit would run across two observables,
    and the leave-one-out spread would quietly absorb their difference.
    """
    kinds = {r.get("source", "density") for r in rows}
    if kinds == {"density"}:
        return
    if len(kinds) > 1:
        n = sum(1 for r in rows if r.get("source") == "LVHAR")
        print(f"  !! this series MIXES observables -- {len(rows) - n} tube(s) "
              f"measured from the density and\n     {n} from the LVHAR "
              f"potential. The fit below runs across both, so its intercept "
              f"and\n     its leave-one-out spread are not comparable with "
              f"the other sets. Fetch the\n     missing CHGCARs, or drop the "
              f"odd tubes, before reading this as a result.")
        return
    print(f"  measured from the LVHAR potential throughout: no CHGCAR on "
          f"disk for these runs,\n  so the 'phi' column IS the LOCPOT route "
          f"and there is no second observable to\n  cross-check it against. "
          f"On h-BN, where both exist, the two agree to 0.17 %.")


def _print_series(title, ks, rows, phi0, phi0_loc, c, resid, spread):
    print(f"\n{title}  ({len(rows)} tubes)")
    print(f"  {'(n,m)':>9} {'R (nm)':>8} {'kappa':>7} {'dV (V)':>9} "
          f"{'phi':>9} {'phi_LOCPOT':>11} {'plateau':>8} {'grid':>8} {'|Dxy|':>8}")
    for r in rows:
        loc = (f"{r['phi_loc']:+11.4f}" if np.isfinite(r["phi_loc"])
               else f"{'--':>11}")
        flat = (f"{r['flat']:8.1%}" if np.isfinite(r["flat"])
                else f"{'--':>8}")
        grid = (f"{r['grid']:8.1e}" if np.isfinite(r["grid"])
                else f"{'--':>8}")
        dxy = (f"{r['dxy']:8.1e}" if np.isfinite(r["dxy"])
               else f"{'--':>8}")
        print(f"  {r['label']:>9} {r['radius']:8.4f} {r['kappa']:7.4f} "
              f"{r['dV']:+9.4f} {r['phi']:+9.4f} {loc} "
              f"{flat} {grid} {dxy}")
    _print_sources(rows)
    phis = np.array([r["phi"] for r in rows])
    print(f"  raw phi drifts {100 * (phis.max() - phis.min()) / abs(phis.mean()):.1f}% "
          f"across the series, so the extrapolation is doing the work")
    print(f"  odd fit p = a/R + c/R^3: c = {c:+.3e}, max resid {resid:.1e} e/nm, "
          f"leave-one-out spread on the intercept {spread:.1%}")
    print(f"  -> phi(kappa->0) = {phi0:+.4f} nV.m", end="")
    if np.isfinite(phi0_loc) and phi0_loc:
        print(f"   [LOCPOT route {phi0_loc:+.4f}, "
              f"{100 * (phi0_loc / phi0 - 1):+.1f}%]")
    else:
        print()

    # The plateau is the fraction of the potential step by which the vacuum
    # region fails to be flat. If it is not small the step is not a step, and
    # the intercept above is a number fitted to an ill-defined observable.
    # This is the diagnostic that distinguishes "we disagree with the
    # reference" from "we did not measure anything", and it has to be stated
    # rather than left for a reader to notice in a column.
    flats = np.array([r["flat"] for r in rows if np.isfinite(r["flat"])])
    if flats.size:
        bad = flats[flats > PLATEAU_LIMIT]
        if bad.size > flats.size / 2:
            print(f"  !! the vacuum plateau exceeds {PLATEAU_LIMIT:.0%} of "
                  f"the step in {bad.size} of {flats.size} tubes "
                  f"(worst {flats.max():.0%}).\n"
                  f"     The potential step is not well defined on those, so "
                  f"treat this intercept as\n"
                  f"     UNRESOLVED rather than as a disagreement with the "
                  f"reference.")
        elif bad.size:
            print(f"  note: {bad.size} of {flats.size} tubes have a plateau "
                  f"above {PLATEAU_LIMIT:.0%} (worst {flats.max():.0%}); "
                  f"check\n        the intercept against dropping them")


def clamped_route(name: str, cfg: dict) -> None:
    """The clamped-ion flexovoltage, and the decomposition it completes.

    One SCF per tube on the geometry exactly as rolled. The rigid roll is the
    affine plate map, which is what the clamped-ion coefficient is defined
    against, so no subtraction is needed to get this number -- only the
    curvature extrapolation every route here needs.

    Where the relaxed series is also on disk, the lattice-mediated part
    follows by subtraction, and *that* is the comparison worth making: the
    total alone cannot say which half of a discrepancy against the reference
    is ours.
    """
    material = cfg.get("material", name)
    base = os.path.join(HERE, material, "dft")
    ci_dir = os.path.join(base, cfg["subdir"])
    labels = [f"({n},{m})" for n, m in cfg["chiralities"]]
    paths = [os.path.join(ci_dir, f"{i:02d}.vasp")
             for i in range(len(labels))]
    have = [(p, l) for p, l in zip(paths, labels) if _has_grid(p)]
    print("=" * 78)
    print(f"{name}: clamped ion")
    if len(have) < 2:
        print(f"  {len(have)} of {len(paths)} runs finished under "
              f"{os.path.relpath(ci_dir, HERE)}/ -- need at least 2. "
              f"Write the inputs with generate_ci_sets.py and run them.")
        return
    if len(have) < len(paths):
        print(f"  note: {len(have)} of {len(paths)} runs present")
    print(f"  reading {len(have)} charge/potential grids; these are large")
    ks, ps, pls, rows = _wall_series([p for p, _ in have], [l for _, l in have])
    phi0, c, resid, spread = _odd_fit(ks, ps)
    phi0_loc = (_odd_fit(ks, pls)[0] if all(v is not None for v in pls)
                else float("nan"))
    _print_series("clamped ion (rolled geometry, nothing relaxed)",
                  ks, rows, phi0, phi0_loc, c, resid, spread)

    # Keyed by the *set*, falling back to the material. For graphene the two
    # are the same, so `material` was enough. For phosphorene they are not:
    # the published split is direction-dependent -- in GGA +0.2495 zigzag
    # against +0.0372 armchair, a factor of 6.7 (and in the LDA table of the
    # main text a factor of 18, opposite in sign) --
    # so resolving the armchair set through `material` would compare it with
    # the zigzag row, which is how this first printed "-86%" against a value
    # that was never the right one.
    split = PUBLISHED_SPLIT.get(name, PUBLISHED_SPLIT.get(material))
    if split is None:
        return
    ci_pub, lm_pub = split
    print(f"\n  published clamped ion {ci_pub:+.4f} nV.m "
          f"(Springolo, Royo & Stengel, supplement Table 5, GGA)\n"
          f"  -- we are {100 * (phi0 / ci_pub - 1):+.1f}%")
    # The main text's Table I is LDA. Printed alongside because it is what a
    # reader looks up, and because the gap between the two IS the functional
    # difference -- which is of the same size as our disagreement, so leaving
    # it out invites exactly the mistake this project made for months.
    lda = PUBLISHED_SPLIT_LDA.get(name, PUBLISHED_SPLIT_LDA.get(material))
    if lda is not None and lda[0] != ci_pub:
        print(f"     (for reference, the LDA value of Table I in the main "
              f"text is {lda[0]:+.4f},\n      which would make us "
              f"{100 * (phi0 / lda[0] - 1):+.1f}% -- that gap is the "
              f"functional, not us)")

    # A prediction keyed by a set name that has since been retired still
    # belongs to the set that absorbed it -- see RETIRED_SET_NAMES.
    pre = PREREGISTERED.get(name) or next(
        (PREREGISTERED[k] for k, v in RETIRED_SET_NAMES.items()
         if v == name and k in PREREGISTERED), None)
    if pre:
        print(f"\n  pre-registered before this set was run:\n  "
              f"{pre['what']}")
        for val, label in pre["hypotheses"]:
            d = phi0 - val
            print(f"    {val:+.4f}  {label}\n"
                  f"              -> measured {phi0:+.4f}, off by "
                  f"{d:+.4f} nV.m ({100 * abs(d / val):.1f}% of it)")
        best = min(pre["hypotheses"], key=lambda h: abs(phi0 - h[0]))
        rest = min((h for h in pre["hypotheses"] if h is not best),
                   key=lambda h: abs(phi0 - h[0]))
        margin = abs(phi0 - rest[0]) - abs(phi0 - best[0])
        print(f"  nearest: {best[0]:+.4f}, by {margin:+.4f} nV.m over the "
              f"next. Read that against this\n  set's own leave-one-out "
              f"spread and its two-observable gap above -- a margin inside\n"
              f"  those decides nothing.")

    if cfg.get("relaxed") is None:
        if lm_pub == 0.0:
            print(f"  this material has no lattice-mediated part: its Born "
                  f"charges vanish by symmetry,\n  so the published total "
                  f"{ci_pub + lm_pub:+.4f} *is* the clamped-ion value and "
                  f"there is nothing to\n  relax. A disagreement here is "
                  f"electronic and cannot be blamed on the ions.")
        return

    ok = roll_control(name, cfg, base)
    rel_dir = os.path.join(base, cfg["relaxed"])
    drop = set(cfg.get("drop_relaxed", ()))
    rpaths = [(os.path.join(rel_dir, f"{i:02d}.vasp"), l)
              for i, l in enumerate(labels) if i not in drop]
    rhave = [(p, l) for p, l in rpaths if _has_grid(p)]
    if len(rhave) < 2:
        print(f"  no relaxed series under {os.path.relpath(rel_dir, HERE)}/, "
              f"so no decomposition")
        return
    if drop:
        print(f"\n  dropping relaxed tube(s) "
              f"{', '.join(labels[i] for i in sorted(drop))} -- see "
              f"CLAMPED_SETS for why")
    print(f"  reading {len(rhave)} more grids for the relaxed total")
    rk, rp, rpl, rrows = _wall_series([p for p, _ in rhave],
                                      [l for _, l in rhave])
    tot, rc, rres, rspread = _odd_fit(rk, rp)
    tot_loc = (_odd_fit(rk, rpl)[0] if all(v is not None for v in rpl)
               else float("nan"))
    _print_series("relaxed (the total)", rk, rrows, tot, tot_loc,
                  rc, rres, rspread)
    used = {os.path.basename(_run_dir(p)) for p, _ in rhave}
    if used != {os.path.basename(p) for p, _ in rhave}:
        print(f"  (read from the {'/'.join(sorted(used))}/ subdirector"
              f"{'y' if len(used) == 1 else 'ies'}: a static LVHAR re-run "
              f"with CHGCAR and LOCPOT from one SCF)")

    if ok is False:
        print(f"\n  the decomposition below is printed only so the numbers "
              f"are on record. The roll\n  control says the relaxed series "
              f"is not the same minimum as the reference's, so\n  its "
              f"lattice-mediated term is not a measurement of the published "
              f"one.")
    lm, tot_pub = tot - phi0, ci_pub + lm_pub
    print(f"\n  {'term':<20} {'ours':>9} {'published':>10} {'diff':>8}")
    for lab, got, ref in (("clamped ion", phi0, ci_pub),
                          ("lattice-mediated", lm, lm_pub),
                          ("total", tot, tot_pub)):
        print(f"  {lab:<20} {got:+9.4f} {ref:+10.4f} "
              f"{100 * (got / ref - 1):+7.0f}%"
              + ("   (by subtraction)" if lab.startswith("lattice") else ""))
    print(f"  clamped-ion share of the total: ours {100 * phi0 / tot:.0f}%, "
          f"published {100 * ci_pub / tot_pub:.0f}%")



#: How far apart two relaxations of the same tube may leave the ions before
#: they stop being two measurements of one minimum.
#:
#: `EDIFFG = -5E-03` stops each run when every force is under 5 meV/A, which
#: leaves the ions roughly 0.005 A from the true minimum along a stiff mode
#: and further along a soft one. Two runs stopping independently can
#: therefore differ by about that much and still be the same structure --
#: so agreement at 0.005 A is the pass, and the generator's MANIFEST puts
#: the fail at 0.05 A, an order of magnitude up and well below the 0.15 A
#: that a real 1T' dimerization moves atoms by.
SEED_SAME_BASIN_A = 0.005
SEED_TWO_BASINS_A = 0.05


def roll_control(name: str, cfg: dict, base: str) -> bool | None:
    """Did the MLIP-seeded relaxation find the same minimum as the rigid roll?

    The seeded series is only a measurement of the published quantity if the
    DFT converges to the same structure from either starting point. The
    failure mode is not imprecision in the MLIP -- the DFT fixes that -- but
    the MLIP preferring a *different basin*, after which the DFT relaxes
    faithfully into it and reports a perfectly converged answer for a
    structure the reference never computed. No convergence log can show this.

    One extra relaxation per material, on the tightest tube, started from the
    roll, is what separates the two. Returns True for one basin, False for
    two, and None when there is no control to read.

    The displacement is split into radial and axial parts because they mean
    different things. A tube's breathing mode is soft, so two runs can stop
    at slightly different radii and agree about the structure; that shows up
    as a *uniform radial* offset. A basin change -- a Peierls dimerization
    being the case to worry about for 1T-SnS2 -- rearranges neighbours within
    the wall, which appears in the axial and azimuthal parts. Reporting only
    a norm would make the harmless case and the fatal one look alike.
    """
    rel = cfg.get("relaxed")
    if rel is None:
        return None
    i = 0           # generate_ci_sets.ROLL_CONTROL_INDEX
    ctl = os.path.join(base, f"{rel}_roll_control", f"{i:02d}.vasp")
    seed = os.path.join(base, rel, f"{i:02d}.vasp")
    prov = os.path.join(base, rel, "PROVENANCE.md")
    if not os.path.exists(prov):
        return None     # the series was not seeded; there is nothing to control
    if i in set(cfg.get("drop_relaxed", ())):
        print(f"\n  !! tube {i} is dropped from the relaxed series, but it is "
              f"the one the roll\n     control was run on, so the control "
              f"cannot be compared with anything.")
        return None
    for p in (ctl, seed):
        if not os.path.exists(os.path.join(p, "CONTCAR")):
            print(f"\n  the relaxed series is MLIP-seeded "
                  f"({os.path.relpath(prov, HERE)}) and its roll control at"
                  f"\n  {os.path.relpath(ctl, HERE)}/ has not been run. "
                  f"Until it is, the series below\n  is provisional: it "
                  f"would look identical if the MLIP had chosen another basin.")
            return None
    a = fx.read_poscar(os.path.join(ctl, "CONTCAR"))
    b = fx.read_poscar(os.path.join(seed, "CONTCAR"))
    if list(a.species) != list(b.species):
        print(f"\n  !! the roll control and the seeded run are not the same "
              f"tube (different species order)")
        return False
    bad = [p for p in (ctl, seed) if not converged(os.path.join(p, "OUTCAR"))]
    # A displacement between two runs only bounds the basin if both of them
    # actually reached a minimum. An unconverged run sitting 0.002 A away
    # proves nothing: it was still moving.
    if bad:
        print(f"\n  !! {', '.join(os.path.relpath(p, HERE) for p in bad)} did "
              f"not reach the force criterion,\n     so the comparison below "
              f"does not bound anything.")

    inv = np.linalg.inv(a.cell)
    d = (b.positions - a.positions) @ inv
    d[:, 2] -= np.round(d[:, 2])        # the axis is periodic; the other two are not
    d -= d.mean(axis=0)                 # a free rigid translation, not a difference
    dr = 10.0 * (d @ a.cell)            # nm to Angstrom, as the thresholds are
    xy = a.positions[:, :2] - a.positions[:, :2].mean(axis=0)
    rhat = xy / np.linalg.norm(xy, axis=1)[:, None]
    radial = (dr[:, :2] * rhat).sum(axis=1)
    azim = np.sqrt(np.maximum(dr[:, 0] ** 2 + dr[:, 1] ** 2 - radial ** 2, 0.0))
    nrm = np.linalg.norm(dr, axis=1)
    worst = float(nrm.max())
    ea = read_outcar_energy(os.path.join(ctl, "OUTCAR"))
    eb = read_outcar_energy(os.path.join(seed, "OUTCAR"))
    n = len(a.species)

    print(f"\n  rigid-roll control on the seeding, tube {i} "
          f"({n} atoms): {rel}_roll_control/")
    print(f"    {'quantity':<34} {'value':>12}")
    print(f"    {'energy, seeded - from the roll':<34} "
          f"{1000 * (eb - ea):+9.3f} meV   ({1000 * (eb - ea) / n:+.4f} /atom)")
    print(f"    {'max |dr|, rigid translation removed':<34} "
          f"{1000 * worst:9.2f} mA")
    print(f"    {'  of which radial (soft breathing)':<34} "
          f"{1000 * np.abs(radial).max():9.2f} mA")
    print(f"    {'  of which azimuthal':<34} "
          f"{1000 * azim.max():9.2f} mA")
    print(f"    {'  of which axial':<34} "
          f"{1000 * np.abs(dr[:, 2]).max():9.2f} mA")
    if worst <= SEED_SAME_BASIN_A:
        print(f"    -> ONE BASIN: {SEED_SAME_BASIN_A / max(worst, 1e-9):.1f}x "
              f"inside the {1000 * SEED_SAME_BASIN_A:.0f} mA that EDIFFG itself "
              f"leaves, so the\n       seeded series measures the same minimum "
              f"the slow route would have.")
        return True
    if worst >= SEED_TWO_BASINS_A:
        print(f"    -> TWO BASINS: {1000 * worst:.0f} mA exceeds the "
              f"{1000 * SEED_TWO_BASINS_A:.0f} mA fail threshold. **The seeded "
              f"series is\n       VOID.** Rewrite it from the rolls with "
              f"`generate_ci_sets.py --only {name} --force`\n       and run it "
              f"the slow way; do not read the relaxed total below.")
        return False
    print(f"    -> INCONCLUSIVE: {1000 * worst:.0f} mA sits between the "
          f"{1000 * SEED_SAME_BASIN_A:.0f} mA pass and the "
          f"{1000 * SEED_TWO_BASINS_A:.0f} mA fail.\n       If it is mostly "
          f"radial it is the breathing mode and harmless; tighten EDIFFG on\n"
          f"       both runs to settle it.")
    return None


#: Flat-sheet residual strain already recorded, for the comparison that is
#: the whole reason a lattice scan is run at all. h-BN's sheet is the known
#: bad case: a = 2.504 A sits ~0.27 % below its PBE equilibrium and leaves a
#: constant biaxial tension that every tube rolled from it inherits, and a
#: strain that does not vanish as kappa -> 0 survives the extrapolation.
#:
#: Quoted in N/m, not kB. VASP's kB is force per *whole cell volume*, vacuum
#: included, so a kB figure for a 2D sheet is a property of the box: h-BN's
#: +4.83 kB in a c = 20 A cell is +0.966 N/m, and the same tension in a
#: c = 15 A cell would print as +6.44 kB.
RECORDED_SHEET_STRAIN = {
    # Measured directly, in examples/hBN/dft/lattice/: 7 static primitive-cell
    # runs at ENCUT 700, VASP 6.4.3, E(a) minimum at 2.51304 A (quartic, 0.005
    # meV residual), sigma_xx = 0 at 2.51237 A. The sheet in use sits at
    # 2.5040 A, so it is COMPRESSED by -0.360 %, carrying -1.234 N/m. The scan
    # validates itself: d(sigma_2D)/d(strain) = +355 N/m against h-BN's
    # literature biaxial E/(1-nu) = 343, +3 %.
    #
    # This supersedes the -0.282 % / -0.966 N/m that used to be recorded here
    # from examples/hBN/dft/ripples/00.vasp, and it is LARGER in magnitude,
    # not smaller -- the opposite of the worry that scan was set up to test.
    # That run reports +4.82844 kB at the same `a`, against the scan's
    # +6.0148 kB; the +1.19 kB gap mixes the 450 eV Pulay stress with a
    # 3.4x coarser b-mesh in a 5*sqrt(3) ripple supercell, and the unrun
    # INCAR_encut450 in the scan directory is what would separate the two.
    # Either way the sheet is more compressed than the old record said.
    "hBN": dict(strain=-0.0036, sigma_Nm=-1.234, encut=700.0,
                where="lattice/ (7 runs, E(a) minimum)"),
    # Measured in examples/MoS2/dft/lattice/: 7 runs at ENCUT 700, VASP
    # 6.4.3, ions relaxed inside each fixed cell. E(a) minimum at 3.18448 A
    # (quartic, 0.000 meV residual) against the sheet's 3.1800 A, so -0.141 %
    # and -0.243 N/m. Pulay stress only -0.05 kB, and the scan validates
    # itself to -5 % against MoS2's literature biaxial modulus.
    #
    # This is the number that killed the strain model: it predicted -0.25 %.
    "MoS2": dict(strain=-0.0014, sigma_Nm=-0.243, encut=700.0,
                 where="lattice/ (7 relaxing runs, E(a) minimum)"),
    # The three sheets that sit essentially AT their own equilibrium, and the
    # reason this table now covers every material rather than the two bad
    # cases. WSe2 and SnS2 were relaxed in this exact setup (PBE, ENCUT 700,
    # ISIF = 4) and their POSCARs came straight out of those runs, internal
    # coordinate included; graphene's was PBE-relaxed elsewhere and lands in
    # the same place. Recorded because the clamped-ion errors sort by this
    # column and by nothing else that has been measured -- see `born_route`.
    "Graphene": dict(strain=+0.00014, sigma_Nm=+0.058, encut=700.0,
                     where="lattice/ (7 runs, E(a) minimum)"),
    # Two axes, and they are strained in opposite directions: a is stretched
    # by +0.034 % and b is compressed by -0.082 %. `strain` is the a axis, to
    # match every other row's "the scan this directory ran"; `strain_worst`
    # is what a comparison across materials has to use, because the question
    # is how far from equilibrium the sheet is, not along which axis.
    "Phosphorene": dict(strain=+0.00034, strain_worst=-0.00082,
                        sigma_Nm=+0.036, encut=700.0,
                        where="lattice/ (a axis; b is -0.082 %)"),
    "WSe2": dict(strain=+0.000008, sigma_Nm=+0.001, encut=700.0,
                 where="lattice/ (7 relaxing runs, E(a) minimum)"),
    "SnS2": dict(strain=+0.000025, sigma_Nm=+0.002, encut=700.0,
                 where="lattice/ (7 relaxing runs, E(a) minimum)"),
}


#: What `d(sigma)/d(strain)` should come out as, keyed by (material, axis).
#:
#: The elastic constant depends on *which scan*, and conflating the two is a
#: real error, not a bookkeeping detail:
#:
#: * `axis = None` -- a biaxial scan, both in-plane axes strained together,
#:   which is the only degree of freedom a hexagonal sheet has. The slope is
#:   the **biaxial modulus** `E_2D / (1 - nu)`. Quoting the uniaxial Young's
#:   modulus here is the mistake that put 0.668 N/m in this project's notes
#:   where the right answer was 0.966.
#: * `axis = 0 or 1` -- one axis strained with the other **held**, which is
#:   what an orthorhombic sheet needs. The slope is then `C_11` (or `C_22`)
#:   `= E_2D / (1 - nu^2)`: neither the Young's modulus nor the biaxial one.
STIFFNESS_2D = {
    ("Graphene", None): 410.0,    # E_2D = 340 N/m, nu = 0.17
    ("hBN", None): 343.0,         # E_2D = 271 N/m, nu = 0.21
    ("MoS2", None): 173.0,        # E_2D = 130 N/m, nu = 0.25
    # Phosphorene is the reason this table is keyed at all: its two in-plane
    # directions differ by a factor of 4. a = 3.30 A is zigzag (stiff),
    # b = 4.62 A is armchair (soft). The armchair figure is corroborated
    # inside this project -- docs/findings.md records 25.3 / 25.8 / 26.5 N/m
    # measured three different ways.
    ("Phosphorene", 0): 105.0,    # C_11, zigzag
    ("Phosphorene", 1): 26.0,     # C_22, armchair
    # Literature estimates, not measurements. They were used to *size* the
    # lattice-scan brackets (see LATTICE_OFFSETS_BY_AXIS in
    # generate_ci_sets.py) so that each scan spans about the same 1.5 meV
    # MoS2's did. The scans measure C themselves, so a measured value that
    # lands near these validates the sizing; one that does not means the
    # bracket was mis-sized, not that the result is wrong.
    ("WSe2", None): 147.0,        # E_2D = 119 N/m, nu = 0.19
    ("SnS2", None): 100.0,        # E_2D =  78 N/m, nu = 0.22
}


def _stiffness(name: str, axis):
    return STIFFNESS_2D.get((name, axis))


def _outcar_encut(path: str) -> float | None:
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "ENCUT  =" in line:
                return float(line.split("=")[1].split()[0])
    return None


def _outcar_stress_kB(path: str) -> np.ndarray | None:
    """The last ``in kB`` line of an OUTCAR, as (xx, yy, zz, xy, yz, zx).

    VASP needs ``ISIF >= 1`` to compute it; a static run with no ISIF set
    may not print it at all, hence the ``None``.
    """
    out = None
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "in kB" in line:
                vals = [float(v) for v in line.split()[2:8]]
                if len(vals) == 6:
                    out = np.array(vals)
    return out


def _ionic_steps(path: str) -> tuple[int, bool] | None:
    """``(n_ionic_steps, converged)`` for an OUTCAR, or None if it never moved.

    ``reached required accuracy`` is VASP's *ionic* convergence message. In the
    static sets it is absent from every good run, so grepping for it there
    flags all of them; in a relaxation its absence is a real failure. Hence the
    None, which says "this run did not relax, do not ask".
    """
    nsw = n = 0
    ok = False
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "NSW    =" in line and not nsw:
                nsw = int(line.split("=")[1].split()[0])
            elif "aborting loop because EDIFF is reached" in line:
                n += 1
            elif "reached required accuracy" in line:
                ok = True
    return None if nsw <= 0 else (n, ok)


def _half_thickness(path: str) -> float:
    """Half the span of the basis along z, in Angstrom, from a POSCAR/CONTCAR.

    For MoS2 this is the S height above the Mo plane -- the free internal
    coordinate the relaxation exists to find. For a flat 2-atom sheet it is
    0.0 and the column is dropped.

    The header is located by finding the ``Direct``/``Cartesian`` line rather
    than by counting, because the species line is optional and ``Selective
    dynamics`` may or may not precede it. Counting lines here is how you get
    an off-by-one that reads a coordinate as a count.
    """
    lines = open(path).read().splitlines()
    cell = _poscar_cell(path)

    def all_ints(s: str) -> bool:
        parts = s.split()
        if not parts:
            return False
        try:
            [int(v) for v in parts]
        except ValueError:
            return False
        return True

    # Find the per-species counts line, which is the only header line whose
    # tokens are all integers: the species line is symbols and the lattice
    # vectors are decimals. Matching on the Direct/Cartesian line instead
    # would be wrong, because a species named "C" is indistinguishable from
    # "Cartesian" on its first letter -- which is exactly how graphene broke
    # the first version of this. Counting fixed offsets is also wrong: the
    # species line is optional and "Selective dynamics" may precede the mode.
    counts = next(i for i in range(5, len(lines)) if all_ints(lines[i]))
    n = sum(int(v) for v in lines[counts].split())
    mode = counts + (2 if lines[counts + 1].strip()[:1].upper() == "S" else 1)
    direct = lines[mode].strip()[:1].upper() in ("D", "")
    z = [float(ln.split()[2]) for ln in lines[mode + 1:mode + 1 + n]]
    if direct:
        z = [v * cell[2, 2] for v in z]
    return 0.5 * (max(z) - min(z))


def _poscar_cell(path: str) -> np.ndarray:
    """The cell of a POSCAR in Angstrom, read without going through nm."""
    lines = open(path).read().splitlines()
    scale = float(lines[1])
    return np.array([[float(v) for v in lines[2 + k].split()[:3]]
                     for k in range(3)]) * scale


def _zero_crossing(x, y, deg):
    p = np.polyfit(x, y, deg)
    roots = [r.real for r in np.roots(p) if abs(r.imag) < 1e-9]
    if not roots:
        return float("nan"), float("nan"), p
    mid = 0.5 * (min(x) + max(x))
    return (min(roots, key=lambda r: abs(r - mid)),
            float(np.abs(y - np.polyval(p, x)).max()), p)


def _energy_minimum(x, y, deg):
    p = np.polyfit(x, y, deg)
    roots = [r.real for r in np.roots(np.polyder(p)) if abs(r.imag) < 1e-9]
    inside = [r for r in roots if min(x) <= r <= max(x)]
    if not inside:
        return float("nan"), float("nan")
    mid = 0.5 * (min(x) + max(x))
    return (min(inside, key=lambda r: abs(r - mid)),
            float(np.abs(y - np.polyval(p, x)).max()))


#: Clamped-ion flexovoltage errors against Table 1, as measured by
#: `--clamped`. Kept here only so `--born` can put them beside the Born
#: charges; the authority is the route that computes them.
#: Against the GGA reference, which is the like-for-like one. The old
#: against-LDA figures were 8.7 / 9.0 / 33.4 / 43.8.
#: Our own clamped-ion intercepts in nV.m, as this script reports them, for
#: the four materials run so far. Recorded here so that `CLAMPED_ERROR_PCT`,
#: `HETERO_FACTOR` and the pre-registered predictions below are all *derived*
#: from one place instead of typed in three, and so a test can recompute each
#: of them. A prediction that can be retyped is not a prediction.
#:
#: **These are the AS-BUILT sheets -- `dft/nanotubes_CI/` -- and they are
#: frozen, including the two rows the re-roll has since superseded.** h-BN
#: and MoS2 were re-rolled from their own relaxed primitive cells and now
#: measure -0.0498 and -0.3361; those values live in `MEASURED_REROLLED`,
#: not here. They are deliberately not written into this dict, because
#: `HETERO_FACTOR` is the mean of exactly these two rows and `PREREGISTERED`
#: is computed from that factor -- so editing them here would retroactively
#: move predictions that were recorded before the re-rolls existed, which is
#: the one failure a pre-registration cannot survive. It would also silently
#: revive the residual-strain law, which only died because its numbers were
#: on record first: at their own equilibria these two sheets have ~0 strain
#: AND ~0 error, which is what that law predicted. A refuted law must not be
#: resurrected by overwriting the measurement it was refuted against.
MEASURED_CI = {"Graphene": -0.1231, "Phosphorene": +0.2532,
               "MoS2": -0.3607, "hBN": -0.0548,
               # Added after the pre-registered runs; see HETERO_FACTOR for
               # why adding them must not change that constant.
               #
               # The density route, as every other row here is. Both sets
               # were first analysed from the LVHAR potential alone, their
               # CHGCARs not having been transferred off the cluster, and
               # that route gives -0.3733 and +0.1786 -- a 1.4 % and 2.3 %
               # two-observable gap at the intercept, which brackets the
               # published value from the other side for SnS2. Either route
               # keeps both inside 1.5 %, and the pre-registered factor
               # misses by 7-9 % on either.
               "WSe2": -0.3784, "SnS2": +0.1746}

CLAMPED_ERROR_PCT = {"Graphene": -1.1, "Phosphorene": +1.5,
                     "MoS2": +9.3, "hBN": +9.2,
                     "WSe2": +1.2, "SnS2": -1.0}

#: The re-rolled sheets, and the only place the campaign's headline numbers
#: live. Both materials were rebuilt from their own relaxed primitive cells
#: (`dft/nanotubes_CI/` for the clamped-ion half, `dft/nanotubes/` for
#: the total) with the same
#: INCAR, k-mesh and POTCARs as the sets they replace -- `a` is the only
#: thing that changed.
#:
#: `lm` is NOT measured: it is `total - ci`, so it inherits both fits'
#: errors. For MoS2 the clamped-ion term is 89 % of the total, so the
#: subtraction leaves phi^LM with a propagated +-9.8 % where phi^CI itself
#: is good to 1.0 % -- its +4.6 % against the reference is half its own
#: error bar, not a discrepancy. h-BN inverts this: phi^LM is 78 % of its
#: total and propagates to +-1.0 %, so h-BN's -2.2 % is the sharper of the
#: two despite looking like the same number.
#:
#: `lm_err_pct` is that propagation, from the leave-one-out spreads on the
#: two intercepts it is the difference of. Recorded so nobody reads a
#: small-difference-of-large-numbers as a measurement.
MEASURED_REROLLED = {
    "hBN":  dict(ci=-0.0498, total=-0.2219, lm=-0.1721, lm_err_pct=1.0,
                 ci_loo_pct=2.2, total_loo_pct=0.6),
    "MoS2": dict(ci=-0.3361, total=-0.3774, lm=-0.0413, lm_err_pct=9.8,
                 ci_loo_pct=1.0, total_loo_pct=0.6),
}

#: phi^LM on the as-built sheets, for the one comparison that scores the
#: MLIP pre-screen's prediction. h-BN's as-built relaxed series is clean
#: (all `1 1 7`, all EDIFF 1E-06), so its row is a fair baseline. MoS2's is
#: NOT: tubes 02-05 ran at EDIFF 1E-05, tube 05 at k-mesh `1 1 3`, and three
#: of them stopped after 5, 7 and 9 ionic steps -- tube 05's internal
#: relaxation came out 835 mA against the new series' 1420 mA, so it plainly
#: under-relaxed. Its +21.5 % move is therefore confounded and only h-BN's
#: +2.6 % scores the prediction.
MEASURED_LM_AS_BUILT = {"hBN": -0.1677, "MoS2": -0.0340}

#: The ratio the two heteropolar sheets available in late 2026 shared: MoS2
#: x1.09270 and h-BN x1.09163, a mean of x1.09217 and a spread of 0.1 pp.
#:
#: **Frozen, and refuted as a predictor.** It is frozen because
#: `PREREGISTERED` is derived from it: recomputing it over the materials now
#: in `MEASURED_CI` would retroactively move predictions that were recorded
#: before those runs existed, which is the one thing a pre-registration
#: cannot survive. Hence `HETERO_FACTOR_BASIS` -- the freeze is declared
#: rather than left to depend on which keys happen to be in a dict.
#:
#: It is refuted because WSe2 and SnS2 have since been run, and both are
#: heteropolar: WSe2 |Z*| = 1.157 (above MoS2's 0.955) reproduces the
#: reference to -0.2 %, and SnS2 |Z*| = 4.873 (1.8x h-BN's, the largest here)
#: to +1.3 %. A factor of 1.092 on every heteropolar sheet predicted -0.4084
#: and +0.1925 for the two; they measured -0.3733 and +0.1786. So the
#: heteropolar/homopolar category is dead along with the three laws that
#: preceded it, and this constant survives only as the number those
#: predictions were computed from.
HETERO_FACTOR = 1.09217

#: The materials `HETERO_FACTOR` is the mean over. Two, and permanently two.
HETERO_FACTOR_BASIS = ("MoS2", "hBN")

#: Predictions written down BEFORE the runs existed.
#:
#: Two materials and one number each is a thin basis for "a constant factor",
#: and the failure mode is not dishonesty -- it is that after seeing a third
#: number, whichever law it fits looks like the one that was expected. Three
#: candidate error laws have already died in this project by exactly this
#: test (residual strain, linear in |Z*|, a single common offset), and each
#: died because its prediction was on record first. So: the hypotheses, the
#: numbers they imply, and nothing fitted afterwards.
#:
#: Each value is `HETERO_FACTOR` or its sign-flipped partner times the
#: published GGA clamped-ion value, and a test recomputes every one of them
#: from `PUBLISHED_SPLIT` -- so they cannot be nudged toward whatever the
#: runs report.
PREREGISTERED = {
    "WSe2": dict(
        what="1H like MoS2, same chiralities, same mesh. Only the elements "
             "change, and Mo -> W\n  is the largest pseudopotential change "
             "available here (W_sv, 14 valence electrons,\n  5d).",
        hypotheses=[
            (-0.4084, "a multiplicative +9.2% on every heteropolar sheet, "
                      "whatever the elements"),
            (-0.3739, "no systematic beyond the homopolar +-1.5%: the "
                      "h-BN/MoS2 excess is specific\n              to those "
                      "pseudopotentials"),
        ],
    ),
    "SnS2": dict(
        what="1T, not 1H: inversion instead of sigma_h, and the only "
             "positive phi^CI in the\n  table. 55% clamped-ion / 45% "
             "lattice-mediated, the one near-balanced row.",
        hypotheses=[
            (+0.1925, "multiplicative: our magnitude is 9.2% too large, sign "
                      "preserved"),
            (+0.1601, "directional: phi is pushed toward negative by 9.2% of "
                      "its magnitude --\n              indistinguishable "
                      "from the above on h-BN and MoS2, which are both "
                      "negative"),
            (+0.1763, "the heteropolar excess needs sigma_h, which 1T-SnS2 "
                      "does not have"),
        ],
    ),
    # The two re-rolls. Recorded before either set was run, for the same
    # reason the two above were: after seeing the number, whichever
    # explanation it fits looks like the one that was expected.
    #
    # Each has exactly two outcomes and they are 9 % apart, against a 0.2 %
    # leave-one-out spread on the intercept -- so unlike every earlier test
    # here there is no room for a result that decides nothing. A value in
    # between is itself informative: it says the sheet accounts for part of
    # the error and names the fraction.
    "MoS2_relaxed_cell": dict(
        what="The same six tubes, same INCAR, same k-mesh, same POTCARs, "
             "rolled from the\n  RELAXED primitive cell instead of the sheet "
             "that was built before that\n  relaxation existed: a +0.139 % "
             "and the S-S height -29 mA.",
        hypotheses=[
            (-0.3301, "the sheet was the cause: at its own equilibrium the "
                      "clamped-ion term lands\n              on the "
                      "published value, like the four materials whose sheets "
                      "already do"),
            (-0.3607, "the sheet was not the cause: phi^CI is unchanged from "
                      "nanotubes_CI/ and the\n              +9.3 % is in the "
                      "elements or the method"),
        ],
    ),
    "hBN_relaxed_cell": dict(
        what="As above, and the cleaner half: h-BN is flat and two-atom, so "
             "`a` is the only\n  structural parameter there is and the sheet "
             "cannot be wrong in any other way.\n  a +0.358 %, the largest "
             "residual strain of any sheet here.",
        hypotheses=[
            (-0.0502, "the compressed sheet was the cause"),
            (-0.0548, "it was not: phi^CI is unchanged from nanotubes_CI/"),
        ],
    ),
}

#: Sheets whose in-plane Born charges vanish *exactly*, by symmetry, so that
#: a BEC run can confirm but not establish it -- and its absence is not a
#: gap. In both cases every atom lies in a single symmetry orbit, so all the
#: Z* tensors are equal; the acoustic sum rule then forces each to be zero.
SYMMETRY_ZERO_BORN = {
    "Graphene": "two equivalent C sites",
    "Phosphorene": "four P sites, one orbit: inversion pairs 1-2 and 3-4, "
                   "the glide\n                 (x+1/2, 1/2-y, z) maps "
                   "{1,2} onto {3,4}",
}


def _bec_outcar(name: str) -> str | None:
    """The LEPSILON OUTCAR for `name`, or None.

    Two layouts are in use -- beside the material's own POSCAR
    (`examples/hBN/BEC/`, which is what MoS2 and phosphorene do) and beside
    the deformation sets (`examples/hBN/dft/BEC/`). Both are checked here so
    that every route in this file agrees about where to look. They did not
    always: five tests in `tests/test_born.py` silently turned into skips
    when the h-BN run moved between the two, and a skip reports as "passed".
    """
    for d in (os.path.join(HERE, name, "BEC"),
              os.path.join(HERE, name, "dft", "BEC")):
        p = os.path.join(d, "OUTCAR")
        if os.path.exists(p):
            return p
    return None


def _born_inplane(path: str):
    """ASR-corrected in-plane Born charges from a BEC OUTCAR.

    Returns ``(z_corrected, raw_asr_violation)`` where `z_corrected` is one
    in-plane number per ion.

    The acoustic sum rule ``sum_i Z*_i = 0`` is exact: a uniform translation
    of the whole crystal cannot polarize it. So the uniform part of any
    violation is numerical error and subtracting it is a correction, not a
    fudge. This matters enormously for a homopolar sheet. Phosphorene's raw
    `Z*_xx` is -0.0134 on every one of its four atoms, which looks like a
    small but real charge -- and it sums to -0.0536 instead of zero, so all
    of it is error. Corrected, it is 0.00000.
    """
    txt = open(path, errors="ignore").read()
    if "BORN EFFECTIVE CHARGES" not in txt:
        return None, None
    blk = txt[txt.rindex("BORN EFFECTIVE CHARGES"):]
    ions = re.findall(
        r"ion\s+\d+\s*\n\s*1\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\n"
        r"\s*2\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\n"
        r"\s*3\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", blk)
    if not ions:
        return None, None
    Z = np.array([[float(v) for v in g] for g in ions]).reshape(-1, 3, 3)
    out, asr = [], 0.0
    for k in (0, 1):                      # xx and yy
        v = Z[:, k, k]
        asr = max(asr, abs(float(v.sum())))
        out.append(v - v.mean())
    # the larger of the two in-plane diagonals, per ion
    corr = np.where(np.abs(out[0]) > np.abs(out[1]), out[0], out[1])
    return corr, asr


def _rolled_from_its_relaxed_cell(mat: str, tol: float = 1e-4) -> bool:
    """Is the sheet in use the output of a relaxation in this tree?

    Measured, not inferred from a directory existing. That distinction was
    earned: h-BN and MoS2 both acquired a `dft/relax/` *after* their tube
    sets were run, and for a long stretch the sheet those sets were rolled
    from was still the older one. A column that said "yes" merely because
    the directory is there inverted its own meaning for exactly the two
    materials the comparison was about, and it did. Both have since been
    re-rolled and now answer "yes" honestly, but the check stays measured --
    the next material to acquire a relaxation will be in the same position.

    So the test is whether the sheet's in-plane lattice constant *is* the
    relaxed one, to `tol` relative.
    """
    sheet = os.path.join(HERE, mat, "POSCAR")
    contcar = os.path.join(HERE, mat, "dft", "relax", "CONTCAR")
    if not (os.path.exists(sheet) and os.path.exists(contcar)):
        return False
    try:
        a = float(np.linalg.norm(_poscar_cell(sheet)[0]))
        b = float(np.linalg.norm(_poscar_cell(contcar)[0]))
    except Exception:
        return False
    return abs(a / b - 1.0) <= tol


def _strain_vs_error(rows) -> None:
    """Sort every material by residual sheet strain and print the error beside it.

    This is the one measured variable the clamped-ion errors still sort by,
    and it is printed rather than asserted because the pattern is a *group
    separation* and not a law. Every sheet within 0.09 % of its own
    equilibrium reproduces the reference to within 1.5 %; the two that are
    compressed past 0.14 % both sit near +9.2 %. Nothing in between has been
    measured, so where the change happens is unknown.

    Read it with the earlier refutation, not instead of it. Linear in strain
    is still dead and for the same reason as before: h-BN is 2.6x more
    compressed than MoS2 and carries the same error to 0.1 pp. What the new
    materials add is the other end -- four sheets at essentially zero strain,
    all accurate, two of them heteropolar with the largest Born charges in
    the set. A law in strain that fits all six has to be flat above 0.14 %
    and steep below it, which is contrived enough that the honest reading is
    "these two sheets are wrong in a way the other four are not" rather than
    "phi^CI depends on strain this way".

    The distinction matters because it picks the next experiment. If it is
    the sheets, re-rolling h-BN and MoS2 from their own measured equilibrium
    -- a = 2.51304 A and 3.18448 A, with the relaxed internal coordinate --
    moves the error to zero, and that is 6 single-point SCFs per material
    with no relaxation. If it is a strain response, it does not.
    """
    def eps(m):
        d = RECORDED_SHEET_STRAIN[m]
        # Phosphorene's two axes are strained in opposite directions, so the
        # row that matters for a cross-material comparison is the worse one.
        # Taking `strain` blindly would put it at +0.034 % and overstate the
        # gap to MoS2 by 2.4x.
        return d.get("strain_worst", d["strain"])

    have = [(m, eps(m), CLAMPED_ERROR_PCT[m]) for m, _, _, _ in rows
            if m in RECORDED_SHEET_STRAIN and m in CLAMPED_ERROR_PCT]
    if len(have) < 4:
        return
    have.sort(key=lambda r: r[1])
    print(f"\n  What the errors DO sort by is the residual strain of the "
          f"flat sheet they were\n  rolled from -- measured, per material, "
          f"in each lattice/ directory:\n")
    print(f"    {'material':<13}{'strain':>10}{'phi^CI error':>14}"
          f"{'|strain| < 0.09 %':>19}{'IS the relaxed cell':>21}")
    for m, strain, err in have:
        # Two different claims, in two columns, because inferring the
        # second from the first is how a measurement turns into a story:
        # graphene's and phosphorene's sheets came from elsewhere and happen
        # to land near equilibrium, which is a result rather than their
        # provenance.
        print(f"    {m:<13}{100 * strain:+9.4f}%{err:+13.1f}%"
              f"{'yes' if abs(strain) < 1e-3 else 'no':>19}"
              f"{'yes' if _rolled_from_its_relaxed_cell(m) else 'no':>21}")
    bad = [r for r in have if abs(r[1]) >= 1e-3]
    good = [r for r in have if abs(r[1]) < 1e-3]
    if bad and good:
        gap = min(abs(r[1]) for r in bad) / max(abs(r[1]) for r in good)
        print(f"\n  The split is the only clean one left: the {len(good)} "
              f"sheets within 0.09 % of their own\n  equilibrium carry "
              f"{min(r[2] for r in good):+.1f}% to "
              f"{max(r[2] for r in good):+.1f}%, the {len(bad)} compressed "
              f"past 0.14 % carry "
              f"{min(r[2] for r in bad):+.1f}% and "
              f"{max(r[2] for r in bad):+.1f}%.")
        print(f"  But the groups are only {gap:.1f}x apart in strain, with "
              f"nothing measured between\n  them, so a threshold somewhere "
              f"in 0.08-0.14 % is all this brackets -- and a response\n  "
              f"that steep over that narrow a window is not a plausible "
              f"strain response.")
        here = [m for m, _, _ in have if _rolled_from_its_relaxed_cell(m)]
        if here:
            print(f"  The sheets that ARE their own relaxed cell "
                  f"({', '.join(here)}) are of course the\n  ones closest "
                  f"to equilibrium -- that is what relaxing them did. The "
                  f"column earns its\n  place through the converse: "
                  f"{len([m for m, _, _ in good if not _rolled_from_its_relaxed_cell(m)])} "
                  f"of the accurate sheets are NOT relaxed cells and\n  "
                  f"landed near equilibrium anyway, so provenance and "
                  f"strain are not the same thing.")
        pending = [m for m, _, _ in have
                   if not _rolled_from_its_relaxed_cell(m)
                   and os.path.exists(os.path.join(HERE, m, "dft", "relax",
                                                   "CONTCAR"))]
        if pending:
            print(f"  {' and '.join(pending)} now have a dft/relax/ whose "
                  f"cell the sheet above is NOT. Re-rolling from\n  that "
                  f"cell is the experiment: the same tubes, INCAR, mesh and "
                  f"POTCARs, one changed\n  variable. It has been done for "
                  f"h-BN and MoS2, where it closed 109 % and 80 % of\n  "
                  f"the clamped-ion gap, so it is the first thing to try "
                  f"here. Rebuild the sheet with\n  "
                  f"`make_sheet_from_relax.py --only {pending[0]}`, "
                  f"regenerate, run, then read\n  `--clamped --only "
                  f"{pending[0]}`.")
        print(f"  It is NOT a slope: {bad[0][0]} is "
              f"{abs(bad[0][1] / bad[-1][1]):.1f}x more compressed than "
              f"{bad[-1][0]} and carries the same error to\n  "
              f"{abs(bad[0][2] - bad[-1][2]):.1f} pp. So read it as two "
              f"sheets being wrong rather than as phi^CI depending\n  on "
              f"strain -- and note that MoS2's is wrong in TWO coordinates: "
              f"its POSCAR's S-S height\n  is 3.1532 A where 3.1270 A "
              f"relaxes at its own a, 26 mA off, which is the larger\n  "
              f"structural error of the two. h-BN is flat, so for it only "
              f"`a` can be wrong, which\n  makes it the cleaner half of "
              f"the test.")
        print("\n  THAT READING WAS TESTED AND IT HELD. Both sheets were "
              "re-rolled from their own\n  relaxed cells and the two outliers "
              "collapsed: h-BN from +9.2 % to -0.8 % and MoS2\n  from +9.3 % "
              "to +1.8 %, closing 109 % and 80 % of the gap. The `re-rolled` "
              "column\n  above is that result. So the split in this table is "
              "not an open question about\n  phi^CI -- it was two wrong "
              "sheets, and they have been corrected.")


#: The directory holding Born charges at the sheet now in `<mat>/POSCAR`,
#: where `BEC/` holds them at a superseded one. Written by
#: `generate_ci_sets.py`; see its `BEC_RELAXED`.
BEC_RELAXED = "BEC_relaxed_cell"


def _bec_relaxed_outcar(name: str) -> str | None:
    """The LEPSILON OUTCAR at the *current* sheet, or None if not run yet."""
    p = os.path.join(HERE, name, BEC_RELAXED, "OUTCAR")
    return p if os.path.exists(p) else None


def _sheet_a(path: str) -> float:
    """|a1| of a POSCAR, in Angstrom."""
    return float(np.linalg.norm(fx.read_poscar(path).cell[0]) * 10)


def _sheet_thickness(path: str) -> float:
    """Out-of-plane extent of a POSCAR's atoms, in Angstrom.

    The second structural coordinate, and the reason `dZ*/da` cannot be read
    off a MoS2 pair the way it can off an h-BN one. h-BN is flat and
    two-atom, so this is 0 and `a` is the only thing a sheet can get wrong.
    MoS2's S shells sit either side of the Mo plane, so its sheet was wrong
    in two coordinates at once and the charge responds to both.
    """
    z = fx.read_poscar(path).positions[:, 2] * 10
    return float(z.max() - z.min())


#: How far the dipole-active coordinate moved when each sheet was corrected,
#: as a percentage, measured across all six relaxed tubes per material.
#:
#: "Buckling" is the sublattice separation along the bend -- the coordinate
#: that actually separates charge. Its near-immobility is the whole reason
#: `dZ*/da` was the remaining candidate: if the geometry barely moved and
#: phi^LM moved 2.6 %, the charges were the only factor left. These are
#: measured from the relaxed CONTCARs of both series, not modelled.
LM_BUCKLING_MOVE_PCT = {"hBN": (-0.7, 0.1), "MoS2": (-0.7, 0.8)}


#: h-BN's pre-registered `dZ*/da` test, recorded in TODO.md before either run
#: went out. phi^LM moved +2.6 % between the two sheets while the buckling
#: moved -0.7 % to +0.1 %, so to first order the charges must supply
#: +2.5 % to +3.3 % over a strain of +0.358 %. Stated here so the route
#: reports against the prediction rather than around it.
DZDA_PREDICTION = {"hBN": (2.773, 2.795, 2.733)}


def _dz_da_report(rows) -> None:
    """Does `Z*` move with the sheet? The last open residual in this project.

    `BEC/` holds the charges at the superseded sheet and `BEC_relaxed_cell/`
    at the current one. The DFT settings are identical between the two --
    same ENCUT, same mesh, byte-identical POTCAR -- so the difference is the
    structure and nothing else.

    **The structure is not always one number.** h-BN is flat and two-atom, so
    `a` is the only coordinate it has and the ratio below is a true
    `dlnZ*/dlna`. MoS2's sheet was wrong in two coordinates: `a` by +0.14 %
    and the S-S height by -0.92 %, 6.6x larger. Dividing its charge response
    by the `a` strain alone would report a sensitivity of 7, almost all of it
    the height's doing. So the ratio is printed only where it means what its
    name says, and the report says which rows those are.
    """
    pairs = []
    for mat, _, _, _ in rows:
        old, new = _bec_outcar(mat), _bec_relaxed_outcar(mat)
        if old is None or new is None:
            continue
        z_old, _ = _born_inplane(old)
        z_new, _ = _born_inplane(new)
        if z_old is None or z_new is None:
            continue
        p_old = os.path.join(os.path.dirname(old), "POSCAR")
        p_new = os.path.join(os.path.dirname(new), "POSCAR")
        pairs.append((
            mat, float(np.abs(z_old).max()), float(np.abs(z_new).max()),
            _sheet_a(p_old), _sheet_a(p_new),
            _sheet_thickness(p_old), _sheet_thickness(p_new)))

    print()
    print("  dZ*/da -- does the charge move with the sheet?")
    if not pairs:
        waiting = [m for m, _, _, _ in rows
                   if _bec_outcar(m) and not _bec_relaxed_outcar(m)
                   and os.path.isdir(os.path.join(HERE, m, BEC_RELAXED))]
        print(f"    Not yet. {BEC_RELAXED}/ inputs are written for "
              f"{', '.join(waiting) if waiting else 'nobody'}, with no OUTCAR "
              f"there.")
        print("    This is the last open residual: h-BN's phi^LM moved +2.6 % "
              "between the two")
        print("    sheets while its buckling moved under 1 %, which leaves the "
              "charges. The")
        print("    prediction is pre-registered in TODO.md -- Z*_xx between "
              "2.773 and 2.795 e,")
        print("    a dlnZ*/dlna of 7.0 to 9.2, and **below 2.733 e refutes "
              "it.**")
        return
    print(f"    {'material':<13}{'eps(a)':>9}{'eps(h)':>9}"
          f"{'|Z*| old':>10}{'|Z*| new':>10}{'dZ*/Z*':>9}{'dlnZ*/dlna':>12}")
    mixed = []
    for mat, z_old, z_new, a_old, a_new, h_old, h_new in pairs:
        eps = 100 * (a_new / a_old - 1)
        eps_h = 100 * (h_new / h_old - 1) if h_old > 1e-6 else 0.0
        dz = 100 * (z_new / z_old - 1)
        # A ratio is only a derivative in `a` when `a` is what moved. The
        # threshold is deliberately strict: a second coordinate moving by a
        # tenth of the first already biases the slope by 10 %.
        one_coordinate = abs(eps_h) <= 0.1 * abs(eps)
        if one_coordinate and abs(eps) > 1e-6:
            slope = f"{dz / eps:12.1f}"
        else:
            slope = f"{'(mixed)':>12}"
            mixed.append(mat)
        print(f"    {mat:<13}{eps:+8.4f}%{eps_h:+8.4f}%"
              f"{z_old:10.5f}{z_new:10.5f}{dz:+8.2f}%{slope}")
    print()
    print("    eps(h) is the out-of-plane extent: 0 for a flat two-atom sheet, "
          "and for a")
    print("    trilayer the S-S height. Where it moved too, the last column "
          "is withheld --")
    print("    a ratio named dlnZ*/dlna has to have `a` as its only cause.")
    if mixed:
        print(f"    Mixed here: {', '.join(mixed)}.")

    # The product model this whole experiment was built to test.
    print()
    print("  Does it account for the phi^LM move? (phi^LM ~ Z* x u_buckling)")
    print(f"    {'material':<11}{'dZ*/Z*':>9}  {'d(buckling)':>15}"
          f"  {'predicted phi^LM':>17}  {'measured':>9}  {'unexplained':>12}")
    for mat, z_old, z_new, _, _, _, _ in pairs:
        if mat not in MEASURED_LM_AS_BUILT or mat not in MEASURED_REROLLED:
            continue
        dz = 100 * (z_new / z_old - 1)
        lo_u, hi_u = LM_BUCKLING_MOVE_PCT[mat]
        got = 100 * (MEASURED_REROLLED[mat]["lm"]
                     / MEASURED_LM_AS_BUILT[mat] - 1)
        lo, hi = dz + lo_u, dz + hi_u
        # The gap from the nearest edge of the band, in percentage points.
        # NOT a ratio: h-BN's band straddles zero, so dividing by its centre
        # would report an arbitrarily large factor that says nothing.
        gap = 0.0 if lo <= got <= hi else (got - hi if got > hi else got - lo)
        print(f"    {mat:<11}{dz:+8.2f}%  "
              f"{f'{lo_u:+.1f} to {hi_u:+.1f} %':>15}  "
              f"{f'{lo:+.1f} to {hi:+.1f} %':>17}  "
              f"{got:+8.1f}%  {gap:+10.1f} pp")
    print()
    for mat, _, _, _, _, _, _ in pairs:
        if mat not in MEASURED_REROLLED:
            continue
        # phi^LM is a difference of two larger numbers, so its error bar is
        # the wide one. The move is a ratio of two such values; propagating
        # the re-rolled spread on both gives sqrt(2) times it. Quoted so the
        # unexplained column is read against the right uncertainty.
        e = MEASURED_REROLLED[mat]["lm_err_pct"] * (2 ** 0.5)
        got = 100 * (MEASURED_REROLLED[mat]["lm"]
                     / MEASURED_LM_AS_BUILT[mat] - 1)
        print(f"    {mat}'s move carries +-{e:.1f} % from phi^LM's own spread, "
              f"so {got:+.1f} % is {abs(got) / e:.1f} sigma.")
    print()
    print("    The buckling column is DFT-measured, not modelled: the "
          "dipole-active")
    print("    coordinate of all twelve relaxed tubes, old sheet against new.")
    print()
    print("    READ THE SIGMAS BEFORE THE pp COLUMN. Both factors of the "
          "product are now")
    print("    measured and neither accounts for the move, which points at the "
          "product")
    print("    model rather than at either factor -- but at 1.5 and 1.9 sigma "
          "that is a")
    print("    consistent indication across two materials, NOT a refutation. "
          "phi^LM is a")
    print("    difference of two larger numbers and carries the widest error "
          "bar here. What")
    print("    IS settled is the pre-registered hypothesis below: dZ*/da was "
          "predicted to")
    print("    supply the whole +2.6 %, and it supplies +0.20 % -- 13x short, "
          "far outside")
    print("    h-BN's +-1.4 %. The charges are not the explanation whatever "
          "else is.")

    for mat, z_old, z_new, a_old, a_new, _, _ in pairs:
        if mat not in DZDA_PREDICTION:
            continue
        lo, hi, floor = DZDA_PREDICTION[mat]
        dz = 100 * (z_new / z_old - 1)
        verdict = ("CONFIRMED" if lo <= z_new <= hi else
                   "REFUTED" if z_new < floor else
                   "NEITHER -- outside the predicted band, above the "
                   "refutation threshold")
        print()
        print(f"    {mat}: predicted {lo:.3f} to {hi:.3f} e, refuted below "
              f"{floor:.3f} e.")
        print(f"    Measured {z_new:.5f} e, a move of {dz:+.2f} %. "
              f"**{verdict}.**")


def born_route() -> None:
    """In-plane Born charges, against the clamped-ion errors they may explain.

    Residual sheet strain was the first candidate for the clamped-ion offset
    and it is dead -- three measured sheets need 160, 47 and 94 pp of error
    per 1 % of compression. What survives is that the offset grows with the
    in-plane Born charge. This route reads the charges from the BEC runs
    rather than restating them, so the table cannot drift away from the data.
    """
    print("=" * 78)
    print("In-plane Born effective charges, acoustic-sum-rule corrected")
    rows = []
    for mat in sorted(os.listdir(HERE)):
        p = _bec_outcar(mat)
        if p is None:
            continue
        z, asr = _born_inplane(p)
        if z is None:
            print(f"  {mat}: BEC/OUTCAR has no Born charges")
            continue
        rows.append((mat, float(np.abs(z).max()), asr, len(z)))
    if not rows:
        print("  no <Material>/BEC/OUTCAR found")
        return
    # Graphene needs no BEC run and does not have one. Its two sites are one
    # symmetry orbit, so their Z* are equal, and the sum rule then forces
    # both to vanish. Leaving it out of the table would hide the anchor the
    # rest of the comparison is measured against.
    for mat, why in SYMMETRY_ZERO_BORN.items():
        if not any(r[0] == mat for r in rows):
            rows.append((mat, 0.0, 0.0, 0))
    print(f"\n  {'material':<13}{'ions':>5}{'max |Z*| (e)':>14}"
          f"{'|ASR| raw':>11}{'phi^CI error':>14}{'re-rolled':>12}")
    for mat, zmax, asr, n in sorted(rows, key=lambda r: r[1]):
        err = CLAMPED_ERROR_PCT.get(mat)
        e = f"{err:+13.1f}%" if err is not None else f"{'not run':>14}"
        rr = MEASURED_REROLLED.get(mat)
        ref = PUBLISHED_SPLIT.get(mat, (None,))[0]
        r = (f"{100 * (rr['ci'] / ref - 1):+11.1f}%"
             if rr and ref else f"{'--':>12}")
        if n == 0:
            print(f"  {mat:<13}{'--':>5}{'0 exactly':>14}{'--':>11}{e}{r}"
                  f"   (by symmetry; no BEC run needed)")
        else:
            print(f"  {mat:<13}{n:5d}{zmax:14.5f}{asr:11.4f}{e}{r}")
    print("\n  |ASR| is the raw violation before correction. It is a measure "
          "of the run's\n  numerical error, not of the charge: the sum rule "
          "is exact.")
    print("\n  READ THE TWO ERROR COLUMNS IN ORDER. `phi^CI error` is the "
          "**as-built** record --\n  the sheets as they were when these "
          "charges were measured -- and it is frozen on\n  purpose, because "
          "`HETERO_FACTOR` is the mean of exactly its h-BN and MoS2 rows\n  "
          "and the hetero prediction was registered from that mean before the "
          "bilayers ran.\n  `re-rolled` is where those two materials landed "
          "once their sheets were corrected.\n  Everything below is reasoning "
          "about the as-built column, which is what was known\n  at the time; "
          "the re-roll has since CONFIRMED its conclusion -- see the end of "
          "this\n  route.")
    homo_err = [CLAMPED_ERROR_PCT[m] for m, z, _, _ in rows
                if z < 1e-2 and m in CLAMPED_ERROR_PCT]
    scale = [(m, z, CLAMPED_ERROR_PCT[m]) for m, z, _, _ in rows
             if m in CLAMPED_ERROR_PCT and z > 1e-3]
    if len(homo_err) >= 2:
        off = sum(homo_err) / len(homo_err)
        straddle = min(homo_err) < 0 < max(homo_err)
        print(f"\n  The two materials with Z* = 0 exactly carry "
              f"{min(homo_err):+.1f}% and {max(homo_err):+.1f}%"
              + (", which bracket the reference" if straddle else "")
              + f" -- {max(homo_err) - min(homo_err):.1f} pp apart\n  "
                f"although they share nothing else (flat monatomic honeycomb "
                f"vs puckered\n  orthorhombic four-atom cell, different roll "
                f"axes, flexovoltages of opposite sign).")
        if abs(off) < 3.0:
            print(f"  So for homopolar sheets there is **no method offset to "
                  f"speak of**: mean {off:+.1f}%,\n  which is inside the "
                  f"2-3% that two observables on the same SCF disagree by.")
        else:
            print(f"  So **{off:+.1f}% is a method offset common to "
                  f"everything**.")
    if len(scale) >= 2 and len(homo_err) >= 2:
        off = sum(homo_err) / len(homo_err)
        print(f"\n  Where does the remainder appear? Per heteropolar sheet, "
              f"the excess over that\n  homopolar offset, and what it would "
              f"be per electron of charge if it were\n  proportional to it:")
        for m, z, err in sorted(scale, key=lambda r: r[1]):
            print(f"    {m:<13}|Z*| = {z:7.5f}   error {err:+5.1f}%   "
                  f"excess {err - off:+5.1f} pp   "
                  f"{(err - off) / z:6.1f} pp per e")
        # Linear in |Z*| was refutable with two heteropolar points: fit the
        # offset plus one, predict the other. With four it is not worth
        # fitting at all -- the two largest charges in the set carry the two
        # smallest errors -- so what follows is a rank statement, which needs
        # no functional form to be wrong.
        by_z = sorted(scale, key=lambda r: r[1])
        lo, hi = by_z[0], by_z[-1]
        print(f"\n  Is that remainder linear in |Z*|? With {len(by_z)} "
              f"heteropolar sheets it is not:\n    the smallest charge "
              f"({lo[0]}, |Z*| = {lo[1]:.3f}) carries {lo[2]:+.1f}%, the "
              f"largest\n    ({hi[0]}, |Z*| = {hi[1]:.3f}, "
              f"{hi[1] / lo[1]:.1f}x) carries {hi[2]:+.1f}%.")
        big = [r for r in by_z if abs(r[2] - off) > 5.0]
        small = [r for r in by_z if abs(r[2] - off) <= 5.0]
        if big and small:
            print(f"\n  And the excess is **not a property of being "
                  f"heteropolar**. Of the {len(by_z)} sheets with\n  "
                  f"Z* != 0, {len(small)} reproduce the reference "
                  f"({', '.join(f'{m} {e:+.1f}%' for m, _, e in small)})\n"
                  f"  and {len(big)} do not "
                  f"({', '.join(f'{m} {e:+.1f}%' for m, _, e in big)}). "
                  f"So the category that\n  looked like the answer when "
                  f"only {len(by_z) - 2} of these had been run is dead too, "
                  f"and with it the\n  reading that the macroscopic field's "
                  f"longitudinal/transverse splitting is at fault:\n  that "
                  f"term exists for all {len(by_z)}.")
            _strain_vs_error(rows)
    homo = [(m, z) for m, z, _, _ in rows if z < 1e-2]
    if homo:
        print("\n  Zero in-plane Z*, and in these cases exact rather than "
              "small:")
        for m, z in sorted(homo, key=lambda r: r[1]):
            why = SYMMETRY_ZERO_BORN.get(m, "")
            bound = ("" if z == 0.0 else
                     f", measured to {z:.5f} e after ASR correction")
            print(f"    {m:<13}{why}{bound}")
        print("  Every atom is one symmetry orbit, so all Z* are equal, and "
              "the sum rule then\n  forces each to vanish.")
        print("  Note that this is *necessary but not sufficient* for a "
              "vanishing\n  lattice-mediated term: graphene's published "
              "phi^LM is 0.0000, but phosphorene's\n  is -0.0105 (zigzag) "
              "and -0.0311 (armchair). Graphene is flat and has sigma_h;\n"
              "  phosphorene is puckered and does not, so bending displaces "
              "its sublattices\n  inequivalently and polarizes it even with "
              "no static charges to move.")

    # Unconditionally, at the end of the route. This call first landed inside
    # a branch of `_strain_vs_error` and would have printed only when that
    # argument happened to reach it -- a report gated on a condition with
    # nothing to do with whether the charges were measured.
    _dz_da_report(rows)


def lattice_route(name: str) -> None:
    """Where the flat sheet's lattice constant actually sits, and at what cost.

    Two independent readings of the same runs, and they are *not* expected to
    agree exactly:

    * the minimum of ``E(a)``, which at a fixed cutoff is smooth and whose
      position is reliable;
    * the zero of the computed ``sigma_xx``, which carries Pulay stress --
      the basis set does not follow the cell, so the directly-computed stress
      has an offset the energy curve does not.

    Their difference *is* the Pulay stress, in units of the elastic constant,
    so reporting both is reporting the error bar. The number that matters is
    the strain the production sheet carries against the energy minimum, and
    whether it is small compared with h-BN's -0.27 %.
    """
    base = os.path.join(HERE, name, "dft")
    dirs = sorted(d for d in (os.listdir(base) if os.path.isdir(base) else [])
                  if d.startswith("lattice"))
    print("=" * 78)
    print(f"{name}: flat-sheet lattice constant")
    if not dirs:
        print(f"  no lattice*/ directory under {os.path.relpath(base, HERE)}/")
        return
    sheet_path = os.path.join(HERE, name, "POSCAR")
    sheet_cell = _poscar_cell(sheet_path)
    sheet_len = [float(np.linalg.norm(sheet_cell[k])) for k in (0, 1)]
    print(f"  the sheet in use, {os.path.relpath(sheet_path, HERE)}: "
          f"a = {sheet_len[0]:.4f} A, b = {sheet_len[1]:.4f} A")

    for d in dirs:
        runs = sorted(r for r in os.listdir(os.path.join(base, d))
                      if r.endswith(".vasp")
                      and os.path.isfile(os.path.join(base, d, r, "OUTCAR")))
        if not runs:
            print(f"\n{d}/: no finished runs")
            continue
        rows = []
        for r in runs:
            rd = os.path.join(base, d, r)
            cell = _poscar_cell(os.path.join(rd, "POSCAR"))
            e = fx.read_energy(os.path.join(rd, "OUTCAR"))
            st = _outcar_stress_kB(os.path.join(rd, "OUTCAR"))
            if e is None:
                print(f"    {r}: crashed before its first electronic loop")
                continue
            # A relaxation's geometry is in CONTCAR, not POSCAR; the cell is
            # the same either way because ISIF = 2 does not move it.
            geom = os.path.join(rd, "CONTCAR")
            if not os.path.exists(geom) or not open(geom).read().strip():
                geom = os.path.join(rd, "POSCAR")
            rows.append(dict(run=r, a=float(np.linalg.norm(cell[0])),
                             b=float(np.linalg.norm(cell[1])),
                             c=float(cell[2, 2]), E=e,
                             sxx=None if st is None else float(st[0]),
                             syy=None if st is None else float(st[1]),
                             szz=None if st is None else float(st[2]),
                             h=_half_thickness(geom),
                             ionic=_ionic_steps(os.path.join(rd, "OUTCAR")),
                             encut=_outcar_encut(os.path.join(rd, "OUTCAR"))))
        if len(rows) < 3:
            print(f"\n{d}/: {len(rows)} run(s), need at least 3 to fit")
            continue
        # Which axis does this directory actually strain? Taken from the
        # cells, not from the directory name: a name is a label and a cell is
        # evidence. `lattice/` strains both (hexagonal, one degree of
        # freedom); `lattice_a` and `lattice_b` strain one with the other
        # held, which is what an orthorhombic sheet requires.
        span = [max(r[k] for r in rows) - min(r[k] for r in rows)
                for k in ("a", "b")]
        tol = 1e-6
        moved = [k for k, s in zip((0, 1), span) if s > tol]
        if not moved:
            print(f"\n{d}/: no in-plane axis varies across these runs")
            continue
        if len(moved) == 2:
            # Biaxial: a and b move together, so either one indexes the scan.
            axis, key, scomp, axname = None, "a", "sxx", "a"
        else:
            axis = moved[0]
            key, scomp = ("a", "sxx") if axis == 0 else ("b", "syy")
            axname = key
            held = "ab"[1 - axis]
            print(f"\n  {d}/ strains {axname} alone; "
                  f"{held} is held at "
                  f"{rows[0]['b' if axis == 0 else 'a']:.4f} A")
        for r in rows:
            r["L"], r["sig"] = r[key], r[scomp]
        cuts = {r["encut"] for r in rows}
        enc = f"{cuts.pop():.0f}" if len(cuts) == 1 else "mixed: " + ", ".join(
            f"{c:.0f}" for c in sorted(cuts))
        c_cell = rows[0]["c"]
        kB_to_Nm = 1e8 * c_cell * 1e-10
        print(f"\n{d}/  ({len(rows)} runs, ENCUT = {enc} eV, "
              f"c = {c_cell:.1f} A, 1 kB = {kB_to_Nm:.3g} N/m)")
        # VASP's printed stress is a *pressure*: positive means the cell is
        # compressed and pushes outward. The mechanical 2D stress has the
        # opposite sign -- positive is tension -- and tension is what every
        # other number here is in, so the conversion flips it. Reporting both
        # columns in the same convention is the point: a sheet above its
        # equilibrium is under tension, and both columns must say so.
        # Only worth a column where there is a free internal coordinate to
        # report: 0.0 everywhere means a flat cell whose sites symmetry pins.
        thick = any(r["h"] > 1e-6 for r in rows)
        relaxed = [r for r in rows if r["ionic"] is not None]
        scol = "sigma_xx" if scomp == "sxx" else "sigma_yy"
        print(f"    {'run':>9} {axname + ' (A)':>8} {'E (eV)':>14} "
              f"{scol:>10} {'tension':>9} {'sigma_zz':>9}"
              + (f" {'h (A)':>8}" if thick else "")
              + (f" {'ionic':>12}" if relaxed else ""))
        print(f"    {'':>9} {'':>8} {'':>14} "
              f"{'(kB, VASP)':>10} {'(N/m)':>9} {'(kB)':>9}"
              + (f" {'relaxed':>8}" if thick else "")
              + (f" {'steps':>12}" if relaxed else ""))
        for r in rows:
            sx = f"{r['sig']:+10.4f}" if r["sig"] is not None else f"{'--':>10}"
            nm = (f"{-r['sig'] * kB_to_Nm:+9.4f}" if r["sig"] is not None
                  else f"{'--':>9}")
            sz = f"{r['szz']:+9.4f}" if r["szz"] is not None else f"{'--':>9}"
            extra = f" {r['h']:8.5f}" if thick else ""
            if relaxed:
                extra += (f" {'static':>12}" if r["ionic"] is None else
                          f" {r['ionic'][0]:>7d} {'ok' if r['ionic'][1] else 'NOT CONV':>4}")
            print(f"    {r['run']:>9} {r['L']:8.4f} {r['E']:14.6f} "
                  f"{sx} {nm} {sz}{extra}")
        bad = [r["run"] for r in rows if r["ionic"] is not None
               and not r["ionic"][1]]
        if bad:
            print(f"    !! {len(bad)} run(s) never reached the force "
                  f"criterion: {', '.join(bad)}")
            print("       E(a) below is min_z E(a,z) only where the "
                  "relaxation finished, so the fit is not trustworthy yet")
        if thick and len(rows) > 1:
            # The slope says whether the relaxation was needed at all. If the
            # internal coordinate barely moves across the scan, a static scan
            # would have been fine and this says so quantitatively; if it
            # moves, a static scan would have been wrong and silently so.
            ha = np.polyfit([r["L"] for r in rows], [r["h"] for r in rows], 1)
            hspan = max(r["h"] for r in rows) - min(r["h"] for r in rows)
            print(f"    dh/d{axname} = {ha[0]:+.4f} (dimensionless); h moves "
                  f"{1e3 * hspan:.2f} mA across the scan"
                  + ("  -- a static scan would have been fine"
                     if hspan < 1e-3 else
                     "  -- a static scan would have had the wrong curve"))

        a = np.array([r["L"] for r in rows])
        E = np.array([r["E"] for r in rows])
        for deg in (2, 4):
            if len(rows) > deg:
                am, res = _energy_minimum(a, E, deg)
                print(f"    E({axname}) degree {deg}: minimum at {am:.5f} A, "
                      f"max resid {1e3 * res:.3f} meV")
        a_E, _ = _energy_minimum(a, E, min(4, len(rows) - 1))
        if any(r["sig"] is None for r in rows):
            print("    no stress in these OUTCARs (ISIF unset?), so no "
                  "Pulay estimate")
            a_s = float("nan")
        else:
            S = np.array([r["sig"] for r in rows])
            a_s, res_s, ps = _zero_crossing(a, S, 2)
            slope = float(np.polyval(np.polyder(ps), a_s))
            print(f"    {scol} = 0 at {a_s:.5f} A, max resid "
                  f"{res_s:.4f} kB")
            # Negated, like the tension column: VASP's stress is a pressure.
            stiff = -slope * a_s * kB_to_Nm
            ref = _stiffness(name, axis)
            what = ("biaxial E/(1-nu)" if axis is None
                    else f"C_{axis + 1}{axis + 1} = E/(1-nu^2)")
            print(f"    d(sigma_2D)/d(strain) = {stiff:+.0f} N/m"
                  + (f"   (literature {what} = {ref:.0f}, "
                     f"{100 * abs(stiff / ref) - 100:+.0f}%)" if ref else ""))
            if np.isfinite(a_E):
                pulay = float(np.polyval(ps, a_E))
                print(f"    -> Pulay stress {pulay:+.2f} kB: the computed "
                      f"stress at the energy minimum,\n       where the true "
                      f"stress is zero by definition. The two references "
                      f"differ by\n       {a_E / a_s - 1:+.4%}, which is "
                      f"the same statement.")

        a_sheet = sheet_len[0 if axis is None else axis]
        print(f"\n    the sheet at {axname} = {a_sheet:.4f} A carries"
              f"  (+ = stretched, under tension):")
        mod = _stiffness(name, axis)
        for lab, ref_a in ((f"E({axname}) minimum", a_E),
                           (f"{scol} = 0", a_s)):
            if not np.isfinite(ref_a):
                continue
            eps = a_sheet / ref_a - 1
            print(f"      vs {lab:<14} {eps:+.4%} strain"
                  + (f",  {eps * mod:+.3f} N/m" if mod else ""))
        if np.isfinite(a_E) and not any(r["sig"] is None for r in rows):
            # The stress route and the energy route must agree once the Pulay
            # offset is removed from the former. They are the same data, so
            # this is an identity, not evidence -- but it is the identity that
            # says the Pulay number above is the whole of the difference.
            raw = -float(np.polyval(ps, a_sheet)) * kB_to_Nm
            corr = raw + float(np.polyval(ps, a_E)) * kB_to_Nm
            print(f"      measured stress {raw:+.3f} N/m, less the "
                  f"{-float(np.polyval(ps, a_E)) * kB_to_Nm:+.3f} N/m of "
                  f"Pulay -> {corr:+.3f} N/m")
        rec = {k: v for k, v in RECORDED_SHEET_STRAIN.items() if k != name}
        if not rec:
            print("\n    (this *is* the case the others are compared "
                  "against; the number above is the one they quote)")
        else:
            print(f"\n    for comparison, the other sheet(s) measured the "
                  f"same way:")
        for other, v in rec.items():
            print(f"      {other:<9} {v['strain']:+.2%} strain, "
                  f"{v['sigma_Nm']:+.3f} N/m  "
                  f"({'compression' if v['strain'] < 0 else 'tension'}) "
                  f"-- measured in "
                  f"{v['where']} at ENCUT {v['encut']:.0f}")
        if np.isfinite(a_E):
            eps = a_sheet / a_E - 1
            worst = max(abs(v["strain"]) for v in rec.values()) if rec else 0.0
            if worst and abs(eps) > 1e-12:
                # Say which way round it came out. Graphene's is 20x smaller,
                # but a sheet could just as well be worse than the bad case,
                # and "0x closer" would be a silly way to report that.
                ratio = worst / abs(eps)
                print(f"      this sheet is {ratio:.1f}x "
                      f"{'closer to' if ratio >= 1 else 'further from'} "
                      f"its own equilibrium than that one"
                      if ratio >= 1 else
                      f"      this sheet is {1 / ratio:.1f}x *further* from "
                      f"its own equilibrium than that one")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[],
                    choices=sorted(set(MATERIALS) | set(CLAMPED_SETS)))
    ap.add_argument("--density", action="store_true",
                    help="also run the partition-free radial moment; reads "
                         "every tube's CHGCAR, so hundreds of MB")
    ap.add_argument("--clamped", action="store_true",
                    help="the clamped-ion sets under <Material>/dft/"
                         "nanotubes_CI/: one SCF per unrelaxed tube, which "
                         "splits our flexovoltage the way Table 1 of the "
                         "reference splits theirs. Reads CHGCAR and LOCPOT "
                         "for every tube, so gigabytes")
    ap.add_argument("--born", action="store_true",
                    help="in-plane Born effective charges from "
                         "<Material>/BEC/OUTCAR, acoustic-sum-rule "
                         "corrected, against the clamped-ion errors they "
                         "may explain. Cheap -- one OUTCAR per material")
    ap.add_argument("--lattice", action="store_true",
                    help="read <Material>/dft/lattice*/: where the flat "
                         "sheet's lattice constant sits, what residual "
                         "strain the production sheet carries, and the Pulay "
                         "stress implied by the energy minimum and the "
                         "stress zero disagreeing. Cheap -- 2-atom OUTCARs")
    ap.add_argument("--figures", nargs="?", default=None,
                    const=os.path.join(HERE, "figures"), metavar="DIR",
                    help="also write the figures of flexo2d.plots to DIR "
                         "(default examples/figures); needs matplotlib")
    ap.add_argument("--theme", default="light", choices=("light", "dark"),
                    help="figure theme; the dark one is stepped for a dark "
                         "surface, not an inversion of the light one")
    args = ap.parse_args()
    if args.born:
        born_route()
        return
    if args.lattice:
        for name in (args.only or sorted(
                set(MATERIALS) | {c.get("material", n)
                                  for n, c in CLAMPED_SETS.items()})):
            lattice_route(name.split("_")[0])
            print()
        return
    if args.clamped:
        wanted = args.only or sorted(CLAMPED_SETS)
        for name in wanted:
            if name in CLAMPED_SETS:
                clamped_route(name, CLAMPED_SETS[name])
                print()
            elif args.only:
                print(f"{name}: no clamped-ion set defined")
        # --clamped is the whole run: the ripple/tube charge-model routes are
        # a different analysis of a different set, and mixing their output
        # into this table is how two numbers get confused for each other.
        return
    for name in (args.only or sorted(MATERIALS)):
        if name not in MATERIALS:
            # `--only` takes its choices from the union of every table, so a
            # material that has only the clamped-ion campaign -- which is
            # what WSe2 and SnS2 have, there being no ripple or point-charge
            # set for either -- reaches here with nothing for this route to
            # read. Say which routes it does have rather than KeyError.
            mat = name.split("_")[0]
            routes = []
            if name in CLAMPED_SETS:
                routes.append("--clamped")
            if os.path.isdir(os.path.join(HERE, mat, "dft", "lattice")):
                routes.append("--lattice")
            if os.path.exists(os.path.join(HERE, mat, "BEC", "OUTCAR")):
                routes.append("--born")
            print(f"{name}: no ripple/point-charge set -- this route needs "
                  f"one. Available here: "
                  f"{', '.join(routes) if routes else 'none'}")
            print()
            continue
        analyse(name, MATERIALS[name], want_density=args.density,
                figdir=args.figures, theme=args.theme)
        print()


if __name__ == "__main__":
    main()
