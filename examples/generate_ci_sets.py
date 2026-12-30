#!/usr/bin/env python3
"""Generate the clamped-ion nanotube sets: SCF on the geometry as rolled.

A clamped-ion run is one SCF on the **unrelaxed** tube and nothing else. The
rigid roll is the affine plate map -- arc length preserved on the mirror
plane, every other sublattice stretched by ``h / R`` -- which is exactly the
deformation the clamped-ion flexoelectric coefficient is defined against, so
the potential step it produces is the clamped-ion flexovoltage with no
subtraction and no fitting of anything but the curvature series.

Why bother: Springolo, Royo & Stengel (PRL 127, 216801 (2021), Table 1) split
their flexovoltages into a clamped-ion and a lattice-mediated part, and the
two parts trade places between materials -- h-BN is 81 % lattice-mediated,
MoS2 is 83 % clamped-ion. Measuring our clamped-ion number separately is what
says *which* half of our answer carries the discrepancy against theirs. It
costs one cheap SCF per tube; the relaxed series is already on disk.

    python examples/generate_ci_sets.py                   # write everything
    python examples/generate_ci_sets.py --check           # verify, write nothing
    python examples/generate_ci_sets.py --only Graphene

The POSCARs are *identical* to the relaxed series' starting geometries -- the
same `tube_series` call with the same chiralities -- so `--check` compares
against `<Material>/dft/nanotubes/POSCAR_NN.vasp` where that exists and fails
if a single byte differs. That is the point: the clamped-ion and relaxed runs
must start from the same structure or their difference is not relaxation.

Graphene is here for a reason the other two cannot serve. Its Born charges
vanish by symmetry, so no ionic displacement can polarize it and its
lattice-mediated flexovoltage is **0.0000 exactly** -- the published total
*is* the clamped-ion value, -0.1245 nV.m (GGA). No relaxation is needed, and
is meaningful: there is nothing for the lattice to mediate. That makes it the
only material in the table where the clamped-ion electronic response can be
checked with no ionic term to argue about.
"""

from __future__ import annotations

import argparse
import json
import difflib
import os
import re
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexo2d as fx
from flexo2d.io import POSCAR_FRAC_ATOL, poscar_difference

HERE = os.path.dirname(os.path.abspath(__file__))

# Published clamped-ion and lattice-mediated flexovoltages, nV.m, for the
# manifest to quote.
#
# **GGA, from Table 5 of the Supplemental Material -- not Table I of the main
# text, which is LDA.** Everything here is PBE, so Table I is the wrong
# comparison, and quoting it was this benchmark's largest single error: the
# "~9 % method floor" it appeared to show was the reference's own LDA -> PBE
# difference. Those differences are +9.8 % (C), +7.5 % (P zigzag), +31.8 %
# (BN), +22.1 % (MoS2), -49.2 % (Si), with a sign flip for P (armchair) --
# the same size as the disagreement being measured.
#
# Keyed by the material's own name, hence `name.split("_")[0]` below: an
# `_armchair` set is the same material rolled the other way. Phosphorene is
# the one material where that matters, and its armchair row is picked up by
# the analyser, which keys on the set.
PUBLISHED_CI = {"hBN": -0.0502, "MoS2": -0.3301, "Graphene": -0.1245,
                "Phosphorene": 0.2495, "WSe2": -0.3739, "SnS2": 0.1763}
PUBLISHED_LM = {"hBN": -0.1760, "MoS2": -0.0395, "Graphene": 0.0000,
                "Phosphorene": -0.0105, "WSe2": -0.0531, "SnS2": 0.1467}

#: The totals as Table 5 *prints* them, which is not always the sum of the
#: two parts: the reference rounds all three entries independently, so WSe2's
#: parts sum to -0.4270 against a printed -0.4269 and SnS2's to +0.3230
#: against +0.3229. Quoting a sum as though it were the paper's own number is
#: a small misquote, and the kind that survives because it looks right.
PUBLISHED_TOTAL = {"hBN": -0.2262, "MoS2": -0.3696, "Graphene": -0.1245,
                   "Phosphorene": 0.2390, "WSe2": -0.4269, "SnS2": 0.3229}

#: Table I of the main text, LDA. Quoted beside the GGA values in every
#: manifest so the functional difference is visible rather than silently
#: absorbed into our error.
PUBLISHED_CI_LDA = {"hBN": -0.0381, "MoS2": -0.2704, "Graphene": -0.1134,
                    "Phosphorene": 0.2320, "WSe2": -0.3158, "SnS2": 0.1864}


#: What each set is *for*, carried into its `MANIFEST.md`.
#:
#: A directory full of inputs should say why it exists rather than leaving
#: that in a commit message, and a regenerated set must not leave a MANIFEST
#: describing the previous experiment -- which is how `nanotubes_CI/`'s
#: manifest once came to claim a subtraction that cancels "everything that is
#: not the interface".
#:
#: These describe finished measurements. Both h-BN and MoS2 were re-rolled
#: from their own relaxed primitive cells after the sheets they had been
#: built on were found to be compressed, and both halves have since been run.
#: The sets the correction replaced are no longer in this repository; they
#: were moved to `example_old_cell_not_relaxed/` so that nothing here
#: describes two parallel families of the same experiment.
NOTE_CI_HBN = """h-BN rolled from its **relaxed** primitive cell:
`a = 2.5130 A`, flat.

This set is the clamped-ion condition itself -- one static SCF per tube on
the rigid roll, no subtraction. It measured `phi^CI = -0.0498 nV.m` against a
published GGA `-0.0502`, **-0.9 %**, inside its own 2.2 % leave-one-out
spread on the intercept.

**It replaced a set rolled from a sheet that was 0.358 % compressed**, the
largest residual strain of any sheet here, which gave `-0.0548` (+9.2 %).
h-BN is the clean half of that test because it is flat and two-atom: both
sites are fixed by symmetry, so `a` is the only structural parameter there
is and the sheet could not have been wrong in any other way. The sensitivity
is severe -- 0.358 % in `a` moved `phi^CI` by 9.2 %, an amplification of 26."""

NOTE_CI_MOS2 = """1H-MoS2 rolled from its **relaxed** primitive cell:
`a = 3.1844 A`, S-S height `3.1241 A`.

This set is the clamped-ion condition itself -- one static SCF per tube on
the rigid roll, no subtraction. It measured `phi^CI = -0.3361 nV.m` against a
published GGA `-0.3301`, **+1.8 %**, where the sheet it replaced gave
`-0.3607`, +9.3 %. That closed 80 % of the gap.

The residual is 1.8x this set's own 1.0 % leave-one-out spread, so something
small is probably still there. At MoS2's measured sensitivity of 67 % of
`phi^CI` per 1 % of `a` it needs only **0.027 % more in `a`** -- 0.86 mA --
to account for. `lattice_encut450/` tested the obvious candidate, a cutoff
mismatch between the ENCUT 700 relaxation and the ENCUT 450 tube runs, and
**ruled it out**: MoS2's equilibrium moves only +0.0059 % between the two
cutoffs, five times too little.

MoS2 is a trilayer, `h = 0.1577 nm`, so the outer S shell carries
`h/R = 15.0 %` strain at the tightest tube. That strain is not an error -- it
is what the clamped-ion condition *means* for a sheet of finite thickness --
but it is why the raw flexovoltage drifts 8 % across the series and the
`kappa -> 0` extrapolation is doing real work."""

#: The relaxed counterparts. Written per material because `phi^LM` is 78 % of
#: h-BN's published total and 11 % of MoS2's, and the DFT cost runs the other
#: way -- which is why one of them was never in doubt and the other had to be
#: argued for.
NOTE_LM_HBN = """The same six tubes with the ions free, so this set gives
`phi^total` and `phi^LM = phi^total - phi^CI(nanotubes_CI/)`.

**For h-BN the lattice-mediated term is the large one**: the published GGA
split is `-0.0502` clamped against `-0.1760` lattice-mediated, so `phi^LM`
carries **78 %** of the `-0.2262` total. Measured here: `phi^total = -0.2219`
(**-1.9 %**) and `phi^LM = -0.1721` (**-2.2 %**), with the clamped-ion share
coming out at 22 % against the reference's own 22 %.

`phi^LM` is a difference of two fitted intercepts, not a measurement. For
h-BN it is the well-conditioned one: propagating the 2.2 % and 0.6 %
leave-one-out spreads through the subtraction gives **+-1.0 %**.

Seeded from `MLP_orb/nanotubes/`; `PROVENANCE.md` says what that means and
`nanotubes_roll_control/` is the check that the seeding did not change which
minimum the DFT found. Cost: 3.9 h for the set."""

NOTE_LM_MOS2 = """The same six tubes with the ions free, so this set gives
`phi^total` and `phi^LM = phi^total - phi^CI(nanotubes_CI/)`.

**For MoS2 the lattice-mediated term is the small one**: the published GGA
split is `-0.3301` clamped against `-0.0395` lattice-mediated, so `phi^LM`
carries **11 %** of the `-0.3696` total, against h-BN's 78 %. Measured here:
`phi^total = -0.3774` (**+2.1 %**) and `phi^LM = -0.0413` (**+4.6 %**), with
the clamped-ion share at 89 % against the reference's own 89 %.

**Read that +4.6 % against its own error bar, not against zero.** `phi^LM` is
`phi^total - phi^CI` and the clamped-ion term is 89 % of the total here, so
propagating the 1.0 % and 0.6 % leave-one-out spreads through the subtraction
leaves `phi^LM` with **+-9.8 %**. The deviation is half of that.

Every tube ran at `1 1 7` and `EDIFF = 1E-06`, which the series this replaced
did not: its tube 05 ran at `1 1 3` and its tubes 02-05 at `1E-05`, and
`drop_relaxed=(5,)` was live because of it. This set needs no such exception.

Seeded from `MLP_orb/nanotubes/`, which is what made it affordable: the
roll-control tube took 52 ionic steps and 6.2 h from the rigid roll against
10 steps and 1.3 h from the seed. Cost: 28.3 h for the set, against the 58 h
estimated before seeding."""


MATERIALS = {
    # The two sets already run. Listed so they are reproducible rather than
    # hand-made, and so --check can prove the shipped POSCARs are these.
    "hBN": dict(
        poscar="hBN/POSCAR",
        chiralities=[(n, n) for n in (10, 11, 13, 14, 17, 20)],
        nkz=7,
        # Flat and 2-atom, so both sites are fixed by symmetry and a static
        # E(a) scan is exact. This scan answered whether the sheet this
        # material used to be rolled from really was compressed or whether
        # the stress it reported was mostly Pulay: of the +4.93 kB its flat
        # cell showed at ENCUT 450, -1.93 kB is Pulay and +6.86 kB is
        # genuine strain -- more than the raw number, not less.
        lattice=True,
        # E(a) at the PRODUCTION cutoff as well. The sheet is relaxed at
        # ENCUT 700 while every tube SCF runs at 450, so "rolled from the
        # relaxed primitive cell" is a claim about 700 eV and the tubes are
        # not at 700 eV. Measured: +0.029 % between the two cutoffs, which
        # at this material's sensitivity is 0.8 pp of phi^CI.
        lattice_cutoffs=(700, 450),
        # The ENCUT 700 scan is a finished record centred on a = 2.5040 A,
        # the sheet whose replacement its own minimum produced. It is not
        # regenerated from the current POSCAR; see write_lattice_scan.
        lattice_historical={700: "centred on a = 2.5040 A, the superseded "
                                 "sheet, now in example_old_cell_not_relaxed/"},
        bec=True,
        # The DFPT run on disk predates this sheet: it is at a = 2.5040 A.
        bec_sheet="a = 2.5040 A",
        bond=("B", "N", 3),
        relaxed_set=True,
        relaxed_note=NOTE_LM_HBN,
        note=NOTE_CI_HBN,
    ),
    "MoS2": dict(
        poscar="MoS2/POSCAR",
        chiralities=[(n, n) for n in (12, 13, 15, 17, 20, 24)],
        nkz=7,
        bond=("Mo", "S", 6),
        # The scan exists, but it relaxes. The S height is a free internal
        # coordinate, so E(a) has to be min_z E(a, z) at every a; a static
        # NSW = 0 scan would measure a constrained curve whose minimum sits
        # at the wrong a, and would converge perfectly well while doing it.
        # See INCAR_LATTICE_RELAX.
        lattice=True,
        lattice_relax=True,
        # See the h-BN entry. Measured for MoS2: +0.0059 %, five times
        # smaller, which is what ruled the cutoff out as the explanation for
        # this material's residual +1.8 %.
        lattice_cutoffs=(700, 450),
        # See the h-BN entry: the ENCUT 700 scan is the finished record
        # that produced this sheet, centred on the one it replaced.
        lattice_historical={700: "centred on a = 3.1800 A, the superseded "
                                 "sheet, now in example_old_cell_not_relaxed/"},
        bec=True,
        # The DFPT run on disk predates this sheet: it is at a = 3.1800 A.
        bec_sheet="a = 3.1800 A",
        relaxed_set=True,
        relaxed_note=NOTE_LM_MOS2,
        note=NOTE_CI_MOS2,
    ),
    # New. Zigzag, not armchair, and the reason is electronic -- see below.
    "Graphene": dict(
        poscar="Graphene/POSCAR",
        chiralities=[(n, 0) for n in (17, 20, 23, 26, 29, 32)],
        nkz=9,
        lattice=True,
        # Two cutoffs, like h-BN and MoS2. Without the 450 entry the
        # production-cutoff scan is INVISIBLE to `--check`: the directory can
        # hold seven finished runs and a published result while nothing has
        # ever compared its INCAR, KPOINTS or cells against what this script
        # writes. That is how `lattice_encut450/INCAR` came to carry the
        # 700 eV template's "NOT the production 450" comment beside
        # `ENCUT = 450`.
        lattice_cutoffs=(700, 450),
        bond=("C", "C", 3),
        note="Graphene, a = 2.4680 A (the sheet in Graphene/POSCAR; "
             "lattice/ puts the E(a) minimum at 2.46765 A, so it carries "
             "+0.014 % -- see below). Flat, "
             "h = 0, monatomic.\n\n"
             "**Zigzag, where the other two are armchair, and that is "
             "deliberate.** Every armchair\n(n,n) carbon tube is metallic -- "
             "the band crossing is symmetry-protected and does not\nclose as "
             "R grows -- so its free carriers screen the radial dipole and "
             "its kappa -> 0\nlimit is a 1D metal's flexovoltage, not flat "
             "graphene's. A zigzag (n,0) tube with\n`n % 3 != 0` is "
             "semiconducting, with a gap that falls as 1/R and vanishes in "
             "the\nsame limit the extrapolation takes, so it approaches the "
             "flat semimetal from the\ninsulating side. Every n here is "
             "2 mod 3, one family, no level crossing along the\nseries. The "
             "price is 1.73x the atoms per nm of radius, because the zigzag "
             "axial\nperiod is a*sqrt(3) instead of a.",
    ),
    # Two armchair tubes at the ends of the same radius range, as a control
    # on exactly that argument. If metallic screening does not matter these
    # land on the zigzag fit; if it does, they will not, and that is worth
    # knowing before the zigzag numbers are believed.
    # Phosphorene. The |Z*| test, and the one material where the *direction*
    # has to be chosen rather than inherited.
    "Phosphorene": dict(
        poscar="Phosphorene/POSCAR",
        chiralities=[(n, 0) for n in (13, 15, 18, 20, 23, 26)],
        nkz=5,
        bond=("P", "P", 3),
        # Orthorhombic: a = 3.300 A (zigzag) and b = 4.620 A (armchair) are
        # independent, so one scan per axis. Puckered, so both relax.
        lattice=("a", "b"),
        lattice_relax=True,
        # No relaxed counterpart. `Phosphorene/dft/nanotubes/` holds the
        # *armchair* (0,n) tubes, which are different structures, not the
        # same ones relaxed -- so there is nothing here to subtract and the
        # clamped-ion number stands against the published one directly.
        # Which is fine: the published lattice-mediated part for zigzag is
        # -0.0151 against a clamped-ion +0.2320, i.e. 7 %.
        relaxed=None,
        note="Phosphorene, a = 3.300 A (zigzag) x b = 4.620 A (armchair), "
             "4 atoms, puckered\nwith h = 0.105 nm.\n\n"
             "**Zigzag (n,0): the circumference runs along the zigzag axis, "
             "so the sheet curves\nalong zigzag and the tube axis is the "
             "armchair direction (T = 0.462 nm).** The\n"
             "published clamped-ion flexovoltage splits by direction and the "
             "two values are\nnothing like each other -- `+0.2320` nV.m "
             "zigzag against `-0.0130` armchair, a factor\nof 18 and "
             "opposite in sign. Zigzag is the one worth measuring: it is the "
             "largest\nclamped-ion term in the whole of Table 1 and the only "
             "positive one, where armchair\nis small enough that this "
             "package's own systematic error would swallow it.\n\n"
             "That choice also settles a question this project has been "
             "carrying. The existing\n`nanotubes/` series is `(0,n)` -- "
             "circumference along armchair -- and `docs/validation.md`\n"
             "records its extrapolated total as `+0.002` nV.m against "
             "`+0.217` zigzag and `-0.059`\narmchair, concluding that it "
             "matches *neither* and that phosphorene is unresolved. If\nthe "
             "direction assignment were the problem, this set lands near "
             "`+0.232`. If instead\nthe extrapolation is the problem -- raw "
             "`phi` here needs `R >= 9.19` nm for 1 %, far\nbeyond the "
             "1.37 nm reached -- then this set fails too, and in that case "
             "the\nleave-one-out spread is the number to report, not the "
             "intercept.",
    ),
    # The same six geometries the relaxed series already ran, so that total
    # can finally be split into its clamped-ion and lattice-mediated parts
    # the way h-BN's and MoS2's were.
    "Phosphorene_armchair": dict(
        poscar="Phosphorene/POSCAR",
        chiralities=[(0, n) for n in (10, 11, 13, 14, 17, 20)],
        nkz=7,
        bond=("P", "P", 3),
        subdir="nanotubes_CI_armchair",
        relaxed="nanotubes",
        known_relaxed_mismatch={
            1: "nanotubes/POSCAR_01.vasp is a VASP-written file (comment "
               "truncated at exactly 40\n      characters, VASP-formatted "
               "scale) sitting 0.081 A off the rigid roll, and the\n      "
               "relaxed run started from it -- so that tube is not this "
               "geometry relaxed.\n      Excluded from the decomposition by "
               "drop_relaxed=(1,) in analyse_dft_sets.py.\n      Re-running "
               "the relaxed (0,11) from POSCAR_01.vasp as written here "
               "restores it.",
        },
        # (0,11), index 01, cannot be subtracted. Its template
        # `nanotubes/POSCAR_01.vasp` is a VASP-written file -- the comment
        # line is truncated at exactly 40 characters and the scale is
        # VASP-formatted -- sitting 0.081 A off the rigid roll, and the
        # relaxed run started from *that*, not from the roll (verified: the
        # run's own POSCAR is byte-identical to the template, and its CONTCAR
        # is a further 0.307 A away). A clamped-ion run on the roll is
        # therefore not the same geometry relaxed, and the difference is
        # neither clamped nor relaxed. The clamped-ion set stays on the roll,
        # because the roll *is* the clamped-ion condition; the defect is in
        # the relaxed series, and `drop_relaxed=(1,)` in
        # analyse_dft_sets.py excludes it from the decomposition. Re-running
        # the relaxed (0,11) tube from `POSCAR_01.vasp` as this script writes
        # it would restore the sixth point.
        note="Phosphorene armchair (0,n): the circumference runs along the "
             "armchair axis, so the\nsheet curves along armchair and the "
             "tube axis is the zigzag direction\n(T = 0.330 nm). These are "
             "byte-for-byte the geometries "
             "`Phosphorene/dft/nanotubes/`\nalready relaxed, so this set "
             "splits that total into clamped-ion and\nlattice-mediated "
             "parts.\n\n"
             "The published split here is `-0.0130` clamped-ion and "
             "`-0.0461` lattice-mediated:\n**22 % clamped-ion**, the most "
             "lattice-dominated entry in Table 1, more so even than\n"
             "h-BN's 19 %. So this is the set that tests the "
             "lattice-mediated machinery, where the\nzigzag set tests the "
             "electronic one. Do not read a *relative* error off `-0.0130` "
             "--\nit is smaller than this package's absolute scatter. Read "
             "the absolute difference,\nand read the CI/LM *ratio*, which is "
             "what reproduced well for h-BN and MoS2.\n\n"
             "`nkz = 7` against the zigzag set's 5 is not an inconsistency: "
             "`7 x 0.330 = 2.310` nm\nand `5 x 0.462 = 2.310` nm, so the two "
             "series sample the same axial length.",
    ),
    # The two transition-metal dichalcogenides, added to test one specific
    # claim. Against the correct (GGA) reference the four materials already
    # run split cleanly in two: the homopolar pair is reproduced essentially
    # exactly (graphene x0.989, phosphorene zigzag x1.015, bracketing the
    # reference 2.6 pp apart), and the heteropolar pair carries a common
    # **+9.2 %** -- +9.2 for h-BN and +9.3 for MoS2, agreeing to 0.1 pp while
    # their in-plane Born charges differ by 2.8x. Within that pair the
    # systematic is multiplicative and not additive, decided without a fit:
    # the two clamped-ion values differ 6.6x, their absolute errors differ
    # 6.7x, and their ratios agree to 0.1 %.
    #
    # Two materials and one number each is a thin basis for "a constant
    # factor". These two are chosen to make it a falsifiable prediction.
    "WSe2": dict(
        poscar="WSe2/POSCAR",
        # Deliberately MoS2's own n, so h/R lands on 15.3 % .. 7.6 % against
        # MoS2's 15.0 % .. 7.5 % -- a 2 % match on the one parameter that
        # controls how much work the kappa -> 0 extrapolation has to do --
        # and the atom counts are identical at 72 .. 144.
        chiralities=[(n, n) for n in (12, 13, 15, 17, 20, 24)],
        nkz=7,
        bond=("W", "Se", 6),
        lattice=True,
        lattice_relax=True,
        bec=True,
        relaxed_set=True,
        note="1H-WSe2, a = 3.3223 A, h = 0.1680 nm. Same structure type as "
             "MoS2, same\nchiralities, same k-mesh: the only things that "
             "change are the two elements.\n\n"
             "**The controlled replication.** The published GGA clamped-ion "
             "value is `-0.3739` nV.m\n(Table 5 of the supplement; the LDA "
             "Table I of the main text says `-0.3158`, and using\nthat was "
             "this benchmark's largest error). If the heteropolar excess is "
             "the constant\nfactor the h-BN/MoS2 pair suggests, this set "
             "lands at\n\n    phi^CI = -0.3739 x 1.0922 = **-0.4084 nV.m**\n\n"
             "and if instead the excess is a property of the particular "
             "elements -- a PAW or\npseudopotential artifact, which W_sv "
             "with its 14 valence electrons and 5d shell is\nthe natural "
             "place to expose -- it does not. Mo -> W is a much bigger change "
             "of\npseudopotential than S -> Se, so a factor that survives "
             "here is not an element\neffect.\n\n"
             "`nkz = 7` matches h-BN's and MoS2's. At T = 3.3223 A that is "
             "2.33 nm of axial\nsampling against MoS2's 2.23 nm, so this "
             "series is sampled marginally *denser* than\nthe one it is "
             "being compared with -- the safe direction for a difference "
             "that is\nmeant to be read as physics.\n\n"
             "No spin-orbit coupling, deliberately: the reference does not "
             "include it, and W is\nexactly where it would matter most. "
             "That makes the comparison like-for-like and\nmakes this set "
             "silent about the real WSe2.",
    ),
    "SnS2": dict(
        poscar="SnS2/POSCAR",
        # a = 3.70 A is 16 % longer than MoS2's, so MoS2's n would give a
        # milder curvature range (12.1 % .. 6.0 %) on bigger cells. These n
        # put h/R at 14.5 % .. 7.2 % against MoS2's 15.0 % .. 7.5 % and cost
        # 60 .. 120 atoms instead of 72 .. 144.
        chiralities=[(n, n) for n in (10, 11, 13, 14, 17, 20)],
        nkz=7,
        bond=("Sn", "S", 6),
        lattice=True,
        lattice_relax=True,
        bec=True,
        relaxed_set=True,
        note="1T-SnS2, a = 3.7000 A, h = 0.1478 nm. Octahedral, not trigonal "
             "prismatic.\n\n"
             "**The hard test, and the only one that can falsify the "
             "multiplicative reading.**\nThree things differ from the "
             "heteropolar pair at once, and each is the point:\n\n"
             "1. **The sign.** Published GGA `phi^CI = +0.1763` nV.m, where "
             "h-BN and MoS2 are both\n   negative. Two hypotheses that are "
             "indistinguishable on negative values come\n   apart here. A "
             "multiplicative systematic -- our magnitude 9.2 % too large, "
             "sign\n   preserved -- predicts `+0.1926`. A systematic that "
             "pushes phi toward negative by\n   9.2 % of its magnitude "
             "predicts `+0.1600`. Those differ by 0.033 nV.m, which is\n   "
             "20 % and far outside the 0.4-2.9 % that this package's two "
             "observables disagree\n   by on the same SCF. One run decides "
             "it.\n\n"
             "2. **The mirror.** 1H-MoS2 and flat h-BN both have `sigma_h`; "
             "1T-SnS2 has inversion\n   instead, with no z -> -z mirror at "
             "all. Both forbid a dipole in the flat sheet, so\n   both are "
             "legitimate, but they are different symmetries and the rigid "
             "roll places\n   its neutral surface on a mirror plane. "
             "Phosphorene is the existing precedent for\n   an "
             "inversion-only sheet and it came out at x1.015, so the "
             "machinery handles the\n   case -- but phosphorene is also "
             "homopolar, so no run so far has had both a\n   nonzero Born "
             "charge and no `sigma_h`.\n\n"
             "3. **The balance.** `+0.1763` clamped-ion against `+0.1467` "
             "lattice-mediated: **55 %\n   clamped-ion**, the only "
             "near-balanced entry in the table, where h-BN is 22 % and\n   "
             "MoS2 89 %. So the relaxed counterpart here is not a "
             "formality; it carries nearly\n   half the answer, and it is "
             "why `relaxed_set=True` writes it.\n\n"
             "Also the most functional-stable row in the reference: LDA "
             "`+0.1864` to GGA `+0.1763`\nis only `-5.4 %`, against `+31.8 "
             "%` for h-BN and `+22.1 %` for MoS2. Whatever this\nset "
             "measures, it will not be a disguised functional difference.",
    ),
    "Graphene_armchair": dict(
        poscar="Graphene/POSCAR",
        chiralities=[(10, 10), (20, 20)],
        nkz=15,
        bond=("C", "C", 3),
        subdir="nanotubes_CI_armchair",
        note="Graphene armchair control, 2 tubes. R = 0.680 and 1.360 nm, "
             "which bracket the zigzag\nseries and match the h-BN radii "
             "(0.690, 1.381 nm) to better than 2 %. These tubes are\n"
             "**metallic**, which is the whole point of running them: they "
             "test whether the\nflexovoltage of a carbon tube depends on "
             "whether its bands cross the Fermi level.\n`nkz = 15` not 9, so "
             "that 15 x 0.2466 nm = 3.70 nm of axial sampling matches the "
             "zigzag\nset's 9 x 0.4271 nm = 3.84 nm -- a metal needs at "
             "least that, and comparing two\nk-meshes would confound the "
             "answer.",
    ),
}

# Lattice-constant check for graphene, as offsets in Angstrom from whatever
# `examples/Graphene/POSCAR` says. Offsets, not absolute values, because the
# sheet is the single source of truth: change it and the bracket follows.
#
# Why this exists at all when the sheet is already PBE-relaxed: h-BN's sheet
# sits at a = 2.504 A, about 0.27 % below its PBE equilibrium, so its flat
# sheet carries sigma_xx = sigma_yy = +4.83 kB and every tube rolled from it
# inherits a constant 0.245 % axial tension. A strain that does not vanish as
# kappa -> 0 survives the extrapolation, which makes it a candidate for the
# offset against the published flexovoltages. Graphene is only a clean test
# of the clamped-ion term if it does not repeat that -- and "already relaxed"
# is a claim about some particular cutoff, POTCAR and k-mesh, which may not
# be these. Seven minutes of 2-atom runs settles it instead of assuming it.
LATTICE_OFFSETS = [-0.018, -0.012, -0.006, 0.0, 0.006, 0.012, 0.018]

#: Per-axis overrides, in Angstrom, for a sheet whose two in-plane directions
#: have very different stiffness.
#:
#: The energy route is the Pulay-free one and it is the one that has to be
#: resolvable. A uniaxial scan's energy varies as `u = (1/2) C_kk eps^2 A`, so
#: at a *fixed* range in `eps` a soft axis gives proportionally less signal.
#: Phosphorene's armchair axis has `C_22 ~ 26` N/m against zigzag's
#: `C_11 ~ 105`, a factor of 4, so the default +-0.018 A on `b` spans only
#: about **0.19 meV** of total energy against the `a` scan's **1.5 meV** --
#: eight times less, on a curve whose minimum then cannot be located to
#: better than a few tenths of a per cent. The fix is to widen `b` by
#: `sqrt(C_11 / C_22) = 2.0`, which equalises the two:
#:
#:     a: +-0.018 A = +-0.55 %  ->  (1/2)(105)(0.00545)^2 A_cell = 1.49 meV
#:     b: +-0.051 A = +-1.10 %  ->  (1/2)( 26)(0.01104)^2 A_cell = 1.51 meV
#:
#: +-1.1 % is still well inside phosphorene's linear-elastic range. The
#: *stress* route needs no such widening -- 0.5 kB at the narrow range is
#: already far above the 0.003 kB fit residuals -- but a scan that can only
#: be read one way is not worth the queue time.
#: The same reasoning applies between *materials*, not only between the two
#: axes of one. A biaxial scan's energy varies as `u = (1/2) C eps^2 A` with
#: `C = E_2D / (1 - nu)` and `A` the cell area, so matching the readable
#: signal across materials means `delta_a ~ a / sqrt(C A)`. Taking MoS2's
#: finished scan as the reference, whose +-0.018 A spans about 1.5 meV:
#:
#:     MoS2   a = 3.1800  C = 173  A =  8.76 A^2   +-0.018 A = +-0.57 %  1.52 meV
#:     WSe2   a = 3.3223  C = 147  A =  9.56 A^2   +-0.021 A = +-0.63 %  1.75 meV
#:     SnS2   a = 3.7000  C = 100  A = 11.86 A^2   +-0.024 A = +-0.65 %  1.56 meV
#:
#: SnS2 is the soft one and needs the widest bracket; both stay under 0.7 %,
#: well inside linear elasticity, and both keep a round step (0.007, 0.008).
#: The `C` here are literature estimates (E_2D = 119 N/m, nu = 0.19 for
#: WSe2; 78 N/m, nu = 0.22 for SnS2) used ONLY to size the bracket -- the
#: scan measures `C` itself, and that measurement is the check on this
#: sizing rather than a use of it.
LATTICE_OFFSETS_BY_AXIS = {
    ("Phosphorene", "b"): [-0.051, -0.034, -0.017, 0.0, 0.017, 0.034, 0.051],
    ("WSe2", None): [-0.021, -0.014, -0.007, 0.0, 0.007, 0.014, 0.021],
    ("SnS2", None): [-0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024],
}

INCAR_CI = """ISTART =  0
ICHARG =  2            (fresh SCF -- there is no CHGCAR for this geometry)
ISPIN  =  1
LREAL  = .FALSE.
ENCUT  =  450          (must match the relaxed runs exactly)
ADDGRID= .TRUE.        (must match -- it sets the FFT grid)
PREC   = Accurate
NCORE  =  8
ISMEAR =  0
SIGMA  =  0.05
NELM   =  90
NELMIN =  6
EDIFF  =  1E-06
NSW    =  0            ! the ions must NOT move -- that is the whole point
IBRION = -1
LVHAR  = .TRUE.
LCHARG = .TRUE.
LWAVE  = .FALSE.
LAECHG = .FALSE.
SYMPREC = 1E-4
"""

INCAR_LATTICE = """ISTART =  0
ICHARG =  2
ISPIN  =  1
LREAL  = .FALSE.
ENCUT  =  700          ! NOT the production 450 -- see below
ADDGRID= .TRUE.
PREC   = Accurate
NCORE  =  8
ISMEAR =  0
SIGMA  =  0.05
NELM   =  90
NELMIN =  6
EDIFF  =  1E-08        (tighter: this is an energy *difference* of ~1 meV)
NSW    =  0            ! both sites are fixed by symmetry; nothing to relax
IBRION = -1
ISIF   =  2            (so the stress tensor is computed and printed)
LCHARG = .FALSE.
LWAVE  = .FALSE.
SYMPREC = 1E-4
"""

# The scan changes the cell at a fixed energy cutoff, so the number of plane
# waves changes with it: Pulay error, which biases the equilibrium lattice
# constant by of order 0.1 % at a production cutoff. The whole point of the
# scan is to resolve 0.27 %, so it has to be run well above production --
# 700 eV is 1.75x the C PAW's ENMAX of 400. The production runs stay at 450
# so they match h-BN and MoS2 exactly.
#
# Then one more static run, at the chosen `a` and the *production* cutoff, to
# report the residual stress on the same footing as h-BN's +4.83 kB -- which
# was itself measured at 450 eV, so quoting a 700 eV stress beside it would
# compare two different things.
INCAR_STRESS = INCAR_LATTICE.replace(
    "ENCUT  =  700          ! NOT the production 450 -- see below",
    "ENCUT  =  450          (the production cutoff, to match h-BN and MoS2)")

# h-BN and graphene are 2-atom cells whose every site is pinned by symmetry,
# so E(a) at NSW = 0 is already the Born-Oppenheimer curve. MoS2 is not: the
# S height above the Mo plane is a free internal coordinate, and it moves when
# a moves. Holding it fixed would measure the energy of a *constrained* cell,
# whose minimum sits at the wrong a by however much the two coordinates are
# coupled -- and it would do so silently, because the run converges fine.
#
# The fix is not a 2D scan over (a, z_S). `ISIF = 2` keeps the cell exactly as
# given and relaxes the ions inside it, which is precisely the constrained
# minimisation E(a) = min_z E(a, z) that the curve is supposed to be. Symmetry
# does the rest: ISYM leaves Mo at the origin and keeps the two S mirror
# images together, so the only coordinate with anywhere to go is the one that
# should move. The stress is then read at the relaxed internal geometry, which
# is the only place sigma_xx(a) = 0 means anything.
#
# EDIFFG is on forces, not energy, and tight: 1e-3 eV/A is well below the
# force a 0.006 A step in `a` induces, so the relaxation is not what limits
# the scan.
INCAR_LATTICE_RELAX = (
    INCAR_LATTICE
    .replace("NSW    =  0            ! both sites are fixed by symmetry; "
             "nothing to relax",
             "NSW    =  60           ! the S height is free and must relax "
             "at every a")
    .replace("IBRION = -1",
             "IBRION =  2\nEDIFFG = -1E-03        (force criterion, "
             "not energy -- see below)"))

INCAR_STRESS_RELAX = INCAR_LATTICE_RELAX.replace(
    "ENCUT  =  700          ! NOT the production 450 -- see below",
    "ENCUT  =  450          (the production cutoff, to match h-BN and MoS2)")

#: The relaxed counterpart of a clamped-ion tube set: the same POSCARs, the
#: same cutoff, the same k-mesh, the same cutoff-dependent tags -- and the
#: ions free. The decomposition `phi^LM = phi^total - phi^CI` is a
#: *subtraction of two runs*, so every setting that is not "do the ions
#: move" has to be identical or the difference carries the settings too.
#:
#: The h-BN and MoS2 relaxed series on disk do not meet that bar: they were
#: run before the clamped-ion sets existed, with no `PREC` line (so VASP's
#: default `Normal`, against the clamped-ion runs' `Accurate`) and, for one
#: MoS2 tube, `EDIFF = 1E-05` against `1E-06`. Those are small, but they are
#: unquantified, and `TODO.md` carries a re-run to bound them. Deriving this
#: INCAR from `INCAR_CI` by changing only the ionic tags means the two new
#: materials have no such gap: their clamped-ion and relaxed runs differ in
#: exactly one thing.
#:
#: `LVHAR` is kept, which the existing relaxed series did not have, so the
#: local-potential observable is available on both halves and the
#: decomposition can be done twice independently.
INCAR_TUBE_RELAX = (
    INCAR_CI
    .replace("NSW    =  0            ! the ions must NOT move -- that is "
             "the whole point",
             "NSW    =  200          ! the ions DO move -- this is the "
             "other half of the split")
    .replace("IBRION = -1",
             "IBRION =  2\nISIF   =  2            (ions only; the tube cell "
             "is vacuum and must not move)\n"
             "EDIFFG = -5E-03        (force criterion, matching the h-BN "
             "and MoS2 relaxed series)"))

#: Born effective charges by DFPT on the flat primitive cell. Byte-for-byte
#: the INCAR and KPOINTS the finished `examples/hBN/BEC/` and
#: `examples/MoS2/BEC/` runs used, so `--check` validates those two against
#: this script and the new materials are measured the same way rather than a
#: better way. `ENCUT = 520` is higher than the production 450 and is not a
#: mismatch: no quantity here is subtracted from a 450 eV run.
#:
#: 11x11x1 is a fixed mesh, not a fixed spacing, despite what the header
#: line says -- it is what both finished runs used. For the two new sheets
#: that errs dense rather than coarse: at a = 3.32 and 3.70 A the spacing is
#: 0.0274 and 0.0246 A^-1, against h-BN's 0.0363 and MoS2's 0.0286.
INCAR_BEC = """Global Parameters
ISTART =  1            (Read existing wavefunction, if there)
ISPIN  =  1            (Non-Spin polarised DFT)
LREAL  = .FALSE.       (Projection operators: automatic)
ENCUT  =  520        (Cut-off energy for plane wave basis set, in eV)
LWAVE  = .FALSE.        (Write WAVECAR or not)
LCHARG = .TRUE.        (Write CHGCAR or not)
ADDGRID= .TRUE.        (Increase grid, helps GGA convergence)
Electronic Relaxation
ISMEAR =  0            (Gaussian smearing, metals:1)
SIGMA  =  0.05         (Smearing value in eV, metals:0.2)
NELM   =  90           (Max electronic SCF steps)
NELMIN =  6            (Min electronic SCF steps)
EDIFF  =  1E-06        (SCF energy convergence, in eV)
LEPSILON = .TRUE. 
PREC   = Accurate
"""

KPOINTS_BEC = """K-Spacing Value to Generate K-Mesh: 0.060
0
Gamma
  11  11   1
0.0  0.0  0.0
"""


def kpoints(nkz: int, spacing: float = 0.060) -> str:
    """KPOINTS for a tube: vacuum along a and b, so only c is sampled."""
    return (f"K-Spacing Value to Generate K-Mesh: {spacing:.3f}\n"
            f"0\nGamma\n 1   1   {nkz}\n0.0  0.0  0.0\n")


#: In-plane mesh for the flat primitive cell. Dense in every case, because
#: what is wanted is an energy *difference* of order 1 meV across steps in `a`
#: of 0.006 A -- and because these are 2- and 3-atom cells, so density is
#: free. The reason differs by material and is worth recording: graphene is a
#: semimetal, so its occupations are the delicate part; h-BN and MoS2 are
#: gapped, so theirs are not, but MoS2's scan also has to converge *forces*
#: on the S height, which is slower in k than the energy is.
SHEET_MESH_WHY = {
    # Byte-for-byte the string the finished graphene scan ran with.
    "Graphene": "graphene is a semimetal and this is an energy difference",
    # Also byte-for-byte what its finished scan ran with. The mesh is the
    # same 24x24x1 either way; only this sentence would have changed, and a
    # cosmetic diff against a completed run is noise, not information.
    "hBN": "graphene is a semimetal and this is an energy difference",
    "MoS2": "gapped, but the S height relaxes here and forces converge "
            "slower in k than energies",
    "Phosphorene": "anisotropic cell, so the mesh follows it; gapped, but "
                   "the pucker relaxes here",
    # Same reason as MoS2: gapped, but the chalcogen height is the free
    # coordinate and it is forces, not energies, that set the k-requirement.
    "WSe2": "gapped, but the Se height relaxes here and forces converge "
            "slower in k than energies",
    "SnS2": "gapped, but the S height relaxes here and forces converge "
            "slower in k than energies",
}


def kpoints_sheet(mat: str, n: int = 24, cell=None) -> str:
    """Gamma-centred in-plane mesh for a flat primitive cell.

    `n` divisions along the *shorter* in-plane axis, and proportionally fewer
    along a longer one, so the sampling density is the same in both
    directions. For a hexagonal sheet the two are equal and this is the plain
    `n x n`. For phosphorene, `b/a = 1.40`, and an `n x n` mesh would
    oversample `b` by 40 % -- harmless for the answer, but it is the long axis
    of a 4-atom cell being paid for twice over, and a mesh that does not
    follow the cell is the sort of thing that quietly stops following it.
    """
    why = SHEET_MESH_WHY.get(mat, "an energy difference of order 1 meV")
    na = nb = n
    if cell is not None:
        import numpy as _np
        la = float(_np.linalg.norm(cell[0]))
        lb = float(_np.linalg.norm(cell[1]))
        lo = min(la, lb)
        na = max(1, round(n * lo / la))
        nb = max(1, round(n * lo / lb))
    return (f"Gamma-centred {na}x{nb}x1 -- {why}\n"
            f"0\nGamma\n{na}  {nb}   1\n0.0  0.0  0.0\n")


RUN_SH = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --job-name=CI
#SBATCH --time=12:00:00

module load calcua/all
module load VASP/6.4.3-intel-2024a-vtst-204-Wannier90-3.1.0-HDF5-1.14.5-DFTD4-3.7.0

for k in `ls POSCAR_*|sed s/POSCAR_//`
do
  mkdir -p $k
  cd $k
  cp ../INCAR ../POTCAR ../KPOINTS .
  cp ../POSCAR_$k POSCAR
  mpirun vasp_std >>log
  cd ../
done
"""


def bond_range(st, center, shell, nbond):
    """(min, max, gap) of the center-shell bonds; no in-plane wrapping.

    A tube is finite in a and b, so the neighbour search must not wrap there;
    only the axial direction is periodic.
    """
    sp = np.asarray(st.species)
    ci = np.nonzero(sp == center)[0]
    si = np.nonzero(sp == shell)[0]
    d = []
    for k in (-1, 0, 1):
        dd = np.linalg.norm(
            st.positions[si][None, :, :] + np.array((0, 0, k)) @ st.cell
            - st.positions[ci][:, None, :], axis=2)
        if k == 0 and center == shell:
            np.fill_diagonal(dd, np.inf)
        d.append(dd)
    d = np.sort(np.concatenate(d, axis=1), axis=1)
    return (float(d[:, :nbond].min()), float(d[:, :nbond].max()),
            float((d[:, nbond] / d[:, nbond - 1]).min()))


def build(name: str, cfg: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sheet = fx.prepare_sheet(
            fx.read_poscar(os.path.join(HERE, cfg["poscar"])))
        tubes = fx.tube_series(sheet, cfg["chiralities"], vacuum=1.0)
    h = 0.5 * float(sheet.positions[:, 2].max() - sheet.positions[:, 2].min())
    return sheet, tubes, h


def manifest(name: str, cfg: dict, sheet, tubes, h: float) -> str:
    center, shell, nbond = cfg["bond"]
    out = [f"# {name} — clamped-ion nanotube set", "", cfg["note"], ""]
    out += ["## The sheet", "", "```", fx.lattice_report(sheet), "```", ""]
    out += [f"Half-thickness `h = {h:.4f}` nm.", ""]
    out += ["## Tubes — `POSCAR_NN.vasp`", "",
            "| file | (n,m) | kind | R (nm) | 1/R (1/nm) | h/R | axial period (nm) "
            "| atoms | box (nm) | bond range (nm) | gap |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (st, c) in enumerate(tubes):
        lo, hi, gap = bond_range(st, center, shell, nbond)
        out.append(f"| POSCAR_{i:02d}.vasp | ({c.n},{c.m}) | {c.kind} | "
                   f"{c.radius:.4f} | {1 / c.radius:.4f} | {h / c.radius:.3f} | "
                   f"{c.length:.4f} | {st.n_atoms} | {float(st.cell[0, 0]):.3f} | "
                   f"{lo:.4f}–{hi:.4f} | {gap:.3f} |")
    ks = [1 / c.radius for _, c in tubes]
    out += ["",
            f"Curvature spans {min(ks):.3f}–{max(ks):.3f} /nm, a factor of "
            f"{max(ks) / min(ks):.2f}. `gap` is the ratio of the "
            f"(n+1)-th to the n-th neighbour distance, minimised over atoms; "
            f"above 1.15 means the bond network is still the flat sheet's.", ""]

    ci = PUBLISHED_CI.get(name.split("_")[0])
    lm = PUBLISHED_LM.get(name.split("_")[0])
    if ci is not None:
        lda = PUBLISHED_CI_LDA.get(name.split("_")[0])
        out += ["## What this set is compared against", "",
                f"Springolo, Royo & Stengel, PRL 127, 216801 (2021), "
                f"**supplement Table 5 (GGA)**:\nclamped-ion "
                f"**{ci:+.4f}** nV.m, lattice-mediated **{lm:+.4f}**, total "
                f"**{PUBLISHED_TOTAL[name.split('_')[0]]:+.4f}**."
                + ("" if abs(ci + lm
                             - PUBLISHED_TOTAL[name.split("_")[0]]) < 5e-5
                   else f" The two parts sum to\n{ci + lm:+.4f}: the "
                        f"reference rounds all three entries "
                        f"independently."), "",
                f"Not Table I of the main text, which is LDA and gives "
                f"clamped-ion {lda:+.4f} here. This\npackage computes PBE, "
                f"so Table 5 is the like-for-like row; comparing against "
                f"Table I\nmeasures the functional and attributes it to the "
                f"method, which is what this project\ndid for months.", ""]
        if lm == 0.0:
            out += ["That lattice-mediated zero is exact, not rounded: "
                    "graphene's Born charges vanish by\nsymmetry, so an "
                    "ionic displacement cannot polarize it at leading order "
                    "in curvature.\nThe total *is* the clamped-ion value, "
                    "which is why this material needs no relaxed\n"
                    "counterpart and why a disagreement here cannot be "
                    "blamed on ionic relaxation.", ""]

    species = list(dict.fromkeys(sheet.species))
    out += ["## Running it", "",
            "```sh",
            potcar_cmd(cfg["poscar"].split("/")[0], species),
            "sbatch run_vasp",
            "```", "",
            "`run_vasp` is written by `generate_ci_sets.py` and is "
            "deliberately **not** tracked:\n`.gitignore` excludes "
            "`run_vasp*` because a queue script is site-specific. Re-run the "
            "generator\nto get it back, and expect to edit the module lines "
            "and the partition for your cluster.", "",
            f"`KPOINTS` is `1 1 {cfg['nkz']}`: the tube axis is **c** and the "
            f"vacuum is along a and b, so only c needs sampling. The same mesh "
            f"is used for every tube in the set, which is what makes the "
            f"series comparable — the axial period is identical across it.", "",
            "## Checking the runs before you believe them", "",
            "```sh",
            "# A static run never prints 'reached required accuracy' -- that",
            "# is the *ionic* message and there is no ionic loop here. The",
            "# marker for an SCF that met EDIFF is this one:",
            "grep -L 'aborting loop because EDIFF is reached' */OUTCAR",
            "",
            "for d in */; do  # nothing moved: this is the clamped-ion condition",
            "  diff <(tail -n +9 $d/POSCAR) <(tail -n +9 $d/CONTCAR) >/dev/null \\",
            "    || echo \"$d MOVED\"",
            "done",
            "```", "",
            "Then `python examples/analyse_dft_sets.py --clamped` reads `LOCPOT` "
            "and `CHGCAR` "
            "and fits `p = a/R + c/R^3`. Both observables are computed: "
            "Poisson's equation on the CHGCAR, and the step read straight off "
            "the `LVHAR` potential. They agreed to 2.9 % (h-BN) and 0.38 % "
            "(MoS2) on the sets already run, which is the error bar on the "
            "measurement as opposed to on the physics.", ""]
    return "\n".join(out)


def lattice_manifest(mat: str, a0: float, a_list: list[float],
                     c: float = 20.0, relax: bool = False,
                     species: tuple[str, ...] = (),
                     axis: str | None = None,
                     held: float | None = None,
                     source: str | None = None,
                     history: bool = True,
                     encut450: bool = False) -> str:
    """The MANIFEST for one E(a) scan.

    `source` is the sheet the bracket is centred on, and it is passed in
    rather than assumed: a manifest that credits the wrong file for the
    number in its own first sentence sends the reader to a different sheet.
    That is not hypothetical here -- the scans these two materials carry
    were once centred on a sheet 0.36 % away from the one named.

    `history` is what separates a scan from *the* scan. The retrospective
    section below belongs to the directory whose runs produced it, and
    copying it into a freshly written one asserts a finding that directory
    has not made -- with a table of `phi^CI` errors this campaign has since
    superseded.
    """
    kB = 1e8 * c * 1e-10
    lab = "a" if axis is None else axis
    kind = (f"Total energy and stress against `{lab}` with the ions relaxed "
            f"inside each fixed cell" if relax else
            f"Static total energy and stress against `{lab}`")
    return "\n".join([
        f"# {mat} — lattice constant check", "",
        f"{kind}, around the "
        f"**{a0:.4f} A** that\n`examples/{source or f'{mat}/POSCAR'}` gives. "
        + ("" if held is None else
           f"The other in-plane axis is held at {held:.4f} A.\n")
        + f"{len(a_list)} runs, a couple of atoms each"
        + (", and a few minutes apiece because each one relaxes."
           if relax else ", a minute apiece."), "",
        *([] if not encut450 else [
            "## What this one is for", "",
            "Every scan in `dft/lattice/` ran at **ENCUT 700**, deliberately: "
            "a scan that\nchanges the cell at a fixed cutoff changes the "
            "number of plane waves with it, and\nthe directly-computed "
            "stress carries that Pulay offset where the energy curve\ndoes "
            "not. 700 eV is what makes `sigma_xx = 0` and the minimum of "
            "`E(a)` agree.", "",
            "**But the tubes do not run at 700 eV.** Every clamped-ion and "
            "relaxed tube SCF in\nthis package is at the production "
            "`ENCUT = 450`. So "
            f"`{source or f'{mat}/POSCAR'}` is the\nequilibrium sheet *at "
            "700 eV*, and whether it is also the equilibrium sheet at 450 "
            "is\nan open question that no scan here has ever asked. This "
            "one asks it. `INCAR` is\nthe 450 eV file, not a second file "
            "beside a 700 eV one, because `run_vasp` copies\n`INCAR`.", "",
            "Why it matters, and why it comes before the relaxed tube set "
            "rather than after:\nthe clamped-ion flexovoltage is an "
            "extraordinarily sensitive probe of `a`. "
            "Correcting\nthe sheet by `+0.358 %` moved h-BN's `phi^CI` by "
            "`9.2 %` and by `+0.139 %` moved\nMoS2's by `9.3 %` -- "
            "amplifications of **26 and 67 percent per percent**. At 67, "
            "MoS2's\nremaining `+1.8 %` against the published value needs "
            "only `0.027 %` more in `a` --\n**0.86 mA** -- which is exactly "
            "the size of a 700-against-450 difference. If this\nscan moves "
            "`a`, the sheet is not final and the tubes should be re-rolled "
            "before\nthey are relaxed, not after.", "",
            "A null result is the useful one: it says the sheet on disk is "
            "the sheet the\nproduction runs see, and the residual is "
            "somewhere else.", ""]),
        *([] if (mat != "MoS2" or not history) else
          ["## What this one was for, and what it found", "",
           "**The strain model is dead, and this directory is part of what "
           "killed it.**", "",
           "The model: a common method offset plus a strain-driven part. "
           "Curvature breaks the\nsheet's mirror plane, so a strain held "
           "constant across a series enters the\nflexovoltage at *first "
           "order in curvature* — algebraically indistinguishable from "
           "the\ncoefficient itself, and it survives the `kappa -> 0` "
           "extrapolation. A real mechanism,\nand the leading suspect for "
           "years.", "",
           "Against the correct (GGA) reference the four measured sheets "
           "are:", "",
           "| | residual strain | `phi^CI` error |",
           "|---|---|---|",
           "| graphene | `+0.014 %` | `-1.1 %` |",
           "| phosphorene (zigzag) | `+0.034 %` / `-0.082 %` | `+1.5 %` |",
           "| MoS2 | `-0.141 %` | `+9.3 %` |",
           "| h-BN | `-0.360 %` | `+9.2 %` |", "",
           "One strain sensitivity has to fit all of that, and the pairs "
           "demand:", "",
           "| pair | pp of error per 1 % compression |",
           "|---|---|",
           "| graphene -> MoS2 | **+67** |",
           "| MoS2 -> h-BN | **-0.5** |",
           "| graphene -> h-BN | +28 |", "",
           "Not a factor of 3.4, which is how this read against the LDA "
           "table — **the sign\nchanges**, and the one pair that varies "
           "strain most needs a sensitivity of "
           "essentially\nzero. h-BN is **2.6x more compressed** than MoS2 "
           "and its error is 0.1 pp *lower*. "
           "Across\nall four, `|strain|` spans **26x** while the error "
           "takes exactly two values.", "",
           "**What this directory contributed.** `E(a)` minimum at "
           "**3.18448 A**, so the sheet at\n3.1800 A carries **`-0.141 %` "
           "strain and `-0.243 N/m`**. The relaxation was not\noptional: "
           "`dh/da = -0.3316` with `h` moving 11.94 mA across the bracket, "
           "so a static\nscan would have found a constrained minimum at the "
           "wrong `a` and converged perfectly\nwell doing it.", "",
           "It also killed the model by a **failed prediction**, which is "
           "the part worth keeping as\nmethod rather than as arithmetic. "
           "The two-parameter model, fitted on graphene and\nh-BN, "
           "pre-registered this sheet at `-0.25 %` compression — an "
           "equilibrium near\n3.1881 A — and it measured `-0.141 %`, 1.8x "
           "less. Those fitted ratios were LDA-era\n(`x1.438` h-BN, "
           "`x1.334` MoS2, `+8.7 %` graphene), so the prediction is a "
           "historical\nartifact of the wrong published table; what made it "
           "count is that it was on record\nbefore the scan ran. Under the "
           "right table the model dies without it, on the\nheteropolar pair "
           "alone.", "",
           "**What the error does order by.** Not a slope in anything — a "
           "category:", "",
           "| | in-plane `|Z*|` | strain | `phi^CI` error |",
           "|---|---|---|---|",
           "| graphene | 0, exact by symmetry | `+0.014 %` | `-1.1 %` |",
           "| phosphorene (zigzag) | 0, exact by symmetry | `+0.034 %` | "
           "`+1.5 %` |",
           "| MoS2 | `0.95489` (`MoS2/BEC/OUTCAR`) | `-0.141 %` | `+9.3 %` |",
           "| h-BN | `2.70547` (`hBN/BEC/OUTCAR`) | `-0.360 %` | `+9.2 %` |",
           "",
           "The two sheets with `Z* = 0` **bracket** the reference, 2.6 pp "
           "apart. The two with\n`Z* != 0` agree to **0.1 pp** while their "
           "charges differ **2.8x** — so it is not linear\nin `|Z*|` "
           "either: per unit charge the error is 9.7 for MoS2 against 3.4 "
           "for h-BN, and\nfitting the law on MoS2 predicts h-BN at 26.0 % "
           "against 9.2 % measured. What survives\nis homopolar against "
           "heteropolar. `analyse_dft_sets.py --born` prints the "
           "arithmetic.",
           ""]),
        *([] if mat != "Phosphorene" else
          ["## What these two were for, and what they found", "",
           "**This was the experiment that separated the two candidate "
           "error laws, and it has\nbeen run.**", "",
           "The question these scans were written to answer: the clamped-ion "
           "error tracked both\nresidual strain *and* the in-plane Born "
           "charge monotonically across the three sheets\nmeasured at the "
           "time, and three points with two free parameters will fit any "
           "monotone\nvariable. Phosphorene is where the two come apart.", "",
           "**Phosphorene's in-plane `Z*` is zero *exactly*.** All four P "
           "atoms lie in one symmetry\norbit — inversion pairs 1-2 and 3-4, "
           "with the glide `(x+1/2, 1/2-y, z)` mapping `{1,2}`\nonto "
           "`{3,4}` — so all four `Z*` tensors are equal and the acoustic "
           "sum rule forces each\nto vanish. The `-0.0134` printed on every "
           "atom of `Phosphorene/BEC/OUTCAR` is sum-rule\nviolation, not "
           "charge; corrected it is `0.00000`. So the Born hypothesis "
           "predicted this\nmaterial's error would sit with graphene's "
           "**whatever these scans measured**.", "",
           "**The outcome.** These scans give `+0.034 %` on `a` and "
           "`-0.082 %` on `b` — small, but\nnonzero and of *opposite "
           "signs*, which no single strain sensitivity can map onto "
           "one\nerror. And the zigzag clamped-ion set came out at "
           "**`+1.5 %`** against the published GGA\n`+0.2495` nV.m: with "
           "graphene's `-1.1 %`, not with the heteropolar `+9.2 %`. The "
           "two\nhomopolar sheets **bracket** the reference, 2.6 pp apart, "
           "sharing nothing else — a flat\nmonatomic honeycomb against a "
           "puckered orthorhombic four-atom cell, different roll\naxes, "
           "flexovoltages of opposite sign.", "",
           "So the Born *category* was confirmed and strain was refuted a "
           "second way. An earlier\nversion of this file reported the two "
           "candidates as a near-tie on matched\nnormalisations, with "
           "compression marginally ahead; with four materials they do "
           "not\ntie. Strain spans `26x` and takes four distinct values "
           "while the error takes two, and\nthe two heteropolar sheets "
           "differ `2.6x` in strain and `0.1 pp` in error.", "",
           "**But not a slope in `|Z*|` either.** The two charged sheets "
           "agree to 0.1 pp while their\ncharges differ `2.8x`; fitted on "
           "MoS2 a linear law predicts h-BN at `26.0 %` against\n"
           "`9.2 %` measured. What survives is the *category* — homopolar "
           "against heteropolar —\nwhich points at the treatment of the "
           "macroscopic field, the longitudinal/transverse\nsplitting that "
           "only exists when there are charges to drive it, rather than at "
           "geometry,\nstrain or extrapolation. That is a question about "
           "the method, not about more runs.", "",
           "A zero Born charge is **necessary but not sufficient** for "
           "`phi^LM = 0`, and these two\naxes are why: graphene's "
           "published `phi^LM` is `0.0000` but phosphorene's is "
           "`-0.0105`\n(zigzag). Graphene is flat and has `sigma_h`; "
           "phosphorene is puckered and does not, so\nbending displaces "
           "its sublattices inequivalently and polarizes it with no static "
           "charges\nto move.", "",
           ""]),
        "## Why", "",
        "h-BN's flat sheet was the known bad case, and the point of a scan "
        "like this one is to\nmeasure that rather than infer it. "
        "`examples/hBN/dft/lattice/` did so: its `E(a)`\nminimum is at "
        "**2.51304 A** while the h-BN sheet of the time sat at 2.5040 A, so "
        "that\nsheet was **compressed by -0.360 %** and carried **-1.234 "
        "N/m**.", "",
        "That sheet has since been replaced. `examples/hBN/POSCAR` now holds "
        "the relaxed\ncell at 2.51297 A and the compressed one lives in "
        "`example_old_cell_not_relaxed/`, so\nthe sentence above is history, "
        "not a description of the tree -- stated that way\nbecause a reader "
        "who checks it against the current POSCAR would otherwise find it\n"
        "false and stop trusting the rest of this file. Re-rolling from the "
        "relaxed sheet\nmoved h-BN's clamped-ion error from +9.2 % to -0.8 % "
        "and MoS2's from +9.3 % to\n+1.8 %.", "",
        "The inferred number it replaces was -0.282 % / -0.966 N/m, read off "
        "`sigma_xx = +4.82844 kB`\nin `hBN/dft/ripples/00.vasp` at ENCUT 450. "
        "In VASP's convention a positive stress is a\n*pressure* — the cell "
        "is compressed and pushes outward — so the sign was right, and "
        "`a =\n2.504` A sitting below the PBE equilibrium is what it has to "
        "mean. But the magnitude was\n**under**-stated by 22 %: the scan "
        "reports +6.0148 kB at the same `a`. That +1.19 kB gap\nmixes the "
        "450 eV Pulay stress with a 3.4x coarser b-mesh in a 5*sqrt(3) ripple "
        "supercell,\nand `INCAR_encut450` here is what separates them. Note "
        "which way it went: the scan this\nfile's earlier version expected "
        "might *weaken* the lead found the sheet more compressed,\nnot less.",
        "",
        "Every tube rolled from that sheet inherits the strain along its "
        "axis. A strain that\ndoes **not** vanish as `kappa -> 0` survives "
        "the extrapolation, so it is a candidate for\nthe offset against the "
        "published flexovoltages — and a sheet is only a clean test of\nthe "
        "clamped-ion term if it does not carry one. \"Relaxed\" is a claim "
        "about some\nparticular cutoff, POTCAR and k-mesh, and those may not "
        "be these, so this directory\nmeasures it instead of assuming it.", "",
        "| file | a (A) | offset |", "|---|---|---|",
        *[f"| POSCAR_{i:02d}.vasp | {a:.4f} | {a / a0 - 1:+.3%} |"
          for i, a in enumerate(a_list)], "",
        "Each cell is the sheet POSCAR with its in-plane vectors scaled and "
        "nothing else\ntouched — same basis, same vacuum, same atom order. "
        "`EDIFF = 1E-08`, because what is\nwanted is a difference of order "
        "1 meV between neighbouring points, not an absolute\nenergy.", "",
        *(["### The ions relax, and they have to", "",
           "This is the one scan in the project that is not static, and the "
           "difference matters.\nIn h-BN and graphene every site is pinned by "
           "symmetry in a 2-atom cell, so `E(a)` at\n`NSW = 0` is already the "
           "Born-Oppenheimer curve. In 1H-MoS2 the S height above the\nMo "
           "plane is a **free internal coordinate**, and it moves when `a` "
           "moves. Holding it at\nits value for the wrong `a` would measure "
           "the energy of a *constrained* cell, whose\nminimum sits off by "
           "however strongly the two coordinates are coupled — and it would "
           "do\nso silently, because such a run converges perfectly well.",
           "",
           "The fix is not a 2D scan over `(a, z_S)`. `ISIF = 2` holds the "
           "cell exactly as given and\nrelaxes the ions inside it, which is "
           "precisely the constrained minimisation\n`E(a) = min_z E(a, z)` "
           "that the curve is supposed to be. Symmetry does the rest: `ISYM`"
           "\nleaves Mo at the origin and keeps the two S mirror images "
           "together, so the only\ncoordinate with anywhere to go is the one "
           "that should move. **The stress is then read\nat the relaxed "
           "internal geometry**, which is the only place `sigma_xx(a) = 0` "
           "means\nanything.", "",
           "`EDIFFG = -1E-03` is a force criterion, not an energy one, and it "
           "is well below the\nforce a 0.006 A step in `a` induces, so the "
           "relaxation is not what limits the scan.\nCheck it converged: "
           "every OUTCAR must contain `reached required accuracy`, which for "
           "a\nrelaxation is the *ionic* message and genuinely applies here —"
           " unlike in the static\nsets, where grepping for it would flag "
           "every good run.", ""] if relax else []),
        "## Two cutoffs, on purpose", "",
        "`INCAR` uses **ENCUT = 700**, not the production 450. A scan that "
        "changes the cell at\na fixed cutoff changes the number of plane "
        "waves with it — Pulay stress — and the\ndirectly-computed stress "
        "carries that offset where the energy curve does not. So the\ntwo "
        "readings of the same runs disagree, and *their difference is the "
        "Pulay stress*:", "",
        "```",
        "a at the minimum of E(a)   <- reliable at fixed cutoff",
        "a at sigma_xx = 0          <- offset by the Pulay stress",
        "```", "",
        "`INCAR_encut450` is the same scan at the production cutoff. Running "
        "it is what makes\nthe comparison with h-BN's `+4.83 kB` "
        "apples-to-apples, because that figure was\nmeasured at 450 eV and "
        "therefore carries the 450 eV Pulay stress too. If the Pulay\nstress "
        "at 450 eV turns out to be a large fraction of 4.83 kB, then h-BN's "
        "sheet is\nnot as strained as the record says and the whole lead "
        "weakens — which is worth\nknowing before it is quoted again.", "",
        "### Convert before comparing", "",
        f"VASP reports stress in kB over the **whole cell volume, vacuum "
        f"included**, so a kB\nnumber for a 2D sheet is a property of the box "
        f"as much as of the material. This cell\nhas `c = {c:.1f}` A where "
        f"h-BN's has 20.0 A, so the two kB figures are not comparable\nas "
        f"printed:", "",
        "```",
        "sigma_2D [N/m] = -sigma [kB] * 1e8 [Pa/kB] * c [m]",
        f"               = -sigma [kB] * {kB:.3g}"
        f"{'':>8}for c = {c:.1f} A   (this cell)",
        "               = -sigma [kB] * 0.200        for c = 20.0 A   "
        "(h-BN's)",
        "```", "",
        "The leading minus turns VASP's pressure into a mechanical stress, "
        "so **positive is\ntension**. Quote N/m, not kB.", "",
        *([] if axis is None else
          ["### Why one axis at a time", "",
           "This sheet is **orthorhombic**: `a` and `b` are independent "
           "lattice constants, not one\nnumber appearing twice. Scaling them "
           "together — which is what a biaxial scan does, and\nwhat is right "
           "for a hexagonal sheet — would walk along the diagonal of the "
           "`(a, b)`\nplane and report its minimum as *the* equilibrium. "
           "That is a minimum along one line\nthrough a two-dimensional "
           "surface, and there is no reason the true minimum lies on it.",
           "",
           "So there are two directories, `lattice_a` and `lattice_b`, each "
           "straining one axis with\nthe other held. Read together they give "
           "both components of the residual strain. Two\nthings to keep in "
           "mind when reading them:", "",
           "* each minimum is the equilibrium of one axis **at the other's "
           "current value**. If the\n  two are coupled, the true joint "
           "minimum is not exactly either. The correction is\n  second order "
           "in how far the sheet already is from equilibrium, which is the "
           "very\n  thing being measured — so a *small* answer from both "
           "scans is self-consistent, and a\n  large one from either would "
           "need a 2D scan to pin down.",
           "* the **stress** at the reference geometry needs no such caveat. "
           "`sigma_xx` and\n  `sigma_yy` read off the unstrained run are the "
           "two residual stress components\n  directly, and the energy "
           "minima are what calibrate the Pulay offset in them.", "",
           "Phosphorene is also strongly anisotropic in stiffness — its "
           "zigzag and armchair\nYoung's moduli differ by about a factor of "
           "4 — so the same residual *stress* means\nvery different residual "
           "*strain* along the two axes. Quote both.", ""]),
        "## Run it", "",
        "`run_vasp` loops over the POSCARs and copies `../POTCAR` into each "
        "run, so that file\nhas to exist first. It is not in the repository "
        "and never will be — VASP's PAW\npotentials are licensed and must "
        "not be redistributed — so build it from your own\ninstallation, in "
        "the order the POSCAR's species line gives:", "",
        "```sh",
        potcar_cmd(mat, species),
        "sbatch run_vasp",
        "```", "",
        "`run_vasp` is written once and then left alone on regeneration: a "
        "queue script is\nsite-specific. The same goes for `NCORE` in the "
        "INCAR, which the generator reports but\ndoes not reset.", "",
        "## After", "",
        "```sh",
        "python examples/analyse_dft_sets.py --lattice --only " + mat,
        "```", "",
        "It fits `E(a)` and `sigma_xx(a)`, reports both equilibria and the "
        "Pulay stress between\nthem, and gives the residual strain and "
        "tension the production sheet carries. It also\nchecks "
        "`d(sigma_2D)/d(strain)` against the material's biaxial modulus, "
        "which is an\nindependent test that the scan measured an elastic "
        "constant and not noise.", "",
        f"If the minimum is at {a0:.4f} A to within ~0.1 %, nothing moves and "
        f"the tube set as\nwritten is correct. If it is not, put the right "
        f"value in `examples/{mat}/POSCAR` and\nre-run `python "
        f"examples/generate_ci_sets.py --only {mat}` — tube radii scale with "
        f"`a`,\nso every POSCAR in `nanotubes_CI/` changes, which is why this "
        f"check comes first.", "",
    ])


def _finished(base: str) -> list[str]:
    """Run directories already present, which is what makes a write risky.

    A *series* directory holds one subdirectory per structure, named
    `POSCAR_NN.vasp`. A *single-run* directory -- `BEC/`, where there is one
    calculation and no series -- holds its OUTCAR directly, and that run is
    just as finished and just as unsafe to overwrite. Only looking for
    `.vasp` subdirectories would report such a directory as empty, and
    `_commit` would then replace a completed run's INCAR while printing
    "no finished runs here yet". A guard that reads as protective and
    protects nothing is worse than no guard, so both layouts count.
    """
    if not os.path.isdir(base):
        return []
    runs = sorted(d for d in os.listdir(base)
                  if d.endswith(".vasp") and os.path.isdir(os.path.join(base, d)))
    if not runs and os.path.exists(os.path.join(base, "OUTCAR")):
        runs = ["OUTCAR"]
    return runs


#: INCAR tags that change how the work is divided across ranks and nothing
#: about the answer. A local edit to one of these is housekeeping, so the
#: generator neither overwrites it nor reports it as a mismatch -- otherwise
#: every regeneration on a machine with a different core count would cry wolf,
#: and a cried-wolf check stops being read.
PARALLEL_TAGS = ("NCORE", "NPAR", "KPAR", "NSIM", "LPLANE", "LSCALAPACK",
                 "LSCALU", "LASYNC")


def _incar_tags(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.split("!")[0].split("#")[0]
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().upper()
        if key and " " not in key:
            out[key] = val.split("(")[0].strip()
    return out


def _incar_comments(text: str) -> dict:
    """``{TAG: trailing comment}`` for the tags that carry one.

    `_incar_tags` strips comments, which is right -- a comment is not physics,
    and refusing on one would make every locally annotated INCAR a clash. But
    dropping them silently means a comment can contradict the value beside it
    and `--check` will report the file as agreeing. It happened: the 450 eV
    scan INCARs carry the 700 eV template's ``! NOT the production 450`` next
    to ``ENCUT = 450``, which reads as if the scan measured the wrong cutoff.
    So comments are compared too -- reported, never refused on.
    """
    out = {}
    for line in text.splitlines():
        body, sep, rest = line.partition("!")
        if not sep:
            body, sep, rest = line.partition("#")
        if not sep or "=" not in body:
            continue
        key = body.partition("=")[0].strip().upper()
        if key and " " not in key:
            out[key] = rest.strip()
    return out


def potcar_titels(mat: str) -> list[str] | None:
    """The PAW directory names a finished run of this material actually used.

    Read from a POTCAR already in the tree, never guessed. The manifests used
    to build this line from `cfg["bond"]`, which holds *chemical symbols* for
    the bond-network check -- so they told a reader to
    `cat Mo/POTCAR S/POTCAR` where every MoS2 run here used **Mo_sv**, and
    likewise W_sv for WSe2 and Sn_d for SnS2. Three of six materials were
    wrong, and following the instruction builds a different potential: the
    charges change, the flexovoltage changes, and nothing says so. For
    `BEC_relaxed_cell/` it would be worse than cosmetic, because that run
    exists to be subtracted from `BEC/` and a different PAW confounds
    `dZ*/da` with `dZ*/dPAW`.

    Returns None when no POTCAR is in the tree, so the caller can fall back to
    the bare symbols *and say that it is a fallback*.
    """
    root = os.path.join(HERE, mat)
    for dirpath, _, files in sorted(os.walk(root)):
        if "POTCAR" not in files:
            continue
        titels = []
        with open(os.path.join(dirpath, "POTCAR"), errors="ignore") as fh:
            for line in fh:
                if "TITEL" in line:
                    # "   TITEL  = PAW_PBE Mo_sv 02Feb2006" -> "Mo_sv"
                    parts = line.split("=")[1].split()
                    if len(parts) >= 2:
                        titels.append(parts[1])
        if titels:
            return titels
    return None


#: Appended whenever the PAW flavours could not be read from a real POTCAR,
#: so a bare chemical symbol is never passed off as the verified name.
POTCAR_UNVERIFIED = ("    # flavours UNVERIFIED: no POTCAR in the tree to "
                     "read them from")


def potcar_names(mat: str, fallback) -> tuple[list[str], bool]:
    """``(PAW directory names, were they read from a real POTCAR)``.

    `fallback` is whatever chemical symbols the caller has -- a POSCAR species
    line or `cfg["bond"]`. Those are what the manifests used to print, and
    they are wrong for every material whose PAW is not the plain element.
    """
    titels = potcar_titels(mat)
    if titels:
        return titels, True
    names = list(dict.fromkeys(fallback))
    return names, False


def potcar_cmd(mat: str, fallback) -> str:
    """The bare shell command, for the fenced `## Running it` blocks."""
    names, verified = potcar_names(mat, fallback)
    cmd = (f"cp {names[0]}/POTCAR POTCAR" if len(names) == 1 else
           "cat " + " ".join(f"{n}/POTCAR" for n in names) + " > POTCAR")
    return cmd + ("    # VASP-licensed, never committed, never redistributed"
                  if verified else POTCAR_UNVERIFIED)


def potcar_line(mat: str, cfg: dict) -> str:
    """The prose `POTCAR: ...` line, from the real potentials where known."""
    names, verified = potcar_names(mat, cfg["bond"][:2])
    body = (f"POTCAR: `cp {names[0]}/POTCAR POTCAR`." if len(names) == 1 else
            "POTCAR: `cat " + " ".join(f"{n}/POTCAR" for n in names)
            + " > POTCAR` — in the POSCAR's species order.")
    return body + ("" if verified else
                   "  (**flavours unverified** — no POTCAR in the tree to "
                   "read them from, so these are bare chemical symbols.)")


HISTORICAL_BANNER = "<!-- historical-record-banner -->"


def _banner_historical(base: str, mat: str, why: str, *, check: bool) -> None:
    """Prepend a one-paragraph banner marking a manifest as a finished record.

    Idempotent: keyed on an HTML comment, so re-running neither duplicates the
    banner nor rewrites the record under it.
    """
    path = os.path.join(base, "MANIFEST.md")
    if not os.path.exists(path):
        return
    text = open(path).read()
    if HISTORICAL_BANNER in text:
        return
    banner = (
        f"{HISTORICAL_BANNER}\n"
        f"> **This is a finished record, not a description of the tree as it "
        f"stands.**\n"
        f"> These runs are {why}\n"
        f"> Everything below was written when that sheet was "
        f"`examples/{mat}/POSCAR`; it is\n"
        f"> now the relaxed cell, and re-rolling from it moved h-BN's "
        f"clamped-ion error from\n"
        f"> +9.2 % to -0.8 % and MoS2's from +9.3 % to +1.8 %. The scan "
        f"itself stands: its\n"
        f"> `E(a)` minimum is what the relaxed sheet was taken from.\n\n")
    if check:
        print(f"   !! {os.path.relpath(path, HERE)} is a historical record "
              f"and does not say so")
        return
    open(path, "w").write(banner + text)
    print(f"   banner added to {os.path.relpath(path, HERE)} "
          f"(record below it untouched)")


def _why_benign(tags: list[str]) -> str:
    """Name what kind of difference this is, rather than always saying one.

    The message used to read "parallelisation, not physics" for every benign
    difference. Once comment differences are reported too that sentence is
    simply false for some of them, and a check that mislabels what it found is
    only marginally better than one that says nothing.
    """
    prose = [t for t in tags if t.startswith("the comment")]
    par = [t for t in tags if not t.startswith("the comment")]
    if par and prose:
        return "parallelisation and wording, not physics"
    if prose:
        return "wording, not physics"
    return "parallelisation, not physics"


def _same_file(path: str, text: str) -> tuple[bool, list[str]]:
    """``(materially the same, parallel tags that differ)``.

    Byte equality for everything except an INCAR, where a difference confined
    to `PARALLEL_TAGS` is reported but not treated as a clash. Anything else
    -- a cutoff, a convergence criterion, an ionic setting -- is a real
    difference and says so.
    """
    on_disk = open(path).read()
    if on_disk == text:
        return True, []
    if os.path.basename(path).endswith(".vasp"):
        # A POSCAR is floats, and byte equality on 16 decimals is a statement
        # about the BLAS that wrote them, not about the geometry. Compare it
        # as a structure -- see flexo2d.io.POSCAR_FRAC_ATOL for the measured
        # cross-build drift and the margin this still leaves.
        why = poscar_difference(on_disk, text)
        if why is None:
            return True, []
        return False, []
    if os.path.basename(path) == "PROVENANCE.md":
        # The record in this file is the displacement table, and
        # `check_seeding` re-measures it against the POSCARs on every run.
        # The prose around it -- which directory this is, which set is the
        # clamped-ion half -- is not the record. A difference that moves no
        # recorded number is therefore prose, and refusing on it is how a
        # renamed directory keeps a manifest pointing at a path that is gone.
        if _provenance_rows(on_disk) == _provenance_rows(text):
            return True, ["prose outside the displacement table"]
        return False, []
    if not os.path.basename(path).startswith("INCAR"):
        return False, []
    a, b = _incar_tags(on_disk), _incar_tags(text)
    differ = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
    benign = [k for k in differ if k in PARALLEL_TAGS]
    ca, cb = _incar_comments(on_disk), _incar_comments(text)
    notes = [f"the comment on {k}" for k in sorted(set(ca) | set(cb))
             if ca.get(k) != cb.get(k) and k not in differ]
    return (set(differ) == set(benign) and bool(benign or notes),
            sorted(benign) + notes)


def _commit(base: str, want: dict, *, force: bool,
            always: tuple[str, ...] = ("MANIFEST.md",),
            if_absent: tuple[str, ...] = ("run_vasp",)) -> bool:
    """Write `want` into `base`, refusing to rewrite a finished run's inputs.

    Overwriting the INCAR, KPOINTS or starting POSCAR of a calculation that
    has already run falsifies the record of what was run, and it does it
    silently. So a differing file is a refusal -- but only where runs exist.
    An input directory with nothing in it yet is just an input directory, and
    regenerating it after a lattice constant moves is the normal thing to do.
    Files named in `always` are prose and are refreshed regardless. Files
    named in `if_absent` are written only when missing: a queue script is
    site-specific and gets edited locally -- for a cluster's module lines, a
    different `NCORE`, a different VASP build -- and overwriting that on
    every regeneration would be a nuisance rather than a safeguard.
    """
    want = {f: t for f, t in want.items()
            if f not in if_absent or not os.path.exists(os.path.join(base, f))}
    clash, benign = [], {}
    for f, t in want.items():
        p = os.path.join(base, f)
        if f in always or not os.path.exists(p):
            continue
        same, tags = _same_file(p, t)
        if same and tags:
            # Only the parallelisation differs. Keep what is on disk: it is
            # someone's local core count, it changes no result, and quietly
            # resetting it every regeneration is how a tool earns distrust.
            benign[f] = tags
        elif not same:
            clash.append(f)
    for f, tags in benign.items():
        if f in REFRESH_IF_BENIGN:
            print(f"   refreshing {os.path.relpath(base, HERE)}/{f}: "
                  f"{', '.join(tags)} differ, the record in it does not")
            continue
        want.pop(f)
        print(f"   keeping the {os.path.relpath(base, HERE)}/{f} on disk: it "
              f"differs only in {', '.join(tags)}, which changes no result")
    done = _finished(base)
    if clash and done and not force:
        # The refusal protects the *record* of what was run. The prose is not
        # part of that record and going stale is its own failure, so the
        # `always` files are still written.
        os.makedirs(base, exist_ok=True)
        for f in always:
            if f in want:
                with open(os.path.join(base, f), "w") as fh:
                    fh.write(want[f])
        print(f"   REFUSED: {', '.join(clash)} already on disk and different."
              f"\n   This directory holds {len(done)} finished run(s) "
              f"({done[0]}..{done[-1]}); rewriting\n   the inputs of a "
              f"completed calculation would misrepresent what was run."
              f"\n   Re-run with --force if that is really what you want."
              f"\n   ({', '.join(f for f in always if f in want)} refreshed "
              f"anyway -- prose, not a record.)")
        return False
    if clash:
        print(f"   replacing {', '.join(clash)} "
              f"({'no finished runs here yet' if not done else 'forced'})")
    os.makedirs(base, exist_ok=True)
    for f, t in want.items():
        with open(os.path.join(base, f), "w") as fh:
            fh.write(t)
    if "run_vasp" in want:
        os.chmod(os.path.join(base, "run_vasp"), 0o755)
    return True


def write_set(name, cfg, sheet, tubes, h, check: bool,
              force: bool = False) -> bool:
    """Write the set, or (with `check`) diff what would be written.

    The comparison that matters is between the structure this script *builds*
    and the POSCAR on disk -- not between two files already there. A clamped-
    ion run is only subtractable from a relaxed one if both started from the
    same geometry, and the way that silently stops being true is somebody
    editing a POSCAR by hand. So the generated text is rendered to a scratch
    directory and diffed against both the shipped clamped-ion file and the
    relaxed series' starting geometry.
    """
    sub = cfg.get("subdir", "nanotubes_CI")
    root = os.path.join(HERE, cfg["poscar"].split("/")[0], "dft")
    # Which relaxed series, if any, this set will be subtracted from. It must
    # be named rather than assumed: phosphorene's `nanotubes/` holds the
    # *armchair* (0,n) tubes, so index-matching a zigzag (n,0) set against it
    # would report six geometry mismatches that are not mismatches at all --
    # they are different tubes. `relaxed=None` says there is no counterpart
    # and the clamped-ion number stands on its own against the published one.
    rel = cfg.get("relaxed", "nanotubes")
    base = os.path.join(root, sub)
    ref = os.path.join(root, rel) if rel else None
    ok = True

    differed = 0
    # A relaxed series that records an MLIP seeding is *supposed* to differ
    # from the roll: the starting geometry of a relaxation is free, and
    # seeding it is what cuts the ionic steps. Byte-equality is then the
    # wrong test, and leaving it in place made this check report six
    # mismatches per material and exit 1 -- a check that cries wolf is a
    # check nobody reads, which is the failure this whole function exists to
    # prevent. Where the seeding is recorded, the four gates in `same_tube`
    # are the test instead.
    seeded = bool(ref) and is_seeded(ref)
    gate_fail = []
    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, tubes)
        fresh = {i: open(os.path.join(tmp, f"POSCAR_{i:02d}.vasp")).read()
                 for i in range(len(tubes))}
        for i, text in fresh.items():
            targets = [(sub, os.path.join(base, f"POSCAR_{i:02d}.vasp"))]
            if ref:
                targets.append((rel, os.path.join(ref, f"POSCAR_{i:02d}.vasp")))
            for where, path in targets:
                if not os.path.exists(path):
                    continue
                on_disk = open(path).read()
                why = poscar_difference(on_disk, text)
                if why is None:
                    continue
                # Against the relaxed series this is always a problem: the
                # two sets must start from one geometry. Against this set's
                # own older copy it is only a problem once runs exist, and
                # the refusal below is what catches that.
                stale_only = (where == sub and not any(
                    os.path.isdir(os.path.join(base, d))
                    for d in (os.listdir(base) if os.path.isdir(base) else [])
                    if d.endswith(".vasp")))
                # A mismatch that has been investigated and written down is
                # not news, and reporting it as news every run is how the
                # ones that *are* news stop being read. It still prints --
                # with its explanation -- and it still costs that tube its
                # place in the decomposition via `drop_relaxed`.
                if seeded and where == rel:
                    continue
                known = cfg.get("known_relaxed_mismatch", {}).get(i)
                if known and where == rel:
                    differed += 1
                    print(f"   ~~ POSCAR_{i:02d}.vasp in {where}/ differs, "
                          f"and this one is known:\n      {known}")
                    continue
                ok = ok and stale_only
                differed += 1
                print(f"   {'--' if stale_only else '!!'} POSCAR_{i:02d}.vasp "
                      f"in {where}/ is not what this script builds"
                      f"{' (no runs here yet; it will be replaced)' if stale_only else ''}:")
                print(f"      {why}")
                for ln in list(difflib.unified_diff(
                        on_disk.splitlines(), text.splitlines(),
                        f"{where} (on disk)", "generated", lineterm=""))[:10]:
                    print("      " + ln)
        n_cmp = sum(os.path.exists(os.path.join(d, f"POSCAR_{i:02d}.vasp"))
                    for d in ([base, ref] if ref else [base]) for i in fresh)
        if seeded:
            gate_fail = check_seeding(ref, tubes, cfg, base)
            if gate_fail:
                ok = False
                print(f"   !! {rel}/ records an MLIP seeding but "
                      f"{len(gate_fail)} of its POSCARs are not this tube:")
                for q in gate_fail:
                    print(f"      {q}")
            else:
                print(f"   {rel}/ is a recorded MLIP seeding, not the rolls "
                      f"-- checked by cell, species, bond network and "
                      f"displacement\n     instead of byte-for-byte, and all "
                      f"{len(fresh)} are that tube relaxed "
                      f"(see {rel}/PROVENANCE.md)")
        if n_cmp:
            verdict = ("all match" if not differed
                       else f"{differed} differ")
            print(f"   {n_cmp} POSCAR(s) already on disk compared to "
                  f"{POSCAR_FRAC_ATOL:.0e} (fractional) -- {verdict}"
                  + ("" if not seeded else
                     f", of which {len(fresh)} are the seeded series and were "
                     f"gated instead"))
        else:
            print("   nothing on disk yet to compare against")

        want = {f"POSCAR_{i:02d}.vasp": t for i, t in fresh.items()}
    want["INCAR"] = INCAR_CI
    want["KPOINTS"] = kpoints(cfg["nkz"])
    want["run_vasp"] = RUN_SH
    want["MANIFEST.md"] = manifest(name, cfg, sheet, tubes, h)

    done = _finished(base)
    if check:
        same = [f for f, t in want.items()
                if f not in ("MANIFEST.md", "run_vasp")
                and os.path.exists(os.path.join(base, f))
                and open(os.path.join(base, f)).read() == t]
        if same:
            print(f"   {len(same)} input file(s) on disk match this script "
                  f"byte-for-byte")
        for f, t in want.items():
            p = os.path.join(base, f)
            if f in ("MANIFEST.md", "run_vasp") or not os.path.exists(p):
                continue
            agree, tags = _same_file(p, t)
            if agree and tags:
                print(f"   {os.path.relpath(base, HERE)}/{f} differs only in "
                      f"{', '.join(tags)} -- {_why_benign(tags)}")
            elif not agree:
                ok = False
                print(f"   !! {os.path.relpath(base, HERE)}/{f} on disk is "
                      f"not what this script writes")
        if done:
            print(f"   {len(done)} finished run director"
                  f"{'y' if len(done) == 1 else 'ies'} present "
                  f"({done[0]}..{done[-1]})")
        return ok

    if not _commit(base, want, force=force):
        return False
    print(f"   wrote {os.path.relpath(base, HERE)}/"
          f"POSCAR_00..{len(tubes) - 1:02d}.vasp, INCAR, KPOINTS, run_vasp, "
          f"MANIFEST.md"
          + (f"  (left the {len(done)} finished run director"
             f"{'y' if len(done) == 1 else 'ies'} alone)" if done else ""))
    return ok


#: Which in-plane axes a lattice scan strains together. A hexagonal sheet has
#: one in-plane lattice constant, so `a` and `b` move as one and the scan is
#: biaxial. An orthorhombic sheet has two independent ones, and scaling them
#: together would measure a direction that is not a degree of freedom: it
#: would find the minimum along the diagonal of the (a, b) plane and call it
#: the equilibrium. Phosphorene therefore gets one scan per axis.
LATTICE_AXES = {None: (0, 1), "a": (0,), "b": (1,)}


def lattice_cells(mat: str, src: str, axis: str | None = None):
    """``(a0, cell, a_list, {filename: text})`` for one material's scan.

    Separate from `write_lattice_scan` so that a test can ask what this
    script *builds* and compare it with what is on disk. A test that reads
    the generated POSCAR and the shipped POSCAR from the same directory
    proves only that the directory agrees with itself, which is true of a
    directory nobody has regenerated since the bug went in.

    The sheet is scaled in plane and nothing else is touched: same basis,
    same vacuum, same species, same atom order. Nothing is reconstructed, so
    a sheet with unusual vacuum or a different basis is carried through
    rather than quietly replaced.
    """
    lines = open(src).read().splitlines()
    scale = float(lines[1])
    cell = np.array([[float(v) for v in lines[2 + k].split()[:3]]
                     for k in range(3)]) * scale
    moved = LATTICE_AXES[axis]
    # The scanned length is the first axis being strained; for a biaxial scan
    # that is `a`, and `b` follows it.
    k0 = moved[0]
    label = "ab"[k0]
    a0 = float(np.linalg.norm(cell[k0]))
    tail = "\n".join(lines[5:])
    offsets = LATTICE_OFFSETS_BY_AXIS.get((mat, axis), LATTICE_OFFSETS)
    a_list = [a0 + d for d in offsets]
    out = {}
    for i, a in enumerate(a_list):
        f = a / a0
        head = [f"{mat} primitive cell, {label} = {a:.4f} A "
                f"({a / a0 - 1:+.3%} on the sheet's {a0:.4f} A)", "1.0"]
        for k in range(3):
            # Only the scanned in-plane axes follow it. `c` never does: if the
            # vacuum moved, E would be measuring that too and its minimum
            # would be meaningless -- and a 3D scaling looks perfectly
            # plausible in the file.
            v = cell[k] * (f if k in moved else 1.0)
            head.append("".join(f"{x:24.16f}" for x in v))
        out[f"POSCAR_{i:02d}.vasp"] = "\n".join(head) + "\n" + tail + "\n"
    return a0, cell, a_list, out


def kind_of(cfg: dict, encut: int) -> str:
    """"static ENCUT 700" / "relaxing ENCUT 450" -- what a scan's runs are."""
    return ("relaxing" if cfg.get("lattice_relax") else "static") + \
        f" ENCUT {encut}"


def write_lattice_scan(name: str, cfg: dict, sheet, check: bool,
                       force: bool = False, axis: str | None = None,
                       encut: int = 700) -> None:
    """Static E(a) around the sheet's own lattice constant.

    Each cell is `examples/Graphene/POSCAR` with its in-plane vectors scaled
    and everything else -- the basis, the vacuum, the atom order -- left
    exactly as given. Nothing about the cell is reconstructed here, so a
    sheet with a different basis or a different amount of vacuum is carried
    through rather than quietly replaced.
    """
    mat = cfg["poscar"].split("/")[0]
    # The production-cutoff scan is a SIBLING of the relaxation-cutoff one,
    # not a replacement for it. Both are the record of a different question:
    # `lattice/` is the cutoff the sheet was relaxed at, `lattice_encut450/`
    # the cutoff every tube SCF actually runs at, and the gap between their
    # minima is the thing being measured. Writing one into the other's name
    # would destroy the comparison while looking tidy.
    sub = ("lattice" if axis is None else f"lattice_{axis}")
    if encut != 700:
        sub = f"lattice_encut{encut}"
    base = os.path.join(HERE, mat, "dft", sub)
    historical = cfg.get("lattice_historical", {}).get(encut)
    if historical is not None:
        # This scan is a FINISHED RECORD built from a sheet this repository
        # no longer carries -- it is the scan whose minimum produced the
        # sheet now in `<mat>/POSCAR`, so it could not have been centred on
        # its own output. Regenerating it from the current sheet would not
        # reproduce it (the superseded file differs in its basis at 1e-11
        # and in whitespace), and recentring to fake agreement would assert
        # a provenance that is false. So: report it, verify the runs are
        # there, and write nothing.
        found = _finished(base)
        print(f"   {os.path.basename(base)}: finished {kind_of(cfg, encut)} "
              f"scan, {historical} -- a record, not regenerated from "
              f"{cfg['poscar']}")
        # The *file* has to say this too, not just this script's stdout. A
        # reader opens MANIFEST.md, finds prose describing a sheet that is no
        # longer in the tree, checks it against the POSCAR, and finds it
        # false. Refreshing the manifest from the current sheet would be
        # worse -- it would claim a scan was centred on a cell it never saw --
        # so the banner is prepended and the record left untouched beneath it.
        _banner_historical(base, mat, historical, check=check)
        print(f"   {len(found)} finished scan run(s) present"
              + (f" ({found[0]}..{found[-1]})" if found else "")
              or "   !! no finished runs, so nothing justifies keeping it")
        return
    a0, cell, a_list, want = lattice_cells(
        mat, os.path.join(HERE, cfg["poscar"]), axis)
    kind = kind_of(cfg, encut)
    label = "a" if axis is None else axis
    print(f"   {os.path.basename(base)}: {label} = {min(a_list):.3f}.."
          f"{max(a_list):.3f} A about the sheet's {a0:.4f} A, "
          f"{len(a_list)} {kind} runs, {sheet.n_atoms} atoms each"
          + ("" if axis is None else
             f", {'ab'[1 - LATTICE_AXES[axis][0]]} held fixed"))
    relax = bool(cfg.get("lattice_relax"))
    # Each scan ships exactly ONE INCAR, at its own cutoff. `run_vasp` does
    # `cp ../INCAR .`, so a directory holding two INCARs would run whichever
    # carries the plain name and silently measure the other cutoff's
    # question. That is why the cutoff names the directory rather than the
    # file.
    if encut != 700:
        want["INCAR"] = INCAR_STRESS_RELAX if relax else INCAR_STRESS
    else:
        want["INCAR"] = INCAR_LATTICE_RELAX if relax else INCAR_LATTICE
    want["KPOINTS"] = kpoints_sheet(mat, cell=cell)
    want["run_vasp"] = (RUN_SH.replace("--job-name=CI", "--job-name=aScan")
                        .replace("--time=12:00:00", "--time=02:00:00"))
    # `cell` was parsed straight out of the POSCAR, so it is in Angstrom
    # already -- not nm, which is what flexo2d's own Structure uses.
    # The species line of the sheet POSCAR, which is also the order the
    # POTCAR has to be concatenated in. Taken from the file rather than from
    # MATERIALS[...]["bond"], because the POSCAR is what VASP will read.
    species = tuple(open(os.path.join(HERE, cfg["poscar"]))
                    .read().splitlines()[5].split())
    want["MANIFEST.md"] = lattice_manifest(
        mat, a0, a_list, float(cell[2, 2]), relax=relax, species=species,
        axis=axis, held=None if axis is None else
        float(np.linalg.norm(cell[1 - LATTICE_AXES[axis][0]])),
        source=cfg["poscar"],
        # A production-cutoff scan is a new measurement in a new directory.
        # The retrospective section is the original scan's, and its table of
        # phi^CI errors is the one the re-rolled sets have since replaced.
        history=(encut == 700),
        encut450=(encut != 700))

    done = _finished(base)
    if check:
        for f, t in want.items():
            p = os.path.join(base, f)
            if f in ("MANIFEST.md", "run_vasp") or not os.path.exists(p):
                continue
            agree, tags = _same_file(p, t)
            if agree and tags:
                print(f"   {os.path.relpath(base, HERE)}/{f} differs only in "
                      f"{', '.join(tags)} -- {_why_benign(tags)}")
            elif not agree:
                print(f"   !! {os.path.relpath(base, HERE)}/{f} on disk is "
                      f"not what this script writes")
        if done:
            print(f"   {len(done)} finished scan run(s) present "
                  f"({done[0]}..{done[-1]})")
        return
    # Same guard as the tube sets: this directory may already hold the scan
    # that produced the number everything downstream rests on.
    if not _commit(base, want, force=force):
        return
    print(f"   wrote {os.path.relpath(base, HERE)}/"
          f"POSCAR_00..{len(a_list) - 1:02d}"
          f".vasp, " + ", ".join(f for f in want if f.startswith("INCAR"))
          + f", KPOINTS, run_vasp, MANIFEST.md"
          + (f"  (left the {len(done)} finished run(s) alone)" if done else ""))


def seeded_backend(base: str, default: str = "orb") -> str:
    """Which MLIP seeded this directory, read back from its `PROVENANCE.md`.

    The backend is recorded in the provenance when the seeding happens; it is
    read back rather than passed down so the roll control can be refreshed on
    an ordinary run, long after the seeding, without the caller having to know
    which model was used.
    """
    p = os.path.join(base, "PROVENANCE.md")
    if os.path.exists(p):
        m = re.search(r"relaxed by the\s*\n?`([^`]+)` machine-learned",
                      open(p).read())
        if m:
            return m.group(1)
    return default


def write_relaxed_set(name: str, cfg: dict, sheet, tubes, h: float,
                      check: bool, force: bool = False) -> None:
    """The relaxed counterpart of the clamped-ion set, same geometries.

    `phi^LM = phi^total - phi^CI` is a subtraction, and it is only a
    subtraction of *flexoelectric* terms if the two runs started from one
    geometry. The way that stops being true is not usually a bad idea -- it
    is the relaxed series having been run first, from a hand-made or
    VASP-rewritten file, so that the clamped-ion set built later is not that
    tube at all. Phosphorene's `(0,11)` is exactly this: its template sits
    0.081 A off the rigid roll, the relaxed run started from the template,
    and the tube is excluded from the decomposition. The cost was a sixth of
    the data.

    Writing both halves from the same `tubes` in the same pass removes that
    failure mode by construction rather than by checking for it afterwards.
    """
    root = os.path.join(HERE, cfg["poscar"].split("/")[0], "dft")
    base = os.path.join(root, cfg.get("relaxed", "nanotubes"))
    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, tubes)
        want = {f"POSCAR_{i:02d}.vasp":
                open(os.path.join(tmp, f"POSCAR_{i:02d}.vasp")).read()
                for i in range(len(tubes))}
    # **Do not rewrite a recorded seeding.** `_finished` sees no run
    # directories in a freshly seeded tree, so `_commit` would happily
    # replace the MLIP geometries with the rolls on the next plain
    # regeneration -- silently undoing the seeding and the hours it was meant
    # to save, with nothing printed but "no finished runs here yet". The
    # rolls are never lost by keeping them: every one is on disk in
    # `nanotubes_CI/`, and `--force` puts them back here deliberately.
    keep = is_seeded(base) and not force
    if keep:
        bad = check_seeding(base, tubes, cfg,
                            os.path.join(root, cfg.get("subdir",
                                                       "nanotubes_CI")))
        for f in list(want):
            if f.startswith("POSCAR_"):
                want.pop(f)
        if bad:
            print(f"   !! {os.path.relpath(base, HERE)}/ records a seeding "
                  f"but is not this tube:")
            for q in bad:
                print(f"      {q}")
        else:
            print(f"   keeping the {len(tubes)} seeded POSCAR(s) in "
                  f"{os.path.relpath(base, HERE)}/ (--force rewrites them "
                  f"from the rolls)")
    want["INCAR"] = INCAR_TUBE_RELAX
    want["KPOINTS"] = kpoints(cfg["nkz"])
    want["run_vasp"] = RUN_SH.replace("--job-name=CI", "--job-name=relax")
    # The clamped-ion set this one is subtracted from. Named from the
    # config, not spelled `nanotubes_CI` here: a set rolled from a
    # different sheet pairs with the clamped-ion set rolled from *that*
    # sheet, and a MANIFEST that points at the wrong half describes a
    # subtraction nobody should do.
    ci = cfg.get("subdir", "nanotubes_CI")
    want["MANIFEST.md"] = "\n".join([
        f"# {name} — relaxed nanotubes (`{os.path.basename(base)}/`)", "",
        f"The **same {len(tubes)} POSCARs** as `{ci}/`, byte for byte, with "
        "the ions free. Both\nhalves are written from one `tube_series` "
        "call in one pass, so they cannot drift\napart: the clamped-ion "
        "value is this set's starting point by construction.", "",
        f"    phi^LM = phi^total(here) - phi^CI({ci})", "",
        f"`INCAR` is `{ci}/INCAR` with the ionic tags changed and "
        "nothing else --\nsame `ENCUT`, same `PREC Accurate`, same `EDIFF`, "
        "same `ADDGRID`, `LVHAR` kept. The\nh-BN and MoS2 relaxed series under "
        "`nanotubes/` do not meet that bar (no `PREC` line, so\nVASP's default "
        "`Normal`; one MoS2 tube at `EDIFF = 1E-05`), which is a small but\n"
        "unquantified difference inside their decompositions. This "
        "set has none.", "",
        potcar_line(cfg["poscar"].split("/")[0], cfg)
        + "\nNot shipped: VASP POTCARs are "
        "licensed.", "",
        "`run_vasp` loops over `POSCAR_*` exactly as the clamped-ion script "
        "does, so the run\ndirectories come out index-matched and the "
        "analyser pairs them without being told.", "",
        # A set of inputs with no statement of what it is for is how a
        # directory ends up being run because it is there. `note` does this
        # job for the clamped-ion sets; this is the same hook, and a set
        # without one simply has no such section rather than an empty one.
    ] + ([cfg["relaxed_note"], ""] if cfg.get("relaxed_note") else []))

    done = _finished(base)
    if check:
        bad = []
        for f, t in want.items():
            p = os.path.join(base, f)
            if f in ("MANIFEST.md", "run_vasp") or not os.path.exists(p):
                continue
            agree, tags = _same_file(p, t)
            if agree and tags:
                print(f"   {os.path.relpath(base, HERE)}/{f} differs only in "
                      f"{', '.join(tags)} -- {_why_benign(tags)}")
            elif not agree:
                bad.append(f)
        if bad:
            print(f"   !! {os.path.relpath(base, HERE)}: "
                  f"{', '.join(bad)} on disk is not what this script writes")
        if done:
            print(f"   {len(done)} finished relaxed run(s) present "
                  f"({done[0]}..{done[-1]})")
        return
    # A seeded series needs its rigid-roll control kept current, and this is
    # the only function that runs on every invocation -- `_write_roll_control`
    # used to be reachable only from `seed_relaxed_from_mlip`, i.e. once, at
    # seeding time. Everything it writes then froze: three
    # `nanotubes_roll_control/MANIFEST.md` were still telling a reader to
    # `cat Mo/POTCAR` for runs that used `Mo_sv`. The control's own POSCAR
    # and inputs stay protected, because it commits through `_commit`.
    if keep and not check:
        _write_roll_control(name, cfg, tubes, seeded_backend(base),
                            force=force)
    if not _commit(base, want, force=force):
        return
    print(f"   wrote {os.path.relpath(base, HERE)}/"
          + ("INCAR, KPOINTS, run_vasp, MANIFEST.md  (ions free; the seeded "
             "POSCARs kept)" if keep else
             f"POSCAR_00..{len(tubes) - 1:02d}.vasp, INCAR, KPOINTS, "
             f"run_vasp, MANIFEST.md  (ions free, same geometries)"))


#: The directory holding Born charges measured at the sheet now in
#: `<mat>/POSCAR`, where `BEC/` holds them at a superseded one. Two
#: directories rather than one because the question is a *derivative* --
#: does `Z*` move with `a`? -- and a derivative needs both points. Collapsing
#: them once the comparison is recorded is a reasonable follow-up; doing it
#: now would discard the baseline mid-experiment.
BEC_RELAXED = "BEC_relaxed_cell"


def write_bec(name: str, cfg: dict, check: bool, force: bool = False) -> None:
    """DFPT Born charges on the flat primitive cell, in `<mat>/BEC/`.

    One 2- or 3-atom run. It exists because the in-plane Born charge is the
    one structural property that sorts the clamped-ion errors: the two sheets
    with `Z* = 0` exactly are reproduced to -1.1 % and +1.5 %, and the two
    with `Z* != 0` both sit at +9.2 %. Adding materials to that table is
    pointless without adding their charges to it.

    The POSCAR is the material's own sheet file, unmodified -- which is what
    the finished runs used, so `--check` compares this script against them
    rather than against a plausible reconstruction.

    `bec_sheet` names a *different* sheet where the finished run predates the
    one now in `<mat>/POSCAR`. h-BN and MoS2 are both in that position: their
    charges were computed before those sheets were re-relaxed, so the run on
    disk is at the superseded `a`. Those two therefore get a SECOND directory,
    `BEC_relaxed_cell/`, at the current sheet and at the same cutoff and mesh
    -- the pair is what measures `dZ*/da`, which is the last open residual in
    this project: h-BN's `phi^LM` shifted 2.6 % between the two sheets while
    the dipole-active geometry shifted under 1 %, leaving the charges as the
    only candidate.
    """
    mat = cfg["poscar"].split("/")[0]
    stale = cfg.get("bec_sheet")
    sheet_a = float(np.linalg.norm(
        fx.read_poscar(os.path.join(HERE, cfg["poscar"])).cell[0]) * 10)

    # `BEC/` first, then the relaxed-cell counterpart where there is one.
    # Only a material whose recorded run is at a superseded sheet needs the
    # second directory; for everything else `BEC/` already IS at the current
    # sheet and a second copy would be the same run twice.
    for sub in ("BEC",) + ((BEC_RELAXED,) if stale else ()):
        base = os.path.join(HERE, mat, sub)
        relaxed = sub == BEC_RELAXED
        # The recorded run keeps its own POSCAR as the reference when it is
        # at a superseded sheet -- regenerating it from the current one would
        # assert that a finished calculation used a cell it never saw. The
        # relaxed-cell run is built from the current sheet by definition.
        src = (os.path.join(HERE, cfg["poscar"]) if relaxed or not stale
               else os.path.join(base, "POSCAR"))
        if not os.path.exists(src):
            print(f"   !! {mat}/{sub}: no POSCAR to build from ({src})")
            continue
        want = {"POSCAR": open(src).read(),
                "INCAR": INCAR_BEC,
                "KPOINTS": KPOINTS_BEC}
        done = _finished(base)
        if stale and not relaxed:
            # Past tense once the pair exists: both runs are on disk and the
            # derivative is reported by `analyse_dft_sets.py --born`. Leaving
            # this phrased as an open question would send a reader looking
            # for an experiment that has already been done.
            answered = os.path.isdir(os.path.join(HERE, mat, BEC_RELAXED)) \
                and _finished(os.path.join(HERE, mat, BEC_RELAXED))
            tail = (f"{BEC_RELAXED}/ is the same DFPT at this sheet; "
                    f"`--born` reports the difference"
                    if answered else
                    f"{BEC_RELAXED}/ answers whether Z* moves with a")
            print(f"   BEC: finished run at {stale}, NOT at this sheet's "
                  f"{sheet_a:.4f} A -- {tail}")
        if not done:
            # A finished run was submitted some other way and a queue script
            # dropped in beside it afterwards would claim it was used.
            want["run_vasp"] = (RUN_SH.split("for k in")[0]
                                + "mpirun vasp_std >>log\n")
            want["run_vasp"] = (want["run_vasp"]
                                .replace("--job-name=CI", "--job-name=BEC")
                                .replace("--time=12:00:00", "--time=01:00:00")
                                .replace("--ntasks-per-node=64",
                                         "--ntasks-per-node=8"))
        want["MANIFEST.md"] = bec_manifest(mat, cfg, stale=stale,
                                           relaxed=relaxed, sheet_a=sheet_a)
        if check:
            for f, t in want.items():
                p = os.path.join(base, f)
                if f in ("MANIFEST.md", "run_vasp") or not os.path.exists(p):
                    continue
                agree, tags = _same_file(p, t)
                if agree and tags:
                    print(f"   {sub}/{f} differs only in {', '.join(tags)}"
                          f" -- {_why_benign(tags)}")
                elif not agree:
                    print(f"   !! {mat}/{sub}/{f} on disk is not what this "
                          f"script writes")
            print(f"   {sub}: " + ("finished run present, inputs checked "
                                   "against it" if done else
                                   "inputs only, not yet run"))
            continue
        if not _commit(base, want, force=force):
            continue
        print(f"   wrote {os.path.relpath(base, HERE)}/"
              f"{', '.join(sorted(want))}")


def bec_manifest(mat: str, cfg: dict, *, stale: str | None,
                 relaxed: bool, sheet_a: float) -> str:
    """The prose for one BEC directory.

    Split out of `write_bec` because the opening sentence used to be
    unconditional -- "One DFPT run on `examples/<mat>/POSCAR`, the flat
    primitive cell, unmodified" -- which is false exactly when `bec_sheet` is
    set, i.e. for the only two materials where it matters, and with the
    correct value already in hand. Same defect class as the lattice manifests:
    prose that contradicts the directory it ships in.
    """
    if relaxed:
        opening = [
            f"One DFPT run on `examples/{cfg['poscar']}`, the flat primitive "
            f"cell at the\n**relaxed** a = {sheet_a:.4f} A, unmodified.",
            "",
            f"**This directory exists to be compared against `{mat}/BEC/`, "
            f"which is at {stale}.**\nThe two runs share `INCAR` and "
            f"`KPOINTS` byte-for-byte -- same ENCUT 520, same\n11x11x1 mesh, "
            f"same `LEPSILON` -- and differ in the lattice constant and "
            f"nothing\nelse. That is deliberate: changing the cutoff as well "
            f"would confound `dZ*/da` with\n`dZ*/dE_cut`, and the pair would "
            f"measure neither.",
        ]
    elif stale:
        opening = [
            f"One DFPT run on the flat primitive cell at {stale} -- the sheet "
            f"`examples/{cfg['poscar']}`\nheld when this was run, **not** the "
            f"{sheet_a:.4f} A it holds now.",
            "",
            f"The POSCAR here is therefore the record of what ran, and this "
            f"script compares\nagainst it rather than regenerating it: a "
            f"finished calculation did not use a cell\nit never saw. "
            f"`{mat}/{BEC_RELAXED}/` is the same run at the current sheet, "
            f"and the\npair is what measures whether `Z*` moves with `a`.",
        ]
    else:
        opening = [
            f"One DFPT run on `examples/{cfg['poscar']}`, the flat primitive "
            f"cell, unmodified.",
        ]
    return "\n".join([
        f"# {mat} — Born effective charges"
        f" (`{BEC_RELAXED if relaxed else 'BEC'}/`)", "",
        *opening, "",
        "`LEPSILON = .TRUE.` gives the Born charge tensors and the dielectric "
        "tensor.", "",
        "Read it with", "",
        "    python examples/analyse_dft_sets.py --born", "",
        "which applies the acoustic sum rule before reporting anything. That "
        "matters more\nthan it sounds: phosphorene's raw in-plane "
        "`Z*_xx = -0.0134` on all four atoms is\n**entirely** sum-rule "
        "violation, and the corrected value is zero exactly, as its\n"
        "symmetry requires. An uncorrected number here would have been read "
        "as a small\nnonzero charge and used to explain a 1.5 % error.", "",
        "`ENCUT = 520` against the production 450 is deliberate and is not a "
        "mismatch:\nnothing here is subtracted from a 450 eV run, and it is "
        "what the finished h-BN and\nMoS2 runs used, so all four materials' "
        "charges are measured identically.", "",
        potcar_line(mat, cfg), "",
    ])


#: How far an MLIP geometry may sit from the rigid roll before it is refused
#: as a starting point, in nm. Measured on MoS2, where ORB moves the atoms
#: 0.018-0.035 nm and MACE 0.015-0.026 nm, against a nearest-neighbour bond
#: of 0.242 nm. 0.1 nm is therefore about 3x the largest move seen and 40 %
#: of a bond: comfortably permissive for a relaxation, and impossible for one
#: that has reconstructed. The bond-network check below is the real
#: reconstruction detector; this bound catches the cruder failure of a model
#: that has simply fallen apart on an unfamiliar element.
MLIP_SEED_MAX_DR_NM = 0.1


TUBE_PBC = (False, False, True)


def is_seeded(base: str) -> bool:
    """Does this relaxed directory hold a *recorded* MLIP seeding?"""
    return os.path.exists(os.path.join(base, "PROVENANCE.md"))


def check_seeding(base: str, tubes, cfg, roll_dir: str) -> list[str]:
    """Problems with a recorded seeding; empty means it is what it claims.

    Two questions, and the second is the one the gates alone cannot answer:

    * is each POSCAR *a* relaxation of that tube -- same cell, species, bond
      network, bounded displacement (`same_tube`); and
    * is it *the* relaxation `PROVENANCE.md` records, by the displacement it
      wrote down.

    Without the second, reverting the POSCARs to the rigid rolls while
    leaving `PROVENANCE.md` in place passes silently, because a zero
    displacement satisfies every gate. `roll_dir` holds the rolls to measure
    against, which is `nanotubes_CI/` -- never seeded, by construction.
    """
    recorded = provenance_displacements(base)
    problems = []
    if len(recorded) != len(tubes):
        problems.append(
            f"PROVENANCE.md lists {len(recorded)} tubes, the set has "
            f"{len(tubes)}")
    for i, (_, chir) in enumerate(tubes):
        f = f"POSCAR_{i:02d}.vasp"
        p, rp = os.path.join(base, f), os.path.join(roll_dir, f)
        if not os.path.exists(p):
            problems.append(f"{f}: missing")
            continue
        if not os.path.exists(rp):
            problems.append(f"{f}: no rigid roll in "
                            f"{os.path.basename(roll_dir)}/ to measure against")
            continue
        roll = fx.read_poscar(rp, pbc=TUBE_PBC)
        ok, why, stats = same_tube(roll, fx.read_poscar(p, pbc=TUBE_PBC), cfg)
        if not ok:
            problems.append(f"{f}: {why}")
            continue
        if i not in recorded:
            continue
        rms_a, max_a = stats[0] * 10, stats[1] * 10
        want_rms, want_max = recorded[i]
        if abs(rms_a - want_rms) > 1e-3 or abs(max_a - want_max) > 1e-3:
            problems.append(
                f"{f}: sits {rms_a:.4f}/{max_a:.4f} A (rms/max) from the "
                f"roll, but PROVENANCE.md records {want_rms:.4f}/"
                f"{want_max:.4f}. "
                + ("It IS the rigid roll, so the seeding was undone and the "
                   "provenance now\n        asserts something that is not "
                   "there."
                   if max_a < 1e-6 else
                   "This is not the geometry that file describes."))
    return problems


#: Prose whose staleness is its own failure. A benign difference in one of
#: these is *refreshed*, not kept -- the opposite of an INCAR's parallel tags,
#: which are someone's local core count and belong to the machine, not to the
#: record. A path that no longer exists sends a reader nowhere, so leaving it
#: on disk is the worse of the two states.
REFRESH_IF_BENIGN = ("PROVENANCE.md",)


def _provenance_rows(text: str) -> dict:
    """``{index: (rms_A, max_A)}`` parsed out of a PROVENANCE.md's table."""
    out, i = {}, 0
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or not cells[0].startswith("("):
            continue
        try:
            rms = float(cells[2].split()[0])
            mx = float(cells[3].split()[0])
        except (ValueError, IndexError):
            continue
        out[i] = (rms, mx)
        i += 1
    return out


def provenance_displacements(base: str) -> dict:
    """``{index: (rms_A, max_A)}`` from a seeded directory's PROVENANCE.md.

    The table it writes is not decoration. Every gate in `same_tube`
    compares the geometry on disk with the rigid roll and asks whether it
    *could* be that tube relaxed -- and the rigid roll itself passes all of
    them, at zero displacement. So a `PROVENANCE.md` left beside POSCARs
    that have been reverted to the rolls is invisible to those gates, and
    the file then asserts a seeding that is not there. That state is worse
    than no provenance at all, and it is reachable: anything that rewrites
    the POSCARs without removing the file produces it.

    Reading the recorded displacements back and requiring them to match
    makes the claim self-verifying, which is the property phosphorene's
    (0,11) never had.
    """
    p = os.path.join(base, "PROVENANCE.md")
    if not os.path.exists(p):
        return {}
    return _provenance_rows(open(p).read())


def same_tube(roll, got, cfg) -> tuple[bool, str, tuple]:
    """``(ok, reason, (rms, max, gap, lo, hi))`` -- is `got` that tube relaxed?

    The four gates, in one place, because three call sites need to agree on
    them: the seeder before it writes, and `write_set` and
    `write_relaxed_set` when they check what is on disk. Byte-equality with
    the roll is the right test only while nothing has been seeded, and once
    something has it becomes a check that cries wolf on every run -- which,
    as `PARALLEL_TAGS` says a few hundred lines up, is how a check stops
    being read. Distances are in nm.
    """
    center, shell, nbond = cfg["bond"]
    dcell = float(np.abs(np.asarray(got.cell) - np.asarray(roll.cell)).max())
    if dcell > 1e-9:
        return False, (f"the cell moved by {dcell:.2e} nm. The MLIP "
                       f"relaxation must hold it fixed (ISIF = 2)."), ()
    if list(got.species) != list(roll.species):
        return False, ("species or their order changed, so this is not that "
                       "tube and the POTCAR would be wrong"), ()
    d = (got.positions - roll.positions) @ np.linalg.inv(roll.cell)
    d -= np.where(np.asarray(TUBE_PBC)[None, :], np.round(d), 0.0)
    c = d @ roll.cell
    c -= c.mean(axis=0)
    dr = np.linalg.norm(c, axis=1)
    lo, hi, gap = bond_range(got, center, shell, nbond)
    stats = (float(np.sqrt((dr ** 2).mean())), float(dr.max()), gap, lo, hi)
    if gap <= 1.15:
        return False, (f"neighbour gap {gap:.3f} <= 1.15, so the bond "
                       f"network is no longer the flat sheet's -- the model "
                       f"reconstructed the tube"), stats
    if float(dr.max()) > MLIP_SEED_MAX_DR_NM:
        return False, (f"an atom moved {dr.max():.4f} nm, over the "
                       f"{MLIP_SEED_MAX_DR_NM} nm bound"), stats
    return True, "", stats


def seed_relaxed_from_mlip(name: str, cfg: dict, tubes, backend: str,
                           check: bool, force: bool = False) -> bool:
    """Replace `nanotubes/POSCAR_NN.vasp` with an MLIP-relaxed geometry.

    The DFT relaxation's *answer* does not depend on where it starts, only
    its cost does -- so a cheaper starting point costs nothing in accuracy,
    provided it is the same tube and the run still converges to the same
    minimum. Measured on MoS2, whose relaxed series is on disk complete with
    its ionic trajectories: ORB lands within 0.001-0.004 nm of the DFT
    minimum on the four tubes whose DFT relaxation ran to a tight one, and
    the DFT path does not reach that neighbourhood until ionic step 19-31 of
    25-43. So roughly 57 % of that series' ionic steps were spent getting to
    where ORB already is.

    `nanotubes_CI/` is untouched and stays the rigid roll, because the roll
    *is* the clamped-ion condition -- it is not a starting guess for
    anything. The roll therefore remains on disk, byte-identical, for every
    tube, and this changes only which structure the relaxation starts from.

    Four things are checked before anything is written, because this is the
    step that can break the one invariant the decomposition rests on:

    * the cell is bit-identical (an MLIP run with a free cell would change
      the tube's vacuum and its axial period);
    * the species, their order and their count are unchanged;
    * the bond network is still the flat sheet's, by the same neighbour-gap
      test the rolls pass -- this is what catches a reconstruction;
    * no atom has moved more than `MLIP_SEED_MAX_DR_NM` from the roll.

    A failure in any of them refuses the whole material and writes nothing.
    Phosphorene's `(0,11)` is what this is for: a relaxed run started from a
    file 0.0081 nm off the roll with no record of why, and the tube had to be
    dropped from the decomposition because nobody could show it was the same
    geometry. The offsets here are larger, not smaller. The difference is
    that they are recorded, bounded, checked and reproducible.
    """
    mat = cfg["poscar"].split("/")[0]
    base = os.path.join(HERE, mat, "dft", cfg.get("relaxed", "nanotubes"))
    # `mlip_src` names the directory under MLP_<backend>/ holding the
    # geometries to seed from. It defaults to `nanotubes`, which is right for
    # a set rolled from the material's own POSCAR -- and wrong for one rolled
    # from a different sheet, whose seeds must come from a relaxation of
    # *that* sheet. The cell check below would catch the mistake (a different
    # `a` is a different axial period), so this is not the only line standing
    # between the two; it is the one that makes the right thing reachable.
    kind = cfg.get("mlip_src", "nanotubes")
    src_dir = os.path.join(HERE, mat, f"MLP_{backend}", kind)
    if not os.path.isdir(src_dir):
        print(f"   no {os.path.relpath(src_dir, HERE)}/ -- run "
              f"`python examples/validate_mlip.py --backend {backend} "
              f"--only {mat} --kind {kind}` first, or "
              f"`prescreen_seeding.py --export-seeds` where a pre-screen "
              f"has already relaxed this series")
        return False

    rows, want, problems = [], {}, []
    center, shell, nbond = cfg["bond"]
    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, tubes)
        for i, (roll_st, chir) in enumerate(tubes):
            p = os.path.join(src_dir, f"{i:02d}.vasp", "CONTCAR")
            if not os.path.exists(p):
                problems.append(f"({chir.n},{chir.m}): no {p}")
                continue
            roll = fx.read_poscar(
                os.path.join(tmp, f"POSCAR_{i:02d}.vasp"), pbc=TUBE_PBC)
            ok_i, why, stats = same_tube(roll, fx.read_poscar(p, pbc=TUBE_PBC),
                                         cfg)
            if not ok_i:
                problems.append(f"({chir.n},{chir.m}): {why}")
                continue
            rows.append((f"({chir.n},{chir.m})", roll_st.n_atoms) + stats)
            want[f"POSCAR_{i:02d}.vasp"] = open(p).read()

    if problems:
        print(f"   REFUSED to seed {os.path.relpath(base, HERE)}/:")
        for q in problems:
            print(f"     {q}")
        print(f"   Nothing written. The rigid rolls in "
              f"{os.path.relpath(base, HERE)}/ are unchanged.")
        return False
    # Not a guard -- an invariant. Every tube above either appends a reason
    # to `problems` (and the branch just taken refused the whole material) or
    # a POSCAR to `want`, so these cannot disagree. It is asserted rather
    # than deleted because the loop grows: a future `continue` that forgets
    # to record a reason would otherwise seed five tubes out of six silently,
    # and a partial seed is the one outcome with no honest reading.
    assert len(want) == len(tubes), (
        f"{len(want)} of {len(tubes)} geometries accepted with no reason "
        f"recorded for the rest; seeding is all or nothing")

    meta = _mlip_meta(src_dir)
    want["PROVENANCE.md"] = "\n".join([
        f"# {mat}/dft/{os.path.basename(base)} — where these POSCARs came "
        f"from", "",
        f"**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the roll "
        f"relaxed by the\n`{backend}` machine-learned potential"
        + (f" (`{meta.get('model', '?')}`, fmax `{meta.get('fmax', '?')}` "
           f"eV/Ang, `{meta.get('optimizer', '?')}`)" if meta else "")
        + f", written by\n`generate_ci_sets.py --seed-relaxed-from-mlip "
          f"{backend}`. Only the *starting point* of the DFT\nrelaxation "
          f"changed; the answer it converges to does not depend on that, and "
          f"its cost\ndoes.", "",
        "**No MLIP number enters any result.** What is taken from it is "
        "geometry, and only as\na guess the DFT then relaxes. The `CONTCAR`s "
        "and energies that come out of this\ndirectory are DFT.", "",
        f"The rigid roll for every one of these tubes is still on disk, "
        f"byte-identical, in\n"
        f"`{mat}/dft/{cfg.get('subdir', 'nanotubes_CI')}/POSCAR_NN.vasp` — "
        f"that set is the clamped-ion condition, not a\nstarting guess for "
        f"anything, so it is never seeded.", "",
        "## What was checked before writing", "",
        "The cell is bit-identical to the roll's, the species and their "
        "order are unchanged,\nthe neighbour gap is still above 1.15 so the "
        "bond network is the flat sheet's, and no\natom moved more than "
        f"`{MLIP_SEED_MAX_DR_NM}` nm. Any one of those failing refuses the "
        "whole material\nand writes nothing.", "",
        f"| tube | atoms | rms dr | max dr | gap | {center}–{shell} |",
        "|---|---|---|---|---|---|",
        *[f"| {lab} | {n} | {rms * 10:.4f} Å | {mx * 10:.4f} Å | {gap:.3f} | "
          f"{lo * 10:.4f}–{hi * 10:.4f} Å |"
          for lab, n, rms, mx, gap, lo, hi in rows], "",
        "## The control that makes the rest trustworthy", "",
        "Run **one** tube from the rigid roll as well, and check the two "
        "`CONTCAR`s agree to\nwell inside `EDIFFG`. One extra relaxation out "
        "of six rules out the only real risk\nhere: that the MLIP put the "
        "tube in a different basin and the DFT then faithfully\nrelaxed into "
        "the wrong minimum. Nothing else in this directory tests that, and "
        "it\nmatters most for 1T-SnS2, where a 1T' distortion is a real "
        "structure and not a\nnumerical accident.", "",
    ])

    if check:
        same = [f for f, t in want.items()
                if f != "PROVENANCE.md"
                and os.path.exists(os.path.join(base, f))
                and open(os.path.join(base, f)).read() == t]
        print(f"   {len(same)} of {len(tubes)} POSCAR(s) in "
              f"{os.path.relpath(base, HERE)}/ are already the {backend} "
              f"geometries")
        return True
    # Before the `_commit` guard, not after. `_commit` returns False when it
    # wrote nothing -- which is the normal case once the seeds are on disk --
    # so a roll control written only on the far side of that guard can be
    # written exactly once, at seeding time, and its prose then goes stale
    # permanently. That is how three `nanotubes_roll_control/MANIFEST.md`
    # came to tell a reader to `cat Mo/POTCAR` for a run that used `Mo_sv`.
    # The control's own POSCAR is still protected: `_write_roll_control`
    # goes through `_commit` too, which refuses to overwrite a finished run.
    _write_roll_control(name, cfg, tubes, backend, force=force)
    if not _commit(base, want, force=force):
        return False
    worst = max(r[3] for r in rows)
    print(f"   seeded {os.path.relpath(base, HERE)}/POSCAR_00.."
          f"{len(tubes) - 1:02d}.vasp from {backend} "
          f"(max dr {worst * 10:.4f} A), wrote PROVENANCE.md")
    return True


#: Which tube gets the rigid-roll control run. The tightest one: its
#: relaxation is the largest in the series, so it is where a wrong basin is
#: most likely, and it is also the cheapest tube in the set.
ROLL_CONTROL_INDEX = 0


def _write_roll_control(name: str, cfg: dict, tubes, backend: str,
                        force: bool = False) -> None:
    """One tube, started from the rigid roll, as a control on the seeding.

    Seeding is safe if and only if the DFT relaxation converges to the same
    minimum from either starting point. Nothing else written by this script
    tests that, and it is not a theoretical worry: a universal MLIP can
    prefer a different basin, and the DFT will then relax faithfully into it
    and report a perfectly converged answer for a structure the reference
    never computed. 1T-SnS2 is the case to worry about, because 1T' is a real
    distortion and not a numerical accident.

    So: one extra relaxation out of six, on the tightest tube, from the roll.
    If its CONTCAR agrees with the seeded run's to well inside `EDIFFG`, the
    other five are trustworthy. If it does not, none of them are, and the
    whole series goes back to starting from the roll.

    This is written automatically rather than suggested in prose, because a
    control that has to be remembered is a control that does not happen.
    """
    i = ROLL_CONTROL_INDEX
    mat = cfg["poscar"].split("/")[0]
    rel = cfg.get("relaxed", "nanotubes")
    base = os.path.join(HERE, mat, "dft", f"{rel}_roll_control")
    st, chir = tubes[i]
    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, [tubes[i]])
        roll = open(os.path.join(tmp, "POSCAR_00.vasp")).read()
    want = {f"POSCAR_{i:02d}.vasp": roll,
            "INCAR": INCAR_TUBE_RELAX,
            "KPOINTS": kpoints(cfg["nkz"]),
            "run_vasp": RUN_SH.replace("--job-name=CI",
                                       "--job-name=control"),
            "MANIFEST.md": "\n".join([
                f"# {mat} — rigid-roll control on the {backend} seeding", "",
                f"**One tube: ({chir.n},{chir.m}), {st.n_atoms} atoms, "
                f"R = {chir.radius:.3f} nm.** The same relaxation as\n"
                f"`{rel}/{i:02d}.vasp`, with the same INCAR and the same "
                f"k-mesh, started from the **rigid\nroll** instead of from "
                f"the {backend} geometry.", "",
                "## What it answers", "",
                "Seeding the relaxed series from an MLIP is safe if and only "
                "if the DFT converges to\nthe same minimum from either "
                "start. The risk is not that the MLIP is imprecise --\n"
                "the DFT fixes that -- but that it prefers a **different "
                "basin**, in which case the DFT\nrelaxes faithfully into it "
                "and reports a converged answer for a structure the\n"
                "reference never computed. Nothing else in this material's "
                "input tree tests for\nthat.", "",
                "The tightest tube is used because its relaxation is the "
                "largest in the series, so it\nis where a wrong basin is "
                "most likely -- and because it is the cheapest run in the\n"
                "set, so the control costs the least it can.", "",
                "## How to read it", "",
                "    python examples/analyse_dft_sets.py --clamped --only "
                f"{name}", "",
                f"and compare this `CONTCAR` with `{rel}/{i:02d}.vasp/"
                f"CONTCAR` atom by atom, rigid\ntranslation removed. "
                "`EDIFFG = -5E-03` leaves each atom within roughly 0.005 Å "
                "of\nthe minimum, so agreement at that level means one "
                "basin. A disagreement of 0.05 Å\nor more means two, and "
                "then **the whole seeded series is void** — rewrite\n"
                f"`{rel}/` from the rolls with `generate_ci_sets.py --only "
                f"{name} --force` and run it\nthe slow way.", "",
                "This is 1T-SnS2's test more than anyone's: a 1T' distortion "
                "is a real structure, and\nan MLIP nudging the tube toward "
                "it would look like nothing at all in the\nconvergence log.",
                "",
                potcar_line(cfg["poscar"].split("/")[0], cfg), "",
            ])}
    if _commit(base, want, force=force):
        print(f"   wrote {os.path.relpath(base, HERE)}/ — "
              f"({chir.n},{chir.m}) from the rigid roll, as the control that "
              f"the\n     seeding did not change which minimum is found")


def _mlip_meta(src_dir: str) -> dict:
    """The MLIP run's own settings, if it recorded them."""
    for cand in ("summary.json", os.path.join("00.vasp", "mlip.json")):
        p = os.path.join(src_dir, cand)
        if os.path.exists(p):
            try:
                with open(p) as fh:
                    return json.load(fh).get("settings", {})
            except Exception:
                return {}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[],
                    choices=sorted(MATERIALS), help="restrict to one set")
    ap.add_argument("--check", action="store_true",
                    help="verify and print, write nothing")
    ap.add_argument("--seed-relaxed-from-mlip", default=None,
                    metavar="BACKEND",
                    help="replace the relaxed set's starting POSCARs with "
                         "MLIP-relaxed geometries from "
                         "examples/<Material>/MLP_<BACKEND>/nanotubes/, to "
                         "cut DFT ionic steps. The clamped-ion set is never "
                         "touched: the rigid roll IS the clamped-ion "
                         "condition. Refused unless the cell, the species "
                         "and the bond network are provably unchanged.")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an INCAR or KPOINTS that is already on "
                         "disk and different. Refused by default: these "
                         "directories hold finished runs, and rewriting their "
                         "inputs misrepresents what was run")
    args = ap.parse_args()
    names = args.only or sorted(MATERIALS)

    ok = True
    for name in names:
        cfg = MATERIALS[name]
        sheet, tubes, h = build(name, cfg)
        print("=" * 78)
        first, last = tubes[0][1], tubes[-1][1]
        print(f"{name}: {len(tubes)} tubes, ({first.n},{first.m}) to "
              f"({last.n},{last.m}), {first.kind}, R = {first.radius:.3f}"
              f"-{last.radius:.3f} nm, {tubes[0][0].n_atoms}"
              f"-{tubes[-1][0].n_atoms} atoms, h/R <= "
              f"{h / first.radius:.3f}")
        center, shell, nbond = cfg["bond"]
        for st, c in tubes:
            lo, hi, gap = bond_range(st, center, shell, nbond)
            assert gap > 1.15, f"{name} ({c.n},{c.m}): bond gap {gap:.3f}"
        print(f"   bond network intact in all {len(tubes)} "
              f"(every neighbour gap > 1.15)")
        periods = {round(c.length, 9) for _, c in tubes}
        assert len(periods) == 1, f"{name}: axial period varies {periods}"
        print(f"   one axial period, {periods.pop():.4f} nm, so one k-mesh "
              f"(1 1 {cfg['nkz']}) is right for the whole series")
        ok &= write_set(name, cfg, sheet, tubes, h, args.check,
                        force=args.force)
        spec = cfg.get("lattice")
        # True means one biaxial scan; a tuple names the axes to scan one at
        # a time, for a sheet whose in-plane lattice constants are
        # independent.
        for axis in ((None,) if spec is True else tuple(spec or ())):
            # One scan per cutoff. The default is the relaxation cutoff
            # alone; the two materials whose sensitivity to `a` made the
            # question worth asking also carry the production cutoff.
            for encut in cfg.get("lattice_cutoffs", (700,)):
                write_lattice_scan(name, cfg, sheet, args.check,
                                   force=args.force, axis=axis, encut=encut)
        if cfg.get("relaxed_set"):
            write_relaxed_set(name, cfg, sheet, tubes, h, args.check,
                              force=args.force)
            if args.seed_relaxed_from_mlip:
                ok &= seed_relaxed_from_mlip(
                    name, cfg, tubes, args.seed_relaxed_from_mlip,
                    args.check, force=args.force)
        if cfg.get("bec"):
            write_bec(name, cfg, args.check, force=args.force)

    print("=" * 78)
    if not ok:
        # `ok` goes false for two different reasons -- a POSCAR that does
        # not match the series it will be subtracted from, and a refusal to
        # rewrite a finished run's inputs. Naming only the first sends
        # someone to re-roll a series that was never wrong.
        print("did not finish cleanly: a POSCAR mismatched the series it "
              "will be subtracted from, or writing was refused over a "
              "finished run. The reason is on the line above; nothing was "
              "overwritten.")
        sys.exit(1)
    print("every clamped-ion POSCAR matches the relaxed series it will be "
          "subtracted from" if not args.check else
          "checked: every clamped-ion POSCAR matches the relaxed series it "
          "will be subtracted from")


if __name__ == "__main__":
    main()
