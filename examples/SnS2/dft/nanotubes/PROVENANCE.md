# SnS2/dft/nanotubes — where these POSCARs came from

**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the roll relaxed by the
`orb` machine-learned potential (`default`, fmax `0.005` eV/Ang, `lbfgs`), written by
`generate_ci_sets.py --seed-relaxed-from-mlip orb`. Only the *starting point* of the DFT
relaxation changed; the answer it converges to does not depend on that, and its cost
does.

**No MLIP number enters any result.** What is taken from it is geometry, and only as
a guess the DFT then relaxes. The `CONTCAR`s and energies that come out of this
directory are DFT.

The rigid roll for every one of these tubes is still on disk, byte-identical, in
`SnS2/dft/nanotubes_CI/POSCAR_NN.vasp` — that set is the clamped-ion condition, not a
starting guess for anything, so it is never seeded.

## What was checked before writing

The cell is bit-identical to the roll's, the species and their order are unchanged,
the neighbour gap is still above 1.15 so the bond network is the flat sheet's, and no
atom moved more than `0.1` nm. Any one of those failing refuses the whole material
and writes nothing.

| tube | atoms | rms dr | max dr | gap | Sn–S |
|---|---|---|---|---|---|
| (10,10) | 60 | 0.3122 Å | 0.3327 Å | 1.556 | 2.5527–2.7479 Å |
| (11,11) | 66 | 0.2817 Å | 0.2989 Å | 1.575 | 2.5550–2.7231 Å |
| (13,13) | 78 | 0.2384 Å | 0.2513 Å | 1.602 | 2.5589–2.6924 Å |
| (14,14) | 84 | 0.2215 Å | 0.2327 Å | 1.612 | 2.5608–2.6824 Å |
| (17,17) | 102 | 0.1871 Å | 0.1965 Å | 1.636 | 2.5648–2.6613 Å |
| (20,20) | 120 | 0.1658 Å | 0.1740 Å | 1.652 | 2.5682–2.6487 Å |

## The control that makes the rest trustworthy

Run **one** tube from the rigid roll as well, and check the two `CONTCAR`s agree to
well inside `EDIFFG`. One extra relaxation out of six rules out the only real risk
here: that the MLIP put the tube in a different basin and the DFT then faithfully
relaxed into the wrong minimum. Nothing else in this directory tests that, and it
matters most for 1T-SnS2, where a 1T' distortion is a real structure and not a
numerical accident.
