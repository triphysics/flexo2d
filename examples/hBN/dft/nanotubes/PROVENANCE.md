# hBN/dft/nanotubes — where these POSCARs came from

**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the roll relaxed by the
`orb` machine-learned potential (`orb_v3_conservative_inf_omat`, fmax `0.005` eV/Ang, `lbfgs`), written by
`generate_ci_sets.py --seed-relaxed-from-mlip orb`. Only the *starting point* of the DFT
relaxation changed; the answer it converges to does not depend on that, and its cost
does.

**No MLIP number enters any result.** What is taken from it is geometry, and only as
a guess the DFT then relaxes. The `CONTCAR`s and energies that come out of this
directory are DFT.

The rigid roll for every one of these tubes is still on disk, byte-identical, in
`hBN/dft/nanotubes_CI/POSCAR_NN.vasp` — that set is the clamped-ion condition, not a
starting guess for anything, so it is never seeded.

## What was checked before writing

The cell is bit-identical to the roll's, the species and their order are unchanged,
the neighbour gap is still above 1.15 so the bond network is the flat sheet's, and no
atom moved more than `0.1` nm. Any one of those failing refuses the whole material
and writes nothing.

| tube | atoms | rms dr | max dr | gap | B–N |
|---|---|---|---|---|---|
| (10,10) | 40 | 0.0264 Å | 0.0384 Å | 1.989 | 1.4519–1.4528 Å |
| (11,11) | 44 | 0.0257 Å | 0.0365 Å | 1.991 | 1.4520–1.4526 Å |
| (13,13) | 52 | 0.0248 Å | 0.0354 Å | 1.994 | 1.4520–1.4525 Å |
| (14,14) | 56 | 0.0248 Å | 0.0349 Å | 1.995 | 1.4520–1.4526 Å |
| (17,17) | 68 | 0.0262 Å | 0.0357 Å | 1.997 | 1.4518–1.4527 Å |
| (20,20) | 80 | 0.0286 Å | 0.0376 Å | 1.997 | 1.4517–1.4529 Å |

## The control that makes the rest trustworthy

Run **one** tube from the rigid roll as well, and check the two `CONTCAR`s agree to
well inside `EDIFFG`. One extra relaxation out of six rules out the only real risk
here: that the MLIP put the tube in a different basin and the DFT then faithfully
relaxed into the wrong minimum. Nothing else in this directory tests that, and it
matters most for 1T-SnS2, where a 1T' distortion is a real structure and not a
numerical accident.
