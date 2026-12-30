# MoS2/dft/nanotubes — where these POSCARs came from

**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the roll relaxed by the
`orb` machine-learned potential (`orb_v3_conservative_inf_omat`, fmax `0.005` eV/Ang, `lbfgs`), written by
`generate_ci_sets.py --seed-relaxed-from-mlip orb`. Only the *starting point* of the DFT
relaxation changed; the answer it converges to does not depend on that, and its cost
does.

**No MLIP number enters any result.** What is taken from it is geometry, and only as
a guess the DFT then relaxes. The `CONTCAR`s and energies that come out of this
directory are DFT.

The rigid roll for every one of these tubes is still on disk, byte-identical, in
`MoS2/dft/nanotubes_CI/POSCAR_NN.vasp` — that set is the clamped-ion condition, not a
starting guess for anything, so it is never seeded.

## What was checked before writing

The cell is bit-identical to the roll's, the species and their order are unchanged,
the neighbour gap is still above 1.15 so the bond network is the flat sheet's, and no
atom moved more than `0.1` nm. Any one of those failing refuses the whole material
and writes nothing.

| tube | atoms | rms dr | max dr | gap | Mo–S |
|---|---|---|---|---|---|
| (12,12) | 72 | 0.3020 Å | 0.3217 Å | 1.526 | 2.3827–2.4774 Å |
| (13,13) | 78 | 0.2814 Å | 0.2997 Å | 1.534 | 2.3847–2.4711 Å |
| (15,15) | 90 | 0.2459 Å | 0.2622 Å | 1.548 | 2.3880–2.4613 Å |
| (17,17) | 102 | 0.2163 Å | 0.2310 Å | 1.560 | 2.3892–2.4540 Å |
| (20,20) | 120 | 0.1802 Å | 0.1932 Å | 1.573 | 2.3909–2.4461 Å |
| (24,24) | 144 | 0.1437 Å | 0.1549 Å | 1.585 | 2.3930–2.4391 Å |

## The control that makes the rest trustworthy

Run **one** tube from the rigid roll as well, and check the two `CONTCAR`s agree to
well inside `EDIFFG`. One extra relaxation out of six rules out the only real risk
here: that the MLIP put the tube in a different basin and the DFT then faithfully
relaxed into the wrong minimum. Nothing else in this directory tests that, and it
matters most for 1T-SnS2, where a 1T' distortion is a real structure and not a
numerical accident.
