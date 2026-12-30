# WSe2/dft/nanotubes — where these POSCARs came from

**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the roll relaxed by the
`orb` machine-learned potential (`default`, fmax `0.005` eV/Ang, `lbfgs`), written by
`generate_ci_sets.py --seed-relaxed-from-mlip orb`. Only the *starting point* of the DFT
relaxation changed; the answer it converges to does not depend on that, and its cost
does.

**No MLIP number enters any result.** What is taken from it is geometry, and only as
a guess the DFT then relaxes. The `CONTCAR`s and energies that come out of this
directory are DFT.

The rigid roll for every one of these tubes is still on disk, byte-identical, in
`WSe2/dft/nanotubes_CI/POSCAR_NN.vasp` — that set is the clamped-ion condition, not a
starting guess for anything, so it is never seeded.

## What was checked before writing

The cell is bit-identical to the roll's, the species and their order are unchanged,
the neighbour gap is still above 1.15 so the bond network is the flat sheet's, and no
atom moved more than `0.1` nm. Any one of those failing refuses the whole material
and writes nothing.

| tube | atoms | rms dr | max dr | gap | W–Se |
|---|---|---|---|---|---|
| (12,12) | 72 | 0.4271 Å | 0.4506 Å | 1.524 | 2.5220–2.6228 Å |
| (13,13) | 78 | 0.3991 Å | 0.4207 Å | 1.531 | 2.5240–2.6154 Å |
| (15,15) | 90 | 0.3511 Å | 0.3702 Å | 1.543 | 2.5275–2.6043 Å |
| (17,17) | 102 | 0.3105 Å | 0.3276 Å | 1.552 | 2.5288–2.5962 Å |
| (20,20) | 120 | 0.2617 Å | 0.2768 Å | 1.563 | 2.5301–2.5875 Å |
| (24,24) | 144 | 0.2150 Å | 0.2282 Å | 1.575 | 2.5320–2.5797 Å |

## The control that makes the rest trustworthy

Run **one** tube from the rigid roll as well, and check the two `CONTCAR`s agree to
well inside `EDIFFG`. One extra relaxation out of six rules out the only real risk
here: that the MLIP put the tube in a different basin and the DFT then faithfully
relaxed into the wrong minimum. Nothing else in this directory tests that, and it
matters most for 1T-SnS2, where a 1T' distortion is a real structure and not a
numerical accident.
