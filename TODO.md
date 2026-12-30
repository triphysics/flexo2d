# flexo2d — open work

One line per open item, ordered by what has to be true before the next is
worth doing. **P0 is a set of gates: until those pass, no number out of this
code should go in a paper.**

## Open physics questions

* **MoS₂'s +1.8 % clamped-ion residual.** Four explanations have died by
  prediction — residual sheet strain, linear in |Z\*|, a common offset, and
  the production cutoff. Nothing is left among sheet geometry or cutoff.
  Graphene's −1.1 % is the same question on a material whose published φ^LM
  is exactly zero.
* **MoS₂'s Born charges at the relaxed lattice constant.**
  `examples/MoS2/BEC_relaxed_cell/` holds the inputs; they have not been
  submitted. h-BN's are run and refuted the `dZ*/da` hypothesis, so this is
  now a consistency check on the slope rather than a test.
* **The form of the φ^LM model.** h-BN's φ^LM moved +2.6 % between the two
  sheets while its dipole-active geometry moved under 1 %, and the Born
  charges account for a thirteenth of it. The quadrupolar and gradient terms
  depend on how induced charge is *distributed*, not on a per-atom `Z*`.
  This is a modelling question, not another DFT run.

## P0 — validation gates

* **Finish WSe₂'s relaxed tube `05`.** It is the only one of the WSe₂ and SnS₂
  runs still outstanding. Their clamped-ion sets are finished and agree with
  the reference to +1.2 % and −1.0 %.
* **Tighten `EDIFFG` on the SnS₂ and MoS₂ rigid-roll controls.** The seeded
  and unseeded tubes differ by up to 0.020 Å and 0.013 Å, past the 0.005 Å
  pass mark and short of the 0.05 Å fail mark. Nearly all of it is a uniform
  change of radius, the soft breathing mode, rather than a rearrangement.
  h-BN and WSe₂ agree to 0.002 Å or better.
* **Re-run the MoS₂ (24,24) tube at `KPOINTS = 1 1 7`.** Cheap. Its relaxed
  run is under-relaxed at the old `1 1 3`, caught independently by its strain
  energy, its log moment and its MLIP displacement.
* **Resolve phosphorene armchair, or state it is unresolvable here.** Its
  clamped-ion vacuum plateau is 79–140 % of the potential step in four of six
  tubes. The zigzag direction is *not* unresolved and agrees to 1.5 %.
* **Reproduce the known in-plane piezoelectric coefficient**, and **keep the
  graphene null test in CI**.

## P1–P4 — the physics inputs, and a rigorous reference

* **Converge to q → 0**, and **pin down the electrical boundary conditions**.
* **Sort out the neutral plane / material point.**
* **Remove the point-charge approximation**: a Wannier-centre charge model,
  the partition ambiguity addressed head-on, and clamped-ion separated from
  relaxed-ion properly. The nanotube cross-check is implemented and its gate
  passes.
* **Benchmark against long-wave DFPT.**

## MLIP geometry — validated for h-BN and MoS₂, not universally

* **Validate ORB per material before using it on one**; **push the tube
  series to large R** where DFT cannot go; **run UMA** (wired up in
  `mlip.uma_calculator`, weights gated); **fine-tune on the 677 ionic steps
  already on disk**; and **report MACE-MPA-0's h-BN failure upstream** — it
  puts a rippled configuration below flat.

## Housekeeping

* **No CI.** A test matrix is what would turn `requires-python = ">=3.9"`
  from a claim into a fact; only 3.11 has actually been run. The packaging
  metadata itself is done — licence, authors, classifiers, urls, keywords and
  `CITATION.cff` all exist.
* **The shipped POSCARs only match the generator under MKL.** Found by
  running `--check` in a different BLAS environment.
* **Collapse `BEC/` and `BEC_relaxed_cell/` once nothing reads the pair** —
  blocked, not forgotten: the derivative *is* the comparison, and `BEC/` is
  also the record of four materials' charges on one footing.
* **`examples/figures/hBN_locpot_check.png` is orphaned.** `draw()` in
  `analyse_dft_sets.py` writes seven stems and this is not one of them, so
  `--figures` will not regenerate it. Either restore the panel or drop the
  file; [docs/tutorial-hbn.md](docs/tutorial-hbn.md) says so in the meantime.
* **Smaller items** — non-Cartesian ripple generation, `lattice.py`'s
  reduction extended to the ripple path, non-orthorhombic cells end to end,
  and the ripple analogue of the density figures — are open
  too.

## Not here any more

The open items that belonged to the harmonic ripple route — reformulating or
removing the `f1111`/`e111` block, disentangling the amplitude/wavevector
confound, richer cluster sampling, warning when `V0`/`W0` are kinematic —
went with that route to
[flexo2d-fem](https://github.com/triphysics/flexo2d-fem).
