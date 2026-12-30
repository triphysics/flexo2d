#!/usr/bin/env python3
"""Does re-rolling from the relaxed primitive cell change the tube's *internal*
relaxation -- and by enough for DFT to resolve?

The clamped-ion half of that question is answered: both sheets were wrong, and
`nanotubes_CI/` lands on the published GGA value (h-BN
-0.0498 against -0.0502, MoS2 -0.3361 against -0.3301). What is not answered is
the other half of the decomposition,

    phi^total = phi^CI + phi^LM,

and for h-BN that half *is* the answer: the published split is -0.0502 clamped
against -0.1760 lattice-mediated, so phi^LM carries 78 % of the total. For MoS2
it carries 11 %. The h-BN total currently on record pairs the corrected phi^CI
with a phi^LM relaxed from the sheet that correction replaced, which is not a
decomposition of one material.

Relaxing the tubes in DFT fixes that, and costs about 4 h for h-BN and 26-60 h
for MoS2 (measured from the existing `nanotubes/` runs; MoS2's largest tube
managed 7 ionic steps in 6 h, and it did that at the wrong k-mesh). This script
is what decides whether MoS2's share of that is worth spending, *before* it is
spent.

What it does
------------
Relaxes both tube sets -- the one rolled from the old sheet and the one rolled
from the relaxed sheet -- with a machine-learned potential, fixed cell, ions
free, and compares the internal relaxation the two sheets produce. Three legs,
because the second is meaningless without the first:

1. **Calibration.** MLIP against DFT on the *old* sheet, whose DFT relaxation
   is already on disk under `<mat>/dft/nanotubes/`. This is the only thing that
   says how small a geometric difference this model can be trusted to see.
2. **Signal.** MLIP(old sheet) against MLIP(new sheet), the same model on both,
   so the model's systematic error is common to the two and largely cancels.
3. **The ratio.** Signal over calibration. Below one, the pre-screen has
   measured nothing and says so.

What it is not
--------------
**Not a prediction of phi^LM in nV.m.** No flexoelectric coefficient comes out
of an MLIP, and the point-charge probe reported below is not phi^LM either: a
rigid Born tensor carried onto a bent tube gives +0.27 nV.m for h-BN where the
true total is -0.20. `analyse_dft_sets.py` says so where it prints it, and that
warning is not suspended here. The probe is used for the one thing it is good
for -- as a sensitive scalar fingerprint of a relaxed geometry -- and only its
*fractional change between two nearly identical structures* is read.

So the prediction this script records is a fractional one: how much the
internal relaxation moves when the sheet is corrected, expressed as a fraction,
to be compared against the fractional change in phi^LM that DFT will report.

    python examples/prescreen_relaxed_primcell.py --only hBN
    python examples/prescreen_relaxed_primcell.py --backend orb --model orb_v3_conservative_inf_omat
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flexo2d as fx
from flexo2d import mlip

import analyse_dft_sets as A

HERE = os.path.dirname(os.path.abspath(__file__))
TUBE_PBC = (False, False, True)

#: The two sheets this script compares, and the clamped-ion set each was
#: rolled into. `dft_relaxed` is the DFT relaxation of that roll where one
#: existed when the comparison was made.
#:
#: **Both of the `superseded` paths have left this repository.** h-BN and
#: MoS2 were re-rolled from their relaxed primitive cells, the re-rolled sets
#: took the plain names, and the sheets and sets they replaced were moved to
#: `example_old_cell_not_relaxed/`. The paths are kept verbatim so the guard
#: in `main` can name exactly what is missing instead of failing on whichever
#: `open()` happens to come first.
SHEETS = {
    "superseded": dict(poscar="{mat}/POSCAR_as_built.vasp",
                       ci="nanotubes_CI_as_built",
                       dft_relaxed="nanotubes_as_built"),
    "current": dict(poscar="{mat}/POSCAR",
                    ci="nanotubes_CI",
                    dft_relaxed=None),
}

#: Where the answer is written. One directory per material, under the set the
#: pre-screen is about.
OUT = "{mat}/dft/nanotubes/mlip_prescreen"

#: Tubes excluded from the DFT calibration, per material, and why. These are
#: `CLAMPED_SETS[...]["drop_relaxed"]` -- the same exclusions the decomposition
#: itself makes, for the same reasons, read from there rather than retyped.
def _dropped(mat: str) -> set[int]:
    return set(A.CLAMPED_SETS[mat].get("drop_relaxed", ()))


def reuse_or_relax(saved: str, i: int, st: fx.Structure, calc, args):
    """One relaxation, or the one a previous run already did.

    The relaxations are the whole cost of this script and the report is
    cheap, so a fix to the report must not mean redoing them. A reused
    geometry carries no step count or force, and the report says so rather
    than printing a plausible zero.
    """
    p = os.path.join(saved, f"CONTCAR_{i:02d}.vasp")
    if args.reuse and os.path.exists(p):
        return mlip.RelaxResult(
            structure=read_tube(p), energy=float("nan"),
            fmax=float("nan"), steps=-1, converged=True,
            max_displacement=float("nan"), rms_displacement=float("nan"),
            drift=float("nan"), energy_per_atom=float("nan"))
    return mlip.relax(st, calc, fmax=args.fmax, steps=args.steps,
                      optimizer=args.optimizer)


def read_sheet(rel: str) -> fx.Structure:
    """A sheet POSCAR, standardized -- which is NOT optional.

    Every POSCAR in `examples/` is written with `gamma = 120 deg`, and in that
    setting `(n, n)` is a different tube from the one the textbook convention
    means: the radius comes out a factor of sqrt(3) wrong, silently, because a
    perfectly valid tube is what you get. `generate_ci_sets.build` and
    `analyse_dft_sets` both call `prepare_sheet` first; this file did not, and
    the only symptom was a radius column nobody cross-checked.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fx.prepare_sheet(fx.read_poscar(os.path.join(HERE, rel)))


def check_radii(mat: str, rel: str, chis, cells) -> None:
    """The cells here must be the cells the POSCARs on disk were rolled with.

    The rolls are read from disk, so a wrong cell never corrupts a geometry --
    it corrupts the *curvature axis* the probe is fitted against, and a
    polarization plotted against the wrong kappa still fits a straight line.
    This compares against the generator, which is what wrote the POSCARs.
    """
    import generate_ci_sets as gen
    want = gen.build(mat, gen.MATERIALS[mat])[1]
    got = {(c.n, c.m): c.radius for c in cells}
    for st, c in want:
        assert (c.n, c.m) in got, (c.n, c.m)
        assert abs(got[(c.n, c.m)] - c.radius) < 1e-9, (
            f"{mat} ({c.n},{c.m}): this script builds R = "
            f"{got[(c.n, c.m)]:.4f} nm where generate_ci_sets.py rolled "
            f"R = {c.radius:.4f} nm. The tubes on disk are the generator's, "
            f"so the probe would be fitted against the wrong curvature.")


def read_tube(path: str) -> fx.Structure:
    """A tube POSCAR, with the tube's periodicity -- axial only."""
    st = fx.read_poscar(path)
    return fx.Structure(species=st.species, positions=st.positions,
                        cell=st.cell, pbc=TUBE_PBC, label=st.label)


def displacement(a: fx.Structure, b: fx.Structure) -> tuple[float, float]:
    """``(rms, max)`` in Angstrom, after unwrapping `b` onto `a`.

    VASP folds fractional coordinates into [0,1), so an atom that sat at
    z = 0 comes back at z ~ c. Comparing without unwrapping reports a whole
    lattice vector of motion for a structure that did not move.
    """
    assert list(a.species) == list(b.species), "atom order differs"
    d = (b.positions - a.positions) @ np.linalg.inv(b.cell)
    d -= np.where(np.asarray(TUBE_PBC)[None, :], np.round(d), 0.0)
    r = np.linalg.norm(d @ b.cell, axis=1) * 10.0        # nm -> Angstrom
    return float(np.sqrt((r ** 2).mean())), float(r.max())


def split_relaxation(roll: fx.Structure, rel: fx.Structure,
                     centre: str, shell: list) -> tuple[float, float]:
    """``(breathing, buckling)`` in milli-Angstrom, from one relaxation.

    The rms displacement of leg 2 is a norm, and a norm cannot tell these
    two apart -- which matters here more than anywhere, because only one of
    them can polarize anything:

    * **breathing**, the mean radial dilation of the whole wall. A uniform
      radial expansion moves every sublattice outward by the same amount, so
      it separates no charge and carries no dipole. It is what a tube rolled
      from a *strained* sheet does: the flat sheet is not at its own
      equilibrium, the tube relieves that, and the absolute relief grows with
      the circumference.
    * **buckling**, the radial separation of the shell sublattice from the
      centre one. This is the dipole-active part, and it is the only part
      `phi^LM` is generated by.

    A sheet correction can therefore move the rms a long way while moving
    `phi^LM` not at all, and without this split the report would show exactly
    that and look self-contradictory.
    """
    def radii(st):
        p = np.asarray(st.positions)
        c = p[:, :2].mean(axis=0)
        return np.linalg.norm(p[:, :2] - c[None, :], axis=1)
    sp = np.asarray(roll.species)
    r0, r1 = radii(roll), radii(rel)
    sh = np.isin(sp, list(shell))
    ce = sp == centre
    sep0 = r0[sh].mean() - r0[ce].mean()
    sep1 = r1[sh].mean() - r1[ce].mean()
    return float(1e4 * (r1 - r0).mean()), float(1e4 * (sep1 - sep0))


def probe(sheet: fx.Structure, cfg: dict, tubes: list, cells: list,
          model) -> float:
    """The point-charge probe's curvature slope on one set of geometries.

    A geometric fingerprint, not a coefficient -- see the module docstring.
    """
    scheme = fx.NeighbourShell(cfg["center"], cfg["shell"],
                               cutoff=cfg["cutoff"])
    series = fx.TubeSeries(tubes=tubes, cells=cells, sheet=sheet)
    return float(fx.tube_flexo(series, model, scheme).f_curvature)


def charge_model(mat: str, cfg: dict):
    """Born charges where the LEPSILON run is there, Bader otherwise.

    Both are rigid point-charge models carried onto a bent tube and neither is
    phi^LM. Born is preferred only because it is the one that converts a
    displacement into a dipole by definition.
    """
    for d in (os.path.join(HERE, mat, "dft", "BEC"),
              os.path.join(HERE, mat, "BEC")):
        bec = os.path.join(d, "OUTCAR")
        if not os.path.exists(bec):
            continue
        flat = fx.read_poscar(os.path.join(d, "POSCAR"))
        try:
            z = fx.born_charges_by_species(bec, flat.species)
            return fx.BornCharges(
                z, normal_species=cfg.get("normal_species")), f"Born ({d})"
        except ValueError:
            break
    return (fx.FixedCharges(fx.REFERENCE_CHARGE_SETS[cfg["charges"]]),
            f"Bader {cfg['charges']}")


def run(mat: str, args) -> dict:
    cfg = A.MATERIALS[mat]
    chis = A.CLAMPED_SETS[mat]["chiralities"]
    base = os.path.join(HERE, mat, "dft")
    print("=" * 78)
    print(f"{mat}: MLIP pre-screen, {len(chis)} tubes x 2 sheets")

    have = all(os.path.exists(os.path.join(HERE, OUT.format(mat=mat), t,
                                           f"CONTCAR_{i:02d}.vasp"))
               for t in SHEETS for i in range(len(chis)))
    if args.reuse and have:
        calc = None
        print("  reusing the geometries on disk; nothing is relaxed")
    else:
        mlip.set_threads(args.threads)
        calc = mlip.calculator(args.backend, model=args.model,
                               device=args.device)
    direct = (args.backend == "orb" and mlip.orb_is_direct_force(args.model))
    if calc is not None:
        print(f"  {args.backend} / {args.model} on {args.device}"
              + ("  -- DIRECT FORCE: geometry only, and that is all this "
                 "script asks of it" if direct else "  (conservative)"))

    model, model_tag = charge_model(mat, cfg)
    print(f"  probe charges: {model_tag}")

    out: dict = {"material": mat, "sheets": {}}
    for tag, spec in SHEETS.items():
        sheet = read_sheet(spec["poscar"].format(mat=mat))
        cells = [fx.chiral_cell(sheet.cell[0], sheet.cell[1], n, m)
                 for n, m in chis]
        check_radii(mat, spec["poscar"].format(mat=mat), chis, cells)
        ci = os.path.join(base, spec["ci"])
        rolls = [read_tube(os.path.join(ci, f"POSCAR_{i:02d}.vasp"))
                 for i in range(len(chis))]

        saved = os.path.join(HERE, OUT.format(mat=mat), tag)
        rel, rows = [], []
        for i, st in enumerate(rolls):
            r = reuse_or_relax(saved, i, st, calc, args)
            if r.steps >= 0 and not r.converged:
                print(f"  !! ({chis[i][0]},{chis[i][1]}) did not reach "
                      f"fmax {args.fmax}: {r.fmax:.4f} eV/Ang in "
                      f"{r.steps} steps")
            rel.append(r.structure)
            rms, mx = displacement(st, r.structure)
            # NaN is not JSON. A reused geometry has no step count, no
            # force and no energy, and null says that where NaN would be
            # written as a bare token no strict parser accepts.
            breath, buck = split_relaxation(st, r.structure,
                                            cfg["center"], cfg["shell"])
            rows.append(dict(chirality=list(chis[i]),
                             radius_nm=float(cells[i].radius),
                             breathing_mA=breath, buckling_mA=buck,
                             steps=int(r.steps), converged=bool(r.converged),
                             fmax_eV_per_Ang=(None if r.steps < 0
                                              else float(r.fmax)),
                             energy_eV=(None if r.steps < 0
                                        else float(r.energy)),
                             rms_A=rms, max_A=mx))
        out["sheets"][tag] = dict(
            poscar=spec["poscar"].format(mat=mat),
            a_Ang=float(np.linalg.norm(sheet.cell[0]) * 10.0),
            ci_set=spec["ci"], tubes=rows,
            probe_roll=probe(sheet, cfg, rolls, cells, model),
            probe_relaxed=probe(sheet, cfg, rel, cells, model))
        out["sheets"][tag]["_structures"] = rel

        print(f"\n  {tag} sheet, a = {out['sheets'][tag]['a_Ang']:.4f} A "
              f"({spec['ci']}/)")
        print(f"    {'(n,m)':>9} {'R (nm)':>7} {'steps':>6} {'rms (A)':>9} "
              f"{'max (A)':>9}")
        for row in rows:
            n, m = row["chirality"]
            steps = "reused" if row["steps"] < 0 else str(row["steps"])
            print(f"    {f'({n},{m})':>9} {row['radius_nm']:7.4f} "
                  f"{steps:>6} {row['rms_A']:9.4f} {row['max_A']:9.4f}")

    # ---- leg 1: calibration, MLIP against DFT on the sheet that has both
    spec = SHEETS["superseded"]
    drop = _dropped(mat)
    cal = []
    for i in range(len(chis)):
        if i in drop:
            continue
        c = os.path.join(base, spec["dft_relaxed"], f"{i:02d}.vasp", "CONTCAR")
        if not os.path.exists(c):
            continue
        rms, mx = displacement(out["sheets"]["superseded"]["_structures"][i],
                               read_tube(c))
        cal.append(dict(chirality=list(chis[i]), rms_A=rms, max_A=mx))
    out["calibration"] = dict(against=f"{spec['dft_relaxed']}/ (old sheet, "
                                      f"DFT relaxed)",
                              dropped=sorted(drop), tubes=cal)
    return out


def report(out: dict) -> dict:
    """Print the three legs and return the prediction they imply."""
    mat = out["material"]
    old, new = out["sheets"]["superseded"], out["sheets"]["current"]
    cal = out["calibration"]["tubes"]

    print(f"\n  {'-' * 74}")
    print(f"  leg 1 -- calibration: this model against DFT, old sheet, "
          f"{len(cal)} tube(s)")
    if not cal:
        print("    NO DFT relaxation on disk for the old sheet, so there is "
              "no error bar and\n    the comparison below cannot be read. "
              "This is a refusal, not a small caveat:\n    a geometric "
              "difference with no scale to measure it against is a number, "
              "not\n    a result.")
        floor = None
    else:
        rmss = [c["rms_A"] for c in cal]
        for c in cal:
            n, m = c["chirality"]
            print(f"    ({n},{m}) rms {c['rms_A']:.4f} A   "
                  f"max {c['max_A']:.4f} A")
        floor = float(np.mean(rmss))
        if out["calibration"]["dropped"]:
            print(f"    excluding tube(s) "
                  f"{out['calibration']['dropped']} -- "
                  f"CLAMPED_SETS drop_relaxed")
        print(f"    mean rms error {floor:.4f} A  <- the floor: a sheet-to-"
              f"sheet difference\n    below this is not something this model "
              f"can be trusted to see")

    print(f"\n  leg 2 -- signal: the same model on both sheets")
    sig = []
    for a, b in zip(old["tubes"], new["tubes"]):
        n, m = a["chirality"]
        d = b["rms_A"] - a["rms_A"]
        sig.append(abs(d))
        print(f"    ({n},{m}) internal relaxation rms {a['rms_A']:.4f} -> "
              f"{b['rms_A']:.4f} A   ({d:+.4f})")
    signal = float(np.mean(sig))
    print(f"    mean |change| {signal:.4f} A")

    # ---- leg 2b: and how much of that could polarize anything
    print(f"\n  leg 2b -- the same change, split into the part that can "
          f"carry a dipole\n           and the part that cannot")
    print(f"    {'(n,m)':>9} | {'breathing (mA)':>27} | "
          f"{'buckling (mA)':>25}")
    print(f"    {'':>9} | {'old':>12} {'new':>14} | {'old':>11} {'new':>13}")
    bre, buc = [], []
    for a, b in zip(old["tubes"], new["tubes"]):
        n, m = a["chirality"]
        bre.append(b["breathing_mA"] - a["breathing_mA"])
        buc.append(b["buckling_mA"] - a["buckling_mA"])
        print(f"    {f'({n},{m})':>9} | {a['breathing_mA']:12.2f} "
              f"{b['breathing_mA']:14.2f} | {a['buckling_mA']:11.3f} "
              f"{b['buckling_mA']:13.3f}")
    mb = float(np.mean(np.abs(bre)))
    mk = float(np.mean(np.abs(buc)))
    rel_k = 100 * mk / np.mean([abs(a["buckling_mA"])
                                for a in old["tubes"]])
    pr_split = dict(breathing_change_mA=mb, buckling_change_mA=mk,
                    buckling_change_pct=float(rel_k))
    print(f"    mean |change|: breathing {mb:.2f} mA, buckling "
          f"{mk:.3f} mA ({rel_k:.1f} % of it)")
    print(f"    A uniform radial dilation moves every sublattice together, "
          f"so it separates no\n    charge. {100 * mb / (mb + mk):.1f} % of "
          f"the displacement above is that, and it is\n    invisible to "
          f"phi^LM. The buckling is the part that is not.")

    pr = dict(material=mat, floor_A=floor, signal_A=signal, **pr_split)
    print(f"\n  leg 3 -- signal / floor")
    # Read on the rms, which is what the floor was measured on. The split
    # above is what says whether a resolved change means anything for phi^LM.
    if floor is None:
        print("    undecidable: no calibration.")
        pr["verdict"] = "undecidable"
        return pr
    ratio = signal / floor
    pr["ratio"] = ratio
    print(f"    {signal:.4f} / {floor:.4f} = {ratio:.2f}")
    if ratio < 1.0:
        pr["verdict"] = "below the floor"
        print(f"    BELOW THE FLOOR. The sheet correction moves the internal\n"
              f"    relaxation less than this model's own error against DFT, "
              f"so this\n    pre-screen cannot say the DFT relaxation would "
              f"move phi^LM at all.")
    else:
        pr["verdict"] = "resolved"
        print(f"    above the floor by {ratio:.2f}x, so the sheet correction "
              f"does change the\n    internal relaxation by more than this "
              f"model's own error.")

    # The fractional prediction. Only the ratio of two probes is read, never
    # either probe on its own -- see the module docstring.
    f_old, f_new = old["probe_relaxed"], new["probe_relaxed"]
    frac = f_new / f_old - 1.0
    pr["probe_roll"] = (old["probe_roll"], new["probe_roll"])
    pr["probe_relaxed"] = (f_old, f_new)
    pr["predicted_fractional_change"] = float(frac)
    print(f"\n  PREDICTION, recorded before the DFT relaxation is run")
    print(f"    point-charge probe on the relaxed geometry: "
          f"{f_old:+.6e} -> {f_new:+.6e} e")
    print(f"    => phi^LM changes by {100 * frac:+.1f} % when the sheet is "
          f"corrected.")
    print(f"    NOT a value in nV.m. The probe is a geometric fingerprint; "
          f"only the\n    fractional change between these two nearly "
          f"identical structures is read,\n    because that is where the "
          f"model's systematic error cancels.")
    return pr


def write(out: dict, pred: dict, args) -> None:
    mat = out["material"]
    d = os.path.join(HERE, OUT.format(mat=mat))
    os.makedirs(d, exist_ok=True)
    for tag in out["sheets"]:
        sd = os.path.join(d, tag)
        os.makedirs(sd, exist_ok=True)
        for i, st in enumerate(out["sheets"][tag]["_structures"]):
            mlip.write_poscar(os.path.join(sd, f"CONTCAR_{i:02d}.vasp"), st)
    payload = {k: v for k, v in out.items() if k != "sheets"}
    payload["sheets"] = {t: {k: v for k, v in s.items()
                             if not k.startswith("_")}
                         for t, s in out["sheets"].items()}
    payload["prediction"] = pred
    payload["settings"] = dict(backend=args.backend, model=args.model,
                               device=args.device, fmax=args.fmax,
                               optimizer=args.optimizer, steps=args.steps,
                               threads=args.threads)
    payload["written"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(os.path.join(d, "prescreen.json"), "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    with open(os.path.join(d, "README.md"), "w") as fh:
        fh.write(readme(out, pred, args))
    print(f"\n  wrote {os.path.relpath(d, HERE)}/"
          f"{{README.md, prescreen.json, old/, new/}}")


def export_seeds(out: dict, args) -> str:
    """Write the new-sheet geometries where `--seed-relaxed-from-mlip` reads.

    The pre-screen's own `new/CONTCAR_NN.vasp` is a flat listing, convenient
    to diff. `seed_relaxed_from_mlip` reads `<NN>.vasp/CONTCAR` with a
    `mlip.json` beside it, which is `validate_mlip.py`'s layout. Rather than
    teach the seeder a second layout -- and have two code paths that can
    disagree about which file is authoritative -- this writes the one it
    already reads.

    Deliberately NOT done by default. Seeding replaces the rigid rolls in a
    run directory, so it is a step someone asks for.
    """
    mat = out["material"]
    d = os.path.join(HERE, mat, f"MLP_{args.backend}",
                     "nanotubes")
    os.makedirs(d, exist_ok=True)
    rows = out["sheets"]["current"]["tubes"]
    settings = dict(backend=args.backend, model=args.model,
                    device=args.device, fmax=args.fmax,
                    optimizer=args.optimizer, threads=args.threads)
    for i, st in enumerate(out["sheets"]["current"]["_structures"]):
        sd = os.path.join(d, f"{i:02d}.vasp")
        os.makedirs(sd, exist_ok=True)
        mlip.write_poscar(os.path.join(sd, "CONTCAR"), st)
        with open(os.path.join(sd, "mlip.json"), "w") as fh:
            json.dump(dict(settings=settings, tube=rows[i],
                           sheet=out["sheets"]["current"]["poscar"],
                           note="geometry only; no MLIP number enters a "
                                "result"),
                      fh, indent=2, sort_keys=True)
    with open(os.path.join(d, "README.md"), "w") as fh:
        fh.write(f"""# MACHINE-LEARNED POTENTIAL -- NOT DFT

Everything below this directory was relaxed with a machine-learned
interatomic potential, not with DFT. No flexoelectric coefficient comes out
of an MLIP.

These are the **{mat} tubes rolled from `{out['sheets']['new']['poscar']}`**
-- the relaxed primitive cell -- relaxed with `{args.backend}` /
`{args.model}` at fmax `{args.fmax}` eV/Ang, cell fixed.

`nanotubes/` beside this directory holds the **old sheet's** geometries and
must not be used to seed this set: `a` differs by 0.358 %, so the axial
period differs and the cell check in
`generate_ci_sets.py --seed-relaxed-from-mlip` would refuse them.

Written by `prescreen_relaxed_primcell.py --export-seeds`. The analysis that
produced them, and the calibration that says how far they are from DFT, is in
`{mat}/dft/nanotubes/mlip_prescreen/`.
""")
    return d


def readme(out: dict, pred: dict, args) -> str:
    mat = out["material"]
    old, new = out["sheets"]["superseded"], out["sheets"]["current"]
    cal = out["calibration"]["tubes"]
    lm, ci = A.PUBLISHED_SPLIT[mat][1], A.PUBLISHED_SPLIT[mat][0]
    share = 100 * lm / (lm + ci)
    rows = "\n".join(
        f"| ({a['chirality'][0]},{a['chirality'][1]}) | {a['radius_nm']:.4f} "
        f"| {a['rms_A']:.4f} | {b['rms_A']:.4f} | {b['rms_A'] - a['rms_A']:+.4f} |"
        for a, b in zip(old["tubes"], new["tubes"]))
    splitrows = "\n".join(
        f"| ({a['chirality'][0]},{a['chirality'][1]}) "
        f"| {a['breathing_mA']:.2f} | {b['breathing_mA']:.2f} "
        f"| {a['buckling_mA']:.3f} | {b['buckling_mA']:.3f} |"
        for a, b in zip(old["tubes"], new["tubes"]))
    calrows = "\n".join(
        f"| ({c['chirality'][0]},{c['chirality'][1]}) | {c['rms_A']:.4f} "
        f"| {c['max_A']:.4f} |" for c in cal) or "| — | — | — |"
    floor = ("none — no DFT relaxation on disk"
             if pred["floor_A"] is None else f"{pred['floor_A']:.4f} A")
    return f"""# MACHINE-LEARNED POTENTIAL -- NOT DFT

Everything in this directory was relaxed with a machine-learned interatomic
potential, not with DFT. No flexoelectric coefficient comes out of an MLIP.

# {mat} — does the sheet correction change the *internal* relaxation?

`{out['sheets']['new']['ci_set']}/` settled the clamped-ion half: both sheets
were wrong and the re-rolled set lands on the published GGA value. This is the
pre-screen for the other half, `phi^LM`, which for {mat} is **{share:.0f} % of
the published total** ({ci:+.4f} clamped, {lm:+.4f} lattice-mediated).

It exists to decide whether the DFT relaxation is worth its cost *before* that
cost is paid — measured from the existing `nanotubes/` runs, about 4 h for h-BN
and 26–60 h for MoS2.

## Settings

| setting | value |
|---|---|
| backend | `{args.backend}` |
| model | `{args.model}` |
| forces | {'direct (geometry only)' if args.backend == 'orb' and mlip.orb_is_direct_force(args.model) else 'conservative'} |
| fmax | `{args.fmax}` eV/Ang |
| optimizer | `{args.optimizer}` |
| device | `{args.device}` |

Cell fixed, ions free — the same condition `../INCAR` imposes with
`ISIF = 2`.

## Leg 1 — calibration: this model against DFT, on the sheet that has both

The old sheet's tubes were relaxed in DFT under `{mat}/dft/nanotubes/`. That
comparison is the only thing here that says how small a geometric difference
this model can be trusted to see.

| (n,m) | rms vs DFT (A) | max (A) |
|---|---|---|
{calrows}

**Floor: {floor}.** A sheet-to-sheet difference below this is not a
measurement.

## Leg 2 — signal: the same model on both sheets

`rms` is each tube's internal relaxation: how far the ions move from the rigid
roll, which is exactly the displacement `phi^LM` is generated by.

| (n,m) | R (nm) | old sheet (A) | new sheet (A) | change |
|---|---|---|---|---|
{rows}

Mean |change| **{pred['signal_A']:.4f} A**.

## Leg 2b — how much of that could polarize anything

`rms` is a norm, and a norm cannot separate these two. Only one of them can
carry a dipole.

| (n,m) | breathing old (mA) | breathing new | buckling old (mA) | buckling new |
|---|---|---|---|---|
{splitrows}

Mean |change|: breathing **{pred['breathing_change_mA']:.2f} mA**, buckling
**{pred['buckling_change_mA']:.3f} mA** ({pred['buckling_change_pct']:.1f} % of it).

A uniform radial dilation moves every sublattice outward together, so it
separates no charge and carries no dipole. It is what a tube rolled from a
*strained* sheet does, and the absolute relief grows with the circumference —
which is exactly the trend the old sheet shows and the new one does not.
**{100 * pred['breathing_change_mA'] / (pred['breathing_change_mA'] + pred['buckling_change_mA']):.1f} % of the
displacement in leg 2 is that**, and `phi^LM` cannot see it. The buckling is the
part that is not, and it is the part the prediction below is read from.

## Leg 3 — the verdict

**signal / floor = {pred.get('ratio', float('nan')):.2f}** — _{pred['verdict']}_.

## The prediction

Recorded here before the DFT relaxation is run.

    phi^LM changes by {100 * pred['predicted_fractional_change']:+.1f} % when the sheet is corrected

This is a **fraction, not a value in nV.m**. It comes from the rigid
point-charge probe ({old['probe_relaxed']:+.6e} -> {new['probe_relaxed']:+.6e} e
on the relaxed geometries), and a rigid Born tensor carried onto a bent tube is
a geometric fingerprint, not a term in the response — for h-BN it gives
+0.27 nV.m where the true total is -0.20, as `analyse_dft_sets.py` says where
it prints it. Only the *ratio* of the two probes is read, because the two
structures are nearly identical and the model's systematic error is common to
them.
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", default=[],
                    choices=("hBN", "MoS2"))
    ap.add_argument("--backend", default="orb")
    ap.add_argument("--model", default="orb_v3_conservative_inf_omat")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fmax", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--optimizer", default="lbfgs")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch threads; recorded in prescreen.json because "
                         "it is the one setting that changes the last digits "
                         "without changing the physics")
    ap.add_argument("--dry-run", action="store_true",
                    help="print and compute, write nothing")
    ap.add_argument("--export-seeds", action="store_true",
                    help="also write the new-sheet geometries to "
                         "MLP_<backend>/nanotubes/ in "
                         "the layout generate_ci_sets.py reads, so the DFT "
                         "relaxation can be seeded from them with its four "
                         "checks rather than by copying files")
    ap.add_argument("--reuse", action="store_true",
                    help="read the CONTCARs a previous run wrote instead of "
                         "relaxing again, and rebuild the report from them. "
                         "The relaxations are the cost here; the report is "
                         "not, and a fix to the report must not mean redoing "
                         "them.")
    args = ap.parse_args()

    # ---- the subject of this script is finished, and its inputs have left
    # The comparison needs BOTH sheets: the one each material shipped with
    # and the relaxed one that replaced it. The superseded sheets and the
    # tube sets rolled from them were moved to `example_old_cell_not_relaxed/`
    # once the re-roll settled the question, so the two legs that need them
    # cannot run from this repository any more. Say that, rather than load a
    # 1 GB model and fail twenty minutes later on a missing POSCAR.
    missing = [tag for tag, spec in SHEETS.items()
               if not os.path.exists(os.path.join(
                   HERE, spec["poscar"].format(mat="hBN")))]
    if missing:
        print(__doc__.strip().splitlines()[0])
        print(f"\n  The {', '.join(missing)} leg(s) need inputs this "
              f"repository no longer carries.\n"
              f"  h-BN and MoS2 were re-rolled from their relaxed primitive "
              f"cells and the sets\n  they replaced were moved to "
              f"`example_old_cell_not_relaxed/`. The prediction this\n"
              f"  script made -- that phi^LM would move -0.2 % and -0.3 % -- "
              f"was then tested by\n  the DFT relaxations themselves and "
              f"REFUTED: h-BN moved +2.6 %, against a\n  phi^LM good to "
              f"1.0 %. The geometric half of the argument survived; see\n"
              f"  `docs/validation.md` and `TODO.md`.\n\n"
              f"  What is still useful here is the breathing/buckling "
              f"decomposition and\n  `--export-seeds`; the latter is also "
              f"what `validate_mlip.py --kind nanotubes`\n  writes, which is "
              f"the supported route.")
        return 1

    preds = []
    for mat in (args.only or ["hBN", "MoS2"]):
        out = run(mat, args)
        pred = report(out)
        preds.append(pred)
        if not args.dry_run:
            write(out, pred, args)
            if args.export_seeds:
                d = export_seeds(out, args)
                print(f"  exported seeds to {os.path.relpath(d, HERE)}/"
                      f"<NN>.vasp/CONTCAR\n"
                      f"  now: python examples/generate_ci_sets.py --only "
                      f"{mat} --seed-relaxed-from-mlip "
                      f"{args.backend}")

    print("=" * 78)
    for p in preds:
        print(f"{p['material']:6} signal/floor "
              f"{p.get('ratio', float('nan')):5.2f}  "
              f"phi^LM predicted to move "
              f"{100 * p['predicted_fractional_change']:+.1f} %  "
              f"({p['verdict']})")


if __name__ == "__main__":
    sys.exit(main() or 0)
