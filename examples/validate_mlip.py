#!/usr/bin/env python3
"""Can a universal MLIP stand in for the DFT relaxation?

Relaxes the same inputs the DFT relaxed, from the same starting geometry, and
checks the answer against the DFT already on disk. Three tests, in order of
how hard they are to pass:

1. **Geometry.** How far the MLIP-relaxed structure sits from the DFT one,
   with the rigid translation removed. Sub-0.005 nm is good.
2. **Energetics.** The bending modulus from ``E`` against ``1/R^2``, and
   whether an imposed ripple survives. These are what an MLIP is built for.
3. **The geometry fingerprint.** The rigid point-charge probe
   (:class:`flexo2d.TubeFlexoResult`) evaluated on the MLIP geometry with the
   *same* Born charges, against the same probe on the DFT geometry. This is
   not a flexoelectric coefficient and must not be quoted as one -- see the
   class docstring -- but it is the hardest of these three tests and the one
   that discriminates. Internal relaxation moves it by 35-40% through
   displacements of order 0.01 nm, which is the size of a universal MLIP's
   own geometry error, so a model can pass tests 1 and 2 and fail this. On
   h-BN, ORB and MACE-MP-0 give the *identical* bending modulus error to
   three figures and then differ by 25 percentage points here.

    python examples/validate_mlip.py --backend orb --only hBN
    python examples/validate_mlip.py --backend mace --model medium

Reference values this is measured against, from ``analyse_dft_sets.py``:

    hBN          D = 0.924 +- 0.026 eV   probe(Born, tube) = -3.016e-02 e
    Phosphorene  D = 1.382 +- 0.017 eV   ripples collapse to 2% retained
    MoS2         D = 8.662 +- 0.097 eV   probe(Born, tube) = +2.129e-02 e
                 ripples collapse to 2% retained, as phosphorene's do

The MoS2 modulus excludes the (24,24) tube. That one DFT run was done with
``KPOINTS = 1 1 3`` while the other five used ``1 1 7`` on the same 0.318 nm
axial period, and it shows: including it takes the scatter in D from 1.1% to
6.4%, puts its strain energy 4.8 meV/atom under the 1/R^2 line, and throws its
density log moment 13% off the curve the other five define. Its relaxed
geometry is fine -- f3131 moves by 0.1% either way -- so only the energy and
the density are affected. Re-run it at ``1 1 7`` to use the whole series.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexo2d as fx
from flexo2d.lattice import cross2
from flexo2d import mlip

HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = 0
TUBE_PBC = (False, False, True)
SLAB_PBC = (True, True, False)

REFERENCE = {
    "hBN": dict(D=0.924, D_sd=0.026, f3131=-3.015865e-02, retention=1.01),
    "Phosphorene": dict(D=1.382, D_sd=0.017, f3131=None, retention=0.02),
    # D over the five tubes with a consistent axial k-mesh; see the module
    # docstring for why (24,24) is left out of it. f3131 and the retention
    # are over all six, which is safe: both are geometry, not energy.
    "MoS2": dict(D=8.662, D_sd=0.097, f3131=2.128831e-02, retention=0.02),
}

MATERIALS = {
    "hBN": dict(chiralities=[(10, 10), (11, 11), (13, 13), (14, 14),
                             (17, 17), (20, 20)],
                poscar="hBN/POSCAR", center="B", shell=["N"], cutoff=0.19,
                normal_species=None),
    "Phosphorene": dict(chiralities=[(0, 10), (0, 11), (0, 13), (0, 14),
                                     (0, 17), (0, 20)],
                        poscar="Phosphorene/POSCAR", center="P", shell=["P"],
                        cutoff=0.25, normal_species=None),
    "MoS2": dict(chiralities=[(12, 12), (13, 13), (15, 15), (17, 17),
                              (20, 20), (24, 24)],
                 poscar="MoS2/POSCAR", center="Mo", shell=["S"], cutoff=0.30,
                 normal_species="Mo"),
    # The two new TMDs. These have no DFT tube series yet -- the point of
    # running them here is to produce the *starting* geometries for it -- so
    # the geometry and energetics comparisons against DFT will be skipped and
    # only the relaxation itself happens. What validates the model on these
    # elements instead is `--sheet`, below, against the DFT sheet relaxations
    # in `dft/relax/`.
    "WSe2": dict(chiralities=[(n, n) for n in (12, 13, 15, 17, 20, 24)],
                 poscar="WSe2/POSCAR", center="W", shell=["Se"], cutoff=0.32,
                 normal_species="W"),
    "SnS2": dict(chiralities=[(n, n) for n in (10, 11, 13, 14, 17, 20)],
                 poscar="SnS2/POSCAR", center="Sn", shell=["S"], cutoff=0.32,
                 normal_species="Sn"),
}

#: The half-thickness `h` of each sheet, in nm, as DFT relaxed it. This is
#: the gate `--sheet` checks a backend against before its tube geometries are
#: used for anything.
#:
#: Why `h` and not the energy or the lattice constant: `h` is the single free
#: internal coordinate of a 1H or 1T monolayer, and the internal relaxation
#: of a *tube* is the same chalcogen shell moving. So a backend that gets `h`
#: right on the flat sheet is being tested on exactly the degree of freedom
#: it is about to be trusted with, at three atoms instead of 144. A backend
#: that gets it wrong will put the chalcogen shell at the wrong radius in
#: every tube, and the DFT relaxation would then have to undo that -- which
#: is worse than starting from the rigid roll, not better.
#:
#: MoS2 and the others are listed so the gate can be calibrated on a material
#: where the MLIP is already known to work before it is read on W, Se and Sn
#: -- elements no DFT in this repository has ever been compared against.
#: Each value is the `h` of that material's own `<mat>/POSCAR`, which is the
#: sheet the gate relaxes and every tube is rolled from. MoS2's was 0.15766
#: while its sheet predated its own relaxation; re-relaxing moved it to
#: 0.156204, a change of -1.46 mA. That is small, and it is exactly the
#: coordinate this gate measures -- so leaving the old number here would have
#: scored every backend against a structure nobody computes any more, and
#: scored it 0.9 % wrong in the one direction the gate is sensitive to.
DFT_SHEET_H_NM = {
    "MoS2": 0.156204,
    "WSe2": 0.168031,
    "SnS2": 0.147839,
    "Phosphorene": 0.10500,
    "hBN": 0.0,
}


class Tee:
    """Collect what is printed so it can be saved beside the structures.

    The comparison table is the reason anyone opens that directory; having it
    only in a terminal that has since scrolled away defeats the point.
    """

    def __init__(self):
        self.lines = []

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        self.lines.append(text)
        print(text, flush=True)

    def text(self):
        return "\n".join(self.lines)


def unwrap_like(st, ref):
    """Nearest periodic image of each atom to `ref`, along periodic axes."""
    inv = np.linalg.inv(st.cell)
    d = (st.positions - ref.positions) @ inv
    shift = np.where(np.asarray(st.pbc)[None, :], np.round(d), 0.0)
    return fx.Structure(species=st.species,
                        positions=st.positions - shift @ st.cell,
                        cell=st.cell, pbc=st.pbc, label=st.label)


def deviation(a, b):
    """(max, rms) |dr| in nm between two structures, rigid shift removed."""
    d = np.asarray(b.positions) - np.asarray(a.positions)
    d = d - d.mean(axis=0)
    n = np.linalg.norm(d, axis=1)
    return float(n.max()), float(np.sqrt((n ** 2).mean()))


def load_set(base, kind, n, pbc):
    """``(inputs, dft_relaxed, dft_energies)``, or None if the inputs are
    missing.

    The two halves are separate questions. Missing *inputs* means there is
    nothing to relax and the set is skipped. Missing *DFT output* means there
    is nothing to compare against -- which is the normal state of a material
    whose tubes have not been run, and is precisely when an MLIP relaxation
    is most useful, because its whole purpose then is to produce the starting
    geometries for that DFT. Conflating the two made this function return
    None for WSe2 and SnS2, so the one thing they were being run for silently
    did not happen.

    So `dft` and `energies` come back as None when no run directory holds a
    CONTCAR, and every comparison downstream is guarded on that rather than
    on the set existing.
    """
    ins, outs, es = [], [], []
    for i in range(n):
        run = os.path.join(base, kind, f"{i:02d}.vasp")
        p_in = os.path.join(base, kind, f"POSCAR_{i:02d}.vasp")
        if not os.path.exists(p_in):
            return None
        a = fx.read_poscar(p_in, pbc=pbc)
        a.label = f"{kind[:4]} {i:02d}"
        ins.append(a)
        contcar = os.path.join(run, "CONTCAR")
        # A run that was killed mid-relaxation leaves a CONTCAR of zero
        # bytes -- VASP creates the file before it has anything to write.
        # That is an ordinary state for a queued series (WSe2's tube 05 is
        # in it), not a corrupt tree, and `os.path.exists` says yes to it.
        # Treating it as absent puts it on the "no CONTCAR" branch, which
        # the partial-series guard below already handles correctly.
        if not os.path.exists(contcar) or os.path.getsize(contcar) == 0:
            continue
        # CONTCARs ship with the repository and OUTCARs do not, so a fresh
        # clone has geometries without energies. That is no reference either.
        if not os.path.exists(os.path.join(run, "OUTCAR")):
            continue
        b = fx.read_poscar(contcar, pbc=pbc)
        e = None
        with open(os.path.join(run, "OUTCAR"), errors="ignore") as fh:
            for line in fh:
                if "energy(sigma->0)" in line:
                    e = float(line.split()[-1])
        outs.append(unwrap_like(b, a))
        es.append(e)
    if not ins:
        return None
    # All or nothing on the reference: a partial one would make the
    # comparison table silently about a different set of tubes than the
    # relaxation it sits under.
    if len(outs) != len(ins):
        if outs:
            print(f"  {len(outs)} of {len(ins)} {kind} DFT runs have a "
                  f"CONTCAR and an OUTCAR; comparing against a partial series would be "
                  f"misleading, so no comparison is made")
        return ins, None, None
    return ins, outs, es


def flat_reference(structures, energies):
    """Energy per atom of the flat sheet, from the amplitude-zero member.

    A bending modulus is a strain energy *relative to flat*, so it needs a
    flat run in the same supercell -- and amplitude zero of the ripple series
    is exactly that, which is why it is taken from there. The dependency is
    on **a flat run**, not on a ripple series: any flat cell with the same
    atoms and the same vacuum would do, and if the ripple sets were ever
    dropped this is the one thing that would have to be replaced.

    Naming it says so. Reading `rip[0].energy / rip[0].n_atoms` inline at the
    call site made the modulus look like a ripple measurement, which it is
    not.
    """
    import numpy as _np
    st, e = structures[0], energies[0]
    span = float(_np.ptp(_np.asarray(st.positions)[:, 2]))
    return e / st.n_atoms, span


def bending_modulus(cells, energies, structures, e_flat, area_per_atom):
    Ds = []
    for c, E, st in zip(cells, energies, structures):
        es = E / st.n_atoms - e_flat
        Ds.append(2 * es * c.radius ** 2 / area_per_atom)
    return float(np.mean(Ds)), float(np.std(Ds))


def amplitudes(structures):
    a = np.array([0.5 * float(np.ptp(s.positions[:, 2])) for s in structures])
    return a - a[0]


def sheet_gate(name, cfg, calc, args):
    """Relax the flat primitive cell and check `h` against DFT.

    Three atoms, one free coordinate, seconds of compute -- and it is the
    only test in this file that works on a material with no DFT tube series,
    which is precisely the situation the two new TMDs are in. The cell is
    held fixed at the DFT-relaxed one, so this asks a single question: given
    the right lattice constant, does the model put the chalcogen shell at the
    right height?

    It is a gate and not a result. Passing it does not make the tube
    geometries right; failing it makes them wrong, cheaply, before 12 DFT
    relaxations are queued on them.
    """
    want = DFT_SHEET_H_NM.get(name)
    sheet = fx.prepare_sheet(fx.read_poscar(os.path.join(HERE, cfg["poscar"]),
                                            pbc=SLAB_PBC))
    res = mlip.relax(sheet, calc, fmax=args.fmax, steps=args.steps,
                     optimizer=args.optimizer)
    st = res.structure
    got = 0.5 * float(np.ptp(st.positions[:, 2]))
    line = (f"  {name:12s} h = {got * 10:.4f} A after {res.steps} steps "
            f"(fmax {res.fmax:.4f} eV/Ang)")
    if want is None:
        print(line + "   no DFT value recorded")
        return None
    if want == 0.0:
        print(line + f"   DFT 0.0000 A (flat); |dh| = {got * 10:.4f} A")
        return abs(got)
    d = got / want - 1
    print(line + f"   DFT {want * 10:.4f} A   {d:+.2%}"
                 f"   {'PASS' if abs(d) < 0.02 else 'FAIL'}")
    return d


def analyse(name, cfg, calc, args):
    base = os.path.join(HERE, name, "dft")
    print("=" * 78)
    print(f"{name}  --  {args.backend}:{args.model or 'default'}")
    print("=" * 78)
    ref = REFERENCE.get(name, {})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sheet = fx.prepare_sheet(fx.read_poscar(os.path.join(HERE,
                                                             cfg["poscar"])))
    cells = [fx.chiral_cell(sheet.cell[0], sheet.cell[1], n, m)
             for n, m in cfg["chiralities"]][:args.max]

    results = {}
    root = (None if args.no_write else
            (args.outdir or mlip.run_directory(os.path.join(HERE, name),
                                               args.backend, args.model)))
    if root:
        mlip.write_banner(
            root,
            dict(material=name, backend=args.backend,
                 model=args.model or "default", fmax=args.fmax,
                 optimizer=args.optimizer, device=args.device),
            note="`nanotubes/` and `ripples/` mirror the matching `dft/`\n"
                 "directories, so the same readers work on both. Each set\n"
                 "carries its own README with the comparison table as it was\n"
                 "printed, and each `<nn>.vasp/mlip.json` records that\n"
                 "structure's deviation from the DFT geometry.\n\n"
                 "No flexoelectric coefficient comes out of an MLIP. These\n"
                 "are geometries for a charge model to be applied to.")
    for kind, pbc in (("nanotubes", TUBE_PBC), ("ripples", SLAB_PBC)):
        if args.kind and kind != args.kind:
            continue
        pack = load_set(base, kind, args.max, pbc)
        if pack is None:
            print(f"\nno DFT output under {kind}, skipping")
            continue
        ins, dft, e_dft = pack
        say = Tee()
        if dft is None:
            say(f"\n  no DFT {kind} output to compare against -- relaxing "
                f"to produce the\n  starting geometries for it, which is "
                f"what this run is for")
        outdir = None if root is None else os.path.join(root, kind)
        say(f"\n{kind}: relaxing {len(ins)} structures with "
            f"fmax = {args.fmax} eV/Ang")
        t0 = time.time()
        rel = []
        for i, st_in in enumerate(ins):
            log = (os.path.join(outdir, f"{i:02d}.vasp", "relax.log")
                   if outdir else None)
            r = mlip.relax(st_in, calc, fmax=args.fmax, steps=args.steps,
                           optimizer=args.optimizer, logfile=log)
            rel.append(r)
            say(f"  {st_in.label:>18}  {r.report()}")
        say(f"  ({time.time() - t0:.0f}s total)")

        if dft is None:
            # Against the rigid roll instead of against DFT. Not a validation
            # -- it is the number that says how much of the DFT relaxation
            # this has already done, and the one the seeding bound in
            # generate_ci_sets.py is checked against.
            say(f"\n  {'run':>10} {'max |dr| nm':>12} {'rms |dr| nm':>12} "
                f"{'E_mlip eV':>13}   (dr is from the RIGID ROLL)")
            for st_in, r in zip(ins, rel):
                mx, rms = deviation(st_in, unwrap_like(r.structure, st_in))
                say(f"  {st_in.label:>10} {mx:12.5f} {rms:12.5f} "
                    f"{r.energy:13.4f}")
        else:
            say(f"\n  {'run':>10} {'max |dr| nm':>12} {'rms |dr| nm':>12} "
                f"{'E_mlip eV':>13} {'E_dft eV':>13}")
            for st_in, r, d, e in zip(ins, rel, dft, e_dft):
                mx, rms = deviation(d, unwrap_like(r.structure, st_in))
                say(f"  {st_in.label:>10} {mx:12.5f} {rms:12.5f} "
                    f"{r.energy:13.4f} {e:13.4f}")
        results[kind] = (ins, dft, e_dft, rel)

        if outdir:
            meta = dict(backend=args.backend, model=args.model or "default",
                        fmax=args.fmax, optimizer=args.optimizer,
                        steps=args.steps, device=args.device,
                        threads=THREADS, cell="fixed (matches ISIF = 2)",
                        reference=os.path.relpath(
                            os.path.join(base, kind), HERE))
            mlip.write_series(outdir, ins, rel, meta=meta, references=dft,
                              reference_energies=e_dft, table=say.text())
            say(f"\n  wrote {len(ins)} structures to "
                f"{os.path.relpath(outdir, HERE)}/")

    # ------------------------------------------------- 2. energetics
    if ("nanotubes" in results and "ripples" in results
            and results["nanotubes"][1] is not None
            and results["ripples"][1] is not None):
        apa = abs(cross2(sheet.cell[0, :2],
                         sheet.cell[1, :2])) / sheet.n_atoms
        rip_in, rip_dft, rip_e, rip_ml = results["ripples"]
        tub_in, tub_dft, tub_e, tub_ml = results["nanotubes"]
        # The flat reference is amplitude zero of the ripple series -- see
        # `flat_reference`, which is where that dependency is written down.
        e0_ml, _ = flat_reference([r.structure for r in rip_ml],
                                  [r.energy for r in rip_ml])
        e0_df, _ = flat_reference(rip_dft, rip_e)
        d_ml = bending_modulus(cells, [r.energy for r in tub_ml],
                               [r.structure for r in tub_ml], e0_ml, apa)
        d_df = bending_modulus(cells, tub_e, tub_dft, e0_df, apa)
        print(f"\n  bending modulus   MLIP {d_ml[0]:.3f} +- {d_ml[1]:.3f} eV"
              f"   DFT {d_df[0]:.3f} +- {d_df[1]:.3f} eV"
              f"   ({100 * (d_ml[0] / d_df[0] - 1):+.1f}%)")

        a_in = amplitudes(rip_in)
        a_ml = amplitudes([r.structure for r in rip_ml])
        a_df = amplitudes(rip_dft)
        live = a_in > 1e-6
        k_ml = float(np.min((a_ml / np.where(live, a_in, 1))[live]))
        k_df = float(np.min((a_df / np.where(live, a_in, 1))[live]))
        print(f"  ripple retention  MLIP {100 * k_ml:5.1f}%"
              f"          DFT {100 * k_df:5.1f}%"
              + ("   <-- MUST agree on this" if k_df < 0.8 else ""))

    # ------------------------------- 3. the geometry fingerprint
    if "nanotubes" not in results:
        return
    if results["nanotubes"][1] is None:
        print("\n  no DFT tube geometries yet, so no fingerprint comparison. "
              "Seed the DFT\n  relaxation from these with:\n\n"
              f"    python examples/generate_ci_sets.py --only {name} "
              f"--seed-relaxed-from-mlip {args.backend}\n")
        return
    bec = next((os.path.join(d, "OUTCAR")
                for d in (os.path.join(base, "BEC"),
                          os.path.join(HERE, name, "BEC"))
                if os.path.exists(os.path.join(d, "OUTCAR"))), None)
    if bec is None:
        print("\n  no LEPSILON run, so no Born charges and no f3131 test")
        return
    flat = fx.read_poscar(os.path.join(os.path.dirname(bec), "POSCAR"))
    try:
        z = fx.born_charges_by_species(bec, flat.species)
        born = fx.BornCharges(z, normal_species=cfg["normal_species"])
    except ValueError as exc:
        print(f"\n  Born charges not reducible to one tensor per element, so "
              f"no f3131 test:\n    {str(exc).splitlines()[0]}")
        return

    scheme = fx.NeighbourShell(cfg["center"], cfg["shell"], cutoff=cfg["cutoff"])
    tub_in, tub_dft, _, tub_ml = results["nanotubes"]
    out = {}
    for tag, geo in (("DFT geometry", tub_dft),
                     ("MLIP geometry", [r.structure for r in tub_ml])):
        res = fx.tube_flexo(fx.TubeSeries(tubes=geo, cells=cells, sheet=sheet),
                            born, scheme)
        out[tag] = res
        print(f"\n  probe from {tag:14s} {res.f_modes_convention:+.6e} e")
    a, b = out["DFT geometry"], out["MLIP geometry"]
    print(f"  MLIP/DFT = {b.f_modes_convention / a.f_modes_convention:+.3f}"
          f"   ({100 * (b.f_modes_convention / a.f_modes_convention - 1):+.1f}%)")
    if ref.get("f3131"):
        print(f"  (reference DFT value on record: {ref['f3131']:+.6e} e)")
    print("\n  P_r per tube, e/nm:")
    print(f"  {'(n,m)':>9} {'DFT':>13} {'MLIP':>13} {'diff':>9}")
    for c, p1, p2 in zip(cells, a.polarizations, b.polarizations):
        print(f"  {f'({c.n},{c.m})':>9} {p1:13.5e} {p2:13.5e} "
              f"{100 * (p2 / p1 - 1):8.1f}%")


#: Whether each model's forces are the gradient of its energy, measured.
#:
#: By central difference on a four-atom h-BN bilayer,
#: at two geometries: the relaxed one, and the same cell with every atom
#: displaced ~0.1 A so the gradients are large compared with any numerical
#: floor. All numbers in eV/Ang. `mlip.conservativity()` is what produced
#: them and is what should produce them for a new model, rather than the
#: name being read.
#:
#: The entry that matters is `orb_d3_v2` at its own relaxed geometry: its
#: force head says 0.011 where the gradient of its own energy is 0.241. The
#: two heads agree about the shape of the surface (6 % out where the
#: gradient is 9 eV/Ang) and disagree about where the minimum is, which is
#: the only regime a relaxation and an energy fit live in.
MEASURED_CONSERVATIVITY = {
    ("orb", "orb_v3_conservative_inf_omat"): {
        "relaxed": (0.008, 0.084), "displaced": (0.009, 8.604)},
    ("orb", "orb_d3_v2"): {
        "relaxed": (0.241, 0.241), "displaced": (0.536, 8.990)},
}

#: Call a model direct-force when its mismatch clears *both* a fraction of
#: the local gradient and an absolute floor. The floor is what stops a
#: symmetric minimum -- where the in-plane gradient vanishes by symmetry and
#: a finite difference measures only arithmetic noise -- from being read as
#: a defect.
CONSERVATIVITY_FLOOR_EV_PER_A = 0.02
CONSERVATIVITY_FRACTION = 0.05


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="orb", choices=("orb", "mace", "uma"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--only", action="append", default=[],
                    choices=sorted(MATERIALS))
    ap.add_argument("--kind", default=None,
                    choices=("nanotubes", "ripples"))
    ap.add_argument("--max", type=int, default=6,
                    help="how many structures per set")
    ap.add_argument("--fmax", type=float, default=0.005,
                    help="eV/Ang; the DFT used EDIFFG = -0.005")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--optimizer", default="lbfgs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--outdir", default=None,
                    help="where to write inputs and relaxed structures; "
                         "default examples/<Material>/MLP_<backend>[_<model>]")
    ap.add_argument("--no-write", action="store_true",
                    help="compare only, write nothing")
    ap.add_argument("--sheet", action="store_true",
                    help="run only the flat-sheet `h` gate: three atoms per "
                         "material, no DFT tube series needed, and the only "
                         "check available on a material whose tubes have not "
                         "been run. Do this before trusting a backend on a "
                         "new element.")
    args = ap.parse_args()

    global THREADS
    n = THREADS = mlip.set_threads(args.threads)
    kw = {"device": args.device}
    if args.model:
        kw["model"] = args.model
    label = mlip.model_label(args.backend, args.model)
    t = time.time()
    calc = mlip.calculator(args.backend, **kw)
    print(f"{args.backend} {label} loaded in {time.time() - t:.1f}s on "
          f"{n} threads\n")
    if args.sheet:
        print("flat-sheet half-thickness against DFT "
              "(the gate, not a result):\n")
        bad = []
        for name in (args.only or sorted(MATERIALS)):
            d = sheet_gate(name, MATERIALS[name], calc, args)
            if d is not None and abs(d) >= 0.02:
                bad.append(name)
        print()
        if bad:
            print(f"FAILED on {', '.join(bad)}: the model misplaces the "
                  f"chalcogen shell by more than 2 % on the flat sheet, so "
                  f"its\ntube geometries would start the DFT relaxation "
                  f"further from the minimum than the\nrigid roll does. Do "
                  f"not seed `dft/nanotubes/` from them.")
            sys.exit(1)
        print("every material inside 2 %: the backend has the right "
              "chemistry for the one\ninternal coordinate the tube "
              "relaxation moves.")
        return

    for name in (args.only or sorted(MATERIALS)):
        if not os.path.isdir(os.path.join(HERE, name, "dft")):
            continue
        analyse(name, MATERIALS[name], calc, args)
        print()


if __name__ == "__main__":
    main()
