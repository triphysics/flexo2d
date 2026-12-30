"""Relaxation with a universal machine-learned interatomic potential.

A universal MLIP predicts energy, forces and stress, and nothing else. There
are no electrons in one, so **no flexoelectric coefficient comes out of this
module**. What it buys is geometry, cheaply: the relaxed structures that the
charge model is then applied to, at radii and wavelengths that would be
unaffordable in DFT.

That split matters because the two halves have very different error budgets:

* The *energetics* -- bending modulus, whether an imposed ripple survives --
  are robust. A model that gets `D` to a few percent is usable.
* The *coefficient* is not. Internal relaxation moves ``f3131`` by about 40%
  (:mod:`flexo2d.examples.analyse_dft_sets`), and it does so through buckling
  displacements of order 0.01 nm -- the same size as a universal MLIP's own
  geometry error. A model can reproduce the structure beautifully and still
  get the coefficient badly wrong, because the signal lives entirely in the
  residual.

So nothing here is trusted until it has reproduced the DFT set it was meant
to replace. ``examples/validate_mlip.py`` does exactly that, against numbers
already on disk.

Two numerical choices are deliberate and should not be casually changed:

precision, measured rather than assumed
    The worry is real -- the optimiser must resolve 0.01 nm displacements --
    but on these cells it does not bite. Measured on the (10,10) h-BN tube,
    single against double precision differs by 1e-5 eV/Ang (ORB) and 4e-5
    eV/Ang (MACE), a hundred times below the 0.005 eV/Ang convergence
    target. Each backend therefore keeps its own author's recommendation --
    float64 for MACE, which says so in as many words, float32-high for ORB,
    which does not -- and :func:`precision_check` is here to re-make that
    measurement on a new system rather than inherit this one.
``dispersion=False``
    The reference DFT (see any tube ``INCAR``) is plain PBE with no ``IVDW``.
    Switching a D3 correction on here would compare two different physical
    models and call the difference an MLIP error.

The cell is held fixed, which is what ``ISIF = 2`` in those INCARs did.
"""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass

import numpy as np

from .io import write_poscar
from .structure import Structure

__all__ = ["RelaxResult", "to_ase", "from_ase", "relax", "relax_series",
           "single_point", "precision_check", "set_threads", "calculator",
           "mace_calculator", "orb_calculator", "uma_calculator",
           "model_label", "split_label", "with_dispersion",
           "d3_calculator", "model_has_dispersion", "INTERNAL_DISPERSION",
           "DISPERSION_SUFFIX",
           "write_relaxation", "write_series", "run_directory"]

# Positions in this package are in nm; ASE, and every potential behind it,
# works in Angstrom. Every crossing of that boundary goes through these two
# functions and nowhere else.
NM_TO_ANG = 10.0


@dataclass
class RelaxResult:
    """What one relaxation produced, and how far it moved to get there."""

    structure: Structure            # relaxed geometry, nm
    energy: float                   # eV, total for the cell
    fmax: float                     # eV/Ang, largest force left
    steps: int
    converged: bool
    max_displacement: float         # nm, against the input
    rms_displacement: float         # nm
    drift: np.ndarray               # nm, centre-of-mass shift
    energy_per_atom: float = 0.0    # eV

    def report(self) -> str:
        ok = "converged" if self.converged else "DID NOT CONVERGE"
        return (f"{ok} in {self.steps} steps, fmax {self.fmax:.4f} eV/Ang, "
                f"E = {self.energy:.6f} eV ({self.energy_per_atom:.6f}/atom), "
                f"moved max {self.max_displacement:.5f} nm, rms "
                f"{self.rms_displacement:.5f} nm, drift "
                f"{np.linalg.norm(self.drift):.5f} nm")


def set_threads(n: int | None = None) -> int:
    """Give torch every core.

    ``nproc`` reports 1 inside some containers while the affinity mask holds
    all of them, and torch believes ``nproc``. On this machine that alone is
    a factor of several in every force call, so it is worth setting rather
    than inheriting.
    """
    import os

    import torch

    if n is None:
        try:
            n = len(os.sched_getaffinity(0))
        except AttributeError:
            n = os.cpu_count() or 1
    torch.set_num_threads(int(n))
    return int(n)


def precision_check(structure: Structure, backend: str = "orb", **kw):
    """Same structure, single and double precision: how far apart are they?

    Returns ``(dE in eV, dF_max in eV/Ang)``. Compare the second against the
    `fmax` you intend to converge to; if it is not well below, the optimiser
    is chasing arithmetic noise and the run needs double precision.
    """
    out = {}
    for prec in ("float32-high", "float64"):
        key = {"orb": "precision", "mace": "default_dtype"}.get(backend)
        arg = prec if backend == "orb" else prec.split("-")[0]
        out[prec] = single_point(structure, calculator(backend, **{key: arg},
                                                       **kw))
    (e1, f1), (e2, f2) = out["float32-high"], out["float64"]
    return abs(e1 - e2), float(np.abs(f1 - f2).max())


def to_ase(structure: Structure, *, periodic: bool = True):
    """`Structure` (nm) -> ``ase.Atoms`` (Angstrom).

    `periodic` defaults to True in all three directions because that is what
    VASP did. A tube carries ``pbc=(False, False, True)`` in this package so
    that minimum-image analysis does not wrap it around the vacuum, but the
    DFT it is being compared against was fully periodic with vacuum padding,
    and so must the MLIP be.
    """
    from ase import Atoms

    pbc = (True, True, True) if periodic else tuple(structure.pbc)
    return Atoms(symbols=list(structure.species),
                 positions=np.asarray(structure.positions) * NM_TO_ANG,
                 cell=np.asarray(structure.cell) * NM_TO_ANG,
                 pbc=pbc)


def from_ase(atoms, *, pbc=None, label: str = "") -> Structure:
    """``ase.Atoms`` (Angstrom) -> `Structure` (nm)."""
    return Structure(
        species=list(atoms.get_chemical_symbols()),
        positions=np.asarray(atoms.get_positions()) / NM_TO_ANG,
        cell=np.asarray(atoms.get_cell()) / NM_TO_ANG,
        pbc=tuple(pbc) if pbc is not None else tuple(bool(p) for p in atoms.pbc),
        label=label,
    )


def _optimizer(name: str):
    from ase.optimize import BFGS, FIRE, LBFGS

    try:
        return {"lbfgs": LBFGS, "bfgs": BFGS, "fire": FIRE}[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown optimizer {name!r}; use 'lbfgs', 'bfgs' or 'fire'"
        ) from None


def relax(structure: Structure, calc, *, fmax: float = 0.005,
          steps: int = 500, optimizer: str = "lbfgs",
          logfile: str | None = None,
          trajectory: str | None = None) -> RelaxResult:
    """Relax the ions of `structure` at fixed cell with an ASE calculator.

    `fmax` is in eV/Angstrom and defaults to the reference DFT's
    ``EDIFFG = -0.005``. That is tight for an MLIP, and deliberately so: with
    in-plane force constants of order 10-20 eV/Ang^2, a residual force of
    0.05 eV/Ang leaves a 0.005 Ang error, which is already a few percent of
    the buckling the coefficient is made of.
    """
    atoms = to_ase(structure)
    atoms.calc = calc
    before = np.asarray(structure.positions, dtype=float)

    if logfile:
        os.makedirs(os.path.dirname(os.path.abspath(logfile)), exist_ok=True)
    opt = _optimizer(optimizer)(atoms, logfile=logfile, trajectory=trajectory)
    opt.run(fmax=fmax, steps=steps)

    out = from_ase(atoms, pbc=structure.pbc, label=structure.label)
    after = np.asarray(out.positions, dtype=float)
    d = after - before
    com = d.mean(axis=0)
    # Report displacement with the rigid translation taken out: an MLIP is
    # free to slide the whole cell, and that is not a geometry error.
    d_rel = d - com
    forces = atoms.get_forces()
    energy = float(atoms.get_potential_energy())
    return RelaxResult(
        structure=out,
        energy=energy,
        energy_per_atom=energy / len(atoms),
        fmax=float(np.sqrt((forces ** 2).sum(axis=1)).max()),
        steps=int(opt.get_number_of_steps()),
        converged=bool(np.sqrt((forces ** 2).sum(axis=1)).max() <= fmax),
        max_displacement=float(np.linalg.norm(d_rel, axis=1).max()),
        rms_displacement=float(np.sqrt((d_rel ** 2).sum(axis=1).mean())),
        drift=com,
    )


def relax_series(structures, calc, *, progress: bool = True, **kw):
    """`relax` over a list, printing a line per structure."""
    out = []
    for i, st in enumerate(structures):
        r = relax(st, calc, **kw)
        out.append(r)
        if progress:
            tag = st.label or f"{i:02d}"
            print(f"  {tag:>18}  {r.report()}", flush=True)
    return out


def single_point(structure: Structure, calc) -> tuple[float, np.ndarray]:
    """``(energy in eV, forces in eV/Angstrom)`` with no relaxation."""
    atoms = to_ase(structure)
    atoms.calc = calc
    return float(atoms.get_potential_energy()), np.asarray(atoms.get_forces())


# ----------------------------------------------------------------- output
# These directories look exactly like VASP runs -- POSCAR in, CONTCAR out --
# which is the point (the same readers work on them) and also the hazard. A
# relaxed CONTCAR from a machine-learned potential sitting in a tree of DFT
# output is a mistake waiting to be made months later, so the provenance is
# written into the directory name, a README, every POSCAR comment line and a
# JSON record beside each structure. None of that is decoration.

_BANNER = "MACHINE-LEARNED POTENTIAL -- NOT DFT"


def run_directory(material_dir: str, backend: str,
                  model: str | None = None) -> str:
    """``<material_dir>/MLP_<backend>`` -- plus the model when it is not the
    backend's default, because two models of one backend can disagree by more
    than the backend choice does and must not overwrite each other."""
    name = f"MLP_{backend}"
    if model:
        name += "_" + str(model).replace("/", "-").replace(" ", "")
    return os.path.join(material_dir, name)


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _written_order(structure: Structure, path: str):
    """Species order as it landed on disk, and the permutation that got there.

    `write_poscar` groups atoms by species because VASP requires it, while
    :func:`flexo2d.tube.roll` builds tubes interleaved (B N B N ...). So the
    file order and the in-memory order legitimately differ. What must *not*
    differ is the POSCAR and the CONTCAR written side by side: everything
    downstream, `analyse_dft_sets.py` included, pairs them index for index.
    """
    from .io import read_poscar

    back = read_poscar(path, pbc=structure.pbc)
    order: list[str] = []
    for sp in structure.species:
        if sp not in order:
            order.append(str(sp))
    perm = [int(i) for sp in order for i in structure.indices_of(sp)]
    return list(back.species), perm


def write_banner(directory: str, meta: dict | None = None,
                 note: str = "") -> str:
    """Drop a README at the top of an MLP tree.

    `write_series` writes one per set; this is for the directory above them,
    which otherwise contains nothing but folders of VASP-shaped files and no
    statement of what produced them.
    """
    os.makedirs(directory, exist_ok=True)
    m = meta or {}
    lines = [f"# {_BANNER}", "",
             "Everything below this directory was relaxed with a",
             "machine-learned interatomic potential, not with DFT.", ""]
    if m:
        lines += ["| setting | value |", "|---|---|"]
        lines += [f"| {k} | `{v}` |" for k, v in m.items()]
        lines.append("")
    if note:
        lines += [note, ""]
    path = os.path.join(directory, "README.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def write_relaxation(directory: str, index: int, structure_in: Structure,
                     result: RelaxResult, *, meta: dict | None = None,
                     reference: Structure | None = None,
                     reference_energy: float | None = None) -> str:
    """Write one relaxation into a VASP-shaped run directory.

    Produces, under ``<directory>``::

        POSCAR_<nn>.vasp      what went in
        <nn>.vasp/POSCAR      the same, beside its result
        <nn>.vasp/CONTCAR     what came out
        <nn>.vasp/mlip.json   settings, energy, convergence, comparison

    `reference` is the DFT-relaxed structure, if there is one, so the
    comparison is recorded next to the thing it judges rather than only in a
    terminal that has since scrolled away.
    """
    os.makedirs(directory, exist_ok=True)
    run = os.path.join(directory, f"{index:02d}.vasp")
    os.makedirs(run, exist_ok=True)
    m = meta or {}
    tag = m.get("backend", "mlip")
    if m.get("model") and m["model"] != "default":
        tag += "/" + str(m["model"])

    top = os.path.join(directory, f"POSCAR_{index:02d}.vasp")
    write_poscar(top, structure_in,
                 comment=f"{structure_in.label or index} | input | {_BANNER}")
    write_poscar(os.path.join(run, "POSCAR"), structure_in,
                 comment=f"{structure_in.label or index} | input | {_BANNER}")
    out = os.path.join(run, "CONTCAR")
    write_poscar(out, result.structure,
                 comment=f"{structure_in.label or index} | relaxed by {tag} "
                         f"| {_BANNER}")

    in_order, perm = _written_order(structure_in,
                                    os.path.join(run, "POSCAR"))
    out_order, _ = _written_order(result.structure, out)
    if in_order != out_order:
        raise ValueError(
            f"{run}: the POSCAR and CONTCAR written here disagree on atom "
            "order, so nothing downstream can pair them index for index."
        )
    reordered = perm != list(range(len(perm)))

    record = {
        "banner": _BANNER,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "index": index,
        "label": structure_in.label,
        "n_atoms": int(structure_in.n_atoms),
        "settings": _jsonable(meta or {}),
        "energy_eV": result.energy,
        "energy_per_atom_eV": result.energy_per_atom,
        "fmax_eV_per_Ang": result.fmax,
        "steps": result.steps,
        "converged": result.converged,
        "max_displacement_nm": result.max_displacement,
        "rms_displacement_nm": result.rms_displacement,
        "drift_nm": _jsonable(result.drift),
        # VASP groups atoms by species; roll() builds them interleaved. The
        # permutation is recorded so an in-memory charge array can be mapped
        # onto these files rather than guessed at.
        "atom_order": {
            "regrouped_by_species": reordered,
            "file_index_to_memory_index": perm if reordered else None,
        },
    }
    if reference is not None:
        d = np.asarray(result.structure.positions) - np.asarray(
            reference.positions)
        d = d - d.mean(axis=0)
        n = np.linalg.norm(d, axis=1)
        record["vs_reference"] = {
            "max_dr_nm": float(n.max()),
            "rms_dr_nm": float(np.sqrt((n ** 2).mean())),
            "reference_energy_eV": reference_energy,
            "note": "rigid translation removed; energies are not comparable "
                    "between methods, only differences within one method",
        }
    with open(os.path.join(run, "mlip.json"), "w") as fh:
        json.dump(record, fh, indent=2)
    return run


def write_series(directory: str, structures_in, results, *,
                 meta: dict | None = None, references=None,
                 reference_energies=None, table: str | None = None) -> str:
    """`write_relaxation` over a series, plus a README and a summary.

    `table` is the comparison text already printed to the terminal; it is
    saved verbatim so the directory answers "how did this compare?" without
    anybody re-running anything.
    """
    os.makedirs(directory, exist_ok=True)
    refs = references or [None] * len(results)
    re_ = reference_energies or [None] * len(results)
    for i, (st, r, ref, e) in enumerate(zip(structures_in, results, refs, re_)):
        write_relaxation(directory, i, st, r, meta=meta, reference=ref,
                         reference_energy=e)

    m = meta or {}
    summary = {
        "banner": _BANNER,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": _jsonable(meta or {}),
        "structures": [
            {"index": i, "label": st.label, "energy_eV": r.energy,
             "converged": r.converged, "steps": r.steps,
             "fmax_eV_per_Ang": r.fmax}
            for i, (st, r) in enumerate(zip(structures_in, results))],
    }
    with open(os.path.join(directory, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    readme = [
        f"# {_BANNER}",
        "",
        "Geometries in this directory were relaxed with a machine-learned",
        "interatomic potential, **not** with DFT. They are laid out like a",
        "VASP run so the same readers work on them. Do not mix them into a",
        "`dft/` tree and do not quote an energy here as a DFT energy: the",
        "absolute values are on a different scale entirely, and only",
        "differences within this directory mean anything.",
        "",
        "| setting | value |",
        "|---|---|",
    ]
    for k in ("backend", "model", "precision", "fmax", "optimizer", "steps",
              "device", "threads", "dispersion", "cell"):
        if k in m:
            readme.append(f"| {k} | `{m[k]}` |")
    readme += [
        "",
        "`POSCAR_<nn>.vasp` is the input, `<nn>.vasp/CONTCAR` the relaxed",
        "result, `<nn>.vasp/mlip.json` the per-structure record including the",
        "deviation from the DFT geometry where one was available.",
        "",
        "No flexoelectric coefficient comes out of an MLIP: these are",
        "geometries for a charge model to be applied to, nothing more.",
    ]
    if table:
        readme += ["", "## Comparison against DFT, as printed at run time",
                   "", "```", table.rstrip(), "```"]
    with open(os.path.join(directory, "README.md"), "w") as fh:
        fh.write("\n".join(readme) + "\n")
    return directory


# ---------------------------------------------------------------- backends
def mace_calculator(model: str = "medium", *, device: str = "cpu",
                    default_dtype: str = "float64",
                    dispersion: bool = False, **kw):
    """MACE-MP foundation model as an ASE calculator.

    `model` is what ``mace.calculators.mace_mp`` accepts: "small", "medium",
    "large", a named release, or a path to a ``.model`` file. Models already
    downloaded live in ``~/.cache/mace``.
    """
    try:
        from mace.calculators import mace_mp
    except ImportError as exc:
        raise ImportError(
            "MACE is not importable here. Install it beside flexo2d with "
            "`pip install mace-torch torch-dftd` -- torch-dftd is what the "
            "`dispersion=True` path needs, and mace_mp accepts the switch "
            "whether or not it is installed."
        ) from exc
    return mace_mp(model=model, device=device, default_dtype=default_dtype,
                   dispersion=dispersion, **kw)


#: ORB models whose forces come from a separate head, not from the energy.
#:
#: The v3 family says so in its name -- ``orb_v3_direct_*`` against
#: ``orb_v3_conservative_*`` -- and v1 and v2 do not, because when they
#: shipped there was nothing to distinguish them from. **Every D3-corrected
#: model ORB ships is in the v1/v2 families**, so the models one would reach
#: for on any problem with an interlayer gap in it are exactly the ones a
#: substring test for "direct" does not catch.
#:
#: Measured on a four-atom h-BN bilayer:
#: `orb_d3_v2` reports forces of at most 0.011 eV/Ang at a geometry where
#: the gradient of its own reported energy reaches 0.241 eV/Ang. The two are
#: not approximations of each other. See `conservativity`, which is how that
#: was established and how it should be established for any new model rather
#: than inferred from this list.
ORB_DIRECT_FORCE_PREFIXES = (
    "orb_v1", "orb_v2", "orb_d3_", "orb_mptraj_only_v2",
)


def orb_is_direct_force(model: str) -> bool | None:
    """True, False, or None when the name does not say.

    A name is not evidence; it is a default. `conservativity` is the
    measurement.
    """
    if "conservative" in model:
        return False
    if "direct" in model or model.startswith(ORB_DIRECT_FORCE_PREFIXES):
        return True
    return None


def conservativity(structure: Structure, calc, *, atoms=(0,), step: float = 0.002
                   ) -> tuple[float, float]:
    """``(worst |F + dE/dx|, largest |dE/dx|)`` in eV/Ang, by finite difference.

    Whether a model's forces are the gradient of its energy is a property of
    the model, not of its name, and it decides whether an ``E`` against
    ``kappa^2`` fit made from it means anything. This settles it in a few
    force calls on whatever cell is to hand.

    A conservative model returns a first number far below the second. A
    direct-force model returns the two comparable, because its force head
    and its energy head are different functions that were trained
    separately.

    Parameters
    ----------
    atoms
        Which atoms to displace. Three directions each, so the default
        costs six energy evaluations plus one force call.
    step
        Displacement in **nm**, central difference.
    """
    e0, f0 = single_point(structure, calc)
    p0 = np.asarray(structure.positions, dtype=float)
    worst = 0.0
    biggest = 0.0
    for a in atoms:
        for k in range(3):
            es = []
            for sign in (+1, -1):
                p = p0.copy()
                p[a, k] += sign * step
                es.append(single_point(Structure(
                    species=list(structure.species), positions=p,
                    cell=structure.cell, pbc=structure.pbc,
                    label=structure.label), calc)[0])
            grad = (es[0] - es[1]) / (2.0 * step * NM_TO_ANG)
            worst = max(worst, abs(float(f0[a, k]) + grad))
            biggest = max(biggest, abs(grad))
    return worst, biggest


def orb_calculator(model: str = "orb_v3_conservative_inf_omat", *,
                   device: str = "cpu", precision: str = "float32-high",
                   allow_direct_force: bool = False, **kw):
    """ORB foundation model as an ASE calculator.

    Use a **conservative** model, as the default here is, for anything whose
    answer is an energy. ORB's direct-force variants report forces that are
    not the gradient of the energy they report, so an ``E`` against
    ``1/R^2`` fit made from one is not a bending modulus.

    `allow_direct_force` is for the case where the answer is a *geometry*.
    The force head is what a relaxation follows and what fixes the relaxed
    structure, and ORB's D3-corrected models -- which are the only ones with
    a dispersion term, and so the only usable ones on anything with an
    interlayer gap -- are all direct-force. Passing it is a statement that
    nothing downstream reads an energy.
    """
    # Checked before the import: this is a statement about the model that
    # was asked for, and it should hold whether or not ORB is installed here.
    if orb_is_direct_force(model) and not allow_direct_force:
        raise ValueError(
            f"{model!r} is a direct-force model: its forces are not the "
            "gradient of its energy, so an energy fit made from it is not "
            "self-consistent. Measured on the 4-atom h-BN bilayer, "
            "orb_d3_v2 reports 0.011 eV/Ang where the gradient of its own "
            "energy is 0.241.\n\n"
            "If what you want from it is a geometry -- which is what its "
            "force head is for, and what ORB's D3 models are needed for, "
            "since they are the only ones with a dispersion term -- pass "
            "allow_direct_force=True. For an energy, use a 'conservative' "
            "variant, and `mlip.conservativity()` to check rather than "
            "trusting the name."
        )
    try:
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator
        from orb_models.forcefield.models.direct_regressor import (
            DirectForcefieldRegressor)
    except ImportError as exc:
        raise ImportError(
            "orb-models >= 0.7.0 is not importable here. This code targets the "
            "0.7.0 API and will not run on 0.5.x: the calculator moved to "
            "orb_models.forcefield.inference.calculator, the pretrained "
            "builders return a (model, adapter) pair, and ORBCalculator takes "
            "the adapter as a second positional argument. Install it with "
            "`pip install -e \'.[orb]\'`."
        ) from exc

    # Select through the registry, not `getattr` on the module. The module
    # also carries `orb_*_architecture` helpers, which build an untrained
    # network: `getattr` would hand one back and the calculator would run,
    # reporting numbers from random weights.
    registry = pretrained.ORB_PRETRAINED_MODELS
    builder = registry.get(model.replace("_", "-"))
    if builder is None:
        raise ValueError(
            f"unknown ORB model {model!r}; available: "
            + ", ".join(sorted(k.replace("-", "_") for k in registry))
        )

    # The deprecated v1 builders take no `precision`, and raise a ValueError
    # saying so when called. Passing it would turn that into a TypeError about
    # a keyword argument, which says nothing about why the model is gone.
    import inspect
    if "precision" in inspect.signature(builder).parameters:
        pot, adapter = builder(device=device, precision=precision, **kw)
    else:
        pot, adapter = builder(device=device, **kw)

    # The name-based check above is a default; this is the fact. 0.7.0 gives
    # the regressor class, so a direct-force model cannot slip through under a
    # name `ORB_DIRECT_FORCE_PREFIXES` has never heard of -- which is how a
    # gate stops being able to fire.
    if isinstance(pot, DirectForcefieldRegressor) and not allow_direct_force:
        raise ValueError(
            f"{model!r} builds a DirectForcefieldRegressor: its forces are "
            "not the gradient of its energy. The name did not say so, the "
            "class does. Pass allow_direct_force=True if what you want from "
            "it is a geometry; for an energy use a 'conservative' variant, "
            "and `mlip.conservativity()` to check."
        )
    return ORBCalculator(pot, adapter, device=device)


def uma_calculator(model: str = "uma-s-1", *, task: str = "omat",
                   device: str = "cpu", **kw):
    """Meta FAIR UMA as an ASE calculator.

    `task` selects the head; "omat" is the inorganic-materials one and is the
    right choice for these sheets. The weights are gated on Hugging Face, so
    the first call needs ``huggingface-cli login``.
    """
    try:
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
    except ImportError as exc:
        raise ImportError(
            "fairchem is not importable here. Install it with `pip install "
            "fairchem-core` -- in its own environment, because it requires "
            "e3nn>=0.5 while mace-torch pins e3nn==0.4.4, and the two cannot "
            "be resolved together."
        ) from exc
    unit = pretrained_mlip.get_predict_unit(model, device=device, **kw)
    return FAIRChemCalculator(unit, task_name=task)


_BACKENDS = {"mace": mace_calculator, "orb": orb_calculator,
             "uma": uma_calculator}

#: Backends that carry their own ``dispersion`` switch.
#:
#: Only MACE. Its switch is not special -- ``mace_mp(dispersion=True)``
#: returns ``SumCalculator([mace_calc, TorchDFTD3Calculator(...)])``, which
#: is exactly what :func:`with_dispersion` builds -- but it couples the D3
#: term's dtype to ``default_dtype``, which this package sets to float64 for
#: MACE. Routing MACE through the generic wrapper instead would silently
#: change every MACE+D3 number already on disk, so it keeps its own path.
INTERNAL_DISPERSION = frozenset({"mace"})


#: Grimme D3 parameters for every external correction this package applies.
#:
#: Not chosen here. These are the values ``mace_mp(dispersion=True)`` uses,
#: so a UMA or ORB run corrected through :func:`with_dispersion` differs
#: from a MACE one in the model underneath and in nothing else. Checked, not
#: assumed: ``SumCalculator([mace_mp(dispersion=False), d3_calculator()])``
#: reproduces ``mace_mp(dispersion=True)`` to every digit of the energy and
#: the forces on an MoS2 bilayer.
#:
#: ``cutoff`` is 40 Bohr and not torch-dftd's own 95 Bohr default. The
#: shorter range costs 0.46-0.48 meV/atom on coaxial tubes, almost equally
#: at every radius, so it very nearly cancels in a
#: curvature fit -- while matching MACE is what makes the backends
#: comparable at all.
D3_DAMPING = "bj"
D3_XC = "pbe"
D3_CUTOFF_BOHR = 40.0
D3_CNTHR_BOHR = 40.0


#: Model-name prefixes that already contain a dispersion term.
#:
#: ORB ships D3 *inside* the ``orb_d3_*`` weights. Adding an external D3 on
#: top would count it twice, and the result would look plausible -- a gap a
#: little too short, a binding energy a little too deep -- so
#: :func:`calculator` refuses the combination rather than leaving it to be
#: noticed.
MODEL_PREFIXES_WITH_DISPERSION = ("orb_d3_",)


def model_has_dispersion(model: str | None) -> bool:
    """Does this model carry a dispersion term in its own weights?"""
    return bool(model) and model.startswith(MODEL_PREFIXES_WITH_DISPERSION)


def d3_calculator(*, device: str = "cpu", dtype: str = "float32", **kw):
    """Grimme D3(BJ) alone, as an ASE calculator.

    Nothing but the correction: useful on its own to ask how large the
    dispersion term is, and the second half of :func:`with_dispersion`.
    """
    try:
        import torch
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    except ImportError as exc:
        raise ImportError(
            "torch-dftd is not importable here, and it is what every D3 "
            "correction in this package runs on. Install it beside the "
            "backend with `pip install torch-dftd`."
        ) from exc
    from ase import units
    kw.setdefault("damping", D3_DAMPING)
    kw.setdefault("xc", D3_XC)
    kw.setdefault("cutoff", D3_CUTOFF_BOHR * units.Bohr)
    kw.setdefault("cnthr", D3_CNTHR_BOHR * units.Bohr)
    return TorchDFTD3Calculator(
        device=device,
        dtype=torch.float64 if dtype == "float64" else torch.float32, **kw)


def _sum(calcs):
    """``SumCalculator``, behind a name that can be replaced in a test.

    ASE is an optional dependency of this package and is absent from the
    environment the suite usually runs in, so a test that built a real
    ``SumCalculator`` would skip there -- and a skip reads as a pass. This
    hook lets the wiring be tested without ASE; the arithmetic is ASE's and
    is tested where ASE exists.
    """
    from ase.calculators.mixing import SumCalculator
    return SumCalculator(calcs)


def with_dispersion(calc, *, device: str = "cpu", dtype: str = "float32",
                    **kw):
    """`calc` plus a D3(BJ) term, summed into one ASE calculator.

    The generic route for a backend with no dispersion of its own. ORB's
    non-D3 models and UMA both land here.

    Only right for a model trained on data *without* a van der Waals term.
    UMA's ``omat`` head is one: bare, it holds the layers of an MoS2 bilayer
    more than 1 A too far apart, as plain PBE does, and with this term they
    land within 0.1 A of PBE-D3(BJ).
    """
    return _sum([calc, d3_calculator(device=device, dtype=dtype, **kw)])


#: The suffix that marks a model label as D3-corrected.
DISPERSION_SUFFIX = "-dispersion"


def split_label(model: str | None) -> tuple[str | None, bool]:
    """``"medium-dispersion"`` -> ``("medium", True)``; else ``(model, False)``.

    The inverse of :func:`model_label`. Scripts here select an energy model
    by *name* -- ``--single-point``, ``--energy-from`` -- and those names are
    record keys, so dispersion has to be sayable in a name and not only in a
    flag. This is where a name is turned back into arguments.
    """
    if model and model.endswith(DISPERSION_SUFFIX):
        return model[:-len(DISPERSION_SUFFIX)] or None, True
    return model, False


def model_label(backend: str, model: str | None, dispersion: bool = False
                ) -> str:
    """The name a run is *recorded* under, dispersion included.

    Dispersion changes the physics, so two runs that differ only in it are
    different measurements and must not share an output directory or a row
    in a gate table. This is the one place that spelling is decided.

    ``model_label("mace", "medium", True)`` is ``"medium-dispersion"``,
    which is also the output directory's suffix.

    Idempotent: a label that already carries the suffix keeps exactly one,
    so ``--model medium-dispersion --dispersion`` is not a different run
    from either half of it.
    """
    name, in_name = split_label(model)
    name = name or _DEFAULT_MODEL.get(backend.lower(), "default")
    return f"{name}{DISPERSION_SUFFIX}" if (dispersion or in_name) else name


#: Each backend's default model, so a label is never ``None``.
_DEFAULT_MODEL = {"mace": "medium", "orb": "orb_v3_conservative_inf_omat",
                  "uma": "uma-s-1"}


def calculator(name: str, **kw):
    """``calculator("mace")`` / ``("orb")`` / ``("uma")``.

    ``dispersion=True`` works for every backend. MACE has its own switch
    (:data:`INTERNAL_DISPERSION`); the others are wrapped by
    :func:`with_dispersion`, which bolts the same D3(BJ) term on from the
    outside. The one combination refused is a model that already carries
    dispersion in its weights -- see :func:`model_has_dispersion`.
    """
    key = name.lower()
    if key not in _BACKENDS:
        raise ValueError(
            f"unknown backend {name!r}; use one of {sorted(_BACKENDS)}")
    # A label may carry the dispersion switch in its name, because the
    # scripts select an energy model by name. Normalise here, once, so the
    # flag and the suffix cannot mean different things.
    model, in_name = split_label(kw.get("model"))
    if in_name:
        kw["model"] = model
        if model is None:
            kw.pop("model")
        kw["dispersion"] = True
    wants = bool(kw.pop("dispersion", False))

    if wants and model_has_dispersion(kw.get("model")
                                      or _DEFAULT_MODEL[key]):
        raise ValueError(
            f"{kw.get('model') or _DEFAULT_MODEL[key]!r} already has a "
            f"dispersion term in its own weights, so adding an external "
            f"D3 would count it twice. Drop dispersion=True to use the "
            f"model's own, or ask for a model without one -- for orb, "
            f"{_DEFAULT_MODEL['orb']!r}.")

    if key in INTERNAL_DISPERSION:
        return _BACKENDS[key](dispersion=wants, **kw)
    calc = _BACKENDS[key](**kw)
    if not wants:
        return calc
    # Only the arguments the D3 term shares with the model: the rest are
    # the backend's and mean nothing to it.
    return with_dispersion(calc, device=kw.get("device", "cpu"))
