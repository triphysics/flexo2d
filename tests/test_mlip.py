"""The MLIP relaxation plumbing.

No machine-learned potential is involved here. The thing that can silently
corrupt a result in this module is the nm/Angstrom boundary -- every length
in this package is nm and every length in ASE is Angstrom -- so the tests
drive `relax` with a toy calculator whose minimum is known exactly, and
check that the structure that comes back is in the right units, the right
place, and the right order.
"""

import numpy as np
import pytest

import flexo2d as fx

ase = pytest.importorskip("ase", reason="flexo2d.mlip needs ASE")
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402

from flexo2d import mlip  # noqa: E402


class Spring(Calculator):
    """E = 1/2 k sum |r - r_target|^2, with r_target in Angstrom.

    A calculator with an exactly known minimum, so a relaxation that lands
    anywhere else is the harness's fault and not a model's.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, target_ang, k=5.0, **kw):
        super().__init__(**kw)
        self.target = np.asarray(target_ang, dtype=float)
        self.k = k

    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.get_positions() - self.target
        self.results["energy"] = 0.5 * self.k * float((d ** 2).sum())
        self.results["forces"] = -self.k * d


def tube():
    sheet = fx.prepare_sheet(fx.read_poscar("examples/hBN/POSCAR"))
    st, _ = fx.roll(sheet, 10, 10)
    return st


# ------------------------------------------------------------ unit boundary
def test_the_round_trip_through_ase_is_exact():
    st = tube()
    back = mlip.from_ase(mlip.to_ase(st), pbc=st.pbc)
    assert np.allclose(back.positions, st.positions, atol=1e-12)
    assert np.allclose(back.cell, st.cell, atol=1e-12)
    assert list(back.species) == list(st.species)


def test_ase_gets_angstrom_not_nanometres():
    """A factor of ten here would still 'work' and be silently wrong."""
    st = tube()
    atoms = mlip.to_ase(st)
    assert np.allclose(atoms.get_positions(),
                       np.asarray(st.positions) * 10.0)
    assert np.allclose(np.asarray(atoms.get_cell()),
                       np.asarray(st.cell) * 10.0)


def test_a_tube_is_handed_to_the_calculator_fully_periodic():
    """VASP was periodic in all three directions; the vacuum does the rest.

    This package marks a tube non-periodic in x and y so that minimum-image
    analysis does not wrap it, which is the opposite convention.
    """
    st = tube()
    assert tuple(st.pbc) == (False, False, True)
    assert all(mlip.to_ase(st).pbc)
    assert tuple(mlip.to_ase(st, periodic=False).pbc) == (False, False, True)


# ------------------------------------------------------------- the relaxation
def test_relax_finds_a_known_minimum():
    st = tube()
    target = np.asarray(st.positions) * 10.0            # Angstrom
    start = fx.Structure(species=st.species,
                         positions=np.asarray(st.positions) + 0.004,
                         cell=st.cell, pbc=st.pbc)
    r = mlip.relax(start, Spring(target), fmax=1e-4, steps=200)
    assert r.converged
    assert np.allclose(r.structure.positions, st.positions, atol=1e-5)
    assert r.energy == pytest.approx(0.0, abs=1e-6)


def test_the_displacement_report_is_in_nanometres():
    st = tube()
    shift = 0.004                                        # nm
    start = fx.Structure(species=st.species,
                         positions=np.asarray(st.positions) + shift,
                         cell=st.cell, pbc=st.pbc)
    r = mlip.relax(start, Spring(np.asarray(st.positions) * 10.0),
                   fmax=1e-4, steps=200)
    # A uniform shift is pure drift: no atom moved relative to any other.
    assert r.max_displacement < 1e-5
    assert np.allclose(r.drift, -shift, atol=1e-5)


def test_a_relaxation_that_runs_out_of_steps_says_so():
    st = tube()
    start = fx.Structure(species=st.species,
                         positions=np.asarray(st.positions) + 0.05,
                         cell=st.cell, pbc=st.pbc)
    r = mlip.relax(start, Spring(np.asarray(st.positions) * 10.0),
                   fmax=1e-12, steps=2)
    assert not r.converged
    assert r.steps <= 2
    assert "DID NOT CONVERGE" in r.report()


def test_the_cell_is_held_fixed():
    """The reference DFT used ISIF = 2. A relaxed cell is a different run."""
    st = tube()
    start = fx.Structure(species=st.species,
                         positions=np.asarray(st.positions) + 0.002,
                         cell=st.cell, pbc=st.pbc)
    r = mlip.relax(start, Spring(np.asarray(st.positions) * 10.0),
                   fmax=1e-4, steps=100)
    assert np.allclose(r.structure.cell, st.cell, atol=1e-12)


def test_species_order_survives():
    """The charge model matches atoms by index, so order is load-bearing."""
    st = tube()
    r = mlip.relax(st, Spring(np.asarray(st.positions) * 10.0),
                   fmax=1e-3, steps=5)
    assert list(r.structure.species) == list(st.species)


# ------------------------------------------------------------------ backends
def test_an_unknown_backend_is_named():
    with pytest.raises(ValueError, match="unknown backend"):
        mlip.calculator("deepmind")


def test_an_unknown_optimizer_is_named():
    with pytest.raises(ValueError, match="lbfgs"):
        mlip.relax(tube(), Spring(np.zeros((1, 3))), optimizer="newton")


def test_a_direct_force_orb_model_is_refused():
    """Its forces are not the gradient of its energy, so E(1/R^2) is not a
    bending modulus and the relaxation is not on the surface it reports."""
    with pytest.raises(ValueError, match="direct-force"):
        mlip.orb_calculator("orb_v3_direct_20_omat")


def test_set_threads_returns_what_it_set():
    pytest.importorskip("torch")
    assert mlip.set_threads(2) == 2
    import torch
    assert torch.get_num_threads() == 2
    mlip.set_threads()


# ------------------------------------------------------------------- output
def relaxed_pair():
    st = tube()
    r = mlip.relax(st, Spring(np.asarray(st.positions) * 10.0),
                   fmax=1e-3, steps=5)
    return st, r


def test_a_run_directory_is_written_in_the_dft_shape(tmp_path):
    """Same layout as a VASP run, so the same readers work on both."""
    st, r = relaxed_pair()
    d = str(tmp_path / "MLP_orb" / "nanotubes")
    mlip.write_series(d, [st], [r], meta={"backend": "orb"})
    import os
    for rel in ("POSCAR_00.vasp", "00.vasp/POSCAR", "00.vasp/CONTCAR",
                "00.vasp/mlip.json", "README.md", "summary.json"):
        assert os.path.exists(os.path.join(d, rel)), rel


def test_the_written_structures_read_back(tmp_path):
    st, r = relaxed_pair()
    d = str(tmp_path / "out")
    mlip.write_series(d, [st], [r], meta={"backend": "orb"})
    back = fx.read_poscar(str(tmp_path / "out" / "00.vasp" / "CONTCAR"),
                          pbc=st.pbc)
    assert sorted(str(x) for x in back.species) == sorted(
        str(x) for x in r.structure.species)
    assert np.allclose(np.sort(back.positions, axis=0),
                       np.sort(np.asarray(r.structure.positions), axis=0),
                       atol=1e-6)


def test_every_written_file_says_it_is_not_dft(tmp_path):
    """These files look exactly like VASP output. That is the hazard."""
    st, r = relaxed_pair()
    d = str(tmp_path / "out")
    mlip.write_series(d, [st], [r], meta={"backend": "orb"})
    for rel in ("00.vasp/CONTCAR", "00.vasp/POSCAR", "POSCAR_00.vasp"):
        first = open(str(tmp_path / "out" / rel)).readline()
        assert "NOT DFT" in first, rel
    assert "NOT DFT" in open(str(tmp_path / "out" / "README.md")).read()


def test_the_record_carries_the_comparison_against_dft(tmp_path):
    import json
    st, r = relaxed_pair()
    d = str(tmp_path / "out")
    shifted = fx.Structure(species=st.species,
                           positions=np.asarray(st.positions) + 0.01,
                           cell=st.cell, pbc=st.pbc)
    mlip.write_series(d, [st], [r], meta={"backend": "orb"},
                      references=[shifted], reference_energies=[-1.0])
    rec = json.load(open(str(tmp_path / "out" / "00.vasp" / "mlip.json")))
    assert rec["converged"] is True
    assert rec["n_atoms"] == st.n_atoms
    # A pure translation is removed, so the deviation must be ~0, not 0.017.
    assert rec["vs_reference"]["max_dr_nm"] < 1e-6
    assert rec["vs_reference"]["reference_energy_eV"] == -1.0


def test_regrouping_by_species_is_recorded_not_hidden(tmp_path):
    """`roll` builds tubes interleaved; a POSCAR must group by species.

    The pair written side by side stays consistent, which is the invariant
    everything downstream relies on -- but the permutation against the
    in-memory order is recorded, because a charge array built in memory has
    to be mapped onto these files somehow.
    """
    import json
    st, r = relaxed_pair()                      # roll() gives B N B N ...
    assert list(st.species)[:4] == ["B", "N", "B", "N"]
    d = str(tmp_path / "out")
    mlip.write_relaxation(d, 0, st, r, meta={"backend": "orb"})
    rec = json.load(open(str(tmp_path / "out" / "00.vasp" / "mlip.json")))
    assert rec["atom_order"]["regrouped_by_species"] is True
    perm = rec["atom_order"]["file_index_to_memory_index"]
    assert [str(st.species[i]) for i in perm] == sorted(
        str(x) for x in st.species)

    # The two files written here agree index for index, which is what
    # analyse_dft_sets.py requires of a POSCAR/CONTCAR pair.
    a = fx.read_poscar(str(tmp_path / "out" / "00.vasp" / "POSCAR"))
    b = fx.read_poscar(str(tmp_path / "out" / "00.vasp" / "CONTCAR"))
    assert list(a.species) == list(b.species)


def test_run_directory_separates_models_of_one_backend():
    """Two MACE models disagree by more than the backend choice does."""
    assert mlip.run_directory("x", "orb").endswith("MLP_orb")
    a = mlip.run_directory("x", "mace", "medium")
    b = mlip.run_directory("x", "mace", "medium-mpa-0")
    assert a != b and "medium-mpa-0" in b


def test_the_table_is_saved_with_the_structures(tmp_path):
    st, r = relaxed_pair()
    d = str(tmp_path / "out")
    mlip.write_series(d, [st], [r], meta={"backend": "orb"},
                      table="run  max |dr|\n  00     0.00042")
    assert "0.00042" in open(str(tmp_path / "out" / "README.md")).read()
