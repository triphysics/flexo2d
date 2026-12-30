"""A model's forces are either the gradient of its energy or they are not.

`flexo2d.mlip` has always said so, and refused direct-force models for that
reason. The refusal was a substring test for ``"direct"``, which the v3
family's names satisfy -- and v1 and v2 do not, because when they shipped
there was nothing to distinguish them from.

**Every D3-corrected model ORB ships is in the v1/v2 families.** So the
models one is forced to reach for on any problem with an interlayer gap in
it were exactly the ones the guard did not catch, and `orb_d3_v2` went
through it silently.

Measured on a four-atom h-BN bilayer by central difference: `orb_d3_v2` reports forces of at most **0.011 eV/Ang** at a
geometry where the gradient of its own reported energy reaches **0.241**.
The disagreement is 99.7 % of the largest gradient -- the two are not
approximations of each other.

What follows from that is a split, not a ban: a relaxation follows the force
head, so a *geometry* from such a model is what that head is for and what
it is good at. An *energy* fit
made at those geometries is a separate, non-variational prediction. Both
tested here.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import flexo2d as fx
from flexo2d import mlip


# ------------------------------------------------------------ the names

@pytest.mark.parametrize("model,direct", [
    ("orb_v3_conservative_inf_omat", False),
    ("orb_v3_conservative_20_mpa", False),
    ("orb_v3_direct_inf_omat", True),
    ("orb_v3_direct_20_mpa", True),
    # The ones the old substring test let through. Every D3 model is here.
    ("orb_d3_v1", True),
    ("orb_d3_v2", True),
    ("orb_d3_sm_v1", True),
    ("orb_d3_sm_v2", True),
    ("orb_d3_xs_v1", True),
    ("orb_d3_xs_v2", True),
    ("orb_v1", True),
    ("orb_v2", True),
    ("orb_mptraj_only_v2", True),
    # Not a name this list knows; say so rather than guess either way.
    ("orb_v4_whatever", None),
])
def test_the_classification_covers_the_models_that_actually_exist(model,
                                                                  direct):
    assert mlip.orb_is_direct_force(model) is direct


def test_every_d3_model_is_direct_which_is_the_whole_problem():
    """The reason this cannot be worked around by picking a better model.

    Dispersion is the only thing holding a flat bilayer together, and on
    ORB only the D3 models have it. If any D3 model were conservative there
    would be an option that is both; there is not.
    """
    d3 = ("orb_d3_v1", "orb_d3_v2", "orb_d3_sm_v1", "orb_d3_sm_v2",
          "orb_d3_xs_v1", "orb_d3_xs_v2")
    assert all(mlip.orb_is_direct_force(m) for m in d3)
    conservative = ("orb_v3_conservative_inf_omat",
                    "orb_v3_conservative_inf_mpa",
                    "orb_v3_conservative_20_omat",
                    "orb_v3_conservative_20_mpa")
    assert not any("d3" in m for m in conservative)


def test_a_direct_force_model_is_refused_before_the_import():
    """Refused on the name, not on whether ORB happens to be installed.

    This has to hold in the environment the tests run in, which does not
    have orb-models. A guard that only fires where the model can be loaded
    is not a guard on the statement being made.
    """
    with pytest.raises(ValueError, match="direct-force"):
        mlip.orb_calculator("orb_d3_v2")
    with pytest.raises(ValueError, match="direct-force"):
        mlip.orb_calculator("orb_v3_direct_inf_omat")


def test_the_refusal_says_what_it_may_still_be_used_for():
    """A refusal that does not name the legitimate use would be wrong here.

    An interlayer gap *needs* a D3 model and reads no energy. If this
    message did not say so, the next person would either give up on the gap
    or pass the flag without knowing what it costs.
    """
    with pytest.raises(ValueError) as exc:
        mlip.orb_calculator("orb_d3_v2")
    msg = str(exc.value)
    assert "allow_direct_force=True" in msg
    assert "geometry" in msg
    assert "0.241" in msg, "the message should quote the measurement"


@pytest.fixture
def orb_absent(monkeypatch):
    """Make the orb-models import fail, whether or not it is installed.

    These two checks ask *whether the guard fired*, and the way to see that it
    did not is that control reached the import. Asserting ``ImportError``
    without arranging for one makes the outcome depend on the environment: in
    an environment where orb-models is importable the call succeeds, and in
    one where it is not the assertion passes for a reason that has nothing to
    do with the guard. Setting the entry to ``None`` is how the import system
    is told a module is unavailable.
    """
    for name in [n for n in sys.modules
                 if n == "orb_models" or n.startswith("orb_models.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "orb_models", None)


def test_the_fixture_really_hides_orb(orb_absent):
    """Otherwise every check below passes by accident."""
    with pytest.raises(ImportError):
        import orb_models.forcefield  # noqa: F401


def test_acknowledging_it_gets_past_the_guard(orb_absent):
    """With the flag, the next thing to stop it is the import, not the guard."""
    with pytest.raises(ImportError) as exc:
        mlip.orb_calculator("orb_d3_v2", allow_direct_force=True)
    assert "direct-force" not in str(exc.value), (
        "allow_direct_force=True did not get past the guard")


def test_a_conservative_model_needs_no_flag(orb_absent):
    """The guard must not fire on a conservative name at all.

    A ``ValueError`` here would be the refusal; an ``ImportError`` means
    control got past it to the import, which is the whole claim.
    """
    with pytest.raises(ImportError) as exc:
        mlip.orb_calculator("orb_v3_conservative_inf_omat")
    assert "direct-force" not in str(exc.value), (
        "the guard refused a conservative model")


# ------------------------------------------------- the measurement itself

def _structure():
    rng = np.random.default_rng(3)
    return fx.Structure(
        species=["B", "N", "B", "N"],
        positions=rng.normal(0.3, 0.05, (4, 3)),
        cell=np.diag([1.0, 1.0, 1.0]), pbc=(True, True, True),
        label="probe")


def test_conservativity_passes_a_model_whose_forces_are_its_gradient(
        monkeypatch):
    """The positive control.

    A harmonic well: E = 1/2 k sum |r|^2 in nm, F = -dE/dr in eV/Ang. If
    `conservativity` cannot certify that, it certifies nothing.
    """
    k = 40.0

    def sp(st, calc):
        p = np.asarray(st.positions, float)
        e = 0.5 * k * float((p ** 2).sum())
        return e, -k * p / mlip.NM_TO_ANG
    monkeypatch.setattr(mlip, "single_point", sp)
    worst, biggest = mlip.conservativity(_structure(), None,
                                         atoms=(0, 1, 2, 3))
    assert biggest > 1.0, "the probe must actually have a gradient"
    assert worst < 1e-6 * biggest


def test_conservativity_catches_a_separate_force_head(monkeypatch):
    """The negative control, and the shape of the real failure.

    The energy head and the force head are different functions trained
    separately. Here the force head reports a well of a different stiffness
    -- so the forces are smooth, plausible, and not the gradient of the
    energy beside them. That is what `orb_d3_v2` does, and nothing about
    the numbers coming out of it looks wrong.
    """
    def sp(st, calc):
        p = np.asarray(st.positions, float)
        e = 0.5 * 40.0 * float((p ** 2).sum())
        return e, -4.0 * p / mlip.NM_TO_ANG          # a tenth of the slope
    monkeypatch.setattr(mlip, "single_point", sp)
    worst, biggest = mlip.conservativity(_structure(), None,
                                         atoms=(0, 1, 2, 3))
    assert worst > 0.5 * biggest


def test_the_recorded_orb_measurement_is_the_one_the_message_quotes():
    """What was measured, kept where the next person will look for it.

    `orb_d3_v2` on the four-atom h-BN bilayer: 0.011 eV/Ang from the force
    head, 0.241 eV/Ang from the gradient of its own energy.
    """
    src = mlip.orb_calculator.__doc__ + "\n" + str(mlip.__doc__ or "")
    note = mlip.ORB_DIRECT_FORCE_PREFIXES
    assert "orb_d3_" in note
    with pytest.raises(ValueError) as exc:
        mlip.orb_calculator("orb_d3_v2")
    assert "0.011" in str(exc.value) and "0.241" in str(exc.value)


# ------------------------------------------ the measurements, kept on file

def _vm():
    import importlib.util
    import os
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, "examples", "validate_mlip.py")
    sys.path.insert(0, os.path.join(here, "examples"))
    spec = importlib.util.spec_from_file_location("validate_mlip", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validate_mlip"] = mod
    spec.loader.exec_module(mod)
    return mod


def _verdict(vm, worst, biggest):
    return worst > max(vm.CONSERVATIVITY_FRACTION * biggest,
                       vm.CONSERVATIVITY_FLOOR_EV_PER_A)


def test_the_recorded_numbers_give_the_verdict_they_are_quoted_for():
    """The classification must follow from the measurements, not beside them.

    Both geometries, both models. If the rule and the numbers ever drift
    apart, this is where it shows.
    """
    vm = _vm()
    rec = vm.MEASURED_CONSERVATIVITY
    for geom in ("relaxed", "displaced"):
        assert not _verdict(vm, *rec[("orb", "orb_v3_conservative_inf_omat")][geom]), (
            f"the conservative model must read conservative at the {geom} "
            f"geometry")
        assert _verdict(vm, *rec[("orb", "orb_d3_v2")][geom]), (
            f"the direct-force model must read direct at the {geom} geometry")


def test_the_absolute_floor_is_what_rescues_the_conservative_model():
    """Without a floor, a symmetric minimum reads as a defect.

    At the relaxed geometry the conservative model's 0.008 eV/Ang mismatch is
    9.3 % of its 0.084 eV/Ang gradient -- over the 5 % fraction. It is the
    same 0.008 it shows against an 8.6 eV/Ang gradient, so it is the
    finite-difference floor and not a property of the model. The floor is
    the only thing standing between that and a false positive.
    """
    vm = _vm()
    worst, biggest = vm.MEASURED_CONSERVATIVITY[
        ("orb", "orb_v3_conservative_inf_omat")]["relaxed"]
    assert worst > vm.CONSERVATIVITY_FRACTION * biggest
    assert worst < vm.CONSERVATIVITY_FLOOR_EV_PER_A
    assert not _verdict(vm, worst, biggest)


def test_the_floor_is_not_so_high_that_nothing_can_fail():
    """And the positive control for the floor itself."""
    vm = _vm()
    worst, _ = vm.MEASURED_CONSERVATIVITY[("orb", "orb_d3_v2")]["relaxed"]
    assert worst > 10 * vm.CONSERVATIVITY_FLOOR_EV_PER_A
