"""The D3 dispersion switch: one spelling, and no unreachable configurations.

Deliberately **not** in ``test_mlip.py``. That module opens with
``pytest.importorskip("ase")``, and the environment this suite usually runs
in has no ASE -- so everything in it skips, and a skip reads as a pass.
Nothing here needs ASE: ``flexo2d.mlip`` imports without it, the label
functions are pure, and :func:`flexo2d.mlip.calculator` refuses a bad
combination *before* it imports any backend. Putting these here is what
makes them run.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

from flexo2d import mlip

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def wired(monkeypatch):
    """`calculator` with fakes for the backends, the D3 term and the sum."""
    for b in ("mace", "orb", "uma"):
        monkeypatch.setitem(mlip._BACKENDS, b,
                            lambda _b=b, **kw: (_b, kw))
    monkeypatch.setattr(mlip, "d3_calculator", lambda **kw: ("d3", kw))
    monkeypatch.setattr(mlip, "_sum", lambda calcs: ("sum", calcs))
    return mlip.calculator


@pytest.mark.parametrize("backend, model", [
    ("uma", "uma-s-1p1"), ("orb", "orb_v3_conservative_inf_omat")])
def test_dispersion_reaches_a_backend_with_no_switch_of_its_own(
        wired, backend, model):
    """The switch must add a D3 term, never be swallowed by ``**kw``.

    Swallowed, the run is labelled D3-corrected with no D3 in it. Both
    spellings, and the backend must see neither the flag nor the suffix.
    """
    want = ("sum", [(backend, {"model": model, "device": "cuda"}),
                    ("d3", {"device": "cuda", "dtype": "float32"})])
    assert wired(backend, model=model, dispersion=True,
                 device="cuda") == want
    assert wired(backend, model=f"{model}-dispersion",
                 device="cuda") == want
    assert wired(backend, model=model, dispersion=False) == (
        backend, {"model": model})


def test_mace_uses_its_own_switch_and_is_not_corrected_twice(wired):
    assert wired("mace", model="medium", dispersion=True) == (
        "mace", {"model": "medium", "dispersion": True})


def test_a_model_with_d3_in_its_weights_refuses_a_second(wired):
    for kw in ({"model": "orb_d3_v2", "dispersion": True},
               {"model": "orb_d3_v2-dispersion"}):
        with pytest.raises(ValueError, match="count it twice"):
            wired("orb", **kw)
    assert wired("orb", model="orb_d3_v2") == ("orb", {"model": "orb_d3_v2"})


def test_the_dispersion_label_is_one_spelling_and_idempotent():
    """``--model medium --dispersion`` and ``--model medium-dispersion``.

    Both are the same measurement, so both must produce the same label --
    and applying the suffix twice must not produce ``medium-dispersion-
    dispersion``, which would be a third output directory for the same run.
    """
    assert mlip.model_label("mace", "medium", True) == "medium-dispersion"
    assert mlip.model_label("mace", "medium-dispersion", False) == \
        "medium-dispersion"
    assert mlip.model_label("mace", "medium-dispersion", True) == \
        "medium-dispersion"
    assert mlip.model_label("mace", "medium", False) == "medium"

    # and the inverse really is an inverse
    for model, disp in (("medium", False), ("medium", True),
                        ("orb_d3_v2", False)):
        label = mlip.model_label("mace", model, disp)
        assert mlip.split_label(label) == (model, disp)


def test_a_dispersive_run_cannot_land_where_a_plain_one_did():
    """The output tree is keyed on the label, and dispersion changes physics.

    If the two shared a directory, a D3 relaxation would overwrite a plain
    one and the banner would be the only thing that differed.
    """
    plain = mlip.model_label("mace", "medium", False)
    d3 = mlip.model_label("mace", "medium", True)
    assert plain != d3, (
        "a dispersive and a non-dispersive run share a label, so they would "
        "share examples/<material>/mlp/<backend>-<label>/")
