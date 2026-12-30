"""The ORB path is pinned to the orb-models 0.7.0 API.

0.7.0 moved three things at once, and each of them fails *late* rather than at
the call site:

* ``ORBCalculator`` moved from ``orb_models.forcefield.calculator`` to
  ``orb_models.forcefield.inference.calculator``;
* the pretrained builders return ``(model, atoms_adapter)`` instead of a bare
  model, so code written for 0.5.x hands a tuple to the calculator;
* ``ORBCalculator`` takes the adapter as a required second positional
  argument.

`flexo2d.mlip.orb_calculator` targets 0.7.0 only. These checks need neither
torch nor an importable orb-models: the first half reads this repository's own
source, and the second reads the installed orb-models' source off disk when it
is there. Importing orb-models would drag in torch, and the base environment
has none.
"""
import ast
import importlib.metadata as md
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MLIP = ROOT / "flexo2d" / "mlip.py"

NEW_CALCULATOR_PATH = "orb_models.forcefield.inference.calculator"
OLD_CALCULATOR_PATH = "orb_models.forcefield.calculator"


def _orb_calculator_ast() -> ast.FunctionDef:
    tree = ast.parse(MLIP.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "orb_calculator":
            return node
    raise AssertionError("flexo2d/mlip.py no longer defines orb_calculator")


def test_the_calculator_is_imported_from_the_0_7_0_path():
    """The old path has no shim: nothing in 0.7.0 re-exports it."""
    src = ast.unparse(_orb_calculator_ast())
    assert NEW_CALCULATOR_PATH in src, (
        f"orb_calculator does not import ORBCalculator from "
        f"{NEW_CALCULATOR_PATH}, which is where 0.7.0 keeps it.")
    assert OLD_CALCULATOR_PATH not in src, (
        f"orb_calculator still names {OLD_CALCULATOR_PATH}. That module does "
        f"not exist in 0.7.0 and nothing re-exports it, so the import raises "
        f"before any model is built.")


def test_the_builder_result_is_unpacked_as_a_pair():
    """A 0.5.x-shaped call passes the whole tuple on as the model."""
    node = _orb_calculator_ast()
    unpacked = [
        t for stmt in ast.walk(node)
        if isinstance(stmt, ast.Assign)
        for t in stmt.targets
        if isinstance(t, ast.Tuple) and len(t.elts) == 2
    ]
    assert unpacked, (
        "orb_calculator never unpacks a two-element tuple. The 0.7.0 "
        "pretrained builders return (model, atoms_adapter); assigning that to "
        "one name hands a tuple to ORBCalculator, which fails inside the "
        "calculator rather than here.")


def test_the_adapter_is_passed_positionally_to_the_calculator():
    """0.7.0 makes the adapter required, and it has no default."""
    node = _orb_calculator_ast()
    calls = [c for c in ast.walk(node)
             if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name)
             and c.func.id == "ORBCalculator"]
    assert calls, "orb_calculator does not construct an ORBCalculator"
    for call in calls:
        assert len(call.args) == 2, (
            f"ORBCalculator is called with {len(call.args)} positional "
            f"argument(s). 0.7.0 requires two: the model and the atoms "
            f"adapter.")


def test_the_registry_is_used_rather_than_getattr_on_the_module():
    """`getattr` reaches the architecture helpers, which are untrained.

    ``orb_models.forcefield.pretrained`` also carries
    ``orb_v2_architecture`` and friends, which build a network with random
    weights. A ``getattr`` lookup returns one happily, the calculator runs,
    and the numbers mean nothing.
    """
    src = ast.unparse(_orb_calculator_ast())
    assert "ORB_PRETRAINED_MODELS" in src, (
        "orb_calculator does not select through ORB_PRETRAINED_MODELS, so a "
        "name like 'orb_v2_architecture' resolves to an untrained network "
        "instead of being refused.")


def test_the_direct_force_gate_checks_the_class_not_only_the_name():
    """A name-based gate cannot fire on a name it has never heard of."""
    node = _orb_calculator_ast()
    # Not a substring search: the refusal message names the class too, so
    # `"DirectForcefieldRegressor" in source` is satisfied by prose while the
    # check itself is gone. This looks for the call.
    checks = [
        c for c in ast.walk(node)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Name) and c.func.id == "isinstance"
        and len(c.args) == 2
        and isinstance(c.args[1], ast.Name)
        and c.args[1].id == "DirectForcefieldRegressor"
    ]
    assert checks, (
        "orb_calculator checks only the model name for a direct-force head. "
        "0.7.0 exposes the regressor class, so the check can be made against "
        "the thing itself; ORB_DIRECT_FORCE_PREFIXES does not know the names "
        "0.7.0 added (orbmol_v2, orb_v3_*_omol).")


def test_the_declared_floor_is_0_7_0():
    import tomllib
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = pyproject["project"]["optional-dependencies"]
    assert "orb" in extras, (
        "pyproject.toml declares no 'orb' extra, so nothing records that the "
        f"ORB path needs 0.7.0. Declared: {sorted(extras)}")
    pins = [p for p in extras["orb"] if p.startswith("orb-models")]
    assert pins == ["orb-models>=0.7.0"], (
        f"the orb extra pins {pins!r}. The code targets the 0.7.0 API and "
        f"raises ImportError on 0.5.x, so the floor belongs here.")


# --- against the installed orb-models, when there is one --------------------

def _installed_orb_root():
    try:
        md.version("orb-models")
    except md.PackageNotFoundError:
        return None
    spec = importlib.util.find_spec("orb_models")
    if spec is None or not spec.submodule_search_locations:
        return None
    return pathlib.Path(list(spec.submodule_search_locations)[0])


ORB_ROOT = _installed_orb_root()
needs_orb = pytest.mark.skipif(
    ORB_ROOT is None,
    reason="orb-models is not installed in this environment; the checks above "
           "pin the contract from this repository's own source instead")


@needs_orb
def test_the_installed_version_is_at_least_0_7_0():
    version = md.version("orb-models")
    parts = tuple(int(x) for x in version.split(".")[:2])
    assert parts >= (0, 7), (
        f"orb-models {version} is installed. flexo2d.mlip targets the 0.7.0 "
        f"API; on this version the import of "
        f"{NEW_CALCULATOR_PATH} fails.")


@needs_orb
def test_the_installed_tree_really_has_the_new_layout():
    """Read it off disk: importing orb-models would pull in torch."""
    new = ORB_ROOT / "forcefield" / "inference" / "calculator.py"
    old = ORB_ROOT / "forcefield" / "calculator.py"
    assert new.is_file(), f"{new} is missing from the installed orb-models"
    assert not old.is_file(), (
        f"{old} still exists, so this is not the 0.7.0 layout")


@needs_orb
def test_orb_d3_v2_still_builds_from_the_same_checkpoint():
    """A name that must keep meaning the same weights.

    If 0.7.0 pointed ``orb_d3_v2`` at different weights, results made with it
    would stop being reproducible while every name in the code still
    resolved.
    """
    src = (ORB_ROOT / "forcefield" / "pretrained.py").read_text()
    tree = ast.parse(src)
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == "orb_d3_v2"),
              None)
    assert fn is not None, (
        "the installed orb-models has no pretrained.orb_d3_v2.")
    default = next((d.value for d in fn.args.defaults
                    if isinstance(d, ast.Constant)
                    and isinstance(d.value, str) and ".ckpt" in d.value), None)
    assert default is not None, "orb_d3_v2 has no checkpoint default to read"
    assert default.endswith("orb-d3-v2-20241011.ckpt"), (
        f"orb_d3_v2 now loads {default!r}, not the orb-d3-v2-20241011.ckpt "
        f"the recorded results came from. Same name, different weights.")
    assert "orb-d3-v2" in src, "the registry key orb-d3-v2 is gone"
