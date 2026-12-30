"""The POTCAR order a MANIFEST states must be the order its POSCARs use.

VASP reads POTCAR as a concatenation and maps its blocks onto the POSCAR's
species blocks *by position*. Concatenating in the wrong order is therefore
silent: the run completes, every number looks plausible, and the elements
have swapped pseudopotentials. Nothing downstream can detect it -- the
charge density is self-consistent for the wrong problem.

Every shipped MANIFEST tells the reader which order to use.

The instructions are derived from `flexo2d.io.poscar_species_order`, the same
function `write_poscar` groups atoms with. This test is what keeps them
derived: it reads the instruction back out of every manifest on disk and
compares it against the POSCARs sitting beside it.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")

CAT = re.compile(r"cat\s+([^`\n]*?)\s*>\s*POTCAR")


def _named_species(command: str) -> list[str]:
    """The species a ``cat ... > POTCAR`` command would concatenate, in order.

    Every word must be ``<symbol>/POTCAR``. A bare symbol means the command
    is malformed -- it names a file that does not exist -- so it is returned
    as itself and will not match any POSCAR species line.
    """
    out = []
    for word in command.split():
        name = (word[:-len("/POTCAR")]
                if word.endswith("/POTCAR") else word)
        # VASP's potentials are directories like W_sv, Mo_sv, Ga_d, Si_GW;
        # the element is the part before the first underscore. Which variant
        # a run used is a separate question -- `generate_ci_sets.py` carries
        # prose about Mo_sv -- and is not what this test is about.
        out.append(name.split("_")[0])
    return out


def _poscar_species(path: str) -> list[str]:
    with open(path) as fh:
        lines = fh.read().splitlines()
    return lines[5].split()


def _manifests_with_a_potcar_line() -> list[tuple[str, str]]:
    found = []
    for path in sorted(glob.glob(os.path.join(EXAMPLES, "**", "MANIFEST.md"),
                                 recursive=True)):
        with open(path) as fh:
            text = fh.read()
        for m in CAT.finditer(text):
            found.append((path, m.group(1)))
    return found


MANIFESTS = _manifests_with_a_potcar_line()


def test_there_are_manifests_to_check():
    """A guard over a glob that matches nothing passes without doing anything."""
    assert len(MANIFESTS) >= 10, (
        f"only {len(MANIFESTS)} POTCAR instructions found under "
        f"{EXAMPLES}; this test cannot be verifying much")


@pytest.mark.parametrize("path,command",
                         MANIFESTS,
                         ids=[os.path.relpath(p, EXAMPLES).replace("/", ":")
                              + f"#{i}"
                              for i, (p, _) in enumerate(MANIFESTS)])
def test_the_potcar_order_matches_the_poscars_beside_it(path, command):
    named = _named_species(command)

    bad = [w for w in command.split() if not w.endswith("/POTCAR")]
    assert not bad, (
        f"{os.path.relpath(path, HERE)}: `cat {command} > POTCAR` names "
        f"{bad} without a /POTCAR path. As written the command reads files "
        f"that do not exist and silently builds a POTCAR from whichever "
        f"words did have a path")

    directory = os.path.dirname(path)
    poscars = sorted(glob.glob(os.path.join(directory, "POSCAR*")))
    poscars = [p for p in poscars if not os.path.isdir(p)]
    if not poscars:
        pytest.skip(f"{os.path.relpath(directory, HERE)} ships no POSCAR")

    for p in poscars:
        species = _poscar_species(p)
        assert species == named, (
            f"{os.path.relpath(p, HERE)} lists species {species} but "
            f"{os.path.relpath(path, HERE)} says to concatenate POTCARs as "
            f"{named}. VASP maps POTCAR blocks onto POSCAR species blocks "
            f"by position, so this mismatch is a silently wrong run")


# --- the PAW flavour, not just the order -----------------------------------
#
# Order was the first half of the problem. The second is *which* potential:
# a POSCAR's species line holds chemical symbols, so a manifest built from it
# says `cat Mo/POTCAR S/POTCAR` for runs that need Mo_sv. Plain Mo carries
# ZVAL 6 against Mo_sv's 14 -- a different Hamiltonian, a different charge
# density, a different flexovoltage, and no error message.

def _tree_variants():
    from flexo2d.io import potcar_variants
    roots = [os.path.join(EXAMPLES, m)
             for m in ("hBN", "MoS2", "WSe2", "SnS2")]
    return potcar_variants(*[r for r in roots if os.path.isdir(r)])


def test_no_manifest_names_a_bare_symbol_where_the_run_used_a_variant():
    """Every `cat` line must name the PAW directory, not the element."""
    variants, ok = _tree_variants()
    if not ok:
        pytest.skip("no POTCAR in the tree to read the flavours from")

    wrong, checked = [], 0
    for path, body in MANIFESTS:
        names = [w.split("/")[0] for w in body.split() if "/POTCAR" in w]
        if not names:
            continue
        checked += 1
        for n in names:
            element = n.split("_")[0]
            want = variants.get(element)
            if want is not None and n != want:
                wrong.append(
                    f"{os.path.relpath(path, HERE)}: names {n}, but every "
                    f"{element} POTCAR in the tree is {want}")
    assert checked >= 10, f"only {checked} cat lines seen; the scan is broken"
    assert not wrong, "\n".join(wrong)


def test_the_tree_really_does_hold_a_non_bare_flavour():
    """Positive control: a pass above must not mean 'no variants exist'.

    If every element resolved to its own bare symbol the test above would
    pass on any manifest at all, including the wrong ones it was written for.
    """
    variants, ok = _tree_variants()
    if not ok:
        pytest.skip("no POTCAR in the tree to read the flavours from")
    odd = {k: v for k, v in variants.items() if k != v}
    assert odd, (
        "no element in the tree uses a non-bare PAW directory, so the "
        "flavour check above cannot fail and proves nothing")
    assert variants.get("Mo") == "Mo_sv", variants
