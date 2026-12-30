"""Every POSCAR a set ships is in its manifest, and shares the period it claims.

An untabulated POSCAR left over from an earlier generation can sit in a
directory whose manifest promises one axial period and one k-mesh, and any
glob over `POSCAR_*.vasp` would run it at the wrong mesh.

The generator's `--check` verifies the tubes it would write, which by construction are the
ones in the table. These two checks look the other way round, from the disk
back to the claim.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")

#: A row of a manifest's POSCAR table.
ROW = re.compile(r"^\|\s*(POSCAR_\d+\.vasp)\s*\|", re.M)

#: Either phrasing the generators use for a series' one shared axial cell.
PERIOD = re.compile(r"period of \*\*([0-9.]+) nm"
                    r"|axial period across the series: ([0-9.]+) nm")

ANGSTROM_PER_NM = 10.0


def _set_directories() -> list[str]:
    """Directories holding both a MANIFEST.md and POSCARs of their own.

    A manifest with no POSCAR beside it describes files in subdirectories --
    `hBN/dft/MANIFEST.md` and `Phosphorene/dft/MANIFEST.md` both do -- and
    tabulating a child's files is not a claim about this directory.
    """
    out = []
    for man in sorted(glob.glob(os.path.join(EXAMPLES, "**", "MANIFEST.md"),
                                recursive=True)):
        d = os.path.dirname(man)
        if glob.glob(os.path.join(d, "POSCAR_*.vasp")):
            out.append(d)
    return out


SETS = _set_directories()
IDS = [os.path.relpath(d, EXAMPLES).replace("/", ":") for d in SETS]


def _poscars(directory: str) -> list[str]:
    return sorted(os.path.basename(p)
                  for p in glob.glob(os.path.join(directory, "POSCAR_*.vasp")))


def _cell_z_nm(path: str) -> float:
    with open(path) as fh:
        lines = fh.read().splitlines()
    return float(lines[4].split()[2]) / ANGSTROM_PER_NM


def test_there_are_sets_to_check():
    """A guard over a glob that matches nothing passes without doing anything."""
    assert len(SETS) >= 20, (
        f"only {len(SETS)} set directories found under {EXAMPLES}; this "
        f"test cannot be verifying much")


@pytest.mark.parametrize("directory", SETS, ids=IDS)
def test_the_poscars_on_disk_are_the_ones_the_manifest_tabulates(directory):
    with open(os.path.join(directory, "MANIFEST.md")) as fh:
        rows = set(ROW.findall(fh.read()))
    if not rows:
        pytest.skip(f"{os.path.relpath(directory, HERE)} tabulates no POSCARs")

    disk = set(_poscars(directory))
    rel = os.path.relpath(directory, HERE)

    assert not disk - rows, (
        f"{rel} ships {sorted(disk - rows)}, which its MANIFEST does not "
        f"tabulate. An untabulated POSCAR is a tube nobody recorded the "
        f"provenance of, and it will be picked up by any glob over the "
        f"directory")
    assert not rows - disk, (
        f"{rel}: its MANIFEST tabulates {sorted(rows - disk)}, which is not "
        f"on disk. A reader following the table would run a series with a "
        f"hole in it")


@pytest.mark.parametrize("directory", SETS, ids=IDS)
def test_one_claimed_axial_period_means_one_axial_period(directory):
    """`ISIF = 2` and one k-mesh rest on this, so it is a checkable claim.

    A series exists so that the only thing varying along it is the radius. A
    member whose axial cell differs carries a different k-point sampling at
    the same nominal mesh, and that difference lands in the curvature
    dependence the series is measuring.
    """
    with open(os.path.join(directory, "MANIFEST.md")) as fh:
        m = PERIOD.search(fh.read())
    if m is None:
        pytest.skip(f"{os.path.relpath(directory, HERE)} claims no shared "
                    f"axial period")

    claimed = float(m.group(1) or m.group(2))
    got = {f: _cell_z_nm(os.path.join(directory, f))
           for f in _poscars(directory)}
    rel = os.path.relpath(directory, HERE)

    # The manifest prints four decimals in nm, so 1e-4 nm is its own
    # resolution; anything coarser would let a real mismatch through.
    off = {f: z for f, z in got.items() if abs(z - claimed) > 1e-4}
    assert not off, (
        f"{rel}: the MANIFEST claims one shared axial period of "
        f"{claimed:.4f} nm, but "
        + ", ".join(f"{f} is {z:.4f} nm" for f, z in sorted(off.items()))
        + ". One k-mesh does not serve these")


def test_no_set_ships_a_poscar_its_manifest_does_not_tabulate():
    """A shorter regeneration must not leave the surplus POSCARs behind.

    Regenerating with a smaller `--max-radii` writes fewer POSCARs and a
    MANIFEST tabulating only those, but the files from the longer run stay
    on disk. They are then described by nothing, while still matching
    `POSCAR_*.vasp` -- so `for f in POSCAR_*` sweeps tubes the manifest
    never mentions into the campaign, at several thousand atoms each.
    `write()` now deletes exactly the numbered POSCARs it did not write.
    """
    offenders = []
    for directory in SETS:
        with open(os.path.join(directory, "MANIFEST.md")) as fh:
            listed = set(ROW.findall(fh.read()))
        if not listed:
            continue
        on_disk = {os.path.basename(q) for q in
                   glob.glob(os.path.join(directory, "POSCAR_*.vasp"))}
        extra = sorted(on_disk - listed)
        if extra:
            offenders.append(
                f"{os.path.relpath(directory, HERE)}: {', '.join(extra)} "
                f"on disk but absent from the manifest's table")
    assert len(SETS) >= 20, f"only {len(SETS)} sets scanned; the glob is broken"
    assert not offenders, "\n".join(offenders)
