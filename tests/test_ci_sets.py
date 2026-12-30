"""The clamped-ion input sets must be what `generate_ci_sets.py` builds.

A clamped-ion flexovoltage is only subtractable from a relaxed one if both
runs started from the *same* structure. That is the one thing about this
workflow that can stop being true silently: somebody edits a POSCAR, or a
lattice constant moves and only half the files are regenerated, and the
difference of the two numbers quietly stops being the lattice-mediated term.
So the shipped POSCARs are checked against the builder byte-for-byte, not
merely for existence.

The sets themselves are DFT output and are not in the repository, so every
test here skips when its inputs are absent rather than failing.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys

import pytest

from flexo2d.io import poscar_difference
from flexo2d.lattice import cross2

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")
SCRIPT = os.path.join(EXAMPLES, "generate_ci_sets.py")

needs_script = pytest.mark.skipif(not os.path.exists(SCRIPT),
                                  reason=f"missing {SCRIPT}")


@pytest.fixture(scope="module")
def gen():
    """`generate_ci_sets.py` imported as a module, without running main()."""
    spec = importlib.util.spec_from_file_location("generate_ci_sets", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["generate_ci_sets"] = mod
    spec.loader.exec_module(mod)
    return mod


def _poscar_texts(gen, name):
    """What the generator would write, rendered, without touching the tree."""
    import tempfile
    import flexo2d as fx
    cfg = gen.MATERIALS[name]
    _, tubes, _ = gen.build(name, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, tubes)
        return {i: open(os.path.join(tmp, f"POSCAR_{i:02d}.vasp")).read()
                for i in range(len(tubes))}


def _set_dir(gen, name):
    cfg = gen.MATERIALS[name]
    return os.path.join(EXAMPLES, cfg["poscar"].split("/")[0], "dft",
                        cfg.get("subdir", "nanotubes_CI"))


@needs_script
@pytest.mark.parametrize("name", ["hBN", "MoS2", "Graphene",
                                  "Graphene_armchair"])
def test_the_shipped_poscars_are_what_the_generator_builds(gen, name):
    want = _poscar_texts(gen, name)
    base = _set_dir(gen, name)
    checked = 0
    for i, text in want.items():
        path = os.path.join(base, f"POSCAR_{i:02d}.vasp")
        if not os.path.exists(path):
            continue
        why = poscar_difference(open(path).read(), text)
        assert why is None, (
            f"{os.path.relpath(path, HERE)} is not what generate_ci_sets.py "
            f"builds. Regenerate it, or find out who edited it.\n  {why}")
        checked += 1
    if not checked:
        pytest.skip(f"no POSCARs on disk under {os.path.relpath(base, HERE)}")


@needs_script
@pytest.mark.parametrize("name", ["hBN", "MoS2", "WSe2", "SnS2"])
def test_clamped_and_relaxed_series_start_from_one_geometry(gen, name):
    """The whole decomposition rests on this, so it is asserted, not assumed.

    `phi^LM = phi^total - phi^CI` subtracts two numbers measured on two
    directories. It is the lattice-mediated term only if both describe the
    same tube.

    "The same tube" has two forms and only one of them is byte equality. A
    relaxed series started from the rigid roll must BE the roll, file for
    file. A series seeded from a machine-learned relaxation is the roll
    *relaxed*, so it differs on purpose -- and then the question is whether
    it is still the same tube, which is what `check_seeding` answers: the
    cell bit-identical, species and order unchanged, the bond network
    intact, and no atom moved further than the seeding bound. Asserting byte
    equality on a seeded set would fail every correct seeding, and asserting
    nothing would miss a geometry swapped for another material's.
    """
    cfg = gen.MATERIALS[name]
    mat = cfg["poscar"].split("/")[0]
    ci = os.path.join(EXAMPLES, mat, "dft", "nanotubes_CI")
    rel = os.path.join(EXAMPLES, mat, "dft",
                       cfg.get("relaxed", "nanotubes"))
    if not (os.path.isdir(ci) and os.path.isdir(rel)):
        pytest.skip(f"{mat}: one of the two series is not on disk")

    if gen.is_seeded(rel):
        _, tubes, _ = gen.build(name, cfg)
        problems = gen.check_seeding(rel, tubes, cfg, ci)
        assert not problems, (
            f"{mat}: {rel} records an MLIP seeding that is not a relaxation "
            f"of {ci}:\n  " + "\n  ".join(problems))
        # and the seeding must be RECORDED, not merely plausible -- without
        # PROVENANCE.md nothing distinguishes a seeded set from a set whose
        # POSCARs were quietly edited
        assert os.path.exists(os.path.join(rel, "PROVENANCE.md"))
        return

    pairs = [(os.path.join(ci, f"POSCAR_{i:02d}.vasp"),
              os.path.join(rel, f"POSCAR_{i:02d}.vasp"))
             for i in range(len(cfg["chiralities"]))]
    pairs = [(a, b) for a, b in pairs
             if os.path.exists(a) and os.path.exists(b)]
    if not pairs:
        pytest.skip(f"{mat}: no paired POSCARs on disk")
    for a, b in pairs:
        assert open(a).read() == open(b).read(), (
            f"{os.path.relpath(a, HERE)} and {os.path.relpath(b, HERE)} "
            f"differ: their flexovoltages cannot be subtracted.")


def _cell(path: str):
    """A POSCAR's lattice vectors in Angstrom, scale factor applied."""
    import numpy as np
    lines = open(path).read().splitlines()
    scale = float(lines[1].split()[0])
    return np.array([[float(v) for v in lines[2 + k].split()[:3]]
                     for k in range(3)]) * scale


def _tags(incar: str) -> dict[str, str]:
    """Parse an INCAR into {TAG: value}, dropping VASP's trailing comments.

    Deliberately not a substring search. `"NSW    =  0" in incar` is true of
    an INCAR that says `NSW = 05`, and a test that can pass on a mutation of
    the thing it is testing is worse than no test.
    """
    out = {}
    for line in incar.splitlines():
        line = line.split("!")[0].split("#")[0]
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().upper()
        if not key or " " in key:
            continue
        # VASP ignores anything after the value; this file uses brackets.
        out[key] = val.strip().split("(")[0].split()[0] if val.strip() else ""
    return out


@needs_script
def test_the_incar_clamps_the_ions(gen):
    """`NSW = 0` and `IBRION = -1`, or it is not a clamped-ion run at all."""
    tags = _tags(gen.INCAR_CI)
    assert tags["NSW"] == "0", f"NSW = {tags['NSW']}: the ions would move"
    assert tags["IBRION"] == "-1", f"IBRION = {tags['IBRION']}"
    assert tags["LVHAR"] == ".TRUE.", "no LVHAR means no potential to read"
    assert tags["LCHARG"] == ".TRUE.", "no CHGCAR means no density route"
    assert tags["LAECHG"] == ".FALSE."


@needs_script
def test_the_clamped_incar_matches_the_relaxed_runs_where_it_must(gen):
    """The settings that have to agree, listed, because the whole point is a
    difference of two numbers.

    A clamped-ion and a relaxed run differ in exactly what they are allowed to
    differ in -- the ionic loop -- and nothing else.

    `PREC` used to be the known exception, and no longer is. The relaxed
    series that these sets replaced took VASP's `normal` where the
    clamped-ion sets were at `Accurate`, so their FFT grids differed by 1.33x
    in each direction and the effect of that on the subtraction was never
    measured. The series now on disk was written by this generator and runs
    at `Accurate` on both sides, so the mismatch is retired rather than
    merely recorded -- and this test is what stops it coming back.
    """
    rel = os.path.join(EXAMPLES, "hBN", "dft", "nanotubes", "INCAR")
    if not os.path.exists(rel):
        pytest.skip(f"no relaxed INCAR under {os.path.relpath(rel, HERE)}")
    ci, rx = _tags(gen.INCAR_CI), _tags(open(rel).read())
    for tag in ("ENCUT", "ADDGRID", "ISMEAR", "SIGMA", "EDIFF", "ISPIN",
                "LREAL", "PREC"):
        assert ci[tag] == rx[tag], (
            f"{tag}: clamped-ion {ci[tag]}, relaxed {rx[tag]} -- these runs "
            f"are subtracted from each other")
    assert ci["PREC"] == "Accurate"
    # The finished runs, not just the inputs beside them: a directory can
    # hold a corrected INCAR next to output produced by the old one.
    for mat in ("hBN", "MoS2"):
        run = os.path.join(EXAMPLES, mat, "dft", "nanotubes", "00.vasp",
                           "INCAR")
        if os.path.exists(run):
            assert _tags(open(run).read()).get("PREC") == "Accurate", (
                f"{mat}'s relaxed run 00 did not use PREC = Accurate, so its "
                f"FFT grid differs from the clamped-ion run it is subtracted "
                f"from")


@needs_script
@pytest.mark.parametrize("name", ["hBN", "MoS2"])
def test_the_incar_on_disk_is_the_one_the_template_describes(gen, name):
    """These directories hold finished runs; the INCAR is the record of them."""
    path = os.path.join(_set_dir(gen, name), "INCAR")
    if not os.path.exists(path):
        pytest.skip(f"no INCAR under {os.path.relpath(path, HERE)}")
    assert open(path).read() == gen.INCAR_CI


@needs_script
def test_every_graphene_zigzag_tube_has_a_gap(gen):
    """`n % 3 == 0` would be metallic, and a metal screens what we measure.

    Flat graphene is a semimetal with vanishing density of states at the
    Fermi level; a zigzag tube with `n % 3 != 0` is a semiconductor whose gap
    falls as 1/R and closes in the same limit the extrapolation takes, so it
    reaches the flat sheet from the insulating side. A `(3m, 0)` tube would
    not, and an armchair tube is metallic at every radius.
    """
    for n, m in gen.MATERIALS["Graphene"]["chiralities"]:
        assert m == 0, f"({n},{m}) is not zigzag"
        assert n % 3 != 0, f"({n},0) is metallic by zone folding"


@needs_script
def test_the_armchair_control_matches_the_zigzag_axial_sampling(gen):
    """Two k-meshes would confound metallicity with Brillouin-zone sampling."""
    import warnings
    import flexo2d as fx
    lengths = {}
    for name in ("Graphene", "Graphene_armchair"):
        cfg = gen.MATERIALS[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheet = fx.prepare_sheet(
                fx.read_poscar(os.path.join(EXAMPLES, cfg["poscar"])))
            tubes = fx.tube_series(sheet, cfg["chiralities"], vacuum=1.0)
        lengths[name] = cfg["nkz"] * tubes[0][1].length
    a, b = lengths["Graphene"], lengths["Graphene_armchair"]
    assert abs(a - b) / a < 0.06, (
        f"axial sampling differs by {100 * abs(a - b) / a:.0f}%: "
        f"{a:.3f} nm vs {b:.3f} nm")


@needs_script
def test_the_mos2_lattice_scan_relaxes_and_the_flat_ones_do_not(gen):
    """MoS2's scan must relax its ions; h-BN's and graphene's must not.

    This is the one asymmetry in the lattice scans and it is not cosmetic. In
    a flat 2-atom cell every site is pinned by symmetry, so `E(a)` at
    `NSW = 0` is already the Born-Oppenheimer curve. In 1H-MoS2 the S height
    above the Mo plane is a free internal coordinate that moves with `a`, so a
    static scan would measure `E(a, z_fixed)` -- a constrained curve whose
    minimum sits at the wrong `a` -- and it would converge perfectly well
    while doing it. That silence is the reason this is a test and not a
    comment.
    """
    assert gen.MATERIALS["MoS2"].get("lattice_relax") is True
    for flat in ("hBN", "Graphene"):
        assert not gen.MATERIALS[flat].get("lattice_relax"), (
            f"{flat} is flat and 2-atom; relaxing it would be measuring "
            f"numerical noise in a coordinate symmetry already fixes")

    relax = _tags(gen.INCAR_LATTICE_RELAX)
    assert int(relax["NSW"]) > 0, f"NSW = {relax['NSW']}: nothing would move"
    assert relax["IBRION"] == "2", f"IBRION = {relax['IBRION']}"
    # ISIF = 2 is load-bearing twice over: it holds the cell at the `a` this
    # point of the scan is *for*, and it makes VASP print the stress tensor.
    # ISIF >= 3 would relax the cell and every point would collapse onto the
    # same equilibrium, destroying the scan.
    assert relax["ISIF"] == "2", (
        f"ISIF = {relax['ISIF']}: anything >= 3 relaxes the cell and every "
        f"point of the scan converges to the same a")
    assert relax["EDIFFG"].startswith("-"), (
        f"EDIFFG = {relax['EDIFFG']}: must be a force criterion (negative), "
        f"because the energy at a fixed cell is not what has to converge")

    static = _tags(gen.INCAR_LATTICE)
    assert static["NSW"] == "0" and static["IBRION"] == "-1"
    assert static["ISIF"] == "2", "no ISIF means no stress, so no Pulay check"
    assert "EDIFFG" not in static

    # Everything else must be the same scan, or the two curves are not
    # comparable with each other at all.
    for tag in ("ENCUT", "EDIFF", "PREC", "ADDGRID", "ISMEAR", "SIGMA"):
        assert relax[tag] == static[tag], (
            f"{tag} differs between the relaxing and static scans: "
            f"{relax[tag]} vs {static[tag]}")


@needs_script
@pytest.mark.parametrize("name", ["hBN", "MoS2", "Graphene"])
def test_the_lattice_scan_only_scales_in_plane(gen, name):
    """Every scan cell is the sheet with a and b scaled and nothing else.

    If the vacuum, the basis or the cell angle moved with `a`, `E(a)` would be
    measuring those too and its minimum would mean nothing -- and a cell with
    all three vectors scaled looks entirely plausible in the file.

    This asks the generator what it *builds*, via `lattice_cells`, rather than
    reading the scan directory. Reading the directory would compare two files
    that are both on disk, which is true of a directory nobody has regenerated
    since the bug went in; the shipped-files check below is a separate
    assertion with a separate failure mode.
    """
    import numpy as np
    sheet = os.path.join(EXAMPLES, name, "POSCAR")
    a0, cell, a_list, built = gen.lattice_cells(name, sheet)
    ref = _cell(sheet)
    # Compared against the sheet's own shape, not an ideal hexagon: these are
    # text files with 16 digits, so b/a round-trips to 1 only to ~1e-11, and a
    # test tighter than its input's precision fails on nothing.
    ba0 = float(np.linalg.norm(ref[1])) / float(np.linalg.norm(ref[0]))
    cos0 = float(ref[0] @ ref[1]
                 / (np.linalg.norm(ref[0]) * np.linalg.norm(ref[1])))
    tail = open(sheet).read().splitlines()[5:]

    assert len(built) == len(a_list) >= 5, f"{len(built)} points is too few"
    seen = []
    for f, text in sorted(built.items()):
        lines = text.splitlines()
        got = np.array([[float(v) for v in lines[2 + k].split()[:3]]
                        for k in range(3)]) * float(lines[1])
        a = float(np.linalg.norm(got[0]))
        b = float(np.linalg.norm(got[1]))
        seen.append(a)
        assert abs(b / a - ba0) < 1e-9, (
            f"{f}: b/a = {b / a}, the sheet's is {ba0} -- not biaxial")
        assert abs(float(got[0] @ got[1] / (a * b)) - cos0) < 1e-9, (
            f"{f}: the cell angle moved with a")
        assert abs(got[2, 2] - ref[2, 2]) < 1e-9, (
            f"{f}: vacuum is {got[2, 2]} A, the sheet's is {ref[2, 2]} A")
        assert abs(got[0, 2]) + abs(got[1, 2]) < 1e-9, f"{f}: a or b tilted"
        assert lines[5:] == tail, (
            f"{f}: the basis, species or atom order is not the sheet's")
    assert min(seen) < a0 < max(seen), (
        f"the sheet's {a0:.4f} A is not bracketed by the scan "
        f"{min(seen):.4f}..{max(seen):.4f} A")
    assert any(abs(a - a0) < 1e-9 for a in seen), (
        "no scan point sits exactly at the sheet's own a, so the sheet's own "
        "energy would be interpolated rather than computed")

    # And, separately: what is on disk is what the generator builds. A local
    # edit to a parallelisation tag is fine (see PARALLEL_TAGS) but a POSCAR
    # has no such excuse.
    base = os.path.join(EXAMPLES, name, "dft", "lattice")
    if not os.path.isdir(base):
        pytest.skip(f"no scan under {os.path.relpath(base, HERE)}")
    # A scan the config declares historical was built from a sheet this
    # repository no longer carries -- for h-BN and MoS2 the ENCUT 700 scan
    # is the one whose minimum PRODUCED the current sheet, so it cannot have
    # been centred on it. The generator does not write those, and comparing
    # them against what it would build now asserts a provenance that is
    # false. The claim that still holds, and is checked, is that the bracket
    # on disk is centred where the config says.
    if 700 in gen.MATERIALS.get(name, {}).get("lattice_historical", {}):
        said = gen.MATERIALS[name]["lattice_historical"][700]
        import re as _re
        want = float(_re.search(r"a = ([\d.]+) A", said).group(1))
        mid = os.path.join(base, f"POSCAR_{len(a_list) // 2:02d}.vasp")
        assert os.path.exists(mid), f"{mid} is missing"
        got = float(np.linalg.norm(_cell(mid)[0]))
        assert got == pytest.approx(want, abs=5e-4), (
            f"{name}'s ENCUT 700 scan is centred on {got:.4f} A where the "
            f"config says {want:.4f} A -- one of the two is wrong about "
            f"which sheet produced this material's POSCAR")
        return
    for f, text in sorted(built.items()):
        p = os.path.join(base, f)
        if os.path.exists(p):
            assert open(p).read() == text, (
                f"{os.path.relpath(p, HERE)} is not what the generator "
                f"builds; re-run generate_ci_sets.py --only {name}")


@needs_script
def test_an_orthorhombic_sheet_gets_one_scan_per_axis(gen):
    """Phosphorene's `a` and `b` are independent, so a biaxial scan is wrong.

    Scaling both together walks the diagonal of the `(a, b)` plane and reports
    its minimum as the equilibrium. That is a minimum along one line through a
    two-dimensional surface and there is no reason the true one lies on it.
    The hexagonal sheets have the opposite constraint: `a` and `b` are the
    same number, so scanning them separately would be measuring a shear.
    """
    import numpy as np
    assert tuple(gen.MATERIALS["Phosphorene"]["lattice"]) == ("a", "b")
    for hexa in ("hBN", "Graphene", "MoS2"):
        assert gen.MATERIALS[hexa]["lattice"] is True, (
            f"{hexa} is hexagonal; one biaxial scan is its only in-plane "
            f"degree of freedom")
        cell = _cell(os.path.join(EXAMPLES, hexa, "POSCAR"))
        # 1e-6, not 1e-9: h-BN's sheet POSCAR writes a2 as 2.16852715, so
        # b/a round-trips to 1 only to ~2e-7. The claim being tested is
        # "these are one lattice constant", not "to machine precision".
        assert abs(np.linalg.norm(cell[1]) / np.linalg.norm(cell[0]) - 1) < 1e-6

    sheet = os.path.join(EXAMPLES, "Phosphorene", "POSCAR")
    ref = _cell(sheet)
    for axis, k in (("a", 0), ("b", 1)):
        _, _, lens, built = gen.lattice_cells("Phosphorene", sheet, axis)
        held = 1 - k
        for f, text in built.items():
            lines = text.splitlines()
            got = np.array([[float(v) for v in lines[2 + j].split()[:3]]
                            for j in range(3)]) * float(lines[1])
            # the other in-plane axis must not move at all
            assert abs(np.linalg.norm(got[held])
                       - np.linalg.norm(ref[held])) < 1e-9, (
                f"{axis} scan, {f}: the held axis moved")
            assert abs(got[2, 2] - ref[2, 2]) < 1e-9, f"{axis} scan: vacuum moved"
            assert abs(float(got[0] @ got[1])) < 1e-9, (
                f"{axis} scan, {f}: the cell is no longer orthogonal")
        assert min(lens) < np.linalg.norm(ref[k]) < max(lens)


@needs_script
def test_the_soft_axis_scan_has_resolvable_energy(gen):
    """Both phosphorene scans must put comparable energy on their curve.

    A uniaxial scan's energy varies as `(1/2) C eps^2 A`, so a fixed range in
    strain gives a soft axis proportionally less signal. Armchair is 4x softer
    than zigzag, so the default +-0.018 A would have spanned ~0.19 meV against
    the zigzag scan's ~1.5 meV -- eight times less, on the curve whose
    minimum is the Pulay-free measurement. A scan that cannot resolve its own
    minimum is wasted queue time, so this pins the widening.
    """
    import numpy as np
    sheet = os.path.join(EXAMPLES, "Phosphorene", "POSCAR")
    ref = _cell(sheet)
    area = abs(cross2(ref[0][:2], ref[1][:2])) * 1e-20            # m^2
    spans = {}
    for axis, k in (("a", 0), ("b", 1)):
        C = gen_stiffness(axis)
        _, _, lens, _ = gen.lattice_cells("Phosphorene", sheet, axis)
        L0 = np.linalg.norm(ref[k])
        eps = (max(lens) - L0) / L0
        spans[axis] = 0.5 * C * eps ** 2 * area / 1.602176634e-19 * 1e3  # meV
    lo, hi = min(spans.values()), max(spans.values())
    assert lo > 0.8, f"only {lo:.2f} meV on the weaker curve: {spans}"
    assert hi / lo < 1.5, (
        f"the two scans differ by {hi / lo:.1f}x in energy span {spans}; "
        f"widen the soft axis with LATTICE_OFFSETS_BY_AXIS")


def gen_stiffness(axis: str) -> float:
    """C_11 / C_22 for phosphorene, read from the analyser's own table.

    Imported rather than restated so that the test cannot drift away from the
    numbers the reader compares its measured slope against.
    """
    import importlib.util
    path = os.path.join(EXAMPLES, "analyse_dft_sets.py")
    spec = importlib.util.spec_from_file_location("_ana", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ana"] = mod
    spec.loader.exec_module(mod)
    return mod.STIFFNESS_2D[("Phosphorene", 0 if axis == "a" else 1)]


@needs_script
def test_the_two_phosphorene_sets_sample_the_same_axial_length(gen):
    """Zigzag at nkz=5 and armchair at nkz=7 is matched, not inconsistent.

    `5 x 0.462 = 2.310` nm and `7 x 0.330 = 2.310` nm. If these drifted apart
    the two directions' flexovoltages would differ partly because of Brillouin
    zone sampling, which is precisely the confound the comparison exists to
    avoid.
    """
    import warnings
    import flexo2d as fx
    lengths = {}
    for name in ("Phosphorene", "Phosphorene_armchair"):
        cfg = gen.MATERIALS[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheet = fx.prepare_sheet(
                fx.read_poscar(os.path.join(EXAMPLES, cfg["poscar"])))
            tubes = fx.tube_series(sheet, cfg["chiralities"], vacuum=1.0)
        lengths[name] = cfg["nkz"] * tubes[0][1].length
    a, b = lengths["Phosphorene"], lengths["Phosphorene_armchair"]
    assert abs(a - b) / a < 0.02, (
        f"axial sampling differs by {100 * abs(a - b) / a:.0f}%: "
        f"{a:.3f} nm vs {b:.3f} nm")


@needs_script
def test_the_published_split_is_keyed_by_direction_for_phosphorene(gen):
    """+0.2320 zigzag against -0.0130 armchair: quoting one for the other
    would be a factor of 18 and a sign error, so they must stay separate."""
    import importlib.util
    path = os.path.join(EXAMPLES, "analyse_dft_sets.py")
    spec = importlib.util.spec_from_file_location("_ana2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ana2"] = mod
    spec.loader.exec_module(mod)
    zz = mod.PUBLISHED_SPLIT["Phosphorene"]
    ac = mod.PUBLISHED_SPLIT["Phosphorene_armchair"]
    # In GGA both directions are positive (+0.2495, +0.0372) and differ by
    # 6.7x. In LDA they differ in SIGN (+0.2320, -0.0130) -- which is why
    # this used to assert opposite signs, and why the armchair row is one of
    # the three the reference itself flags as changing a lot between
    # functionals. The reason the two directions need separate entries is the
    # factor, not the sign.
    assert abs(zz[0] / ac[0]) > 4, (
        f"the two directions are {zz[0]} and {ac[0]}, too close to risk "
        f"quoting one for the other")
    lda_zz = mod.PUBLISHED_SPLIT_LDA["Phosphorene"]
    lda_ac = mod.PUBLISHED_SPLIT_LDA["Phosphorene_armchair"]
    assert lda_zz[0] > 0 > lda_ac[0], "the LDA rows should differ in sign"
    # and the clamped-ion set that has no relaxed counterpart must not claim
    # a decomposition
    assert mod.CLAMPED_SETS["Phosphorene"]["relaxed"] is None, (
        "the zigzag set has no relaxed counterpart: nanotubes/ holds the "
        "armchair tubes, which are different structures")
    assert mod.CLAMPED_SETS["Phosphorene_armchair"]["relaxed"] == "nanotubes"
    assert 1 in set(mod.CLAMPED_SETS["Phosphorene_armchair"]["drop_relaxed"])


def _ana():
    """The analyser as a module, loaded once per call site."""
    import importlib.util
    path = os.path.join(EXAMPLES, "analyse_dft_sets.py")
    spec = importlib.util.spec_from_file_location("_ana_born", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ana_born"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("mat,expect", [("hBN", 2.705), ("MoS2", 0.955),
                                        ("Phosphorene", 0.0)])
def test_born_charges_are_read_with_the_sum_rule_applied(mat, expect):
    """The acoustic sum rule is exact, so its violation is error, not charge.

    Phosphorene is why this matters rather than being hygiene. Its raw
    `Z*_xx` is -0.0134 on all four atoms -- a small but apparently real
    charge -- and sums to -0.0536 where the rule demands zero, so every bit
    of it is numerical error. Uncorrected it would put phosphorene in a
    different class from graphene; corrected, they are the same class.
    """
    path = os.path.join(EXAMPLES, mat, "BEC", "OUTCAR")
    if not os.path.exists(path):
        pytest.skip(f"no {mat}/BEC/OUTCAR")
    mod = _ana()
    z, asr = mod._born_inplane(path)
    assert z is not None, f"{mat}/BEC/OUTCAR has no Born charges"
    import numpy as np
    assert abs(float(z.sum())) < 1e-9, "correction did not enforce the rule"
    got = float(np.abs(z).max())
    assert got == pytest.approx(expect, abs=0.01), (
        f"{mat}: ASR-corrected max |Z*| = {got:.5f}, expected ~{expect}")


def test_a_homopolar_sheet_is_homopolar_by_symmetry_not_by_luck():
    """The Z* = 0 claim must follow from the sites, not from a small number.

    Every atom of graphene and of phosphorene lies in a single symmetry
    orbit, so all their Z* tensors are equal; the sum rule then forces each
    to vanish. That is why phosphorene's residual 0.00077 e is a noise floor
    and not a measurement, and it is why graphene needs no BEC run at all.
    """
    import itertools
    import numpy as np
    mod = _ana()
    assert set(mod.SYMMETRY_ZERO_BORN) == {"Graphene", "Phosphorene"}

    def orbits(path, ops):
        lines = open(path).read().splitlines()
        counts = next(i for i in range(5, len(lines))
                      if all(p.lstrip("-").isdigit() for p in lines[i].split())
                      and lines[i].split())
        n = sum(int(v) for v in lines[counts].split())
        mode = counts + (2 if lines[counts + 1].strip()[:1].upper() == "S"
                         else 1)
        f = np.array([[float(v) for v in lines[mode + 1 + j].split()[:3]]
                      for j in range(n)])
        # union-find over the symmetry images
        parent = list(range(n))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for op in ops:
            for i, p in enumerate(f):
                img = op(p)
                for j, q in enumerate(f):
                    if np.allclose((img - q + 0.5) % 1.0 - 0.5, 0, atol=1e-6):
                        a, b = find(i), find(j)
                        parent[a] = b
        return len({find(i) for i in range(n)})

    # inversion, plus phosphorene's glide
    inv = lambda p: -p
    glide = lambda p: np.array([p[0] + 0.5, 0.5 - p[1], p[2]])
    assert orbits(os.path.join(EXAMPLES, "Phosphorene", "POSCAR"),
                  [inv, glide]) == 1, (
        "phosphorene's four P sites are not one orbit, so the sum rule does "
        "not force Z* = 0 and the homopolar claim does not hold")
    # graphene: the two C sites are exchanged by the honeycomb's own
    # inversion through the bond midpoint
    g = os.path.join(EXAMPLES, "Graphene", "POSCAR")
    swap = lambda p: np.array([1 / 3 - p[0], 2 / 3 - p[1], p[2]])
    assert orbits(g, [swap]) == 1, "graphene's two C sites are not one orbit"

    # and a negative control: MoS2 must NOT come out as one orbit, or the
    # test would pass for a material whose Z* is plainly nonzero
    assert orbits(os.path.join(EXAMPLES, "MoS2", "POSCAR"),
                  [inv, glide]) > 1, (
        "MoS2 came out as a single orbit, so this test cannot distinguish "
        "homopolar from heteropolar")


def test_the_errors_sort_by_sheet_strain_and_by_nothing_else():
    """What six materials show, against the GGA reference.

    Four reproduce the reference to within 1.5 % -- graphene -1.1 %,
    phosphorene +1.5 %, WSe2 -0.2 %, SnS2 +1.3 % -- and two carry +9.2 %.
    Finding the variable that separates those groups has been the main open
    question in this project, and **four candidate answers are now dead**,
    each killed by a prediction that was on record first:

    * residual strain as a slope: MoS2 and h-BN carry the same error to
      0.1 pp while h-BN's sheet is 2.6x more compressed; and MoS2's sheet
      was pre-registered at -0.25 % and measured -0.141 %.
    * linear in `|Z*|`: fitted on MoS2 it predicts h-BN at 26.0 % against
      9.2 % measured.
    * a single offset common to everything: four materials need ~0 and two
      need +9.2 %.
    * **homopolar vs heteropolar**, which is what the first three left
      standing and what `PREREGISTERED` was built to test. WSe2 and SnS2
      are both heteropolar, both were predicted at the +9.2 % factor
      (-0.4084 and +0.1925), and both came in at the published value
      instead. SnS2's `|Z*|` is 4.873 -- the largest in the set, 1.8x
      h-BN's -- and its error is +1.3 %.

    So this test asserts the surviving pattern and the absence of the dead
    ones. The surviving pattern is a *group separation* by residual sheet
    strain, not a law: every sheet within 0.09 % of its own equilibrium is
    accurate and the two compressed past 0.14 % are not. It is asserted as
    the ranking it is, because the groups are only 1.7x apart in strain with
    nothing measured between them, and a response that steep over that
    narrow a window is not a plausible strain response -- the likelier
    reading is that those two sheets are simply wrong. Either way it is the
    next experiment, not a conclusion.
    """
    mod = _ana()
    err = mod.CLAMPED_ERROR_PCT
    for m in ("Graphene", "Phosphorene", "MoS2", "hBN", "WSe2", "SnS2"):
        assert m in err, f"{m} missing from CLAMPED_ERROR_PCT"

    good = {m: e for m, e in err.items() if abs(e) < 3.0}
    bad = {m: e for m, e in err.items() if abs(e) >= 3.0}
    assert set(bad) == {"MoS2", "hBN"}, (
        f"the materials carrying a large error are now {sorted(bad)}, not "
        f"MoS2 and h-BN. Everything below is about those two.")
    assert len(good) == 4, sorted(good)
    assert max(bad.values()) - min(bad.values()) < 1.0, (
        f"the two large errors spread {max(bad.values()) - min(bad.values()):.1f} pp")

    # Not polarity: both groups contain heteropolar sheets.
    hetero_good = [m for m in good if m not in mod.SYMMETRY_ZERO_BORN]
    assert len(hetero_good) >= 2, (
        f"only {hetero_good} are heteropolar and accurate. If this drops "
        f"below two, the homopolar/heteropolar category is no longer "
        f"refuted and the write-up needs revisiting.")

    # Not |Z*|: the largest charge in the set sits in the accurate group.
    import numpy as np
    zed = {}
    for m in sorted(err):
        p = os.path.join(EXAMPLES, m, "BEC", "OUTCAR")
        if os.path.exists(p):
            z, _ = mod._born_inplane(p)
            zed[m] = float(np.abs(z).max())
    if len(zed) >= 4:
        biggest = max(zed, key=zed.get)
        assert abs(err[biggest]) < 3.0, (
            f"{biggest} has the largest |Z*| ({zed[biggest]:.3f} e) and an "
            f"error of {err[biggest]:+.1f}%. While it was accurate, no law "
            f"in Z* could hold; that is no longer the case.")
        # and linear-in-|Z*| must still fail on the original pair
        off = float(np.mean([err[m] for m in mod.SYMMETRY_ZERO_BORN
                             if m in err]))
        worst = 0.0
        for fit, other in (("hBN", "MoS2"), ("MoS2", "hBN")):
            k = (err[fit] - off) / zed[fit]
            worst = max(worst, abs(err[other] - (off + k * zed[other])))
        assert worst > 4.0, (
            f"linear in |Z*| now predicts the held-out material to within "
            f"{worst:.1f} pp, so it is no longer refuted")

    # The one variable the groups do sort by, and the gap that is all it
    # brackets. `strain_worst` matters: phosphorene's two axes are strained
    # in opposite directions and taking the `a` axis would overstate the
    # gap to MoS2 by 2.4x, turning a 1.7x bracket into a 4x one.
    rec = mod.RECORDED_SHEET_STRAIN
    for m in err:
        assert m in rec, (
            f"{m} has a recorded clamped-ion error but no measured sheet "
            f"strain, so the one surviving correlation cannot be checked")

    def eps(m):
        return abs(rec[m].get("strain_worst", rec[m]["strain"]))

    assert max(eps(m) for m in good) < min(eps(m) for m in bad), (
        f"the accurate sheets reach {max(eps(m) for m in good):.5f} strain "
        f"and the inaccurate ones start at {min(eps(m) for m in bad):.5f}; "
        f"the groups no longer separate by strain, so the last surviving "
        f"correlation has gone and the write-up must say so")
    gap = min(eps(m) for m in bad) / max(eps(m) for m in good)
    assert gap < 3.0, (
        f"the strain gap between the groups is now {gap:.1f}x. The claim "
        f"recorded in the write-up is that it is only ~1.7x and therefore "
        f"brackets the threshold poorly; a wider gap would be a stronger "
        f"result than the text claims.")


def test_the_systematic_is_multiplicative_not_additive():
    """Decided inside the MoS2 / h-BN pair, which is where the error lives.

    MoS2 and h-BN have clamped-ion terms differing by **6.6x** (-0.3301
    against -0.0502). Their absolute errors differ by **6.7x** (-0.0306
    against -0.0046) while their ratios agree to **0.1 %** (1.0927 against
    1.0916). An additive systematic would give the same absolute error for
    both; a multiplicative one gives the same ratio. It is multiplicative,
    and this is a cleaner demonstration than the one against LDA because
    there the error happened to be a similar size for every material.

    Scoped to those two and no longer a claim about heteropolar sheets:
    WSe2 and SnS2 are heteropolar and carry no such error at all. What this
    test still establishes is the *form* of whatever is wrong with those two
    particular sheets -- proportional to phi^CI rather than a fixed offset
    on it -- which is a constraint on the explanation, and the reason the
    predictions in `PREREGISTERED` were multiplicative. See
    `test_the_errors_sort_by_sheet_strain_and_by_nothing_else`.
    """
    mod = _ana()
    ours = {"MoS2": -0.3607, "hBN": -0.0548}
    pub = {m: mod.PUBLISHED_SPLIT[m][0] for m in ours}
    span = abs(pub["MoS2"] / pub["hBN"])
    assert span > 4, f"the two phi^CI are only {span:.1f}x apart"
    diffs = {m: ours[m] - pub[m] for m in ours}
    ratios = {m: abs(ours[m] / pub[m]) for m in ours}
    assert all(d * pub[m] > 0 for m, d in diffs.items()), (
        "the errors no longer follow the sign of phi, so they are not a "
        "multiplicative factor")
    d_span = abs(diffs["MoS2"] / diffs["hBN"])
    r_span = ratios["MoS2"] / ratios["hBN"]
    assert abs(d_span / span - 1) < 0.2, (
        f"absolute errors differ by {d_span:.1f}x where phi differs by "
        f"{span:.1f}x; that is no longer multiplicative")
    assert abs(r_span - 1) < 0.02, (
        f"the ratios differ by {r_span:.4f}x, so a single factor no longer "
        f"describes both")


def test_every_bec_run_is_where_the_readers_look():
    """A BEC run that moves must not turn tests into skips.

    This is the failure this test exists for, and it already happened: five
    tests in `tests/test_born.py` hard-coded `examples/hBN/dft/BEC/`, the run
    moved to `examples/hBN/BEC/`, and the suite went from "1 skipped" to
    "6 skipped" while still reporting "passed". A skip is invisible in a
    pass/fail summary, so the only protection is to assert that every run on
    disk sits where every reader looks.
    """
    mod = _ana()
    found = {}
    for mat in sorted(os.listdir(EXAMPLES)):
        if not os.path.isdir(os.path.join(EXAMPLES, mat)):
            continue
        on_disk = [d for d in (os.path.join(EXAMPLES, mat, "BEC"),
                               os.path.join(EXAMPLES, mat, "dft", "BEC"))
                   if os.path.exists(os.path.join(d, "OUTCAR"))]
        if on_disk:
            found[mat] = on_disk
    if not found:
        pytest.skip("no BEC OUTCAR on disk; DFT output is not in the repository")
    for mat, dirs in found.items():
        assert mod._bec_outcar(mat) is not None, (
            f"{mat} has a BEC run at {dirs} that the analyser cannot find")
    # test_born.py resolves h-BN's independently; it must agree.
    if "hBN" in found:
        import importlib.util
        path = os.path.join(HERE, "tests", "test_born.py")
        spec = importlib.util.spec_from_file_location("_tb", path)
        tb = importlib.util.module_from_spec(spec)
        sys.modules["_tb"] = tb
        spec.loader.exec_module(tb)
        assert os.path.exists(tb.OUTCAR), (
            f"tests/test_born.py looks for {tb.OUTCAR}, which does not "
            f"exist, so its physics tests are skipping rather than running")
        assert os.path.samefile(tb.OUTCAR, mod._bec_outcar("hBN")), (
            "test_born.py and analyse_dft_sets.py disagree about which "
            "h-BN BEC run to read")


def _series_rows(flats):
    """Minimal rows for `_print_series`, varying only the plateau column."""
    return [dict(label=f"({i},0)", radius=0.7 + 0.1 * i, kappa=1.0,
                 dV=0.1, phi=0.2, phi_loc=0.2, flat=f, grid=1e-4, dxy=1e-7)
            for i, f in enumerate(flats)]


@pytest.mark.parametrize("flats,expect", [
    ([0.015, 0.004, 0.001], None),                 # a good set: silent
    ([0.54, 0.183, 0.04, 0.015, 0.004, 0.001], "note"),   # phosphorene zigzag
    ([1.40, 1.29, 0.795, 0.937, 0.064, 0.005], "!!"),     # ... and armchair
])
def test_a_set_with_no_potential_step_is_called_unresolved(capsys, flats,
                                                           expect):
    """An ill-defined observable must not be reported as a disagreement.

    The plateau column is the fraction of the potential step by which the
    vacuum region fails to be flat. Phosphorene's armchair set sits at
    79-140% on four of six tubes: there is no step there to measure, and its
    intercept is not a worse measurement of the armchair response but the
    absence of one. Without this gate the route printed "-341%" against the
    published value, which reads as a physics result.
    """
    mod = _ana()
    rows = _series_rows(flats)
    mod._print_series("test", None, rows, 0.2, 0.2, 0.0, 1e-5, 0.01)
    out = capsys.readouterr().out
    if expect is None:
        assert "plateau above" not in out and "not well defined" not in out, (
            f"a clean set was flagged:\n{out}")
    elif expect == "note":
        assert "plateau above" in out and "UNRESOLVED" not in out, (
            f"expected a note, not a refusal:\n{out}")
    else:
        assert "UNRESOLVED" in out, f"expected the refusal:\n{out}"


def test_the_published_split_is_looked_up_by_set_not_by_material():
    """Phosphorene's two directions must not be compared with each other.

    `CLAMPED_SETS["Phosphorene_armchair"]` carries `material="Phosphorene"`
    so that it finds the right directory and sheet. Resolving the *published*
    values through that same key compared the armchair set with the zigzag
    row -- `+0.2320` instead of `-0.0130`, a factor of 18 and the wrong sign
    -- and printed a confident "-86%" against a number that was never the
    right one.
    """
    mod = _ana()
    for name, cfg in mod.CLAMPED_SETS.items():
        material = cfg.get("material", name)
        if name in mod.PUBLISHED_SPLIT and material in mod.PUBLISHED_SPLIT:
            if name != material:
                assert mod.PUBLISHED_SPLIT[name] != mod.PUBLISHED_SPLIT[material], (
                    f"{name} and {material} have identical published splits; "
                    f"if that is right, drop one of the entries")
    # the specific confusion that happened
    zz = mod.PUBLISHED_SPLIT["Phosphorene"]
    ac = mod.PUBLISHED_SPLIT["Phosphorene_armchair"]
    # Not a sign test: in GGA both are positive. A factor of 6.7 is enough
    # for quoting one as the other to be a clear error.
    assert zz != ac and abs(zz[0] / ac[0]) > 4


# --------------------------------------------------------------------------
# the two transition-metal dichalcogenides, and their pre-registration
# --------------------------------------------------------------------------
NEW_TMDS = ("WSe2", "SnS2")


@pytest.mark.parametrize("name", NEW_TMDS)
@needs_script
def test_the_clamped_and_relaxed_sets_are_one_tube(gen, name):
    """Same tube, whatever the relaxed run starts from.

    `phi^LM = phi^total - phi^CI` is only a difference of flexoelectric terms
    if both runs are the same structure. The relaxed run's *starting point*
    is free -- the minimum it converges to does not depend on it -- so
    `nanotubes/POSCAR_NN.vasp` is allowed to be an MLIP pre-relaxation of the
    roll, which is what cuts DFT ionic steps. What is not allowed is for it
    to be a different tube:

    * byte-identical to the roll as generated, **or**
    * a recorded seeding -- `PROVENANCE.md` present, the cell bit-identical,
      the species and their order unchanged, the bond network still the flat
      sheet's, and no atom moved further than `MLIP_SEED_MAX_DR_NM`.

    Phosphorene's `(0,11)` fails every clause of the second branch: its
    relaxed run started 0.0081 nm off the roll with nothing recorded, and the
    tube had to be dropped from the decomposition because nobody could show
    it was the same geometry. The point is not that an offset is forbidden;
    it is that an unrecorded one is.
    """
    import tempfile
    import warnings

    import numpy as np
    import flexo2d as fx

    cfg = gen.MATERIALS[name]
    assert cfg.get("relaxed_set"), f"{name} no longer writes a relaxed set"
    root = os.path.join(EXAMPLES, name, "dft")
    ci = os.path.join(root, "nanotubes_CI")
    rel = os.path.join(root, cfg.get("relaxed", "nanotubes"))
    if not (os.path.isdir(ci) and os.path.isdir(rel)):
        pytest.skip(f"{name}: sets not generated")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, tubes, _ = gen.build(name, cfg)
    seeded = os.path.exists(os.path.join(rel, "PROVENANCE.md"))
    pbc = (False, False, True)
    center, shell, nbond = cfg["bond"]

    with tempfile.TemporaryDirectory() as tmp:
        fx.write_tube_poscars(tmp, tubes)
        for i, (_, chir) in enumerate(tubes):
            f = f"POSCAR_{i:02d}.vasp"
            fresh = open(os.path.join(tmp, f)).read()
            # the clamped-ion half is never anything but the roll
            why = poscar_difference(open(os.path.join(ci, f)).read(), fresh)
            assert why is None, (
                f"{name}/nanotubes_CI/{f} is not the rigid roll. The roll IS "
                f"the clamped-ion condition, so this set is never seeded and "
                f"never edited.\n  {why}")
            on_disk = open(os.path.join(rel, f)).read()
            if poscar_difference(on_disk, fresh) is None:
                continue
            assert seeded, (
                f"{name}/{os.path.basename(rel)}/{f} differs from the roll "
                f"and there is no PROVENANCE.md saying why. That is the "
                f"phosphorene (0,11) failure exactly: an unrecorded starting "
                f"geometry cannot be shown to be the same tube.")
            roll = fx.read_poscar(os.path.join(tmp, f), pbc=pbc)
            got = fx.read_poscar(os.path.join(rel, f), pbc=pbc)
            assert list(got.species) == list(roll.species), (
                f"{name}/{f}: the species or their order changed, so the "
                f"POTCAR would be wrong")
            dcell = float(np.abs(np.asarray(got.cell)
                                 - np.asarray(roll.cell)).max())
            assert dcell <= 1e-9, (
                f"{name}/{f}: the cell moved by {dcell:.2e} nm, so the tube's "
                f"vacuum or axial period is not the clamped-ion set's")
            inv = np.linalg.inv(roll.cell)
            d = (got.positions - roll.positions) @ inv
            d -= np.where(np.asarray(pbc)[None, :], np.round(d), 0.0)
            c = d @ roll.cell
            c -= c.mean(axis=0)
            dr = float(np.linalg.norm(c, axis=1).max())
            assert dr <= gen.MLIP_SEED_MAX_DR_NM, (
                f"{name}/{f}: an atom sits {dr:.4f} nm from the roll, over "
                f"the {gen.MLIP_SEED_MAX_DR_NM} nm bound")
            gap = gen.bond_range(got, center, shell, nbond)[2]
            assert gap > 1.15, (
                f"{name}/{f}: neighbour gap {gap:.3f}; the bond network is "
                f"no longer the flat sheet's, so this is a reconstruction "
                f"and not that tube relaxed")

    # Whatever the geometries, the only thing the two INCARs may differ in is
    # whether the ions move. PREC, ENCUT, EDIFF and ADDGRID must match, or
    # the subtraction carries the settings too -- which is the unquantified
    # gap inside h-BN's and MoS2's own decompositions.
    ion = {"NSW", "IBRION", "ISIF", "EDIFFG"}
    ta = _tags(open(os.path.join(ci, "INCAR")).read())
    tb = _tags(open(os.path.join(rel, "INCAR")).read())
    differ = {k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)}
    assert differ and differ <= ion, (
        f"{name}: the clamped-ion and relaxed INCARs differ in {differ}, "
        f"which is not confined to the ionic tags {ion}")
    assert tb["PREC"] == ta["PREC"] and tb["ENCUT"] == ta["ENCUT"]


@needs_script
def test_seeding_from_an_mlip_refuses_anything_but_the_same_tube(gen,
                                                                 tmp_path):
    """Run the seeder for real on MoS2's ORB geometries, then break them.

    MoS2 is the only material with MLIP-relaxed tubes and a complete DFT
    relaxed series on disk, so it is the one place the whole path can be
    exercised end to end. The gates matter more than the saving: this step
    overwrites the starting geometry of a calculation whose output is
    subtracted from another, and the failure it prevents has already happened
    once in this project.

    Each mutation below is a different way for the geometry to stop being
    that tube, and each must refuse the *whole material* rather than seed
    five of six.
    """
    import shutil
    import warnings

    src = os.path.join(EXAMPLES, "MoS2", "MLP_orb", "nanotubes")
    if not os.path.exists(os.path.join(src, "00.vasp", "CONTCAR")):
        pytest.skip("no MoS2 ORB geometries on disk")

    # a writable tree laid out the way the seeder expects
    root = tmp_path / "ex"
    (root / "MoS2" / "dft" / "nanotubes").mkdir(parents=True)
    shutil.copy(os.path.join(EXAMPLES, "MoS2", "POSCAR"), root / "MoS2")
    dst = root / "MoS2" / "MLP_orb" / "nanotubes"
    dst.mkdir(parents=True)
    n = len(gen.MATERIALS["MoS2"]["chiralities"])
    for i in range(n):
        (dst / f"{i:02d}.vasp").mkdir()
        shutil.copy(os.path.join(src, f"{i:02d}.vasp", "CONTCAR"),
                    dst / f"{i:02d}.vasp" / "CONTCAR")
    for f in ("summary.json",):
        p = os.path.join(src, f)
        if os.path.exists(p):
            shutil.copy(p, dst)

    cfg = dict(gen.MATERIALS["MoS2"])
    old_here = gen.HERE
    gen.HERE = str(root)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, tubes, _ = gen.build("MoS2", cfg)
        rel = root / "MoS2" / "dft" / "nanotubes"

        assert gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                          check=False), (
            "the real ORB geometries were refused; they pass every gate when "
            "measured by hand (max dr 0.035 nm, gap >= 1.53)")
        assert (rel / "PROVENANCE.md").exists(), "no provenance written"
        prov = (rel / "PROVENANCE.md").read_text()
        assert "NOT the rigid roll" in prov and "orb" in prov
        for i in range(n):
            assert (rel / f"POSCAR_{i:02d}.vasp").read_text() == open(
                os.path.join(src, f"{i:02d}.vasp", "CONTCAR")).read()

        good = (dst / "02.vasp" / "CONTCAR").read_text()

        def refuses(text, why, reason):
            """Refuse, write nothing, and refuse *for the stated reason*.

            Checking only the return value does not isolate the gates: a
            collapsed tube also moves its atoms a long way, so it trips the
            displacement bound too and the test would still pass with the
            bond-network check deleted. The refusal message is what says
            which gate fired.
            """
            (dst / "02.vasp" / "CONTCAR").write_text(text)
            before = (rel / "POSCAR_02.vasp").read_text()
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ok = gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                                check=False)
            (dst / "02.vasp" / "CONTCAR").write_text(good)
            said = buf.getvalue()
            assert ok is False, f"seeding accepted {why}"
            assert (rel / "POSCAR_02.vasp").read_text() == before, (
                f"seeding wrote something while refusing {why}")
            assert reason in said, (
                f"seeding refused {why} but not because of {reason!r} -- it "
                f"said:\n{said}\nso that gate is not what caught it and "
                f"may have been removed")

        # a free cell: changes the tube's vacuum and axial period
        lines = good.splitlines()
        scaled = list(lines)
        scaled[4] = "   0.0000000  0.0000000  3.2000000"
        refuses("\n".join(scaled) + "\n", "a changed cell", "the cell moved")

        # a collapsed tube: the bond network is no longer the sheet's
        collapsed = list(lines)
        head = 8 if lines[7].strip()[:1].upper() == "S" else 7
        for k in range(head + 1, len(collapsed)):
            if len(collapsed[k].split()) < 3:
                break
            x, y, z = (float(v) for v in collapsed[k].split()[:3])
            collapsed[k] = f"  {0.5 + 0.12 * (x - 0.5):.8f}  " \
                           f"{0.5 + 0.12 * (y - 0.5):.8f}  {z:.8f}"
        refuses("\n".join(collapsed) + "\n", "a collapsed tube",
                "bond network is no longer")

        # one atom thrown 0.3 nm: inside no basin, over the bound
        moved = list(lines)
        x, y, z = (float(v) for v in moved[head + 1].split()[:3])
        moved[head + 1] = f"  {x + 0.03:.8f}  {y + 0.03:.8f}  {z:.8f}"
        refuses("\n".join(moved) + "\n", "an atom moved past the bound",
                "over the")

        # the atoms regrouped by species. `flexo2d.mlip` records an
        # `atom_order.regrouped_by_species` flag precisely because a backend
        # can do this, and if it did, the POSCAR would list the same atoms in
        # a different order -- so index 7 in the clamped-ion run and index 7
        # in the relaxed run would be different atoms, the POTCAR order would
        # be wrong, and nothing would complain.
        swapped = list(lines)
        sp = swapped[5].split()
        cnt = swapped[6].split()
        swapped[5] = "  " + "  ".join(sp[::-1])
        swapped[6] = "  " + "  ".join(cnt[::-1])
        refuses("\n".join(swapped) + "\n", "the species regrouped",
                "species or their order changed")

        # a missing geometry: all or nothing, never a partial seed
        import contextlib
        import io
        shutil.move(str(dst / "03.vasp" / "CONTCAR"),
                    str(dst / "03.vasp" / "held"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                            check=False)
        assert ok is False, "seeding accepted a series with a geometry missing"
        assert "no " in buf.getvalue() and "03.vasp" in buf.getvalue(), (
            f"the missing geometry was not named in the refusal:\n"
            f"{buf.getvalue()}")
    finally:
        gen.HERE = old_here


def _published_ci(mod, name):
    """The published clamped-ion value a set is scored against.

    Resolved exactly as `clamped_route` resolves it -- by set name, falling
    back to the `material` the set belongs to. A test that only looked up
    the set name would miss every variant set (`*_armchair`,
    `*_relaxed_cell`), and missing it looks like a KeyError rather than like
    a wrong comparison, which is the lucky case.
    """
    mat = mod.CLAMPED_SETS.get(name, {}).get(
        "material", mod.RETIRED_SET_NAMES.get(name, name))
    split = mod.PUBLISHED_SPLIT.get(name, mod.PUBLISHED_SPLIT.get(mat))
    assert split is not None, f"{name}: no published value resolves"
    return split[0]


#: Sets whose hypotheses are the multiplicative/directional pair. The
#: re-rolls are not among them: their two outcomes are "the published value"
#: and "unchanged from what we already measured", which is a different
#: question and needs no factor.
FACTOR_SETS = ("WSe2", "SnS2")


@needs_script
def test_the_preregistered_predictions_are_arithmetic_not_typed(gen):
    """Every number in `PREREGISTERED` must be recomputable from the table.

    A prediction that can be retyped is not a prediction. Three candidate
    error laws have already died in this project because their numbers were
    on record before the run (residual strain, linear in `|Z*|`, a single
    common offset); the fourth is on record here, and this test is what
    stops it being quietly adjusted to whatever WSe2 and SnS2 report.

    So: `HETERO_FACTOR` must be the mean of the measured ratios of exactly
    the two materials in `HETERO_FACTOR_BASIS`, `CLAMPED_ERROR_PCT` must
    follow from `MEASURED_CI` against the published GGA values, and each
    hypothesis must be the published value times either that factor, its
    sign-flipped partner, or one.

    The basis is named explicitly rather than taken as "the heteropolar keys
    of `MEASURED_CI`", because WSe2 and SnS2 have since been measured and are
    heteropolar too. Deriving the factor from whatever is in the dict would
    make the predictions move when their own results were recorded -- which
    is the one failure a pre-registration cannot survive, and it would have
    happened silently.
    """
    mod = _ana()
    pub = {m: v[0] for m, v in mod.PUBLISHED_SPLIT.items()}
    pub_of = {name: _published_ci(mod, name) for name in mod.PREREGISTERED}

    # the recorded per-material errors are not independent data
    for mat, ci in mod.MEASURED_CI.items():
        want = 100 * (ci / pub[mat] - 1)
        assert mod.CLAMPED_ERROR_PCT[mat] == pytest.approx(want, abs=0.05), (
            f"{mat}: CLAMPED_ERROR_PCT says "
            f"{mod.CLAMPED_ERROR_PCT[mat]:+.1f}% but {ci:+.4f} against "
            f"{pub[mat]:+.4f} is {want:+.2f}%")

    # the factor is the mean of its declared basis, not a round number
    basis = list(mod.HETERO_FACTOR_BASIS)
    assert sorted(basis) == ["MoS2", "hBN"], (
        f"HETERO_FACTOR_BASIS is {basis}. It is frozen: PREREGISTERED was "
        f"computed from it before WSe2 and SnS2 ran.")
    for m in basis:
        assert m not in mod.SYMMETRY_ZERO_BORN, f"{m} is homopolar"
    mean = sum(mod.MEASURED_CI[m] / pub[m] for m in basis) / len(basis)
    assert mod.HETERO_FACTOR == pytest.approx(mean, abs=5e-6), (
        f"HETERO_FACTOR = {mod.HETERO_FACTOR} but the two ratios it is the "
        f"mean of average {mean:.6f}")
    # And the predictions must still be the ones that were recorded, now
    # that the results they were predicting are in the same file.
    for name, pre in mod.PREREGISTERED.items():
        got = mod.MEASURED_CI.get(name)
        if got is None:
            continue
        mat = mod.CLAMPED_SETS.get(name, {}).get(
        "material", mod.RETIRED_SET_NAMES.get(name, name))
        # The published value and this material's own earlier measurement
        # are both legitimate predictions; anything else matching the result
        # exactly means it was retyped after the fact.
        legit = {round(pub_of[name], 4)}
        if name != mat and mat in mod.MEASURED_CI:
            legit.add(round(mod.MEASURED_CI[mat], 4))
        assert not any(round(v, 4) == round(got, 4)
                       for v, _ in pre["hypotheses"]
                       if round(v, 4) not in legit), (
            f"{name}: a hypothesis now equals the measured {got:+.4f} and is "
            f"not simply the published value. A prediction that matches the "
            f"result exactly has been retyped.")

    f = mod.HETERO_FACTOR
    for name, pre in mod.PREREGISTERED.items():
        p = pub_of[name]
        mat = mod.CLAMPED_SETS.get(name, {}).get(
        "material", mod.RETIRED_SET_NAMES.get(name, name))
        # A re-roll's "nothing changed" branch is this material's own
        # recorded measurement, which is data and not a free parameter.
        status_quo = mod.MEASURED_CI.get(mat)
        # multiplicative: magnitude 9.2 % larger, sign preserved.
        # directional: phi pushed toward negative by 9.2 % of |phi|. For a
        # negative phi these coincide, which is exactly why SnS2 is worth
        # running and why WSe2 cannot settle it.
        allowed = {round(f * p, 4), round(p - (f - 1) * abs(p), 4),
                   round(p, 4)}
        if status_quo is not None and name != mat:
            allowed.add(round(status_quo, 4))
        for val, label in pre["hypotheses"]:
            assert round(val, 4) in allowed, (
                f"{name}: the hypothesis {val:+.4f} ({label.split(':')[0]}) "
                f"is not {p:+.4f} times the factor, its partner, or one -- "
                f"allowed {sorted(allowed)}. A hand-entered prediction is "
                f"not a prediction.")


@needs_script
def test_only_sns2_can_separate_the_multiplicative_from_the_directional(gen):
    """The reason there are two new materials and not one.

    On a negative `phi^CI` "our magnitude is 9.2 % too large" and "`phi` is
    pushed 9.2 % toward negative" are the *same number*, so h-BN, MoS2 and
    WSe2 cannot tell them apart however well they are measured. SnS2's
    published `phi^CI` is `+0.1763`, the only positive one, and there the two
    predictions are `+0.1925` and `+0.1601` -- 20 % apart, against the
    0.4-2.9 % that this package's two observables disagree by on one SCF.

    If this test fails because the two have come within the scatter, SnS2 has
    stopped being the discriminating run and saying it is one is wrong.
    """
    mod = _ana()
    f = mod.HETERO_FACTOR
    gaps = {}
    for name in FACTOR_SETS:
        assert name in mod.PREREGISTERED, f"{name} is no longer pre-registered"
        p = _published_ci(mod, name)
        mult, direc = f * p, p - (f - 1) * abs(p)
        gaps[name] = abs(mult - direc) / abs(p)
    assert gaps["WSe2"] < 1e-9, (
        f"WSe2's two hypotheses now differ by {100 * gaps['WSe2']:.1f}% of "
        f"phi; its published value must have changed sign")
    assert len(mod.PREREGISTERED["WSe2"]["hypotheses"]) == 2, (
        "WSe2 lists a hypothesis it cannot test")
    assert gaps["SnS2"] > 0.15, (
        f"SnS2's two hypotheses differ by only {100 * gaps['SnS2']:.1f}% of "
        f"phi, which is no longer outside this package's scatter")
    assert len(mod.PREREGISTERED["SnS2"]["hypotheses"]) == 3, (
        "SnS2's third hypothesis -- that the excess needs sigma_h, which 1T "
        "does not have -- has gone")


@pytest.mark.parametrize("name", NEW_TMDS)
@needs_script
def test_the_new_series_match_mos2s_curvature_range(gen, name):
    """`h/R`, not `R` and not `n`, is what has to be matched.

    What the `kappa -> 0` extrapolation has to undo is the sublattice strain
    the roll imposes, which is `h/R` -- so two series are comparably hard to
    extrapolate when their `h/R` ranges agree, whatever their radii. WSe2 is
    therefore given MoS2's own `n` (its `a` is only 4 % larger), and SnS2 is
    not: at `a = 3.70 A`, 16 % longer, MoS2's `n` would give a milder
    `12.1 % .. 6.0 %` on larger cells, which would make a disagreement
    unreadable -- a milder range extrapolates better for a reason that has
    nothing to do with the material.
    """
    import warnings
    import flexo2d as fx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = {}
        for m in ("MoS2", name):
            cfg = gen.MATERIALS[m]
            sheet = fx.prepare_sheet(
                fx.read_poscar(os.path.join(EXAMPLES, cfg["poscar"])))
            h = 0.5 * float(sheet.positions[:, 2].max()
                            - sheet.positions[:, 2].min())
            tubes = fx.tube_series(sheet, cfg["chiralities"], vacuum=1.0)
            ref[m] = [h / c.radius for _, c in tubes]
    a, b = ref["MoS2"], ref[name]
    assert len(a) == len(b) == 6
    for end, label in ((0, "tightest"), (-1, "widest")):
        rel = b[end] / a[end]
        assert 0.9 < rel < 1.1, (
            f"{name}'s {label} tube is at h/R = {b[end]:.3%} against MoS2's "
            f"{a[end]:.3%}, a factor of {rel:.2f}. Beyond 10 % the two "
            f"series are not equally hard to extrapolate and the comparison "
            f"carries that difference.")


@pytest.mark.parametrize("name", NEW_TMDS)
@needs_script
def test_the_lattice_bracket_is_sized_for_a_readable_energy(gen, name):
    """A scan nobody can read is queue time, not a measurement.

    The energy route is the Pulay-free one, so it is the one that has to
    resolve. A biaxial scan varies as `u = (1/2) C (da/a)^2 A`, so matching
    the readable signal across materials needs `da ~ a / sqrt(C A)` -- not a
    fixed `da`, and not a fixed strain. Against MoS2's finished scan, whose
    +-0.018 A spans about 1.5 meV, SnS2 is the soft one (`C ~ 100` N/m
    against 173) on the largest cell and needs the widest bracket.

    The same argument already widened phosphorene's armchair axis by 2.0x
    within one material; this is it applied between materials.
    """
    import math
    mod = _ana()
    spans = {}
    for m in ("MoS2", name):
        cfg = gen.MATERIALS[m]
        a0, cell, a_list, _ = gen.lattice_cells(
            m, os.path.join(EXAMPLES, cfg["poscar"]), None)
        area = abs(cell[0][0] * cell[1][1] - cell[0][1] * cell[1][0]) * 1e-20
        c = mod.STIFFNESS_2D[(m, None)]
        eps = (max(a_list) - a0) / a0
        spans[m] = 0.5 * c * eps ** 2 * area / 1.602176634e-19 * 1e3  # meV
        assert eps < 0.01, (
            f"{m}: the bracket reaches {eps:.3%} strain, outside the range "
            f"a harmonic fit should be trusted over")
    rel = spans[name] / spans["MoS2"]
    assert 0.75 < rel < 1.35, (
        f"{name}'s scan spans {spans[name]:.2f} meV against MoS2's "
        f"{spans['MoS2']:.2f} meV, a factor of {rel:.2f}. Resize the "
        f"bracket in LATTICE_OFFSETS_BY_AXIS: at a fixed strain a soft or "
        f"small cell gives proportionally less signal.")
    assert math.isfinite(rel)


@pytest.mark.parametrize("name", NEW_TMDS)
def test_the_new_sheets_are_the_published_structures(name):
    """Same allotrope, and PBE-over-LDA by the expected small amount.

    The reference's supplement Table 2 gives relaxed LDA structures. Ours are
    PBE, which should sit a couple of per cent above in `a` and about one in
    `h` -- and that is the signature to check, because the failure that
    matters is not a slightly different lattice constant, it is the wrong
    polytype. 1H and 1T have the same formula, the same hexagonal cell and
    three atoms; they differ only in where the chalcogens sit, which is
    exactly what a structure taken from the wrong source would get wrong.
    """
    import math
    published = {"WSe2": (3.246, 1.664), "SnS2": (3.618, 1.468)}
    path = os.path.join(EXAMPLES, name, "POSCAR")
    if not os.path.exists(path):
        pytest.skip(f"no {name}/POSCAR")
    lines = open(path).read().splitlines()
    scale = float(lines[1].split()[0])
    cell = [[scale * float(v) for v in lines[2 + k].split()[:3]]
            for k in range(3)]
    a = math.hypot(*cell[0][:2])
    b = math.hypot(*cell[1][:2])
    counts = [int(v) for v in lines[6].split()]
    assert sum(counts) == 3 and counts == [1, 2], (
        f"{name}: {counts} atoms, not one metal and two chalcogens")
    assert a == pytest.approx(b, rel=1e-9), (
        f"{name}: a = {a:.6f} but b = {b:.6f}; both polytypes are hexagonal, "
        f"so an inequality here means the cell is not the primitive one")
    mode = 7 if lines[7].strip()[:1].upper() in "DC" else 8
    z = sorted(float(lines[mode + 1 + i].split()[2]) * cell[2][2]
               for i in range(3))
    assert z[1] == pytest.approx(0.5 * (z[0] + z[2]), abs=1e-6), (
        f"{name}: the metal plane is not midway between the chalcogens, so "
        f"the rigid roll's neutral surface would not be the mid-plane")
    h = 0.5 * (z[2] - z[0])
    a_pub, h_pub = published[name]
    da, dh = a / a_pub - 1, h / h_pub - 1
    assert 0.005 < da < 0.045, (
        f"{name}: a = {a:.4f} A is {da:+.2%} on the published LDA "
        f"{a_pub} A. PBE over LDA should be a couple of per cent; well "
        f"outside that means a different structure, not a different "
        f"functional.")
    assert -0.01 < dh < 0.035, (
        f"{name}: h = {h:.4f} A is {dh:+.2%} on the published LDA {h_pub} A")


def test_the_bec_inputs_are_what_the_finished_runs_used(gen):
    """Measured the same way as h-BN's and MoS2's, not a better way.

    The Born charge is the one structural property that sorts the clamped-ion
    errors -- `Z* = 0` exactly for the two sheets at -1.1 % and +1.5 %,
    nonzero for the two at +9.2 % -- so adding materials to that table means
    adding charges measured identically. `write_bec` therefore reproduces the
    two finished runs' own INCAR and KPOINTS byte-for-byte rather than an
    improved version, and this is the assertion that keeps it that way.
    """
    seen = 0
    for mat in ("hBN", "MoS2"):
        d = os.path.join(EXAMPLES, mat, "BEC")
        if not os.path.exists(os.path.join(d, "OUTCAR")):
            continue
        seen += 1
        assert open(os.path.join(d, "INCAR")).read() == gen.INCAR_BEC, (
            f"{mat}/BEC/INCAR is not what write_bec writes, so the new "
            f"materials' charges would not be comparable with it")
        assert open(os.path.join(d, "KPOINTS")).read() == gen.KPOINTS_BEC
        # The charges belong to a geometry, and which geometry must be
        # stated. Where the finished run predates the current sheet the
        # config has to say so -- `bec_sheet` -- because a reader comparing
        # Z* across materials otherwise assumes they are all at their own
        # equilibrium, and for these two that stopped being true when their
        # sheets were re-relaxed. Whether Z* moves with `a` is open here:
        # h-BN's phi^LM shifted 2.6 % between sheets while its dipole-active
        # geometry shifted under 1 %, which leaves dZ*/da as the residual.
        here = open(os.path.join(d, "POSCAR")).read()
        sheet = open(os.path.join(EXAMPLES, mat, "POSCAR")).read()
        stale = gen.MATERIALS[mat].get("bec_sheet")
        if here == sheet:
            assert not stale, (
                f"{mat} declares bec_sheet={stale!r} but BEC/POSCAR IS the "
                f"current sheet, so the declaration is stale and understates "
                f"the run")
        else:
            assert stale, (
                f"{mat}/BEC/POSCAR is not the sheet file and nothing says "
                f"so, so the charges silently belong to another geometry")
            import re as _re
            import numpy as _np
            import flexo2d as _fx
            want = float(_re.search(r"a = ([\d.]+) A", stale).group(1))
            got = 10 * float(_np.linalg.norm(_fx.read_poscar(
                os.path.join(d, "POSCAR")).cell[0]))
            assert got == pytest.approx(want, abs=5e-4), (
                f"{mat} declares its BEC run is at a = {want:.4f} A but "
                f"BEC/POSCAR is at {got:.4f} A")
    if not seen:
        pytest.skip("no finished BEC run to compare against")
    assert "LEPSILON = .TRUE." in gen.INCAR_BEC


@needs_script
def test_the_relaxed_runs_are_one_calculation_across_the_series(gen):
    """Every tube of a relaxed series must have run at the same settings.

    This replaces a test that pinned a defect instead of forbidding it. The
    MoS2 relaxed series that these sets superseded ran tubes 02-05 at
    `EDIFF = 1E-05` against `1E-06` for 00-01, and tube 05 at `1 1 3` against
    `1 1 7` -- so `drop_relaxed=(5,)` was live, the fit had five points
    instead of six, and the justification on record was itself wrong for a
    while (it blamed the EDIFF, which was not unique to the dropped tube).

    A `phi` fitted across a series is one measurement, so a setting that
    varies along it is a second variable in the fit. The series now on disk
    is uniform, `drop_relaxed` is gone, and this asserts the uniformity
    directly rather than recording which tubes broke it. A per-tube record
    cannot catch the next variation; this can.
    """
    import re
    for mat in ("hBN", "MoS2", "WSe2", "SnS2"):
        base = os.path.join(EXAMPLES, mat, "dft", "nanotubes")
        if not os.path.isdir(base):
            continue
        seen = {}
        for i in range(8):
            p = os.path.join(base, f"{i:02d}.vasp", "OUTCAR")
            if not os.path.exists(p):
                continue
            text = open(p, errors="ignore").read(400_000)
            m = re.search(r"EDIFF\s*=\s*(\S+)", text)
            k = re.search(r"NKPTS\s*=\s*(\d+)", text)
            pr = re.search(r"PREC\s*=\s*(\S+)", text)
            seen[i] = (m.group(1) if m else "?",
                       int(k.group(1)) if k else -1,
                       (pr.group(1) if pr else "?").lower())
        if len(seen) < 2:
            continue
        for field, idx in (("EDIFF", 0), ("NKPTS", 1), ("PREC", 2)):
            vals = {i: v[idx] for i, v in seen.items()}
            assert len(set(vals.values())) == 1, (
                f"{mat}'s relaxed series does not share one {field}: "
                f"{vals}. A phi fitted across it would be fitting that too, "
                f"and the fix is to re-run the odd tube, not to drop it.")
        # and the clamped-ion half must share the same settings, since the
        # two are subtracted
        ci = os.path.join(EXAMPLES, mat, "dft", "nanotubes_CI", "00.vasp",
                          "OUTCAR")
        if os.path.exists(ci):
            text = open(ci, errors="ignore").read(400_000)
            kci = re.search(r"NKPTS\s*=\s*(\d+)", text)
            assert kci and int(kci.group(1)) == next(iter(seen.values()))[1], (
                f"{mat}: the clamped-ion runs used "
                f"{kci.group(1) if kci else '?'} irreducible k-points and "
                f"the relaxed ones {next(iter(seen.values()))[1]}, so their "
                f"difference is not phi^LM")
        # `drop_relaxed` must be gone wherever the series is uniform
        ana = _ana()
        assert not ana.CLAMPED_SETS.get(mat, {}).get("drop_relaxed"), (
            f"{mat}'s relaxed series is uniform but drop_relaxed is still "
            f"live, so a good tube is being thrown away")


@pytest.mark.parametrize("mat,expect", sorted({"hBN": 0.53, "MoS2": 0.97}.items()))
def test_the_mlip_start_is_closer_to_the_dft_minimum_than_the_roll(mat, expect):
    """The measurement the whole seeding idea rests on.

    An MLIP pre-relaxation can only save time if it lands *closer* to the DFT
    minimum than the rigid roll does. If it lands further away it costs ionic
    steps outright, and nothing about the idea being plausible would reveal
    that.

    The rigid roll is `dft/nanotubes_CI/POSCAR_NN.vasp` -- the clamped-ion
    half runs the roll untouched, which is what makes it the clamped-ion
    condition. It is emphatically NOT `dft/nanotubes/POSCAR_NN.vasp`: those
    are the MLIP-seeded starts, so reading the roll from there compares the
    MLIP against itself and the test passes on a tie.

    Measured, over all six tubes of each material:

        MoS2   roll 0.1433-0.3003 A   ORB 0.0039-0.0088 A   97 % closed
        hBN    roll 0.0148-0.0233 A   ORB 0.0036-0.0148 A   53 % closed

    Closing distance is not the same as saving wall time, and the two
    materials disagree about whether the seeding paid: MoS2 (12,12) took 10
    ionic steps seeded against 52 from the roll, a 4.8x saving, while h-BN
    (10,10) took 24 against 14, a 1.7x COST. h-BN's rolls start an order of
    magnitude closer to begin with -- 0.015-0.023 A against MoS2's
    0.14-0.30 A -- so there is little for a seed to win, and its tube 05 is
    a dead heat (0.1 % closed). Do not read the 53 % as an endorsement.
    """
    import numpy as np
    import flexo2d as fx

    pbc = (False, False, True)
    base = os.path.join(EXAMPLES, mat)
    orb = os.path.join(base, "MLP_orb", "nanotubes")
    if not os.path.exists(os.path.join(orb, "00.vasp", "CONTCAR")):
        pytest.skip(f"no {mat} ORB geometries on disk")

    def resid(a, b, cell):
        """rms displacement in nm, with the rigid-body shift taken out."""
        d = (b.positions - a.positions) @ np.linalg.inv(cell)
        d -= np.where(np.asarray(pbc)[None, :], np.round(d), 0.0)
        c = d @ cell
        c -= c.mean(axis=0)
        return float(np.sqrt((np.linalg.norm(c, axis=1) ** 2).mean()))

    closed, n = [], 0
    for i in range(6):
        roll_p = os.path.join(base, "dft", "nanotubes_CI",
                              f"POSCAR_{i:02d}.vasp")
        dft_p = os.path.join(base, "dft", "nanotubes", f"{i:02d}.vasp",
                             "CONTCAR")
        ml_p = os.path.join(orb, f"{i:02d}.vasp", "CONTCAR")
        if not all(os.path.exists(p) for p in (roll_p, dft_p, ml_p)):
            continue
        n += 1
        roll = fx.read_poscar(roll_p, pbc=pbc)
        dft = fx.read_poscar(dft_p, pbc=pbc)
        ml = fx.read_poscar(ml_p, pbc=pbc)
        # the three must be the same tube, or the rms below is meaningless
        assert roll.n_atoms == dft.n_atoms == ml.n_atoms, (
            f"{mat} tube {i:02d}: roll has {roll.n_atoms} atoms, the DFT "
            f"minimum {dft.n_atoms} and the ORB geometry {ml.n_atoms}, so "
            f"they are not the same tube and no displacement between them "
            f"means anything")
        from_roll = resid(roll, dft, roll.cell)
        from_mlip = resid(ml, dft, roll.cell)
        assert from_mlip <= from_roll, (
            f"{mat} tube {i:02d}: ORB sits {from_mlip * 10:.4f} A from the "
            f"DFT minimum where the rigid roll sits {from_roll * 10:.4f} A. "
            f"Seeding from it would COST ionic steps, not save them.")
        closed.append(1 - from_mlip / from_roll)
    if n < 3:
        pytest.skip(f"too few {mat} tubes on disk to measure")
    mean = sum(closed) / len(closed)
    assert abs(mean - expect) < 0.10, (
        f"{mat}: ORB closes {mean:.0%} of the roll-to-DFT gap where "
        f"{expect:.0%} is on record. The seeding's value has moved; re-time "
        f"a tube before trusting the saving quoted in docs/validation.md.")


def test_the_sheet_gates_reference_is_the_sheet_on_disk():
    """`DFT_SHEET_H_NM` must be measured from the POSCARs, not typed beside
    them.

    The gate in `validate_mlip.py --sheet` is the only check available on a
    material whose tubes have not been run, and it is what stands between a
    model that does not know tungsten and twelve queued DFT relaxations. Its
    reference values are therefore worth no more than their agreement with
    the structures they claim to describe -- and a stale one would make the
    gate pass for the wrong reason, which is worse than not having it.
    """
    import importlib.util
    import warnings

    import numpy as np
    import flexo2d as fx

    path = os.path.join(EXAMPLES, "validate_mlip.py")
    if not os.path.exists(path):
        pytest.skip("no validate_mlip.py")
    spec = importlib.util.spec_from_file_location("_vm", path)
    vm = importlib.util.module_from_spec(spec)
    sys.modules["_vm"] = vm
    spec.loader.exec_module(vm)

    seen = 0
    for name, want in vm.DFT_SHEET_H_NM.items():
        cfg = vm.MATERIALS.get(name)
        if cfg is None:
            continue
        p = os.path.join(EXAMPLES, cfg["poscar"])
        if not os.path.exists(p):
            continue
        seen += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = fx.prepare_sheet(fx.read_poscar(p, pbc=vm.SLAB_PBC))
        got = 0.5 * float(np.ptp(st.positions[:, 2]))
        assert got == pytest.approx(want, abs=5e-6), (
            f"{name}: the gate expects h = {want:.6f} nm but "
            f"{cfg['poscar']} is at {got:.6f} nm. The gate would then be "
            f"scoring the model against a structure nobody computed.")
    assert seen >= 3, f"only {seen} sheets checked"


def test_an_mlip_set_runs_without_a_dft_reference():
    """A material with no DFT tubes is exactly when this is most useful.

    `load_set` returned None whenever a run directory was missing, which
    conflated two different situations: no *inputs* to relax, and no *DFT
    output* to compare against. The second is the normal state of a material
    whose tubes have not been run -- and it is the state in which an MLIP
    relaxation is the whole point, because its output is the starting
    geometry for that DFT. So WSe2 and SnS2 were skipped with "no DFT output
    under nanotubes, skipping" and nothing was written.

    A skip that reads as a deliberate decision is the worst kind: the run
    exits 0, prints a reasonable sentence, and does not do the one thing it
    was invoked for.
    """
    import importlib.util
    import warnings

    path = os.path.join(EXAMPLES, "validate_mlip.py")
    if not os.path.exists(path):
        pytest.skip("no validate_mlip.py")
    spec = importlib.util.spec_from_file_location("_vm2", path)
    vm = importlib.util.module_from_spec(spec)
    sys.modules["_vm2"] = vm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec.loader.exec_module(vm)

    seen = {"with": 0, "without": 0}
    for mat in sorted(vm.MATERIALS):
        base = os.path.join(EXAMPLES, mat, "dft")
        pack = vm.load_set(base, "nanotubes", 6, vm.TUBE_PBC)
        if pack is None:
            continue
        ins, dft, es = pack
        assert ins, f"{mat}: inputs present but load_set returned none"
        if dft is None:
            seen["without"] += 1
            assert es is None, (
                f"{mat}: no reference geometries but energies came back "
                f"anyway, so the two are not kept in step")
        else:
            seen["with"] += 1
            assert len(dft) == len(ins) == len(es), (
                f"{mat}: {len(ins)} inputs against {len(dft)} references -- "
                f"a partial reference makes the comparison table about a "
                f"different set of tubes than the relaxation above it")
    if not seen["with"]:
        pytest.skip("no DFT tube output on disk; it is not in the repository")
    assert seen["with"] >= 1, (
        "no material resolves its DFT references any more, so the "
        "comparison path is dead")
    assert seen["without"] >= 1, (
        "every material now has a DFT reference, so this test no longer "
        "covers the case it exists for -- point it at a fresh material")


@needs_script
def test_seeding_also_writes_the_roll_control(gen, tmp_path):
    """The control must be written, not suggested.

    Seeding is safe if and only if the DFT finds the same minimum from either
    start. That is the one risk the four pre-write gates do not cover: they
    all compare the MLIP geometry with the roll, and a geometry can pass
    every one of them and still sit in a different basin -- whereupon the DFT
    relaxes faithfully into it, converges, and reports a flexovoltage for a
    structure the reference never computed.

    A control that has to be remembered is a control that does not happen, so
    seeding writes it. It must be the same INCAR and k-mesh as the seeded
    series -- a control run at different settings answers a different
    question -- and its POSCAR must be the rigid roll.
    """
    import shutil
    import tempfile
    import warnings

    import flexo2d as fx

    src = os.path.join(EXAMPLES, "MoS2", "MLP_orb", "nanotubes")
    if not os.path.exists(os.path.join(src, "00.vasp", "CONTCAR")):
        pytest.skip("no MoS2 ORB geometries on disk")
    root = tmp_path / "ex"
    (root / "MoS2" / "dft" / "nanotubes").mkdir(parents=True)
    shutil.copy(os.path.join(EXAMPLES, "MoS2", "POSCAR"), root / "MoS2")
    dst = root / "MoS2" / "MLP_orb" / "nanotubes"
    dst.mkdir(parents=True)
    n = len(gen.MATERIALS["MoS2"]["chiralities"])
    for i in range(n):
        (dst / f"{i:02d}.vasp").mkdir()
        shutil.copy(os.path.join(src, f"{i:02d}.vasp", "CONTCAR"),
                    dst / f"{i:02d}.vasp" / "CONTCAR")

    cfg = dict(gen.MATERIALS["MoS2"])
    old = gen.HERE
    gen.HERE = str(root)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheet, tubes, h = gen.build("MoS2", cfg)
        # the real sequence: write the relaxed set from the rolls, then seed
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        assert gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                          check=False)
        ctrl = root / "MoS2" / "dft" / "nanotubes_roll_control"
        rel = root / "MoS2" / "dft" / "nanotubes"
        i = gen.ROLL_CONTROL_INDEX
        f = f"POSCAR_{i:02d}.vasp"
        assert (ctrl / f).exists(), "seeding wrote no rigid-roll control"
        # it is the roll, byte for byte
        with tempfile.TemporaryDirectory() as tmp:
            fx.write_tube_poscars(tmp, [tubes[i]])
            assert (ctrl / f).read_text() == open(
                os.path.join(tmp, "POSCAR_00.vasp")).read(), (
                "the control is not the rigid roll, so it controls nothing")
        # and it is NOT what the seeded series starts from
        assert (ctrl / f).read_text() != (rel / f).read_text(), (
            "the control and the seeded run start from the same geometry, so "
            "comparing them cannot detect a different basin")
        # same settings, or it answers a different question
        assert (ctrl / "INCAR").read_text() == (rel / "INCAR").read_text(), (
            "the control's INCAR differs from the seeded series', so a "
            "disagreement between their CONTCARs would be ambiguous")
        assert (ctrl / "KPOINTS").read_text() == (rel / "KPOINTS").read_text()
        man = (ctrl / "MANIFEST.md").read_text()
        assert "rigid" in man and "basin" in man
        # it must say what to do if the control fails, not just that it might
        assert "void" in man and "--force" in man, (
            "the control's manifest does not say what to do when it fails, "
            "which is the only moment anybody will read it")

        # And the recovery it promises has to work *in the situation it is
        # promised for*: the control has failed, so the seeded runs have
        # already finished. That is when `_commit` refuses to rewrite inputs
        # -- deliberately, because rewriting a finished run's inputs
        # misrepresents what was run -- and it is the only case where
        # `--force` is doing anything. Testing it on an empty directory would
        # pass without `--force` at all and prove nothing.
        (rel / "00.vasp").mkdir()
        (rel / "00.vasp" / "OUTCAR").write_text("a finished run\n")
        seeded_text = (rel / "POSCAR_00.vasp").read_text()
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        assert (rel / "POSCAR_00.vasp").read_text() == seeded_text, (
            "a plain regeneration rewrote the inputs of a finished run; that "
            "guard is what makes the input files a record of what was run")
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False, force=True)
        with tempfile.TemporaryDirectory() as tmp:
            fx.write_tube_poscars(tmp, tubes)
            for k in range(n):
                f_k = f"POSCAR_{k:02d}.vasp"
                assert (rel / f_k).read_text() == open(
                    os.path.join(tmp, f_k)).read(), (
                    f"--force did not restore {f_k} to the rigid roll, so "
                    f"the recovery the control's manifest promises does not "
                    f"work -- and it is promised at the one moment nobody "
                    f"can afford to find that out")
    finally:
        gen.HERE = old


def _metal_neighbours(st, metal, k=6):
    """Per-atom `(distance in A, |dz|/|dr|)` for the `k` nearest metal
    neighbours.

    Only the axial direction is periodic -- a tube is finite in the other
    two, and wrapping there would pair an atom with its own image across the
    vacuum.
    """
    import numpy as np
    sp = np.asarray(st.species)
    p = st.positions[np.nonzero(sp == metal)[0]]
    vs = []
    for s in (-1, 0, 1):
        v = p[None] + np.array((0, 0, s)) @ st.cell - p[:, None]
        if s == 0:
            v = v.copy()
            np.einsum("iij->ij", v)[...] = np.inf
        vs.append(v)
    v = np.concatenate(vs, axis=1)
    d = np.linalg.norm(v, axis=2)
    order = np.argsort(d, axis=1)[:, :k]
    d = np.take_along_axis(d, order, axis=1)
    dz = np.abs(np.take_along_axis(v[:, :, 2], order, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = dz / d
    return d * 10, frac


def _dimerization(st, metal):
    """How split the off-axis metal shell is, relative to the axial split.

    On an armchair tube the six metal neighbours already divide 2 + 4 in the
    *rigid roll*, and that is geometry, not chemistry: the two along the tube
    axis keep the flat sheet's distance because the axial period is
    unchanged, while the four off-axis ones are foreshortened by the chord
    against the arc. So the 2 + 4 split is not evidence of anything.

    A Peierls-type dimerization -- 1T to 1T' -- splits the *off-axis four*
    among themselves. This returns the spread within that shell as a
    fraction of the 2-against-4 gap: near zero for a plain roll or a plain
    relaxation, of order one for a dimerized structure.

    The axial pair is identified **by direction**, not by being the nearest
    or the furthest. Sorting by distance and taking the first two gets it
    backwards in the rigid roll, where the axial pair is the *longer* of the
    two shells, and right after relaxation, where it is the shorter -- so a
    distance-ordered version of this returns nonsense on exactly half its
    inputs while looking plausible on the other half.
    """
    import numpy as np
    d, frac = _metal_neighbours(st, metal)
    ax = frac > 0.9
    if not np.all(ax.sum(axis=1) == 2):
        raise AssertionError(
            f"expected 2 axial metal neighbours per atom, got "
            f"{sorted(set(ax.sum(axis=1).tolist()))}; this is not an "
            f"armchair tube of a triangular metal sublattice")
    # The invariant lives here rather than in a caller's threshold, because
    # the whole result depends on it and a bound the data sits far from
    # cannot notice being loosened. Whatever selects the axial pair, the
    # atoms it selects must actually lie along the axis.
    if float(np.min(frac[ax])) < 0.9 or float(np.max(frac[~ax])) >= 0.9:
        raise AssertionError(
            f"the shell taken as axial has |dz|/|dr| down to "
            f"{float(np.min(frac[ax])):.3f} while the off-axis shell reaches "
            f"{float(np.max(frac[~ax])):.3f}; the two have been mixed up, "
            f"and every number derived from them is meaningless")
    axial = np.where(ax, d, np.nan)
    off = np.where(ax, np.nan, d)
    gap = float(np.nanmean(off) - np.nanmean(axial))
    within = float(np.nanmax(np.nanmax(off, axis=1) - np.nanmin(off, axis=1)))
    return within / abs(gap) if gap else float("inf")


def test_the_mlip_did_not_turn_1t_sns2_into_1t_prime():
    """The one material-specific risk in seeding from an MLIP.

    SnS2 is octahedral, and 1T' -- a dimerized distortion of 1T -- is a real
    structure, not a numerical accident. If ORB nudged the tube toward it,
    the DFT would relax faithfully into that basin, converge cleanly, and
    report a flexovoltage for a structure the reference never computed.
    Nothing in the convergence log would look wrong.

    The test is the off-axis metal shell, not the spread of all six: the
    2 + 4 split is present in the rigid roll itself and is pure curvature
    geometry. MoS2 and WSe2 are carried along as negative controls -- they
    are 1H, where dimerization is not available, so whatever they do is by
    definition not it -- and a synthetic dimerized structure is the positive
    control, without which this test would pass on a metric that cannot
    detect anything.

    Calibration, on the tightest SnS2 tube: the metric is linear in the
    dimerization amplitude and reads 0.39 at 0.03 A of alternating axial
    displacement, 1.87 at 0.15 A. A real 1T' distortion is 0.2-0.4 A. The
    ORB geometry reads **0.0103**, so the margin is not marginal.

    `LIMIT` both bounds the data and gates the positive control, so that
    loosening it breaks the control rather than silently widening the test.
    A threshold nothing sits near cannot otherwise notice being moved.
    """
    LIMIT = 0.1
    import numpy as np
    import flexo2d as fx

    pbc = (False, False, True)
    got = {}
    for mat, metal in (("SnS2", "Sn"), ("WSe2", "W"), ("MoS2", "Mo")):
        p = os.path.join(EXAMPLES, mat, "MLP_orb", "nanotubes", "00.vasp",
                         "CONTCAR")
        roll_p = os.path.join(EXAMPLES, mat, "dft", "nanotubes_CI",
                              "POSCAR_00.vasp")
        if not (os.path.exists(p) and os.path.exists(roll_p)):
            continue
        roll = fx.read_poscar(roll_p, pbc=pbc)
        orb = fx.read_poscar(p, pbc=pbc)
        got[mat] = (_dimerization(roll, metal), _dimerization(orb, metal),
                    orb, metal)

    if "SnS2" not in got:
        pytest.skip("no SnS2 ORB geometry on disk")

    # positive control first: the metric must detect a dimerization at all
    st = got["SnS2"][2]
    pos = np.array(st.positions, dtype=float)
    sp = np.asarray(st.species)
    idx = np.nonzero(sp == "Sn")[0]
    pos[idx[::2], 2] += 0.015            # nm, alternating along the axis
    bent = fx.Structure(species=st.species, positions=pos, cell=st.cell,
                        pbc=st.pbc, label="dimerized")
    loud = _dimerization(bent, "Sn")
    assert loud > 5 * LIMIT, (
        f"the metric reads {loud:.3f} on an SnS2 tube dimerized by 0.15 A, "
        f"which is not clear of the {LIMIT} limit the real geometries are "
        f"held to. Either the metric has stopped detecting a 1T' distortion, "
        f"or the limit has been loosened until it bounds nothing.")

    # the rigid rolls must read exactly zero: the four off-axis neighbours
    # are equivalent by the tube's symmetry, so anything else means the
    # metric is picking the wrong shell
    for mat, (r, o, _, _) in sorted(got.items()):
        assert r < 1e-6, (
            f"{mat}: the rigid roll reads {r:.2e}, but its four off-axis "
            f"metal neighbours are symmetry-equivalent and must be equal. "
            f"The axial pair is being identified wrongly -- it is the "
            f"LONGER shell in the roll and the shorter one after relaxation, "
            f"so sorting by distance gets it backwards half the time.")
    for mat, (r, o, _, _) in sorted(got.items()):
        assert o < LIMIT, (
            f"{mat}: the off-axis metal shell is split by {o:.1%} of the "
            f"axial gap after the ORB relaxation (the rigid roll reads "
            f"{r:.1%}). For SnS2 that would be a 1T' distortion, and the "
            f"seeded DFT runs would relax into the wrong basin.")
    if "MoS2" in got:
        assert abs(got["SnS2"][1] - got["MoS2"][1]) < 0.1, (
            f"SnS2 reads {got['SnS2'][1]:.3f} against 1H-MoS2's "
            f"{got['MoS2'][1]:.3f}; they should agree, because in MoS2 this "
            f"cannot be a dimerization and so in SnS2 it is not one either")


@needs_script
def test_a_plain_regeneration_does_not_undo_the_seeding(gen, tmp_path,
                                                        capsys):
    """Regenerating must not silently throw the MLIP geometries away.

    `_finished` sees no run directories in a freshly seeded tree, so
    `_commit` would have replaced the MLIP POSCARs with the rolls on the
    next plain `generate_ci_sets.py` -- undoing the seeding and the hours it
    exists to save, and printing only "no finished runs here yet" while
    doing it. The window is exactly the period between seeding and
    submitting, which is when somebody is most likely to regenerate.

    **This runs in a temporary tree, and that is not fastidiousness.** An
    earlier version called `write_relaxed_set` on `examples/` itself. It
    passed -- and then, with the `keep = False` mutation live during a
    mutation-testing round, the same test un-seeded WSe2 and SnS2 for real.
    It caught the mutation exactly as intended; restoring the source file
    did not restore the data, and both materials sat with a PROVENANCE.md
    describing geometries that were no longer there. A test that writes into
    the repository is a test that destroys the repository under mutation.
    """
    import shutil
    import warnings

    src_dir = os.path.join(EXAMPLES, "MoS2", "MLP_orb", "nanotubes")
    if not os.path.exists(os.path.join(src_dir, "00.vasp", "CONTCAR")):
        pytest.skip("no MoS2 ORB geometries on disk")
    root = tmp_path / "ex"
    (root / "MoS2").mkdir(parents=True)
    shutil.copy(os.path.join(EXAMPLES, "MoS2", "POSCAR"), root / "MoS2")
    dst = root / "MoS2" / "MLP_orb" / "nanotubes"
    dst.mkdir(parents=True)
    n = len(gen.MATERIALS["MoS2"]["chiralities"])
    for i in range(n):
        (dst / f"{i:02d}.vasp").mkdir()
        shutil.copy(os.path.join(src_dir, f"{i:02d}.vasp", "CONTCAR"),
                    dst / f"{i:02d}.vasp" / "CONTCAR")

    cfg = dict(gen.MATERIALS["MoS2"])
    old = gen.HERE
    gen.HERE = str(root)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheet, tubes, h = gen.build("MoS2", cfg)
        gen.write_set("MoS2", cfg, sheet, tubes, h, False)
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        assert gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                          check=False)
        rel = root / "MoS2" / "dft" / "nanotubes"
        before = {f: (rel / f).read_text()
                  for f in sorted(os.listdir(rel))
                  if f.startswith("POSCAR_")}
        assert before, "no POSCARs to protect"

        capsys.readouterr()
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        said = capsys.readouterr().out
        for f, text in before.items():
            assert (rel / f).read_text() == text, (
                f"MoS2/{f} was rewritten by a plain regeneration, so the "
                f"seeding was silently undone")
        assert "keeping" in said and "--force" in said, (
            "the seeded POSCARs were kept but nothing said so, and nothing "
            "said how to get the rolls back; a silent keep is as confusing "
            "as a silent overwrite")
    finally:
        gen.HERE = old


@pytest.mark.parametrize("name", NEW_TMDS)
@needs_script
def test_check_does_not_cry_wolf_over_a_recorded_seeding(gen, name, capsys):
    """A seeded relaxed series must not read as six mismatches.

    `write_set` compares the clamped-ion POSCARs against the relaxed
    series' starting geometries, because the two must be one tube. Once
    seeding exists that comparison cannot be byte-equality -- and leaving it
    so made `--check` print six `!!` lines per material and exit 1. The
    script's own comment on `PARALLEL_TAGS` says why that matters: a check
    that cries wolf stops being read, and then the ones that are real stop
    being read with it.

    So where the seeding is recorded the four gates are the test, and the
    output has to say which test it applied.
    """
    import warnings

    cfg = gen.MATERIALS[name]
    rel = os.path.join(EXAMPLES, name, "dft", cfg.get("relaxed", "nanotubes"))
    if not gen.is_seeded(rel):
        pytest.skip(f"{name}/dft/nanotubes is not seeded")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sheet, tubes, h = gen.build(name, cfg)
    capsys.readouterr()
    ok = gen.write_set(name, cfg, sheet, tubes, h, True)
    said = capsys.readouterr().out
    assert ok, f"--check reports {name} as a mismatch:\n{said}"
    assert "!!" not in said, (
        f"--check still flags the seeded series:\n{said}")
    assert "recorded MLIP seeding" in said, (
        f"--check passed but did not say it had applied the gates instead of "
        f"byte-equality, so a reader cannot tell it checked anything:\n"
        f"{said}")


@needs_script
def test_check_still_fails_when_a_seeded_poscar_is_not_that_tube(gen,
                                                                 tmp_path,
                                                                 capsys):
    """Not crying wolf must not become not barking at all.

    Teaching `--check` that a recorded seeding is expected to differ from the
    roll is only safe if it still applies the four gates to what it finds.
    The lazy version of that fix -- skip the comparison whenever
    `PROVENANCE.md` exists -- turns a file into a blanket exemption, so
    dropping any geometry into a seeded directory would pass. This corrupts
    one seeded POSCAR and demands the failure.
    """
    import shutil
    import warnings

    src = os.path.join(EXAMPLES, "MoS2", "MLP_orb", "nanotubes")
    if not os.path.exists(os.path.join(src, "00.vasp", "CONTCAR")):
        pytest.skip("no MoS2 ORB geometries on disk")
    root = tmp_path / "ex"
    (root / "MoS2" / "dft" / "nanotubes").mkdir(parents=True)
    (root / "MoS2" / "dft" / "nanotubes_CI").mkdir(parents=True)
    shutil.copy(os.path.join(EXAMPLES, "MoS2", "POSCAR"), root / "MoS2")
    dst = root / "MoS2" / "MLP_orb" / "nanotubes"
    dst.mkdir(parents=True)
    n = len(gen.MATERIALS["MoS2"]["chiralities"])
    for i in range(n):
        (dst / f"{i:02d}.vasp").mkdir()
        shutil.copy(os.path.join(src, f"{i:02d}.vasp", "CONTCAR"),
                    dst / f"{i:02d}.vasp" / "CONTCAR")

    cfg = dict(gen.MATERIALS["MoS2"])
    old = gen.HERE
    gen.HERE = str(root)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sheet, tubes, h = gen.build("MoS2", cfg)
        gen.write_set("MoS2", cfg, sheet, tubes, h, False)
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        assert gen.seed_relaxed_from_mlip("MoS2", cfg, tubes, "orb",
                                          check=False)
        rel = root / "MoS2" / "dft" / "nanotubes"

        capsys.readouterr()
        assert gen.write_set("MoS2", cfg, sheet, tubes, h, True), (
            "a clean seeding is reported as a mismatch")
        clean = capsys.readouterr().out
        assert "!!" not in clean and "recorded MLIP seeding" in clean

        # now break one of them: a collapsed tube, which passes nothing
        p = rel / "POSCAR_02.vasp"
        lines = p.read_text().splitlines()
        head = 8 if lines[7].strip()[:1].upper() == "S" else 7
        out = list(lines)
        for k in range(head + 1, len(out)):
            if len(out[k].split()) < 3:
                break
            x, y, z = (float(v) for v in out[k].split()[:3])
            out[k] = (f"  {0.5 + 0.12 * (x - 0.5):.8f}  "
                      f"{0.5 + 0.12 * (y - 0.5):.8f}  {z:.8f}")
        p.write_text("\n".join(out) + "\n")

        capsys.readouterr()
        ok = gen.write_set("MoS2", cfg, sheet, tubes, h, True)
        said = capsys.readouterr().out
        assert ok is False, (
            f"--check passed a seeded directory holding a collapsed tube, so "
            f"PROVENANCE.md has become a blanket exemption:\n{said}")
        assert "POSCAR_02.vasp" in said and "!!" in said, (
            f"--check failed but did not name the offending file:\n{said}")

        # and write_relaxed_set must refuse to keep it quietly too
        capsys.readouterr()
        gen.write_relaxed_set("MoS2", cfg, sheet, tubes, h, False)
        said2 = capsys.readouterr().out
        assert "POSCAR_02.vasp" in said2 and "!!" in said2, (
            f"the keep path accepted a collapsed tube without complaint:\n"
            f"{said2}")
    finally:
        gen.HERE = old


@needs_script
def test_the_strain_sensitivities_in_the_manifests_are_the_real_arithmetic(gen):
    """The pp-per-1%-compression table must follow from the measurements.

    `lattice_manifest` prints the sensitivity a single strain model would
    need for each pair of materials, and that table is the argument -- it is
    what says the strain model cannot be rescued by refitting. Three numbers
    typed into prose can drift from the measurements they claim to come
    from, and this one already did: against the LDA table the three read
    160 / 47 / 94, "a factor of 3.4 in what has to be one constant". Against
    the correct GGA values they are +67 / -0.5 / +28 -- the **sign changes**,
    and the pair that varies strain most needs essentially zero. The
    conclusion got stronger, which is exactly the case where nobody
    re-derives it.

    So: recompute from `CLAMPED_ERROR_PCT` and the measured strains, and
    require the manifest to agree.
    """
    import re

    mod = _ana()
    # the measured residual strains, as docs/validation.md and the manifests
    # report them; the `a` axis for phosphorene, which is the one its error
    # is quoted against
    strain = {"graphene": +0.014, "phosphorene": +0.034,
              "MoS2": -0.141, "hBN": -0.360}
    err = {k.lower(): v for k, v in mod.CLAMPED_ERROR_PCT.items()}
    err["graphene"] = err.pop("graphene", err.get("graphene"))

    def pair(a, b):
        d_err = err[b.lower()] - err[a.lower()]
        d_comp = strain[a] - strain[b]
        return d_err / d_comp

    want = {("graphene", "MoS2"): 67.1, ("MoS2", "hBN"): -0.5,
            ("graphene", "hBN"): 27.5}
    for (a, b), expect in want.items():
        got = pair(a, b)
        assert got == pytest.approx(expect, abs=0.6), (
            f"{a} -> {b}: the measurements give {got:+.1f} pp per 1 % "
            f"compression, not the {expect:+.1f} the manifest prints")

    # and the manifest must print them
    text = gen.lattice_manifest("MoS2", 3.18, [3.17, 3.18, 3.19], relax=True,
                                species=("Mo", "S"))
    rows = dict(re.findall(r"\| (graphene -> MoS2|MoS2 -> h-BN|"
                           r"graphene -> h-BN) \| \*{0,2}([+-][\d.]+)\*{0,2} \|",
                           text))
    assert len(rows) == 3, (
        f"the sensitivity table is no longer in MoS2's lattice manifest, or "
        f"its rows have been renamed: found {rows}")
    for label, printed in rows.items():
        a, b = label.split(" -> ")
        b = {"h-BN": "hBN"}.get(b, b)
        got = pair(a, b)
        assert float(printed) == pytest.approx(got, abs=0.6), (
            f"the manifest prints {printed} for {label} where the "
            f"measurements give {got:+.1f}")

    # the claim that rests on it: within the heteropolar pair, strain varies
    # and the error does not
    assert abs(strain["hBN"] / strain["MoS2"]) == pytest.approx(2.6, abs=0.1)
    assert abs(err["hbn"] - err["mos2"]) <= 0.15, (
        "h-BN and MoS2 no longer agree to 0.1 pp, so the sharpest form of "
        "the argument -- strain varies 2.6x and the error does not move -- "
        "needs restating")
    # and that against LDA this read as a factor of 3.4, not a sign change
    assert "factor of 3.4" in text and "sign" in text, (
        "the manifest no longer records that this table read differently "
        "against the LDA tableI; that is the context a reader needs to not "
        "re-derive the old conclusion")


# ---------------------------------------------------------------------------
# The relaxed-primitive-cell re-roll of h-BN and MoS2.
#
# These two sets exist to answer one question -- whether the +9.2 % those two
# materials carry comes from their sheets -- and they answer it only if
# nothing but the sheet differs. Everything below is about that "only".

#: The two materials that were re-rolled from their own relaxed primitive
#: cells. They were once a second config each, `<mat>_relaxed_cell`, carried
#: beside the sheet they replaced; the re-roll won and the superseded sets
#: left the repository, so each is now simply `<mat>` and these tests take
#: one name rather than a (new, source) pair.
RELAXED_CELL = ("MoS2", "hBN")

SHEET_SCRIPT = os.path.join(EXAMPLES, "make_sheet_from_relax.py")
needs_sheet_script = pytest.mark.skipif(
    not os.path.exists(SHEET_SCRIPT), reason=f"missing {SHEET_SCRIPT}")


@pytest.fixture(scope="module")
def sheets():
    """`make_sheet_from_relax.py` imported as a module."""
    spec = importlib.util.spec_from_file_location("make_sheet_from_relax",
                                                  SHEET_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_sheet_from_relax"] = mod
    spec.loader.exec_module(mod)
    return mod


# RETIRED: `test_the_reroll_changes_the_sheet_and_nothing_else` and
# `test_the_reroll_is_the_original_scaled_by_the_lattice_constant`.
#
# Both compared the re-rolled sets against the sets they replaced, and both
# did their job: the re-roll changed the sheet and nothing else, and the
# geometries differed by exactly the sheet's own change -- a uniform dilation
# for flat h-BN, a dilation plus the S-S height for MoS2. The ratios they
# were protecting are x0.992 and x1.018 and are pinned in
# `tests/test_docs.py::CONSISTENT_FIGURES` against docs/validation.md.
#
# They are gone rather than skipped because the superseded sets moved out of
# this repository to `example_old_cell_not_relaxed/`, so there is no second
# side to compare. A test that can never run again is worse than a recorded
# result: it reports "passed" by not running, which is this repository's own
# most-repeated defect.

@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_two_halves_are_the_same_calculation(gen, new):
    """`nanotubes_CI/` and `nanotubes/` must differ only in the ion flags.

    `phi^LM = phi^total - phi^CI` is a subtraction of two numbers measured on
    two directories, and it is the lattice-mediated term only if those
    directories are otherwise the same calculation. ENCUT, PREC, ADDGRID and
    the k-mesh each move `phi` by more than the term being extracted, and a
    POTCAR difference by more again.

    This replaces a test that compared the re-rolled set against the set it
    superseded. That comparison is gone with its data; this one is the
    subtraction actually performed, so it is the one worth guarding -- and
    for MoS2 it is not hypothetical: the superseded relaxed series ran four
    of its six tubes at a looser EDIFF and one at a coarser k-mesh than its
    own clamped-ion half.
    """
    ci = _set_dir(gen, new)
    cfg = gen.MATERIALS[new]
    mat = cfg["poscar"].split("/")[0]
    rel = os.path.join(EXAMPLES, mat, "dft", cfg.get("relaxed", "nanotubes"))
    if not (os.path.isdir(ci) and os.path.isdir(rel)):
        pytest.skip("one of the two halves is not on disk")

    # KPOINTS must be identical outright.
    for f in ("KPOINTS",):
        pa, pb = os.path.join(ci, f), os.path.join(rel, f)
        assert os.path.exists(pa) and os.path.exists(pb), f"missing {f}"
        assert open(pa).read() == open(pb).read(), (
            f"{f} differs between {mat}'s clamped-ion and relaxed halves, so "
            f"their difference is not phi^LM")

    # INCAR must differ ONLY in the tags that let the ions move. Anything
    # else differing means the two SCFs are not comparable.
    IONIC = {"NSW", "IBRION", "ISIF", "EDIFFG", "POTIM"}

    def tags(path):
        out = {}
        for line in open(path):
            line = line.split("!")[0].split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip().upper()] = v.split("(")[0].strip()
        return out

    ta, tb = tags(os.path.join(ci, "INCAR")), tags(os.path.join(rel, "INCAR"))
    differing = {k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)}
    assert differing <= IONIC, (
        f"{mat}: the clamped-ion and relaxed INCARs differ in "
        f"{sorted(differing - IONIC)}, which is not about letting the ions "
        f"move. Their difference is then not the lattice-mediated term.\n"
        + "\n".join(f"    {k}: CI={ta.get(k)!r} relaxed={tb.get(k)!r}"
                     for k in sorted(differing - IONIC)))
    assert "NSW" in differing, (
        f"{mat}: the two halves have the same NSW, so one of them is not "
        f"what it claims -- the clamped-ion condition is NSW = 0")

    pa, pb = os.path.join(ci, "POTCAR"), os.path.join(rel, "POTCAR")
    if os.path.exists(pa) and os.path.exists(pb):
        import hashlib

        def h(p):
            return hashlib.sha256(open(p, "rb").read()).hexdigest()

        assert h(pa) == h(pb), (
            f"{mat}: the POTCARs differ between the two halves")


@needs_sheet_script
def test_the_sheet_builder_refuses_an_unconverged_or_strained_relaxation(
        sheets, tmp_path):
    """The gates must actually reject, because nothing downstream can.

    A sheet POSCAR is rolled into every tube, so an error in it is an error
    in every number after it and no later check sees it. The two ways a
    plausible-looking CONTCAR is wrong are that the run never converged and
    that the cell is not at its equilibrium, and both are checked here by
    breaking a real tree rather than by reading the code.
    """
    import shutil

    src = os.path.join(EXAMPLES, "hBN")
    if not os.path.exists(os.path.join(src, "dft", "relax", "OUTCAR")):
        pytest.skip("no hBN/dft/relax on disk")

    # a tree the script will accept, so the negative controls mean something
    root = tmp_path / "ex"
    (root / "hBN" / "dft" / "relax").mkdir(parents=True)
    for f in ("CONTCAR", "OUTCAR"):
        shutil.copy(os.path.join(src, "dft", "relax", f),
                    root / "hBN" / "dft" / "relax" / f)
    old_here = sheets.HERE
    try:
        sheets.HERE = str(root)
        text = sheets.build("hBN", 1e-5, verbose=False)
        assert "Direct" in text and "2.5129" in text, text[:200]

        out = root / "hBN" / "dft" / "relax" / "OUTCAR"
        good = out.read_text(errors="ignore")

        # 1. not converged
        out.write_text(good.replace("reached required accuracy", "still going"))
        with pytest.raises(ValueError, match="ionic convergence"):
            sheets.build("hBN", 1e-5, verbose=False)

        # 2. converged, but the cell is far from equilibrium. h-BN's limit is
        #    1.5 x 0.47 kB; 9 kB is roughly what its 0.36 %-compressed sheet
        #    reports, i.e. exactly the case this is meant to catch.
        lines = good.splitlines()
        for i, ln in enumerate(lines):
            if "in kB" in ln:
                lines[i] = ("  in kB       9.00000     9.00000    -0.46688"
                            "    -0.00000    -0.00000     0.00000")
        out.write_text("\n".join(lines))
        with pytest.raises(ValueError, match="not at its equilibrium"):
            sheets.build("hBN", 1e-5, verbose=False)

        # 3. no stress printed at all
        out.write_text("\n".join(l for l in good.splitlines()
                                 if "in kB" not in l))
        with pytest.raises(ValueError, match="no stress"):
            sheets.build("hBN", 1e-5, verbose=False)
    finally:
        sheets.HERE = old_here


#: Every material whose primitive cell was relaxed *in this repo*. Graphene
#: and phosphorene were relaxed elsewhere and ship no `dft/relax/`, so the
#: builder has nothing to rebuild them from.
RELAXED_HERE = ("MoS2", "hBN", "WSe2", "SnS2")


@pytest.mark.parametrize("mat", RELAXED_HERE)
@needs_sheet_script
def test_the_shipped_sheets_are_what_the_builder_builds(sheets, mat):
    """Each sheet must stay reproducible from its own relaxation, not historical.

    This is the same guarantee `generate_ci_sets.py --check` gives the tube
    POSCARs, applied one level up: the sheet those tubes are rolled from is
    itself generated, so a hand edit to it is detectable.

    The comparison is numeric, not byte-for-byte, because byte-equality
    conflates formatting with physics. `WSe2/POSCAR` predates the current
    writer: it differs in column width and signed zeros, and its `b` vector
    carries 1.5e-6 A of hexagonal-symmetry slop (gamma off 120 deg in the
    sixth decimal). Max atomic displacement 9.9e-7 A -- cosmetic. h-BN and
    MoS2, written by this campaign, do match byte-for-byte; that stricter
    guarantee is pinned separately below so it cannot lapse unnoticed.

    SnS2 is NOT exempt: the builder refuses it, and the refusal is asserted
    rather than skipped, so loosening its stress tolerance cannot pass here.
    """
    import tempfile

    import numpy as np
    import flexo2d as fx

    # The CONTCAR ships; the OUTCAR the builder reads its gates from does not.
    if not all(os.path.exists(os.path.join(EXAMPLES, mat, "dft", "relax", f))
               for f in ("CONTCAR", "OUTCAR")):
        pytest.skip(f"no finished {mat}/dft/relax run on disk")
    path = os.path.join(EXAMPLES, mat, "POSCAR")

    if mat == "SnS2":
        # the record of a real finding: SnS2's relaxation stopped 0.022 kB
        # from equilibrium, 1.5x the Pulay stress its own scan measures
        with pytest.raises(ValueError, match="residual in-plane stress"):
            sheets.build(mat, 1e-5, verbose=False)
        return

    built = sheets.build(mat, 1e-5, verbose=False)
    tmp = os.path.join(tempfile.gettempdir(), f"_built_{mat}.vasp")
    try:
        with open(tmp, "w") as fh:
            fh.write(built)
        a = fx.read_poscar(path)
        b = fx.read_poscar(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    assert a.n_atoms == b.n_atoms, (
        f"{mat}/POSCAR has {a.n_atoms} atoms, the builder makes {b.n_atoms}")
    dcell = 10.0 * float(np.abs(np.asarray(a.cell) - np.asarray(b.cell)).max())
    dpos = 10.0 * float(np.abs(np.asarray(a.positions)
                               - np.asarray(b.positions)).max())
    assert dcell < 1e-5 and dpos < 1e-5, (
        f"{mat}/POSCAR is not what make_sheet_from_relax.py builds from "
        f"{mat}/dft/relax/CONTCAR: cell differs by {dcell:.2e} A, positions "
        f"by {dpos:.2e} A")


@pytest.mark.parametrize("mat", ("MoS2", "hBN"))
@needs_sheet_script
def test_this_campaigns_own_sheets_are_byte_exact(sheets, mat):
    """h-BN and MoS2 are the two sheets the re-roll produced, and the whole
    headline rests on them being the equilibrium cell and nothing else.

    They match the builder byte-for-byte today. Keeping that strict where it
    holds means a reformat of either is noticed, instead of disappearing into
    the 1e-5 A tolerance the older WSe2 file needs.
    """
    # The CONTCAR ships; the OUTCAR the builder reads its gates from does not.
    if not all(os.path.exists(os.path.join(EXAMPLES, mat, "dft", "relax", f))
               for f in ("CONTCAR", "OUTCAR")):
        pytest.skip(f"no finished {mat}/dft/relax run on disk")
    path = os.path.join(EXAMPLES, mat, "POSCAR")
    assert open(path).read() == sheets.build(mat, 1e-5, verbose=False), (
        f"{mat}/POSCAR is no longer byte-identical to what "
        f"make_sheet_from_relax.py writes")


@pytest.mark.parametrize("mat", ("MoS2", "hBN", "WSe2", "SnS2", "Graphene"))
def test_the_sheet_sits_at_its_own_measured_minimum(mat):
    """Cross-check each shipped sheet against its independent lattice scan.

    `dft/relax/` finds the equilibrium by relaxing the cell; `dft/lattice/`
    finds it by scanning `E(a)` and fitting. They share an ENCUT and a code
    and nothing else, and they are the two measurements this whole question
    turns on, so they are required to agree.

    The minimum is *derived* from the finished runs here rather than typed
    beside them -- a hardcoded minimum is a number that can drift from the
    scan it claims to summarize. Measured, quartic fit over 7 points:

        hBN 2.51304   MoS2 3.18448   WSe2 3.32226
        SnS2 3.69991   Graphene 2.46765        (A)

    against shipped 2.51297 / 3.18443 / 3.32229 / 3.70000 / 2.46800, i.e.
    0.0008-0.014 %. Graphene is the loose one and the only sheet relaxed
    outside this repo, which is the open item recorded in TODO.md.
    """
    import glob
    import re

    import numpy as np
    import flexo2d as fx

    runs = sorted(glob.glob(os.path.join(EXAMPLES, mat, "dft", "lattice",
                                         "*.vasp")))
    pts = []
    for d in runs:
        out = os.path.join(d, "OUTCAR")
        pos = os.path.join(d, "POSCAR")
        if not (os.path.exists(out) and os.path.exists(pos)):
            continue
        energies = re.findall(r"free  energy   TOTEN\s*=\s*(-?[\d.]+)",
                              open(out, errors="ignore").read())
        if not energies:
            continue
        pts.append((10.0 * float(np.linalg.norm(fx.read_poscar(pos).cell[0])),
                    float(energies[-1])))
    if len(pts) < 5:
        pytest.skip(f"{mat}'s lattice scan has only {len(pts)} finished runs")

    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    coef = np.polyfit(xs, ys, 4)
    roots = [r.real for r in np.roots(np.polyder(coef))
             if abs(r.imag) < 1e-9 and xs.min() < r.real < xs.max()]
    assert roots, (
        f"{mat}: E(a) has no interior minimum over {xs.min():.4f}-"
        f"{xs.max():.4f} A, so the scan does not bracket the equilibrium "
        f"and cannot check the sheet")
    scan_min = float(min(roots, key=lambda r: np.polyval(coef, r)))

    a = 10.0 * float(np.linalg.norm(
        fx.read_poscar(os.path.join(EXAMPLES, mat, "POSCAR")).cell[0]))
    assert a == pytest.approx(scan_min, abs=5e-4), (
        f"{mat}: the shipped sheet gives a = {a:.5f} A but its own E(a) scan "
        f"puts the minimum at {scan_min:.5f} A, "
        f"{100 * abs(a / scan_min - 1):.4f}% away")


def test_the_rename_left_nothing_behind():
    """The retired long set names are gone from paths and from prose.

    h-BN and MoS2 once carried a second, parallel set family named for the
    sheet it was rolled from. That family is retired and its data moved to
    `../example_old_cell_not_relaxed/`. A half-done rename is worse than
    either state: a stale path in a manifest sends a reader to a directory
    that does not exist, and a stale one in code sends a *writer* there,
    silently recreating the two-family layout this collapsed.
    """
    # assembled, so this test does not match itself
    needle = "with_relaxed" + "_primcell"
    stale = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs
                   if d not in {".git", "_build", "__pycache__", ".pytest_cache"}
                   and not d.endswith(".egg-info")]
        for name in dirs + files:
            if needle in name:
                stale.append(os.path.relpath(os.path.join(root, name),
                                             HERE))
        for name in files:
            if not name.endswith((".py", ".md", ".rst", ".toml", ".cfg")):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, HERE)
            # The open-items list may name the old layout.
            if rel == "TODO.md":
                continue
            try:
                text = open(path, errors="ignore").read()
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if needle in line:
                    stale.append(f"{rel}:{i}")
    assert not stale, (
        "the rename to `nanotubes/`, `nanotubes_CI/` and "
        "`nanotubes_roll_control/` is half done; these still name the old "
        "layout:\n  " + "\n  ".join(sorted(stale)))


# ---------------------------------------------------------------------------
# The ENCUT-450 lattice scan and the relaxed half of each material's sets.
#
# Both sheets were relaxed at ENCUT 700 while every tube SCF runs at 450, so
# "rolled from the relaxed primitive cell" is a claim about a cutoff the tubes
# do not use. The scan under `dft/lattice_encut450/` is what closes that, and
# the two things that can silently go wrong with it are
# (a) it ships the 700 eV INCAR, which `run_vasp` would copy without complaint,
# and (b) it writes into `dft/lattice/`, overwriting the finished 700 eV scan.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_production_cutoff_scan_is_at_the_production_cutoff(gen, new):
    """ENCUT 450 has to be in `INCAR`, not in a file beside it.

    `run_vasp` does `cp ../INCAR .`. A scan whose 450 eV settings sit in
    `INCAR_encut450` while `INCAR` holds 700 runs perfectly well and measures
    the wrong cutoff -- the failure is silent, and the equilibrium `a` it
    reports is the one already on disk.
    """
    cfg = gen.MATERIALS[new]
    assert 450 in tuple(cfg.get("lattice_cutoffs", (700,))), (
        f"{new} asks for no scan at the production cutoff, so it would "
        f"repeat the ENCUT 700 scan already run and answer nothing")
    relax = bool(cfg.get("lattice_relax"))
    incar = gen.INCAR_STRESS_RELAX if relax else gen.INCAR_STRESS
    assert "ENCUT  =  450" in incar
    assert "ENCUT  =  700" not in incar


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_each_cutoff_gets_its_own_scan_directory(gen, new):
    """Two cutoffs, two directories, and neither may land on the other.

    `run_vasp` does `cp ../INCAR .`, so a directory holding two INCARs runs
    whichever has the plain name and silently measures the other cutoff's
    question. The cutoff therefore names the directory. And the two scans
    must BOTH exist: the whole measurement is the gap between their minima,
    so a config that emits only one of them answers nothing.
    """
    cfg = gen.MATERIALS[new]
    cuts = cfg.get("lattice_cutoffs", (700,))
    assert tuple(cuts) == (700, 450), (
        f"{new} scans cutoffs {cuts}; the comparison needs the relaxation "
        f"cutoff (700) and the production one (450), in that order")
    dirs = {c: ("lattice" if c == 700 else f"lattice_encut{c}") for c in cuts}
    assert len(set(dirs.values())) == len(cuts), (
        f"{new}'s cutoffs share a directory: {dirs}")
    mat = cfg["poscar"].split("/")[0]
    for c, d in dirs.items():
        path = os.path.join(EXAMPLES, mat, "dft", d)
        if os.path.isdir(path):
            incar = os.path.join(path, "INCAR")
            if os.path.exists(incar):
                text = open(incar).read()
                assert f"ENCUT  =  {c}" in text or f"ENCUT = {c}" in text, (
                    f"{mat}/dft/{d}/INCAR is not at ENCUT {c}, which is the "
                    f"only thing that directory name means")


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_scan_brackets_the_sheet_it_is_about(gen, new):
    """The scan must be centred on the sheet in use, and centred evenly.

    `lattice_cells` reads `cfg["poscar"]`, so this follows from the config --
    but it follows silently, and a scan bracketing the wrong `a` would put
    the minimum at one end and still fit a parabola to it.
    """
    cfg = gen.MATERIALS[new]
    mat = cfg["poscar"].split("/")[0]
    a0, _, a_list, _ = gen.lattice_cells(
        mat, os.path.join(gen.HERE, cfg["poscar"]), None)
    assert min(a_list) < a0 < max(a_list), "the sheet is not inside its scan"
    # Centred, not merely covered: a lopsided bracket fits a parabola whose
    # minimum is pulled toward the dense side.
    assert abs((a0 - min(a_list)) - (max(a_list) - a0)) < 1e-9, (
        f"{new}'s bracket is lopsided about {a0:.4f} A")


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_relaxed_manifest_names_its_own_clamped_ion_half(gen, new):
    """`phi^LM = phi^total - phi^CI` must name the right phi^CI.

    The MANIFEST used to say `nanotubes_CI` whatever set it described, which
    for these two is the clamped-ion set of the sheet they replace. A reader
    following it would subtract the wrong half -- and get a number.
    """
    import tempfile
    import flexo2d as fx
    cfg = gen.MATERIALS[new]
    sheet, tubes, h = gen.build(new, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, cfg.get("relaxed", "nanotubes"))
        os.makedirs(base)
        saved, gen.HERE = gen.HERE, tmp
        try:
            mat = cfg["poscar"].split("/")[0]
            os.makedirs(os.path.join(tmp, mat, "dft"), exist_ok=True)
            gen.write_relaxed_set(new, cfg, sheet, tubes, h, False)
            text = open(os.path.join(tmp, mat, "dft",
                                     cfg.get("relaxed", "nanotubes"),
                                     "MANIFEST.md")).read()
        finally:
            gen.HERE = saved
    ci = cfg.get("subdir", "nanotubes_CI")
    assert ci in text, (
        f"{new}'s relaxed MANIFEST does not name {ci}, the clamped-ion set "
        f"it is subtracted from")
    assert f"phi^CI({ci})" in text
    assert cfg["relaxed_note"].splitlines()[0] in text, (
        f"{new}'s relaxed set carries no statement of what it is for")


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_scan_manifest_credits_the_sheet_it_actually_used(gen, new):
    """The first sentence must name the POSCAR the bracket is centred on.

    It once said `examples/<mat>/POSCAR` whatever sheet it scanned, at a
    time when these two materials' scans were centred on a different file
    0.36 % away -- and the reader was sent to it to check the number in the
    same sentence. `source` is passed in for that reason and the manifest
    must use it rather than reconstruct a path.
    """
    cfg = gen.MATERIALS[new]
    mat = cfg["poscar"].split("/")[0]
    a0, cell, a_list, _ = gen.lattice_cells(
        mat, os.path.join(gen.HERE, cfg["poscar"]), None)
    # Deliberately a sheet that is NOT cfg["poscar"]: a manifest that
    # hardcodes the material's own POSCAR would pass this test with
    # `source=cfg["poscar"]` and fail nothing, which is how the defect
    # survived the first time.
    other = "somewhere/else.vasp"
    text = gen.lattice_manifest(
        mat, a0, a_list, float(cell[2, 2]),
        relax=bool(cfg.get("lattice_relax")), source=other,
        history=False, encut450=True)
    assert f"`examples/{other}` gives" in text, (
        f"{new}'s scan manifest ignores the sheet it was handed")
    assert f"`examples/{mat}/POSCAR` gives" not in text, (
        f"{new}'s scan manifest reconstructs a path instead of crediting "
        f"the sheet the bracket was centred on")


@needs_script
def test_a_fresh_scan_does_not_inherit_the_finished_one_s_findings(gen):
    """`history=False` drops the retrospective section, and only that.

    The strain-model section is the record of what `MoS2/dft/lattice/`'s own
    runs showed, and it quotes a table of `phi^CI` errors the re-rolled sets
    have since superseded. Carried into an unrun directory it asserts a
    finding that directory has not made.
    """
    cfg = gen.MATERIALS["MoS2"]
    a0, cell, a_list, _ = gen.lattice_cells(
        "MoS2", os.path.join(gen.HERE, cfg["poscar"]), None)
    kw = dict(relax=True, source=cfg["poscar"])
    with_hist = gen.lattice_manifest("MoS2", a0, a_list, float(cell[2, 2]),
                                     history=True, **kw)
    without = gen.lattice_manifest("MoS2", a0, a_list, float(cell[2, 2]),
                                   history=False, encut450=True, **kw)
    assert "strain model is dead" in with_hist
    assert "strain model is dead" not in without
    # and the production-cutoff scan says what it IS for, rather than nothing
    assert "What this one is for" in without
    assert "ENCUT = 450" in without
    assert "26 and 67 percent per percent" in without, (
        "the scan does not state the amplification that makes it worth "
        "running, so a reader cannot tell why 0.027 % in `a` matters")


@pytest.mark.parametrize("new", sorted(sorted(_ANA_SETS := ()) or
                                       ("Graphene", "MoS2", "Phosphorene",
                                        "SnS2", "WSe2", "hBN")))
@needs_script
def test_the_two_configs_agree_about_where_each_set_lives(gen, new):
    """The generator writes the directories; the analyser reads them.

    They are separate dicts in separate files, and nothing but this makes
    them agree. If they drift, the generator writes a set nobody analyses and
    the analyser looks for one nobody wrote -- and the symptom of both is a
    line saying the series is not there, which is also what it says when the
    runs simply have not finished.

    Checked for every material, not just the two that were re-rolled: the
    pair of dicts is the thing that drifts, and it drifts wherever a set is
    added.
    """
    ana = _ana()
    if new not in gen.MATERIALS or new not in ana.CLAMPED_SETS:
        pytest.skip(f"{new} is not in both configs")
    g, a = gen.MATERIALS[new], ana.CLAMPED_SETS[new]
    assert g.get("subdir", "nanotubes_CI") == a.get("subdir",
                                                    "nanotubes_CI"), (
        f"{new}: the generator writes "
        f"{g.get('subdir', 'nanotubes_CI')!r} and the analyser reads "
        f"{a.get('subdir', 'nanotubes_CI')!r}")
    if g.get("relaxed_set"):
        assert a.get("relaxed") == g.get("relaxed", "nanotubes"), (
            f"{new}: the generator writes a relaxed set at "
            f"{g.get('relaxed', 'nanotubes')!r} and the analyser reads "
            f"{a.get('relaxed')!r}")


@pytest.mark.parametrize("new", sorted(RELAXED_CELL))
@needs_script
def test_the_open_half_is_never_reported_as_silence(gen, new):
    """A set whose published phi^LM is non-zero must not return quietly.

    `clamped_route` returns early when `relaxed` is None, and prints a reason
    only when the published lattice-mediated term is exactly zero -- the
    symmetry-forbidden case. For these two it is -0.1760 and -0.0395, so the
    early return printed nothing whatever about the half still open, which
    for h-BN is 78 % of the published total. Naming the relaxed set is what
    turns that silence into "the series is not there yet".
    """
    ana = _ana()
    lm = ana.PUBLISHED_SPLIT[new][1]
    assert lm != 0.0, (
        f"{new} has no lattice-mediated part, so this test is about the "
        f"wrong material")
    assert ana.CLAMPED_SETS[new].get("relaxed") is not None, (
        f"{new} has a published phi^LM of {lm:+.4f} -- "
        f"{abs(100 * lm / sum(ana.PUBLISHED_SPLIT[new])):.0f} % of the "
        f"total -- and names no relaxed series, so --clamped returns "
        f"without saying so")


def test_the_rerolled_values_did_not_overwrite_the_frozen_basis():
    """The re-roll must not be written into `MEASURED_CI`.

    `HETERO_FACTOR` is the mean of exactly the h-BN and MoS2 rows of
    `MEASURED_CI`, and `PREREGISTERED` is computed from that factor. Writing
    the re-rolled intercepts into those rows would move predictions that were
    recorded before the re-rolls existed -- and it would do it silently,
    since every other test here recomputes the predictions *from* the factor
    and so would simply agree with the new numbers.

    It would also resurrect the residual-strain law. That law died on a
    pre-registered number; at their own equilibria these two sheets have ~0
    strain and ~0 error, which is exactly what it predicted. A refuted law
    must not come back by re-measuring the point it was refuted against.
    """
    mod = _ana()
    rerolled = {m: d["ci"] for m, d in mod.MEASURED_REROLLED.items()}
    for mat, ci in rerolled.items():
        assert mod.MEASURED_CI[mat] != pytest.approx(ci, abs=1e-6), (
            f"MEASURED_CI[{mat!r}] is now the re-rolled value {ci:+.4f}. "
            f"That silently moves PREREGISTERED, because HETERO_FACTOR is "
            f"the mean of this row and h-BN's/MoS2's partner. Put re-rolled "
            f"values in MEASURED_REROLLED.")
    assert set(rerolled) == set(mod.HETERO_FACTOR_BASIS), (
        "the two re-rolled materials are exactly the frozen basis, which is "
        "the whole reason this test exists; if that stops being true, say "
        "which rows are frozen and why")


def test_the_rerolled_lattice_mediated_term_is_the_subtraction_it_claims():
    """`lm` is not measured, and the recorded error must say so.

    phi^LM is `total - ci`, so it carries both fits. For MoS2 the clamped-ion
    term is 89 % of the total and the subtraction leaves a small difference
    of large numbers; recording `lm` without `lm_err_pct` would invite it to
    be read as a measurement of the same quality as the two it came from.
    """
    mod = _ana()
    for mat, d in mod.MEASURED_REROLLED.items():
        assert d["lm"] == pytest.approx(d["total"] - d["ci"], abs=5e-5), (
            f"{mat}: lm = {d['lm']:+.4f} but total - ci = "
            f"{d['total'] - d['ci']:+.4f}; lm is the subtraction, not a "
            f"separate measurement")
        # the propagation, from the two leave-one-out spreads
        e = math.hypot(abs(d["ci"]) * d["ci_loo_pct"] / 100,
                       abs(d["total"]) * d["total_loo_pct"] / 100)
        want = 100 * e / abs(d["lm"])
        assert d["lm_err_pct"] == pytest.approx(want, abs=0.15), (
            f"{mat}: lm_err_pct says {d['lm_err_pct']:.1f}% but propagating "
            f"{d['ci_loo_pct']}% on phi^CI and {d['total_loo_pct']}% on the "
            f"total through the subtraction gives {want:.1f}%")
        # and it must be the larger error where the subtraction is worse
        share = abs(d["ci"] / d["total"])
        assert (share > 0.5) == (d["lm_err_pct"] > 5), (
            f"{mat}: clamped-ion share {share:.0%} and lm_err_pct "
            f"{d['lm_err_pct']:.1f}% disagree about which term the "
            f"subtraction damages")


def test_the_as_built_lattice_mediated_baseline_is_kept_separately():
    """Scoring the pre-screen needs the old phi^LM, and only h-BN's is clean.

    MoS2's as-built relaxed series ran tubes 02-05 at `EDIFF = 1E-05` and
    tube 05 at k-mesh `1 1 3`. Its `drop_relaxed` entry records that. The
    baseline is kept anyway, because the confounding is the point -- but the
    material whose row is clean must be the one without a `drop_relaxed`.
    """
    mod = _ana()
    assert set(mod.MEASURED_LM_AS_BUILT) == set(mod.MEASURED_REROLLED), (
        "a re-rolled material with no as-built phi^LM cannot have its "
        "pre-screen prediction scored at all")
    clean = [m for m in mod.MEASURED_LM_AS_BUILT
             if not mod.CLAMPED_SETS[m].get("drop_relaxed")]
    assert "hBN" in clean, (
        "h-BN's as-built relaxed series is the clean baseline the +2.6 % "
        "refutation rests on; if it has acquired a drop_relaxed, the "
        "refutation needs restating")


# ---------------------------------------------------------------------------
# The ripple-retention gate reported one number and called it another.
# ---------------------------------------------------------------------------

def _analyse():
    """``analyse_dft_sets`` as a module, loaded from the examples directory."""
    import importlib.util
    path = os.path.join(EXAMPLES, "analyse_dft_sets.py")
    spec = importlib.util.spec_from_file_location("_ana", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ana"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_worst_retention_is_not_always_the_deepest_amplitude():
    """The gate tests the minimum; a reader assumes the deepest. Both are
    reported now, because for MoS2 they are 2.0% and 70.4%.

    Phosphorene is the case that hid this: its minimum *is* its deepest, so
    the message was accidentally right for the one material it was written
    against.
    """
    worst_retention = _analyse().worst_retention

    mos2 = [1.0, 0.084, 0.020, 0.123, 0.270, 0.704]
    worst, at, deepest = worst_retention(mos2)
    assert at == 2, (
        f"MoS2's worst ripple is run 02, not {at:02d}; a message that names "
        f"the wrong configuration sends the reader to the wrong OUTCAR")
    assert worst == pytest.approx(0.020)
    assert deepest == pytest.approx(0.704)
    assert deepest > 0.8 * 0.8, (
        "if the deepest ever drops near the worst, this test stops "
        "distinguishing the two and must be given a sharper series")

    phos = [1.0, 0.160, 0.126, 0.045, 0.062, 0.020]
    worst, at, deepest = worst_retention(phos)
    assert at == 5 and worst == pytest.approx(deepest), (
        "phosphorene's minimum is its deepest amplitude -- the coincidence "
        "that let the conflated message look correct for years")


def test_the_flat_configuration_cannot_set_the_retention():
    """Index 0 has no amplitude to retain. Including it manufactures a
    retention of exactly 1.0 and would hide a total collapse."""
    worst_retention = _analyse().worst_retention

    collapsed = [1.0, 0.01, 0.01, 0.01]
    worst, at, _ = worst_retention(collapsed)
    assert worst == pytest.approx(0.01) and at == 1, (
        "the flat configuration leaked into the minimum, so a series that "
        "collapsed entirely would report 100% retention and pass the gate")

    assert worst_retention([1.0]) == (1.0, 0, 1.0), (
        "a single configuration has nothing to compare against; it must not "
        "raise, and it must not claim a failure")


# ---------------------------------------------------------------------------
# The cutoff-comment contradiction, and the two blind spots that let it ship.
#
# `Graphene/dft/lattice_encut450/INCAR` carried the 700 eV template's
# `! NOT the production 450` comment beside `ENCUT = 450`, which reads as if
# the scan measured the wrong cutoff. Two separate gates failed to say so:
# the material's config did not declare the 450 scan, so `--check` never
# looked in that directory at all; and `_same_file` compares parsed tags,
# which drops comments, so it would have called the file identical even if it
# had looked. Both are fixed, and both fixes are pinned here.
# ---------------------------------------------------------------------------


@needs_script
def test_a_contradicting_incar_comment_is_reported_not_swallowed(gen, tmp_path):
    """A comment that differs must be named, and must not become a refusal."""
    base = gen.INCAR_STRESS
    assert "ENCUT  =  450" in base, "the fixture no longer matches the template"

    same = tmp_path / "INCAR_same"
    same.write_text(base)
    assert gen._same_file(str(same), base) == (True, [])

    # Only the comment differs. Materially identical, but it must be reported.
    lied = tmp_path / "INCAR_lied"
    lied.write_text(base.replace(
        "ENCUT  =  450          (the production cutoff, to match h-BN and MoS2)",
        "ENCUT  =  450          ! NOT the production 450 -- see below"))
    agree, tags = gen._same_file(str(lied), base)
    assert agree, "a comment is not physics and must not block regeneration"
    assert tags == ["the comment on ENCUT"], tags

    # The value itself differing is a real clash and stays one, comment or no.
    wrong = tmp_path / "INCAR_wrong"
    wrong.write_text(base.replace("ENCUT  =  450", "ENCUT  =  700"))
    assert gen._same_file(str(wrong), base)[0] is False


@needs_script
def test_the_benign_difference_message_names_what_it_found(gen):
    """It used to say "parallelisation" for every benign difference."""
    assert gen._why_benign(["NCORE"]) == "parallelisation, not physics"
    assert gen._why_benign(["the comment on ENCUT"]) == "wording, not physics"
    assert gen._why_benign(["NCORE", "the comment on ENCUT"]) == (
        "parallelisation and wording, not physics")


@needs_script
def test_every_material_with_a_450_scan_on_disk_declares_it(gen):
    """A scan `--check` cannot see is a scan nothing has ever verified.

    Graphene's `lattice_encut450/` held seven finished runs and a published
    result while its config still said `lattice_cutoffs=(700,)`, so the
    generator walked straight past the directory.
    """
    for mat, cfg in gen.MATERIALS.items():
        if not cfg.get("lattice"):
            continue
        on_disk = os.path.isdir(
            os.path.join(EXAMPLES, mat, "dft", "lattice_encut450"))
        declared = 450 in cfg.get("lattice_cutoffs", (700,))
        assert on_disk == declared, (
            f"{mat}: lattice_encut450/ on disk={on_disk} but "
            f"lattice_cutoffs declares 450={declared}. A scan on disk that "
            "the config does not declare is never checked against the "
            "generator; a declared one with no directory writes an empty set.")


@needs_script
def test_graphene_states_the_lattice_constant_it_was_actually_rolled_from(gen):
    """The note said 2.4660 A where the sheet is 2.4680 A.

    That is 0.067 % in `a`, and at graphene's measured sensitivity it is worth
    about 1.9 pp in phi^CI -- larger than the -1.1 % residual the whole
    graphene thread is about. The note is copied verbatim into the shipped
    manifests, so a reader rolling from the quoted value would reproduce a
    different sheet.
    """
    import numpy as np
    lines = open(os.path.join(EXAMPLES, "Graphene", "POSCAR")).read().splitlines()
    scale = float(lines[1].split()[0])
    a = np.linalg.norm(np.array([float(x) for x in lines[2].split()[:3]]) * scale)
    note = gen.MATERIALS["Graphene"]["note"]
    assert f"{a:.4f} A" in note, (
        f"the note must quote the sheet's own a = {a:.4f} A; it says: "
        f"{note.splitlines()[0]}")
    assert "2.4660 A" not in note, "the superseded constant is back"


@needs_script
def test_the_historical_banner_is_idempotent_and_keeps_the_record(gen, tmp_path):
    """Prepending the banner must never touch the record beneath it."""
    body = "# A scan\n\nSome prose that is the record.\n"
    p = tmp_path / "MANIFEST.md"
    p.write_text(body)

    gen._banner_historical(str(tmp_path), "hBN", "centred on a = 2.5040 A",
                           check=False)
    once = p.read_text()
    assert gen.HISTORICAL_BANNER in once
    assert once.endswith(body), "the record below the banner was altered"

    gen._banner_historical(str(tmp_path), "hBN", "centred on a = 2.5040 A",
                           check=False)
    assert p.read_text() == once, "a second run duplicated the banner"


@needs_script
def test_the_banner_check_reports_rather_than_writes(gen, tmp_path, capsys):
    """`--check` must not modify the tree it is checking."""
    body = "# A scan\n\nThe record.\n"
    p = tmp_path / "MANIFEST.md"
    p.write_text(body)
    gen._banner_historical(str(tmp_path), "MoS2", "centred on a = 3.1800 A",
                           check=True)
    assert p.read_text() == body, "--check wrote to the file"
    assert "does not say so" in capsys.readouterr().out


@needs_script
def test_every_historical_scan_on_disk_carries_the_banner(gen):
    """The prose in these files describes a sheet the tree no longer holds."""
    for mat, cfg in gen.MATERIALS.items():
        for encut in (cfg.get("lattice_historical") or {}):
            sub = "lattice" if encut == 700 else f"lattice_encut{encut}"
            path = os.path.join(EXAMPLES, mat, "dft", sub, "MANIFEST.md")
            if not os.path.exists(path):
                continue
            text = open(path).read()
            assert text.startswith(gen.HISTORICAL_BANNER), (
                f"{mat}/dft/{sub}/MANIFEST.md is a finished record of a "
                "superseded sheet and must say so in its first line")
            assert "example_old_cell_not_relaxed" in text[:900], (
                f"{mat}: the banner must say where the superseded sheet went")


# ---------------------------------------------------------------------------
# POTCAR instructions, and the Born-charge pair.
#
# The manifests built their `cat .../POTCAR` lines from chemical symbols --
# `cfg["bond"]` or the POSCAR species line -- so they told a reader to
# `cat Mo/POTCAR S/POTCAR` where every MoS2 run used **Mo_sv**, and likewise
# W_sv for WSe2 and Sn_d for SnS2. Three of six materials were wrong in every
# tube, lattice and BEC manifest. Following the instruction silently builds a
# different potential: the charges change and nothing says so. For
# `BEC_relaxed_cell/` that would be fatal rather than untidy, because the run
# exists only to be differenced against `BEC/`.
# ---------------------------------------------------------------------------


def _real_potcar_names(mat):
    """The PAW directory names some finished run of `mat` used, or None."""
    root = os.path.join(EXAMPLES, mat)
    for dirpath, _, files in sorted(os.walk(root)):
        if "POTCAR" not in files:
            continue
        names = []
        with open(os.path.join(dirpath, "POTCAR"), errors="ignore") as fh:
            for line in fh:
                if "TITEL" in line:
                    parts = line.split("=")[1].split()
                    if len(parts) >= 2:
                        names.append(parts[1])
        if names:
            return names
    return None


@needs_script
def test_potcar_instructions_name_the_potential_that_was_actually_used(gen):
    """Every shipped `cat .../POTCAR` line must match a real POTCAR."""
    import glob
    checked = 0
    mats = ("hBN", "MoS2", "WSe2", "SnS2", "Graphene", "Phosphorene")
    if all(_real_potcar_names(m) is None for m in mats):
        pytest.skip("no POTCAR on disk; they are licensed and never shipped")
    for mat in mats:
        real = _real_potcar_names(mat)
        if real is None:
            continue
        for path in glob.glob(os.path.join(EXAMPLES, mat, "**", "MANIFEST.md"),
                              recursive=True):
            text = open(path).read()
            for line in text.splitlines():
                if "/POTCAR" not in line:
                    continue
                if not (line.lstrip().startswith(("cat ", "cp ", "POTCAR:"))
                        or "`cat " in line or "`cp " in line):
                    continue
                named = re.findall(r"([A-Za-z][A-Za-z_0-9]*)/POTCAR", line)
                if not named:
                    continue
                # Historical records describe a tree that no longer exists and
                # are deliberately not regenerated; they carry a banner saying
                # so. Everything else must be right.
                if text.startswith(gen.HISTORICAL_BANNER):
                    continue
                assert named == real, (
                    f"{os.path.relpath(path, EXAMPLES)} says {named} where "
                    f"{mat}'s runs used {real}:\n  {line.strip()}")
                checked += 1
    assert checked >= 8, (
        f"only {checked} POTCAR lines checked -- the matcher stopped matching, "
        "which would make this test pass by finding nothing")


@needs_script
def test_potcar_names_says_when_it_could_not_read_them(gen, tmp_path):
    """A guessed flavour must never be passed off as the verified one."""
    cfg = {"bond": ("Mo", "S", 3), "poscar": "MoS2/POSCAR"}
    # Real material: read from the tree, and marked verified. POTCARs are
    # licensed and never shipped, so a fresh clone has only the second half.
    if _real_potcar_names("MoS2") is not None:
        names, verified = gen.potcar_names("MoS2", cfg["bond"][:2])
        assert verified and names == _real_potcar_names("MoS2")
        assert "unverified" not in gen.potcar_line("MoS2", cfg)
        assert "UNVERIFIED" not in gen.potcar_cmd("MoS2", ["Mo", "S"])

    # A material with no POTCAR anywhere: falls back, and says so.
    names, verified = gen.potcar_names("NoSuchMaterial", ("X", "Y"))
    assert not verified and names == ["X", "Y"]
    assert "unverified" in gen.potcar_line(
        "NoSuchMaterial", {"bond": ("X", "Y", 3)})
    assert gen.POTCAR_UNVERIFIED in gen.potcar_cmd("NoSuchMaterial", ["X", "Y"])


@needs_script
def test_the_born_charge_pair_differs_only_in_the_lattice_constant(gen):
    """`BEC_relaxed_cell/` is subtracted from `BEC/`, so nothing else may move.

    Changing the cutoff as well would confound `dZ*/da` with `dZ*/dE_cut` --
    which is exactly the arithmetic that made the graphene prediction wrong.
    """
    import numpy as np
    for mat, cfg in gen.MATERIALS.items():
        if not cfg.get("bec_sheet"):
            continue
        old = os.path.join(EXAMPLES, mat, "BEC")
        new = os.path.join(EXAMPLES, mat, gen.BEC_RELAXED)
        if not os.path.isdir(new):
            continue
        for f in ("INCAR", "KPOINTS"):
            assert (open(os.path.join(old, f)).read()
                    == open(os.path.join(new, f)).read()), (
                f"{mat}: {f} differs between BEC/ and {gen.BEC_RELAXED}/; the "
                "pair must differ in the lattice constant and nothing else")

        def a_of(p):
            L = open(p).read().splitlines()
            s = float(L[1].split()[0])
            return np.linalg.norm(
                np.array([float(x) for x in L[2].split()[:3]]) * s)

        a_old, a_new = (a_of(os.path.join(d, "POSCAR")) for d in (old, new))
        assert abs(a_old - a_new) > 1e-4, (
            f"{mat}: both BEC POSCARs are at a = {a_old:.5f} A, so the pair "
            "measures nothing")
        sheet = a_of(os.path.join(EXAMPLES, cfg["poscar"]))
        assert abs(a_new - sheet) < 1e-6, (
            f"{mat}: {gen.BEC_RELAXED}/ is at {a_new:.5f} A, not the current "
            f"sheet's {sheet:.5f} A")
        # And the POTCAR, if one has been placed, must be the same one.
        po, pn = (os.path.join(d, "POTCAR") for d in (old, new))
        if os.path.exists(po) and os.path.exists(pn):
            assert open(po, "rb").read() == open(pn, "rb").read(), (
                f"{mat}: the two BEC runs use different POTCARs, so their "
                "difference carries the potential as well as `a`")


@needs_script
def test_the_bec_manifest_claims_unmodified_only_when_it_is_true(gen):
    """The sentence was unconditional, and false exactly where it mattered."""
    for mat, cfg in gen.MATERIALS.items():
        if not cfg.get("bec"):
            continue
        p = os.path.join(EXAMPLES, mat, "BEC", "MANIFEST.md")
        if not os.path.exists(p):
            continue
        text = open(p).read()
        if cfg.get("bec_sheet"):
            assert "unmodified" not in text.split("## ")[0], (
                f"{mat}/BEC/ is at {cfg['bec_sheet']}, not at the current "
                "sheet, so its manifest must not call the cell unmodified")
            assert cfg["bec_sheet"] in text, (
                f"{mat}/BEC/MANIFEST.md must name the sheet it actually ran "
                "at")
            assert gen.BEC_RELAXED in text, (
                f"{mat}/BEC/MANIFEST.md must point at its relaxed-cell "
                "counterpart")
        else:
            assert "unmodified" in text, (
                f"{mat}/BEC/ is at the current sheet and should say so")


@needs_script
def test_the_roll_control_is_refreshed_outside_the_seeding_path(gen):
    """It used to be reachable only from `seed_relaxed_from_mlip`.

    That runs once, at seeding time, so everything the control's manifest said
    froze there -- which is how three of them kept telling a reader to
    `cat Mo/POTCAR` long after the POTCAR line was corrected everywhere else.
    """
    import inspect
    src = inspect.getsource(gen.write_relaxed_set)
    assert "_write_roll_control" in src, (
        "write_relaxed_set runs on every invocation and is the only place "
        "that can keep a seeded series' roll control current")
    assert "not check" in src, (
        "--check must not write; the refresh has to be gated on it")


@needs_script
def test_the_seeding_backend_is_read_back_from_the_provenance(gen, tmp_path):
    """So the control can be refreshed without the caller knowing the model."""
    (tmp_path / "PROVENANCE.md").write_text(
        "# x\n\n**`POSCAR_NN.vasp` here is NOT the rigid roll.** It is the "
        "roll relaxed by the\n`mace` machine-learned potential (`medium`, "
        "fmax `0.005` eV/Ang, `lbfgs`), written by\n`x`.\n")
    assert gen.seeded_backend(str(tmp_path)) == "mace"
    # No provenance at all: the default, not a crash.
    assert gen.seeded_backend(str(tmp_path / "nope")) == "orb"


def test_the_stale_bec_notice_stops_asking_once_it_has_been_answered(
        gen, capsys):
    """`--check` must not send a reader after an experiment already done.

    The notice fires whenever `bec_sheet` is set, which is permanent -- the
    finished `BEC/` run is at the superseded `a` for good. So the branch
    that phrases it as an open question has to be gated on whether
    `BEC_relaxed_cell/` holds a finished run, not on the staleness alone.
    Both materials have one now, so the open phrasing is unreachable here
    and only the sabotage below exercises it.
    """
    if not all(os.path.exists(os.path.join(EXAMPLES, m, "BEC_relaxed_cell",
                                           "OUTCAR"))
               for m in ("hBN", "MoS2")):
        pytest.skip("no finished BEC_relaxed_cell runs on disk")
    said = []
    for mat in ("hBN", "MoS2"):
        capsys.readouterr()
        gen.write_bec(mat, gen.MATERIALS[mat], True)
        said.append(capsys.readouterr().out)
    out = "\n".join(said)
    stale = [ln for ln in out.splitlines()
             if "NOT at this sheet" in ln and "BEC" in ln]
    assert len(stale) == 2, (
        f"expected the stale-BEC notice for exactly h-BN and MoS2, got "
        f"{len(stale)}: {stale}\n{out}")
    for line in stale:
        assert "answers whether Z* moves with a" not in line, (
            f"--check still asks a question both runs have answered: {line}")
        assert "--born" in line, (
            f"the notice does not say where the answer is: {line}")

    # The open phrasing must still exist, or the gate is a deletion rather
    # than a gate -- and a material whose second run has not been submitted
    # would then get no notice at all.
    src = open(os.path.join(HERE, "examples", "generate_ci_sets.py")).read()
    assert "answers whether Z* moves with a" in src, (
        "the open-question branch was removed rather than gated, so a "
        "material awaiting its BEC_relaxed_cell run is told nothing.")


@pytest.mark.parametrize("shift_A,verdict,word", [
    (0.003, True, "ONE BASIN"),
    (0.020, None, "INCONCLUSIVE"),
    (0.080, False, "TWO BASINS"),
])
def test_the_roll_control_reads_displacements_in_angstrom(
        tmp_path, monkeypatch, capsys, shift_A, verdict, word):
    """A planted shift must come back at its own size.

    `Structure` is in nm and the thresholds are in Angstrom. `roll_control`
    compared the two directly, so every displacement read ten times small:
    0.020 A was reported as 2.00 mA and passed a 5 mA gate it had failed.
    The margin it printed was a further factor of 1000 out.
    """
    mod = _ana()
    src = os.path.join(EXAMPLES, "hBN", "dft", "nanotubes_CI",
                       "POSCAR_00.vasp")
    lines = open(src).read().splitlines()
    n = sum(int(x) for x in lines[6].split())
    assert lines[7].strip().lower().startswith("d"), "expected Direct"
    moved = list(lines)
    x, y, z = (float(v) for v in lines[8].split()[:3])
    c = float(lines[4].split()[2]) * float(lines[1])
    # one atom along the axis; removing the mean leaves (n-1)/n of it there
    moved[8] = f"  {x:.16f} {y:.16f} {z + shift_A * n / (n - 1) / c:.16f}"
    for sub, body in (("nanotubes", moved),
                      ("nanotubes_roll_control", lines)):
        run = tmp_path / sub / "00.vasp"
        run.mkdir(parents=True)
        (run / "CONTCAR").write_text("\n".join(body) + "\n")
    (tmp_path / "nanotubes" / "PROVENANCE.md").write_text("seeded")
    monkeypatch.setattr(mod, "converged", lambda p: True)
    monkeypatch.setattr(mod, "read_outcar_energy", lambda p: -1.0)

    got = mod.roll_control("hBN", {"relaxed": "nanotubes"}, str(tmp_path))
    out = capsys.readouterr().out
    assert got is verdict, out
    assert word in out, out
    m = re.search(r"max \|dr\|[^\n]*?([\d.]+) mA", out)
    assert float(m.group(1)) == pytest.approx(1000 * shift_A, abs=0.02), out
    if verdict:
        margin = float(re.search(r"ONE BASIN: ([\d.]+)x", out).group(1))
        assert margin == pytest.approx(0.005 / shift_A, abs=0.06), out
