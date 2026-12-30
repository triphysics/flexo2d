"""Execute the code in the documentation, and check the output it claims.

Prose rots silently. Over the life of this package the documentation has
drifted from the code twice in ways a reader would have hit immediately:
a block calling ``fx.FlexoCalculation`` after that class moved to the
retired harmonic pipeline, and a printed table whose numbers were from an
earlier default. Neither was caught by anything, because nothing ran the
documentation.

So this module does. Every ``python`` block in ``README.md`` and
``docs/*.md`` is executed, in order, sharing one namespace per file -- the
same contract a reader works under when they read a page top to bottom and
paste as they go. A block that uses a name no earlier block defined is a
bug in the documentation, and this is what reports it.

Markers
-------
Two HTML comments control the runner. They are invisible in rendered
Markdown, so a reader never sees them:

``<!-- docs-test: skip why -->``
    Do not execute the next block. For blocks needing DFT output files
    that are too large to keep in the repository, or an optional
    dependency. The reason is required and is printed by
    :func:`test_every_skip_has_a_reason`, so skips cannot quietly
    accumulate.

``<!-- docs-test: output -->``
    The next unlabelled block is the preceding Python block's stdout, and
    must match it. Comparison is per line on whitespace-separated tokens,
    so changing a column width is fine and changing a number is not.

Working directory
-----------------
Blocks run in a temporary directory with ``examples/`` symlinked in, so
the relative paths in the documentation resolve while anything a block
writes lands in the temporary directory instead of the repository. A
block that writes into ``examples/`` would reach the real tree; none do,
and a review should keep it that way.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import pathlib
import ast
import importlib.metadata
import re
import subprocess
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

DOC_FILES = ([ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")))

MARKER = re.compile(r"<!--\s*docs-test:\s*(skip|output)\b(.*?)-->", re.S)
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.S | re.M)


class Block:
    """One fenced block, with its marker and its position."""

    def __init__(self, path: pathlib.Path, lang: str, body: str,
                 line: int, marker: str | None, reason: str):
        self.path = path
        self.lang = lang
        self.body = body
        self.line = line
        self.marker = marker
        self.reason = reason.strip()

    @property
    def where(self) -> str:
        return f"{self.path.relative_to(ROOT)}:{self.line}"

    def __repr__(self) -> str:                       # pragma: no cover
        return f"<Block {self.where} {self.lang or 'output'}>"


def read_blocks(path: pathlib.Path) -> list[Block]:
    """Every fenced block in `path`, with any marker that precedes it."""
    text = path.read_text()
    out = []
    for m in FENCE.finditer(text):
        line = text[:m.start()].count("\n") + 1
        # a marker may sit on the preceding line, or a blank line before
        head = text[max(0, m.start() - 200):m.start()]
        tail = head.rsplit("```", 1)[-1]
        found = list(MARKER.finditer(tail))
        marker = found[-1].group(1) if found else None
        reason = found[-1].group(2) if found else ""
        out.append(Block(path, m.group(1), m.group(2), line, marker, reason))
    return out


def all_blocks() -> list[Block]:
    return [b for p in DOC_FILES for b in read_blocks(p)]


@pytest.fixture
def doc_cwd(tmp_path, monkeypatch):
    """A scratch directory where the documentation's paths resolve.

    ``examples/`` is symlinked rather than copied: it holds DFT output
    that is far too large to duplicate per test.
    """
    (tmp_path / "examples").symlink_to(ROOT / "examples")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _same_output(got: str, want: str) -> bool:
    """Compare per line on tokens, so column widths may change freely."""
    def norm(s):
        return [ln.split() for ln in s.strip().splitlines() if ln.strip()]
    return norm(got) == norm(want)


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: p.name)
def test_the_code_in_the_documentation_runs(path, doc_cwd):
    """Run every Python block in one file, sharing a namespace.

    The shared namespace is the point: a reader reads a page in order, so
    a block may use what an earlier block defined, and only that. A
    ``NameError`` here means the page cannot be followed as written.
    """
    blocks = read_blocks(path)
    namespace: dict = {"__name__": "__doc_example__"}
    last_stdout: str | None = None

    for i, block in enumerate(blocks):
        if block.lang == "python":
            if block.marker == "skip":
                last_stdout = None
                continue
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(textwrap.dedent(block.body), block.where,
                                 "exec"), namespace)
            except Exception as exc:
                pytest.fail(
                    f"{block.where}: the documented code raised "
                    f"{type(exc).__name__}: {exc}\n\n"
                    f"{textwrap.indent(block.body.rstrip(), '    ')}\n\n"
                    "Either fix the documentation or mark the block with "
                    "<!-- docs-test: skip <reason> -->.")
            last_stdout = buf.getvalue()
            continue

        if block.marker == "output":
            assert block.lang == "", (
                f"{block.where}: an output block must be unlabelled, "
                f"found ```{block.lang}")
            assert last_stdout is not None, (
                f"{block.where}: marked as output but no Python block ran "
                "before it")
            assert _same_output(last_stdout, block.body), (
                f"{block.where}: the documented output no longer matches "
                f"what the code prints.\n\n"
                f"--- documented ---\n{block.body.rstrip()}\n\n"
                f"--- actual ---\n{last_stdout.rstrip()}")


def test_the_documentation_has_code_to_run():
    """Guard against the runner silently matching nothing."""
    python = [b for b in all_blocks() if b.lang == "python"]
    assert len(python) >= 9, (
        f"only {len(python)} Python blocks found; the fence regex has "
        "probably stopped matching")
    assert sum(1 for b in python if b.marker != "skip") >= 8


def test_every_skip_has_a_reason():
    """A skip without a reason is how coverage quietly disappears."""
    for b in all_blocks():
        if b.marker == "skip":
            assert b.reason, (
                f"{b.where}: <!-- docs-test: skip --> needs a reason, so "
                "that why it is unrunnable stays on the record")


def test_at_least_some_output_is_checked():
    """The printed tables are where stale numbers hide."""
    checked = [b for b in all_blocks() if b.marker == "output"]
    assert len(checked) >= 4, (
        f"only {len(checked)} output blocks are checked; printed tables "
        "are exactly where numbers go stale")


# --------------------------------------------------------------------------
# the same contract for the examples inside docstrings
# --------------------------------------------------------------------------
DOCSTRING_BLOCK = re.compile(
    r"\.\. code-block:: python\n\n((?:[ \t]+.*\n|\n)+)")

#: Module docstring examples that genuinely cannot run, with the reason.
#: An explicit list rather than a marker syntax, because a marker would show
#: up in the rendered documentation and there are only a handful.
DOCSTRING_SKIP = {
    "flexo2d/__init__.py":
        "the quick start reads CHGCAR, LOCPOT and POTCAR from a DFT run",
}


def docstring_blocks() -> list[tuple[str, str]]:
    """``(module path, source)`` for every docstring example."""
    import ast

    out = []
    for path in sorted((ROOT / "flexo2d").rglob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
        rel = str(path.relative_to(ROOT))
        for m in DOCSTRING_BLOCK.finditer(doc):
            out.append((rel, textwrap.dedent(m.group(1))))
    return out


def test_the_examples_in_module_docstrings_run(doc_cwd):
    """A docstring example is the first thing a reader copies.

    These were sketches: none had an import line and every one pointed at
    a ``POSCAR.unitcell`` that does not exist, so none of them could be
    pasted and run. Being terse is fine; being unrunnable is not, and
    nothing was checking.
    """
    blocks = docstring_blocks()
    assert len(blocks) >= 4, f"only {len(blocks)} docstring examples found"
    ran = 0
    for rel, src in blocks:
        if rel in DOCSTRING_SKIP:
            continue
        try:
            exec(compile(src, f"{rel} (docstring)", "exec"), {})
        except Exception as exc:
            pytest.fail(
                f"{rel}: the docstring example raised "
                f"{type(exc).__name__}: {exc}\n\n"
                f"{textwrap.indent(src.rstrip(), '    ')}\n\n"
                "Either fix it or add the module to DOCSTRING_SKIP with a "
                "reason.")
        ran += 1
    assert ran >= 3, f"only {ran} docstring examples actually ran"


def test_every_docstring_skip_names_a_real_module_and_a_reason():
    paths = {rel for rel, _ in docstring_blocks()}
    for rel, reason in DOCSTRING_SKIP.items():
        assert rel in paths, (
            f"{rel} is in DOCSTRING_SKIP but has no docstring example; "
            "the entry is stale")
        assert reason.strip(), f"{rel} is skipped without a reason"


# --------------------------------------------------------------------------
# numbers taken from somebody else's paper
# --------------------------------------------------------------------------
#: Springolo, Royo & Stengel, PRL **127**, 216801 (2021), Table I, in nV.m.
#: Misquoting these would misrepresent published work, so they get one home
#: and a test, rather than being retyped into prose each time.
#: All eight rows, as (clamped-ion, lattice-mediated, total). Transcribed
#: from arXiv:2010.08470v4 and checked two ways: `CI + LM = total` for every
#: row (below), and against the copies in `examples/analyse_dft_sets.py`.
#: Five of these are materials this project has not run; they are here so
#: that adding one does not mean retyping somebody else's numbers.
TABLE_I = {
    "hBN":          (-0.0381, -0.1628, -0.2009),
    "MoS2":         (-0.2704, -0.0565, -0.3269),
    "Graphene":     (-0.1134,  0.0000, -0.1134),
    "Silicene":     ( 0.0585,  0.0000,  0.0585),
    "Phosphorene":  ( 0.2320, -0.0151,  0.2170),   # zigzag
    "Phosphorene_armchair": (-0.0130, -0.0461, -0.0591),
    "WSe2":         (-0.3158, -0.0742, -0.3899),
    "SnS2":         ( 0.1864,  0.1728,  0.3592),
}

#: Table 5 of the **Supplemental Material**, same paper: the identical
#: quantities recomputed with PBE instead of LDA.
#:
#: This is the table to compare our numbers against, and missing it was the
#: single largest error in this project's benchmark. Table I of the main text
#: is **LDA**; everything we compute is **PBE**. The reference's own LDA->PBE
#: changes are +9.8 % (C), +7.5 % (P zigzag), +31.8 % (BN), +22.1 % (MoS2),
#: -49.2 % (Si) and a sign flip for P (armchair) -- so comparing PBE with
#: Table I measures the functional difference and attributes it to us.
#:
#: Their own words: "the deviations from the LDA values are relatively minor,
#: and amount to about 10 % in most cases. Larger relative changes only occur
#: in coefficients that were already small in the first place; examples are
#: silicene, P (armchair), and the CI coefficient of BN."
TABLE_V_GGA = {
    "Graphene":     (-0.1245,  0.0000, -0.1245),
    "Silicene":     ( 0.0297,  0.0000,  0.0297),
    "Phosphorene":  ( 0.2495, -0.0105,  0.2390),   # zigzag
    "Phosphorene_armchair": ( 0.0372, -0.0311,  0.0062),
    "hBN":          (-0.0502, -0.1760, -0.2262),
    "MoS2":         (-0.3301, -0.0395, -0.3696),
    "WSe2":         (-0.3739, -0.0531, -0.4269),
    "SnS2":         ( 0.1763,  0.1467,  0.3229),
}

#: Equilibrium structures the reference relaxed, Table 2 of the Supplemental
#: Material, as (a, b, h) in Angstrom with `h` the half-thickness. LDA, so
#: systematically tighter than our PBE cells. Recorded because it settles
#: which phosphorus allotrope the paper studied: `a != b` with h = 1.055 A is
#: BLACK (puckered) phosphorene, not blue. The paper never names the
#: allotrope; this table and the sentence "most systems considered in this
#: work (phosphorene is the only exception) are isotropic in plane" are what
#: establish it.
TABLE_II_STRUCTURES = {
    "Graphene":    (2.443, 2.443, 0.0000),
    "Silicene":    (3.814, 3.814, 0.215),
    "Phosphorene": (3.267, 4.363, 1.055),
    "hBN":         (2.473, 2.473, 0.0000),
    "MoS2":        (3.121, 3.121, 1.553),
    "WSe2":        (3.246, 3.246, 1.664),
    "SnS2":        (3.618, 3.618, 1.468),
}

PUBLISHED_TABLE_I = {
    f"{mat} {part}": v
    for mat, row in TABLE_I.items()
    for part, v in zip(("clamped-ion", "lattice-mediated", "total"), row)
}

#: The GGA table, same treatment. These are the values the prose now quotes,
#: so they are the ones a retyping slip would land in -- guarding only the
#: LDA copies left the numbers actually in use unguarded.
PUBLISHED_TABLE_V = {
    f"{mat} {part} (GGA)": v
    for mat, row in TABLE_V_GGA.items()
    for part, v in zip(("clamped-ion", "lattice-mediated", "total"), row)
}


@pytest.mark.parametrize("name,table",
                         [("Table I (LDA)", "TABLE_I"),
                          ("Table 5 (GGA)", "TABLE_V_GGA")])
def test_both_published_tables_add_up(name, table):
    """`CI + LM = total` in every row of both, a check on the typing.

    The decomposition is exact in the reference, so a transcription slip in
    any of the three numbers shows up here. Eight rows per table, so passing
    this by accident is not plausible. Tolerance 1.01e-4 because the paper
    rounds each entry independently -- WSe2's LDA parts sum to -0.3900
    against a printed total of -0.3899.
    """
    for mat, (ci, lm, tot) in globals()[table].items():
        assert abs(ci + lm - tot) <= 1.01e-4, (
            f"{name}, {mat}: {ci} + {lm} = {ci + lm}, total printed as "
            f"{tot}. One of the three is mistyped.")


def test_the_symmetry_forced_zeros_are_zero_in_both_tables():
    """Graphene's and silicene's lattice-mediated terms must be exactly 0.

    Both are elemental sheets whose two sites form a single symmetry orbit,
    so their Born charges vanish and no ionic displacement can polarize them
    at leading order. A nonzero entry here would mean a misread column.
    """
    for table in (TABLE_I, TABLE_V_GGA):
        for mat in ("Graphene", "Silicene"):
            assert table[mat][1] == 0.0, f"{mat} has a nonzero phi^LM"
        # phosphorene is the counter-example and must NOT be zero: it is
        # elemental too, but lower symmetry permits a lattice-mediated term
        assert table["Phosphorene"][1] != 0.0


def test_the_phosphorus_allotrope_is_black_not_blue():
    """Pin the allotrope, because it decides whether our comparison is valid.

    Our `examples/Phosphorene/POSCAR` is black (puckered) phosphorene:
    orthorhombic Pmna, 4 atoms, a = 3.300 / b = 4.620 A, half-thickness
    1.050 A. Blue phosphorene is a buckled honeycomb with a = b ~ 3.28 A.
    The reference's Table 2 gives a = 3.267, b = 4.363, h = 1.055 -- two
    distinct in-plane constants, so black. If these ever get edited to a
    single lattice constant, the phosphorene comparison is void.
    """
    a, b, h = TABLE_II_STRUCTURES["Phosphorene"]
    assert abs(b / a - 1) > 0.2, (
        f"a = {a}, b = {b}: an isotropic cell would be blue phosphorene, "
        f"a different material from ours")
    assert 0.9 < h < 1.2, f"h = {h} is not black phosphorene's pucker"
    # Ours must be the same structure TYPE, which means an anisotropic cell
    # of the same aspect ratio to within the functional difference -- not the
    # same cell. Their LDA gives b/a = 1.335; our PBE gives 1.400, a 4.8 %
    # difference concentrated in `b`, the armchair axis, which is held by the
    # weaker part of the bonding and is where LDA overbinds most (their
    # b = 4.363 A against our 4.620 A, +5.9 %). Blue phosphorene would be
    # b/a = 1.000 exactly, so 0.15 separates the allotropes with room to
    # spare while tolerating that.
    ours = _cell_from(ROOT / "examples" / "Phosphorene" / "POSCAR")
    assert abs(ours[1] / ours[0] - b / a) < 0.15, (
        f"our b/a = {ours[1] / ours[0]:.3f} against the reference's "
        f"{b / a:.3f}; not the same structure type")
    assert ours[1] / ours[0] > 1.15, "our own cell is not anisotropic either"


def _cell_from(path):
    lines = path.read_text().splitlines()
    scale = float(lines[1].split()[0])
    import math
    out = []
    for k in range(2):
        v = [float(x) for x in lines[2 + k].split()[:3]]
        out.append(scale * math.sqrt(sum(x * x for x in v)))
    return out


def test_the_analyser_quotes_the_same_tables():
    """The second home for these numbers must agree with this one -- and each
    copy must be matched with the right functional.

    `examples/analyse_dft_sets.py` carries its own copies so it can print a
    comparison without importing the test suite. It holds **two**: the GGA
    values it scores against (supplement Table 5) and the LDA values of the
    main text's Table I, which it prints alongside so the functional
    difference stays visible. Checking the GGA copy against Table I is
    precisely the mistake this whole benchmark made, so the pairing is
    asserted, not assumed.
    """
    mod = _analyser()
    for attr, table, what in (("PUBLISHED_SPLIT", TABLE_V_GGA, "GGA"),
                              ("PUBLISHED_SPLIT_LDA", TABLE_I, "LDA")):
        copies = getattr(mod, attr)
        assert copies, f"{attr} is empty"
        for mat, (ci, lm) in copies.items():
            assert mat in table, f"{mat} is not a row of the {what} table"
            assert (ci, lm) == table[mat][:2], (
                f"{what}, {mat}: the analyser says ({ci}, {lm}), the table "
                f"says {table[mat][:2]}")
    # and the two copies must actually differ, or one of them is stale
    shared = set(mod.PUBLISHED_SPLIT) & set(mod.PUBLISHED_SPLIT_LDA)
    assert shared and all(mod.PUBLISHED_SPLIT[m] != mod.PUBLISHED_SPLIT_LDA[m]
                          for m in shared), (
        "the GGA and LDA copies are identical, so one was overwritten with "
        "the other")
    for mat, tot in mod.PUBLISHED_FLEXOVOLTAGE.items():
        assert tot == TABLE_V_GGA[mat][2], (
            f"{mat}: the analyser's total {tot} is not the GGA table's "
            f"{TABLE_V_GGA[mat][2]}; the LDA value is {TABLE_I[mat][2]}")


def test_the_generator_quotes_the_same_tables():
    """A third home for these numbers, and the one that writes them to disk.

    `examples/generate_ci_sets.py` quotes the published split in every
    `MANIFEST.md` it writes, so a stale copy there does not just sit in
    source -- it propagates into the input directories of finished runs,
    where it reads as a record of what the run was compared against. It
    carries the GGA values it scores against and the LDA values of the main
    text alongside, and the pairing is asserted for the same reason the
    analyser's is: scoring PBE against Table I is the mistake this benchmark
    actually made.
    """
    mod = _generator()
    for ci_attr, lm_attr, table, what in (
            ("PUBLISHED_CI", "PUBLISHED_LM", TABLE_V_GGA, "GGA"),
            ("PUBLISHED_CI_LDA", None, TABLE_I, "LDA")):
        ci = getattr(mod, ci_attr)
        assert ci, f"{ci_attr} is empty"
        for mat, val in ci.items():
            assert mat in table, f"{mat} is not a row of the {what} table"
            assert val == table[mat][0], (
                f"{what}, {mat}: {ci_attr} says {val}, the table says "
                f"{table[mat][0]}")
        if lm_attr:
            lm = getattr(mod, lm_attr)
            assert set(lm) == set(ci), (
                f"{ci_attr} and {lm_attr} cover different materials")
            for mat, val in lm.items():
                assert val == table[mat][1], (
                    f"{what}, {mat}: {lm_attr} says {val}, the table says "
                    f"{table[mat][1]}")
    shared = set(mod.PUBLISHED_CI) & set(mod.PUBLISHED_CI_LDA)
    assert shared and all(mod.PUBLISHED_CI[m] != mod.PUBLISHED_CI_LDA[m]
                          for m in shared), (
        "the GGA and LDA copies are identical, so one was overwritten")
    # The printed total, not the sum of the parts. The reference rounds all
    # three entries independently, so for WSe2 and SnS2 -- and only for those
    # two -- the sum differs from the printed total in the last digit.
    # Quoting the sum as the paper's own number is a misquote that looks
    # right, which is why it needs asserting rather than deriving.
    assert set(mod.PUBLISHED_TOTAL) == set(mod.PUBLISHED_CI)
    off = []
    for mat, tot in mod.PUBLISHED_TOTAL.items():
        assert tot == TABLE_V_GGA[mat][2], (
            f"{mat}: PUBLISHED_TOTAL says {tot}, the GGA table prints "
            f"{TABLE_V_GGA[mat][2]} (LDA: {TABLE_I[mat][2]})")
        if abs(mod.PUBLISHED_CI[mat] + mod.PUBLISHED_LM[mat] - tot) >= 5e-5:
            off.append(mat)
    assert sorted(off) == ["SnS2", "WSe2"], (
        f"the rows whose parts do not sum to the printed total are {off}; "
        f"expected exactly WSe2 and SnS2, so either the table was retyped "
        f"or the manifest's footnote now fires on the wrong rows")
    # and the two scripts must agree with each other, not only each with the
    # table -- they are read side by side when a result is being checked.
    ana = _analyser()
    for mat, (ci, lm) in ana.PUBLISHED_SPLIT.items():
        if mat in mod.PUBLISHED_CI:
            assert (mod.PUBLISHED_CI[mat], mod.PUBLISHED_LM[mat]) == (ci, lm), (
                f"{mat}: the generator and the analyser disagree")


def _generator():
    import importlib.util
    path = ROOT / "examples" / "generate_ci_sets.py"
    spec = importlib.util.spec_from_file_location("_gen_tbl", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_gen_tbl"] = mod
    spec.loader.exec_module(mod)
    return mod


def _analyser():
    import importlib.util
    path = ROOT / "examples" / "analyse_dft_sets.py"
    spec = importlib.util.spec_from_file_location("_ana_tbl", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ana_tbl"] = mod
    spec.loader.exec_module(mod)
    return mod


def _prose() -> dict[str, str]:
    files = {}
    for p in DOC_FILES:
        files[str(p.relative_to(ROOT))] = p.read_text()
    for p in sorted((ROOT / "flexo2d").rglob("*.py")):
        files[str(p.relative_to(ROOT))] = p.read_text()
    return files


#: Four decimal places is not specific to a flexovoltage. These pages are
#: full of lengths in nm, energies in eV, strains in per cent and lattice
#: constants in Angstrom, and some of those collide exactly with a published
#: value one digit away: phosphorene's `a = 0.3300` nm against GGA MoS2's
#: clamped-ion `-0.3301`, and an MLIP displacement of `0.0063` nm against the
#: GGA armchair total `+0.0062`. Flagging either is a false alarm, and a
#: false alarm costs more here than a miss, because this check is worth only
#: what it is believed to be worth.
#:
#: So a near-miss is ignored when what follows it marks it as a different
#: quantity. This is deliberately a *suffix* test and not a whitelist of
#: files: a whitelist would exempt whole pages, where this exempts only the
#: numbers that carry the wrong unit.
_OTHER_UNITS = ("nm", "Å", "A", "eV", "%", "e−", "e-", "kB", "N/m", "°",
                "deg", "meV", "V")


#: How each published material is spelled in the prose. A four-decimal
#: flexovoltage is only specific to *a* flexovoltage, not to one material's,
#: and the six materials' values collide across the table: MoS2's own
#: three-tube extrapolation -0.3900 sits one digit from WSe2's published
#: total -0.3899, which is a coincidence between two different materials and
#: not a retyping of either. A quotation of somebody's number is written
#: beside that material's name, so proximity is what separates the two.
_SPELLINGS = {
    "Graphene":    ("graphene", "Graphene"),
    "Silicene":    ("silicene", "Silicene"),
    "Phosphorene": ("hosphorene", "P zigzag", "P (armchair)"),
    "hBN":         ("hBN", "h-BN", "BN"),
    "MoS2":        ("MoS2", "MoS\u2082"),
    "WSe2":        ("WSe2", "WSe\u2082"),
    "SnS2":        ("SnS2", "SnS\u2082"),
}

#: How far from the number the material's name may sit. One markdown table
#: row, generously: the row's own leading cell names the material.
_NAME_WINDOW = 200


def _names_the_material(text: str, start: int, end: int, label: str) -> bool:
    """Is the label's material named near the number ending at `end`?

    A label may carry a direction -- ``Phosphorene_armchair`` -- so the
    material is the part before the underscore. An unmapped material returns
    True, which keeps the typo check firing rather than silently exempting
    it: a missing spelling must not become a hole in the guard.
    """
    mat = label.split()[0].split("_")[0]
    window = text[max(0, start - _NAME_WINDOW):end + _NAME_WINDOW]
    spellings = _SPELLINGS.get(mat)
    if spellings is None:
        return True
    return any(sp in window for sp in spellings)


def _is_another_quantity(text: str, end: int) -> bool:
    """Is the number ending at `end` carrying a unit that is not nV.m?"""
    tail = text[end:end + 12]
    if tail[:1].isdigit():
        return True                      # part of a longer number
    stripped = tail.lstrip(" \u00a0|")
    for unit in _OTHER_UNITS:
        if stripped.startswith(unit):
            after = stripped[len(unit):len(unit) + 1]
            if not after.isalpha():
                return True
    # A column of fixed-width numbers, as `options_table` prints: a run of
    # spaces then another number, with no unit anywhere.
    if tail.startswith("     ") and stripped[:1].isdigit():
        return True
    return False


def _typo_findings(files: dict) -> tuple[list, list]:
    """``(findings, labels_checked)`` over a mapping of name -> text.

    Separate from the test so the test can run it twice: once on the real
    prose, where it must find nothing, and once on prose with a typo planted
    in it, where it must find that. Without the second call the whole check
    passes vacuously the moment `_is_another_quantity` becomes too generous
    -- and "too generous" is a one-character edit.
    """
    findings, checked = [], []
    for label, value in {**PUBLISHED_TABLE_I, **PUBLISHED_TABLE_V}.items():
        # Below about 0.01 nV.m the four-decimal string stops being specific
        # to a flexovoltage. Those entries are also below this package's own
        # absolute scatter of 0.010-0.090, so a typo in one changes no
        # conclusion. The symmetry-forced zeros go for the same reason:
        # hunting for "0.0001" finds coincidences, not typos.
        if abs(value) < 0.01:
            continue
        checked.append(label)
        # decimal arithmetic, not digit arithmetic: the near misses of
        # 0.2009 are 0.2008 and 0.2010, and stepping the last digit alone
        # loses the carry -- which is how the first version of this passed
        # while -0.2009 had been retyped as -0.2010.
        mag = abs(value)
        for near in {f"{mag + 1e-4:.4f}", f"{mag - 1e-4:.4f}"}:
            for sign in ("-", "\u2212", "+", ""):
                bad = sign + near
                for name, text in files.items():
                    for m in re.finditer(re.escape(bad), text):
                        if _is_another_quantity(text, m.end()):
                            continue
                        if not _names_the_material(text, m.start(), m.end(),
                                                   label):
                            continue
                        findings.append((name, bad, label, value))
    return findings, checked


def test_the_published_values_quoted_in_prose_have_no_typos():
    """Catch a transcription slip in somebody else's number.

    For each published value, the strings that differ from it only in the
    last digit must appear nowhere. That is the realistic failure mode --
    retyping -0.2009 as -0.2010 -- and it is checkable without having to
    classify every number in the documentation, most of which are our own
    measurements rather than quotations.

    Both tables are guarded. The GGA copies matter more now, since they are
    the ones the prose quotes; guarding only the LDA ones left the numbers
    actually in use unguarded.
    """
    findings, checked = _typo_findings(_prose())
    assert not findings, "\n".join(
        f"{name} contains {bad!r}, one digit from the published "
        f"{label} = {value:+.4f} nV.m. If that is a real measurement of "
        f"ours, say so next to it; if it is a quotation, it has a typo."
        for name, bad, label, value in findings)

    # Both tables are 8 rows of 3, and the exclusions drop five values (four
    # symmetry-forced zeros and the +0.0062 armchair total). A count well
    # below that means an exclusion has widened until this guards almost
    # nothing, which it cannot notice any other way.
    assert len(checked) >= 40, (
        f"only {len(checked)} of 48 published values were checked; the "
        f"small-value exclusion has widened. Checked: {sorted(checked)}")

    # Positive control. Every exemption in `_is_another_quantity` is a way
    # for this test to stop seeing anything, and a vacuous pass is
    # indistinguishable from a clean one from the outside.
    hbn = TABLE_V_GGA["hBN"][2]
    # The material is named, because that is the realistic slip: a number is
    # mistyped where it is being quoted, which is beside the material it
    # belongs to. `_names_the_material` is what makes this control exercise
    # both halves of the check rather than only the digit arithmetic.
    planted = f"for h-BN the published total is {hbn - 1e-4:+.4f} nV\u00b7m\n"
    hits, _ = _typo_findings({"<planted>": planted})
    assert any(name == "<planted>" for name, *_ in hits), (
        f"a typo planted as {planted.strip()!r} -- one digit from the GGA "
        f"h-BN total {hbn:+.4f}, carrying the right unit -- was not seen. "
        f"The near-miss search or one of the unit exemptions in "
        f"_is_another_quantity has stopped the check working, and it would "
        f"pass silently on real prose.")


def test_the_example_script_is_the_single_source_for_published_values():
    """`analyse_dft_sets.py` compares against these; it must not drift."""
    import ast

    src = (ROOT / "examples" / "analyse_dft_sets.py").read_text()
    tree = ast.parse(src)
    found = None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", "") == "PUBLISHED_FLEXOVOLTAGE"
                        for t in node.targets)):
            found = ast.literal_eval(node.value)
    assert found is not None, (
        "PUBLISHED_FLEXOVOLTAGE has gone from examples/analyse_dft_sets.py; "
        "it is what the density route is scored against")
    for key, value in found.items():
        assert key in TABLE_V_GGA, (
            f"the example script compares against {key}, which is not a row "
            f"of the published table; add it with its citation")
        # GGA, because that is what this package computes. Against the LDA
        # Table I these totals read -0.2009 and -0.3269, and scoring PBE
        # results against those is the error this pairing exists to prevent.
        assert value == TABLE_V_GGA[key][2], (
            f"{key}: the example script says {value:+.4f}, the GGA table "
            f"says {TABLE_V_GGA[key][2]:+.4f} (LDA would be "
            f"{TABLE_I[key][2]:+.4f})")


# --------------------------------------------------------------------------
# structure: one page, one H1; every local link resolving
# --------------------------------------------------------------------------
PROSE = ([ROOT / "README.md", ROOT / "TODO.md"]
         + sorted((ROOT / "docs").glob("*.md")))


def _headings(text: str) -> list[tuple[int, str]]:
    """``(level, title)`` for every heading outside a fenced block."""
    out, in_fence = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{1,6}) (.+)", line)
        if m:
            out.append((len(m.group(1)), m.group(2)))
    return out


def _slug(title: str) -> str:
    """GitHub's anchor rule, near enough for local links."""
    t = re.sub(r"[^\w\s-]", "", title.strip().lower())
    return re.sub(r"\s+", "-", t)


@pytest.mark.parametrize("path", PROSE, ids=lambda p: p.name)
def test_each_page_has_exactly_one_top_level_heading(path):
    """Splitting the README produced a page with four H1s on the first try.

    A document with several H1 headings renders as several documents, and
    Sphinx will treat the extras as siblings of the page title rather than
    sections of it.
    """
    levels = [lvl for lvl, _ in _headings(path.read_text())]
    assert levels.count(1) == 1, (
        f"{path.name} has {levels.count(1)} H1 headings; a page needs "
        "exactly one, with everything else below it")
    assert levels and levels[0] == 1, (
        f"{path.name} does not open with its title")


def test_every_local_link_resolves():
    """Moving text breaks links silently, and it broke two of these.

    Both the file and, where given, the anchor are checked. External
    links are not fetched -- that would make the suite depend on the
    network.
    """
    anchors = {p.name: {_slug(t) for _, t in _headings(p.read_text())}
               for p in PROSE}
    broken = []
    for p in PROSE:
        for m in re.finditer(r"\[[^\]]*\]\(([^)\s]+)\)", p.read_text()):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            rel, _, frag = target.partition("#")
            name = p.name
            if rel:
                if not (p.parent / rel).resolve().exists():
                    broken.append(f"{p.name} -> {target} (no such file)")
                    continue
                name = (p.parent / rel).resolve().name
            if frag and name in anchors and frag not in anchors[name]:
                broken.append(f"{p.name} -> {target} (no such heading)")
    assert not broken, "broken local links:\n  " + "\n  ".join(broken)


# --------------------------------------------------------------------------
# figures that are one claim restated in several places
# --------------------------------------------------------------------------
#: ``name -> (regex capturing the value, the value it must be)``.
#:
#: Only claims that are genuinely *one* measurement restated belong here.
#: Policing duplication by value alone does not work in this repository:
#: ``0.33 %`` is the LVHAR worst case in one place, the MoS2/WSe2 axial
#: strain in another and the ripple-versus-tube agreement in a third, so a
#: bare value match would fail on three unrelated quantities. Each pattern
#: is therefore anchored on the words around the number.
CONSISTENT_FIGURES = {
    # The two significances. Separate entries because a single pattern would
    # capture whichever came first and leave the other free to drift; the
    # second is matched by excluding the one followed by "and".
    "LVHAR gate, mean":
        (r"(\d+\.\d+) ?%(?:\*\*)? (?:mean|average|on average|agreement)",
         "0.17"),
    "LVHAR gate, worst":
        (r"(\d+\.\d+) ?%(?:\*\*)? (?:worst|at worst)", "0.33"),
    "artifact fraction, phosphorene":
        (r"(\d+\.\d+) ?% (?:for phosphorene|the geometric artifact)",
         "99.8"),
    # The clamped-ion ratios. These are the headline result now, they are
    # restated on four pages, and they are the numbers that were wrong for
    # months -- so a copy drifting is exactly the failure to catch.
    # Two forms per material, because they are written both ways: inline in
    # the README's prose and as a cell in validation.md's table. A pattern
    # that only catches the prose form leaves the table free to drift, which
    # is what the first version of this did.
    "clamped-ion ratio, graphene": (r"graphene ×(\d\.\d+)", "0.989"),
    "clamped-ion ratio, graphene (table row)":
        (r"\| graphene \(zigzag\) \|[^\n]*?×(\d\.\d+)", "0.989"),
    "clamped-ion ratio, phosphorene zigzag":
        (r"phosphorene zigzag ×(\d\.\d+)", "1.015"),
    "clamped-ion ratio, phosphorene zigzag (table row)":
        (r"\| phosphorene \(zigzag\) \|[^\n]*?×(\d\.\d+)", "1.015"),
    "clamped-ion ratio, h-BN": (r"h-BN ×(\d\.\d+)", "1.092"),
    "clamped-ion ratio, h-BN (table row)":
        (r"\| h-BN \|[^\n]*?×(\d\.\d+)", "1.092"),
    "clamped-ion ratio, MoS2": (r"MoS₂ ×(\d\.\d+)", "1.093"),
    "clamped-ion ratio, MoS2 (table row)":
        (r"\| MoS₂ \|[^\n]*?×(\d\.\d+)", "1.093"),
    # The heteropolar excess, which the whole WSe2/SnS2 pre-registration
    # tests. If a page says anything but +9.2 %, one of them is stale.
    "heteropolar excess":
        (r"(?:both sit at|sit at|a common) \*\*\+(\d\.\d) ?%\*\*", "9.2"),
    # The re-rolled clamped-ion ratios. Distinguished from the rows above by
    # the word "re-rolled", because the old-sheet values remain true of
    # `nanotubes_CI/` and both are stated on the same pages -- a pattern that
    # caught "h-BN ×" alone would read the two as one figure in conflict.
    "clamped-ion ratio, h-BN re-rolled":
        (r"h-BN re-rolled \*\*×(\d\.\d+)\*\*", "0.992"),
    "clamped-ion ratio, MoS2 re-rolled":
        (r"MoS₂ re-rolled \*\*×(\d\.\d+)\*\*", "1.018"),
    # The ENCUT 450 equilibrium lattice constant of h-BN, which decides
    # whether the sheet the tubes are rolled from is final. Stated in
    # TODO.md, validation.md and method.md.
    # Anchored on "equilibrium" rather than on one phrasing: TODO.md says
    # "moves +0.73 mA = +0.029 %", validation.md "moves by +0.73 mA, which is
    # +0.029 % in `a`" and method.md "the equilibrium `a` moves +0.029 %".
    # A pattern tied to any one of those would bind in one file and leave the
    # other two free to drift, which passes.
    "hBN equilibrium a shift between cutoffs":
        (r"equilibrium[^\n]{0,60}?\+(\d\.\d{3}) ?%", "0.029"),
    "hBN equilibrium a at the production cutoff":
        (r"ENCUT 450 \|[^\n]*?(2\.\d{5}) Å", "2.51378"),
    # MoS2's shift, which refuted the pre-registered prediction that h-BN's
    # would transfer. Two patterns because it is written as a table cell on
    # two pages and as prose on a third, and the prose form is the one most
    # likely to be edited by hand.
    # Deliberately not tied to the bold markers: the figure appears bold in
    # the comparison table and plain in the ENMAX table, and a pattern that
    # required `**` bound to one and left the other free to drift.
    "MoS2 equilibrium a shift between cutoffs (prose)":
        (r"MoS₂ moves only \*\*\+(\d\.\d{4}) ?%\*\*", "0.0059"),
    # The complete split, measured on the re-rolled sheets. All four values
    # appear in both TODO.md and docs/validation.md. phi^LM is the derived
    # term and the two propagated errors are what stop it being read as a
    # measurement, so they are pinned beside the values they qualify.
    "h-BN total, re-rolled sheet":
        (r"\*\*h-BN\*\* ours \| −0\.0498 \| −0\.1721 \| \*\*(−0\.\d{4})\*\*",
         "−0.2219"),
    "MoS2 total, re-rolled sheet":
        (r"\*\*MoS₂\*\* ours \| −0\.3361 \| −0\.0413 \| \*\*(−0\.\d{4})\*\*",
         "−0.3774"),
    "h-BN lattice-mediated, re-rolled sheet":
        (r"\*\*h-BN\*\* ours \| −0\.0498 \| (−0\.\d{4}) \|", "−0.1721"),
    "MoS2 lattice-mediated, re-rolled sheet":
        (r"\*\*MoS₂\*\* ours \| −0\.3361 \| (−0\.\d{4}) \|", "−0.0413"),
    # The same four values as the README states them. The patterns above are
    # tied to the `**h-BN** ours |` table shape, which exists only in TODO.md
    # and validation.md -- so the README's copy, which is the first thing a
    # reader sees, was free to drift from both. It did: it quoted the
    # as-built totals and "+7 %" for months after the re-roll.
    "h-BN total, as the README states it":
        (r"h-BN (−0\.\d{4}) vs −0\.2262", "−0.2219"),
    "MoS2 total, as the README states it":
        (r"MoS₂ (−0\.\d{4}) vs −0\.3696", "−0.3774"),
    "h-BN lattice-mediated, as the README states it":
        (r"h-BN (−0\.\d{4}) vs −0\.1760", "−0.1721"),
    "MoS2 lattice-mediated, as the README states it":
        (r"MoS₂ (−0\.\d{4}) vs −0\.0395", "−0.0413"),
    "propagated error on MoS2 phi^LM":
        (r"φ\^LM with \*\*±(\d\.\d) ?%\*\*", "9.8"),
    "propagated error on hBN phi^LM":
        (r"(?:propagating to \*\*±|good to ±)(\d\.\d) ?%", "1.0"),
    # The refutation rests on the contrast between the next three: the
    # dipole-active coordinate moved under 1 % and phi^LM moved anyway. If
    # they drift apart the argument silently stops being an argument.
    # Two entries rather than one alternation: the test reads group(1),
    # so a branch that does not capture would report None and be read as
    # drift. Both carry the same expected value, which is what ties the
    # table in TODO.md to the prose in validation.md.
    "hBN phi^LM move between the two sheets, as stated in prose":
        (r"\*\*\+(\d\.\d) ?%\*\* for h-BN between", "2.6"),
    "hBN buckling change across the two sheets":
        (r"2\.8–5\.4× smaller\*?\*? \| \*\*−0\.7 % to \+(0\.\d) ?%\*\*",
         "0.1"),
}


def test_each_restated_figure_states_the_same_value_everywhere():
    """A figure repeated across pages must not disagree with itself.

    This does not stop a number being repeated -- repetition is often the
    right thing, since the same measurement is relevant in several
    contexts -- it stops the copies drifting apart.
    """
    for name, (pattern, expected) in CONSISTENT_FIGURES.items():
        found = []
        for p in PROSE:
            text = p.read_text()
            for m in re.finditer(pattern, text):
                found.append((p.name, m.group(1),
                              text[max(0, m.start() - 60):m.end()]))
        assert found, (
            f"{name}: the pattern matches nothing. Either the figure has "
            "gone from the documentation or it has been rephrased, in "
            "which case update CONSISTENT_FIGURES.")
        for where, value, context in found:
            assert value == expected, (
                f"{name}: {where} says {value} where every other place "
                f"says {expected}.\n  ...{context.strip()}")


def test_the_headline_table_is_still_in_the_readme():
    """validation.md names the README as the owner of four figures.

    If the table is emptied or moved, that ownership claim becomes a lie
    and the figures have no home at all.
    """
    readme = (ROOT / "README.md").read_text()
    assert "## How far it has been checked" in readme
    section = readme.split("## How far it has been checked", 1)[1]
    section = section.split("\n## ", 1)[0]
    for token in ("LVHAR", "Springolo", "artifact"):
        assert token in section, (
            f"the README's headline table no longer mentions {token!r}; "
            "docs/validation.md says the README owns that figure")


# --------------------------------------------------------------------------
# the Sphinx build's structural requirements, checked without building
# --------------------------------------------------------------------------
API = ROOT / "docs" / "api"


@pytest.mark.parametrize("path", PROSE, ids=lambda p: p.name)
def test_heading_levels_never_skip(path):
    """H1 straight to H3 is a malformed document.

    Sphinx reports it as ``Non-consecutive header level increase`` and, with
    warnings as errors, refuses to build. It happened immediately after the
    README split: a section that had been an H3 under another H2 kept its
    level when it moved to a page of its own. The one-H1 test did not catch
    it, so this one exists.
    """
    levels = [lvl for lvl, _ in _headings(path.read_text())]
    for before, after in zip(levels, levels[1:]):
        assert after <= before + 1, (
            f"{path.name}: a level-{before} heading is followed by a "
            f"level-{after} one, skipping level {before + 1}")


def test_every_module_has_an_api_page():
    """A new module that nobody can find is undocumented in practice."""
    modules = {p.stem for p in (ROOT / "flexo2d").glob("*.py")
               if p.stem != "__init__"}
    pages = {p.stem for p in API.glob("*.md") if p.stem != "index"}
    missing = modules - pages
    assert not missing, (
        f"no docs/api page for {sorted(missing)}; add one with an "
        "automodule directive and list it in docs/api/index.md")
    extra = pages - modules
    assert not extra, f"docs/api pages for modules that no longer exist: {sorted(extra)}"


def test_every_api_page_points_at_its_module():
    """The pages are generated from a list; a typo would document nothing."""
    for page in sorted(API.glob("*.md")):
        if page.stem == "index":
            continue
        text = page.read_text()
        assert f".. automodule:: flexo2d.{page.stem}" in text, (
            f"{page.name} does not contain an automodule directive for "
            f"flexo2d.{page.stem}")


def test_every_page_is_reachable_from_a_toctree():
    """A page outside every toctree is unreachable in the built docs.

    Sphinx warns about it, and with warnings as errors the build fails --
    but only once the page exists, which is after it has been written and
    forgotten.
    """
    index = (ROOT / "docs" / "index.md").read_text()
    api_index = (API / "index.md").read_text()
    listed = set(re.findall(r"^([\w/-]+)$", index, re.M))
    listed |= set(re.findall(r"^([\w/-]+)$", api_index, re.M))
    for page in sorted((ROOT / "docs").glob("*.md")):
        if page.stem == "index":
            continue
        assert page.stem in listed, (
            f"docs/{page.name} is in no toctree; add it to docs/index.md")
    for page in sorted(API.glob("*.md")):
        if page.stem == "index":
            continue
        assert page.stem in listed, (
            f"docs/api/{page.name} is in no toctree; add it to "
            "docs/api/index.md")


def test_the_sphinx_config_declares_what_the_build_needs():
    """conf.py and the docs extra must not drift apart."""
    conf = (ROOT / "docs" / "conf.py").read_text()

    # Parse the docs extra rather than searching the whole file: the first
    # version of this test matched "numpydoc" in a *comment* in
    # pyproject.toml and passed while the dependency had been deleted.
    pyproject = (ROOT / "pyproject.toml").read_text()
    m = re.search(r"^docs = \[(.*?)\]", pyproject, re.S | re.M)
    assert m, "pyproject.toml has no docs extra"
    requires = re.findall(r'"([A-Za-z0-9_.-]+)', m.group(1))

    # The theme. This is the drift that actually bit: conf.py named furo,
    # the docs extra required furo, furo was not installed, and every build
    # quietly rendered as alabaster. Three things are asserted, and the
    # third is the one the string checks above could never make:
    #
    #   1. conf.py names a theme,
    #   2. the docs extra declares a distribution that provides it,
    #   3. where that distribution is installed, it really does provide it.
    #
    # Plus: the fallback in conf.py must warn, so that even in an
    # environment without the extra the build cannot be silently wrong.
    m_theme = re.search(r'^\s*html_theme = "([\w-]+)"', conf, re.M)
    assert m_theme, "conf.py sets no html_theme"
    theme = m_theme.group(1)
    assert theme != "alabaster", (
        "conf.py's primary html_theme is the bundled fallback; the fallback "
        "is meant to be the ImportError branch, not the choice")

    def _norm(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    providers = {ep.name: _norm(ep.dist.name)
                 for ep in importlib.metadata.entry_points(
                     group="sphinx.html_themes")}
    declared = {_norm(r) for r in requires}
    # Which declared distribution is meant to provide it. Derived from the
    # name rather than hardcoded, so renaming the theme does not need an
    # edit here -- but it must be *one* of them, not none.
    candidates = [d for d in declared if _norm(theme) in d]
    assert candidates, (
        f"conf.py sets html_theme = {theme!r} but the docs extra declares "
        f"no distribution that could provide it; it lists {sorted(declared)}")
    if theme in providers:
        assert providers[theme] in declared, (
            f"the installed provider of the {theme!r} theme is "
            f"{providers[theme]!r}, which the docs extra does not declare")

    assert "_theme_fallback" in conf and "logging" in conf, (
        "conf.py's theme fallback no longer reports itself. A silent "
        "fallback is how the previous theme went months unnoticed: with -W "
        "the warning is what turns a wrong build into a failed one")

    for ext, dist in [("myst_parser", "myst-parser"),
                      ("numpydoc", "numpydoc")]:
        assert ext in conf, f"conf.py no longer loads {ext}"
        assert dist in requires, (
            f"conf.py loads {ext} but the docs extra does not require "
            f"{dist}; it lists {requires}")
    # autodoc cannot import a module whose module-level third-party imports
    # are absent, so every such import must be mocked. The list is DERIVED
    # from the package rather than written here: hardcoding it meant that
    # when sympy left with the harmonic pipeline, this test demanded a mock
    # for an import that no longer happens -- a gate firing on the absence of
    # a problem. Deriving it also catches a *new* module-level dependency,
    # which the hardcoded version never could.
    assert "autodoc_mock_imports" in conf
    mocked = set(re.findall(
        r'"([A-Za-z0-9_.-]+)"',
        conf.split("autodoc_mock_imports")[1].split("]")[0]))
    stdlib_or_own = {"numpy", "flexo2d"}
    needed = set()
    for path in sorted((ROOT / "flexo2d").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:          # module level only, by construction
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots = [(node.module or "").split(".")[0]]
            else:
                continue
            for root in roots:
                if root and root not in stdlib_or_own:
                    if root not in sys.stdlib_module_names:
                        needed.add(root)
    missing = sorted(needed - mocked)
    assert not missing, (
        f"module-level third-party import(s) {missing} are not in "
        f"autodoc_mock_imports ({sorted(mocked)}); a documentation build "
        f"would have to install them")
    unused = sorted(mocked - needed)
    assert not unused, (
        f"autodoc_mock_imports lists {unused}, which nothing in the package "
        f"imports at module level. A mock for an import that never happens "
        f"is dead configuration -- it was sympy's, before the harmonic "
        f"pipeline was split out")


# --------------------------------------------------------------------------
# what the package exposes, and what it deliberately does not
# --------------------------------------------------------------------------
def test_the_ripple_constructors_are_not_in_the_top_level_namespace():
    """Ripples are a diagnostic here, and the API should say so by shape.

    A rippled sheet produces no coefficient in this package, and for MoS2 and
    phosphorene it cannot: only 2 % of an imposed amplitude survives
    relaxation. But `flexo2d.isometric_ripple` sitting beside
    `flexo2d.radial_moment` in one namespace says the opposite, and the
    documentation had grown four separate disclaimers pushing back on it.
    Removing the name is a better fix than repeating the disclaimer, so this
    is the test that keeps it removed.

    The names still work one import down, and the error says so rather than
    being a bare `AttributeError` -- anybody with `fx.ripple_series(...)` in
    a script deserves to be told where it went and why.
    """
    import flexo2d as fx

    moved = fx._MOVED_TO_BUILD
    assert "isometric_ripple" in moved and "ripple_series" in moved
    import flexo2d.build as build
    for name in moved:
        assert name not in fx.__all__, (
            f"{name} is back in flexo2d.__all__, which advertises it as part "
            f"of the coefficient API")
        assert hasattr(build, name), (
            f"{name} is gone from flexo2d.build as well, so it has been "
            f"removed rather than moved")
        with pytest.raises(AttributeError) as exc:
            getattr(fx, name)
        msg = str(exc.value)
        assert f"flexo2d.build.{name}" in msg, (
            f"the error for flexo2d.{name} does not say where it went:\n{msg}")
        assert "diagnostic" in msg and "2 %" in msg, (
            f"the error for flexo2d.{name} does not say *why*, which is the "
            f"part that stops somebody simply re-adding it:\n{msg}")
    # an unrelated missing name must still fail normally
    with pytest.raises(AttributeError) as exc:
        fx.definitely_not_a_real_name
    assert "has no attribute" in str(exc.value)
    assert "flexo2d.build" not in str(exc.value)


def test_the_attic_is_gone_and_nothing_still_points_at_it():
    """The harmonic pipeline left; this checks it left cleanly.

    The attic was 1,498 lines of superseded harmonic ripple fitting,
    kept unshipped in the repository because the record of why a route was
    abandoned is worth having. It has been split out to

        https://github.com/triphysics/flexo2d-fem

    where it is the analytic benchmark for a C1 finite-element solver, so the
    record travelled with the code instead of rotting beside it.

    **This test replaces one that could no longer fail.** The old assertion
    was that the attic is absent from `[tool.setuptools] packages`;
    with the package gone that is true forever and guards nothing -- a gate
    whose result is predetermined, which is this repository's recurring
    defect. What can still go wrong is a dangling reference: a docs page, a
    docstring or an example that imports or links a module nobody ships.
    """
    assert not (ROOT / "flexo2d" / "attic").exists(), (
        "the attic directory is back. If the split is being reverted, revert "
        "test too and restore the wheel exclusion it replaced -- an attic "
        "inside a shipped package is dead code for everybody who installs it")

    # tomllib is 3.11+, and this package supports 3.9.
    try:
        import tomllib
    except ModuleNotFoundError:
        text = (ROOT / "pyproject.toml").read_text()
        m = re.search(r"^packages\s*=\s*(\[[^\]]*\])", text, re.M)
        assert m, "no `packages = [...]` in pyproject.toml"
        packages = ast.literal_eval(m.group(1))
    else:
        with open(ROOT / "pyproject.toml", "rb") as fh:
            cfg = tomllib.load(fh)
        packages = cfg["tool"]["setuptools"]["packages"]
    assert "flexo2d" in packages, "the package itself is not declared"

    stale = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir() or path.suffix not in (".py", ".md", ".toml"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        # The roadmap is exempt because its whole job is to record what was
        # done, including the removal itself: four of its closed items say
        # the attic subpackage is gone, and have to name it to say so. That
        # page was `TODO.md` at the root until 2026-12-16 and the exemption
        # matched on that name; both spellings are listed so the rename
        # cannot silently re-arm the check against a page that is supposed
        # to say this.
        if (rel.startswith((".git/", "build/", "docs/_build/"))
                or rel == "TODO.md"):
            continue
        if "__pycache__" in rel or "egg-info" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for hit in re.finditer(r"flexo2d[./]attic", text):
            line = text[:hit.start()].count("\n") + 1
            stale.append(f"{rel}:{line}")
    assert not stale, (
        f"{len(stale)} reference(s) to a module that no longer exists: "
        f"{stale[:8]}. Each is a broken import or a dead link on a public "
        f"page; point them at https://github.com/triphysics/flexo2d-fem instead")


# Build failures that are about this machine, not about the package. The
# list is an allowlist and the default is to FAIL: an unrecognised error
# must not become a skip, which is how the previous version of this test
# turned `metadata-generation-failed` into a green run for three sessions.
_ENVIRONMENTAL = (
    "could not find a version that satisfies",
    "no matching distribution found",
    "temporary failure in name resolution",
    "network is unreachable",
    "connection refused",
    "connection reset",
    "read timed out",
    "proxyerror",
    "ssl",
    "no module named pip",
    "no module named 'pip'",
)


def _setuptools_floor() -> tuple:
    """The version `[build-system] requires` pins, as a tuple, or ()."""
    text = (ROOT / "pyproject.toml").read_text()
    m = re.search(r"setuptools\s*>=\s*([0-9.]+)", text)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def _installed_setuptools() -> tuple:
    try:
        import setuptools
    except ImportError:                                 # pragma: no cover
        return ()
    digits = re.match(r"(\d+(?:\.\d+)*)", setuptools.__version__)
    return tuple(int(x) for x in digits.group(1).split(".")) if digits else ()


def _build_a_wheel(src, out):
    """Build `src` into `out` and return the wheel, or skip for cause.

    Builds **with** isolation first, because that is what honours
    `[build-system] requires`, and the declaration under test needs a
    setuptools newer than the one installed here (PEP 639's string-form
    `license` is rejected by older versions). Building without isolation
    would fail on a package whose metadata is perfectly valid.

    A failure is only ever a skip when the message is on `_ENVIRONMENTAL`.
    Anything else -- above all a metadata error -- fails the test, because
    an unbuildable package is the defect this test exists to catch.
    """
    import subprocess
    import sys

    def run(isolated):
        cmd = [sys.executable, "-m", "pip", "wheel", ".", "--no-deps",
               "-w", str(out)]
        if not isolated:
            cmd.insert(-2, "--no-build-isolation")
        r = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
        wheels = sorted(out.glob("*.whl")) if out.exists() else []
        return r, (wheels[-1] if wheels else None)

    r, wheel = run(isolated=True)
    if wheel is not None and r.returncode == 0:
        return wheel

    log = ((r.stderr or "") + (r.stdout or "")).lower()
    if any(k in log for k in _ENVIRONMENTAL):
        # No way to fetch the declared build backend. Offline but already
        # new enough is still a real build, so try it before giving up.
        if _installed_setuptools() >= _setuptools_floor() > ():
            r2, wheel2 = run(isolated=False)
            if wheel2 is not None and r2.returncode == 0:
                return wheel2
            r, log = r2, ((r2.stderr or "") + (r2.stdout or "")).lower()
            if not any(k in log for k in _ENVIRONMENTAL):
                pytest.fail(_wheel_failure(r))
        pytest.skip(
            "no build tooling reachable here: setuptools "
            f"{_installed_setuptools() or 'absent'} installed, "
            f"{_setuptools_floor()} declared, and the build backend could "
            "not be fetched. The package metadata was never exercised.")
    pytest.fail(_wheel_failure(r))


def _wheel_failure(r) -> str:
    tail = ((r.stderr or "") + (r.stdout or "")).strip().splitlines()[-25:]
    return ("the package does not build, and the error is not about this "
            "machine -- so it is the package. This is a release blocker: a "
            "wheel that will not build cannot be installed by anyone.\n"
            + "\n".join(tail))


def test_the_built_wheel_ships_the_package_and_nothing_stale(tmp_path):
    """The declaration is not the artifact; this checks the artifact.

    The test above reads pyproject.toml, which is the realistic place for a
    mistake. It would not have caught the thing that actually happened once:
    a stale `build/lib/` from an earlier editable install, which setuptools
    reuses, so the wheel shipped ten modules the declaration did not mention.

    That hazard did not leave with the attic -- it applies to any module
    deleted or renamed from now on -- so the check is kept and generalised:
    every `flexo2d/*.py` in the wheel must still exist on disk. Built from a
    clean copy into `tmp_path`, so neither the repository's `build/` nor its
    `.egg-info` can influence the result, which is the whole point.
    """
    import shutil
    import subprocess
    import sys
    import zipfile

    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(ROOT / "pyproject.toml", src)
    shutil.copy(ROOT / "README.md", src)
    shutil.copy(ROOT / "LICENSE", src) if (ROOT / "LICENSE").exists() else None
    shutil.copytree(ROOT / "flexo2d", src / "flexo2d",
                    ignore=shutil.ignore_patterns("__pycache__"))
    wheel = _build_a_wheel(src, tmp_path / "out")
    names = zipfile.ZipFile(wheel).namelist()

    shipped = {n for n in names
               if n.startswith("flexo2d/") and n.endswith(".py")}
    assert shipped, f"the wheel ships no flexo2d modules at all: {sorted(names)[:8]}"
    phantom = sorted(n for n in shipped if not (ROOT / n).exists())
    assert not phantom, (
        f"the wheel ships {len(phantom)} module(s) that are not in the source "
        f"tree: {phantom[:5]}. From a clean copy a stale build/lib cannot be "
        f"the cause, so the declaration and the tree disagree.")
    assert "flexo2d/density.py" in shipped, (
        f"the wheel is missing flexo2d/density.py, which is the observable. "
        f"Files: {sorted(names)[:8]}")

    # The licence is only served to a user if it is inside the wheel. A
    # correct `license-files` in pyproject.toml is not enough on its own --
    # an older setuptools accepts the key and carries nothing.
    carried = [n for n in names if n.rsplit("/", 1)[-1] == "LICENSE"]
    assert carried, (
        f"the wheel carries no LICENSE, so an installed copy is unlicensed "
        f"whatever pyproject.toml declares. dist-info holds: "
        f"{[n for n in names if '.dist-info/' in n]}")
    body = zipfile.ZipFile(wheel).read(carried[0]).decode()
    assert "BSD 3-Clause" in body, (
        f"the LICENSE carried in the wheel is not the BSD 3-Clause text: "
        f"{body[:120]!r}")

    meta = [n for n in names if n.endswith(".dist-info/METADATA")]
    assert meta, f"the wheel has no METADATA: {sorted(names)[:8]}"
    fields = zipfile.ZipFile(wheel).read(meta[0]).decode()
    for want in ("License-Expression: BSD-3-Clause", "Author: ", "Keywords: ",
                 "Classifier: ", "Project-URL: "):
        assert want in fields, (
            f"the built metadata is missing {want!r}, so the declaration in "
            f"pyproject.toml did not reach the artifact. Got:\n{fields}")


def _unexported_names(sources: dict) -> list[str]:
    """``["label: from flexo2d import name", ...]`` for names flexo2d lacks.

    Takes `{label: source text}` rather than reading files, so the test can
    run it on a synthetic source as a positive control. Without that, every
    allowance below is a way for the check to pass while seeing nothing --
    and widening one is a one-line edit.
    """
    import ast

    import flexo2d

    out = []
    for label, text in sources.items():
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:                      # pragma: no cover
            out.append(f"{label}: will not parse -- {exc}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.module != "flexo2d" or node.level:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if hasattr(flexo2d, alias.name):
                    continue
                # A submodule counts as exported even though `__init__` does
                # not pull it in: flexo2d.plots needs matplotlib and
                # flexo2d.mlip needs ASE, which `import flexo2d` must not
                # require. Checked on disk rather than by importing, so an
                # absent optional dependency is not mistaken for an absent
                # name.
                sub = ROOT / "flexo2d" / alias.name
                if sub.with_suffix(".py").exists() or sub.is_dir():
                    continue
                out.append(f"{label}:{node.lineno}: "
                           f"from flexo2d import {alias.name}")
    return out


def test_every_name_imported_from_flexo2d_actually_exists():
    """Static check that no file imports a name the package does not export.

    This is here because of a near miss. Demoting the ripple constructors out
    of the top-level namespace left `examples/generate_ripples.py` importing
    `arc_length` and `ripple_series` from `flexo2d` in a **multi-line**
    import, which the sweep that fixed the others did not match. No test
    imports the example scripts, so the suite stayed green on a file that
    could not be run at all.

    Parsing rather than importing, deliberately: several of these scripts do
    real work in their module bodies, and a test that executes them would
    write into the repository -- which `_examples_are_read_only` in conftest
    exists to forbid.

    An earlier version of this was **order-dependent**: it treated
    `from flexo2d import plots` as a missing name, which it is not, and
    passed only inside the full suite where `tests/test_plots.py` had already
    made `plots` an attribute of the package. A test that reports on whatever
    ran before it is worse than no test.
    """
    files = (sorted((ROOT / "flexo2d").rglob("*.py"))
             + sorted((ROOT / "examples").glob("*.py"))
             + sorted((ROOT / "tests").glob("*.py")))
    sources = {str(p.relative_to(ROOT)): p.read_text() for p in files}
    assert len(sources) > 20, f"only {len(sources)} files found to scan"

    missing = _unexported_names(sources)
    assert not missing, (
        "these import a name flexo2d does not export:\n  "
        + "\n  ".join(missing)
        + "\n\nIf the name moved, update the import; if it was removed, "
          "update the caller.")

    # Positive control, on two cases that must behave differently: a name
    # that was deliberately moved out of the top level, and one that never
    # existed. Both must be seen; `plots` must not.
    import flexo2d
    probe = _unexported_names({
        "<moved>": f"from flexo2d import {flexo2d._MOVED_TO_BUILD[0]}\n",
        "<never>": "from flexo2d import definitely_not_a_real_export\n",
        "<submodule>": "from flexo2d import plots\n",
    })
    seen = {p.split(":")[0] for p in probe}
    assert seen == {"<moved>", "<never>"}, (
        f"the check saw {sorted(seen)} where it should have seen the moved "
        f"name and the nonexistent one and NOT the submodule. One of the "
        f"allowances has widened until this test cannot fail, or the "
        f"submodule case has started being reported.")


def test_the_born_route_names_which_basis_its_error_column_is_on():
    """`--born` reads CLAMPED_ERROR_PCT, which is the frozen as-built record.

    Those rows are h-BN +9.2 % and MoS2 +9.3 %, both superseded by the
    re-roll. They must stay frozen -- `HETERO_FACTOR` is the mean of exactly
    those two and `PREREGISTERED` derives from it, so editing them would move
    a prediction that was registered before the fact. The route therefore has
    to *say* which basis it is on. Without that, the headline user-facing
    diagnostic prints retired figures in the present tense, which is what it
    did.
    """
    src = (ROOT / "examples" / "analyse_dft_sets.py").read_text()
    assert "CLAMPED_ERROR_PCT" in src, "the dict this guards is gone"
    # Not `src[src.index("def born_route"):]`: that spans every function
    # defined after it, so anything the file says later satisfies these
    # assertions. _code_of takes this function and drops its commentary.
    route = _code_of("born_route")
    assert "as-built" in route, (
        "born_route must label its error column as the as-built record")
    assert "MEASURED_REROLLED" in route, (
        "born_route must print the re-rolled values beside the frozen ones")
    assert "_dz_da_report(rows)" in route, (
        "born_route must call the dZ*/da report; defining it is not enough, "
        "and a report that is never called is the defect this repository "
        "keeps finding")


def test_the_dz_da_prediction_is_recorded_as_a_falsifiable_number():
    """The threshold has to be a constant, not prose that can drift.

    It was pre-registered before the run: h-BN's Z*_xx between 2.773 and
    2.795 e, refuted below 2.733 e. The run came back at 2.71091 e.
    """
    src = (ROOT / "examples" / "analyse_dft_sets.py").read_text()
    assert "DZDA_PREDICTION" in src
    import ast
    tree = ast.parse(src)
    pred = None
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "DZDA_PREDICTION"):
            pred = ast.literal_eval(node.value)
    assert pred and "hBN" in pred, "h-BN's prediction is not recorded"
    lo, hi, floor = pred["hBN"]
    assert lo < hi, "the predicted band is inverted"
    assert floor < lo, (
        "the refutation threshold must sit below the predicted band, or a "
        "measurement cannot be both outside the band and unrefuted")
    assert (lo, hi, floor) == (2.773, 2.795, 2.733), (
        f"the pre-registered numbers moved: {pred['hBN']}. They were written "
        "before the run and must not be edited to fit it.")


def _project_table() -> dict:
    """`[project]` from pyproject.toml.

    tomllib is 3.11+ and this package supports 3.9, so there is a fallback --
    but it raises rather than skipping. A packaging test that quietly does
    nothing on an older interpreter is worse than no test, because the
    declaration it guards is exactly what an older interpreter installs.
    """
    try:
        import tomllib
    except ModuleNotFoundError:                         # pragma: no cover
        try:
            import tomli as tomllib                     # type: ignore
        except ModuleNotFoundError as exc:
            raise AssertionError(
                "cannot read pyproject.toml: this interpreter has no tomllib "
                "and tomli is not installed. Install tomli to run the "
                "packaging tests rather than leaving them unexercised."
            ) from exc
    with open(ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]


def test_the_package_declares_what_an_installer_and_an_index_need():
    """Without these, the package is unlicensed and unattributable.

    `license` is the one that matters legally: with no licence declared the
    default is all rights reserved, so nobody may use, fork or cite the work
    whatever the README invites them to do.

    The setuptools floor is checked as a **version comparison**, not a
    substring. `>=7` contains "7" and would satisfy any `in` test while
    being three major versions too old for PEP 639's string-form `license`
    -- which is how the first build of the sibling repository failed.
    """
    proj = _project_table()

    assert proj.get("license") == "BSD-3-Clause", (
        f"pyproject.toml declares license={proj.get('license')!r}. With no "
        f"licence an installed copy is all-rights-reserved regardless of the "
        f"LICENSE file in the repository.")
    assert proj.get("license-files"), (
        "pyproject.toml has no `license-files`, so nothing guarantees the "
        "licence text travels with the wheel.")

    names = [a.get("name") for a in proj.get("authors", [])]
    assert any(names), f"pyproject.toml names no author: {proj.get('authors')}"

    for key in ("urls", "classifiers", "keywords"):
        assert proj.get(key), (
            f"pyproject.toml declares no {key}, so the package is "
            f"undiscoverable on an index.")

    floor = _setuptools_floor()
    assert floor >= (77,), (
        f"`[build-system] requires` pins setuptools {floor or 'nothing'}. "
        f"PEP 639's string-form `license` needs >= 77; anything older "
        f"rejects this pyproject.toml outright, so the floor is part of the "
        f"declaration, not hygiene.")


def test_the_licence_file_is_present_and_names_a_holder():
    """A BSD-3 text with no copyright holder grants nothing to anyone."""
    path = ROOT / "LICENSE"
    assert path.exists(), (
        "there is no LICENSE file. `license-files` in pyproject.toml points "
        "at one, so the build would carry nothing.")
    body = path.read_text()
    assert "BSD 3-Clause" in body, (
        f"LICENSE is not the BSD 3-Clause text, which is what "
        f"pyproject.toml and CITATION.cff both declare: {body[:120]!r}")

    m = re.search(r"Copyright \(c\) (\d{4}), (.+)", body)
    assert m, (
        "LICENSE has no `Copyright (c) <year>, <holder>` line. The clauses "
        "below it are a template until a holder is named.")
    assert m.group(2).strip() and "<" not in m.group(2), (
        f"LICENSE names the holder as {m.group(2)!r}, which is a placeholder.")

    # The three clauses are what makes it BSD-3 rather than BSD-2.
    for clause in ("Redistributions of source code",
                   "Redistributions in binary form",
                   "Neither the name of the copyright holder"):
        assert clause in body, (
            f"LICENSE is missing the clause beginning {clause!r}, so it is "
            f"not the 3-clause text it claims to be.")


def test_the_citation_file_agrees_with_the_package_metadata():
    """Two files stating the licence is two chances to state it differently.

    The realistic failure is drift: the licence is changed in one file and
    not the other, and nothing notices because each is internally valid.
    """
    path = ROOT / "CITATION.cff"
    assert path.exists(), "there is no CITATION.cff"
    text = path.read_text()

    # Checked by regex, unconditionally, so this cross-check cannot vanish
    # on a machine without PyYAML.
    m = re.search(r"^license:\s*(\S+)\s*$", text, re.M)
    assert m, "CITATION.cff declares no `license`"
    declared = _project_table().get("license")
    assert m.group(1) == declared, (
        f"CITATION.cff says the licence is {m.group(1)!r} and "
        f"pyproject.toml says {declared!r}. A reader who cites the work "
        f"takes the first and an installer takes the second.")

    v = re.search(r"^version:\s*\"?([0-9][0-9.]*)\"?\s*$", text, re.M)
    assert v, "CITATION.cff declares no `version`"
    assert v.group(1) == _project_table().get("version"), (
        f"CITATION.cff cites version {v.group(1)} but the package is "
        f"{_project_table().get('version')}.")

    try:
        import yaml
    except ModuleNotFoundError:                         # pragma: no cover
        return
    cff = yaml.safe_load(text)
    assert cff.get("cff-version"), "CITATION.cff has no cff-version"
    authors = cff.get("authors") or []
    assert authors and all(a.get("family-names") for a in authors), (
        f"CITATION.cff has no usable author list: {authors}")
    orcids = [a.get("orcid", "") for a in authors]
    assert all(re.fullmatch(r"https://orcid\.org/[\d]{4}-[\d]{4}-[\d]{4}-[\dX]{4}", o)
               for o in orcids if o), (
        f"an ORCID in CITATION.cff is not a resolvable ORCID URL: {orcids}")
    for ref in cff.get("references", []):
        assert ref.get("doi", "").startswith("10."), (
            f"a reference in CITATION.cff has no DOI, or a placeholder one: "
            f"{ref.get('title')!r} -> {ref.get('doi')!r}")


def test_every_install_command_in_the_prose_names_a_real_extra():
    """An install line is the first thing a reader runs.

    `pip install -e '.[docs]'` fails outright if the extra was renamed, and
    nothing else in this suite would notice -- the extras are declared in
    pyproject.toml and quoted in two prose pages, which is two copies.
    """
    declared = set(_project_table().get("optional-dependencies", {}))
    assert declared, "pyproject.toml declares no extras at all"

    pattern = re.compile(r"pip install[^\n`]*?\.\[([a-z,\s]+)\]")
    seen = 0
    for path in DOC_FILES:
        for m in pattern.finditer(path.read_text()):
            for extra in (x.strip() for x in m.group(1).split(",")):
                seen += 1
                assert extra in declared, (
                    f"{path.name} tells the reader to install the {extra!r} "
                    f"extra, which pyproject.toml does not declare. pip "
                    f"fails on an unknown extra, so this line does not run. "
                    f"Declared: {sorted(declared)}")
    assert seen >= 2, (
        f"this check found only {seen} install command(s) with an extra, so "
        f"it is not looking where the prose actually is. README.md carries "
        f"one and docs/installation.md carries several.")


def _code_of(func: str, path="examples/analyse_dft_sets.py") -> str:
    """A function's source with its docstring and comments removed.

    Searching raw source for a token is how three assertions in this file
    were green against their own sabotage: the docstring said `(mixed)`, a
    comment said `sqrt(2)`, and a print said "supplies", so `"pp" in body`
    was satisfied by prose while the code that did the work was gone.
    `ast.unparse` keeps string literals (the prints are the output under
    test) and drops everything that is only commentary.
    """
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            body = list(node.body)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body = body[1:]
            assert body, f"{func} has nothing but a docstring"
            return "\n".join(ast.unparse(n) for n in body)
    raise AssertionError(f"{path} has no function named {func}")


def test_a_two_coordinate_change_is_not_reported_as_a_derivative_in_one():
    """MoS2's sheet moved in `a` AND in the S-S height; h-BN's only in `a`.

    Dividing MoS2's charge response by its `a` strain alone returns a
    sensitivity of 7.0 -- which happens to land inside the band the
    pre-registered hypothesis needed, so this is not a cosmetic label. The
    route must withhold that column when a second coordinate moved, and the
    threshold must be strict: a second coordinate moving by a tenth of the
    first already biases the slope by 10 %.
    """
    src = (ROOT / "examples" / "analyse_dft_sets.py").read_text()
    body = _code_of("_dz_da_report")

    assert "_sheet_thickness(" in body, (
        "_dz_da_report does not measure the second structural coordinate, so "
        "it cannot know whether its ratio is a derivative in `a`.")
    assert "'(mixed)'" in body, (
        "nothing in _dz_da_report withholds the dlnZ*/dlna column, so a "
        "two-coordinate change is printed as a one-coordinate derivative.")

    m = re.search(r"one_coordinate = abs\(eps_h\) <= ([\d.]+) \* abs\(eps\)",
                  body)
    assert m, "the one-coordinate test is not a comparison of the two strains"
    assert float(m.group(1)) <= 0.1, (
        f"the second coordinate is allowed to move {100 * float(m.group(1)):.0f} % "
        f"as far as the first before the ratio is withheld. At 10 % the slope "
        f"is already biased by 10 %.")

    # The helper must read real positions, not assume a thickness.
    thick = src[src.index("def _sheet_thickness"):]
    thick = thick[:thick.index("\n\n\n")]
    assert "positions" in thick and "read_poscar" in thick, (
        f"_sheet_thickness does not read the POSCAR's positions: {thick}")


def test_the_born_route_states_the_significance_of_the_phi_lm_move():
    """`+19.7 pp unexplained` reads as decisive; at 1.5 sigma it is not.

    phi^LM is a difference of two larger numbers and carries the widest error
    bar in this project. The route prints the unexplained column, so it must
    also print what that column is worth -- and the uncertainty has to be
    computed from `MEASURED_REROLLED`, not written in as prose that cannot
    follow the numbers.
    """
    src = (ROOT / "examples" / "analyse_dft_sets.py").read_text()
    body = _code_of("_dz_da_report")

    assert "lm_err_pct" in body, (
        "the significance of the phi^LM move is not computed from "
        "MEASURED_REROLLED's own error bars, so it cannot follow them.")
    # The word is not the check: the concluding prose says "1.5 and 1.9
    # sigma", so asserting on "sigma" alone passes with the computation
    # deleted -- which is how the first version of this test was green
    # against exactly that sabotage. Pin the arithmetic instead.
    assert re.search(r"abs\(got\)\s*/\s*e", body), (
        "the route prints no sigma it has computed -- the significance is "
        "prose, which cannot follow the numbers it describes.")
    assert re.search(r"2 \*\* 0\.5|math\.sqrt|\* 1\.41421", body), (
        "the error on the move is not propagated over both ends of the "
        "ratio, so it understates the uncertainty by sqrt(2).")
    assert "LM_BUCKLING_MOVE_PCT" in body, (
        "the buckling move is not read from a named measured constant")

    # The buckling constant is DFT-measured, so it must be a band, not a point.
    tree = ast.parse(src)
    buck = None
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "LM_BUCKLING_MOVE_PCT"):
            buck = ast.literal_eval(node.value)
    assert buck, "LM_BUCKLING_MOVE_PCT is not a module-level constant"
    for mat, pair in buck.items():
        assert len(pair) == 2 and pair[0] < pair[1], (
            f"{mat}'s buckling move is not a low-to-high band: {pair}")
        assert abs(pair[1] - pair[0]) < 5.0, (
            f"{mat}'s buckling band is {pair}, wide enough to contain any "
            f"result -- which would make the comparison unfalsifiable.")

    # The gap must not be a ratio: h-BN's predicted band straddles zero.
    assert re.search(r"\{gap:[^}]*\} pp", body), (
        "the unexplained column is not formatted in percentage points. A "
        "ratio against a band centred near zero reports an arbitrarily large "
        "factor.")


# --------------------------------------------------------------------------
# The user-facing pages must not name code this repository does not have.
# --------------------------------------------------------------------------

#: Pages a reader is given as instructions. They must
#: not name a module that has since been deleted or moved, because a reader
#: pastes them.
INSTRUCTIONAL = ([ROOT / "README.md", ROOT / "TODO.md"]
                 + sorted((ROOT / "docs").glob("*.md"))
                 + sorted((ROOT / "docs" / "api").glob("*.md")))

#: Naming one of these near a filename says the file lives somewhere else on
#: purpose, which is a legitimate thing for these pages to do -- the harmonic
#: route and the superseded DFT both moved out of this repository.
ELSEWHERE = ("flexo2d_fem", "flexo2d-fem",
             "harmonic package", "example_old_cell_not_relaxed")

#: How far from the filename the other home may be named.
_ELSEWHERE_WINDOW = 400


def _is_in_this_tree(filename: str) -> bool:
    return any(p.name == filename for p in ROOT.rglob("*.py"))


def test_no_instructional_page_names_code_this_repository_does_not_have():
    """A page that tells you to run a file the tree lacks is worse than silent.

    This is the defect the attic split left behind and the one most likely to
    come back: ``docs/method.md`` presented ``modes.py`` as part of the
    pipeline, ``docs/lattices.md`` told you to run ``examples/new_material.py``,
    and ``docs/structures.md`` wrote ``flexo2d.max_amplitude`` for a function
    that is only reachable as ``flexo2d.build.max_amplitude``. All three
    predated this check and none of the other doc tests could see them.

    A filename whose other home is named nearby is fine -- saying that the
    harmonic route's ``modes.py`` lives in flexo2d-fem is accurate.
    """
    import flexo2d

    exported = (set(flexo2d.__all__)
                | {p.stem for p in (ROOT / "flexo2d").glob("*.py")}
                | {"__all__", "__version__"})
    missing = []
    for page in INSTRUCTIONAL:
        text = page.read_text()
        rel = page.relative_to(ROOT)
        for m in re.finditer(r"`([A-Za-z_][\w./-]*\.py)`", text):
            name = m.group(1).split("/")[-1]
            if _is_in_this_tree(name):
                continue
            window = text[max(0, m.start() - _ELSEWHERE_WINDOW):
                          m.end() + _ELSEWHERE_WINDOW]
            if any(e in window for e in ELSEWHERE):
                continue
            missing.append(f"{rel} names {m.group(1)}, which is not in the tree")
        for m in re.finditer(r"flexo2d\.(?!git\b)([a-z_][a-z_0-9]*)", text):
            if m.group(1) in exported:
                continue
            window = text[max(0, m.start() - _ELSEWHERE_WINDOW):
                          m.end() + _ELSEWHERE_WINDOW]
            if any(e in window for e in ELSEWHERE):
                continue
            missing.append(
                f"{rel} writes flexo2d.{m.group(1)}, which is neither a module "
                f"nor in __all__")
    assert not missing, (
        f"{len(missing)} instructional reference(s) to code that is not here:\n  "
        + "\n  ".join(missing))


def test_the_api_reference_states_the_real_size_of_all():
    """``docs/api/index.md`` quotes a count, and a quoted count goes stale.

    It said 72 while ``__all__`` held 70, which is the kind of error no reader
    can catch and no other test was looking at.
    """
    import flexo2d

    text = (API / "index.md").read_text()
    m = re.search(r"`flexo2d\.__all__` lists (\d+) names", text)
    assert m, ("docs/api/index.md no longer states how many names __all__ "
               "lists; either restore the sentence or drop this test")
    assert int(m.group(1)) == len(flexo2d.__all__), (
        f"docs/api/index.md says {m.group(1)} names where __all__ has "
        f"{len(flexo2d.__all__)}")


# --------------------------------------------------------------------------
# The tutorial
# --------------------------------------------------------------------------

TUTORIAL = ROOT / "docs" / "tutorial-hbn.md"


def test_the_tutorial_exists_and_walks_the_whole_chain():
    """The one page that is a task list rather than a hazard list.

    Checked for the steps a reader cannot skip, not for prose: a tutorial
    that stops before the flexovoltage is not the thing that was asked for.
    """
    assert TUTORIAL.exists(), "docs/tutorial-hbn.md is gone"
    text = TUTORIAL.read_text()
    for needed, why in (
        ("read_sheet", "it must start from the shipped sheet"),
        ("lattice_report", "the reader has to see what their cell is"),
        ("tube_candidates", "which chiralities the lattice admits"),
        ("generate_ci_sets.py", "the inputs have to be written by the script"),
        ("--check", "the gate that proves the two sets are the same tubes"),
        ("POTCAR", "the licensed file the reader supplies themselves"),
        ("analyse_dft_sets.py", "the entry point that produces the answer"),
        ("-0.2219", "the flexovoltage it is walking towards"),
        ("Table 5", "which published table the comparison is against"),
    ):
        assert needed in text, (
            f"docs/tutorial-hbn.md no longer mentions {needed!r}: {why}")


def test_every_shell_command_in_the_prose_names_a_real_script_and_flags():
    """Parsed from the scripts themselves, not from a list kept here.

    A command that does not run is worse than no command, and a hardcoded
    list of flags would go stale the moment one is renamed. This started on
    the tutorial alone; ``docs/running.md`` and ``docs/input-builder.md``
    are now the two pages that are almost entirely commands, so it covers
    every instructional page. The research record is excluded on purpose:
    it quotes commands as they were run, including ones whose flags have
    since been renamed, and rewriting history to satisfy a test would be
    the wrong repair.
    """
    import ast

    commands = []
    for page in INSTRUCTIONAL:
        text = page.read_text()
        for block in re.finditer(r"```sh\n(.*?)```", text, re.S):
            # join backslash continuations before splitting into commands
            body = block.group(1).replace("\\\n", " ")
            for line in body.splitlines():
                line = line.strip()
                if line.startswith("python ") and "examples/" in line:
                    commands.append((page.name, line))
    assert len(commands) >= 20, (
        f"only {len(commands)} runnable command(s) found across the "
        f"instructional pages, so this check is not looking where the "
        f"commands are")

    for page_name, cmd in commands:
        parts = cmd.split()
        script = next(p for p in parts if p.endswith(".py"))
        path = ROOT / script
        assert path.exists(), (
            f"{page_name}: {cmd!r} names {script}, which does not exist")
        tree = ast.parse(path.read_text())
        flags = {a.value for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and getattr(node.func, "attr", "") == "add_argument"
                 for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)}
        for part in parts:
            if part.startswith("--"):
                assert part in flags, (
                    f"{page_name}: {cmd!r} passes {part}, which {script} "
                    f"does not define. It defines: {sorted(flags)}")


# --------------------------------------------------------------------------
# Packaging and the figures table
# --------------------------------------------------------------------------

def test_the_figures_table_lists_each_figure_exactly_once():
    """A figure listed twice was listed with two different descriptions.

    ``docs/validation.md`` carried ``<name>_density_profile.png`` in two rows,
    the second of which admitted that the panel's caption disagreed with the
    first. One row per figure is the only way that cannot happen again.
    """
    text = (ROOT / "docs" / "validation.md").read_text()
    start = text.find("## Figures")
    assert start != -1, "docs/validation.md has no Figures section"
    rows = re.findall(r"^\|\s*`?([<\w>]+_[\w_]+\.png)`?\s*\|",
                      text[start:], re.M)
    assert rows, "the Figures section lists no figures at all"
    duplicated = sorted({r for r in rows if rows.count(r) > 1})
    assert not duplicated, (
        f"listed more than once in docs/validation.md: {duplicated}")


def test_nothing_still_names_the_companion_by_its_old_name():
    """The harmonic/FEM companion was renamed; no pointer may lag behind.

    Its old name was built on a prefix naming a package that never existed,
    and it spelled itself four different ways at once: the directory, the git
    remote, the import package and the ``pyproject`` name all disagreed. It
    is now ``flexo2d-fem`` in every slot.

    GitHub redirects the old repository URL, so a stale link here would keep
    working and nothing would reveal it -- until the old name is reused or
    the redirect lapses. That is precisely the failure this file exists to
    catch, so the check is on the text rather than on whether the link
    resolves.

    The needles are assembled from fragments on purpose: spelled out, they
    would appear in this file and the guard would flag itself.
    """
    needles = ("py" + "Flex2D", "Py" + "flex2d", "py" + "flex2d_fem",
               "py" + "flex2d-fem")
    stale = []
    for rel in subprocess.run(["git", "ls-files"], cwd=ROOT, text=True,
                              capture_output=True).stdout.split():
        if not rel.endswith((".py", ".md", ".toml", ".cfg", ".cff", ".yaml")):
            continue
        path = ROOT / rel
        if not path.exists():                      # staged deletion
            continue
        text = path.read_text(errors="ignore")
        for i, line in enumerate(text.splitlines(), 1):
            for needle in needles:
                if needle in line:
                    stale.append(f"{rel}:{i} ({needle})")
    assert not stale, (
        f"{len(stale)} reference(s) still name the companion by its old "
        "name; it is `flexo2d-fem`, importable as `flexo2d_fem`:\n  "
        + "\n  ".join(stale))


# --------------------------------------------------------------------------
# the spine: the pages, in order, and what the new ones must carry
# --------------------------------------------------------------------------
#: The documentation's spine, in the order a reader meets it. Written here
#: rather than derived, because the *order* is the claim: About before
#: Features before Installation before the tutorial, reference after it,
#: Citing and the API last. ``test_every_page_is_reachable_from_a_toctree``
#: already catches a page in no toctree; it cannot catch a page silently
#: moved to the end, or the spine losing a section.
SPINE = [
    "about", "features", "installation", "tutorial-hbn", "running",
    "input-builder", "method", "structures", "lattices",
    "mlip", "validation", "citing", "api/index",
]


def test_the_spine_is_the_spine():
    """Every page, in the stated order, in ``docs/index.md``'s toctree."""
    index = (ROOT / "docs" / "index.md").read_text()
    m = re.search(r"```\{toctree\}\n(.*?)```", index, re.S)
    assert m, "docs/index.md has no toctree"
    body = m.group(1)
    assert ":numbered:" in body, (
        "the toctree is no longer numbered; the pages had their hand-written "
        "heading numbers stripped on the understanding that Sphinx owns them "
        "now, so without :numbered: the sections lost their numbers entirely")
    listed = [ln.strip() for ln in body.splitlines()
              if ln.strip() and not ln.strip().startswith(":")]
    assert listed == SPINE, (
        f"the toctree order has drifted from the documented spine.\n"
        f"  toctree: {listed}\n"
        f"  spine:   {SPINE}")

    # And every page on disk is on it. The existing reachability test checks
    # membership of *some* toctree; this checks membership of *the* spine.
    on_disk = {p.stem for p in (ROOT / "docs").glob("*.md")} - {"index"}
    assert on_disk == set(SPINE) - {"api/index"}, (
        f"docs/ and the spine disagree: only on disk "
        f"{sorted(on_disk - set(SPINE))}, only in the spine "
        f"{sorted(set(SPINE) - on_disk - {'api/index'})}")


#: ``name -> how a reference is allowed to identify itself``. A DOI or an
#: arXiv id; nothing else counts.
_IDENTIFIER = re.compile(r"doi:10\.\d{4,9}/\S+|arXiv:\d{4}\.\d{4,5}")


def test_every_reference_on_the_citing_page_carries_an_identifier():
    """A half-remembered citation is worse than a short list.

    Each reference on the Citing page is one blockquote paragraph ending in
    a year. This cannot check that a DOI resolves -- that would make the
    suite depend on the network -- but it can refuse an entry that has no
    identifier at all, which is what stops one being added from memory.
    """
    page = ROOT / "docs" / "citing.md"
    assert page.exists(), "docs/citing.md is gone"
    text = page.read_text()

    # The software's own citation has no DOI, because there is none yet.
    # That is a fact about the world, not a missing identifier -- but it is
    # only acceptable while the page says so, or a reader cannot tell the
    # absence from an omission.
    head, sep, body = text.partition("## Citing the work it is validated")
    assert sep, "docs/citing.md no longer has the validated-against section"
    assert not _IDENTIFIER.search(head) or "no DOI" in head, head[:200]
    assert "no DOI for the software yet" in head, (
        "the software citation carries no DOI and the page no longer says "
        "why; an absent identifier has to be visibly deliberate")

    # A reference is a run of consecutive "> " lines. Its continuation
    # commentary is a separate run, separated by a bare ">".
    runs, current = [], []
    for line in (sep + body).splitlines():
        if line.startswith(">") and line.strip() != ">":
            current.append(line.lstrip("> "))
        else:
            if current:
                runs.append(" ".join(current))
            current = []
    if current:
        runs.append(" ".join(current))

    refs = [r for r in runs if re.search(r"\((?:19|20)\d\d\)", r)]
    assert len(refs) >= 10, (
        f"the Citing page lists only {len(refs)} references; it is meant to "
        f"be an entry into the literature, not a stub")
    missing = [r[:72] for r in refs if not _IDENTIFIER.search(r)]
    assert not missing, (
        "reference(s) on docs/citing.md carry neither a DOI nor an arXiv "
        "id:\n  " + "\n  ".join(missing))

    # The software citation must agree with CITATION.cff rather than be a
    # second, drifting copy of it.
    cff = (ROOT / "CITATION.cff").read_text()
    for field in ("Pandey", "0.1.0"):
        assert field in text and field in cff, (
            f"{field!r} is in one of CITATION.cff / docs/citing.md and not "
            f"the other; the BibTeX block is meant to be generated from the "
            f"same fields")


def test_the_features_page_names_the_numbers_that_are_not_results():
    """The honesty item a feature list is likeliest to drop.

    A page whose job is to say what the software can do is exactly where
    "and this number is not a coefficient" gets quietly cut. Three numbers
    are printed by this package and none is a result; the README and
    docs/validation.md both say so, and so must this page.
    """
    text = (ROOT / "docs" / "features.md").read_text()
    for needed, why in (
        ("artifact_fraction",
         "the first radial moment is mostly geometry, and this reports it"),
        ("+0.273",
         "the point-charge probe's h-BN value, which has the wrong sign"),
        ("wrong sign",
         "the probe does not merely disagree, it disagrees in sign"),
        ("f3131",
         "the harmonic coefficient, which this package no longer produces"),
        ("not a coefficient",
         "the claim itself, in words"),
    ):
        assert needed in text, (
            f"docs/features.md no longer mentions {needed!r}: {why}")


def test_every_image_the_sphinx_config_names_is_really_there():
    """A missing logo renders an empty ``<img>`` and nothing complains.

    Breeze resolves ``light_logo`` / ``dark_logo`` against ``_static`` in a
    Jinja macro, so a typo or a deleted file produces a broken image in the
    header of every page and no warning -- not even under ``-W``. That is
    the same shape as the theme fallback this file already guards: a check
    whose failure is invisible. ``html_favicon`` at least warns, but only
    when the path is wrong, not when the file is empty.
    """
    conf_dir = ROOT / "docs"
    conf = (conf_dir / "conf.py").read_text()

    static = re.search(r"^html_static_path = \[(.*?)\]", conf, re.M)
    assert static and "_static" in static.group(1), (
        "html_static_path no longer includes _static, so nothing in it is "
        "copied into the build and every logo reference dangles")

    named = {}
    for key, prefix in (("light_logo", "_static/"), ("dark_logo", "_static/"),
                        ("html_favicon", "")):
        m = re.search(rf'"{key}": "([^"]+)"', conf) or \
            re.search(rf'^{key} = "([^"]+)"', conf, re.M)
        assert m, f"docs/conf.py no longer sets {key}"
        named[key] = conf_dir / (prefix + m.group(1))

    for key, path in named.items():
        assert path.exists(), (
            f"conf.py's {key} points at {path.relative_to(ROOT)}, which does "
            f"not exist; the header would render a broken image silently")
        assert path.stat().st_size > 200, (
            f"{path.relative_to(ROOT)} is {path.stat().st_size} bytes, which "
            f"is too small to be the image it claims to be")
        if path.suffix == ".svg":
            # It must parse, or the browser shows nothing at all.
            import xml.etree.ElementTree as ET
            root = ET.parse(path).getroot()
            assert root.get("viewBox"), (
                f"{path.relative_to(ROOT)} has no viewBox, so it will not "
                f"scale to the header's 2rem or to a 16 px favicon")

    assert named["light_logo"].read_bytes() != named["dark_logo"].read_bytes(), (
        "the light and dark logos are the same file. Breeze shows one per "
        "colour mode, so an identical pair means one mode gets a mark drawn "
        "for the other mode's background")

    # Images referenced from the prose by raw HTML. ``<picture>`` is how a
    # page serves a light and a dark variant in both Sphinx and GitHub, but
    # ``test_every_local_link_resolves`` only reads Markdown ``[](...)``
    # syntax, so a typo in a ``src`` or ``srcset`` is invisible to it -- and
    # a broken ``<img>`` is silent in the browser too.
    broken = []
    for page in PROSE:
        for m in re.finditer(r'(?:src|srcset)="([^"]+)"', page.read_text()):
            target = m.group(1)
            if target.startswith(("http://", "https://", "data:")):
                continue
            if not (page.parent / target).exists():
                broken.append(f"{page.name} -> {target}")
    assert not broken, (
        "image(s) referenced by raw HTML that are not on disk:\n  "
        + "\n  ".join(broken))


def test_every_concrete_examples_path_in_the_prose_exists():
    """A backticked `examples/...` path must name something on disk.

    `test_every_local_link_resolves` covers markdown links; a path quoted
    in backticks is not a link and was unchecked.

    Templated paths (`<pair>`, `{,_1x2}`, `<backend>`) are skipped: they
    describe a shape, not a location. That is a real hole, but a narrow one
    -- the alternative is expanding brace syntax here, and a guard nobody
    trusts is worse than a guard with a stated limit.

    Scoped to `docs/` and `README.md`.
    """
    import re
    pat = re.compile(r"`(examples/[A-Za-z0-9_./<>{},*-]+)`")
    checked, missing = 0, []
    current = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    for path in current:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for m in pat.finditer(text):
            quoted = m.group(1)
            if any(c in quoted for c in "<>{}*"):
                continue
            checked += 1
            if not (ROOT / quoted).exists():
                missing.append(f"{pathlib.Path(path).relative_to(ROOT)}: "
                               f"{quoted}")
    assert checked >= 10, (
        f"only {checked} concrete examples/ paths found in the prose; the "
        f"pattern has stopped matching and this test guards nothing")
    assert not missing, (
        "the prose names paths that do not exist:\n  " + "\n  ".join(missing))
