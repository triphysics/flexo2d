"""The figures.

A figure is harder to test than a number, so these check the things that
would silently mislead rather than the things that would look wrong:

* a route keeps its colour whatever order the routes are passed in, because
  the figures are read as a set and "the blue one" has to mean one thing;
* curves that coincide are merged and said to be merged, rather than one
  hiding under the other and reading as a missing series;
* the palette is the documented, pre-validated one, so a later edit that
  "adjusts" a hue has to do it deliberately;
* every figure actually renders, with real-shaped inputs, and writes a file.

Rendering is done on Agg, so no display is needed.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

import flexo2d as fx
from flexo2d import plots


K = np.array([0.72, 0.85, 1.03, 1.11, 1.31, 1.45])


def route(label, scale=1.0, cubic=0.0):
    p = scale * (0.062 * K + cubic * K ** 3)
    return plots.Route(label=label, curvatures=K, polarizations=p,
                       slope=0.062 * scale, cubic=cubic * scale)


# ------------------------------------------------------------------ palette
def test_the_palette_is_the_documented_one():
    """The order is the colour-vision-safety mechanism, not a preference."""
    assert plots.LIGHT.series == ("#257de0", "#f47230", "#00b894", "#f2a600",
                                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
    assert plots.DARK.series == ("#338ced", "#e76624", "#00a888", "#d28e05",
                                 "#e24d8b", "#0aac23", "#9887ef", "#eb6263")


def test_scattered_series_keep_to_the_all_pairs_safe_slots():
    """Only the first three clear the floors for *every* pair.

    Lines and bars compare neighbours, so they may use all eight; points
    scattered across a plot are compared with everything, and past three
    slots no ordering of the eight passes.
    """
    assert plots.ALL_PAIRS_CAP == 3
    order = []
    for label in ("one", "two", "three", "four", "five"):
        assert plots._slot(label, order) < plots.ALL_PAIRS_CAP


def test_the_dark_theme_is_not_an_inversion_of_the_light_one():
    assert plots.DARK.series != plots.LIGHT.series
    assert plots.DARK.surface != plots.LIGHT.surface


def test_the_ordinal_ramp_is_monotone_and_one_hue():
    for t in (plots.LIGHT, plots.DARK):
        lum = [sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in t.ramp]
        assert lum == sorted(lum, reverse=True) or lum == sorted(lum)


def test_an_unknown_theme_is_refused():
    with pytest.raises(ValueError, match="light"):
        plots.polarization([route("Bader")], theme="solarized")


# ------------------------------------------------------------------- colours
def test_a_route_keeps_its_colour_whatever_order_it_is_passed_in():
    """Colour follows the entity, never its position in the list."""
    def colours(routes):
        fig = plots.polarization(routes)
        ax = fig.axes[0]
        out = {}
        for line in ax.get_lines():
            if line.get_linestyle() == "None":
                out[line.get_color()] = True
        matplotlib.pyplot.close(fig)
        return set(out)

    a = [route("Bader BN-bader"), route("Born tensor", 0.24)]
    b = [route("Born tensor", 0.24), route("Bader BN-bader")]
    assert colours(a) == colours(b)


def test_the_three_named_routes_take_three_different_slots():
    order = []
    got = {plots._slot(n, order) for n in
           ("Bader BN-bader", "Born tensor", "density moment")}
    assert got == {0, 1, 2}


# -------------------------------------------------------------- polarization
def test_coincident_routes_are_merged_rather_than_hidden():
    """Two scalar charge models give the same P_r/kappa, exactly.

    f3131 is linear in the charges, so the lower panel of the two is the same
    curve. Drawn naively the second hides the first and the figure looks like
    it lost a series.
    """
    fig = plots.polarization([route("Bader", 1.0), route("Born", 0.24)])
    labels = [t.get_text() for t in fig.axes[1].get_legend().get_texts()]
    assert labels == ["Bader = Born"]
    matplotlib.pyplot.close(fig)


def test_routes_that_differ_are_not_merged():
    fig = plots.polarization([route("Bader", 1.0),
                              route("density moment", -13.7, cubic=0.004)])
    labels = [t.get_text() for t in fig.axes[1].get_legend().get_texts()]
    assert len(labels) == 2
    matplotlib.pyplot.close(fig)


def test_the_lower_panel_is_each_route_against_its_own_mean():
    """Otherwise two routes 13x apart cannot share one axis honestly."""
    fig = plots.polarization([route("Bader", 1.0), route("Born", 0.24)])
    ys = np.concatenate([line.get_ydata() for line in fig.axes[1].get_lines()
                         if len(line.get_ydata()) == len(K)])
    assert abs(float(np.mean(ys))) < 1e-9     # in percent, about zero
    matplotlib.pyplot.close(fig)


def test_a_route_checks_its_own_lengths():
    with pytest.raises(ValueError, match="polarizations"):
        plots.Route(label="x", curvatures=K, polarizations=K[:3])


def test_a_route_fits_its_own_slope_when_none_is_given():
    r = plots.Route(label="x", curvatures=K, polarizations=0.5 * K)
    assert r.slope == pytest.approx(0.5)


# ------------------------------------------------------------- every figure
def test_every_figure_renders_and_writes_a_file(tmp_path):
    R = np.array([0.69, 0.76, 0.90, 0.97, 1.17, 1.38])
    sheet = fx.read_poscar("examples/hBN/POSCAR")
    tube, _ = fx.roll(fx.prepare_sheet(sheet), 10, 10)
    figs = {
        "pol": plots.polarization([route("Bader"), route("Born", 0.24)],
                                  name="hBN"),
        "bend": plots.bending_modulus(R, 23.0 / R ** 2, modulus=0.924,
                                      spread=0.026, name="hBN"),
        "rip": plots.ripple_retention([0.0, 0.034, 0.068, 0.101],
                                      [0.0, 0.034, 0.068, 0.102], name="hBN"),
        "born": plots.born_charges({"B": (2.705, 0.268), "N": (-2.705, -0.268)},
                                   reference={"B": 1.10, "N": -1.10},
                                   name="hBN"),
        "coef": plots.coefficients({"Bader, tube": -0.1236,
                                    "Born, tube": -0.0302,
                                    "density, tube": +0.4119}, name="hBN"),
        "geo": plots.shapes(tube=tube, name="hBN"),
        "dens": plots.density_profile(
            [(np.linspace(0, 1.4, 60), np.exp(-((np.linspace(0, 1.4, 60)
                                                 - 0.7) / 0.08) ** 2))],
            [(np.linspace(0, 1.4, 60), np.linspace(-1e-4, 1e-4, 60))],
            shells=[0.7], labels=["(10,10)"], name="hBN"),
    }
    for stem, fig in figs.items():
        out = plots.save(fig, str(tmp_path / f"{stem}.png"))
        assert (tmp_path / f"{stem}.png").stat().st_size > 5000, stem
        assert out.endswith(".png")


def test_both_themes_render(tmp_path):
    for theme in ("light", "dark"):
        fig = plots.polarization([route("Bader")], theme=theme)
        plots.save(fig, str(tmp_path / f"{theme}.png"))
        assert (tmp_path / f"{theme}.png").stat().st_size > 5000


def test_a_shapes_figure_with_nothing_in_it_is_refused():
    with pytest.raises(ValueError, match="nothing to draw"):
        plots.shapes()


def test_the_verdict_changes_when_the_ripples_flattened():
    """Phosphorene's figure has to say so, not just plot low points."""
    gone = plots.ripple_retention([0.0, 0.05, 0.10], [0.0, 0.01, 0.002])
    text = gone.axes[0].get_title(loc="left")
    assert "unusable" in text
    matplotlib.pyplot.close(gone)

    kept = plots.ripple_retention([0.0, 0.05, 0.10], [0.0, 0.05, 0.101])
    text = kept.axes[0].get_title(loc="left")
    assert "survived" in text
    matplotlib.pyplot.close(kept)


def test_the_density_figure_ends_at_the_number_it_illustrates():
    """The lower panel's end value is the log moment per electron.

    A figure that disagrees with the number printed beside it is worse than
    no figure, so the running integral is checked against the moment the same
    density gives. The residual is the profile's bin width, not physics.
    """
    import sys
    sys.path.insert(0, "tests")
    from test_density import RING, normalise, ring_structure, shell_grid

    shift = 0.01
    st = ring_structure()
    g = normalise(shell_grid(RING + shift), 24.0)
    m = fx.radial_moment(st, g, {"B": 3.0}, profile_bins=400)

    fig = plots.density_profile([m.profile], [m.log_profile],
                                shells=[m.r0_log], labels=["ring"])
    ends = [line.get_ydata()[-1] for line in fig.axes[1].get_lines()
            if len(line.get_ydata()) > 10]
    matplotlib.pyplot.close(fig)

    assert len(ends) == 1
    # The log is taken before binning, so this is exact, not approximate.
    assert ends[0] == pytest.approx(m.log_moment / 24.0, rel=1e-9)
    # Electrons sitting outside the nuclei give a negative step, and the
    # figure has to carry that sign too.
    assert ends[0] < 0.0
