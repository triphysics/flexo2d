"""Sphinx configuration for the flexo2d documentation.

The prose pages are Markdown, read directly on GitHub as often as they are
read rendered, so MyST parses them rather than converting them to
reStructuredText. The API reference is generated from the docstrings, which
are the authority for behaviour -- there is no hand-written duplicate of a
signature anywhere, on purpose.

Build it with::

    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html

``-W`` turns warnings into errors and is what CI should use; see
``docs/api/index.md`` for the warnings currently tolerated and why.
"""

from __future__ import annotations

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath(".."))

# -- project ---------------------------------------------------------------
project = "flexo2d"
author = "the flexo2d authors"
copyright = f"{date.today().year}, {author}"

try:                                    # the installed version, not a copy
    from importlib.metadata import version as _version

    release = _version("flexo2d")
except Exception:                       # pragma: no cover - source checkout
    release = "0.1.0"
version = ".".join(release.split(".")[:2])

# -- extensions ------------------------------------------------------------
extensions = [
    "myst_parser",                 # the prose pages are Markdown
    "sphinx.ext.autodoc",          # the API reference comes from docstrings
    "numpydoc",                    # which are written in NumPy style
    "sphinx.ext.intersphinx",      # so numpy types link out
    "sphinx.ext.viewcode",         # and every entry links to its source
]

# -- MyST ------------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "deflist"]

# Generate anchors for headings so that the cross-page ``file.md#section``
# links the prose uses -- and which tests/test_docs.py checks -- resolve in
# the built HTML as well as on GitHub.
myst_heading_anchors = 4

# -- autodoc ---------------------------------------------------------------
autodoc_member_order = "bysource"       # source order carries meaning here
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# matplotlib is imported at module level by flexo2d.plots; it is not needed
# to read a signature, and mocking it keeps a documentation build from
# pulling a plotting stack. sympy used to be mocked for the harmonic
# pipeline, which has been split out; nothing here solves symbolically now,
# so mocking it would be mocking an import that never happens. ASE and the
# MLIP backends need no entry here: flexo2d.mlip imports them inside the
# functions that use them, which is deliberate.
autodoc_mock_imports = ["matplotlib"]

# -- numpydoc --------------------------------------------------------------
# Without this, numpydoc adds an autosummary of every attribute to each
# class and then autodoc documents them again, which is the standard source
# of duplicate-object warnings.
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

# -- intersphinx -----------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# -- HTML ------------------------------------------------------------------
# Breeze gives the layout this documentation is organised for: a numbered
# section tree in the primary sidebar, an on-this-page list in the secondary,
# and a search field in the header.
#
# The fallback is deliberate but it is also a hazard: the previous theme was
# named here, required by the docs extra, and *not installed*, so every build
# silently rendered as alabaster and said nothing. The fallback stays, because
# a documentation build should not hard-fail on a theme, and
# ``tests/test_docs.py::test_the_sphinx_config_declares_what_the_build_needs``
# now asserts the configured theme is both declared and importable, which is
# what makes the silence impossible rather than merely unlikely.
try:
    import sphinx_breeze_theme                                 # noqa: F401

    html_theme = "breeze"
    _theme_fallback = None
except ImportError:                     # pragma: no cover
    html_theme = "alabaster"            # bundled, so a build always works
    _theme_fallback = (
        "sphinx-breeze-theme is not installed, so these pages were built "
        "with the bundled alabaster theme instead. Install the docs extra: "
        "pip install -e '.[docs]'")

if html_theme == "breeze":
    html_theme_options = {
        "default_mode": "auto",
        # The mark is a ball-and-stick nanotube, so it carries its own
        # background disc in each variant; Breeze resolves both against
        # ``_static`` and shows whichever matches the reader's mode.
        "light_logo": "logo-light.svg",
        "dark_logo": "logo-dark.svg",
        "header_tabs": False,           # one project, one tab would be noise
        "page_actions": True,           # "view source" on each page
        "header_start": ["header-brand.html"],
        "header_end": ["search-button.html", "theme-switcher.html"],
        "sidebar_primary": ["sidebar-nav.html"],
        "sidebar_secondary": ["sidebar-toc.html"],
        "article_header": ["breadcrumbs.html"],
        "article_footer": ["related-pages.html"],
        "footer": ["footer-copyright.html"],
    }
    # Three of the theme's defaults are left out above because each needs a
    # GitHub repository and this one has no remote yet. When it is published,
    # add them back:
    #
    #   header_start      ... "version-switcher.html"
    #   sidebar_secondary ... "repo-stats.html", "edit-this-page.html"
    #
    # and set ``html_context`` with the repository, branch and doc path.
    # Enabling them before the repository exists renders links that 404.

html_title = f"flexo2d {version}"
html_static_path = ["_static"]
# The dark mark doubles as the favicon rather than a third copy of the same
# drawing: a duplicate that has to be kept in step is how drift starts.
html_favicon = "_static/logo-dark.svg"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- warnings --------------------------------------------------------------
# ``README.md`` and ``TODO.md`` live beside the source directory rather than
# inside it, so MyST cannot resolve a link to them as a document and emits
# myst.xref_missing. Three ways out were available: move the Sphinx source
# directory to the repository root, which means excluding the package, the
# tests and every MANIFEST.md under examples/ and brings its own warnings;
# rewrite the links as absolute URLs, which breaks them for the many people
# who read these pages on GitHub instead; or suppress the class.
#
# The class is suppressed, because the thing it would otherwise protect is
# already covered, and covered better:
# ``tests/test_docs.py::test_every_local_link_resolves`` checks every local
# link in every prose page -- the file *and* the anchor, against the real
# headings -- which MyST does not do for a target outside the source tree.
# It has already caught two broken links that this build did not.
#
# Nothing else is suppressed, so ``fail_on_warning`` in .readthedocs.yaml
# still means what it says for every other warning class.
suppress_warnings = ["myst.xref_missing"]


# -- the fallback must never be silent -------------------------------------
# This is the whole lesson of the previous theme: it was named above,
# required by the docs extra, and not installed, so every build fell back to
# alabaster and said nothing -- for months. A fallback that reports itself is
# a safety net; one that does not is a way to ship the wrong thing. With
# ``-W`` (which .readthedocs.yaml sets) this warning fails the build.
def setup(app):
    if _theme_fallback is not None:     # pragma: no cover
        from sphinx.util import logging as _logging

        _logging.getLogger(__name__).warning(_theme_fallback)
