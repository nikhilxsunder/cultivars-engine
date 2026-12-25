# MIT License
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Sphinx configuration file for the cultivars-engine reference.

The site is the "Engine reference" section of the cultivars documentation,
built from this repository. Theme options, templates, stylesheets and the
header menus are copies of the ones in the cultivars repository so that the two
sites read as one; a change to the look of either has to be made in both.
"""
# Configuration file for the Sphinx documentation builder.
#
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from __future__ import annotations

import importlib
import inspect
import os
import sys
import tomllib
from pathlib import Path
from types import FunctionType, MethodType, ModuleType
from typing import Any, TypeAliasType

from sphinx.application import Sphinx
from sphinx.pycode import ModuleAnalyzer

from cultivars_engine.__about__ import __version__

# -- Path setup --------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

# -- Project information -----------------------------------------------------
with open(_ROOT / "pyproject.toml", "rb") as _f:
    _META = tomllib.load(_f)["project"]

project: str = "cultivars-engine"
copyright: str = "2026, Nikhil Sunder and John Bernardin"
author: str = "Nikhil Sunder and John Bernardin"
release: str = __version__
version: str = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
extensions: list[str] = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
    "sphinx_codeautolink",
    "sphinx_copybutton",
    "sphinx_last_updated_by_git",
    "sphinx_tippy",
]

# The front page is the API reference, laid out as the cultivars one is: with the
# module list in the sidebar. The theme draws no sidebar on the root document,
# so an otherwise unused page is the root and ``index`` is its only child.
root_doc: str = "contents"

# The right-hand table of contents lists a class's members without repeating
# the class name in front of each.
toc_object_entries_show_parents: str = "hide"

templates_path: list[str] = ["_templates"]
exclude_patterns: list[str] = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

# Warnings never fail a build here; the workflow adds ``-W`` only when run
# with strict=true. Private-base cross-refs (``_VectorInferenceMixin``) are
# named by annotations everywhere, so nitpicky stays off.
nitpicky: bool = False
suppress_warnings: list[str] = [
    # Inherited dataclass fields whose annotation names a private type that is
    # imported in the base module but not in the subclass module; the rendered
    # type falls back to the literal string, which is what we want anyway.
    "sphinx_autodoc_typehints.forward_reference",
    # Unpicklable config values disable the environment cache but not the
    # build; every value below is picklable, this is insurance.
    "config.cache",
]

# -- autodoc / autosummary ---------------------------------------------------
autosummary_generate: bool = True
# Every module lists its names in ``__all__``, private ones included, so
# honouring it documents what the module defines and nothing it imports.
autosummary_ignore_module_all: bool = False
autosummary_imported_members: bool = False

# Member selection lives in the autosummary templates (``_templates/autosummary``).
# Unlike the cultivars reference, a class page documents its members inline
# instead of linking to one page per member: the engine has about 200 classes,
# and a page per member made the reference 4,300 pages.
autodoc_default_options: dict[str, str] = {
    "member-order": "groupwise",
    "exclude-members": "__init__, __new__, __weakref__",
}
autodoc_typehints: str = "description"
autodoc_typehints_format: str = "short"
autodoc_typehints_description_target: str = "documented_params"
autodoc_class_signature: str = "mixed"
autodoc_member_order: str = "groupwise"
autodoc_preserve_defaults: bool = True

# sphinx_autodoc_typehints
typehints_fully_qualified: bool = False
always_document_param_types: bool = False
typehints_document_rtype: bool = True
typehints_use_signature: bool = False
typehints_use_signature_return: bool = False
simplify_optional_unions: bool = True

# -- napoleon (Google style, matches ruff pydocstyle convention) --------------
napoleon_google_docstring: bool = True
napoleon_numpy_docstring: bool = False
napoleon_include_init_with_doc: bool = False
napoleon_include_private_with_doc: bool = False
napoleon_use_admonition_for_examples: bool = True
napoleon_use_admonition_for_notes: bool = True
napoleon_use_admonition_for_references: bool = False
napoleon_use_ivar: bool = True  # dataclass fields: avoid duplicate attribute entries
napoleon_use_param: bool = True
napoleon_use_rtype: bool = False
napoleon_preprocess_types: bool = True
napoleon_attr_annotations: bool = True
napoleon_custom_sections: list[tuple[str, str]] = [
    ("Shapes", "params_style"),
    ("Identification", "notes_style"),
    ("Priors", "params_style"),
]

# -- intersphinx -------------------------------------------------------------
# The header, the footer and the cross-references lead back to the cultivars
# site. A ``dev`` build links to its ``dev`` directory and every other build to
# ``stable``. DOCS_CULTIVARS_URL overrides the address, for a preview.
_DOCS_VERSION: str = os.environ.get("DOCS_VERSION", "dev")  # dev | stable | <release>
_CULTIVARS_DOCS_URL: str = os.environ.get(
    "DOCS_CULTIVARS_URL",
    f"https://nikhilxsunder.github.io/cultivars/{'dev' if _DOCS_VERSION == 'dev' else 'stable'}/",
)
if not _CULTIVARS_DOCS_URL.endswith("/"):
    _CULTIVARS_DOCS_URL += "/"

intersphinx_mapping: dict[str, tuple[str, str | None]] = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "polars": ("https://docs.pola.rs/api/python/stable/", None),
    "cultivars": (_CULTIVARS_DOCS_URL, None),
}
intersphinx_timeout: int = 10

# -- links ------------------------------------------------------------------
rst_epilog: str = f".. _cultivars_api: {_CULTIVARS_DOCS_URL}api/index.html"

# -- switcher ---------------------------------------------------------------

_DOCS_GIT_REF: str = os.environ.get("DOCS_GIT_REF", "dev")  # branch or tag, for Edit on GitHub
# Origin and path prefix the site is served from, with the live site as the
# default. The deploy workflow passes its DOCS_BASE_URL; ``make preview``
# passes http://localhost:<port>/ and mirrors the live layout (switcher.json
# at the root, one directory per version), so the same switcher works in
# both. Canonical-URL metadata (html_baseurl, opengraph, sitemap) stays on
# the live stable URL regardless.
_DOCS_SITE_URL: str = os.environ.get(
    "DOCS_SITE_URL", "https://nikhilxsunder.github.io/cultivars-engine/"
)
if not _DOCS_SITE_URL.endswith("/"):
    _DOCS_SITE_URL += "/"

# Every build declares stable as canonical: dev and archives consolidate to it.
html_baseurl: str = "https://nikhilxsunder.github.io/cultivars-engine/stable/"

# Only stable publishes a sitemap; nothing else is meant to be indexed.
if _DOCS_VERSION != "stable":
    extensions.remove("sphinx_sitemap")

# -- HTML output -------------------------------------------------------------
html_last_updated_fmt: str = "%Y-%m-%d"

html_theme: str = "pydata_sphinx_theme"
html_title: str = "cultivars-engine"
html_logo: str = "_static/cultivars-engine-logo.png"
html_favicon: str = "_static/cultivars-engine-favicon.ico"
html_static_path: list[str] = ["_static"]
# robots.txt and the IndexNow key live at the site root and are written by
# the deploy workflow's ``root`` job from docs/root/ and a secret; per-version
# copies under stable/ are ignored by crawlers and would duplicate the key.
html_extra_path: list[str] = []
html_css_files: list[str] = ["custom.css", "consent.css"]
html_js_files: list[tuple[str, dict[str, str]]] = [("consent.js", {"defer": "defer"})]
html_show_sourcelink: bool = False

html_theme_options: dict[str, object] = {
    "analytics": {"google_analytics_id": "G-Z1W4SLP1DL"},
    "logo": {
        "image_light": "_static/cultivars-engine-logo.png",
        "image_dark": "_static/cultivars-engine-logo-dark.png",
        # The logo and the breadcrumbs' home icon lead to the cultivars landing
        # page, as they do there; see _link_home_to_cultivars. The front page
        # of this site is the "Engine reference" menu entry.
        "alt_text": "cultivars - Home",
    },
    "navbar_start": ["navbar-logo", "version-switcher"],
    "switcher": {
        "json_url": _DOCS_SITE_URL + "switcher.json",
        "version_match": _DOCS_VERSION,
    },
    "check_switcher": False,
    "show_version_warning_banner": False,
    "navbar_center": ["navbar-dropdowns"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_align": "left",
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/nikhilxsunder/cultivars",
            "icon": "fab fa-github",
        },
        {"name": "PyPI", "url": "https://pypi.org/project/cultivars/", "icon": "fab fa-python"},
        {
            "name": "Conda-Forge",
            "url": "https://anaconda.org/conda-forge/cultivars",
            "icon": "fas fa-database",
        },
        {
            "name": "Codecov",
            "url": "https://app.codecov.io/gh/nikhilxsunder/cultivars",
            "icon": "fas fa-umbrella",
        },
        # Re-enable with real URLs once the badges exist; an empty url renders
        # a self-link and warns in current pydata-sphinx-theme.
        # {"name": "OpenSSF", "url": "", "icon": "fas fa-trophy"},
        # {"name": "Zenodo", "url": "", "icon": "fas fa-book"},
    ],
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "show_prev_next": True,
    "footer_start": ["cultivars-footer"],
    "footer_center": [],
    "footer_end": [],
    # Only the front page has a source file to edit; the rest is generated.
    "secondary_sidebar_items": {
        "index": ["page-toc", "edit-this-page"],
        "contents": [],
        "api/generated/*": ["page-toc"],
    },
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}

# The cultivars repository files that are linked from the header menu.
_GITHUB_BLOB: str = (
    f"https://github.com/nikhilxsunder/cultivars/blob/{'dev' if _DOCS_VERSION == 'dev' else 'main'}"
)


def _cultivars(docname: str) -> str:
    """Return the address of a page of the cultivars documentation."""
    return f"{_CULTIVARS_DOCS_URL}{docname}.html"


html_context: dict[str, object] = {
    "github_user": "nikhilxsunder",
    "github_repo": "cultivars-engine",
    "doc_path": "docs/source",
    "github_version": _DOCS_GIT_REF,
    "cultivars_docs_url": _CULTIVARS_DOCS_URL,
    # Header menus, read by _templates/navbar-dropdowns.html: the menus of the
    # cultivars site, entry for entry, with every page there given by its
    # address and "Engine reference" pointing at this site's front page. The
    # list is maintained by hand in both repositories; keep the two in step.
    "navbar_dropdowns": [
        {
            "title": "Getting started",
            "doc": _cultivars("getting_started/index"),
            "children": [
                (_cultivars("getting_started/installation"), "Installation"),
                (_cultivars("getting_started/quickstart"), "Quickstart"),
                (_cultivars("getting_started/concepts"), "Core concepts"),
            ],
        },
        {
            "title": "User guide",
            "doc": _cultivars("user_guide/index"),
            "children": [
                (_cultivars("user_guide/choosing_a_model"), "Choosing a model"),
                (_cultivars("user_guide/diagnostics"), "Diagnostics and testing"),
                (_cultivars("user_guide/univariate_linear"), "Univariate linear models"),
                (_cultivars("user_guide/volatility"), "Volatility models"),
                (_cultivars("user_guide/var"), "Vector autoregressions"),
                (_cultivars("user_guide/structural_identification"), "Structural identification"),
                (_cultivars("user_guide/bayesian_vars"), "Bayesian VARs"),
                (_cultivars("user_guide/state_space"), "State-space models"),
                (_cultivars("user_guide/spectral"), "Spectral analysis"),
                (_cultivars("user_guide/forecasting"), "Forecasting and evaluation"),
            ],
        },
        {
            "title": "Examples",
            "doc": _cultivars("auto_examples/index"),
            "children": [
                (_cultivars("auto_examples/plot_01_monetary_policy_var"), "Monetary policy VAR"),
                (_cultivars("auto_examples/plot_02_blanchard_quah"), "Long-run restrictions"),
                (
                    _cultivars("auto_examples/plot_03_oil_market_sign_restrictions"),
                    "Oil market sign restrictions",
                ),
                (
                    _cultivars("auto_examples/plot_04_heteroskedasticity_and_proxy"),
                    "Heteroskedasticity and proxies",
                ),
                (
                    _cultivars("auto_examples/plot_05_nelson_siegel_yield_curve"),
                    "Nelson-Siegel yield curve",
                ),
                (
                    _cultivars("auto_examples/plot_06_business_cycle_regimes"),
                    "Business-cycle regimes",
                ),
                (_cultivars("auto_examples/plot_07_great_ratios_vecm"), "Cointegration and a VECM"),
                (
                    _cultivars("auto_examples/plot_08_large_bvar_forecasting"),
                    "Bayesian VAR forecasting",
                ),
                (
                    _cultivars("auto_examples/plot_09_volatility_models_var_backtest"),
                    "Equity volatility models",
                ),
                (
                    _cultivars("auto_examples/plot_10_inflation_forecast_evaluation"),
                    "Inflation forecast evaluation",
                ),
            ],
        },
        {
            "title": "API reference",
            "doc": _cultivars("api/index"),
            "children": [
                (_cultivars("api/generated/cultivars.univariate"), "cultivars.univariate"),
                (_cultivars("api/generated/cultivars.multivariate"), "cultivars.multivariate"),
                (_cultivars("api/generated/cultivars.state_space"), "cultivars.state_space"),
                (_cultivars("api/generated/cultivars.diagnostics"), "cultivars.diagnostics"),
                (_cultivars("api/generated/cultivars.forecast"), "cultivars.forecast"),
                (_cultivars("api/generated/cultivars.spectral"), "cultivars.spectral"),
                (_cultivars("api/generated/cultivars.bayes"), "cultivars.bayes"),
                (_cultivars("api/generated/cultivars.experimental"), "cultivars.experimental"),
            ],
        },
        {"title": "Engine reference", "doc": "index", "children": []},
        {
            "title": "Project",
            "doc": _cultivars("project/index"),
            "children": [
                (_cultivars("project/release_notes"), "Release notes"),
                (f"{_GITHUB_BLOB}/ROADMAP.md", "Roadmap"),
                (f"{_GITHUB_BLOB}/CONTRIBUTING.md", "Contributing"),
                (f"{_GITHUB_BLOB}/SECURITY.md", "Security policy"),
                (f"{_GITHUB_BLOB}/CODE_OF_CONDUCT.md", "Code of conduct"),
                ("https://github.com/nikhilxsunder/cultivars/issues", "Issue tracker"),
            ],
        },
    ],
}

html_meta: dict[str, str] = {
    "description": _META["description"],
    "keywords": ", ".join(_META["keywords"]),
}

# -- sitemap -----------------------------------------------------------------
sitemap_filename: str = "sitemap.xml"
sitemap_url_scheme: str = "{link}"
sitemap_excludes: list[str] = ["contents.html", "search.html", "genindex.html"]

# -- opengraph ---------------------------------------------------------------
ogp_site_url: str = html_baseurl
ogp_image: str = html_baseurl + "_static/cultivars-engine-logo.png"
ogp_description_length: int = 300
ogp_type: str = "website"
ogp_enable_meta_description: bool = True
ogp_custom_meta_tags: list[str] = [
    '<meta property="og:locale" content="en_US" />',
    '<meta property="og:site_name" content="cultivars-engine Documentation" />',
    '<meta property="og:image:alt" content="cultivars-engine Logo" />',
]

# -- sphinx-tippy ------------------------------------------------------------
tippy_props: dict[str, object] = {
    "placement": "auto-start",
    "maxWidth": 500,
    "theme": "material",
    "interactive": True,
    "delay": [200, 0],
}
tippy_anchor_parent_selector: str = "article.bd-article"  # pydata body only; skips navbar/sidebars
tippy_skip_anchor_classes: list[str] = ["headerlink", "sd-stretched-link"]
tippy_enable_mathjax: bool = True  # tips for equation references
tippy_enable_wikitips: bool = False  # build-time network fetch; low value here
tippy_enable_doitips: bool = False
tippy_add_class: str = "has-tippy"


# -- linkcode ----------------------------------------------------------------
def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Link each documented object to its source lines on GitHub."""
    if domain != "py" or not info["module"]:
        return None
    obj: object = importlib.import_module(info["module"])
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    if isinstance(obj, property):
        obj = obj.fget
    if isinstance(obj, (FunctionType, MethodType)):
        target: ModuleType | type[object] | FunctionType | MethodType = inspect.unwrap(obj)
    elif isinstance(obj, (ModuleType, type)):
        target = obj
    else:
        return None
    try:
        source_file = inspect.getsourcefile(target)
        lines, first = inspect.getsourcelines(target)
    except (OSError, TypeError):
        return None
    if source_file is None:
        return None
    try:
        relative = Path(source_file).resolve().relative_to(_ROOT)
    except ValueError:
        return None
    last = first + len(lines) - 1
    return (
        f"https://github.com/nikhilxsunder/cultivars-engine/blob/{_DOCS_GIT_REF}"
        f"/{relative.as_posix()}#L{first}-L{last}"
    )


# -- autodoc hooks -----------------------------------------------------------
def _document_type_alias(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: dict[str, object],
    lines: list[str],
) -> None:
    """Document PEP 695 ``type`` aliases re-exported through ``cultivars_engine.typing``.

    A ``TypeAliasType`` carries no ``__doc__`` of its own, so autodoc falls back
    to the generic ``typing.TypeAliasType`` docstring. Replace it with the
    docstring-comment that follows the alias in its defining module, and lead
    with the aliased value so the permitted literals are visible.
    """
    if what != "data" or not isinstance(obj, TypeAliasType):
        return
    value = repr(obj.__value__).replace("typing.", "")
    doc: list[str] = []
    module = obj.__module__
    if module is not None:
        try:
            attr_docs = ModuleAnalyzer.for_module(module).find_attr_docs()
            doc = list(attr_docs.get(("", obj.__name__), []))
        except Exception:
            doc = []
    lines[:] = [f"Alias of ``{value}``.", "", *doc]


def _drop_builtin_docstring(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: dict[str, object],
    lines: list[str],
) -> None:
    """Drop the docstring a constant inherits from its builtin type.

    autodoc falls back to ``type(obj).__doc__`` for a module constant with no
    doc comment, which prints the ``dict`` or ``tuple`` manual on its page.
    """
    if what != "data" or type(obj).__module__ != "builtins":
        return
    inherited = inspect.getdoc(type(obj)) or ""
    if [line.strip() for line in lines if line.strip()] == [
        line.strip() for line in inherited.splitlines() if line.strip()
    ]:
        lines[:] = []


def _link_home_to_cultivars(
    app: Sphinx,
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: object,
) -> None:
    """Point every link to the root document at the cultivars landing page.

    The root document is a placeholder (see ``root_doc``). The theme links to
    it from the logo and from the home icon of the breadcrumbs, which on the
    cultivars site both lead to the landing page.
    """
    relative = context["pathto"]

    def pathto(otheruri: str, *args: object, **kwargs: object) -> str:
        if otheruri == root_doc:
            return f"{_CULTIVARS_DOCS_URL}index.html"
        return relative(otheruri, *args, **kwargs)

    context["pathto"] = pathto
    if pagename == "index":
        context["prev"] = None


def setup(app: Sphinx) -> None:
    """Setup hook for Sphinx."""
    app.connect("autodoc-process-docstring", _document_type_alias)
    app.connect("autodoc-process-docstring", _drop_builtin_docstring)
    app.connect("html-page-context", _link_home_to_cultivars)
