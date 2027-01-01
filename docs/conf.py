"""Build the MHEnsemble manual from the installed Python package."""

import os

from mhensemble import __version__

project = "MHEnsemble"
author = "Nguyen Van Thieu"
release = __version__
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]
exclude_patterns = ["_build"]
autodoc_typehints = "description"
autodoc_member_order = "bysource"

html_theme = "sphinx_rtd_theme"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_static_path = ["_static"]
html_css_files = ["mhensemble.css"]
html_theme_options = {"navigation_depth": 3, "style_nav_header_background": "#164568"}
html_context = {
    "display_github": True,
    "github_user": "thieu1995",
    "github_repo": "MHEnsemble",
    "github_version": os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "main"),
    "conf_py_path": "/docs/",
}
