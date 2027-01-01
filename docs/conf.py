"""Build from the installed MHEnsemble package."""

from mhensemble import __version__

project = "MHEnsemble"
author = "Nguyen Van Thieu"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.mathjax"]
html_theme = "sphinx_rtd_theme"
exclude_patterns = ["_build"]
autodoc_typehints = "description"
autodoc_member_order = "bysource"
