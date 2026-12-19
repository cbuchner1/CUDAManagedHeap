# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOXYGEN_XML = ROOT / "build" / "docs" / "doxygen" / "xml"

project = "CUDAManagedHeap"
author = "Christian Buchner"
copyright = "2026, Christian Buchner"
version = "0.6.3"
release = "0.6.3"

extensions = [
    "myst_parser",
    "breathe",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
master_doc = "index"
exclude_patterns = [
    "_build",
    "Doxyfile",
    "requirements.txt",
    "README.md",
    "design",
]
nitpicky = False

breathe_projects = {"CUDAManagedHeap": str(DOXYGEN_XML)}
breathe_default_project = "CUDAManagedHeap"
breathe_show_include = False

myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist"]

html_theme = "furo"
html_title = "CUDAManagedHeap 0.6.3 documentation"
html_baseurl = "https://cbuchner1.github.io/CUDAManagedHeap/"
html_static_path = []
