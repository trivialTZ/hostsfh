from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hostsfh import __version__  # noqa: E402

project = "hostsfh"
author = "Xianzhe Tang"
copyright = "2026, Xianzhe Tang"
release = version = __version__
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode",
              "sphinx_copybutton", "sphinx_design"]
myst_enable_extensions = ["dollarmath", "colon_fence", "html_image"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]
autodoc_member_order = "bysource"
autodoc_mock_imports = ["jax", "nautilus", "h5py", "bagpipes"]
napoleon_google_docstring = False

html_theme = "furo"
html_title = "hostsfh"
html_favicon = "../assets/icon.svg"
html_static_path = ["../assets"]
html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/trivialTZ/hostsfh/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#2563EB", "color-brand-content": "#2563EB"},
    "dark_css_variables": {"color-brand-primary": "#60A5FA", "color-brand-content": "#60A5FA",
                           "color-background-primary": "#0d1117",
                           "color-background-secondary": "#151b23"},
}
