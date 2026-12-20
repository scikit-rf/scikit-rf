#
# scikit-rf (aka skrf) documentation build configuration file
#

# -- Project information -----------------------------------------------------

project = 'scikit-rf'
copyright = '2025, scikit-rf team'
author = 'scikit-rf team'

# -- General configuration ---------------------------------------------------

import os
import sys
import warnings

warnings.filterwarnings('ignore')

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
sys.path.insert(0, os.path.abspath('../../'))

import skrf as rf

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

# Add any Sphinx extension module names here, as strings. They can be extensions
# coming with Sphinx (named 'sphinx.ext.*') or your custom ones.
sys.path.insert(0, os.path.abspath('../sphinxext'))

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosectionlabel',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'nbsphinx',
    'marimo_notebook',
    'sphinx_codeautolink',
    'sphinx_copybutton',
    #'inheritance_diagram',
    'IPython.sphinxext.ipython_directive',
    'IPython.sphinxext.ipython_console_highlighting',
    ]

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

# NBsphinx settings
nbsphinx_execute = 'always'
nbsphinx_allow_errors = True
nbsphinx_kernel_name = 'python'
numpydoc_show_class_members = False
nbsphinx_timeout = 180
# Render notebook figures as SVG, so they stay sharp on high-DPI screens
nbsphinx_execute_arguments = [
    "--InlineBackend.figure_formats={'svg'}",
]
# marimo notebooks are plain Python files
nbsphinx_custom_formats = {
    '.py': 'marimo_notebook.marimo_to_notebook',
}
# Link each marimo notebook to its interactive version, which marimo_notebook adds to the HTML build.
nbsphinx_prolog = r"""
{% if (env.doc2path(env.docname, base=False)|string).endswith('.py') %}
.. only:: builder_html

    .. tip::

        .. raw:: html

            <p><a href="{{ '../' * env.docname.count('/') }}marimo/{{
            env.docname.replace('/', '_')|urlencode }}.html">Open the interactive version</a> of this page.
            It runs Python in your browser, so it takes a while to load.</p>
{% endif %}
"""

# Autodoc settings
autodoc_typehints = "description"

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix of source filenames.
source_suffix = '.rst'

# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['conf.py', '_build', 'Thumbs.db', '.DS_Store', "**/*.rst.rst", '**.ipynb_checkpoints']

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'sphinx'


# -- Options for HTML output ---------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.

html_theme = "shibuya"

html_theme_options = {
    "accent_color": "blue",
    "light_logo": "_static/logo.svg",
    "dark_logo": "_static/logo.svg",
    "github_url": "https://github.com/scikit-rf/scikit-rf",
    # Icons in the navbar, linking to the community channels the README lists.
    "nav_socials": [
        {
            "name": "GitHub",
            "url": "https://github.com/scikit-rf/scikit-rf",
            "icon": "simple-icons:github",
        },
        {
            "name": "LinkedIn",
            "url": "https://www.linkedin.com/groups/12462155/",
            "icon": "simple-icons:linkedin",
        },
        {
            "name": "Matrix",
            "url": "https://app.element.io/#/room/#scikit-rf:matrix.org",
            "icon": "simple-icons:matrix",
        },
    ],
    "nav_links": [
        {"title": "Home", "url": "index"},
        {"title": "Tutorials", "url": "tutorials/index"},
        {"title": "Examples", "url": "examples/index"},
        {"title": "API", "url": "skrf/index"},
        {"title": "GitHub", "url": "https://github.com/scikit-rf/scikit-rf", "external": True},
    ],
    # Two levels: each page, and the pages or section headings under it.
    "toctree_collapse": True,
    "toctree_maxdepth": 2,
    "toctree_titles_only": False,
    "show_ai_links": False,
}

html_css_files = ['skrf.css']
html_js_files = ['skrf.js']

# Add any paths that contain custom themes here, relative to this directory.
# html_theme_path = []

# The name for this set of Sphinx documents.  If None, it defaults to
# "<project> v<release> documentation".
html_title = 'scikit-rf'

# A shorter title for the navigation bar.  Default is the same as html_title.
html_short_title = html_title

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
#html_logo = 'scikit-rf-logo-flat.svg'
#html_logo = '_static/scikit-rf-logo-flat-docs.svg'

# The name of an image file (within the static path) to use as favicon of the
# docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
#html_favicon = None

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# Output file base name for HTML help builder.
htmlhelp_basename = 'skrfdoc'


# -- Options for LaTeX output --------------------------------------------------

# The paper size ('letter' or 'a4').
#latex_paper_size = 'letter'

# The font size ('10pt', '11pt' or '12pt').
#latex_font_size = '10pt'

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title, author, documentclass [howto/manual]).
latex_documents = [
  ('index', 'scikit-rf.tex', 'scikit-rf Documentation',
   'scikit-rf Developers', 'manual'),
]

# The name of an image file (relative to this directory) to place at the top of
# the title page.
latex_logo = '_static/scikit-rf-title-flat.pdf'

# For "manual" documents, if this is true, then toplevel headings are parts,
# not chapters.
#latex_use_parts = False

# If true, show page references after internal links.
#latex_show_pagerefs = False

# If true, show URL addresses after external links.
#latex_show_urls = False

# Additional stuff for the LaTeX preamble.
latex_preamble = r'\usepackage{epstopdf}'

# Documents to append as an appendix to all manuals.
#latex_appendices = []

# If false, no module index is generated.
#latex_domain_indices = True

autosummary_generate = True

# Link names in code examples, notebooks included, to their API pages.
codeautolink_concat_default = True
# Some docstring examples are pseudo-code that isn't valid Python; those just go unlinked.
suppress_warnings = ['codeautolink.parse_block', 'codeautolink.match_block']

# Copy code without its prompts.
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: "
copybutton_prompt_is_regexp = True

# -- Options for manual page output --------------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [
    ('index', 'scikit-rf', 'scikit-rf Documentation',
     ['alex arsenovic'], 1)
]


# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'matplotlib': ('https://matplotlib.org/stable', None),
    'pd': ('https://pandas.pydata.org/docs', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'xarray': ('https://docs.xarray.dev/en/stable', None),
}

def process_signature(app, what, name, obj, options, signature, return_annotation):

    func_name = name.split(".")[-1]
    if func_name.startswith("plot_") and func_name[5:] in rf.Network._generated_functions().keys():
        signature = signature.split(",")[2:]
        return "(" + ", ".join(signature), return_annotation

    return signature, return_annotation

# The API pages moved from api/ to skrf/. For each built page skrf/<path>,
# write a stub at api/<path> that redirects to it, so old links keep working.
# The script keeps the #fragment; the meta refresh is the fallback without JS.
_REDIRECT_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Moved</title>
<link rel="canonical" href="{target}">
<meta http-equiv="refresh" content="0; url={target}">
<script>location.replace("{target}" + location.hash);</script>
</head>
<body>This page has moved to <a href="{target}">{target}</a>.</body>
</html>
"""

def write_api_redirects(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    outdir = str(app.outdir)
    new_root = os.path.join(outdir, "skrf")
    for dirpath, _, filenames in os.walk(new_root):
        for filename in filenames:
            if not filename.endswith(".html"):
                continue
            relpath = os.path.relpath(os.path.join(dirpath, filename), new_root)
            stub = os.path.join(outdir, "api", relpath)
            # relative, so that the redirect stays within the same docs version
            depth = relpath.count(os.sep) + 1
            target = "../" * depth + "skrf/" + relpath.replace(os.sep, "/")
            os.makedirs(os.path.dirname(stub), exist_ok=True)
            with open(stub, "w", encoding="utf-8") as f:
                f.write(_REDIRECT_PAGE.format(target=target))

def setup(app):
    app.connect("autodoc-process-signature", process_signature)
    app.connect("build-finished", write_api_redirects)
