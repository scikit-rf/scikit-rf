"""
Render marimo notebooks with nbsphinx, and add an interactive version of them to the HTML build.

The static page comes from :func:`marimo_to_notebook`. The interactive page runs Python in
the browser (WebAssembly), with a scikit-rf wheel that is built from this repository.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
from sphinx.errors import ExtensionError
from sphinx.util import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
# Folder of the interactive pages in the HTML output. They share it, so that marimo's assets exist only once.
INTERACTIVE_DIR = "marimo"


def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    """Run a Python module and capture its output."""
    return subprocess.run(
        [sys.executable, "-m", *args], cwd=cwd,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def marimo_to_notebook(source: str) -> nbformat.NotebookNode:
    """
    Run a marimo notebook and return it as a Jupyter notebook with outputs.

    This is a converter for ``nbsphinx_custom_formats``. nbsphinx only passes the
    text of the file, so the notebook runs from a temporary folder and can't open
    data files relative to its own location.

    Parameters
    ----------
    source : str
        Content of the marimo notebook.

    Returns
    -------
    nbformat.NotebookNode
        The executed notebook. nbsphinx is told not to execute it again.
    """
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "notebook.py").write_text(source, encoding="utf-8")
        result = _run("marimo", "export", "ipynb", "notebook.py", "-o", "notebook.ipynb",
                      "--include-outputs", "--sort", "top-down", cwd=Path(tmp))
        if result.returncode != 0:
            # nbsphinx swallows exceptions of converters, so report the problem here.
            logger.warning("marimo export failed:\n%s", result.stderr)
        nb = nbformat.read(Path(tmp) / "notebook.ipynb", as_version=4)

    for cell in nb.cells:
        if cell.cell_type == "code":
            # UI elements are empty without marimo's JavaScript
            cell.outputs = [o for o in cell.outputs if "<marimo-" not in str(o.get("data", ""))]

    nb.metadata["nbsphinx"] = {"execute": "never"}
    return nb


def export_interactive(app, exception):
    """Export all marimo notebooks as interactive pages, after the HTML build."""
    if exception is not None or app.builder.name != "html":
        return
    notebooks = {doc: app.env.doc2path(doc) for doc in sorted(app.env.found_docs)}
    notebooks = {doc: Path(path) for doc, path in notebooks.items() if str(path).endswith(".py")}
    if not notebooks:
        return

    outdir = Path(app.outdir).resolve() / INTERACTIVE_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        result = _run("build", "--wheel", "--outdir", str(tmp), str(REPO), cwd=tmp)
        if result.returncode != 0:
            raise ExtensionError(f"Building the scikit-rf wheel failed:\n{result.stdout}{result.stderr}")
        wheel = next(tmp.glob("*.whl"))
        # marimo copies the wheel to the output, and installs it in the browser
        header = f'# /// script\n# dependencies = ["marimo", "scikit-rf[plot] @ ./{wheel.name}"]\n# ///\n\n'

        for doc, path in notebooks.items():
            logger.info("exporting interactive notebook %s", doc)
            (tmp / "notebook.py").write_text(header + path.read_text(encoding="utf-8"), encoding="utf-8")
            page = outdir / (doc.replace("/", "_") + ".html")
            result = _run("marimo", "export", "html-wasm", "notebook.py", "-o", str(page),
                          "--mode", "run", "--no-sandbox", "--force", cwd=tmp)
            if result.returncode != 0:
                raise ExtensionError(f"marimo export of {doc} failed:\n{result.stderr}")


def setup(app):
    app.connect("build-finished", export_interactive)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
