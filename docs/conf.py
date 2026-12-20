"""Sphinx configuration of the pypisces documentation (Read the Docs).

The pages are generated at build time from the repository README (one page
per section, grouped by topic), the executed example notebooks and the
docstrings, so the documentation always follows the code: nothing to edit
here when the README changes.
"""
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("PYPISCES_MACHINE", "none")          # no machine-specific paths on the build server

import pypisces  # noqa: E402

project = "pypisces"
author = "pypisces contributors"
copyright = "2026, pypisces contributors"
release = pypisces.__version__
version = ".".join(release.split(".")[:2])

extensions = ["myst_nb", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode",
              "sphinx.ext.mathjax", "sphinx_copybutton"]
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
nb_execution_mode = "off"                     # the notebooks are run before committing (they need the data)
nb_merge_streams = True
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
exclude_patterns = ["_build", "**.ipynb_checkpoints"]
suppress_warnings = ["myst.header", "myst.xref_missing", "docutils", "autodoc", "mystnb.unknown_mime_type"]

html_theme = "furo"
html_title = f"pypisces {release}"
html_static_path = ["_static"]
html_theme_options = {"source_repository": "https://github.com/LAWTIDEBOY/pypisces", "source_branch": "main",
                      "source_directory": "docs/", "navigation_with_keys": True}

# ----------------------------------------------------------- generated pages
GEN = os.path.join(HERE, "_generated")
# README section (start of its "## " title) -> group; sections not listed go to "Reference"
GROUPS = [
    ("Getting started", ["Install", "Data and downloads", "Quick start",
                         "Dask and large datasets", "Performance", "Tutorial",
                         "Assessment notebooks", "Automatic report"]),
    ("Plotting features", ["Maps, sections and profiles", "Figure style", "Subplots"]),
    ("Statistical analysis and operators", ["ORCA grid operations", "Interpolations", "Statistics",
                                            "Multi-model benchmark", "CMIP6 models", "Comparing runs", "T–S diagrams",
                                            "Match-ups"]),
    ("Regionalization and masks", ["Regional masks", "RECCAP2 regions", "MEOW and PPOW",
                                   "WWF Arctic marine ecoregions"]),
    ("Comparison to observational atlases", ["Time periods", "World Ocean Atlas", "PHC3.0", "MLD:", "Sea ice", "AMOC and RAPID",
                                             "Ocean currents", "SOCAT", "GLODAP", "CO₂ fluxes", "Dissolved iron",
                                             "Productivity", "Export flux"]),
    ("Reference", ["Documentation", "Module layout", "Notes and caveats", "Demo and tests", "License"]),
]
NOTEBOOKS = [("examples/pypisces_tutorial.ipynb", "Tutorial notebook"),
             ("examples/assessment/1_physics.ipynb", "Assessment 1: physics"),
             ("examples/assessment/2_nutrients_oxygen.ipynb", "Assessment 2: nutrients and oxygen"),
             ("examples/assessment/3_carbonate.ipynb", "Assessment 3: carbonate system"),
             ("examples/assessment/4_ecosystem.ipynb", "Assessment 4: ecosystem")]


def _slug(title):
    s = re.sub(r"[`*]", "", title).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:60]


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = open(path).read() if os.path.exists(path) else None
    if old != text:                                     # unchanged pages keep their time stamp (fast rebuilds)
        with open(path, "w") as f:
            f.write(text)


def generate():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    intro, *rest = re.split(r"^## ", readme, flags=re.M)
    sections = []
    for block in rest:
        title, _, body = block.partition("\n")
        sections.append((title.strip(), body))
    # links to files of the repository -> GitHub
    gh = "https://github.com/LAWTIDEBOY/pypisces/blob/main/"
    pages = {}
    for title, body in sections:
        group = next((g for g, keys in GROUPS if any(title.startswith(k) for k in keys)), "Reference")
        slug = _slug(title)
        body = re.sub(r"\]\((?!https?://|#)([^)]+)\)", lambda m: f"]({gh}{m.group(1)})", body)
        extra = ""
        if title.startswith("Tutorial"):
            extra = "\n```{toctree}\n:maxdepth: 1\n\nnotebooks/pypisces_tutorial\n```\n"
        if title.startswith("Assessment notebooks"):
            extra = ("\n```{toctree}\n:maxdepth: 1\n\n" + "\n".join(
                f"notebooks/{os.path.basename(p)[:-6]}" for p, _ in NOTEBOOKS[1:]) + "\n```\n")
        _write(os.path.join(GEN, slug + ".md"), f"# {title}\n{body}{extra}")
        pages.setdefault(group, []).append(slug)
    # order of the pages in each group: as listed in GROUPS
    titles = {_slug(t): t for t, _ in sections}
    for group, keys in GROUPS:
        if group in pages:
            pages[group].sort(key=lambda sl: next((i for i, k in enumerate(keys) if titles[sl].startswith(k)),
                                                  len(keys)))
    # notebooks (already executed: outputs and figures are kept)
    for src, title in NOTEBOOKS:
        p = os.path.join(ROOT, src)
        dst = os.path.join(GEN, "notebooks", os.path.basename(src))
        if os.path.exists(p) and (not os.path.exists(dst) or os.path.getmtime(p) > os.path.getmtime(dst)):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst)
    # API reference: one page per module
    pkgdir = os.path.join(ROOT, "pypisces")
    mods = sorted(f[:-3] for f in os.listdir(pkgdir) if f.endswith(".py") and not f.startswith("_"))
    for sub in sorted(os.listdir(pkgdir)):                   # sub-packages (regions, synthetic): one page per part
        if os.path.isfile(os.path.join(pkgdir, sub, "__init__.py")):
            mods += [f"{sub}.{f[:-3]}" for f in sorted(os.listdir(os.path.join(pkgdir, sub)))
                     if f.endswith(".py") and not f.startswith("_")]
    for m in mods:
        _write(os.path.join(GEN, "api", m + ".rst"),
               f"``pypisces.{m}``\n{'=' * (len(m) + 13)}\n\n.. automodule:: pypisces.{m}\n")
    # function inventory with a live filter
    import html
    from pypisces.inventory import _public
    rows = []
    for name, mod, kind, summary, doc, obj in _public():
        link = f"{mod}.html#pypisces.{mod}.{name}"
        rows.append(f'<tr><td><a href="{link}"><code>pp.{name}</code></a></td><td>{kind}</td>'
                    f'<td><code>{mod}</code></td><td>{html.escape(summary)}</td>'
                    f'<td style="display:none">{html.escape(doc[:2000])}</td></tr>')
    _write(os.path.join(GEN, "api", "functions.md"),
           "# Function inventory\n\nEvery public function and class of pypisces (" + str(len(rows)) +
           "), with the first line of its documentation; the name links to the full documentation. Type to "
           "filter (names and full docstrings are searched). In Python: `pp.search(\"keyword\")`, "
           "`pp.functions()`, `help(pp.name)`.\n\n"
           '<input id="fn-filter" type="search" placeholder="Filter: e.g. regrid, sea ice, taylor..." '
           'style="width:100%;padding:0.5em;font-size:1em;margin-bottom:0.5em" '
           'oninput="(function(q){q=q.toLowerCase().split(/\\s+/).filter(Boolean);var n=0;'
           "document.querySelectorAll('#fn-table tbody tr').forEach(function(r){var t=r.textContent.toLowerCase();"
           "var ok=q.every(function(k){return t.indexOf(k)>=0});r.style.display=ok?'':'none';if(ok)n++});"
           "document.getElementById('fn-count').textContent=n+' shown'})(this.value)\">\n"
           f'<p id="fn-count">{len(rows)} shown</p>\n\n'
           '<table id="fn-table"><thead><tr><th>name</th><th>kind</th><th>module</th><th>summary</th>'
           '<th style="display:none"></th></tr></thead><tbody>\n' + "\n".join(rows) + "\n</tbody></table>\n")
    _write(os.path.join(GEN, "api", "index.md"),
           "# API reference\n\nEvery public function is also available at the top level (`pp.<name>` after "
           "`import pypisces as pp`). All functions in one searchable table: [Function inventory](functions.md). One page per module:\n\n```{toctree}\n:maxdepth: 1\n\n"
           + "\n".join(mods) + "\n```\n")
    # home page: README introduction + one toctree per group
    intro = re.sub(r"^# pypisces\s*\n", "", intro)
    toc = ""
    for group, _ in GROUPS:
        entries = [f"_generated/{s}" for s in pages.get(group, [])]
        if group == "Reference":
            entries[1:1] = ["_generated/api/functions"]       # after Documentation
            entries.append("_generated/api/index")
        toc += f"\n```{{toctree}}\n:maxdepth: 1\n:caption: {group}\n\n" + "\n".join(entries) + "\n```\n"
    _write(os.path.join(HERE, "index.md"),
           f"# pypisces {release}\n\n{intro.strip()}\n\nSource code: "
           "<https://github.com/LAWTIDEBOY/pypisces>\n" + toc)


generate()
