"""
Inventory of the public functions and classes of pypisces, with a keyword
search in their names and docstrings.

>>> pp.search("regrid")            # print the matches with their first doc line
>>> pp.functions()                 # pandas table: name, module, kind, summary
>>> help(pp.OrcaRegridder)         # full documentation of one of them
"""
from __future__ import annotations

import inspect


def _public():
    import pypisces as pp
    out = []
    for name in dir(pp):
        if name.startswith("_"):
            continue
        obj = getattr(pp, name)
        mod = getattr(obj, "__module__", "") or ""
        if not callable(obj) or not mod.startswith("pypisces"):
            continue
        doc = inspect.getdoc(obj) or ""
        out.append((name, mod.replace("pypisces.", ""), "class" if inspect.isclass(obj) else "function",
                    doc.strip().split("\n\n")[0].replace("\n", " "), doc, obj))
    return out


def functions(module=None):
    """Table (pandas DataFrame) of every public function and class:
    ``name``, ``module``, ``kind`` and ``summary`` (first paragraph of the
    docstring). ``module="regrid"`` keeps one module."""
    import pandas as pd
    rows = [r[:4] for r in _public() if module is None or r[1] == module or r[1].startswith(module + ".")]
    return pd.DataFrame(rows, columns=["name", "module", "kind", "summary"]).set_index("name")


def search(*keywords, docstrings=True, show=True, signature=True):
    """Find functions and classes whose name (and docstring, by default)
    contains all the ``keywords`` (case-insensitive), e.g.
    ``pp.search("sea ice")``, ``pp.search("regrid", "orca")``. Prints name,
    signature, module and first doc line; returns the list of names."""
    keys = [k.lower() for k in keywords]
    hits = []
    for name, mod, kind, summary, doc, obj in _public():
        text = (name + " " + (doc if docstrings else "")).lower()
        if all(k in text for k in keys):
            hits.append(name)
            if show:
                sig = ""
                if signature:
                    try:
                        sig = str(inspect.signature(obj))
                    except (TypeError, ValueError):
                        sig = "(...)"
                    if len(sig) > 90:
                        sig = sig[:87] + "...)"
                print(f"pp.{name}{sig}   [{mod}]\n    {summary[:200]}")
    if show and not hits:
        print(f"no function matches {keywords}")
    return hits
