"""Automatic assessment report of a run: ``pypisces-report``.

Executes the assessment notebooks (``examples/assessment``: physics,
nutrients and oxygen, carbonate system, ecosystem, CMIP6 benchmark, and the
comparison with a second run when one is given) for one run, saves each
executed notebook and its HTML version, and writes ``index.html``: the run,
the status and duration of each notebook, the statistics of every variable
against the observations (bias, RMSE, correlation, std ratio), the global
budgets next to the CMIP6 models and the observations, and the scores of the
two runs. Runs well in a batch job (no display needed)::

    pypisces-report --run /scratch/me/run42 --mesh /scratch/me/mesh_mask.nc --years 2000 2009 --label run42
    pypisces-report --run run42/ --run-b run41/ --label-b run41 --out report_run42_vs_41
    pypisces-report --synthetic --notebooks 1 4 6          # synthetic case, three notebooks

The notebooks read their parameters from environment variables
(``PYPISCES_RUN``, ``PYPISCES_MESH``, ``PYPISCES_CONFIG``, ``PYPISCES_FREQ``,
``PYPISCES_YEARS``, ``PYPISCES_LABEL``, ``PYPISCES_RUN_B``...), set here. They
are those of a clone of the repository (``pip install -e .``); ``--notebooks-dir``
points to another copy. Needs ``nbclient``, ``nbformat``, ``nbconvert`` and
``ipykernel`` (``pip install -e ".[report]"``).
"""
import argparse
import datetime as _dt
import glob
import html
import os
import socket
import time

import pandas as pd

__all__ = ["NOTEBOOKS", "assessment_notebooks", "make_report"]

#: the assessment notebooks, in order
NOTEBOOKS = ["1_physics", "2_nutrients_oxygen", "3_carbonate", "4_ecosystem", "5_cmip6_benchmark",
             "6_compare_runs"]


def assessment_notebooks(directory=None):
    """Folder of the assessment notebooks: ``directory``, or
    ``examples/assessment`` of the repository clone pypisces is installed
    from."""
    here = os.path.dirname(os.path.abspath(__file__))
    cand = [directory] if directory else [os.path.join(here, "..", "examples", "assessment"),
                                          os.path.join(os.getcwd(), "examples", "assessment")]
    for d in cand:
        if d and os.path.isfile(os.path.join(d, "1_physics.ipynb")):
            return os.path.abspath(d)
    raise FileNotFoundError("assessment notebooks not found (examples/assessment of a clone of the repository): "
                            "give --notebooks-dir")


def _select(notebooks, run_b, synthetic):
    if not notebooks:
        sel = NOTEBOOKS[:5] + (["6_compare_runs"] if (run_b or synthetic) else [])
    else:
        sel = []
        for n in notebooks:
            n = str(n)
            match = [x for x in NOTEBOOKS if x == n or x.split("_")[0] == n or x.endswith(n)]
            if not match:
                raise ValueError(f"unknown notebook {n!r}: {NOTEBOOKS}")
            sel.append(match[0])
    return sel


def _execute(path, out_dir, env, timeout, kernel, hide_code):
    """Execute one notebook (fresh outputs) with ``env`` set; save the
    executed .ipynb and its .html in ``out_dir``. Returns (status, error)."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, DeadKernelError
    nb = nbformat.read(path, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    name = os.path.splitext(os.path.basename(path))[0]
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: v for k, v in env.items() if v is not None})
    status, err = "ok", ""
    try:
        client = NotebookClient(nb, timeout=timeout, kernel_name=kernel or "python3",
                                resources={"metadata": {"path": os.path.dirname(path)}})
        client.execute()
    except CellExecutionError as e:
        status, err = "error", str(e).strip().splitlines()[-1][:500] if str(e).strip() else "cell error"
    except DeadKernelError as e:
        status, err = "kernel died", str(e)[:500]
    except Exception as e:                                         # noqa: BLE001
        status, err = "failed", f"{type(e).__name__}: {e}"[:500]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    nbformat.write(nb, os.path.join(out_dir, f"{name}.ipynb"))
    try:
        from nbconvert import HTMLExporter
        exp = HTMLExporter()
        exp.exclude_input = hide_code
        exp.exclude_input_prompt = exp.exclude_output_prompt = True
        body, _ = exp.from_notebook_node(nb)
        with open(os.path.join(out_dir, f"{name}.html"), "w", encoding="utf-8") as f:
            f.write(body)
    except Exception as e:                                         # noqa: BLE001
        err = (err + " | " if err else "") + f"HTML export: {e}"[:300]
    return status, err


_CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:2em auto;max-width:1200px;color:#222;padding:0 1em}
h1{margin-bottom:.2em} .meta{color:#555;margin-bottom:1.5em} table{border-collapse:collapse;margin:.5em 0 1.5em;
font-size:.9em} th,td{border:1px solid #ddd;padding:.3em .6em;text-align:right} th{background:#f4f4f4}
td:first-child,th:first-child{text-align:left} .ok{color:#1a7f37;font-weight:600} .bad{color:#c0392b;font-weight:600}
a{color:#2557a7} .note{color:#666;font-size:.85em}
"""


def _table(df, fmt="{:.3g}", color=None):
    if df is None or not len(df):
        return "<p class='note'>none</p>"
    cols = list(df.columns)
    idx_names = [n or "" for n in (df.index.names if df.index.nlevels > 1 else [df.index.name])]
    out = ["<table><tr>" + "".join(f"<th>{html.escape(str(n))}</th>" for n in idx_names)
           + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols) + "</tr>"]
    for i, row in df.iterrows():
        keys = i if isinstance(i, tuple) else (i,)
        cells = "".join(f"<td>{html.escape(str(k))}</td>" for k in keys)
        for c in cols:
            v = row[c]
            style = color(c, v) if color else ""
            try:
                txt = fmt.format(float(v)) if pd.notnull(v) and not isinstance(v, str) else ("" if pd.isnull(v) else v)
            except (TypeError, ValueError):
                txt = str(v)
            cells += f"<td{style}>{html.escape(str(txt))}</td>"
        out.append(f"<tr>{cells}</tr>")
    return "".join(out) + "</table>"


def _corr_color(c, v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    if c == "corr":
        g = max(0.0, min(1.0, (v - 0.5) / 0.5))
        return f" style='background:rgba({int(220 * (1 - g))},{int(180 * g + 40)},90,0.25)'"
    return ""


def _index(out_dir, info, rows):
    from . import __version__
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>pypisces report: "
             f"{html.escape(info['label'])}</title><style>{_CSS}</style></head><body>",
             f"<h1>Assessment of {html.escape(info['label'])}</h1>",
             "<div class='meta'>" + " · ".join(html.escape(f"{k}: {v}") for k, v in info.items() if k != "label")
             + f" · pypisces {__version__}</div>", "<h2>Notebooks</h2><table><tr><th>notebook</th><th>status</th>"
             "<th>minutes</th><th>error</th></tr>"]
    for r in rows:
        cls = "ok" if r["status"] == "ok" else "bad"
        link = f"<a href='{r['name']}.html'>{r['name']}</a>" if os.path.exists(os.path.join(out_dir, r["name"] + ".html")) \
            else r["name"]
        parts.append(f"<tr><td>{link}</td><td class='{cls}'>{html.escape(r['status'])}</td>"
                     f"<td>{r['minutes']:.1f}</td><td>{html.escape(r['error'])}</td></tr>")
    parts.append("</table>")
    summaries = []
    for r in rows:
        f = os.path.join(out_dir, f"summary_{r['name']}.csv")
        if os.path.exists(f):
            s = pd.read_csv(f, index_col=0)
            s.insert(0, "notebook", r["name"].split("_", 1)[1].replace("_", " "))
            summaries.append(s)
    if summaries:
        s = pd.concat(summaries)
        keep = [c for c in ("notebook", "observations", "units", "mean_model", "mean_obs", "bias", "rmse", "corr",
                            "std_ratio", "n") if c in s.columns]
        parts.append("<h2>Statistics against the observations</h2>"
                     "<p class='note'>Global statistics of each variable (model on the observation grid, common "
                     "points); correlation coloured from 0.5 (red) to 1 (green).</p>" + _table(s[keep], color=_corr_color))
    for fname, title in (("budgets_cmip6.csv", "Global budgets: run and CMIP6 models"),
                         ("budgets_observations.csv", "Global budgets: observations"),
                         ("budgets_runs.csv", "Global budgets: the two runs"),
                         ("scores_runs.csv", "Scores of the two runs against the observations")):
        f = os.path.join(out_dir, fname)
        if os.path.exists(f):
            df = pd.read_csv(f, index_col=list(range(3)) if fname == "scores_runs.csv" else 0)
            parts.append(f"<h2>{title}</h2>" + _table(df))
    if os.path.exists(os.path.join(out_dir, "budgets_cmip6.csv")) or os.path.exists(os.path.join(out_dir, "budgets_runs.csv")):
        from .budgets import literature_table
        parts.append("<h2>Published global estimates</h2>" + _table(literature_table(), fmt="{}"))
    parts.append(f"<p class='note'>Written {_dt.datetime.now():%Y-%m-%d %H:%M} on {socket.gethostname()}.</p>"
                 "</body></html>")
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


def make_report(run=None, mesh=None, config="", freq="", years=None, label=None, out="pypisces_report",
                notebooks=None, run_b=None, mesh_b=None, label_b=None, cmip6_root=None, synthetic=False,
                notebooks_dir=None, timeout=7200, kernel=None, hide_code=True, verbose=True):
    """Execute the assessment notebooks for a run and write the report in
    ``out`` (see the module documentation). ``notebooks``: numbers or names
    (default 1–5, and 6 with ``run_b``); ``years``: (first, last); ``timeout``:
    seconds per cell. Returns the path of ``index.html``."""
    src = assessment_notebooks(notebooks_dir)
    sel = _select(notebooks, run_b, synthetic)
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "summary_*.csv")) + glob.glob(os.path.join(out, "budgets_*.csv")) + \
            glob.glob(os.path.join(out, "scores_*.csv")):
        os.remove(f)
    label = label or ("synthetic" if synthetic else os.path.basename(str(run).rstrip("/")) or "run")
    env = {"PYPISCES_REPORT_DIR": out, "PYPISCES_LABEL": label, "MPLBACKEND": "Agg"}
    if synthetic:
        env["PYPISCES_REPORT_SYNTHETIC"] = "1"
    else:
        if not run:
            raise ValueError("give the run folder (run=...) or synthetic=True")
        env.update(PYPISCES_RUN=os.path.abspath(run), PYPISCES_MESH=mesh and os.path.abspath(mesh),
                   PYPISCES_CONFIG=config, PYPISCES_FREQ=freq)
    if years:
        env["PYPISCES_YEARS"] = f"{years[0]}-{years[1]}"
    if run_b:
        env.update(PYPISCES_RUN_B=os.path.abspath(run_b), PYPISCES_MESH_B=mesh_b and os.path.abspath(mesh_b),
                   PYPISCES_LABEL_B=label_b or os.path.basename(str(run_b).rstrip("/")))
    if cmip6_root:
        env["PYPISCES_CMIP6_ROOT"] = cmip6_root
    info = {"label": label, "run": "synthetic case" if synthetic else os.path.abspath(run),
            "years": f"{years[0]}–{years[1]}" if years else "all", "second run": run_b or "",
            "date": f"{_dt.datetime.now():%Y-%m-%d}", "host": socket.gethostname()}
    info = {k: v for k, v in info.items() if v}
    rows = []
    for name in sel:
        t0 = time.time()
        if verbose:
            print(f"[report] {name} ...", flush=True)
        env["PYPISCES_REPORT_NOTEBOOK"] = name
        status, err = _execute(os.path.join(src, f"{name}.ipynb"), out, env, timeout, kernel, hide_code)
        rows.append({"name": name, "status": status, "error": err, "minutes": (time.time() - t0) / 60})
        if verbose:
            print(f"[report] {name}: {status} ({rows[-1]['minutes']:.1f} min){' ' + err if err else ''}", flush=True)
        _index(out, info, rows)                                    # updated after each notebook
    path = _index(out, info, rows)
    if verbose:
        print("[report] written:", path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pypisces-report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="folder of the run outputs")
    ap.add_argument("--mesh", help="mesh mask (default: <run>/mesh_mask.nc)")
    ap.add_argument("--config", default="", help="configuration in the file names (e.g. ORCA1; default: any)")
    ap.add_argument("--freq", default="", help="output frequency in the file names (e.g. 1m; default: any)")
    ap.add_argument("--years", nargs=2, type=int, help="first and last year averaged")
    ap.add_argument("--label", help="name of the run in the report")
    ap.add_argument("--run-b", help="second run: adds the comparison notebook")
    ap.add_argument("--mesh-b", help="mesh mask of the second run (default: the same)")
    ap.add_argument("--label-b", help="name of the second run")
    ap.add_argument("--cmip6-root", help="CMIP6 archive for the benchmark notebook")
    ap.add_argument("--notebooks", nargs="+", help="numbers or names (default: 1-5, and 6 with --run-b)")
    ap.add_argument("--out", default="pypisces_report", help="output folder (default: pypisces_report)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic case (no data needed)")
    ap.add_argument("--notebooks-dir", help="folder of the assessment notebooks (default: the repository's)")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per cell (default 7200)")
    ap.add_argument("--kernel", help="Jupyter kernel (default: python3)")
    ap.add_argument("--show-code", action="store_true", help="keep the code cells in the HTML pages")
    a = ap.parse_args(argv)
    make_report(a.run, a.mesh, a.config, a.freq, a.years, a.label, a.out, a.notebooks, a.run_b, a.mesh_b, a.label_b,
                a.cmip6_root, a.synthetic, a.notebooks_dir, a.timeout, a.kernel, not a.show_code)


if __name__ == "__main__":
    main()
