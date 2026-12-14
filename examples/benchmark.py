"""Time the main pypisces diagnostics on your own mesh and files (or on a synthetic ORCA1-size run).

Use it to see where the time goes before a long analysis, to choose chunks / a cluster,
or to compare two pypisces versions.

Examples
--------
On your run (grid_T files, monthly), e.g. on the HPC jupyterhub terminal::

    python examples/benchmark.py --mesh mesh_mask.nc --files "/path/run/*_1m_*grid_T.nc" --years 2010-2014

With a dask cluster of process workers sized from the SLURM / PBS job::

    python examples/benchmark.py --mesh mesh_mask.nc --files "..." --cluster

Without data: builds an ORCA1-size mesh (1°, 75 levels) and 12 monthly grid_T files in a temporary folder::

    python examples/benchmark.py --synthetic

Optional: ``--meow path/to/MEOW_shapefile.shp`` adds the MEOW-region statistics, ``--quantiles``
the weighted quantiles (q10/q90, not timed by default: slow),
``--csv timings.csv`` writes the results, ``--only regrid,ts`` runs only the matching steps.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile
import time
import warnings

import numpy as np


def _synthetic(folder, nmonths=12):
    import pandas as pd
    import xarray as xr
    from pypisces import synthetic as syn

    mesh_path = os.path.join(folder, "mesh_mask_orca1like.nc")
    if not os.path.exists(mesh_path):
        print("building an ORCA1-like mesh (1°, 75 levels) ...", flush=True)
        syn.make_tripolar_meshmask(dlon=1.0, nz=75).to_netcdf(mesh_path)
    mesh = xr.open_dataset(mesh_path)
    nz, ny, nx = mesh.sizes["z"], mesh.sizes["y"], mesh.sizes["x"]
    lat = mesh.gphit.values[0]
    z = mesh.gdept_1d.values[0]
    m = mesh.tmask.values[0].astype(bool)
    rng = np.random.default_rng(0)
    for d in pd.date_range("2000-01-01", periods=nmonths, freq="MS") + pd.Timedelta(days=14):
        path = os.path.join(folder, f"ORCA1_1m_{d:%Y%m}_grid_T.nc")
        if os.path.exists(path):
            continue
        t = (25 * np.cos(np.deg2rad(lat))[None] * np.exp(-z[:, None, None] / 800) + 1
             + rng.normal(0, .3, (nz, ny, nx))).astype("f4")
        s = (34.5 + 0.5 * np.cos(np.deg2rad(2 * lat))[None] + rng.normal(0, .05, (nz, ny, nx))).astype("f4")
        t[~m] = 0
        s[~m] = 0
        xr.Dataset({"votemper": (("time_counter", "deptht", "y", "x"), t[None]),
                    "vosaline": (("time_counter", "deptht", "y", "x"), s[None])},
                   coords={"time_counter": [d], "deptht": z, "nav_lon": (("y", "x"), mesh.glamt.values[0]),
                           "nav_lat": (("y", "x"), lat)}).to_netcdf(path)
    return mesh_path, os.path.join(folder, "ORCA1_1m_*_grid_T.nc")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", help="mesh_mask file")
    ap.add_argument("--files", help="glob of grid_T files (quote it)")
    ap.add_argument("--var", help="3-D variable to time (default: model temperature)")
    ap.add_argument("--years", help="e.g. 2010-2014 (default: all)")
    ap.add_argument("--synthetic", action="store_true", help="ORCA1-size synthetic run in a temporary folder")
    ap.add_argument("--folder", help="folder for --synthetic files (kept; default: a temporary folder)")
    ap.add_argument("--cluster", action="store_true", help="start a dask cluster (pp.start_cluster)")
    ap.add_argument("--chunks", default=None, help="chunks for open_nemo, e.g. 'time=1' (default: pypisces default)")
    ap.add_argument("--meow", help="MEOW/PPOW shapefile: adds MEOW region statistics")
    ap.add_argument("--quantiles", action="store_true", help="also time weighted quantiles (q10/q90, slow)")
    ap.add_argument("--only", help="comma-separated words: run only the steps whose name contains one")
    ap.add_argument("--csv", help="write the timings to this CSV file")
    a = ap.parse_args(argv)

    warnings.simplefilter("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xarray as xr
    import pypisces as pp

    if a.synthetic:
        folder = a.folder or tempfile.mkdtemp(prefix="pypisces_bench_")
        os.makedirs(folder, exist_ok=True)
        a.mesh, a.files = _synthetic(folder)
    if not (a.mesh and a.files):
        ap.error("give --mesh and --files, or --synthetic")
    if a.cluster:
        pp.start_cluster()

    only = [w.strip() for w in a.only.split(",")] if a.only else None
    rows = []

    def step(name, fun):
        if only and not any(w in name for w in only):
            return None
        t0 = time.perf_counter()
        try:
            out = fun()
            dt = time.perf_counter() - t0
            rows.append((name, dt, ""))
            print(f"{name:<44s} {dt:8.2f} s", flush=True)
            return out
        except Exception as e:  # keep going: one failing step should not hide the others
            dt = time.perf_counter() - t0
            rows.append((name, dt, f"{type(e).__name__}: {e}"))
            print(f"{name:<44s}   FAILED  {type(e).__name__}: {e}", flush=True)
            return None

    files = sorted(glob.glob(a.files))
    print(f"pypisces {pp.__version__} | {len(files)} files | mesh {a.mesh}")
    chunks = None
    if a.chunks:
        chunks = {k: int(v) for k, v in (p.split("=") for p in a.chunks.split(","))}
    grid = step("read mesh (ORCAGrid)", lambda: pp.ORCAGrid.from_meshmask(a.mesh))
    if grid is None:
        sys.exit(1)
    print(f"grid: {dict(grid.ds.sizes)}")
    ds = step("open_nemo (lazy)", lambda: pp.open_nemo(files, grid=grid, chunks=chunks))
    if ds is None:
        sys.exit(1)
    if a.years:
        y0, y1 = (a.years.split("-") + [a.years])[:2]
        ds = ds.sel(time=slice(str(y0), str(y1)))
    tname, sname = pp.find_model_ts(ds)
    var = a.var or tname
    da = ds[var]
    print(f"variable {var}: {dict(da.sizes)}, {da.nbytes / 2**30:.2f} GiB in memory once loaded")

    mean = step("time mean (from files)", lambda: da.mean("time").load())
    step("climatology (from files)", lambda: pp.climatology(da).load())
    tm = step("load the whole variable", lambda: da.load())
    if tm is None:
        tm = da
    if mean is None:
        mean = tm.mean("time")
    step("horizontal_mean 4-D", lambda: pp.horizontal_mean(tm, grid).load())
    step("volume_mean 4-D", lambda: pp.volume_mean(tm, grid).load())
    if a.quantiles:                                     # weighted quantiles: slow, only on request
        step("horizontal_stat q10/q90 4-D", lambda: pp.horizontal_stat(tm, grid, ["q10", "q90"]).load())
    step("zonal_mean 4-D (1°)", lambda: pp.zonal_mean(tm, grid).load())
    rg = step("RegularRegridder 1° (build)", lambda: pp.RegularRegridder(grid, dlon=1, dlat=1))
    if rg is not None:
        step("regrid 4-D to 1°", lambda: rg(tm).load())
    step("section 30°W (time mean)", lambda: pp.section(mean, grid, [(-30, -60), (-30, 60)]).load())
    if a.meow:
        reg = step("MEOW ecoregion masks", lambda: pp.meow_masks(grid, level="ecoregion", path=a.meow))
        if reg is not None:
            step("MEOW stat mean 4-D", lambda: reg.stat(tm, grid, "mean"))
            step("MEOW volume_mean 0-100 m 4-D", lambda: reg.volume_mean(tm, grid, zmax=100))

    def _ts():
        T, S = pp.compute_once(ds[tname].mean("time"), ds[sname].mean("time"))
        return pp.to_teos10(T, S)
    ts = step("T-S: time means + TEOS-10", _ts)
    if ts is not None:
        def _plot_ts():
            fig, *_ = pp.plot_ts(ts, weights=grid.volume, kind="hist")
            fig.canvas.draw()
            plt.close(fig)
        step("T-S: plot_ts (volume histogram)", _plot_ts)

    surf = mean.isel(depth=0) if "depth" in mean.dims else mean
    for seam in ("fast", "exact"):
        def _map(seam=seam):
            fig, ax, _ = pp.plot_map(surf, seam=seam)
            fig.canvas.draw()
            plt.close(fig)
        step(f"plot_map global (seam={seam})", _map)

    def _polar():
        fig, ax, _ = pp.plot_map(surf, polar="north")
        fig.canvas.draw()
        plt.close(fig)
    step("plot_map polar north", _polar)

    total = sum(r[1] for r in rows)
    print(f"{'total':<44s} {total:8.2f} s")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "seconds", "error"])
            w.writerows([(n, f"{t:.3f}", e) for n, t, e in rows])
        print("timings written to", a.csv)
    if a.cluster:
        pp.stop_cluster()


if __name__ == "__main__":
    main()
