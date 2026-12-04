"""Match-ups between scattered observations and a model field, with a scatter plot and statistics.

The observations are a table (CSV, Parquet, Excel, or a netCDF file with one
dimension) with longitude, latitude, depth (m), time and the observed value.
The model field is read from NEMO output files on the ORCA grid (or from a
regular-grid file with --regular).

    python examples/matchup_analysis.py --mesh mesh_mask.nc --model "ORCA2_1m_*_ptrc_T.nc" --variable NO3 \\
        --obs bottles.csv --value nitrate --to-model-units --temp temperature --sal salinity --log
    python examples/matchup_analysis.py ... --lon LONGITUDE --lat LATITUDE --depth PRES --time DATE --aggregate
    python examples/matchup_analysis.py --glodap data/obs/glodap/GLODAPv3_Merged_Master_File.nc --value nitrate ...
    python examples/matchup_analysis.py --synthetic --log                  # offline test

Outputs (examples/figures/ unless --out): matchup_<variable>.png (linear and/or log10),
matchup_<variable>.csv (every pair with distance, model cell and reason for rejections),
matchup_<variable>_stats.csv (N, Pearson r and p, Spearman rho and p, bias, RMSE, regressions...).
"""
import argparse
import os
import sys
import time as _time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
import pypisces as pp  # noqa: E402


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path)
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext in (".xls", ".xlsx"):
        return pd.read_excel(path)
    if ext in (".nc", ".nc4"):
        return xr.open_dataset(path).to_dataframe().reset_index()
    raise SystemExit(f"unknown table format: {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh", help="mesh_mask.nc (ORCA grid)")
    p.add_argument("--model", help="model file(s) or glob pattern")
    p.add_argument("--variable", help="model variable")
    p.add_argument("--regular", action="store_true", help="the model is on a regular lon/lat grid (no mesh)")
    p.add_argument("--climatology", action="store_true", help="use the model monthly climatology (any year)")
    p.add_argument("--obs", help="observation table (csv, parquet, xlsx, nc)")
    p.add_argument("--glodap", help="GLODAP merged product (netCDF) instead of --obs")
    p.add_argument("--value", default="value", help="column of the observed value")
    p.add_argument("--lon", default="lon"); p.add_argument("--lat", default="lat")
    p.add_argument("--depth", default="depth", help="depth column (m); 'none' for surface fields")
    p.add_argument("--time", default="time", help="time column; 'none' if the model has no time")
    p.add_argument("--to-model-units", action="store_true",
                   help="convert the observations (--obs-units, default umol/kg) to the model units (its 'units' "
                        "attribute, else mmol/m3), with the density from --temp/--sal columns, else 1025 kg/m3")
    p.add_argument("--obs-units", default="umol/kg", help="units of the observed values (default umol/kg)")
    p.add_argument("--temp", help="in-situ temperature column of the observations (density of --to-model-units)")
    p.add_argument("--sal", help="practical salinity column of the observations (density of --to-model-units)")
    p.add_argument("--to-obs-units", action="store_true",
                   help="instead, convert the model (mmol/m3, mol/L...) to umol/kg (density from --gridT, else 1025)")
    p.add_argument("--gridT", help="grid_T files for the density of --to-obs-units")
    p.add_argument("--scale", type=float, default=1.0, help="multiply the model by this factor")
    p.add_argument("--max-dist-km", type=float, help="reject points farther from a model ocean cell")
    p.add_argument("--time-tolerance", help="max gap to the nearest model time step, e.g. 16D")
    p.add_argument("--vertical", default="linear", choices=["linear", "nearest"])
    p.add_argument("--aggregate", action="store_true", help="average observations in the same model cell/level/time")
    p.add_argument("--zmin", type=float); p.add_argument("--zmax", type=float)
    p.add_argument("--log", action="store_true", help="log10-log10 plot and statistics")
    p.add_argument("--both", action="store_true", help="linear and log10 panels")
    p.add_argument("--color-by", default="depth", help="column used to colour the points ('none')")
    p.add_argument("--units", help="units label")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    p.add_argument("--synthetic", action="store_true", help="offline test with synthetic model and observations")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    if a.synthetic:
        from pypisces import synthetic
        f = synthetic.write_demo_files(pp.synthetic_dir(), nyears=2)
        a.mesh, a.model, a.variable = f["mesh"], f["ptrc"], a.variable or "NO3"
        grid = pp.ORCAGrid.from_meshmask(a.mesh)
        m = pp.open_nemo(a.model, grid=grid)[a.variable]                     # model units (mmol/m3)
        rng = np.random.default_rng(0)
        n = 20000
        wet = np.argwhere(grid.mask2d.values)[rng.integers(0, int(grid.mask2d.sum()), n)]
        table = pd.DataFrame({"lon": grid.lon.values[wet[:, 0], wet[:, 1]] + rng.uniform(-0.5, 0.5, n),
                              "lat": grid.lat.values[wet[:, 0], wet[:, 1]] + rng.uniform(-0.5, 0.5, n),
                              "depth": rng.uniform(0, 2000, n), "time": m.time.values[rng.integers(0, m.sizes["time"], n)]})
        truth = pp.matchup(m, grid, "lon", "lat", "depth", "time", data=table)
        table["value"] = truth.model * np.exp(0.25 * rng.standard_normal(n)) + 0.5 * rng.standard_normal(n)
        a.value = "value"
    else:
        if not (a.model and a.variable and (a.obs or a.glodap)):
            p.error("--model, --variable and --obs (or --glodap) are needed (or --synthetic)")
        if a.glodap:
            gl = pp.open_glodap(a.glodap)
            table = pd.DataFrame({"lon": gl.lon.values, "lat": gl.lat.values, "depth": gl.depth.values,
                                  "time": gl.time.values, a.value: gl[a.value].values})
            for col, attr in (("temperature", "temp"), ("salinity", "sal")):   # bottle T/S for the density
                if col in gl:
                    table[col] = gl[col].values
                    setattr(a, attr, getattr(a, attr) or col)
            a.lon, a.lat, a.depth, a.time = "lon", "lat", "depth", "time"
        else:
            table = read_table(a.obs)
        grid = None if a.regular else pp.ORCAGrid.from_meshmask(a.mesh)
        ds = pp.open_nemo(a.model, grid=grid) if grid is not None else xr.open_dataset(a.model)
        m = ds[a.variable]
        if a.to_obs_units:
            if a.gridT and grid is not None:
                T = pp.open_nemo(a.gridT, grid=grid)
                m = pp.to_obs_units(m, temp=T[[v for v in ("votemper", "thetao", "toce") if v in T][0]],
                                    sal=T[[v for v in ("vosaline", "so", "soce") if v in T][0]])
            else:
                m = pp.to_obs_units(m)
        if a.to_model_units:                     # observations -> model units, density of each sample
            co = {"lon": ("n", table[a.lon].values), "lat": ("n", table[a.lat].values)}
            if str(a.depth).lower() != "none":
                co["depth"] = ("n", table[a.depth].values)
            obs = xr.DataArray(table[a.value].values.astype(float), dims="n", coords=co)
            kw = {}
            if a.temp and a.sal and str(a.depth).lower() != "none":
                kw = dict(temp=xr.DataArray(table[a.temp].values.astype(float), dims="n", coords=co,
                                            attrs={"standard_name": "sea_water_temperature"}),
                          sal=xr.DataArray(table[a.sal].values.astype(float), dims="n", coords=co))
            conv = pp.to_model_units(obs, units=m.attrs.get("units"), obs_units=a.obs_units, **kw)
            table[a.value] = conv.values
            print(conv.attrs["unit_conversion"])
    if a.scale != 1.0:
        m = (m * a.scale).assign_attrs(m.attrs)
    if a.climatology and "time" in m.dims:
        m = m.groupby("time.month").mean("time").assign_attrs(m.attrs)
    if a.zmin is not None:
        table = table[table[a.depth] >= a.zmin]
    if a.zmax is not None:
        table = table[table[a.depth] <= a.zmax]
    depth = None if str(a.depth).lower() == "none" else a.depth
    time = None if str(a.time).lower() == "none" or ("time" not in m.dims and "month" not in m.dims) else a.time
    table = table.dropna(subset=[c for c in (a.lon, a.lat, depth, time, a.value) if c])

    t0 = _time.time()
    mu = pp.matchup(m, grid, a.lon, a.lat, depth, time, obs=a.value, data=table, max_dist_km=a.max_dist_km,
                    time_tolerance=a.time_tolerance, vertical=a.vertical, aggregate="cell" if a.aggregate else None)
    print(f"{len(table)} observations -> {int((mu.reason == '').sum())} match-ups in {_time.time() - t0:.2f} s; "
          f"rejected: {mu.loc[mu.reason != '', 'reason'].value_counts().to_dict()}")

    name = a.variable
    mu.to_csv(os.path.join(a.out, f"matchup_{name}.csv"), index=False)
    modes = [False, True] if a.both else [a.log]
    rows = {("log10" if lg else "linear"): pp.matchup_stats(mu, log=lg) for lg in modes}
    pd.DataFrame(rows).T.to_csv(os.path.join(a.out, f"matchup_{name}_stats.csv"))
    fig, axes = plt.subplots(1, len(modes), figsize=(6.6 * len(modes), 6), squeeze=False)
    color = None if str(a.color_by).lower() == "none" else a.color_by
    for ax, lg in zip(axes[0], modes):
        pp.plot_matchup(mu, log=lg, ax=ax, color_by=color, units=a.units or m.attrs.get("units", ""),
                        title=f"{name}: {'log10-log10' if lg else 'linear'}",
                        label_obs=f"observed {name}", label_model=f"model {name}")
    path = os.path.join(a.out, f"matchup_{name}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    for k, st in rows.items():
        print(f"{k:>6}: N={st['n']}  r={st['pearson_r']:.3f} (p={st['pearson_p']:.2g})  "
              f"rho={st['spearman_rho']:.3f}  bias={st['bias']:+.3g}  RMSE={st['rmse']:.3g}")
    print("figure:", path)
    return mu


if __name__ == "__main__":
    main()
