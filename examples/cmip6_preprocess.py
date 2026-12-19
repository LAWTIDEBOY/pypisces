"""Compute once the CMIP6 climatologies and global budgets used by the
assessment notebook 5_cmip6_benchmark.ipynb (cached in <data>/derived).

Run it on a machine that sees the CMIP6 archive (e.g. the IPSL servers), in a
batch job for the 11 default models (a few GB read per model and variable):

    python examples/cmip6_preprocess.py --root /bdd/CMIP6
    python examples/cmip6_preprocess.py --models CNRM-ESM2-1 IPSL-CM6A-LR --variables no3 o2 --years 1995 2014
    python examples/cmip6_preprocess.py --synthetic            # fake archive, no data needed

The observation grids are those of the downloaded observations (WOA23,
CbPM, de Boyer Montégut, Takahashi et al. 2009): the cache names include the
grid, so the notebook finds the same files. A table of what was computed (or
why not) is written to --csv.
"""
import argparse
import os
import time

import pandas as pd
import pypisces as pp


def observations(obs_files):
    t_an, s_an = pp.open_woa(obs_files["woa_t"], "t"), pp.open_woa(obs_files["woa_s"], "s")
    obs = {"thetao": (pp.potential_temperature(t_an, s_an), "mean"), "so": (s_an, "mean")}
    for v, w in (("no3", "n"), ("po4", "p"), ("si", "i"), ("o2", "o")):
        if os.path.exists(obs_files.get(f"woa_{w}", "")):
            obs[v] = (pp.to_model_units(pp.open_woa(obs_files[f"woa_{w}"], w), temp=t_an, sal=s_an), "mean")
    if os.path.exists(obs_files["npp_cbpm"]):
        obs["intpp"] = (pp.open_npp_satellite("cbpm", obs_files["npp_cbpm"]), "month")
    if os.path.exists(obs_files["mld_deboyer"]):
        obs["mlotst"] = (pp.open_mld_deboyer(obs_files["mld_deboyer"]).mld, "month")
    if os.path.exists(obs_files["takahashi2009"]):
        obs["fgco2"] = (pp.open_takahashi2009(obs_files["takahashi2009"]).fgco2, "mean")
    return obs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="CMIP6 archive root (default: pp.cmip6_root())")
    ap.add_argument("--models", nargs="+", default=None, help="default: pp.CMIP6_MODELS")
    ap.add_argument("--variables", nargs="+", default=None, help="default: every variable with observations")
    ap.add_argument("--years", nargs=2, type=int, default=pp.CMIP6_PERIOD)
    ap.add_argument("--experiment", default="historical")
    ap.add_argument("--no-global", action="store_true", help="skip the global budgets")
    ap.add_argument("--cluster", action="store_true", help="start a dask cluster sized from the batch job")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="fake archive and observations (test)")
    ap.add_argument("--csv", default="cmip6_preprocess.csv")
    a = ap.parse_args()
    models = a.models
    obs_files = pp.obs_files()
    if a.synthetic:
        import xarray as xr
        from pypisces import synthetic
        model_files, obs_files = synthetic.tutorial_files(
            seamask=xr.open_dataset(pp.download_masks()["reccap2"]).seamask)
        pp.set_cmip6_root(synthetic.make_cmip6_like(os.path.join(pp.data_dir("synthetic"), "cmip6"),
                                                    model_files["mesh"]))
        models, a.years = models or ["FAKE-ORCA", "FAKE-REG"], (2000, 2001)
    elif a.root:
        pp.set_cmip6_root(a.root)
    pp.cmip6_root(required=True)
    models = models or list(pp.CMIP6_MODELS)
    if a.cluster:
        pp.start_cluster()
    obs = observations(obs_files)
    variables = a.variables or list(obs)
    rows = []
    for m in models:
        for v in variables:
            t0 = time.time()
            try:
                ref, kind = obs[v]
                pp.cmip6_climatology(v, m, ref, experiment=a.experiment, years=tuple(a.years), kind=kind,
                                     overwrite=a.overwrite, verbose=False)
                status = "ok"
            except Exception as err:                                  # noqa: BLE001
                status = f"{type(err).__name__}: {err}"
            rows.append({"model": m, "variable": v, "status": status, "seconds": round(time.time() - t0, 1)})
            print(f"{m:15s} {v:8s} {status[:90]} ({rows[-1]['seconds']} s)", flush=True)
        if not a.no_global:
            g = pp.cmip6_global(m, experiment=a.experiment, years=tuple(a.years), overwrite=a.overwrite, verbose=False)
            rows.append({"model": m, "variable": "global budgets",
                         "status": ", ".join(f"{k}={v:.3g}" for k, v in g.items()), "seconds": None})
            print(f"{m:15s} global   {rows[-1]['status']}", flush=True)
    pd.DataFrame(rows).to_csv(a.csv, index=False)
    print("written:", a.csv)


if __name__ == "__main__":
    main()
