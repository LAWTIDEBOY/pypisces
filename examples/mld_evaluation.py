"""Evaluate the model mixed-layer depth (MLD) against observed climatologies.

Atlases (downloaded the first time into data/obs/mld):
  * de Boyer Montégut (2023), SEANOE doi:10.17882/91774: 0.03 kg/m3 from 10 m, 1°, monthly
  * Sallée et al. (2021), Zenodo doi:10.5281/zenodo.5776180: climatology 1970-2018

The model MLD is read from the grid_T files (``mldr10_3``, same criterion as
the atlases, or ``mldr10_1``/``mlotst``...), or computed from the model
temperature and salinity with the atlas criterion (``--from-ts``).

    python examples/mld_evaluation.py --mesh mesh_mask.nc --gridT "ORCA2_1m_*_grid_T.nc"
    python examples/mld_evaluation.py --mesh mesh_mask.nc --gridT "..." --period 2000 2014 --from-ts
    python examples/mld_evaluation.py --synthetic                  # offline test with synthetic files

Outputs (examples/figures/ unless --out):
  mld_maps_<atlas>.png      deepest (winter) and shallowest (summer) month: model, atlas, model − atlas
  mld_zonal.png             zonal means of winter and summer MLD
  mld_seasonal_cycle.png    seasonal cycle in regions
  mld_stats.csv             bias, RMSE, correlations per atlas and season
  mld_model_on_<atlas>.nc   model MLD climatology on each atlas grid
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xarray as xr  # noqa: E402
import pypisces as pp  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh", help="mesh_mask.nc")
    p.add_argument("--gridT", help="grid_T file(s) or glob pattern")
    p.add_argument("--variable", help="model MLD variable (default: detected, mldr10_3 preferred)")
    p.add_argument("--from-ts", action="store_true",
                   help="compute the model MLD from temperature and salinity with the atlas criterion")
    p.add_argument("--threshold", type=float, default=0.03, help="density threshold for --from-ts (kg/m3)")
    p.add_argument("--ref-depth", type=float, default=10.0, help="reference depth for --from-ts (m)")
    p.add_argument("--period", nargs=2, type=int, metavar=("FIRST", "LAST"), help="model years of the climatology")
    p.add_argument("--atlases", nargs="+", default=["deboyer_v2023", "sallee2021"],
                   choices=["deboyer_v2023", "deboyer_v2022", "sallee2021"])
    p.add_argument("--label", default="model")
    p.add_argument("--no-download", action="store_true", help="use only atlases already downloaded")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    p.add_argument("--synthetic", action="store_true", help="offline test with synthetic model and atlas files")
    p.add_argument("--no-check-certificate", action="store_true",
                   help="do not check TLS certificates when downloading (a failed download is "
                        "anyway retried once without the check)")
    a = p.parse_args(argv)
    if a.no_check_certificate:
        pp.observations.CHECK_CERTIFICATE = False
    os.makedirs(a.out, exist_ok=True)

    if a.synthetic:
        from pypisces import synthetic
        try:
            seamask = xr.open_dataset(pp.download_reccap2()).seamask
        except Exception:
            seamask = None
        f = synthetic.write_demo_files(pp.synthetic_dir(), seamask=seamask, nyears=2)
        a.mesh, a.gridT = f["mesh"], f["gridT"]
        loaders = {"deboyer_v2023": lambda: pp.open_mld_deboyer(f["mld_deboyer"]),
                   "sallee2021": lambda: pp.open_mld_sallee(f["mld_sallee"])}
        atlases = {n: loaders[n]() for n in a.atlases if n in loaders}
    else:
        if not (a.mesh and a.gridT):
            p.error("--mesh and --gridT are needed (or --synthetic)")
        if not a.no_download:
            versions = tuple(n.split("_")[1] for n in a.atlases if n.startswith("deboyer"))
            pp.download_observations(sources=pp.mld.mld_sources(deboyer=versions, sallee="sallee2021" in a.atlases))
        atlases = pp.open_mld_atlases(a.atlases)
    if not atlases:
        sys.exit("no MLD atlas available")

    grid = pp.ORCAGrid.from_meshmask(a.mesh)
    ds = pp.open_nemo(a.gridT, grid=grid)
    if a.period:
        ds = ds.sel(time=slice(str(a.period[0]), str(a.period[1])))
    if a.from_ts:
        tname = next(v for v in ("votemper", "thetao", "toce", "so_pot") if v in ds)
        sname = next(v for v in ("vosaline", "so", "soce") if v in ds)
        print(f"model MLD computed from {tname}/{sname}: sigma0 + {a.threshold} kg/m3 from {a.ref_depth:g} m")
        mld = pp.mixed_layer_depth(ds[tname], ds[sname], threshold=a.threshold, ref_depth=a.ref_depth,
                                   bottom=grid.bathymetry)
    else:
        name = a.variable or pp.find_model_mld(ds)
        print("model MLD variable:", name)
        mld = ds[name]

    on_atlas, stats = pp.compare_mld(mld, grid, atlases)
    table = stats.to_dataframe().round(3)
    table.to_csv(os.path.join(a.out, "mld_stats.csv"))
    cols = ["model_mean", "obs_mean", "bias", "rmse", "corr", "corr_log", "ratio_median"]
    print(table[cols].to_string())

    for name, at in atlases.items():
        fig, _ = pp.plot_mld_maps(on_atlas[name], at, label=a.label, atlas_label=name)
        fig.savefig(os.path.join(a.out, f"mld_maps_{name}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
        on_atlas[name].to_dataset(name="mld").to_netcdf(os.path.join(a.out, f"mld_model_on_{name}.nc"))
    fig, _ = pp.plot_mld_zonal(on_atlas, atlases, label=a.label)
    fig.savefig(os.path.join(a.out, "mld_zonal.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    fig, _ = pp.plot_mld_seasonal(on_atlas, atlases, label=a.label)
    fig.savefig(os.path.join(a.out, "mld_seasonal_cycle.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("figures and statistics in", a.out)
    return stats


if __name__ == "__main__":
    main()
