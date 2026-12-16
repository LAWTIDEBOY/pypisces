"""Monthly climatologies of NSIDC-0051 v2 sea-ice concentration maps.

Downloads the monthly maps if needed (from the pypisces data repository, no account;
--source earthdata for NASA Earthdata, needed for the daily maps), then writes one
netCDF file per hemisphere with, for every calendar month and every 25 km
cell: the mean and standard deviation of the monthly concentration (or any
statistic), the frequency of ice presence (concentration >= 15 %), and the
number of valid years. It also prints the climatological extent and area and,
with --plot, maps March and September.

    python examples/nsidc0051_climatology.py                       # 1991-2020, both hemispheres
    python examples/nsidc0051_climatology.py --period 1981 2010 --stats mean std median
    python examples/nsidc0051_climatology.py --frequency daily     # monthly means of the daily maps
    python examples/nsidc0051_climatology.py --hemispheres north --plot
    python examples/nsidc0051_climatology.py --synthetic --plot    # offline test with fake files

Inputs:  data/obs/nsidc0051/<hemisphere>/<frequency>/NSIDC0051_SEAICE_PS_*.nc
Outputs: data/derived/NSIDC0051_{N,S}25km_climatology_<first>-<last>[_<stats>].nc, reused by later
         runs (recomputed if the maps change; --overwrite to force); data/synthetic/... with --synthetic
         examples/figures/nsidc0051_climatology_<hemisphere>.png (with --plot)

Optional NASA Earthdata (--source earthdata): log in with ~/.netrc, or give EARTHDATA_USERNAME and
EARTHDATA_PASSWORD (free account: https://urs.earthdata.nasa.gov); some HPC networks block it.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pypisces as pp  # noqa: E402

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hemispheres", nargs="+", default=["north", "south"], choices=["north", "south"])
    p.add_argument("--period", nargs=2, type=int, default=[1991, 2020], metavar=("FIRST", "LAST"),
                   help="first and last year of the climatology (default: WMO normal 1991-2020)")
    p.add_argument("--frequency", default="monthly", choices=["monthly", "daily"],
                   help="input maps: monthly files, or daily files averaged to monthly means")
    p.add_argument("--stats", nargs="+", default=["mean", "std"],
                   help="statistics over the years: mean std median min max q10 q90 ...")
    p.add_argument("--threshold", type=float, default=0.15, help="ice presence / extent threshold (fraction)")
    p.add_argument("--pole-hole", default="ice", choices=["ice", "nan"],
                   help="Arctic pole hole: filled with ice (Sea Ice Index convention) or left missing")
    p.add_argument("--min-years", type=int, default=None, help="minimum valid years per cell (default: half)")
    p.add_argument("--no-download", action="store_true", help="use only the files already downloaded")
    p.add_argument("--source", default=None, choices=["repository", "earthdata"],
                   help="where to download from (default: the pypisces data repository for monthly maps, "
                        "NASA Earthdata for daily maps)")
    p.add_argument("--out", default=None, help="also copy the netCDF files to this folder")
    p.add_argument("--overwrite", action="store_true", help="recompute even if the climatology is cached")
    p.add_argument("--plot", action="store_true", help="map the March and September climatologies")
    p.add_argument("--offline", action="store_true",
                   help="maps without Natural Earth coastlines even if on disk (by default they are used when "
                        "downloaded, see pp.download_natural_earth)")
    p.add_argument("--synthetic", action="store_true",
                   help="offline test: build the climatology from synthetic NSIDC-0051-like files")
    a = p.parse_args(argv)

    first, last = a.period
    if a.offline:
        pp.plotting.MAP_DEFAULTS.update(coastlines=False)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    src_dir = None
    if a.synthetic:
        from pypisces.synthetic import make_nsidc0051_like
        src_dir = pp.synthetic_dir("nsidc0051")
        if not pp.nsidc0051_files(a.hemispheres[0], a.frequency, src_dir):
            print("writing synthetic NSIDC-0051-like files to", src_dir)
            try:   # real coastlines from the RECCAP2 sea mask (downloaded once)
                import xarray as xr
                seamask = xr.open_dataset(pp.download_reccap2()).seamask
            except Exception:
                seamask = None
            make_nsidc0051_like(src_dir, a.hemispheres, a.frequency, f"{first}-01-01", f"{last}-12-31",
                                seamask=seamask)
    elif not a.no_download:
        src = a.source or ("repository" if a.frequency == "monthly" else "earthdata")
        pp.download_nsidc0051(a.hemispheres, a.frequency, start=f"{first}-01-01", end=f"{last}-12-31", source=src)

    written = []
    for hemi in a.hemispheres:
        folder = None if src_dir is None else os.path.join(src_dir, hemi, a.frequency)
        print(f"\n== {hemi}: {a.frequency} maps {first}-{last}")
        letter = "N" if hemi == "north" else "S"
        files = pp.nsidc0051_files(hemi, a.frequency, folder, f"{first}-01-01", f"{last}-12-31")

        def compute():
            ds = pp.open_nsidc0051(files, hemisphere=hemi, frequency=a.frequency, pole_hole=a.pole_hole,
                                   monthly_means=(a.frequency == "daily"))
            print(f"   {ds.sizes['time']} months, sensors {', '.join(sorted(set(s for s in ds.sensor.values if s)))}")
            c = pp.nsidc0051_climatology(ds, period=(first, last), stats=a.stats, threshold=a.threshold,
                                         min_years=a.min_years)
            return c.assign_attrs(pole_hole=a.pole_hole, input_frequency=a.frequency,
                                  history=f"pypisces {pp.__version__}: examples/nsidc0051_climatology.py")

        name = f"NSIDC0051_{letter}25km_climatology_{first}-{last}" + ("_synthetic" if a.synthetic else "")
        params = dict(stats=a.stats, threshold=a.threshold, pole_hole=a.pole_hole, frequency=a.frequency,
                      min_years=a.min_years, n_files=len(files))
        clim = pp.derived.cached(name, compute, sources=files, params=params, overwrite=a.overwrite)
        path = pp.derived.derived_path(name)
        if a.out:
            import shutil
            shutil.copy(path, a.out)
        written.append(path)
        ds = clim                                                          # masks for the extent below

        # climatological extent and area of each month (from the mean concentration)
        mean = clim[["siconc_mean", "pole_hole"]].rename(siconc_mean="siconc", month="time").assign_attrs(
            pole_hole=a.pole_hole)
        ae = pp.nsidc0051_area_extent(mean, threshold=a.threshold)
        print("   month   extent  area  (10^6 km2, from the mean concentration)")
        for m in range(12):
            print(f"   {MONTHS[m]:>5}  {float(ae.extent[m]):7.2f} {float(ae.area[m]):6.2f}")

        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            proj = pp.nsidc0051.nsidc0051_projection(hemi)
            fig, axes = plt.subplots(1, 3, figsize=(17, 6), subplot_kw={"projection": proj})
            for ax, m in zip(axes[:2], (3, 9)):
                pp.plot_nsidc0051(clim["siconc_mean"].sel(month=m), hemi, ax=ax, edge=a.threshold,
                                  title=f"{MONTHS[m - 1]} mean concentration {first}-{last}")
            if "siconc_std" in clim:
                pp.plot_nsidc0051(clim["siconc_std"].sel(month=9 if hemi == "north" else 2), hemi, ax=axes[2],
                                  cmap="magma", vmax=0.4, edge=None,
                                  title=f"{'Sep' if hemi == 'north' else 'Feb'} interannual std")
            else:
                axes[2].set_visible(False)
            fig.suptitle(f"NSIDC-0051 v2 climatology, {hemi}ern hemisphere (red: {a.threshold:.0%} edge)")
            figdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
            os.makedirs(figdir, exist_ok=True)
            fpath = os.path.join(figdir, f"nsidc0051_climatology_{hemi}{'_synthetic' if a.synthetic else ''}.png")
            fig.savefig(fpath, dpi=110, bbox_inches="tight")
            plt.close(fig)
            print("   figure:", fpath)
    return written


if __name__ == "__main__":
    main()
