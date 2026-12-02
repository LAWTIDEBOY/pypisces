"""
End-to-end demonstration of pypisces.

Run with real files:
    python demo.py --mesh mesh_mask.nc --ptrc "ORCA2_1m_*_ptrc_T.nc"
The observations default to the files of pp.download_observations() in
data/obs/ (WOA23 1-degree climatologies), the region masks to data/masks/.
Without arguments it creates a synthetic ORCA2-like case in data/synthetic/.
Figures go to examples/figures/.
"""
import argparse
import os

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pypisces as pp  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mesh"); p.add_argument("--ptrc"); p.add_argument("--woa")
p.add_argument("--gridT", help="grid_T files (temperature/salinity) for T-S and Taylor diagrams")
p.add_argument("--woa_t"); p.add_argument("--woa_s"); p.add_argument("--woa_o")
p.add_argument("--woa_n_monthly", help="monthly WOA nitrate (12 files or concatenated) for the benchmark")
p.add_argument("--woa_o_monthly", help="monthly WOA oxygen for the benchmark")
p.add_argument("--var", default="NO3")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
p.add_argument("--reccap", help="RECCAP2 mask file (default: data/masks/, downloaded the first time)")
p.add_argument("--meow", help="MEOW/PPOW GeoJSON or shapefile (default: UNEP-WCMC layer in data/masks/, downloaded)")
p.add_argument("--meow_wwf", help="WWF/TNC MEOW shapefile (default: data/masks/meow/, downloaded the first time)")
p.add_argument("--wwf_arctic", help="Arctic WWF GeoJSON (default: data/masks/WWF_Arctic.geojson, in the repository)")
p.add_argument("--offline", action="store_true",
               help="never use Natural Earth (model land only), even if its shapefiles are on disk")
p.add_argument("--no-check-certificate", action="store_true",
               help="do not check TLS certificates when downloading (a failed download is "
                    "anyway retried once without the check)")
a = p.parse_args()
if a.no_check_certificate:
    pp.observations.CHECK_CERTIFICATE = False
SYN = pp.synthetic_dir()                                   # data/synthetic
# region masks: RECCAP2 and WWF/TNC MEOW downloaded into data/masks the first time (then reused)
try:
    a.reccap = a.reccap or pp.download_reccap2()
except Exception as err:   # no network
    print("RECCAP2 masks unavailable:", err)
try:
    a.meow_wwf = a.meow_wwf or pp.download_meow_wwf()
except Exception as err:
    print("WWF MEOW shapefile unavailable:", err)
if a.wwf_arctic is None and os.path.exists(pp.mask_path("wwf_arctic")):
    a.wwf_arctic = pp.mask_path("wwf_arctic")              # custom Arctic WWF mask, part of the repository
if a.mesh is None:
    from pypisces.synthetic import write_demo_files
    import xarray as xr
    sm = xr.open_dataset(a.reccap).seamask if a.reccap else None
    f = write_demo_files(SYN, seamask=sm)                # tripolar grid with real coastlines if RECCAP2 is there
    a.mesh, a.ptrc, a.woa = f["mesh"], f["ptrc"], f["woa_n"]
    a.gridT, a.woa_t, a.woa_s, a.woa_o = f["gridT"], f["woa_t"], f["woa_s"], f["woa_o"]
    a.woa_n_monthly, a.woa_o_monthly = f["woa_n_monthly"], f["woa_o_monthly"]
else:   # real model files: observations from data/obs (pp.download_observations), when downloaded
    def _obs(*names):
        paths = [pp.obs_path(n) for n in names]
        if all(os.path.exists(q) for q in paths):
            return paths[0] if len(paths) == 1 else paths
        print("not downloaded (pp.download_observations):", ", ".join(names[:2]), "..." if len(names) > 2 else "")
        return None
    a.woa = a.woa or _obs("woa23_n00_01")
    a.woa_t = a.woa_t or _obs("woa23_t00_01")
    a.woa_s = a.woa_s or _obs("woa23_s00_01")
    a.woa_o = a.woa_o or _obs("woa23_o00_01")
    a.woa_n_monthly = a.woa_n_monthly or _obs(*[f"woa23_n{m:02d}_01" for m in range(1, 13)])
    a.woa_o_monthly = a.woa_o_monthly or _obs(*[f"woa23_o{m:02d}_01" for m in range(1, 13)])
    if a.woa is None:
        raise SystemExit("WOA nitrate needed: run pp.download_observations() once, or pass --woa")
os.makedirs(a.out, exist_ok=True)
if a.offline:
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")


def save(fig, name):
    fig.savefig(os.path.join(a.out, name), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- loading
grid = pp.ORCAGrid.from_meshmask(a.mesh)
print(grid)
ds = pp.open_nemo(a.ptrc, grid=grid)
no3 = pp.to_obs_units(ds[a.var], a.var)          # mol/L -> umol/kg
no3.attrs["long_name"] = "Nitrate"
no3_clim = no3.mean("time").assign_attrs(no3.attrs)

# ------------------------------------------------------------------- maps
fig, ax, _ = pp.plot_map(no3.isel(time=0, depth=0), cmap="viridis", title="Surface NO3 (native ORCA grid), Jan")
save(fig, "01_map_native.png")
fig, ax, _ = pp.plot_map(pp.vertical_mean(no3_clim, grid, 0, 200), cmap="viridis",
                         title="NO3 mean 0-200 m", central_longitude=-160)
save(fig, "02_map_0-200m_pacific_centered.png")

# ------------------------------------------------------- section / transect
sec = pp.section(no3_clim, grid, [(-30, -70), (-30, 65)], npts=250)
fig, ax, _ = pp.plot_section(sec, x="lat", contours=[5, 10, 20, 30], title="NO3 section along 30°W")
save(fig, "03_section_30W.png")
sec2 = pp.section(no3_clim, grid, [(150, 0), (-100, 0)], npts=300)     # crosses the dateline
fig, ax, _ = pp.plot_section(sec2, depth_max=1000, title="Equatorial Pacific NO3, 150°E → 100°W")
save(fig, "04_section_eq_pacific.png")

# ---------------------------------------------------- zonal / meridional means
zm = pp.zonal_mean(no3_clim, grid, dlat=2)
fig, ax, _ = pp.plot_zonal_mean(zm, contours=[5, 15, 25, 35], title="Global zonal-mean NO3")
save(fig, "05_zonal_mean.png")
pac = grid.region_mask(lon_min=120, lon_max=-70, lat_min=-10, lat_max=10)
mm = pp.meridional_mean(no3_clim, grid, dlon=2, region=pac, lon0=0)
fig, ax, _ = pp.plot_meridional_mean(mm, depth_max=1500, title="NO3 averaged 10°S-10°N (Pacific), lon-depth")
save(fig, "06_meridional_mean.png")

# ------------------------------------------------------- profiles / hovmoller
prof_pt = pp.profile(no3_clim, grid, lon=-140, lat=0)
prof_gl = pp.profile(no3_clim, grid)
woa = pp.open_woa(a.woa, "n")
woa_pt = woa.sel(lon=-140, lat=0, method="nearest")
fig, ax = pp.plot_profile([prof_pt, prof_gl, woa_pt], labels=["model 140°W,0°N", "model global mean", "WOA 140°W,0°N"],
                          styles=[{}, {"ls": "--"}, {"marker": ".", "ls": "none"}], depth_max=2000)
save(fig, "07_profiles.png")

na = grid.region_mask(-50, -10, 45, 65)
hov = pp.hovmoller(no3, grid, region=na)
fig, ax, _ = pp.plot_hovmoller(hov, depth_max=500, cmap="viridis", title="North Atlantic (45-65°N) NO3 Hovmöller")
save(fig, "08_hovmoller_depth_time.png")
hov_lat = pp.lat_time_hovmoller(no3.isel(depth=0), grid, dlat=2)
fig, ax, _ = pp.plot_hovmoller(hov_lat, y="lat", title="Surface NO3, latitude-time")
save(fig, "09_hovmoller_lat_time.png")

ts = pp.volume_mean(no3, grid, zmin=0, zmax=100)
fig, ax = pp.plot_timeseries(ts, title="Global 0-100 m mean NO3")
save(fig, "10_timeseries.png")

# ---------------------------------------------- comparison with WOA
model_on_woa = pp.regrid_like(no3_clim, grid, woa)          # horizontal + vertical
stats = pp.compare(model_on_woa, woa)
print(stats.sel(depth=[0, 100, 500, 1000, 3000]).to_dataframe().round(3))
fig, axes = pp.plot_comparison(model_on_woa.sel(depth=0), woa.sel(depth=0),
                               titles=("Model (regridded 1°)", "WOA", "Model − WOA"), cbar_label="NO3 [µmol/kg]")
save(fig, "11_model_vs_woa_surface.png")
fig, axes = pp.plot_comparison(model_on_woa.mean("lon"), woa.mean("lon"), cbar_label="NO3 [µmol/kg]",
                               titles=("Model zonal mean", "WOA zonal mean", "Model − WOA"))
save(fig, "12_model_vs_woa_zonal.png")
fig, ax = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
pp.plot_profile(stats.bias, ax=ax[0], xlabel="bias [µmol/kg]", depth_max=5000)
pp.plot_profile(stats.corr, ax=ax[1], xlabel="correlation", depth_max=5000)
save(fig, "13_stats_profiles.png")

# ------------------------------------------------- T-S and Taylor diagrams
if a.gridT and a.woa_t and a.woa_s:
    T = pp.open_nemo(a.gridT, grid=grid)
    tvar = next(v for v in ("votemper", "thetao", "toce", "tos") if v in T)
    svar = next(v for v in ("vosaline", "so", "soce", "sos") if v in T)
    ts_mod = pp.to_teos10(T[tvar].mean("time"), T[svar].mean("time"))        # kinds from standard_name
    woa_t, woa_s = pp.open_woa(a.woa_t, "t"), pp.open_woa(a.woa_s, "s")
    ts_obs = pp.to_teos10(woa_t, woa_s)                                       # in-situ T, practical S
    print(ts_mod.attrs["conversion"], "|", ts_obs.attrs["conversion"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    pp.plot_ts([ts_mod, ts_obs], labels=["model", "WOA"], ax=axes[0], title=r"$\Theta$–$S_A$: model vs WOA")
    pp.plot_ts(ts_mod, weights=grid.volume, kind="hist", ax=axes[1], p_ref=2000, freezing_pressures=(0, 1000),
               cmap="magma_r", title=r"Model water-mass census (volume-weighted), $\sigma_2$")
    save(fig, "14a_ts_diagrams.png")

    # Taylor diagram: several "models" and variables vs WOA on the WOA grid
    rg = pp.RegularRegridder(grid, lon=woa.lon, lat=woa.lat)                 # weights computed once
    def on_obs(da, ref):
        return pp.interp_depth(rg(da), ref["depth"].values).where(ref.notnull())
    ct_obs, sa_obs = ts_obs.CT, ts_obs.SA
    models = {"Model A": {"NO3": on_obs(no3_clim, woa), "Θ": on_obs(ts_mod.CT, ct_obs), "S_A": on_obs(ts_mod.SA, sa_obs)}}
    # a second, perturbed model to illustrate the multi-model case
    models["Model B"] = {k: float(v.mean()) + 1.15 * (v - float(v.mean())) + 0.1 * float(v.std()) * np.sin(np.deg2rad(4 * v.lat))
                         for k, v in models["Model A"].items()}
    refs = {"NO3": woa, "Θ": ct_obs, "S_A": sa_obs}
    if a.woa_o:
        woa_o = pp.open_woa(a.woa_o, "o")
        o2 = pp.to_obs_units(ds["O2"].mean("time"), "O2")
        models["Model A"]["O2"] = on_obs(o2, woa_o)
        o2a = models["Model A"]["O2"]
        models["Model B"]["O2"] = float(o2a.mean()) + 0.9 * (o2a - float(o2a.mean())) + 5 * np.cos(np.deg2rad(3 * o2a.lon))
        refs["O2"] = woa_o
    fig, dia, tstats = pp.taylor_diagram(models, refs, weights="volume", title="Models vs WOA (volume-weighted)")
    save(fig, "14b_taylor_multimodel_multivariable.png")
    print(tstats[["std_n", "corr", "crmse_n", "bias"]].to_dataframe().round(3))

# every reduction takes stat= "mean", "integral", "sum", "std", "var", "rms",
# "min", "max", "median", "qNN", "count", "weight" (or a list -> Dataset)
hs = pp.horizontal_stat(no3_clim, grid, ["mean", "std", "q10", "q90"], region=pac)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), gridspec_kw={"width_ratios": [1, 1.6, 1.6, 1.6]})
pp.plot_profile(hs["mean"], ax=axes[0], envelopes=[(hs["q10"], hs["q90"])], depth_max=2000,
                title="Eq. Pacific mean, q10-q90")
zs = pp.zonal_stat(no3_clim, grid, ["std", "max"], dlat=2)
pp.plot_zonal_mean(zs["std"], ax=axes[1], cmap="magma", title="Zonal std of NO3")
vmax = pp.vertical_stat(no3_clim, grid, "integral", zmax=200) * 1e-3   # umol/kg*m -> mmol/kg*m ~ mol/m2
axes[2].remove()
axes[2] = fig.add_subplot(1, 4, 3, projection=pp.plotting.ccrs.Robinson())
pp.plot_map(vmax.assign_attrs(units="mmol kg-1 m"), ax=axes[2], title="0-200 m NO3 integral")
clim_sd = pp.climatology(no3.isel(depth=0), stat="std")
seasonal_range = pp.time_stat(pp.climatology(no3.isel(depth=0)), ["min", "max"], dim="month")
pp.plot_meridional_mean(pp.meridional_stat(no3_clim, grid, "median", dlon=5, region=pac, lon0=0),
                        ax=axes[3], depth_max=1000, title="Median NO3 10S-10N Pacific")
save(fig, "14_other_statistics.png")
ts = pp.volume_stat(no3, grid, ["mean", "std", "integral"], zmin=0, zmax=100)
print("0-100 m NO3: mean, std, integral(t=0) ->", [float(ts[v].isel(time=0)) for v in ts.data_vars])

# ------------------------------------------------------- regional analyses
reccap = a.reccap
if reccap:
    sub = pp.reccap2_subregions(reccap, grid)                 # 29 biomes on the ORCA grid
    fig, ax, _ = sub.plot(title="RECCAP2 biomes on the ORCA grid")
    save(fig, "15_reccap2_regions.png")
    sub_obs = pp.reccap2_subregions(reccap, woa)              # same biomes on the WOA grid
    regions = ["Pacific/PEQU-E", "Atlantic/NA SPSS", "Indian/Arabian Sea", "Southern/SO ICE"]
    q = ["median", "q10", "q90"]
    pm = sub.stat(no3_clim, grid, q, regions=regions)            # all regions in one pass
    po = sub_obs.stat(woa, None, q, regions=regions)
    fig, axes = plt.subplots(1, 4, figsize=(14, 5), sharey=True)
    for r, axr in zip(regions, axes):
        pp.plot_profile([pm["median"].sel(region=r), po["median"].sel(region=r)], labels=["model", "WOA"],
                        envelopes=[(pm["q10"].sel(region=r), pm["q90"].sel(region=r)),
                                   (po["q10"].sel(region=r), po["q90"].sel(region=r))],
                        ax=axr, depth_max=2000, title=r)
    save(fig, "16_reccap2_median_profiles_q10_q90_model_vs_woa.png")
    oo = pp.reccap2_masks(reccap, grid, variables=("open_ocean",))["open_ocean"]
    fig, ax = pp.plot_timeseries([oo.volume_mean(no3, grid, zmax=100).sel(region=r) for r in oo.regions],
                                 labels=oo.regions, title="0-100 m NO3 per RECCAP2 basin")
    save(fig, "17_reccap2_basin_timeseries.png")
    inv = oo.stat(ds.O2, grid, "integral", kind="volume") * 1e3 / 1e15      # mol/L*m3 -> Pmol
    print("O2 inventory per basin [Pmol], first month:", inv.isel(time=0).round(2).to_series().to_dict())
    print(pp.compare(model_on_woa, woa, region=sub_obs.mask("Pacific/PEQU-E")).sel(depth=[0, 200, 1000])
          .to_dataframe().round(3))
    # Taylor diagram with one point per RECCAP2 basin (same model, regional skill)
    oo_obs = pp.reccap2_masks(reccap, woa, variables=("open_ocean",))["open_ocean"]
    per_basin = {r: model_on_woa.where(oo_obs.mask(r)) for r in oo_obs.regions}
    fig, dia, _ = pp.taylor_diagram(per_basin, woa, weights="volume", title="NO3 skill per RECCAP2 basin")
    save(fig, "17b_taylor_per_basin.png")
    if a.gridT:
        atl, pac = oo.mask("Atlantic"), oo.mask("Pacific")
        fig, ax = pp.plot_ts([ts_mod.where(atl), ts_mod.where(pac)], labels=["Atlantic", "Pacific"],
                             weights=[grid.volume, grid.volume], title=r"$\Theta$–$S_A$ by RECCAP2 basin (volume-weighted sampling)")
        save(fig, "17c_ts_by_basin.png")

try:
    meow = a.meow or pp.download_meow_ppow()
except Exception as err:
    meow = None
    print("MEOW/PPOW polygons unavailable:", err)
if meow:
    ppow = pp.meow_ppow_masks(meow, grid, level="province", kind="PPOW")
if meow and ppow.regions:                                       # (a WWF MEOW-only file has no PPOW provinces)
    ppow.to_netcdf(os.path.join(SYN, "ppow_provinces_on_orca.nc"))      # reuse later: RegionMask.from_netcdf
    fig, ax, _ = ppow.plot(title="PPOW pelagic provinces on the ORCA grid")
    save(fig, "18_ppow_provinces.png")
    biomes = pp.meow_ppow_masks(meow, grid, level="biome", kind="PPOW")
    bs = biomes.stat(no3_clim, grid, ["mean", "std"])
    fig, ax = pp.plot_profile([bs["mean"].sel(region=r) for r in biomes.regions], labels=biomes.regions,
                              envelopes=[(bs["mean"].sel(region=r) - bs["std"].sel(region=r),
                                          bs["mean"].sel(region=r) + bs["std"].sel(region=r))
                                         for r in biomes.regions], depth_max=1000, figsize=(6, 6))
    save(fig, "19_ppow_biome_profiles_mean_std.png")

# ------------------------------------------- polar maps, MEOW Arctic realm
fig, ax, _ = pp.plot_map(no3_clim.isel(depth=0), polar="north", lat_limit=50, title="Surface NO3 north of 50°N")
save(fig, "20_polar_map.png")
if a.meow_wwf or meow:
    arctic = pp.meow_ppow_masks(a.meow_wwf or meow, grid, level="ecoregion", realm="Arctic", kind="MEOW")
    if arctic.regions:
        fig, ax, _ = arctic.plot(polar="north", lat_limit=45, figsize=(12, 9), title="MEOW Arctic realm on the ORCA grid")
        save(fig, "21_meow_arctic_realm.png")

if a.wwf_arctic:
    wwf = pp.wwf_arctic_masks(a.wwf_arctic, grid)
    fig, ax, _ = wwf.plot(polar="north", lat_limit=48, figsize=(13, 9.5),
                          title="WWF Arctic marine ecoregions on the ORCA grid")
    save(fig, "21b_wwf_arctic_ecoregions.png")

# --------------------------------------------- multi-model benchmark heat map
monthly = {v: getattr(a, f"woa_{v}_monthly", None) for v in "no"}
if monthly["n"] and monthly["o"]:
    LEV = [0, 50, 100, 200, 500, 1000]
    obs_m = {"NO3": pp.open_woa(monthly["n"], "n").sel(depth=LEV), "O2": pp.open_woa(monthly["o"], "o").sel(depth=LEV)}
    rgm = pp.RegularRegridder(grid, lon=obs_m["NO3"].lon, lat=obs_m["NO3"].lat)
    on_m = lambda da, ref: pp.interp_depth(rgm(pp.climatology(da)), ref.depth.values).where(ref.notnull())
    Am = {"NO3": on_m(no3, obs_m["NO3"]), "O2": on_m(pp.to_obs_units(ds["O2"], "O2"), obs_m["O2"])}
    rng = np.random.default_rng(0)
    models = {"Model A": Am,
              "Model B (phase)": {k: v.roll(month=2) for k, v in Am.items()},
              "Model C (bias+noise)": {k: v + 0.3 * float(v.std()) * (1 + rng.standard_normal(v.shape)) for k, v in Am.items()},
              "Model D (zonal)": {k: v.mean("lon").broadcast_like(v).where(v.notnull()) for k, v in Am.items()}}
    score = pp.benchmark(models, obs_m, modes=("space", "time", "time_local", "spacetime"), weights="volume")
    fig, ax = pp.plot_benchmark(score, title="Multi-model benchmark (synthetic models) vs monthly climatology")
    save(fig, "22_benchmark_heatmap.png")

# ------------------------------------------------ currents (U/V points) vs altimetry
if "f" in globals() and "gridU" in f:
    U, V, E = (pp.open_nemo(f[k], grid=grid) for k in ("gridU", "gridV", "ssh"))
    geo = pp.geostrophic_from_ssh(E["sossheig"], grid)
    alt = pp.open_altimetry(f["altimetry"], monthly=True)
    geo_o = pp.regrid_vectors(geo, grid, alt)
    print(pp.vector_stats(geo_o, alt).to_pandas().round(3).to_dict())
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    pp.plot_currents(geo.mean("time"), ax=axes[0], key=0.1, title="Model geostrophic current (from SSH)")
    pp.plot_currents(alt.mean("time"), ax=axes[1], key=0.1, title="Altimetry geostrophic current")
    pp.plot_currents(geo.mean("time"), ax=axes[2], polar="north", lat_limit=60, n_arrows=35, vmax=0.04, key=0.02,
                     title="Model geostrophic current, Arctic")
    save(fig, "23_currents_vs_altimetry.png")

# -------------------------------------------------------- sea ice vs NSIDC
if "f" in globals():
    from pypisces import synthetic as _syn
    import xarray as _xr
    _syn.make_icemod(_xr.open_dataset(f["mesh"]), nyears=10, start="1995-01-01").to_netcdf(os.path.join(SYN, "icemod.nc"))
    _syn.make_nsidc_like(os.path.join(SYN, "nsidc"))       # fake NSIDC files, kept apart from data/obs
    ice = pp.open_nemo(os.path.join(SYN, "icemod.nc"), grid=grid)
    si = pp.sea_ice_area_extent(ice.siconc, grid)
    nsidc = pp.load_nsidc(os.path.join(SYN, "nsidc"))
    print(pp.compare_sea_ice(si, nsidc, "extent").to_dataframe().round(2).T)
    fig, axes = pp.plot_sea_ice({"model": si}, nsidc)
    save(fig, "24_sea_ice_vs_nsidc.png")
