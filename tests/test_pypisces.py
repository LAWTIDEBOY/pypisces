import os
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import pandas as pd
import xarray as xr

import pypisces as pp
from pypisces import synthetic


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return synthetic.write_demo_files(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="module")
def grid(files):
    return pp.ORCAGrid.from_meshmask(files["mesh"])


@pytest.fixture(scope="module")
def ds(files, grid):
    return pp.open_nemo(files["ptrc"], grid=grid)


def test_grid_halo_and_dims(grid, ds):
    assert grid.ds.sizes["x"] == 180                      # 182 - 2 halo columns
    assert set(ds.NO3.dims) == {"time", "depth", "y", "x"}
    assert "lon" in ds.coords and ds.lon.ndim == 2
    assert np.isnan(ds.NO3.isel(time=0, depth=0).where(~grid.mask2d)).all()  # land masked


def test_horizontal_mean_constant(grid):
    one = xr.ones_like(grid.mask, dtype=float).assign_coords(lon=grid.lon, lat=grid.lat)
    hm = pp.horizontal_mean(one, grid)
    assert np.allclose(hm.dropna("depth"), 1.0)
    assert np.isclose(float(pp.volume_mean(one, grid, zmin=10, zmax=250)), 1.0)


def test_layer_thickness_partial(grid):
    th = pp.layer_thickness(grid, 0, 100).where(grid.mask2d).sum("depth")
    assert np.allclose(th.values[grid.mask2d.values], 100.0)


def test_zonal_mean_of_latitude(grid):
    lat3 = (grid.lat * xr.ones_like(grid.mask, dtype=float)).where(grid.mask)
    zm = pp.zonal_mean(lat3.isel(depth=0), grid, dlat=5)
    ok = zm.notnull()
    assert np.all(np.abs(zm.values[ok] - zm.lat.values[ok]) < 2.6)


def test_nearest_and_section(grid, ds):
    j, i, d = grid.nearest(-140, 0)
    assert d < 200
    sec = pp.section(ds.NO3.isel(time=0), grid, [(150, 0), (-100, 0)], npts=100)
    assert sec.dims == ("depth", "distance")
    assert 12000 < float(sec.distance[-1]) < 12400        # 110 deg of great circle
    assert np.isnan(sec.isel(depth=0)[-1])                 # ends on the American continent


def test_regrid_recovers_analytic(grid, ds):
    m = pp.to_obs_units(ds.NO3.isel(time=slice(0, 12)).mean("time"), "NO3")
    r = pp.regrid_to_regular(m.isel(depth=slice(0, 3)), grid, dlon=2, dlat=2)
    assert r.dims == ("depth", "lat", "lon") and r.sizes["lon"] == 180
    LON, LAT = np.meshgrid(r.lon, r.lat)
    ref = np.mean([synthetic.analytic_no3(LON, LAT, float(r.depth[0]), mm + 0.5) for mm in range(1, 13)], 0) / 1.025
    err = np.abs(r.isel(depth=0).values - ref)
    assert np.nanmedian(err) < 0.5


def test_compare_with_woa(files, grid, ds):
    woa = pp.open_woa(files["woa_n"], "n")
    assert woa.dims == ("depth", "lat", "lon")
    m = pp.regrid_like(pp.to_obs_units(ds.NO3.mean("time"), "NO3"), grid, woa)
    st = pp.compare(m, woa)
    assert np.isclose(float(st.bias.sel(depth=1000)), -2.0, atol=0.3)   # synthetic WOA has +2 bias
    assert float(st.corr.sel(depth=1000)) > 0.9


def test_interp_depth_surface():
    da = xr.DataArray([1.0, 2.0, 3.0], dims="depth", coords={"depth": [5.0, 15.0, 25.0]})
    out = pp.interp_depth(da, [0, 10, 30])
    assert out.values[0] == 1.0 and out.values[1] == 1.5 and np.isnan(out.values[2])


def test_noleap_calendar_and_dask(files, grid, tmp_path):
    raw = xr.open_dataset(files["ptrc"]).isel(time_counter=slice(0, 6))
    raw = raw.drop_vars("time_centered")
    raw["time_counter"] = xr.date_range("2000-01-16", periods=6, freq="MS", calendar="noleap", use_cftime=True)
    p1, p2 = tmp_path / "a.nc", tmp_path / "b.nc"
    raw.isel(time_counter=slice(0, 3)).to_netcdf(p1)
    raw.isel(time_counter=slice(3, 6)).to_netcdf(p2)
    ds = pp.open_nemo([p1, p2], grid=grid, chunks={"time_counter": 3})
    assert ds.sizes["time"] == 6
    hov = pp.hovmoller(ds.NO3, grid, region=grid.region_mask(-50, -10, 45, 65)).compute()
    fig, ax, _ = pp.plot_hovmoller(hov, depth_max=500)
    zm = pp.zonal_mean(ds.NO3.isel(depth=0), grid).compute()
    assert zm.dims == ("time", "lat")



def test_open_nemo_multifile_lazy(files, grid, ds, tmp_path, monkeypatch):
    import dask
    import pypisces.io as pio
    raw = xr.open_dataset(files["ptrc"])
    paths = []
    for i in range(0, raw.sizes["time_counter"], 3):
        p = tmp_path / f"f{i:02d}_ptrc_T.nc"
        raw.isel(time_counter=slice(i, i + 3)).to_netcdf(p)
        paths.append(p)
    m = pp.open_nemo(str(tmp_path / "f*_ptrc_T.nc"), grid=grid)          # default: lazy, auto chunks
    assert dask.is_dask_collection(m.NO3)
    assert (m.time.values == ds.time.values).all()
    np.testing.assert_allclose(pp.volume_mean(m.NO3, grid).compute(), pp.volume_mean(ds.NO3, grid))
    o = pp.open_nemo(paths, grid=grid, chunks={"time": 1, "depth": 10}, variables=["O2"])
    assert list(o.data_vars) == ["O2"] and o.O2.data.chunks[1][0] == 10 and o.O2.data.chunks[0][0] == 1
    np.testing.assert_allclose(o.O2.values, ds.O2.values)
    with pytest.raises(KeyError):
        pp.open_nemo(paths, variables=["nope"])
    one = pp.open_nemo(files["ptrc"], grid=grid, variables=["NO3"])
    assert not dask.is_dask_collection(one.NO3)                            # small in memory: eager
    assert dask.is_dask_collection(ds.NO3) == (ds.nbytes > pio.LAZY_THRESHOLD)   # uncompressed size decides
    monkeypatch.setattr(pio, "LAZY_THRESHOLD", 1)
    assert dask.is_dask_collection(pp.open_nemo(files["ptrc"], grid=grid).NO3)   # large single file: lazy

def test_plots_run(grid, ds):
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    clim = ds.NO3.mean("time")
    pp.plot_map(clim.isel(depth=0), levels=np.linspace(0, 30e-6, 11))
    pp.plot_zonal_mean(pp.zonal_mean(clim, grid), kind="contourf")
    pp.plot_meridional_mean(pp.meridional_mean(clim, grid, region=grid.region_mask(lat_min=-5, lat_max=5)))
    pp.plot_section(pp.meridional_section(clim, grid, lon=-150), x="lat")
    pp.plot_profile([pp.profile(clim, grid, lon=0, lat=-50)])
    pp.plot_timeseries(pp.volume_mean(ds.O2, grid))


# ------------------------------------------------------------------ regions
import json
import os

@pytest.fixture(autouse=True)
def _isolated_config(tmp_path_factory, monkeypatch):
    """Never read or write the user's real pypisces configuration in tests."""
    monkeypatch.setenv("PYPISCES_CONFIG", str(tmp_path_factory.mktemp("cfg") / "config.json"))
    monkeypatch.delenv("PYPISCES_DATA_DIR", raising=False)


# RECCAP2 file: $RECCAP2_MASK, else data/masks/ (downloaded once; the tests are skipped without network)
def _reccap_path():
    if os.environ.get("RECCAP2_MASK"):
        return os.environ["RECCAP2_MASK"]
    try:
        return pp.download_reccap2()
    except Exception:
        return pp.mask_path("reccap2", create=False)


RECCAP = _reccap_path()


from pypisces.synthetic import make_fake_meow_ppow as _fake_meow_ppow


@pytest.mark.skipif(not os.path.exists(RECCAP), reason="RECCAP2 file not available")
def test_reccap2_roundtrip_on_own_grid():
    src = xr.open_dataset(RECCAP)
    # target = same 1deg grid but with -180..180 longitudes and an all-ocean mask
    tgt = xr.DataArray(np.ones((180, 360)), dims=("lat", "lon"),
                       coords={"lat": src.lat.values, "lon": pp.wrap_lon(src.lon.values)}).sortby("lon")
    m = pp.reccap2_masks(RECCAP, tgt, variables=("pacific",), fill_coast=False)["pacific"]
    ref = src.pacific.assign_coords(lon=pp.wrap_lon(src.lon.values)).sortby("lon")
    assert (m.codes.values == ref.values).all()
    assert m.names[5] == "PEQU-E"


@pytest.mark.skipif(not os.path.exists(RECCAP), reason="RECCAP2 file not available")
def test_reccap2_on_orca(grid, ds):
    sub = pp.reccap2_subregions(RECCAP, grid)
    assert len(sub.regions) == 29 and "Southern/SO ICE" in sub.regions
    assert not (sub.codes.values > 0)[~grid.mask2d.values].any()          # never on land
    prof = sub.mean(ds.NO3.mean("time"), grid, regions=["Pacific/PEQU-E", "Southern/SO ICE"])
    assert prof.dims == ("region", "depth")
    # equatorial surface NO3 lower than in the Southern Ocean
    assert float(prof.isel(depth=0)[0]) < float(prof.isel(depth=0)[1])
    one = xr.ones_like(grid.mask, dtype=float).assign_coords(lon=grid.lon, lat=grid.lat)
    vm = sub.volume_mean(one, grid, zmax=500).values
    assert np.allclose(vm[np.isfinite(vm)], 1.0)            # empty regions (fake continents) -> NaN
    oo = pp.reccap2_masks(RECCAP, grid, variables=("open_ocean",))["open_ocean"]
    assert oo.regions == ["Atlantic", "Pacific", "Indian", "Arctic", "Southern"]
    ts = oo.total(ds.O2, grid)
    assert ts.dims == ("region", "time")


def test_meow_ppow_polygons(grid, ds, tmp_path):
    path = _fake_meow_ppow(tmp_path / "meow_ppow.geojson")
    prov = pp.meow_ppow_masks(path, grid, level="province", kind="PPOW")
    assert prov.regions == ["Antarctic", "Equatorial Pacific", "North Atlantic Subtropical Gyre"]
    eq = prov.mask("equatorial pacific")
    lon = pp.wrap_lon(grid.lon.values[eq.values])
    assert lon.min() < -150 and lon.max() > 165             # both sides of the dateline
    biome = pp.meow_ppow_masks(path, grid, level="biome")
    assert "MEOW shelf" in biome.regions and "Polar" in biome.regions
    eco = pp.meow_ppow_masks(path, grid, level="ecoregion")
    assert "Bahamian" in eco.regions and "Antarctic" in eco.regions        # PPOW falls back to province
    prof = prov.profiles(ds.NO3.mean("time"), grid)
    assert prof.sizes["region"] == 3
    # same polygons on a regular grid (e.g. to compare with WOA)
    woa_like = xr.DataArray(np.ones((90, 180)), dims=("lat", "lon"),
                            coords={"lat": np.arange(-89, 90, 2.0), "lon": np.arange(-179, 180, 2.0)})
    pr = pp.meow_ppow_masks(path, woa_like, kind="PPOW")
    assert pr.codes.dims == ("lat", "lon")
    assert pr.area().sel(region="Antarctic") > 1e7


def test_regionmask_save_load_and_plot(grid, tmp_path):
    path = _fake_meow_ppow(tmp_path / "m.geojson")
    rm = pp.meow_ppow_masks(path, grid, kind="PPOW")
    rm.to_netcdf(tmp_path / "rm.nc")
    rm2 = pp.RegionMask.from_netcdf(tmp_path / "rm.nc", grid)
    assert rm2.names == rm.names and (rm2.codes.values == rm.codes.values).all()
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    rm2.plot()
    assert rm2.code("pacific") == rm2.code("Equatorial Pacific")    # unique sub-string
    with pytest.raises(KeyError):
        rm2.code("Indian")


# ------------------------------------------------------------- statistics
from pypisces import stats as st


def _ref_wquantile(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    p = (np.cumsum(w) - w / 2) / w.sum()
    return np.interp(q, p, x)


def test_axis_kernel_against_numpy():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(4, 500))
    v[0, :50] = np.nan
    w = rng.uniform(0.1, 2, size=(4, 500))
    w[1, :100] = 0
    r = st.axis_stats(v, w, ["mean", "std", "var", "integral", "sum", "min", "max", "median", "q90", "count",
                             "weight", "rms"])
    for i in range(4):
        m = np.isfinite(v[i]) & (w[i] > 0)
        x, ww = v[i, m], w[i, m]
        mu = np.average(x, weights=ww)
        assert np.isclose(r["mean"][i], mu)
        assert np.isclose(r["var"][i], np.average((x - mu) ** 2, weights=ww))
        assert np.isclose(r["std"][i], np.sqrt(r["var"][i]))
        assert np.isclose(r["integral"][i], (x * ww).sum()) and np.isclose(r["sum"][i], x.sum())
        assert r["min"][i] == x.min() and r["max"][i] == x.max() and r["count"][i] == m.sum()
        assert np.isclose(r["weight"][i], ww.sum())
        assert np.isclose(r["rms"][i], np.sqrt(np.average(x**2, weights=ww)))
        assert np.isclose(r["median"][i], _ref_wquantile(x, ww, 0.5))
        assert np.isclose(r["q90"][i], _ref_wquantile(x, ww, 0.9))
    # equal weights: same as numpy "hazen" percentiles
    x = rng.normal(size=101)
    r = st.axis_stats(x[None], np.ones((1, 101)), ["median", "q25"])
    assert np.isclose(r["median"][0], np.median(x))
    assert np.isclose(r["q25"][0], np.percentile(x, 25, method="hazen"))


def test_group_kernel_matches_axis_kernel():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(3, 400))
    v[2, ::7] = np.nan
    w = rng.uniform(0, 2, size=(3, 400))
    g = rng.integers(-1, 5, size=400)
    names = ["mean", "std", "integral", "sum", "min", "max", "median", "q10", "count", "weight"]
    rg = st.group_stats(v, w, g, 6, names)            # group 5 is empty
    for k in range(5):
        sel = g == k
        ra = st.axis_stats(v[:, sel], w[:, sel], names)
        for s in names:
            assert np.allclose(rg[s][:, k], ra[s], equal_nan=True), s
    assert np.isnan(rg["mean"][:, 5]).all() and (rg["count"][:, 5] == 0).all()


def test_stats_on_grid(grid, ds):
    clim = ds.NO3.mean("time").assign_attrs(units="mol/L", long_name="Nitrate")
    h = pp.horizontal_stat(clim, grid, ["mean", "std", "min", "max", "q10", "q90", "integral", "weight"])
    assert isinstance(h, xr.Dataset) and h["mean"].dims == ("depth",)
    assert (h["min"] <= h["q10"]).all() and (h["q10"] <= h["mean"] + 1e-12).all() and (h["q90"] <= h["max"]).all()
    assert np.allclose(h["integral"], h["mean"] * h["weight"])
    assert h["integral"].attrs["units"] == "mol/L m2"
    assert np.allclose(pp.horizontal_mean(clim, grid), h["mean"])
    # area of the ocean surface = weight at the first level
    assert np.isclose(float(h["weight"].isel(depth=0)), float(grid.area.where(grid.mask2d).sum()))
    v = pp.volume_stat(clim, grid, ["mean", "integral", "weight", "median"], zmax=1000)
    assert np.isclose(float(v["integral"]), float(pp.total(clim, grid, zmax=1000)))
    vs = pp.vertical_stat(clim, grid, ["mean", "max", "integral"], zmax=200)
    assert vs["max"].dims == ("y", "x") and np.isnan(vs["max"].where(~grid.mask2d)).all()
    assert np.allclose(vs["integral"], pp.vertical_integral(clim, grid, zmax=200), equal_nan=True)
    z = pp.zonal_stat(clim, grid, ["mean", "std", "count"], dlat=5)
    assert z["std"].dims == ("depth", "lat") and float(z["count"].sum()) == float(grid.mask.sum())
    m = pp.meridional_stat(clim.isel(depth=0), grid, "max", dlon=10)
    assert m.dims == ("lon",) and m.sizes["lon"] == 36
    prof = pp.profile(clim, grid, region=grid.region_mask(-50, -10, 45, 65), stat=["q10", "median", "q90"])
    assert set(prof.data_vars) == {"q10", "median", "q90"}
    hov = pp.hovmoller(ds.NO3, grid, region=grid.region_mask(-50, -10, 45, 65), stat="std")
    assert hov.dims == ("depth", "time")
    c = pp.climatology(ds.NO3.isel(depth=0), stat=["mean", "std", "q90"])
    assert c["std"].dims == ("month", "y", "x")


def test_stats_regular_grid(files):
    woa = pp.open_woa(files["woa_n"], "n")
    h = pp.horizontal_stat(woa, None, ["mean", "weight"])
    ocean = float(h["weight"].isel(depth=0)) / 1e12
    assert 200 < ocean < 400                                  # 10^6 km2, fake continents
    z = pp.zonal_stat(woa, None, ["mean", "std"], dlat=2)
    assert z["mean"].dims == ("depth", "lat")
    assert np.allclose(z["mean"].isel(depth=0).values[10],
                       woa.isel(depth=0).sel(lat=slice(-70, -68)).mean().values, rtol=1e-3)
    vs = pp.vertical_stat(woa, None, "integral", zmax=100)
    assert vs.dims == ("lat", "lon")


@pytest.mark.skipif(not os.path.exists(RECCAP), reason="RECCAP2 file not available")
def test_region_stats(grid, ds, files):
    sub = pp.reccap2_subregions(RECCAP, grid)
    clim = ds.NO3.mean("time")
    r = sub.stat(clim, grid, ["mean", "std", "median", "max", "count"])
    assert r["mean"].dims == ("region", "depth")
    # single-pass group result == per-region horizontal_stat
    for name in ["Pacific/PEQU-E", "Southern/SO ICE"]:
        ref = pp.horizontal_stat(clim, grid, ["mean", "std", "median", "max"], region=sub.mask(name))
        for s in ["mean", "std", "median", "max"]:
            assert np.allclose(r[s].sel(region=name), ref[s], equal_nan=True)
    vol = sub.stat(ds.O2, grid, ["mean", "integral"], kind="volume", zmax=500)
    assert vol["integral"].dims == ("region", "time")
    assert np.allclose(sub.total(ds.O2, grid, zmax=500), vol["integral"], equal_nan=True)
    woa = pp.open_woa(files["woa_n"], "n")
    sw = pp.reccap2_subregions(RECCAP, woa)
    rw = sw.stat(woa, None, ["mean", "q90"])
    assert rw["q90"].dims == ("region", "depth")
    zs = sub.apply(pp.zonal_stat, clim, grid, regions=["Atlantic/NA SPSS"], stat="max", dlat=5)
    assert zs.dims == ("region", "depth", "lat")


# ----------------------------------------------------------- TEOS-10 / Taylor
import gsw


def test_teos10_conversions(files, grid):
    T = pp.open_nemo(files["gridT"], grid=grid)
    pt, sp = T.votemper.isel(time=0), T.vosaline.isel(time=0)
    ts = pp.to_teos10(pt, sp)                                     # auto: potential T, practical S
    assert "potential temperature and practical salinity" in ts.attrs["conversion"]
    j, i, _ = grid.nearest(-150, 10)
    j, i, k = int(j), int(i), 5
    p = gsw.p_from_z(-float(pt.depth[k]), float(grid.lat[j, i]))
    sa = gsw.SA_from_SP(float(sp[k, j, i]), p, float(grid.lon[j, i]), float(grid.lat[j, i]))
    assert np.isclose(float(ts.SA[k, j, i]), sa) and np.isclose(float(ts.CT[k, j, i]), gsw.CT_from_pt(sa, float(pt[k, j, i])))
    assert ts.SA.attrs["units"] == "g/kg" and ts.CT.attrs["standard_name"] == "sea_water_conservative_temperature"
    assert np.isnan(ts.CT.where(~grid.mask)).all()
    # explicit kinds: conservative/absolute are passed through
    same = pp.to_teos10(ts.CT, ts.SA, "conservative", "absolute")
    assert np.allclose(same.CT, ts.CT, equal_nan=True)
    s0 = pp.sigma(ts.SA, ts.CT)
    assert np.isclose(float(s0[k, j, i]), gsw.sigma0(float(ts.SA[k, j, i]), float(ts.CT[k, j, i])))
    s2 = pp.sigma(ts.SA, ts.CT, 2000)
    assert float(s2[k, j, i]) > float(s0[k, j, i])
    tf = pp.freezing_temperature(ts.SA.isel(depth=0), 0)
    assert -2.2 < float(tf.mean()) < -1.6


def test_teos10_woa_insitu_roundtrip(files):
    wt, ws = pp.open_woa(files["woa_t"], "t"), pp.open_woa(files["woa_s"], "s")
    ts = pp.to_teos10(wt, ws)                                     # WOA: in-situ T (standard_name)
    assert "insitu" in ts.attrs["conversion"]
    from pypisces.synthetic import analytic_pt
    LON, LAT = np.meshgrid(wt.lon, wt.lat)
    z = 1000.0
    pt = np.mean([analytic_pt(LON, LAT, z, m + 0.5) for m in range(1, 13)], 0) + 0.3
    ct_ref = gsw.CT_from_pt(ts.SA.sel(depth=z).values, pt)
    err = np.abs(ts.CT.sel(depth=z).values - ct_ref)
    assert np.nanmean(err) < 0.1                                  # = noise added to the synthetic WOA


def test_taylor_stats_identities(files):
    ref = pp.open_woa(files["woa_n"], "n")
    st = pp.taylor_stats(ref, ref, weights="volume")
    assert np.isclose(float(st.corr), 1) and np.isclose(float(st.crmse), 0, atol=1e-6)
    st = pp.taylor_stats(2 * ref + 3, ref)
    assert np.isclose(float(st.std_n), 2) and np.isclose(float(st.corr), 1) and float(st.bias) > 3
    noisy = ref + np.random.default_rng(0).normal(0, 3, ref.shape)
    st = pp.taylor_stats(noisy, ref, weights="area")
    assert np.isclose(float(st.crmse) ** 2, float(st["std"] ** 2 + st.std_ref ** 2 - 2 * st["std"] * st.std_ref * st.corr))
    per_level = pp.taylor_stats(noisy, ref, dims=("lat", "lon"))
    assert per_level.corr.dims == ("depth",)


def test_taylor_and_ts_plots(files, grid, ds):
    ref = pp.open_woa(files["woa_n"], "n").isel(depth=slice(0, 20))
    a = ref + np.random.default_rng(1).normal(0, 2, ref.shape)
    fig, dia, st = pp.taylor_diagram({"A": a, "B": 0.5 * a}, ref, title="t")
    assert st.sizes["model"] == 2 and float(st.std_n.sel(model="B")) < 0.6
    fig, dia, st = pp.taylor_diagram({"A": {"x": a, "y": -a}}, {"x": ref, "y": ref})
    assert st.corr.dims == ("model", "variable") and float(st.corr.sel(model="A", variable="y")) < 0
    assert dia.ax.get_thetamax() == 180                          # negative correlations shown
    T = pp.open_nemo(files["gridT"], grid=grid)
    ts = pp.to_teos10(T.votemper.mean("time"), T.vosaline.mean("time"))
    pp.plot_ts(ts, weights=grid.volume, kind="hist", p_ref=2000, freezing_pressures=(0, 500))
    pp.plot_ts([ts, ts.isel(depth=slice(0, 5))], labels=["all", "top"],
               color_by=[None, None], max_points=1000)
    pp.plot_ts(ts, color_by=ts.depth)


# ------------------------------------------------------- figure composition
def test_all_plots_in_one_figure(files, grid, ds):
    """Every plot can be drawn into a subplot of an existing figure; plain
    axes are converted to map / polar axes in place."""
    import matplotlib.pyplot as plt
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    clim = ds.NO3.mean("time")
    woa = pp.open_woa(files["woa_n"], "n")
    T = pp.open_nemo(files["gridT"], grid=grid)
    ts = pp.to_teos10(T.votemper.mean("time"), T.vosaline.mean("time"))
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    ax = axes.ravel()
    f, a, _ = pp.plot_map(clim.isel(depth=0), ax=ax[0])
    assert f is fig and a.name == "cartopy.geoaxes"
    pp.plot_section(pp.meridional_section(clim, grid, -30), x="lat", ax=ax[1])
    pp.plot_zonal_mean(pp.zonal_mean(clim, grid), ax=ax[2])
    pp.plot_meridional_mean(pp.meridional_mean(clim, grid), ax=ax[3])
    pp.plot_profile(pp.profile(clim, grid), ax=ax[4])
    pp.plot_hovmoller(pp.hovmoller(ds.NO3, grid), ax=ax[5], depth_max=500)
    pp.plot_hovmoller(pp.lat_time_hovmoller(ds.NO3.isel(depth=0), grid), y="lat", ax=ax[6])
    pp.plot_timeseries(pp.volume_mean(ds.NO3, grid), ax=ax[7])
    pp.plot_ts(ts, ax=ax[8], max_points=2000)
    _, dia, _ = pp.taylor_diagram({"m": woa + 1}, woa, ax=ax[9], legend=False)
    assert dia.ax.name == "polar" and dia.fig is fig
    rm = pp.meow_ppow_masks(_fake_meow_ppow(files["mesh"] + ".geojson"), grid, kind="PPOW")
    pp.plot_regions(rm, ax=ax[10])
    pp.plot_map(woa.isel(depth=0), ax=ax[11], projection=pp.plotting.ccrs.PlateCarree())
    assert len(fig.axes) >= 12
    # comparison panels into an existing row
    fig2, row = plt.subplots(2, 3, figsize=(15, 8))
    pp.plot_comparison(woa.isel(depth=0) + 1, woa.isel(depth=0), axes=row[0])
    pp.plot_comparison(woa.mean("lon") + 1, woa.mean("lon"), axes=row[1])
    # a new single figure when nothing is given; a single axes in a given figure
    f3, a3, _ = pp.plot_depth_section(pp.zonal_mean(clim, grid))
    assert len(f3.axes) == 2                                         # axes + colorbar
    f4 = plt.figure()
    f5, a5 = pp.plot_profile(pp.profile(clim, grid), fig=f4)
    assert f5 is f4
    plt.close("all")


# ------------------------------------------------- tripolar grid, polar maps, MEOW realm
@pytest.fixture(scope="module")
def tri(tmp_path_factory):
    d = tmp_path_factory.mktemp("tri")
    sm = xr.open_dataset(RECCAP).seamask if os.path.exists(RECCAP) else None
    mesh = synthetic.make_tripolar_meshmask(seamask=sm)
    mesh.to_netcdf(d / "mesh.nc")
    return pp.ORCAGrid.from_meshmask(d / "mesh.nc")


def test_tripolar_grid(tri):
    lon, lat = synthetic.tripolar_lonlat()
    assert lat.max() > 89 and np.isclose(lat[:, 0].min(), -77, atol=2)
    assert tri.ds.sizes["x"] == 180                                   # halo removed
    # cell areas sum to the sphere area (within discretisation error)
    total = float(tri.area.sum()) / (4 * np.pi * 6371e3 ** 2)
    assert 0.93 < total < 1.02
    j, i, d = tri.nearest(0, 89.5)                                   # cells near the pole exist
    assert d < 200


def test_polar_map_and_meow_realm(tri, tmp_path):
    import matplotlib.pyplot as plt
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    fig, ax, _ = pp.plot_map(tri.bathymetry, polar="north", lat_limit=60)
    assert type(ax.projection).__name__ == "NorthPolarStereo"
    fig2, axes = plt.subplots(1, 2)
    f, a, _ = pp.plot_map(tri.bathymetry, ax=axes[0], polar="south")       # plain axes -> polar map
    assert f is fig2 and type(a.projection).__name__ == "SouthPolarStereo"
    # WWF-style MEOW file: PROVINCE (not PROVINC), no TYPE field
    import json
    def box(x0, x1, y0, y1):
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
    feats = [{"type": "Feature", "geometry": box(-180, -150, 66, 75),
              "properties": {"ECO_CODE": 1, "ECOREGION": "Chukchi Sea", "PROVINCE": "Arctic", "REALM": "Arctic"}},
             {"type": "Feature", "geometry": box(30, 60, 68, 80),
              "properties": {"ECO_CODE": 2, "ECOREGION": "Barents Sea", "PROVINCE": "Arctic", "REALM": "Arctic"}},
             {"type": "Feature", "geometry": box(-10, 10, 40, 50),
              "properties": {"ECO_CODE": 3, "ECOREGION": "Bay", "PROVINCE": "Lusitanian", "REALM": "Temperate"}}]
    path = tmp_path / "wwf.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    arc = pp.meow_ppow_masks(path, tri, level="ecoregion", realm="Arctic")
    assert arc.regions == ["Barents Sea", "Chukchi Sea"] and arc.ocean is not None
    assert pp.meow_ppow_masks(path, tri, level="province", kind="MEOW").regions == ["Arctic", "Lusitanian"]
    fig, ax, _ = arc.plot(polar="north", lat_limit=55)
    arc.to_netcdf(tmp_path / "arc.nc")
    assert pp.RegionMask.from_netcdf(tmp_path / "arc.nc", tri).ocean is not None
    plt.close("all")


# --------------------------------------------------------------------- benchmark
def test_benchmark(files):
    import matplotlib.pyplot as plt
    ref = pp.open_woa(files["woa_n_monthly"], "n").sel(depth=[0, 100, 500])
    assert ref.dims == ("month", "depth", "lat", "lon")
    rng = np.random.default_rng(0)
    models = {"perfect": ref, "biased": ref + 2, "noisy": ref + rng.normal(0, 3, ref.shape),
              "shifted": ref.roll(month=3)}
    sc = pp.benchmark(models, ref, modes=("space", "time", "time_local", "spacetime"),
                      metrics=("corr", "std_n", "crmse_n", "nrmse", "nbias", "mae"))
    assert sc.dims == ("model", "variable", "mode", "metric")
    p = sc.sel(model="perfect", variable="n_an")
    assert np.allclose(p.sel(metric="corr"), 1) and np.allclose(p.sel(metric=["nrmse", "nbias", "mae"]), 0, atol=1e-6)
    b = sc.sel(model="biased", variable="n_an")
    assert np.allclose(b.sel(metric="corr"), 1) and (b.sel(metric="nbias") > 0).all()
    assert np.allclose(b.sel(metric="nbias"), b.sel(metric="nrmse"))       # pure bias: rmse = bias
    assert np.allclose(b.sel(metric="mae"), 2)
    s = sc.sel(model="shifted", variable="n_an")
    assert float(s.sel(mode="space", metric="corr")) > 0.999                 # same time mean
    assert float(s.sel(mode="time", metric="corr")) < 0.5                    # wrong phase
    rk = pp.rank_models(sc)
    assert float(rk.sel(model="perfect", mode="space", metric="corr").squeeze()) == 1
    rel = pp.relative_error(sc)
    assert rel.dims == sc.dims
    tab = pp.benchmark_table(sc)
    assert list(tab.columns) == list(sc.model.values)
    fig, ax = pp.plot_benchmark(sc)
    fig, ax = pp.plot_benchmark(sc, color="rank", rows=("mode", "metric"))
    _, axes = plt.subplots(1, 2)
    f, a = pp.plot_benchmark(sc.sel(mode="space"), ax=axes[1], color="value")
    assert a is axes[1]
    # several variables and regions
    regions = {"north": ref.lat > 0, "south": ref.lat < 0}
    sc2 = pp.benchmark({"a": {"x": ref, "y": ref * 2}, "b": {"x": ref + 1, "y": ref}}, {"x": ref, "y": ref},
                       modes=("space", "time"), regions=regions)
    assert sc2.dims == ("model", "variable", "region", "mode", "metric")
    plt.close("all")


# ------------------------------------------------ WWF Arctic (projected GeoJSON)
def _wwf_like(path, declared="urn:ogc:def:crs:EPSG::9001"):
    """GeoJSON in the WWF Arctic layout: north-polar LAEA (90°W) metres, a
    misleading 'EPSG::9001' CRS tag, fields name / Unique_ID / Realm."""
    import json
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", pp.WWF_ARCTIC_CRS, always_xy=True)
    th = np.linspace(0, 2 * np.pi, 73)
    pole = [[float(1.2e6 * np.cos(a)), float(1.2e6 * np.sin(a))] for a in th]          # disc around the pole
    lo, la = np.r_[np.linspace(160, 200, 20), np.linspace(200, 160, 20), 160], np.r_[[58] * 20, [64] * 20, 58]
    x, y = t.transform(pp.wrap_lon(lo, -180), la)                                     # crosses the dateline
    bering = [[float(a), float(b)] for a, b in zip(x, y)]
    feats = [{"type": "Feature", "properties": {"name": "Arctic Ocean -- Pacific Basin", "Unique_ID": 25, "Realm": "Marine"},
              "geometry": {"type": "Polygon", "coordinates": [pole]}},
             {"type": "Feature", "properties": {"name": "Western Bering Sea", "Unique_ID": 49, "Realm": "Marine"},
              "geometry": {"type": "Polygon", "coordinates": [bering]}},
             {"type": "Feature", "properties": {"name": "Some land", "Unique_ID": 1, "Realm": "Terrestrial"},
              "geometry": {"type": "Polygon", "coordinates": [[[0, -3e6], [1e5, -3e6], [1e5, -2.9e6], [0, -3e6]]]}}]
    fc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": declared}}, "features": feats}
    path.write_text(json.dumps(fc))
    return path


def test_wwf_arctic(tri, tmp_path):
    src = _wwf_like(tmp_path / "wwf.geojson")
    with pytest.raises(ValueError, match="crs"):                 # EPSG::9001 is not a usable projection
        pp.read_polygons_native(src)
    w = pp.wwf_arctic_masks(src, tri)                             # falls back to WWF_ARCTIC_CRS
    assert w.regions == ["Arctic Ocean -- Pacific Basin", "Western Bering Sea"]   # Realm filter drops land
    lat, lon = tri.lat.values, pp.wrap_lon(tri.lon.values)
    basin = w.mask("Pacific Basin").values
    assert lat[basin].min() > 75 and lat[basin].max() > 88       # polygon containing the pole
    ber = w.mask("Bering").values
    assert (lon[ber] > 150).any() and (lon[ber] < -150).any()    # both sides of the dateline
    assert not (w.codes.values > 0)[lat < 40].any()              # no mirrored southern cells
    m = w.merge({"Central Arctic Ocean": ["Arctic Ocean -- Pacific Basin"]})
    assert m.regions[0] == "Central Arctic Ocean" and (m.mask("Central").values == basin).all()
    assert m.regions[1] == "Western Bering Sea"
    # explicit crs and lon/lat reading
    g, props = pp.read_polygons(src, crs=pp.WWF_ARCTIC_CRS)
    assert g[0].bounds[1] > 70                                   # reprojected to degrees
    # a projected file with a valid declared CRS needs no crs=
    src2 = _wwf_like(tmp_path / "wwf2.geojson", declared="urn:ogc:def:crs:EPSG::3573")
    assert pp.read_polygons_native(src2)[2] is not None


# ---------------------------------------------------------------- currents (U/V grid)
@pytest.fixture(scope="module")
def tri_currents(tmp_path_factory):
    d = tmp_path_factory.mktemp("cur")
    sm = xr.open_dataset(RECCAP).seamask if os.path.exists(RECCAP) else None
    mesh = synthetic.make_tripolar_meshmask(seamask=sm)
    mesh.to_netcdf(d / "mesh.nc")
    gu, gv, ssh = synthetic.make_currents(mesh, nyears=1)
    gu.to_netcdf(d / "run_grid_U.nc"); gv.to_netcdf(d / "run_grid_V.nc"); ssh.to_netcdf(d / "run_SSH.nc")
    synthetic.make_altimetry(nyears=1, dres=2.0, seamask=sm).to_netcdf(d / "alt.nc")
    return d, pp.ORCAGrid.from_meshmask(d / "mesh.nc")


def test_uv_detection_and_rotation(tri_currents):
    d, g = tri_currents
    U = pp.open_nemo(d / "run_grid_U.nc", grid=g)
    V = pp.open_nemo(d / "run_grid_V.nc", grid=g)
    assert U.vozocrtx.attrs["grid_point"] == "U" and V.vomecrty.attrs["grid_point"] == "V"
    assert np.allclose(U.lon, g.ds.lon_u) and np.allclose(V.lat, g.ds.lat_v)
    assert np.isnan(U.vozocrtx.isel(time=0, depth=0).where(~g.umask.isel(depth=0))).all()
    cur = pp.geo_currents(U.vozocrtx.isel(time=0, depth=0), V.vomecrty.isel(time=0, depth=0), g)
    e = synthetic._eddies(seed=0)
    ut, vt = synthetic.analytic_geostrophy(g.lon.values, g.lat.values, 1.5, e)
    z0 = float(g.depth[0])
    tu = ut * np.exp(-z0 / 800) - 0.04 * np.cos(np.deg2rad(3 * g.lat.values)) * np.exp(-z0 / 30)
    tv = vt * np.exp(-z0 / 800)
    ok = np.isfinite(cur.u.values) & (np.abs(g.lat.values) > 8)
    assert np.corrcoef(cur.u.values[ok], tu[ok])[0, 1] > 0.99
    cap = ok & (g.lat.values > 60)                                 # rotated grid axes in the tripolar cap
    assert np.corrcoef(cur.u.values[cap], tu[cap])[0, 1] > 0.98
    assert np.corrcoef(cur.v.values[cap], tv[cap])[0, 1] > 0.98
    # without the rotation the Arctic would be wrong
    ui, vj = pp.uv_to_t(U.vozocrtx.isel(time=0, depth=0), V.vomecrty.isel(time=0, depth=0), g)
    assert np.corrcoef(ui.values[cap], tu[cap])[0, 1] < 0.9
    # inverse rotation
    bi, bj = pp.rotate_to_grid(cur.u, cur.v, g)
    assert np.allclose(bi.values[ok], ui.values[ok], atol=1e-6)
    assert ((cur.direction >= 0) & (cur.direction < 360)).where(cur.direction.notnull(), True).all()


def test_uv_to_t_masked_average(tri_currents):
    _, g = tri_currents
    u = xr.ones_like(g.umask.isel(depth=0), dtype=float).where(g.umask.isel(depth=0))
    v = xr.zeros_like(u)
    ui, vj = pp.uv_to_t(u, v, g)
    assert np.allclose(ui.values[np.isfinite(ui.values)], 1.0)    # one wet face is enough, land faces ignored


def test_geostrophy_from_ssh(tri_currents):
    d, g = tri_currents
    S = pp.open_nemo(d / "run_SSH.nc", grid=g)
    geo = pp.geostrophic_from_ssh(S.sossheig.isel(time=0), g, lat_min=5)
    assert np.isnan(geo.u.where(np.abs(g.lat) < 5)).all()
    ut, vt = synthetic.analytic_geostrophy(g.lon.values, g.lat.values, 1.5, synthetic._eddies(seed=0))
    ok = np.isfinite(geo.u.values) & (np.abs(g.lat.values) > 8)
    assert np.corrcoef(geo.u.values[ok], ut[ok])[0, 1] > 0.95
    # Beaufort Gyre (SSH high, NH) turns clockwise: westward flow on its southern flank
    j, i, _ = g.nearest(-150, 71)
    assert float(geo.u.isel(y=int(j), x=int(i))) < 0
    # regular-grid version (altimetry ADT)
    alt = xr.open_dataset(d / "alt.nc").rename(latitude="lat", longitude="lon")
    ga = pp.geostrophic_from_adt(alt.adt.isel(time=0))
    ok = np.isfinite(ga.u.values) & np.isfinite(alt.ugos.isel(time=0).values) & (np.abs(alt.lat.values)[:, None] > 10)
    assert np.corrcoef(ga.u.values[ok], alt.ugos.isel(time=0).values[ok])[0, 1] > 0.85


def test_vector_stats_and_ke(tri_currents):
    d, _ = tri_currents
    alt = pp.open_altimetry(d / "alt.nc")
    assert set(["u", "v", "speed", "direction", "adt", "sla"]) <= set(alt.data_vars)
    s = pp.vector_stats(alt, alt)
    assert np.isclose(float(s.vcorr), 1) and abs(float(s.veering)) < 1e-6 and float(s.rmsvd) < 1e-9
    a = np.deg2rad(30)                                               # model = obs rotated by +30 deg
    rot = alt.copy()
    rot["u"] = alt.u * np.cos(a) - alt.v * np.sin(a)
    rot["v"] = alt.u * np.sin(a) + alt.v * np.cos(a)
    s = pp.vector_stats(rot, alt)
    assert np.isclose(float(s.vcorr), 1, atol=1e-6) and np.isclose(float(s.veering), 30, atol=1e-4)
    s = pp.vector_stats(alt * 2, alt)
    assert np.isclose(float(s.speed_ratio), 2) and np.isclose(float(s.ke_ratio), 4)
    ke = pp.kinetic_energy(alt)
    assert float(ke.EKE.mean()) > 0
    const = alt.isel(time=[0, 0, 0]).assign_coords(time=alt.time[:3])
    assert float(np.abs(pp.kinetic_energy(const).EKE).max()) < 1e-12
    per_t = pp.vector_stats(alt, alt, dims=("lat", "lon"))
    assert per_t.vcorr.dims == ("time",)


def test_regrid_and_plot_currents(tri_currents):
    import matplotlib.pyplot as plt
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    d, g = tri_currents
    U = pp.open_nemo(d / "run_grid_U.nc", grid=g)
    V = pp.open_nemo(d / "run_grid_V.nc", grid=g)
    cur = pp.geo_currents(U.vozocrtx.isel(depth=0), V.vomecrty.isel(depth=0), g)
    alt = pp.open_altimetry(d / "alt.nc")
    co = pp.regrid_vectors(cur, g, alt)
    assert co.u.dims == ("time", "lat", "lon") and co.u.shape == alt.u.shape
    assert pp.vector_stats(co.mean("time"), alt.mean("time")).vcorr > 0.7
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pp.plot_currents(cur.isel(time=0), ax=axes[0], key=0.1)
    pp.plot_currents(alt.isel(time=0), ax=axes[1], background="adt", cmap="RdBu_r", vmin=-1, vmax=1)
    f, a, q = pp.plot_currents(cur.isel(time=0), ax=axes[2], polar="north", lat_limit=60)
    assert f is fig and type(a.projection).__name__ == "NorthPolarStereo"
    plt.close("all")


# ------------------------------------------------------ observations download / readers
import threading
import zipfile
import gzip as _gzip
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler


class _RangeHandler(SimpleHTTPRequestHandler):
    """Static server with Range support (for resume tests), quiet."""
    def log_message(self, *a):
        pass

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if rng and os.path.isfile(path):
            start = int(rng.split("=")[1].split("-")[0])
            size = os.path.getsize(path)
            if start >= size:
                self.send_error(416)
                return None
            f = open(path, "rb")
            f.seek(start)
            self.send_response(206)
            self.send_header("Content-Length", str(size - start))
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.end_headers()
            return f
        return super().send_head()


@pytest.fixture(scope="module")
def http_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("www")
    woa = synthetic.make_woa("n")
    woa.to_netcdf(root / "woa23_all_n00_01.nc")
    soc = root / "socat"
    soc.mkdir()
    synthetic.make_socat_like("yearly").to_netcdf(soc / "SOCATv2026_tracks_gridded_yearly.nc")
    with zipfile.ZipFile(root / "socat_yearly.zip", "w") as z:                 # SOCAT-like zipped product
        z.write(soc / "SOCATv2026_tracks_gridded_yearly.nc", "SOCATv2026_tracks_gridded_yearly.nc")
    synthetic.make_glodap_like(prefix="G3").to_netcdf(root / "GLODAPv3_Merged_Master_File.nc")
    with open(root / "GLODAPv3_Merged_Master_File.nc", "rb") as fi, _gzip.open(root / "glodap.nc.gz", "wb") as fo:
        fo.write(fi.read())
    (root / "landing.html").write_text("<!DOCTYPE html><html><body>Please log in</body></html>")
    handler = lambda *a, **k: _RangeHandler(*a, directory=str(root), **k)   # noqa: E731
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield root, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_catalog_urls():
    src = pp.observation_catalog(woa_variables=("t", "n"), woa_periods=("annual", "monthly"), socat=("yearly",),
                                 glodap=True, glodap_mapped=True)
    names = {s.name: s for s in src}
    t = names["woa23_t00_01"]
    assert t.url == ("https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/temperature/netcdf/decav/1.00/"
                     "woa23_decav_t00_01.nc")
    assert names["woa23_n12_01"].url.endswith("/nitrate/netcdf/all/1.00/woa23_all_n12_01.nc")
    assert len([s for s in src if s.group == "WOA23"]) == 2 * 13
    assert names["socat_v2026_yearly"].url == "https://socat.info/gridded_yearly_nc_ncei_v26"
    assert names["glodap_v3_merged"].url.endswith("/0315582/GLODAPv3_Merged_Master_File.nc")
    gm = names["glodap_v2_2016b_mapped"]
    assert gm.url.endswith("/0162565/1.1/data/0-data/mapped/GLODAPv2.2016b_MappedClimatologies.tar.gz")
    assert gm.extra["mirrors"][0].endswith("GLODAPv2.2016b.MappedProduct.tar.gz")
    er = pp.observation_catalog(woa_variables=(), socat=(), glodap=False, nsidc=False, mld=False, glodap_mapped=True,
                                glodap_mapped_source="erddap", phc=False, dfe=False, pypisces_data=(), maredat=())[0]
    assert "GLODAPv2_2016b_MappedClimatologies.nc?TCO2,PI_TCO2,Cant,TAlk" in er.url
    q = pp.woa23_sources(("o",), ("seasonal",), "0.25")
    assert [s.url.rsplit("/", 1)[1] for s in q] == [f"woa23_all_o{p}_04.nc" for p in (13, 14, 15, 16)]


def test_download_observations(http_root, tmp_path):
    root, base = http_root
    src = [pp.ObsSource("woa_n", f"{base}/woa23_all_n00_01.nc", "woa23/woa23_all_n00_01.nc", "WOA23"),
           pp.ObsSource("socat", f"{base}/socat_yearly.zip", "socat/SOCATv2026_tracks_gridded_yearly.nc", "SOCAT"),
           pp.ObsSource("glodap", f"{base}/glodap.nc.gz", "glodap/GLODAPv3_Merged_Master_File.nc", "GLODAP"),
           pp.ObsSource("broken", f"{base}/landing.html", "x/broken.nc"),
           pp.ObsSource("missing", f"{base}/nope.nc", "x/missing.nc")]
    out = tmp_path / "obs"
    r = pp.download_observations(out, sources=src, verbose=False)
    assert set(r["_failed"]) == {"broken", "missing"}
    assert "web page" in r["_failed"]["broken"] and "404" in r["_failed"]["missing"]
    woa = pp.open_woa(r["woa_n"], "n")
    assert woa.dims == ("depth", "lat", "lon")
    soc = pp.open_socat(r["socat"])                                   # unzipped and renamed
    assert {"lat", "lon", "time"} <= set(soc.dims) and float(soc.lon.min()) < 0 and "fco2" in soc
    gl = pp.open_glodap(r["glodap"], variables=("nitrate", "oxygen", "tco2"))   # gunzipped
    assert gl.attrs["glodap_prefix"] == "G3" and gl.nitrate.dims == ("sample",)
    man = json.load(open(r["_manifest"]))
    assert len(man["woa_n"]["sha256"][0]) == 64 and "broken" in man["_failed"]
    # second call: nothing downloaded again (mtime unchanged)
    m0 = os.path.getmtime(r["woa_n"])
    r2 = pp.download_observations(out, sources=src[:3], verbose=False)
    assert os.path.getmtime(r2["woa_n"]) == m0 and not r2["_failed"]
    assert "_failed" not in json.load(open(r2["_manifest"]))
    dr = pp.download_observations(tmp_path / "dry", sources=src[:1], dry_run=True, verbose=False)
    assert not os.path.exists(dr["woa_n"])


def test_download_resume(http_root, tmp_path):
    root, base = http_root
    full = (root / "woa23_all_n00_01.nc").read_bytes()
    dest = tmp_path / "w.nc"
    (tmp_path / "w.nc.part").write_bytes(full[: len(full) // 3])      # interrupted transfer
    pp.download_file(f"{base}/woa23_all_n00_01.nc", str(dest), progress=False)
    assert dest.read_bytes() == full and not (tmp_path / "w.nc.part").exists()


def test_glodap_reader_and_model_sampling(http_root, files, grid, ds):
    root, _ = http_root
    gl = pp.open_glodap(root / "GLODAPv3_Merged_Master_File.nc", variables=("nitrate", "tco2"))
    raw = xr.open_dataset(root / "GLODAPv3_Merged_Master_File.nc")
    good = (raw.G3nitratef.values == 2) & (raw.G3nitrate.values > -900)
    assert np.isfinite(gl.nitrate.values).sum() == good.sum()
    gl2 = pp.open_glodap(root / "GLODAPv3_Merged_Master_File.nc", variables=("nitrate",), secondary_qc=True)
    assert np.isfinite(gl2.nitrate).sum() < np.isfinite(gl.nitrate).sum()
    assert gl.time.dtype.kind == "M"
    g2 = synthetic.make_glodap_like(n=500, prefix="G2")                  # GLODAPv2 naming works too
    p = os.path.join(os.path.dirname(files["mesh"]), "g2.nc")
    g2.to_netcdf(p)
    assert pp.open_glodap(p).attrs["glodap_prefix"] == "G2"
    grd = pp.glodap_to_grid(gl, "nitrate", dlon=5, dlat=5)
    assert grd.dims == ("depth", "lat", "lon") and int(grd["count"].sum()) == int(np.isfinite(gl.nitrate).sum())
    # model at bottle positions (monthly climatology in umol/kg)
    clim = pp.climatology(pp.to_obs_units(ds.NO3, "NO3"))
    m = pp.sample_model_at(clim, grid, gl.lon, gl.lat, gl.depth, time=gl.time)
    ok = np.isfinite(m.values) & np.isfinite(gl.nitrate.values)
    assert ok.sum() > 1000
    assert np.corrcoef(m.values[ok], gl.nitrate.values[ok])[0, 1] > 0.9
    st = pp.taylor_stats(m.where(ok), gl.nitrate.where(ok), weights=None, dims=("sample",))
    assert float(st.corr) > 0.9


def test_carbon_formulas():
    assert np.isclose(pp.schmidt_co2(20.0), 668.3, atol=0.2)            # Wanninkhof (2014)
    assert np.isclose(pp.k0_weiss(20.0, 35.0), 0.0324, atol=2e-4)        # Weiss (1974)
    r = pp.fco2_from_pco2(1.0, 20.0)
    assert 0.995 < r < 0.998 and np.isclose(pp.pco2_from_fco2(r, 20.0), 1.0)
    f = pp.co2_flux(400.0, 380.0, 20.0, 35.0, 7.0)
    assert 2e-8 < f < 2.5e-8                                            # ~0.7 mol m-2 yr-1, outgassing > 0
    assert np.isclose(pp.co2_flux(400.0, 380.0, 20.0, 35.0, 7.0, sign="uptake"), -f)
    assert pp.co2_flux(360.0, 380.0, 10.0, 35.0, 10.0) < 0
    sst = xr.DataArray([0.0, 15.0, 28.0], dims="x")
    fx = pp.co2_flux(sst * 0 + 390, 400.0, sst, 35.0, 8.0)
    assert fx.attrs["units"] == "mol m-2 s-1" and (fx < 0).all()


def test_cmems_wrappers(monkeypatch, tmp_path):
    copernicusmarine = pytest.importorskip("copernicusmarine")
    calls = {}

    class R:
        file_path = tmp_path / "out.nc"

    def fake_subset(**kw):
        calls.update(kw)
        return R()
    monkeypatch.setattr(copernicusmarine, "subset", fake_subset)
    p = pp.cmems_subset(pp.cmems.ALTIMETRY_MONTHLY, variables=["ugos", "vgos"], start_datetime="2000-01-01",
                        end_datetime="2000-12-31", bbox=(-80, 0, 20, 60), output_directory=str(tmp_path))
    assert p == str(tmp_path / "out.nc")
    assert calls["dataset_id"] == "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1M-m"
    assert calls["minimum_longitude"] == -80 and calls["maximum_latitude"] == 60 and calls["skip_existing"]
    # through download_observations
    r = pp.download_observations(tmp_path / "o", sources=[], cmems=[pp.cmems.ALTIMETRY_MONTHLY_REQUEST], verbose=False)
    assert r["cmems_altimetry_monthly"] == str(tmp_path / "out.nc") and calls["variables"][0] == "adt"


# ------------------------------------------------------------------------- sea ice
@pytest.fixture(scope="module")
def nsidc_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("nsidc")
    synthetic.make_nsidc_like(str(d))
    return d


def test_nsidc_readers(nsidc_dir):
    daily = pp.open_nsidc_daily(nsidc_dir / "N_seaice_extent_daily_v4.0.csv")
    assert daily.time.values[0] == np.datetime64("1978-10-26")
    early = daily.sel(time=slice("1980-01-01", "1980-01-10"))
    assert early.sizes["time"] == 5                                       # every other day before Aug 1987
    assert daily.sel(time=slice("1987-12-03", "1988-01-13")).sizes["time"] == 0
    mon = pp.open_nsidc_monthly(sorted(nsidc_dir.glob("S_*_extent_v4.0.csv")))
    assert set(mon.data_vars) == {"extent", "area"} and np.isnan(mon.extent.sel(time="1987-12")).all()
    obs = pp.load_nsidc(str(nsidc_dir))
    assert obs.extent.dims == ("hemisphere", "time") and "extent_daily" in obs
    sep = obs.extent.sel(hemisphere="north", time=obs.time.dt.month == 9)
    assert float(sep.sel(time=slice("1979", "1988")).mean()) > float(sep.sel(time=slice("2010", "2019")).mean())


def test_sea_ice_area_extent_definitions(grid):
    lat = grid.lat
    conc = xr.where(lat > 70, 0.5, 0.0) + xr.where(lat < -65, 0.1, 0.0)          # south: below 15 %
    conc = conc.expand_dims(time=pd.date_range("2000-01-15", periods=2, freq="MS"))
    r = pp.sea_ice_area_extent(conc, grid)
    cell = (grid.area * grid.mask2d)
    north = float(cell.where(lat > 70).sum()) / 1e12
    assert np.isclose(float(r.extent.sel(hemisphere="north")[0]), north)
    assert np.isclose(float(r.area.sel(hemisphere="north")[0]), 0.5 * north)
    assert float(r.extent.sel(hemisphere="south")[0]) == 0                       # 10 % < 15 % threshold
    assert float(r.area.sel(hemisphere="south")[0]) == 0                         # NSIDC convention
    r0 = pp.sea_ice_area_extent(conc, grid, area_threshold=0)
    assert float(r0.area.sel(hemisphere="south")[0]) > 0                         # plain sum
    assert (r.area <= r.extent + 1e-12).all()
    assert np.allclose(pp.sea_ice_area_extent(conc * 100, grid).area, r.area)  # percent detected
    rm = pp.RegionMask(xr.where(lat > 75, 1, xr.where(lat > 60, 2, 0)), {1: "high", 2: "mid"}, "bands")
    rr = pp.sea_ice_area_extent(conc, grid, regions=rm)
    assert rr.extent.dims == ("region", "time") and float(rr.extent.sel(region="high")[0]) > 0


def test_sea_ice_compare_and_plots(nsidc_dir, files, grid):
    import matplotlib.pyplot as plt
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")
    mesh = xr.open_dataset(files["mesh"])
    p = os.path.join(os.path.dirname(files["mesh"]), "icemod.nc")
    synthetic.make_icemod(mesh, nyears=4, start="1998-01-01").to_netcdf(p)
    ice = pp.open_nemo(p, grid=grid)
    assert pp.seaice.find_concentration(ice) == "siconc"
    mod = pp.sea_ice_area_extent(ice.siconc, grid)
    obs = pp.load_nsidc(str(nsidc_dir))
    c = pp.compare_sea_ice(mod, obs, "extent")
    assert c.attrs["period"] == "1998-01 to 2001-12" and int(c.n_months.sel(hemisphere="north")) == 48
    assert int(c.month_max_obs.sel(hemisphere="north")) == 3 and int(c.month_min_obs.sel(hemisphere="north")) == 9
    assert float(c.corr.sel(hemisphere="north")) > 0.9
    assert np.isclose(float(c.bias.sel(hemisphere="north")),
                      float(c.mean_model.sel(hemisphere="north") - c.mean_obs.sel(hemisphere="north")))
    assert "trend_model" in c
    # identical series: perfect scores
    same = obs[["extent"]].sel(time=slice("1990", "1999"))
    c2 = pp.compare_sea_ice(same, obs, "extent")
    assert np.allclose(c2.bias, 0) and np.allclose(c2.corr, 1)
    fig, axes = pp.plot_sea_ice({"run": mod}, obs)
    assert axes.shape == (4, 3)
    fig2, ax2 = plt.subplots(2, 3)
    f, a = pp.plot_sea_ice(mod, None, variables=("extent",), axes=ax2)
    assert f is fig2
    f, a = pp.plot_sea_ice_edge(ice.siconc.isel(time=2), grid, "north")
    assert type(a.projection).__name__ == "NorthPolarStereo"
    plt.close("all")


def test_nsidc_catalog():
    src = {s.name: s for s in pp.observation_catalog(woa_variables=(), socat=(), glodap=False, nsidc=True, mld=False,
                                                     phc=False, dfe=False, pypisces_data=(), maredat=())}
    assert src["nsidc_north_daily"].url == \
        "https://noaadata.apps.nsidc.org/NOAA/G02135/north/daily/data/N_seaice_extent_daily_v4.0.csv"
    assert src["nsidc_south_daily"].url.endswith("/south/daily/data/S_seaice_extent_daily_v4.0.csv")
    assert src["nsidc_south_09"].url.endswith("/south/monthly/data/S_09_extent_v4.0.csv")
    assert not src["nsidc_north_01"].expect_netcdf and len(src) == 26


def test_download_nsidc_csv(http_root, nsidc_dir, tmp_path):
    root, base = http_root
    import shutil
    shutil.copy(nsidc_dir / "N_seaice_extent_daily_v4.0.csv", root / "N_seaice_extent_daily_v4.0.csv")
    src = [s for s in pp.nsidc_sources(hemispheres=("north",), monthly=False)]
    src[0].url = f"{base}/N_seaice_extent_daily_v4.0.csv"
    r = pp.download_observations(tmp_path / "o", sources=src, verbose=False)
    assert not r["_failed"]
    assert pp.open_nsidc_daily(r["nsidc_north_daily"]).sizes["time"] > 10000


def test_default_data_folder(http_root, nsidc_dir, tmp_path, monkeypatch):
    import shutil
    from pypisces import paths
    root, base = http_root
    assert pp.data_dir(create=False) == str(paths.repository_root() / "data")      # running from the clone
    monkeypatch.setenv("PYPISCES_DATA_DIR", str(tmp_path / "env"))
    assert pp.data_dir(create=False) == str(tmp_path / "env")
    pp.set_data_dir(tmp_path / "data")
    try:
        src = [pp.ObsSource("woa23_n00_01", f"{base}/woa23_all_n00_01.nc", "woa23/woa23_all_n00_01.nc", "WOA23")]
        r = pp.download_observations(sources=src, verbose=False)                   # no directory given
        assert r["woa23_n00_01"] == str(tmp_path / "data" / "obs" / "woa23" / "woa23_all_n00_01.nc")
        assert pp.obs_path("woa23_n00_01") == r["woa23_n00_01"]
        assert pp.open_woa("woa23_n00_01", "n").dims == ("depth", "lat", "lon")   # catalogue name
        shutil.copytree(nsidc_dir, tmp_path / "data" / "obs" / "nsidc")
        assert "extent" in pp.load_nsidc()
        assert pp.download_reccap2.__defaults__[0] is None
        assert pp.mask_path("reccap2") == str(tmp_path / "data" / "masks" / "RECCAP2_region_masks_all_v20221025.nc")
        assert pp.mask_path("meow_ppow").endswith(os.path.join("masks", "meow_ppow", "meow_ppow.shp"))
        # the versioned Arctic WWF mask is found in the repository when the data folder is elsewhere
        assert pp.mask_path("wwf_arctic", create=False).endswith(os.path.join("data", "masks", "WWF_Arctic.geojson"))
        with pytest.raises(KeyError):
            pp.obs_path("not_a_dataset")
    finally:
        pp.set_data_dir(None)


def test_versioned_wwf_arctic_mask():
    """The custom Arctic WWF mask ships with the repository and is used by default."""
    from pypisces import paths
    path = paths.repository_root() / "data" / "masks" / "WWF_Arctic.geojson"
    assert path.is_file()
    assert pp.mask_path("wwf_arctic", create=False) == str(path)


# ------------------------------------------------------------- NSIDC-0051
@pytest.fixture(scope="module")
def n51_dir(tmp_path_factory):
    from pypisces.synthetic import make_nsidc0051_like
    d = tmp_path_factory.mktemp("n51")
    make_nsidc0051_like(d, ("north", "south"), "monthly", "2006-01-01", "2010-12-31", missing=["2009-07-01"])
    make_nsidc0051_like(d, "north", "daily", "2008-02-25", "2008-03-05")
    return d


def test_nsidc0051_read(n51_dir):
    import pypisces.nsidc0051 as n51
    ds = pp.open_nsidc0051(n51_dir / "north" / "monthly", "north", "monthly")
    assert ds.siconc.shape == (60, 448, 304) and ds.attrs["crs"] == "EPSG:3411"
    assert str(ds.time.values[0])[:10] == "2006-01-15"
    assert np.isnan(ds.siconc.sel(time="2009-07").values).all() and ds.sensor.sel(time="2009-07").item() == ""
    assert set(ds.sensor.values) - {""} == {"F13", "F17"}
    assert ds.land.any() and ds.coast.any() and ds.pole_hole.any()
    v = ds.siconc.values[np.isfinite(ds.siconc.values)]
    assert v.min() >= 0 and v.max() <= 1 and np.allclose(v * 250, np.rint(v * 250), atol=1e-3)
    assert np.isnan(ds.siconc.isel(time=0).where(ds.land)).all()
    assert float(ds.lat.max()) > 89.8 and float(ds.lat.min()) < 31.5            # pole to ~31°N
    assert 7.0e13 < float(ds.area.sum()) < 8.5e13                                 # < 448*304*625 km2 (k > 1 off 70°)
    i70 = np.unravel_index(np.argmin(np.abs(ds.lat.values - 70)), ds.lat.shape)
    assert abs(float(ds.area.values[i70]) - 625e6) < 1e6                         # true scale at 70°N
    # byte decoding: 125 -> 0.5, flags
    frac, flag = n51._decode(np.array([0, 125, 250, 251, 253, 254], "uint8"))
    np.testing.assert_allclose(frac[:3], [0, 0.5, 1]) and None
    assert np.isnan(frac[3:]).all() and list(flag) == [0, 0, 0, 251, 253, 254]
    frac2, _ = n51._decode(np.array([0, 0.5, 1.0, 251 / 250]))                     # already scaled
    np.testing.assert_allclose(frac2[:3], [0, 0.5, 1]) and None
    assert np.isnan(frac2[3])
    # pole hole conventions: extent counts it, area does not
    nan_ = pp.nsidc0051_area_extent(ds)
    ice_ = pp.nsidc0051_area_extent(pp.open_nsidc0051(n51_dir / "north" / "monthly", "north", pole_hole="ice"))
    assert np.isnan(nan_.extent.sel(time="2009-07")).all()                       # missing month
    np.testing.assert_allclose(nan_.extent, ice_.extent, rtol=1e-6)
    np.testing.assert_allclose(nan_.area, ice_.area, rtol=1e-6)
    assert float((nan_.extent - pp.nsidc0051_area_extent(ds, pole_hole_in_extent=False).extent).mean()) > 0.02
    assert float(nan_.extent.sel(time="2008-03").squeeze()) > float(nan_.extent.sel(time="2008-09").squeeze()) > 0
    assert np.isclose(float(ds.pole_hole_lat.sel(time="2007-06").squeeze()), 87.2, atol=0.25)
    assert np.isclose(float(ds.pole_hole_lat.sel(time="2008-06").squeeze()), 89.18, atol=0.25)


def test_nsidc0051_daily_and_climatology(n51_dir, grid):
    d = pp.open_nsidc0051(n51_dir / "north" / "daily", "north", "daily")
    assert d.sizes["time"] == 10
    m = pp.open_nsidc0051(n51_dir / "north" / "daily", "north", "daily", monthly_means=True)
    assert list(m.n_days.values) == [5, 5] and m.attrs["frequency"] == "monthly"
    np.testing.assert_allclose(m.siconc.isel(time=0), d.siconc.sel(time="2008-02").mean("time"), atol=1e-6)
    ds = pp.open_nsidc0051(n51_dir / "south" / "monthly", "south", start="2007-01", end="2010-12")
    assert ds.sizes["time"] == 48 and ds.attrs["crs"] == "EPSG:3412"
    c = pp.nsidc0051_climatology(ds, period=(2007, 2010), stats=("mean", "std", "q90"))
    assert c.siconc_mean.dims == ("month", "y", "x") and set(c.data_vars) >= {"siconc_std", "siconc_q90",
                                                                             "ice_frequency", "n_years"}
    assert int(c.n_years.max()) == 4 and c.attrs["period"] == "2007-2010"
    sep, feb = c.ice_frequency.sel(month=9), c.ice_frequency.sel(month=2)
    assert float((sep * c.area).sum()) > float((feb * c.area).sum())               # Antarctic max in September
    np.testing.assert_allclose(c.siconc_mean.sel(month=3), ds.siconc.sel(time=ds.time.dt.month == 3).mean("time")
                               .where(c.n_years.sel(month=3) >= 2), atol=1e-6)
    # model on the observation grid
    conc = xr.DataArray(np.where(grid.lat.values < -60, 0.9, 0.0)[None], dims=("time", "y", "x"))
    mo = pp.model_on_nsidc0051(conc, grid, ds)
    assert mo.dims == ("time", "y", "x") and mo.shape[1:] == ds.siconc.shape[1:]
    assert float(mo.where(ds.lat < -65).mean()) > 0.8 and np.isnan(mo.where(ds.land)).all()
    import matplotlib.pyplot as plt
    fig, ax, _ = pp.plot_nsidc0051(c.siconc_mean.sel(month=9), coastlines=False)
    plt.close(fig)


def test_nsidc0051_download_mocked(n51_dir, tmp_path, monkeypatch):
    """download_nsidc0051 with a fake earthaccess (NASA servers not reachable in tests)."""
    import shutil, sys, types
    src = sorted((n51_dir / "north" / "monthly").glob("*.nc"))[:4]
    base = "https://data.nsidc.earthdatacloud.nasa.gov/nsidc-cumulus-prod-protected/PM/NSIDC-0051/2/"

    class G:
        def __init__(self, p):
            self.p = p

        def data_links(self, access="external"):
            return [base + self.p.name, base + self.p.name.replace(".nc", "_F17.png")]

    calls = {}
    fake = types.SimpleNamespace(
        login=lambda strategy="all", persist=False: types.SimpleNamespace(authenticated=True),
        search_data=lambda **kw: calls.setdefault("search", kw) and [G(p) for p in src],
        download=lambda urls, local_path=None, **kw: [shutil.copy(n51_dir / "north" / "monthly" / u.split("/")[-1],
                                                                  local_path) for u in urls])
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    out = pp.download_nsidc0051("north", start="2006-01-01", end="2006-12-31", directory=tmp_path, verbose=False,
                                source="earthdata")
    assert calls["search"]["short_name"] == "NSIDC-0051" and calls["search"]["version"] == "2"
    assert calls["search"]["granule_name"] == "NSIDC0051_SEAICE_PS_N25km_??????_v2.0*"
    assert [os.path.basename(p) for p in out["north"]] == [p.name for p in src]                 # .png links skipped
    assert os.path.isdir(tmp_path / "north" / "monthly")
    fake.download = lambda *a, **k: pytest.fail("existing files must not be downloaded again")
    again = pp.download_nsidc0051("north", start="2006-01-01", end="2006-12-31", directory=tmp_path, verbose=False,
                                  source="earthdata")
    assert again == out
    pp.set_data_dir(tmp_path / "data")
    try:
        r = pp.download_observations(sources=[], nsidc0051={"hemispheres": "north", "end": "2006-12-31",
                                                                         "source": "earthdata"},
                                     dry_run=True, verbose=False)
        assert r["nsidc0051_north_monthly"][0].startswith(str(tmp_path / "data" / "obs" / "nsidc0051" / "north"))
    finally:
        pp.set_data_dir(None)


def test_data_dir_config_and_move(tmp_path, monkeypatch, capsys):
    from pypisces import paths
    repo_data = str(paths.repository_root() / "data")
    assert pp.data_dir(create=False) == repo_data and paths.data_dir_source()[1] == "repository"
    # saved setting with an environment variable, expanded at each use
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    pp.set_data_dir("$SCRATCH/pp_data", persist=True)
    assert paths.read_config() == {"data_dir": "$SCRATCH/pp_data"}
    assert pp.data_dir(create=False) == str(tmp_path / "scratch" / "pp_data")
    assert paths.data_dir_source()[1].startswith("config")
    monkeypatch.setenv("SCRATCH", str(tmp_path / "other"))
    assert pp.data_dir(create=False) == str(tmp_path / "other" / "pp_data")
    monkeypatch.delenv("SCRATCH")
    with pytest.raises(ValueError, match="not set"):
        pp.data_dir()
    # priority: session > environment > config
    monkeypatch.setenv("PYPISCES_DATA_DIR", str(tmp_path / "env"))
    assert pp.data_dir(create=False) == str(tmp_path / "env")
    pp.set_data_dir(tmp_path / "session")
    try:
        assert pp.data_dir(create=False) == str(tmp_path / "session")
    finally:
        pp.set_data_dir(None)
    monkeypatch.delenv("PYPISCES_DATA_DIR")
    pp.set_data_dir(None, persist=True)
    assert paths.read_config() == {} and pp.data_dir(create=False) == repo_data
    # move: from a data folder with files to a new place, merging
    old, new = tmp_path / "old", tmp_path / "new"
    (old / "obs" / "woa23").mkdir(parents=True)
    (old / "obs" / "woa23" / "a.nc").write_bytes(b"x" * 100)
    (old / "masks").mkdir()
    (old / "masks" / "RECCAP2_region_masks_all_v20221025.nc").write_bytes(b"y" * 10)
    (new / "obs").mkdir(parents=True)
    (new / "obs" / "manifest.json").write_text("{}")
    pp.set_data_dir(old, persist=True)
    dry = pp.move_data_dir(new, dry_run=True, verbose=False)
    assert len(dry["moved"]) == 2 and (old / "obs" / "woa23" / "a.nc").exists()
    r = pp.move_data_dir(new, verbose=False)
    assert sorted(r["moved"]) == ["masks/RECCAP2_region_masks_all_v20221025.nc", "obs/woa23/a.nc"] and r["bytes"] == 110
    assert (new / "obs" / "woa23" / "a.nc").stat().st_size == 100 and (new / "obs" / "manifest.json").exists()
    assert not (old / "obs").exists()                                   # emptied folders removed
    assert pp.data_dir(create=False) == str(new) and paths.read_config()["data_dir"] == str(new)
    assert pp.mask_path("reccap2", create=False) == str(new / "masks" / "RECCAP2_region_masks_all_v20221025.nc")
    # the versioned Arctic WWF mask is still found in the repository
    assert pp.mask_path("wwf_arctic", create=False) == str(paths.repository_root() / "data" / "masks" / "WWF_Arctic.geojson")
    with pytest.raises(ValueError):
        pp.move_data_dir(new / "inside", verbose=False)
    info = pp.data_dir_info(verbose=False)
    assert info["data_dir"] == str(new) and info["size_bytes"] == 112 and info["free_bytes"] > 0
    # command line
    paths.main(["--set", str(tmp_path / "cli")])
    assert "cli" in capsys.readouterr().out and pp.data_dir(create=False) == str(tmp_path / "cli")
    paths.main(["--reset"])
    assert pp.data_dir(create=False) == repo_data


def test_natural_earth_when_available(grid, ds, tmp_path, monkeypatch):
    """Natural Earth land/coastlines used only when on disk; never downloaded at plot time."""
    import socket
    import shapefile                                 # pyshp, a cartopy dependency
    import matplotlib.pyplot as plt
    from pypisces import naturalearth as ne
    import cartopy
    monkeypatch.setitem(cartopy.config, "pre_existing_data_dir", str(tmp_path / "none"))
    monkeypatch.setitem(cartopy.config, "data_dir", str(tmp_path / "none2"))
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("network used at plot time"))
    pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="auto", scale="auto", land_color="0.6")
    pp.set_data_dir(tmp_path / "data")
    try:
        assert ne.natural_earth_available("land") == [] and ne.choose_scale("land") is None
        fig, ax, _ = pp.plot_map(ds.NO3.isel(time=0, depth=0))                  # falls back to the model land
        assert len(ax._children) >= 1 and not any(type(a).__name__ == "FeatureArtist" for a in ax._children)
        plt.close(fig)
        for scale in ("110m", "50m"):                                           # tiny fake shapefiles
            for name, kind in (("land", shapefile.POLYGON), ("coastline", shapefile.POLYLINE)):
                p = tmp_path / "data" / "cartopy" / "shapefiles" / "natural_earth" / "physical" / f"ne_{scale}_{name}"
                p.parent.mkdir(parents=True, exist_ok=True)
                with shapefile.Writer(str(p), shapeType=kind) as w:
                    w.field("name", "C")
                    pts = [[(-10, -10), (-10, 10), (10, 10), (10, -10), (-10, -10)]]
                    (w.poly if kind == shapefile.POLYGON else w.line)(pts)
                    w.record("box")
        assert ne.natural_earth_available("coastline") == ["110m", "50m"]
        assert ne.choose_scale("land") == "110m" and ne.choose_scale("land", 40) == "50m"
        assert ne.choose_scale("land", 3) == "50m" and ne.choose_scale("land", scale="10m") is None
        fig, ax, _ = pp.plot_map(ds.NO3.isel(time=0, depth=0), polar="north", lat_limit=60, coastlines=False)
        assert sum(type(a).__name__ == "FeatureArtist" for a in ax._children) == 1   # land only (default)
        assert ax.get_facecolor()[:3] == (1.0, 1.0, 1.0)            # "no data" in white, land from Natural Earth
        plt.close(fig)
        fig, ax, _ = pp.plot_map(ds.NO3.isel(time=0, depth=0), polar="north", lat_limit=60, coastlines="auto")
        assert sum(type(a).__name__ == "FeatureArtist" for a in ax._children) == 2   # land + coastlines
        plt.close(fig)
        pp.plotting.MAP_DEFAULTS.update(land="mask", coastlines=False)
        fig, ax, _ = pp.plot_map(ds.NO3.isel(time=0, depth=0))                  # forced off
        assert not any(type(a).__name__ == "FeatureArtist" for a in ax._children)
        plt.close(fig)
        assert pp.download_natural_earth(scales=("110m",), verbose=False)[("land", "110m")].endswith("ne_110m_land.shp")
    finally:
        pp.set_data_dir(None)
        pp.plotting.MAP_DEFAULTS.update(coastlines=False, land="mask")


# ------------------------------------------------------------------- MLD
def test_mixed_layer_depth_analytic():
    import gsw
    z = np.array([0.5, 5, 10, 20, 40, 60, 79, 81, 100, 150, 300, 500.])
    S = np.stack([np.where(z <= 80, 34.0, 35.0), np.full(z.shape, 34.0)])
    co = {"depth": z, "lon": ("x", [0., 0.]), "lat": ("x", [45., 45.])}
    t = xr.DataArray(np.full(S.shape, 10.0), dims=("x", "depth"), coords=co)
    s = xr.DataArray(S, dims=("x", "depth"), coords=co)
    m = pp.mixed_layer_depth(t, s, temp_kind="potential", sal_kind="practical").values
    assert 79 < m[0] < 81 and m[1] == 500.0                                   # halocline; fully mixed -> bottom
    zz = np.arange(0, 201, 5.0)                                                # d(sigma0)/dz = 0.001 kg/m4 below 10 m
    dsdS = (gsw.sigma0(35.01, 15.0) - gsw.sigma0(35.0, 15.0)) / 0.01
    sa = 35 + np.maximum(zz - 10, 0) * 0.001 / dsdS
    co = {"depth": zz, "lon": ("x", [0.]), "lat": ("x", [0.])}
    t2 = xr.DataArray(np.full((1, zz.size), 15.0), dims=("x", "depth"), coords=co)
    s2 = xr.DataArray(sa[None], dims=("x", "depth"), coords=co)
    assert abs(pp.mixed_layer_depth(t2, s2, temp_kind="conservative", sal_kind="absolute").item() - 40.0) < 0.05
    assert abs(pp.mixed_layer_depth(t2, s2, threshold=0.01, temp_kind="conservative", sal_kind="absolute").item()
               - 20.0) < 0.05
    bottom = xr.DataArray([150.0], dims="x")
    s3 = s2 * 0 + 35.0
    assert pp.mixed_layer_depth(t2, s3, temp_kind="conservative", sal_kind="absolute", bottom=bottom).item() == 150.0


def test_mld_atlases_and_comparison(grid, tmp_path):
    from pypisces import synthetic as sy
    import matplotlib.pyplot as plt
    deb = sy.make_mld_deboyer_like(tmp_path / "mld_dr003_ref10m_v2023.nc")
    d = pp.open_mld_deboyer(deb)
    assert d.mld.dims == ("month", "lat", "lon") and d.mld.shape == (12, 180, 360)
    assert float(d.mld.min()) >= 10 and "n_obs" in d and d.attrs["threshold"] == 0.03
    raw = xr.open_dataset(deb)
    assert np.isnan(d.mld.where(raw.mask == 0)).all()                                       # land (fill -99999)
    assert int(pp.open_mld_deboyer(deb, min_obs=10 ** 6).mld.count()) == 0
    for v in ("5", "7.3"):
        p = sy.make_mld_sallee_like(tmp_path / f"s{v}.mat", mat_version=v, resolution=2.0)
        inv = pp.mat_inventory(p)                       # real layout: struct MLClimato, 12 x lat x lon
        assert inv.loc["MLClimato.ML_depth", "shape"] == (12, 85, 180) and inv.loc["MLClimato.lon", "shape"] == (180,)
        sal = pp.open_mld_sallee(p)
        assert sal.attrs["source_variable"] == "MLClimato.ML_depth" and sal.mld.dims == ("month", "lat", "lon")
        assert "mld_stderror" in sal and float(sal.mld.median()) < 200          # not nbobs (counts of ~300)
        t = sy.make_mld_sallee_trend_like(tmp_path / f"t{v}.mat", mat_version=v, resolution=2.0)
        tr = pp.open_mld_sallee_trend(t, climatology=p)
        assert tr.attrs["source_variable"] == "MLtrend.ML_depth_trend" and tr.mld_trend.shape == (12, 85, 180)
        assert "mld_trend_stderror" in tr and float(tr.lat.min()) == -78
        assert pp.open_mld_sallee_trend(t, variable="ML_0_200stratif_trend", climatology=p).attrs[
            "source_variable"] == "MLtrend.ML_0_200stratif_trend"
        assert float(sal.lon.min()) < -170 and np.all(np.diff(sal.lon) > 0)                 # 0-360 -> -180..180
        expect = sy.analytic_mld(-41.0, 59.0, 3.5, deep_factor=0.9)
        assert abs(float(sal.mld.sel(month=3, lat=59, lon=-41, method="nearest")) / expect - 1) < 0.5
    with pytest.raises(ValueError, match="cannot match|pass variable"):
        pp.open_mld_sallee(p, variable=None, lon="lon", lat="lon")
    with pytest.raises(ValueError, match="not in"):
        pp.open_mld_sallee(p, variable="no_such_field")
    # model with the NEMO online MLD
    tt = pd.date_range("2000-01-15", periods=24, freq="MS")
    mm = np.stack([sy.analytic_mld(grid.lon.values, grid.lat.values, t.month + 0.5) for t in tt])
    model = xr.DataArray(mm, dims=("time", "y", "x"), coords={"time": tt}).where(grid.mask2d.values)
    ds = xr.Dataset({"mldr10_1": model, "mldr10_3": model})
    assert pp.find_model_mld(ds) == "mldr10_3"
    with pytest.warns(UserWarning, match="criterion"):
        assert pp.find_model_mld(ds[["mldr10_1"]]) == "mldr10_1"
    on, st = pp.compare_mld(model, grid, {"deboyer": d, "sallee": sal})
    assert set(st.atlas.values) == {"deboyer", "sallee"} and "max (winter)" in st.season.values
    s0 = st.sel(atlas="deboyer")
    assert float(s0.corr_log.sel(season="all months")) > 0.8 and abs(float(s0.ratio_median.sel(season="all months")) - 1) < 0.1
    assert float(st.sel(atlas="sallee", season="max (winter)").corr_log) > 0.8
    for f in (lambda: pp.plot_mld_maps(on["deboyer"], d), lambda: pp.plot_mld_zonal(on, {"deboyer": d, "sallee": sal}),
              lambda: pp.plot_mld_seasonal(on, {"deboyer": d, "sallee": sal})):
        fig, _ = f()
        plt.close(fig)
    assert [s.name for s in pp.observation_catalog(woa_variables=(), socat=(), glodap=False, nsidc=False,
                                                   pypisces_data=(), maredat=())] == \
        ["mld_deboyer_v2023", "mld_sallee2021", "mld_sallee2021_trends", "phc3_annual", "phc3_seasonal",
         "dfe_huang2022"]


def test_density_unit_conversion(grid):
    lat = np.array([-60.0, 0.0, 45.0])
    lon = np.array([0.0, 120.0])
    depth = np.array([0.0, 1000.0, 4000.0])
    co = {"depth": depth, "lat": lat, "lon": lon}
    shape = (3, 3, 2)
    t = xr.DataArray(np.full(shape, 2.0), dims=("depth", "lat", "lon"), coords=co,
                     attrs={"standard_name": "sea_water_temperature"})
    s = xr.DataArray(np.full(shape, 34.7), dims=("depth", "lat", "lon"), coords=co,
                     attrs={"standard_name": "sea_water_salinity"})
    no3 = xr.DataArray(np.full(shape, 30.0), dims=("depth", "lat", "lon"), coords=co, attrs={"units": "umol/kg"})
    rho = pp.seawater_density(t, s)
    assert 1027 < float(rho.isel(depth=0).mean()) < 1029 and 1045 < float(rho.isel(depth=2).mean()) < 1048
    assert float(pp.seawater_density(t, s, kind="potential").isel(depth=2).mean()) < 1029
    const = pp.to_model_units(no3)                                                            # default: mmol/m3
    np.testing.assert_allclose(const, 30.0 * 1.025)
    real = pp.to_model_units(no3, temp=t, sal=s)
    np.testing.assert_allclose(real, 30.0 * rho * 1e-3, rtol=1e-12)
    assert real.attrs["units"] == "mmol/m3" and "insitu" in real.attrs["unit_conversion"]
    np.testing.assert_allclose(pp.to_model_units(no3, units="mol/L", temp=t, sal=s), 30.0 * rho * 1e-9, rtol=1e-12)
    np.testing.assert_allclose(pp.woa_to_model_units(no3, temp=t, sal=s), real)               # same function
    back = pp.to_obs_units(real, density=rho)                                                 # round trip
    np.testing.assert_allclose(back, 30.0, rtol=1e-12)
    assert back.attrs["units"] == "umol/kg"
    one = no3 * 0 + 1
    np.testing.assert_allclose(pp.to_obs_units(one.assign_attrs(units="mmol m-3")), 1 / 1.025)  # 1 µmol/L
    np.testing.assert_allclose(pp.to_obs_units(one.assign_attrs(units="mol/L") * 1e-6), 1 / 1.025)
    np.testing.assert_allclose(pp.to_obs_units(one.assign_attrs(units={})), 1 / 1.025)       # default MODEL_UNITS
    np.testing.assert_allclose(pp.to_model_units(one.assign_attrs(units="umol/L")), 1)       # per volume: no density
    assert pp.to_model_units(one.assign_attrs(units="micro-equivalents_per_kilogram")).attrs["units"] == "meq/m3"
    assert pp.parse_units("µmol kg-1") == ("mass", 1e-6) and pp.parse_units("mmol.m-3") == ("volume", 1e-3)
    with pytest.raises(ValueError):
        pp.to_model_units(one.assign_attrs(units="degrees_celsius"))
    short = t.isel(depth=slice(0, 2))                                                         # T/S shallower than data
    part = pp.to_model_units(no3, temp=short, sal=s.isel(depth=slice(0, 2)))
    np.testing.assert_allclose(part.isel(depth=2), 30.0 * 1.025)                              # falls back to 1025


def test_glodap_mapped_and_derived_cache(tmp_path):
    import gsw
    import time
    from pypisces import synthetic as sy
    pp.set_data_dir(tmp_path / "data")
    try:
        files = sy.make_glodap_mapped_like(pp.obs_dir("glodap", "mapped"))
        assert len(files) == 14
        ds = pp.open_glodap_mapped()
        assert set(ds.data_vars) == set(pp.glodap_mapped.GLODAP_MAPPED_VARIABLES)
        assert ds.TCO2.dims == ("depth", "lat", "lon") and ds.depth.size == 33 and float(ds.depth[-1]) == 5500
        assert float(ds.lon.min()) == -179.5 and np.all(np.diff(ds.lon) > 0)                      # 20.5-379.5 wrapped
        assert "TCO2_error" in pp.open_glodap_mapped(errors=True)
        m = pp.glodap_mapped_in_model_units(verbose=False)
        i = dict(depth=29, lat=60, lon=100)
        lat, lon = float(ds.lat[i["lat"]]), float(ds.lon[i["lon"]])
        p = gsw.p_from_z(-float(ds.depth[i["depth"]]), lat)
        sa = gsw.SA_from_SP(float(ds.salinity[i]), p, lon, lat)
        rho = gsw.rho(sa, gsw.CT_from_t(sa, float(ds.temperature[i]), p), p)
        assert abs(float(m.density[i]) - rho) < 1e-3
        for v in ("TCO2", "PI_TCO2", "Cant", "TAlk", "NO3", "PO4", "silicate", "oxygen"):
            np.testing.assert_allclose(float(m[v][i]), float(ds[v][i]) * rho * 1e-3, rtol=1e-6)
        assert m.TAlk.attrs["units"] == "meq/m3" and m.NO3.attrs["units"] == "mmol/m3"
        mol = pp.glodap_mapped_in_model_units(units="mol/L", verbose=False)
        np.testing.assert_allclose(float(mol.NO3[i]), float(ds.NO3[i]) * rho * 1e-9, rtol=1e-6)
        assert mol.TAlk.attrs["units"] == "eq/L"
        for v in ("pHtsinsitutp", "pHts25p0", "OmegaA", "OmegaC", "temperature", "salinity"):
            assert bool((m[v] == ds[v]).all()) or bool((m[v].fillna(-1) == ds[v].fillna(-1)).all())
        pot = pp.glodap_mapped_in_model_units(density_kind="potential", verbose=False)
        assert float(pot.density[i]) < float(m.density[i]) - 15                                   # no pressure effect
        cache = pp.derived_path("glodap_v2_2016b_mapped_mmolm3_insitu")
        t0 = os.path.getmtime(cache)
        pp.glodap_mapped_in_model_units(verbose=False)                                           # read back
        assert os.path.getmtime(cache) == t0
        time.sleep(1.1)
        os.utime(files[0])                                                                        # newer source
        pp.glodap_mapped_in_model_units(verbose=False)
        assert os.path.getmtime(cache) > t0
        sub = pp.glodap_mapped_in_model_units(variables=["NO3"], verbose=False)                   # other params
        assert "NO3" in sub and "TCO2" not in sub
        assert len(pp.clear_derived("glodap*")) == 3 and not os.path.exists(cache)
        # generic cache with a DataArray
        calls = []
        f = lambda: (calls.append(1), xr.DataArray([1.0, 2.0], dims="x", name="a"))[1]
        a = pp.cached("test_a", f, params={"k": 1}, verbose=False)
        b = pp.cached("test_a", f, params={"k": 1}, verbose=False)
        assert isinstance(b, xr.DataArray) and b.name == "a" and len(calls) == 1
        pp.cached("test_a", f, params={"k": 2}, verbose=False)
        assert len(calls) == 2
        pp.cached("test_a", f, params={"k": 2}, cache=False)
        assert len(calls) == 3
        e = sy.make_glodap_mapped_like(tmp_path / "erddap", layout="erddap")                     # ERDDAP layout
        d2 = pp.open_glodap_mapped(tmp_path / "erddap", variables=["NO3", "temperature"])
        assert d2.NO3.dims == ("depth", "lat", "lon") and float(d2.depth[-1]) == 5500
    finally:
        pp.set_data_dir(None)


def test_woa_in_model_units_cached(tmp_path):
    from pypisces import synthetic as sy
    pp.set_data_dir(tmp_path / "data")
    try:
        for v, bias in (("n", 2.0), ("t", 1.0), ("s", 1.0)):
            os.makedirs(os.path.dirname(pp.obs_path(f"woa23_{v}00_01")), exist_ok=True)
            sy.make_woa(v, bias=bias).to_netcdf(pp.obs_path(f"woa23_{v}00_01"))
        a = pp.woa_in_model_units("n", verbose=False)
        assert a.attrs["units"] == "mmol/m3" and os.path.exists(pp.derived_path("woa23_n00_01_mmolm3_insitu"))
        n = pp.open_woa("woa23_n00_01", "n")
        rho = pp.seawater_density(pp.open_woa("woa23_t00_01", "t"), pp.open_woa("woa23_s00_01", "s"))
        np.testing.assert_allclose(a.values, (n * rho.fillna(1025) * 1e-3).values, rtol=1e-6)
        with pytest.raises(FileNotFoundError):
            pp.woa_in_model_units("p")
    finally:
        pp.set_data_dir(None)


# ----------------------------------------------------- Chau et al. (2022)
def test_chau2022(grid, tmp_path, monkeypatch):
    import sys
    import types
    import matplotlib.pyplot as plt
    from pypisces import synthetic as sy
    from pypisces import chau2022 as ch
    d = tmp_path / "chau"
    sy.make_chau2022_like(d / "chau2022_my_a.nc", "2000-01", "2001-12", resolution=2.0)
    sy.make_chau2022_like(d / "chau2022_nrt_a.nc", "2001-07", "2002-06", resolution=2.0, kind="nrt", seed=3)
    obs = pp.open_chau2022(d)
    assert obs.sizes["time"] == 30 and obs.spco2.dims == ("time", "lat", "lon")
    my = xr.open_dataset(d / "chau2022_my_a.nc").fgco2.sel(time="2001-09")
    np.testing.assert_allclose(obs.fgco2.sel(time="2001-09").values, my.values)                # overlap: multi-year kept
    assert obs.fgco2.attrs["units"] == "mol m-2 yr-1" and obs.attrs["fgco2_sign"] == "positive into the ocean"
    c = pp.open_chau2022(d, coarsen=3, variables=["spco2"])
    assert c.spco2.shape[1:] == (30, 60) and set(c.data_vars) == {"spco2", "spco2_uncertainty"}
    # units and sign
    one = xr.DataArray(1.0)
    assert float(pp.to_chau_units(one.assign_attrs(units="Pa"), "spco2")) == pytest.approx(9.8692, rel=1e-4)
    assert float(pp.to_chau_units(one.assign_attrs(units="mol/m2/s"), "fgco2")) == pytest.approx(31557600)
    assert float(pp.to_chau_units(one.assign_attrs(units="kg m-2 s-1"), "fgco2")) == pytest.approx(31557600 / 0.012011)
    assert float(pp.to_chau_units(one.assign_attrs(units="mol m-2 yr-1"), "fgco2", positive="out_of_ocean")) == -1
    with pytest.raises(ValueError):
        pp.to_chau_units(one.assign_attrs(units="furlong"), "fgco2")
    # budgets: uniform 1 mol C m-2 yr-1 over the ocean
    unit = xr.DataArray(np.ones((2,) + grid.lat.shape), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2000-01-15", periods=2, freq="MS")}).where(grid.mask2d.values)
    b = pp.co2_flux_budget(unit, grid)
    expect = float((grid.area * grid.mask2d).sum()) * 0.012011e-12
    assert float(b.flux.sel(region="global").isel(time=0)) == pytest.approx(expect, rel=1e-9)
    parts = b.flux.sel(region=["north of 30°N", "tropics 30°S-30°N", "south of 30°S"]).sum("region")
    np.testing.assert_allclose(parts, b.flux.sel(region="global"), rtol=1e-9)
    bo = pp.co2_flux_budget(obs.fgco2)
    assert 1 < float(bo.flux.sel(region="global").mean()) < 8
    # model comparison
    diad = sy.make_diad_co2(_mesh_like(grid), start="2000-01-01", nyears=3)
    model = pp.to_chau_units(diad.Cflx.rename(time_counter="time"), "fgco2")
    pco2 = pp.to_chau_units(diad.pCO2sea.rename(time_counter="time"), "spco2")
    assert pp.find_model_carbon(diad, "fgco2") == "Cflx" and pp.find_model_carbon(diad, "spco2") == "pCO2sea"
    on, st = pp.compare_surface_carbon(pco2, grid, obs.spco2)
    assert st.attrs["months"].endswith("(30)") and float(st.corr.sel(component="space")) > 0.9
    fig, _ = pp.plot_co2_flux_budget(pp.co2_flux_budget(model, grid), bo)
    plt.close(fig)
    # download through the Copernicus Marine toolbox (mocked)
    calls = []
    fake = types.SimpleNamespace(subset=lambda **kw: calls.append(kw) or types.SimpleNamespace(
        file_path=os.path.join(kw["output_directory"], kw["output_filename"])))
    monkeypatch.setitem(sys.modules, "copernicusmarine", fake)
    out = pp.download_chau2022(directory=tmp_path / "dl", verbose=False)
    assert [c["dataset_id"] for c in calls] == [ch.DATASETS["my"], ch.DATASETS["nrt"]]
    assert set(calls[0]["variables"]) == {"spco2", "fgco2", "spco2_uncertainty", "fgco2_uncertainty"}
    assert calls[0]["start_datetime"] == "1985-01-01" and calls[1]["start_datetime"] is None
    assert out["my"].endswith("chau2022_my_fgco2_spco2_198501-latest.nc")


def _mesh_like(grid):
    """Minimal mesh-mask-like Dataset of a test grid for the synthetic generators."""
    return xr.Dataset({"glamt": (("t", "y", "x"), grid.lon.values[None]), "gphit": (("t", "y", "x"), grid.lat.values[None]),
                       "tmask": (("t", "z", "y", "x"), grid.mask2d.values[None, None].astype("i1"))})


# --------------------------------------------------------------- match-ups
def test_matchup_exact_and_rejections(grid):
    z = grid.ds.depth.values
    times = pd.date_range("2000-01-01", periods=24, freq="MS") + pd.Timedelta(days=14)
    tm = grid.ds.tmask.values
    vals = (0.01 * z[None, :, None, None] + np.arange(24)[:, None, None, None]) * np.ones((1, 1) + grid.lat.shape)
    model = xr.DataArray(np.where(tm[None], vals, np.nan), dims=("time", "depth", "y", "x"),
                         coords={"time": times, "depth": z}, name="X", attrs={"units": "u"})
    rng = np.random.default_rng(0)
    n = 20000
    jj, ii = rng.integers(0, grid.lat.shape[0], n), rng.integers(0, grid.lat.shape[1], n)
    lon, lat = grid.lon.values[jj, ii], grid.lat.values[jj, ii]
    dep = rng.uniform(0, 5500, n)
    t = times[rng.integers(0, 24, n)] + pd.to_timedelta(rng.uniform(-10, 10, n), "D")
    for m in (model, model.chunk({"time": 1})):                      # in memory and lazy: same result
        df = pp.matchup(m, grid, lon, lat, dep, t, obs=dep)
        ok = df.reason == ""
        kb = grid.ds.tmask.values.sum(0)[df.j, df.i] - 1
        expect = np.clip(np.minimum(dep, z[kb]), z[0], None) * 0.01 + df.tidx.values
        assert ok.sum() > 0.3 * n
        np.testing.assert_allclose(df.model[ok], expect[ok], atol=1e-9)
    floor = grid.bathymetry.values[df.j, df.i]
    assert (df.reason[dep > floor + 1e-6].isin(["below sea floor", "too far"])).all()
    assert set(df.reason.unique()) <= {"", "too far", "below sea floor"}
    # time tolerance, missing time, nearest vertical, surface field, month climatology
    one = pp.matchup(model, grid, lon[:5], lat[:5], np.full(5, 12.0), [pd.Timestamp("1990-01-01")] * 5)
    assert one.reason.isin(["no model time", "too far"]).all() and (one.reason == "no model time").any()
    assert one.model.isna().all()
    near = pp.matchup(model, grid, lon, lat, dep, t, vertical="nearest")
    okn = near.reason == ""
    np.testing.assert_allclose(near.model[okn], z[near.k[okn]] * 0.01 + near.tidx[okn])
    clim = model.groupby("time.month").mean("time")
    mc = pp.matchup(clim, grid, lon, lat, dep, t)
    assert (mc.reason == df.reason).mean() > 0.99
    surf = pp.matchup(model.isel(depth=0), grid, lon, lat, time=t)
    np.testing.assert_allclose(surf.model[surf.reason == ""], z[0] * 0.01 + surf.tidx[surf.reason == ""])
    with pytest.raises(ValueError, match="depth"):
        pp.matchup(model, grid, lon, lat, time=t)
    with pytest.raises(ValueError, match="time"):
        pp.matchup(model, grid, lon, lat, dep)
    # DataFrame input, extra columns, aggregation per model cell
    tab = pd.DataFrame({"x": lon, "y": lat, "z": dep, "when": t, "v": dep * 0.01, "id": np.arange(n)})
    d2 = pp.matchup(model, grid, "x", "y", "z", "when", obs="v", data=tab, keep="id")
    assert list(d2["id"][:3]) == [0, 1, 2] and d2.attrs["n_input"] == n
    dup = pd.concat([tab.iloc[:50]] * 3)
    ag = pp.matchup(model, grid, "x", "y", "z", "when", obs="v", data=dup, aggregate="cell")
    assert ag.n_obs.max() >= 3 and len(ag) <= 50 and (ag.reason == "").all()
    # regular grid
    reg = xr.DataArray(np.where(np.arange(18)[None, :, None] > -1, 1.0, 0) * (np.arange(5)[:, None, None] + 0.0)
                       * np.ones((5, 18, 36)), dims=("depth", "lat", "lon"),
                       coords={"depth": [0.0, 10, 20, 50, 100], "lat": np.arange(-85, 90, 10.0),
                               "lon": np.arange(-175, 180, 10.0)})
    r = pp.matchup(reg, None, [0.0, 10.0], [0.0, 10.0], [15.0, 300.0])
    assert r.model[0] == pytest.approx(1.5) and r.reason[1] == "below sea floor"


def test_matchup_stats_and_plot():
    import matplotlib.pyplot as plt
    from scipy import stats as ss
    rng = np.random.default_rng(3)
    x = rng.lognormal(1, 1, 3000)
    y = x * np.exp(0.3 * rng.standard_normal(3000))
    st = pp.matchup_stats(y, x)
    r, pv = ss.pearsonr(x, y)
    assert st["n"] == 3000 and st["pearson_r"] == pytest.approx(r) and st["pearson_p"] == pytest.approx(pv)
    assert st["bias"] == pytest.approx(np.mean(y - x)) and st["rmse"] == pytest.approx(np.sqrt(np.mean((y - x) ** 2)))
    assert st["spearman_rho"] == pytest.approx(ss.spearmanr(x, y)[0])
    lg = pp.matchup_stats(y, x, log=True)
    assert lg["pearson_r"] == pytest.approx(ss.pearsonr(np.log10(x), np.log10(y))[0])
    assert abs(lg["bias"]) < 0.02 and lg["ratio_geomean"] == pytest.approx(10 ** lg["bias"])
    assert 0.9 < lg["rma_slope"] < 1.1 and 0.9 < lg["within_factor_2"] < 1
    yy = np.r_[y, -1.0, np.nan]
    xx = np.r_[x, 2.0, 1.0]
    assert pp.matchup_stats(yy, xx, log=True)["n"] == 3000 and pp.matchup_stats(yy, xx)["n"] == 3001
    df = pd.DataFrame({"obs": x, "model": y, "reason": "", "depth": rng.uniform(0, 100, 3000)})
    df.loc[:9, "reason"] = "too far"
    assert pp.matchup_stats(df)["n"] == 2990
    for log, kw in ((False, {}), (True, {"color_by": "depth"}), (True, {"kind": "hexbin"})):
        fig, ax, s = pp.plot_matchup(df, log=log, **kw)
        assert s["n"] == 2990 and ax.get_xscale() == ("log" if log else "linear")
        plt.close(fig)
    fig, ax, s = pp.plot_matchup(model=y, obs=x, regression="ols")
    plt.close(fig)


def test_download_existing_and_no_check_certificate(tmp_path):
    """Existing files are not downloaded again; a TLS failure is retried without certificate check."""
    import http.server, ssl, subprocess, threading, functools, warnings
    from pypisces.observations import download_file, DownloadError
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    r = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out",
                        str(cert), "-days", "1", "-subj", "/CN=127.0.0.1"], capture_output=True)
    if r.returncode != 0:
        pytest.skip("openssl not available")
    www = tmp_path / "www"
    www.mkdir()
    (www / "a.bin").write_bytes(os.urandom(3000))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(www))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert), str(key))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"https://127.0.0.1:{srv.server_address[1]}/a.bin"
    try:
        with warnings.catch_warnings():                                               # default: no check, no warning
            warnings.simplefilter("error")
            out = download_file(url, str(tmp_path / "d.bin"), expect_netcdf=False, progress=False, retries=1)
        assert os.path.getsize(out[0]) == 3000
        with pytest.raises(DownloadError, match="CERTIFICATE|certificate"):            # check on request
            download_file(url, str(tmp_path / "x.bin"), expect_netcdf=False, progress=False, retries=1,
                          check_certificate=True, no_check_certificate_fallback=False)
        with pytest.warns(UserWarning, match="no-check-certificate"):                 # check on, then fallback
            out = download_file(url, str(tmp_path / "x.bin"), expect_netcdf=False, progress=False, retries=1,
                                check_certificate=True)
        assert os.path.getsize(out[0]) == 3000
        (tmp_path / "x.bin").write_bytes(b"kept")                                      # already there: not replaced
        assert download_file(url, str(tmp_path / "x.bin"), expect_netcdf=False, progress=False) == [str(tmp_path / "x.bin")]
        assert (tmp_path / "x.bin").read_bytes() == b"kept"
        download_file(url, str(tmp_path / "x.bin"), expect_netcdf=False, progress=False, overwrite=True,
                      check_certificate=False)
        assert os.path.getsize(tmp_path / "x.bin") == 3000
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                             # 404: no second attempt
            with pytest.raises(DownloadError, match="404"):
                download_file(url.replace("a.bin", "none.bin"), str(tmp_path / "n.bin"), expect_netcdf=False,
                              progress=False, retries=1, check_certificate=False)
        src = [pp.ObsSource("a", url, "sub/a.bin", "test", expect_netcdf=False)]
        res = pp.download_observations(tmp_path / "obs", sources=src, verbose=False)
        assert os.path.getsize(res["a"]) == 3000 and not res["_failed"]
        res = pp.download_observations(tmp_path / "obs2", sources=src, check_certificate=True, verbose=False,
                                       keep_going=True)
        assert os.path.getsize(res["a"]) == 3000                                        # via the fallback
        # Natural Earth zips go through the same downloader (no certificate check)
        import zipfile
        from pypisces import naturalearth as ne
        with zipfile.ZipFile(www / "ne_110m_land.zip", "w") as z:
            for ext in ("shp", "shx", "dbf"):
                z.writestr(f"ne_110m_land.{ext}", b"x")
        old_url = ne.NE_URL
        ne.NE_URL = f"https://127.0.0.1:{srv.server_address[1]}/ne_{{scale}}_{{name}}.zip"
        try:
            got = pp.download_natural_earth(scales=("110m",), layers=("land",), directory=tmp_path / "ne", verbose=False)
        finally:
            ne.NE_URL = old_url
        assert os.path.isfile(got[("land", "110m")]) and got[("land", "110m")].endswith("physical/ne_110m_land.shp")
    finally:
        srv.shutdown()


def test_datasets_yaml_and_status(tmp_path, monkeypatch):
    from pypisces import datasets
    m = pp.model_files("/scratch/run42", "ORCA1", "5d")
    assert m["ptrc"] == "/scratch/run42/ORCA1_5d_*_ptrc_T.nc" and m["mesh"] == "/scratch/run42/mesh_mask.nc"
    assert pp.model_files("/r", ptrc="/x/*.nc")["ptrc"] == "/x/*.nc"
    mm = pp.model_files("/r", mesh="/meshes/ORCA2_mesh_mask.nc")
    assert mm["mesh"] == "/meshes/ORCA2_mesh_mask.nc" and mm["ptrc"] == "/r/ORCA2_1m_*_ptrc_T.nc"
    pp.set_data_dir(tmp_path / "data")
    try:
        o = pp.obs_files()
        assert o["woa_A"] == pp.obs_path("woa23_A00_01") and o["woa_A"].endswith("woa23_all_A00_01.nc")
        assert set(o["woa_monthly"]) == set("tsonpiA") and len(o["woa_monthly"]["i"]) == 12
        assert o["woa_monthly"]["p"][4] == pp.obs_path("woa23_p05_01")
        assert o["glodap_mapped"] == os.path.join(pp.obs_dir(create=False), "glodap", "mapped")
        d = pp.download_settings()
        assert d["woa_variables"] == ("t", "s", "o", "n", "p", "i", "A") and d["mld"] is True
        assert d["woa_periods"] == ("annual", "seasonal", "monthly")
        st = pp.observation_status()
        assert len(st) == 7 * 17 + 26 + 2 + 3 + 1 + 3 + 13 + 3 + 1 and (st.status == "to download").all()
        # WOA; NSIDC; ...; MLD: 3; PHC 2 + dFe 1; data repository: 13 files (with RAPID, CO2 fluxes) + 3 MAREDAT groups
        assert st.set_index("name").loc["woa23_A14_01"].description == "WOA23 AOU, spring (Apr-Jun), 1.00°"
        assert o["woa_seasonal"]["n"] == [pp.obs_path(f"woa23_n{c}_01") for c in ("13", "14", "15", "16")]
        os.makedirs(os.path.dirname(pp.obs_path("woa23_p00_01")), exist_ok=True)
        open(pp.obs_path("woa23_p00_01"), "wb").write(b"x" * 2000)
        from pypisces import synthetic as sy
        sy.make_glodap_mapped_like(pp.obs_dir("glodap", "mapped"))
        st = pp.observation_status()
        row = st.set_index("name").loc["woa23_p00_01"]
        assert row.status == "present" and row.size_MB == 0.0
        gm = st.set_index("name").loc["glodap_v2_2016b_mapped"]
        assert gm.status == "present" and "14 files" in gm.file
        # user override, merged over the packaged file
        user = tmp_path / "datasets.yaml"
        user.write_text("model:\n  ptrc: '{run}/OUT/{config}_{freq}_*_ptrc_T.nc'\n"
                        "observations:\n  mld_deboyer: {name: mld_deboyer_v2022}\n"
                        "download:\n  woa_variables: [t, s]\n")
        monkeypatch.setenv("PYPISCES_DATASETS", str(user))
        assert pp.model_files("/r")["ptrc"] == "/r/OUT/ORCA2_1m_*_ptrc_T.nc" and pp.model_files("/r")["diad"].endswith("diad_T.nc")
        assert pp.obs_files()["mld_deboyer"] == pp.obs_path("mld_deboyer_v2022")
        assert pp.download_settings()["woa_variables"] == ("t", "s") and pp.download_settings()["mld"] is True
    finally:
        pp.set_data_dir(None)
    # synthetic stand-ins have the same keys
    import inspect
    src = inspect.getsource(sy.tutorial_files)
    for k in ("mesh", "ptrc", "diad", "gridT", "gridU", "gridV", "icemod", "ssh", "woa_n", "socat", "glodap",
              "glodap_mapped", "mld_deboyer", "mld_sallee", "nsidc", "nsidc0051", "chau2022", "altimetry"):
        assert f'"{k}"' in src and (k in pp.model_files("/r") or k in o)


def test_meow_ppow_shapefile_checked_before_download(tmp_path, monkeypatch, grid, capsys):
    import json
    from pypisces import observations, regions
    feats = json.load(open(_fake_meow_ppow(tmp_path / "fake.geojson")))["features"]
    calls = []
    monkeypatch.setattr(regions.download, "_fetch_wcmc036", lambda *a, **k: calls.append(1) or feats)
    monkeypatch.setattr(regions.download, "download_reccap2", lambda *a, **k: "reccap2.nc")
    old = pp.paths._override
    pp.set_data_dir(tmp_path / "data")
    masks = tmp_path / "data" / "masks"
    try:
        assert pp.mask_status().loc["meow_ppow", "status"] == "to download"
        out = pp.download_masks()
        assert sorted(out) == ["meow_ppow", "reccap2", "wwf_arctic"] and len(calls) == 1
        assert out["meow_ppow"].endswith(os.path.join("masks", "meow_ppow", "meow_ppow.shp"))
        types = regions._feature_types(out["meow_ppow"])
        assert types == {"PPOW": 3, "MEOW": 1}                          # one file, both kinds
        g, props, crs = regions._read_shapefile_pyshp(out["meow_ppow"])
        assert crs is None and all(x.area > 0 for x in g)
        prov = pp.ppow_masks(grid)
        assert "Equatorial Pacific" in prov.regions and "Bahamian" not in prov.regions
        assert pp.meow_masks(grid).regions == ["Bahamian"]
        # already there: nothing downloaded, nothing printed
        capsys.readouterr()
        assert pp.download_masks()["meow_ppow"] == out["meow_ppow"] and len(calls) == 1
        assert "download" not in capsys.readouterr().out
        assert pp.mask_status().loc["meow_ppow", "status"] == "present"
        # layout of pypisces <= 0.22: the combined shapefile in meow/ (any name) is moved, not downloaded
        stem = masks / "meow_ppow" / "meow_ppow"
        (masks / "meow").mkdir()
        (masks / "ppow").mkdir()
        for f in (masks / "meow_ppow").iterdir():
            f.rename(masks / "meow" / f.name.replace("meow_ppow", "Marine_Ecoregions_Of_the_World__MEOW_"))
        out = pp.download_masks()
        assert len(calls) == 1 and out["meow_ppow"] == str(masks / "meow_ppow" / "Marine_Ecoregions_Of_the_World__MEOW_.shp")
        assert not os.listdir(masks / "meow") and not (masks / "ppow").exists()
        # legacy combined GeoJSON: converted without download
        for f in (masks / "meow_ppow").iterdir():
            f.unlink()
        json.dump({"type": "FeatureCollection", "features": feats}, open(masks / "meow_ppow.geojson", "w"))
        assert pp.download_masks()["meow_ppow"] == str(stem) + ".shp" and len(calls) == 1
        assert not (masks / "meow_ppow.geojson").exists()
        # server unreachable and nothing on disk: entry None, message says where to copy the file
        for f in (masks / "meow_ppow").iterdir():
            f.unlink()

        def down(*a, **k):
            raise OSError("unreachable")
        monkeypatch.setattr(regions.download, "_fetch_wcmc036", down)
        assert pp.download_masks()["meow_ppow"] is None
        with pytest.raises(observations.DownloadError, match="Copy the MEOW/PPOW shapefile"):
            pp.download_meow_ppow()
    finally:
        pp.set_data_dir(old)


def test_wcmc036_paged_download_progress(tmp_path, monkeypatch, capsys):
    import io, json, urllib.parse
    from pypisces import regions
    feats = json.load(open(_fake_meow_ppow(tmp_path / "fake.geojson")))["features"] * 7   # 28 features
    seen, fail = [], [True]

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(u, timeout=None, context=None):
        q = dict(urllib.parse.parse_qsl(u.split("?", 1)[1]))
        seen.append(q)
        if q.get("returnCountOnly"):
            return Resp(json.dumps({"count": len(feats)}).encode())
        if q["resultOffset"] == "10" and fail[0]:           # one dropped connection: retried
            fail[0] = False
            raise ConnectionResetError("reset")
        o, n = int(q["resultOffset"]), int(q["resultRecordCount"])
        return Resp(json.dumps({"type": "FeatureCollection", "features": feats[o:o + n]}).encode())
    monkeypatch.setattr(regions.download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = regions._fetch_wcmc036(page_size=10)
    assert len(out) == 28
    pages = [q for q in seen if "resultOffset" in q]
    assert pages[0]["maxAllowableOffset"] == "0.01" and pages[0]["geometryPrecision"] == "5"
    text = capsys.readouterr().out
    assert "28/28 polygons" in text and "retrying" in text and "28 polygons downloaded" in text
    regions._fetch_wcmc036(page_size=10, simplify=None, verbose=False)
    assert "maxAllowableOffset" not in seen[-1]


def test_find_model_ts_names():
    d = ("time", "depth", "y", "x")
    z = np.zeros((1, 2, 2, 2))
    for t, s in (("votemper", "vosaline"), ("thetao", "so"), ("toce", "soce")):
        ds = xr.Dataset({t: (d, z), s: (d, z), "tos": (d[:1] + d[2:], z[:, 0]), "sos": (d[:1] + d[2:], z[:, 0])})
        assert pp.find_model_ts(ds) == (t, s)
    ds = xr.Dataset({"tos": (("y", "x"), z[0, 0]), "sos": (("y", "x"), z[0, 0])})
    assert pp.find_model_ts(ds) == ("tos", "sos")                       # surface only
    ds = xr.Dataset({"my_t": (d, z, {"standard_name": "sea_water_conservative_temperature"}),
                     "my_s": (d, z, {"standard_name": "sea_water_absolute_salinity"})})
    assert pp.find_model_ts(ds) == ("my_t", "my_s")                     # by standard_name
    with pytest.raises(KeyError, match="salinity"):
        pp.find_model_ts(xr.Dataset({"thetao": (d, z)}))


def test_polygons_any_longitude_convention():
    import shapely.geometry as sg
    lon1, lat1 = np.arange(-179.5, 180, 1.0), np.arange(-59.5, 60, 1.0)
    target = xr.Dataset(coords={"lon": lon1, "lat": lat1})
    lon, lat = np.meshgrid(lon1, lat1)
    cases = {"0-360 band": sg.box(0, -10, 360, 10),            # whole latitude band given in [0, 360]
             "-180-180 band": sg.box(-180, 20, 180, 30),
             "Pacific 0-360": sg.box(150, 40, 250, 50),         # crosses the dateline in [0, 360]
             "Pacific <-180": sg.box(-210, -30, -110, -20),     # crosses it on the other side
             "wide 20-380": sg.box(20, -50, 380, -40)}          # wraps the globe starting at 20E
    m = pp.RegionMask.from_polygons(list(cases.values()), list(cases), target, fill_coast=False)
    for name, geom in cases.items():
        got = (m.mask(name)).values
        minx, miny, maxx, maxy = geom.bounds
        want = (lat > miny) & (lat < maxy) & (((lon - minx) % 360 < (maxx - minx)) | (maxx - minx >= 360))
        assert (got == want).all(), name


def test_taylor_with_dask_inputs():
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(1)
    ref = xr.DataArray(rng.normal(size=(5, 20, 30)), dims=("depth", "lat", "lon"),
                       coords={"depth": np.arange(5.0), "lat": np.linspace(-60, 60, 20), "lon": np.linspace(0, 350, 30)})
    mod = (ref + 0.3 * rng.normal(size=ref.shape)).chunk({"depth": 1})
    st = pp.taylor_stats(mod, ref.chunk({"depth": 2}), weights="area")
    assert not any(isinstance(st[v].data, type(mod.data)) for v in st)   # computed, not lazy
    assert st.to_pandas()["corr"] > 0.9                                   # 0-d to_pandas uses .item()
    fig, dia, stats = pp.taylor_diagram({"A": mod, "B": mod * 1.2}, ref.chunk({"depth": 1}))


def test_to_mol_m3_any_units():
    x = xr.DataArray([200.0], attrs={"units": "mmol/m3"})
    np.testing.assert_allclose(pp.to_mol_m3(x), 0.2)
    np.testing.assert_allclose(pp.to_mol_m3((x * 1e-6).assign_attrs(units="mol/L")), 0.2)
    np.testing.assert_allclose(pp.to_mol_m3(xr.DataArray([200.0])), 0.2)          # no units: MODEL_UNITS
    assert pp.to_mol_m3(x).attrs["units"] == "mol/m3"
    assert pp.to_mol_m3(x.assign_attrs(units="meq/m3")).attrs["units"] == "eq/m3"


def test_region_where_keeps_data_coords(grid):
    wwf = pp.wwf_arctic_masks(target=grid)
    da = xr.DataArray(np.ones(grid.lon.shape), dims=("y", "x"),
                      coords={"lon": grid.lon.astype("float32"), "lat": grid.lat.astype("float32")})  # as in real files
    out = wwf.where(da)
    assert "lon" in out.coords and out.lon.dtype == np.float32 and int(out.notnull().sum()) > 0
    assert "lon" in grid.wet(da).coords


def test_meridional_plot_cropped_to_region(grid, ds):
    import matplotlib
    matplotlib.use("Agg")
    clim = ds.NO3.mean("time")
    eqpac = grid.region_mask(lon_min=120, lon_max=-70, lat_min=-10, lat_max=10)
    mm = pp.meridional_mean(clim, grid, dlon=2, region=eqpac, lon0=0)
    has = mm.notnull().any("depth")
    xs = mm.lon.values[has.values]
    _, ax, _ = pp.plot_meridional_mean(mm)
    lo, hi = ax.get_xlim()
    pad = 0.03 * (xs.max() - xs.min()) + 2                       # margin + half a bin
    assert xs.min() - pad <= lo <= xs.min() and xs.max() <= hi <= xs.max() + pad
    assert xs.min() >= 118 and xs.max() <= 292                    # inside the 120-290E region
    _, ax, _ = pp.plot_meridional_mean(mm, crop=False)
    assert ax.get_xlim()[1] - ax.get_xlim()[0] > 300


def test_compare_sea_ice_submonthly_and_duplicates(capsys):
    t = pd.date_range("2000-01-03", "2003-12-28", freq="5D")
    cyc = np.sin(2 * np.pi * t.dayofyear.values / 365)
    si = xr.Dataset({"extent": (("hemisphere", "time"), np.vstack([10 + cyc, 12 - cyc]))},
                    coords={"time": t, "hemisphere": ["north", "south"]})
    tm = pd.date_range("1990-01-01", "2010-12-01", freq="MS") + pd.Timedelta(days=14)
    oc = np.sin(2 * np.pi * tm.month.values / 12)
    obs = xr.Dataset({"extent": (("hemisphere", "time"), np.vstack([10 + oc, 12 - oc]))},
                     coords={"time": tm, "hemisphere": ["north", "south"]})
    c = pp.compare_sea_ice(si, obs, "extent")                          # 5-day model output
    assert int(c["n_months"].sel(hemisphere="north")) == 48 and "months" in capsys.readouterr().out
    dup = xr.concat([si.isel(time=slice(0, 150)), si.isel(time=slice(100, None))], "time")   # overlapping files
    c2 = pp.compare_sea_ice(dup, obs, "extent")
    assert int(c2["n_months"].sel(hemisphere="north")) == 48 and "repeated" in capsys.readouterr().out


def test_sallee_reader_reports_variable_and_flags_constant_field(tmp_path, capsys):
    import scipy.io as sio
    lon, lat = np.arange(-179.5, 180, 2.0), np.arange(-89.5, 90, 2.0)
    good = np.random.default_rng(0).uniform(10, 300, (lon.size, lat.size, 12))
    sio.savemat(tmp_path / "s.mat", {"lon": lon, "lat": lat, "mld": np.full_like(good, 500.0), "mld_clim_x": good})
    inv = pp.mat_inventory(tmp_path / "s.mat")
    assert inv.loc["mld", "most_frequent_pct"] == 100 and inv.loc["mld", "most_frequent"] == 500
    pp.open_mld_sallee(tmp_path / "s.mat", cache=False)
    out = capsys.readouterr().out
    assert "variable 'mld'" in out and "WARNING" in out and "mld_clim_x" in out
    ds = pp.open_mld_sallee(tmp_path / "s.mat", variable="mld_clim_x", cache=False)
    assert "WARNING" not in capsys.readouterr().out and 100 < float(ds.mld.median()) < 200




def test_variable_missing_from_some_files(files, grid, tmp_path, capsys):
    import glob
    src = xr.open_dataset(sorted(glob.glob(files["ptrc"]))[0])
    t = src.sizes["time_counter"]
    src.isel(time_counter=slice(0, t // 2)).to_netcdf(tmp_path / "R_1m_2000_ptrc_T.nc")
    src.isel(time_counter=slice(t // 2, None)).drop_vars("O2").to_netcdf(tmp_path / "R_1m_2001_ptrc_T.nc")
    capsys.readouterr()
    ds = pp.open_nemo(str(tmp_path / "R_1m_*_ptrc_T.nc"), grid=grid)
    out = capsys.readouterr().out
    assert "'O2' is missing from 1 of 2 files" in out and "R_1m_2001_ptrc_T.nc" in out
    ok = pp.time_has_data(ds.O2)
    assert int(ok.sum()) == t // 2 and ok.size == ds.sizes["time"]
    x = pp.to_mol_m3(ds.O2)
    assert np.isnan(float(pp.volume_stat(x.isel(time=-1), grid, "integral")))          # nothing valid: NaN, not 0
    assert float(pp.volume_stat(x.isel(time=0), grid, "integral")) > 0
    assert int(pp.volume_stat(x.isel(time=-1), grid, "count")) == 0


def test_overlapping_and_unsorted_files(files, grid, tmp_path, capsys):
    import glob, warnings
    import matplotlib
    matplotlib.use("Agg")
    src = xr.open_dataset(sorted(glob.glob(files["ptrc"]))[0])
    n = src.sizes["time_counter"]
    src.isel(time_counter=slice(0, n // 2 + 2)).to_netcdf(tmp_path / "Z_1m_a_ptrc_T.nc")       # names not in date order
    src.isel(time_counter=slice(n // 2, None)).drop_vars("O2").to_netcdf(tmp_path / "A_1m_b_ptrc_T.nc")  # overlap, no O2
    capsys.readouterr()
    ds = pp.open_nemo(str(tmp_path / "*_1m_*_ptrc_T.nc"), grid=grid)
    out = capsys.readouterr().out
    assert "2 repeated time stamps" in out
    assert ds.sizes["time"] == n and ds.indexes["time"].is_monotonic_increasing and not ds.indexes["time"].has_duplicates
    assert bool(pp.time_has_data(ds.NO3).all()) and int(pp.time_has_data(ds.O2).sum()) == n // 2 + 2   # O2 kept
    hov = pp.hovmoller(ds.NO3, grid)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pp.plot_hovmoller(hov.isel(time=[3, 1, 2, 2, 0]))                  # unsorted and repeated: no warning
    rng = np.random.default_rng(2)
    ref = xr.DataArray(rng.normal(size=(12, 3, 10, 20)), dims=("time", "depth", "lat", "lon"),
                       coords={"time": np.arange(12), "depth": [0.0, 50, 100], "lat": np.linspace(-50, 50, 10),
                               "lon": np.linspace(0, 340, 20)})
    score = pp.benchmark({"A": {"NO3": ref.chunk({"time": 4}) + 0.1}, "B": {"NO3": (ref * 1.3).chunk({"time": 4})}},
                         {"NO3": ref.chunk({"time": 6})}, metrics=("corr", "std_n", "crmse_n", "nrmse", "nbias"),
                         modes=("space", "time", "time_local", "spacetime"), weights="volume")
    assert type(score.data).__name__ == "ndarray"                        # computed, not lazy
    pp.plot_benchmark(score)                                              # dask inputs: no apply_ufunc error
    pp.plot_benchmark(score, color="rank")


def test_meow_offshore_extension(grid, tmp_path):
    import shapely.geometry as sg
    from pypisces import regions
    lon, lat = grid.lon.values, grid.lat.values
    ocean = grid.mask.isel(depth=0).values if "depth" in grid.mask.dims else grid.mask.values
    # a thin "shelf" polygon (as UNEP-WCMC MEOW) along a coast of the test grid, and an isolated island shelf
    j, i = np.argwhere(ocean & ~np.roll(ocean, 1, axis=1))[len(np.argwhere(ocean & ~np.roll(ocean, 1, axis=1))) // 2]
    x0, y0 = float(lon[j, i]), float(lat[j, i])
    feats = [{"type": "Feature", "geometry": sg.mapping(sg.box(x0 - 0.3, y0 - 6, x0 + 0.3, y0 + 6)),
              "properties": {"TYPE": "MEOW", "ECOREGION": "Coast", "PROVINC": "P1", "REALM": "R1"}}]
    shp = regions.write_shapefile(tmp_path / "shelf.shp", feats)
    thin = pp.meow_masks(grid, path=shp, offshore_km=0)
    wide = pp.meow_masks(grid, path=shp)                                   # default: 370 km offshore
    assert int((wide.codes > 0).sum()) > 1.5 * max(int((thin.codes > 0).sum()), 1)
    import shapely
    box = sg.box(x0 - 0.3, y0 - 6, x0 + 0.3, y0 + 6)
    sel = wide.codes.values > 0                                           # labelled cells stay within ~370 km
    near = shapely.get_coordinates(shapely.segmentize(box.exterior, 0.05))
    xyz = pp.regions.lonlat_to_xyz(near[:, 0], near[:, 1])
    d = pp.regions.cKDTree(xyz).query(pp.regions.lonlat_to_xyz(lon[sel], lat[sel]))[0]
    km = 2 * pp.regions.EARTH_RADIUS_KM * np.arcsin(d / 2)
    inside = shapely.contains_xy(box, lon[sel], lat[sel])
    assert float(km[~inside].max()) <= 370.4 + 1e-6


def test_time_matching_same_year_month_and_no_overlap(capsys):
    import matplotlib
    matplotlib.use("Agg")
    lon, lat = np.arange(0.5, 10, 1.0), np.arange(-4.5, 5, 1.0)
    t = pd.date_range("2000-01-01", periods=24, freq="MS") + pd.Timedelta(days=14)          # mid-month steps
    val = np.arange(24.0)[:, None, None] + np.zeros((24, lat.size, lon.size))
    model = xr.DataArray(val, dims=("time", "lat", "lon"), coords={"time": t, "lat": lat, "lon": lon})
    obs_t = pd.to_datetime(["2000-03-31", "2000-04-01", "2001-12-20", "2002-01-02"])         # last one: after the run
    df = pd.DataFrame({"lon": 5.0, "lat": 0.0, "time": obs_t, "v": 0.0})
    mu = pp.matchup(model, None, "lon", "lat", time="time", obs="v", data=df, label="test")
    assert list(mu["model"].values[:3]) == [2.0, 3.0, 23.0]             # March 31 -> March, April 1 -> April (same month)
    assert np.isnan(mu["model"].values[3]) and mu["reason"].values[3] == "no model time"
    assert "[test] model: 2000-01 – 2001-12" in capsys.readouterr().out
    late = df.assign(time=obs_t + pd.DateOffset(years=50))
    with pytest.warns(pp.periods.NoOverlapWarning, match=r"\[late\].*no month in common"):
        mu2 = pp.matchup(model, None, "lon", "lat", time="time", obs="v", data=late, label="late")
    assert mu2.attrs["n_matched"] == 0
    assert pp.plot_matchup(mu2) is None and "nothing plotted" in capsys.readouterr().out
    # gridded observations as points; align_months
    soc = model.where(model.lon < 3).isel(time=slice(5, 30))
    pts = pp.points_from_grid(soc, "fco2")
    assert list(pts.columns) == ["lon", "lat", "time", "fco2"] and len(pts) == 19 * 3 * lat.size
    a, b = pp.periods.align_months(model, soc.assign_coords(time=soc.time + np.timedelta64(3, "D")), "align")
    assert a.sizes["time"] == b.sizes["time"] == 19 and (a.time == b.time).all()
    with pytest.warns(pp.periods.NoOverlapWarning):
        a, b = pp.periods.align_months(model, soc.assign_coords(time=soc.time + np.timedelta64(400 * 30, "D")), "x")
    assert a is None and b is None


def test_sample_model_at_same_month(grid, ds, capsys):
    t = ds.time.values
    m = pp.sample_model_at(ds.NO3, grid, [-150.0, -150.0], [0.0, 0.0], [10.0, 10.0],
                           time=[t[0], np.datetime64("1900-01-15")], label="bottles")
    assert np.isfinite(m.values[0]) and np.isnan(m.values[1])                # outside the run: NaN
    assert "[bottles]" in capsys.readouterr().out
    with pytest.warns(pp.periods.NoOverlapWarning, match=r"\[old\]"):
        m = pp.sample_model_at(ds.NO3, grid, [-150.0], [0.0], [10.0], time=[np.datetime64("1900-01-15")],
                               label="old")
    assert np.isnan(m.values).all()


def test_phc_reader(tmp_path, capsys):
    from pypisces import synthetic as sy
    a = pp.open_phc("annual", sy.make_phc_like(tmp_path / "a.nc", "annual"))
    assert a.temp.dims == ("depth", "lat", "lon") and a.sizes["depth"] == 33
    assert float(a.lon.min()) < -179 and float(a.lon.max()) > 179 and bool((np.diff(a.lon) > 0).all())
    assert float(a.temp.min()) > -3 and float(a.salt.min()) > 30                 # -99 fill values masked
    assert a.temp.attrs["temp_kind"] == "potential" and a.temp.attrs["standard_name"] == "sea_water_potential_temperature"
    s = pp.open_phc("seasonal", sy.make_phc_like(tmp_path / "s.nc", "seasonal"))
    assert list(s.season.values) == ["winter (MAM)", "summer (JAS)"] and s.temp.dims[0] == "season"
    assert "temperature 'temp'" in capsys.readouterr().out
    ts = pp.to_teos10(a.temp.isel(lon=slice(0, 10)), a.salt.isel(lon=slice(0, 10)))  # labelled kinds work
    assert "CT" in ts and "SA" in ts


def test_dfe_reader_and_units(tmp_path):
    from pypisces import synthetic as sy
    f = sy.make_dfe_like(tmp_path / "Monthly_dFe_V2.nc")
    d = pp.open_dfe(f)
    assert d.dims == ("month", "depth", "lat", "lon") and d.sizes == {"month": 12, "depth": 31, "lat": 147, "lon": 357}
    assert list(d.month.values) == list(range(1, 13)) and d.attrs["units"] == "nmol/L"
    ann = pp.open_dfe(f, annual=True)
    assert ann.dims == ("depth", "lat", "lon")
    np.testing.assert_allclose(ann.values, d.mean("month").values, rtol=1e-6, atol=1e-9)   # 13th month = mean
    m = pp.to_model_units(ann, units="mmol/m3")
    np.testing.assert_allclose(m.values, ann.values * 1e-3, rtol=1e-12, equal_nan=True)   # nmol/L -> mmol/m3
    back = pp.convert_units(m, "nmol/L")
    np.testing.assert_allclose(back.values, ann.values, rtol=1e-12, equal_nan=True)
    cat = {s.name: s for s in pp.observation_catalog(**pp.download_settings())}
    assert cat["dfe_huang2022"].filename.endswith("Monthly_dFe_V2.nc") and "6994318" in cat["dfe_huang2022"].url
    assert cat["phc3_annual"].url.endswith("phc3.0_annual.nc") and cat["phc3_seasonal"].url.endswith("phc3.0_seasonal.nc")


# ----------------------------------------------------- pypisces data repository
def test_datarepo_sources_and_readers(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from pypisces import synthetic as sy
    src = pp.datarepo.repo_sources(maredat=("Diatoms",))
    names = {s.name for s in src}
    assert {"npp_cbpm_clim", "chl_johnson2013_1x1", "npp_arctic_lewis2020", "maredat_diatoms"} <= names
    assert all(s.url.startswith("https://fichiers.numerique.gouv.fr/media/item/") for s in src
               if pp.datarepo.REPO_FILES.get(os.path.basename(s.filename), ("x",))[0] is not None)
    assert not next(s for s in src if s.name == "npp_cbpm_clim").expect_netcdf
    d = str(tmp_path)
    sy.make_datarepo_like(d, maredat=("Diatoms",))
    cb = pp.open_npp_satellite("cbpm", tmp_path / "npp")
    assert cb.dims == ("month", "lat", "lon") and cb.shape == (12, 180, 360)
    assert float(cb.lat[0]) == -89.5 and float(cb.lon[0]) == -179.5
    # January: Southern Ocean (60°S) has data, the Arctic (80°N) is dark
    assert cb.sel(month=1, lat=-59.5).notnull().sum() > 200 and cb.sel(month=1, lat=79.5).notnull().sum() == 0
    jo = pp.open_chl_johnson2013(tmp_path / "chl")
    assert cb.attrs["time_coverage"].startswith("2002") and cb.attrs["units"] == "mg C m-2 d-1"
    assert jo.shape == (60, 360) and float(jo.lat.max()) == -30.5
    assert jo.attrs["time_coverage"].startswith("1997-09 – 2010-09")
    assert pp.open_chl_johnson2013(tmp_path / "chl", resolution="high").lat.size == 240
    oc = pp.open_chl_occci_arctic(tmp_path / "chl")
    assert float(oc.lon.min()) < -179 and float(oc.lat.min()) >= 50
    for prod in ("lewis", "cmems"):
        a = pp.open_npp_arctic(prod, tmp_path / "npp")
        assert float(a.lat.min()) == 45 and a.notnull().any()
        assert a.lon.size == 1437 and float(a.lon[0]) == -179.25 and float(a.lon[-1]) == 179.75
    m = pp.open_maredat("diat", tmp_path / "maredat", depth_max=200)
    assert m.dims == ("month", "depth", "lat", "lon") and float(m.depth.max()) <= 200
    mm = pp.maredat_to_model_units(m)
    assert mm.attrs["units"] == "mmol/m3" and np.isclose(float(mm.max()), float(m.max()) / 12.011)
    pts = pp.maredat_points(mm)
    assert len(pts) == int(m.notnull().sum()) and pts.time.dt.month.min() >= 1


def test_model_npp_units():
    from pypisces.satellite import _production_factor
    assert np.isclose(_production_factor("mol/m2/s"), 12011 * 86400)
    assert np.isclose(_production_factor("mmolC/m2/d"), 12.011)
    assert np.isclose(_production_factor("g C m-2 yr-1"), 1e3 / 365.25)
    ds = xr.Dataset({"INTPP": (("y", "x"), np.full((2, 2), 1e-6), {"units": "mol/m2/s"})})
    npp = pp.model_npp(ds)
    assert npp.attrs["units"] == "mg C m-2 d-1" and np.allclose(npp, 1e-6 * 12011 * 86400)
    chl = pp.model_surface_chl(xr.Dataset({"NCHL": (("depth", "x"), np.ones((2, 3))),
                                           "DCHL": (("depth", "x"), np.ones((2, 3)))}))
    assert np.allclose(chl, 2) and chl.dims == ("x",)


def test_plot_map_nodata_white_land_grey():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lon, lat = np.arange(-179.5, 180, 10.0), np.arange(-85, 90, 10.0)
    da = xr.DataArray(np.ones((lat.size, lon.size)), coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    land = np.zeros(da.shape, bool)
    land[5:7, 5:8] = True
    da = da.where(~land).where(np.abs(da.lat) < 60)           # land + "no data" poleward of 60°
    fig, ax, pm = pp.plot_map(da, land_mask=land)
    assert ax.get_facecolor()[:3] == (1.0, 1.0, 1.0)          # "no data" background white
    assert len(ax.collections) >= 2                             # data + land layer
    plt.close(fig)


def test_maredat_layer_stats(tmp_path, grid):
    import matplotlib
    matplotlib.use("Agg")
    from pypisces import synthetic as sy
    lon, lat, z = grid.lon.values, grid.lat.values, grid.depth.values
    months = np.arange(1, 13)
    phy2 = np.stack([sy.analytic_plankton(lon[None], lat[None], z[:, None, None], m + 0.5)["PHY2"] for m in months])
    model = xr.DataArray(phy2, dims=("month", "depth", "y", "x"), coords={"month": months, "depth": z},
                         attrs={"units": "mmol/m3"}).where(grid.mask.values[None])
    sy.make_maredat_like(str(tmp_path / "MarEDat20120716Diatoms.nc"), "Diatoms", n=600, bias=1.0)
    df = pp.maredat_layer_stats(model, grid, "Diatoms", tmp_path, verbose=False)
    assert list(df.index) == ["0–5 m", "5–25 m", "25–100 m", "100 m–bottom"]
    assert df["n"].sum() > 300 and (df["obs_q25"] <= df["obs_median"]).all()
    # obs drawn from the same analytic field (lognormal noise): medians within a factor 2 above 100 m
    ok = df[(df.n > 30) & df.bottom.notnull()]
    assert (np.abs(np.log(ok.model_median / ok.obs_median)) < np.log(2)).all()
    fig, ax = pp.plot_maredat_layers(df, log=True)
    assert len(ax.patches) == 8


# --------------------------------------------------------------------- AMOC
def test_amoc_offline_online_rapid(tmp_path, files):
    import shutil
    from pypisces import synthetic as sy
    gv = str(tmp_path / "grid_V.nc")
    shutil.copy(files["gridV"], gv)
    psi_t = sy.add_amoc_to_gridV(gv, files["mesh"], str(tmp_path / "diaptr.nc"))
    grid = pp.ORCAGrid.from_meshmask(files["mesh"])
    atl = pp.atlantic_mask(grid)
    lon, lat = (grid.lon.values + 180) % 360 - 180, grid.lat.values
    assert atl.values[(np.abs(lat - 25) < 3) & (np.abs(lon + 40) < 3)].all()          # mid North Atlantic
    assert not atl.values[(lat < -35)].any()        # (the idealised demo coasts do not separate the basins)
    off = pp.moc_offline(pp.open_nemo(gv, grid=grid), grid).load()
    assert off.dims == ("time", "depth", "y") and float(off.isel(depth=0).max()) == 0      # psi = 0 at the surface
    st = pp.amoc_strength(off, lat=26.5)
    sh = np.exp(-((st.attrs["row_lat"] - 35) / 28) ** 2)
    np.testing.assert_allclose(st["max"].values, psi_t * sh, rtol=1e-4)                   # prescribed AMOC
    assert abs(float(pp.moc_at(off).isel(depth=-1).mean())) < 0.5    # top of the last level: ~0 (closed at the bottom)
    on = pp.open_moc(str(tmp_path / "diaptr.nc"), grid=grid)
    np.testing.assert_allclose(pp.amoc_strength(on)["max"].values, st["max"].values, rtol=1e-4)
    sy.make_rapid_like(str(tmp_path / "rapid" / "moc_transports.nc"), st["max"], bias=1.0)
    rp = pp.open_rapid(tmp_path / "rapid")
    assert rp.sizes["time"] == st.sizes["time"] and {"moc", "ekman", "gulf_stream"} <= set(rp.data_vars)
    assert abs(float((rp["moc"].values - st["max"].values).mean()) - 1.0) < 0.5


def test_atlantic_mask_real_coasts(tmp_path):
    from pypisces import synthetic as sy
    from pypisces.paths import mask_path
    if not os.path.exists(mask_path("reccap2")):
        pytest.skip("RECCAP2 sea mask not downloaded")
    seamask = xr.open_dataset(mask_path("reccap2")).seamask
    sy.make_tripolar_meshmask(seamask=seamask).to_netcdf(tmp_path / "mesh.nc")
    grid = pp.ORCAGrid.from_meshmask(str(tmp_path / "mesh.nc"))
    atl = pp.atlantic_mask(grid).values
    lon, lat = (grid.lon.values + 180) % 360 - 180, grid.lat.values
    assert atl[(np.abs(lat - 25) < 3) & (np.abs(lon + 40) < 3)].all()
    assert not atl[(np.abs(lat) < 3) & (np.abs(lon + 140) < 5)].any()           # Pacific
    assert not atl[(np.abs(lat + 20) < 3) & (np.abs(lon - 80) < 5)].any()       # Indian
    assert not atl[(np.abs(lat - 35) < 2) & (np.abs(lon - 18) < 3)].any()       # Mediterranean
    assert atl[(lat > 80)].any()                                                 # Arctic included


# ---------------------------------------------------------------- performance helpers (0.30)
def test_blocked_stats_match_unblocked(grid, ds, monkeypatch):
    """Row-blocked weighted statistics equal the single-block result."""
    da = ds.NO3.load()
    ref = pp.horizontal_stat(da, grid, ["mean", "std", "q10"]).load()
    zref = pp.zonal_stat(da.isel(time=0), grid, ["mean", "median"], dlat=5).load()
    monkeypatch.setattr(st, "BLOCK_ELEMENTS", 5000)          # forces many small blocks
    blk = pp.horizontal_stat(da, grid, ["mean", "std", "q10"]).load()
    zblk = pp.zonal_stat(da.isel(time=0), grid, ["mean", "median"], dlat=5).load()
    xr.testing.assert_allclose(ref, blk)
    xr.testing.assert_allclose(zref, zblk)


def test_sparse_regrid_matches_dense(grid, ds):
    """The sparse-matrix regridding equals the explicit inverse-distance weighting."""
    rg = pp.RegularRegridder(grid, dlon=5, dlat=5)
    pi = rg._interp
    field = ds.NO3.isel(time=0, depth=0).load()
    out = rg(field).values
    v = field.values.ravel()[pi.idx]
    w = np.where(np.isfinite(v) & (pi.w > 0), pi.w, 0.0)
    den = w.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dense = np.where(den > 0, np.nansum(np.where(w > 0, v, 0) * w, -1) / den, np.nan)
    dense = np.where(np.isfinite(v[:, 0]), dense, np.nan).reshape(out.shape)        # nearest cell empty -> empty
    np.testing.assert_allclose(out, dense, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert np.isfinite(out).mean() > 0.3


def test_compute_once_keeps_structure(ds):
    a, (b, c) = pp.compute_once(ds.NO3.mean("time"), [ds.O2.mean("time"), ds.NO3.isel(time=0)])
    assert isinstance(a.data, np.ndarray) and isinstance(b.data, np.ndarray) and isinstance(c.data, np.ndarray)
    xr.testing.assert_allclose(a, ds.NO3.mean("time").load())
    single = pp.compute_once(ds.O2.isel(time=0))
    assert isinstance(single, xr.DataArray)


def test_cached_model_roundtrip(files, grid, tmp_path, monkeypatch):
    monkeypatch.setenv("PYPISCES_DATA_DIR", str(tmp_path))
    d = pp.open_nemo(files["ptrc"], grid=grid)
    m1 = pp.cached_model(d[["NO3", "O2"]], "mean", verbose=False)
    xr.testing.assert_allclose(m1.NO3, d.NO3.mean("time").load())
    assert m1.NO3.attrs.get("units") == d.NO3.attrs.get("units")
    saved = list((tmp_path / "derived").glob("model_*_mean_*.nc"))
    assert len(saved) == 1
    m2 = pp.cached_model(d[["NO3", "O2"]], "mean", verbose=False)        # read back from disk
    xr.testing.assert_allclose(m1, m2)
    c = pp.cached_model(d[["NO3"]], "climatology", verbose=False)
    xr.testing.assert_allclose(c.NO3, pp.climatology(d.NO3).load())
    y0 = int(d.time.dt.year.min())
    m3 = pp.cached_model(d[["NO3"]], "mean", years=(y0, y0), verbose=False)
    xr.testing.assert_allclose(m3.NO3, d.NO3.sel(time=str(y0)).mean("time").load())


def test_plot_map_fast_seam(grid, ds):
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    f = ds.NO3.isel(time=0, depth=0)
    for proj in (ccrs.Robinson(), ccrs.Robinson(-160), ccrs.PlateCarree(100)):
        fig = plt.figure()
        ax = fig.add_subplot(projection=proj)
        _, ax, pm = pp.plot_map(f, ax=ax)
        arr = np.ma.getmaskarray(pm.get_array())
        assert 0 < arr.mean() < 0.9            # something drawn, the seam cells left out
        fig.canvas.draw()
        plt.close(fig)
    fig, ax, pm = pp.plot_map(f, seam="exact")
    plt.close(fig)


def test_job_resources(monkeypatch):
    r = pp.job_resources()
    assert r["cores"] >= 1 and r["memory_bytes"] > 0
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "2048")
    r = pp.job_resources()
    assert r["cores"] == 1 and r["source"] == "slurm" and r["memory_bytes"] <= 2048 * 2**20


def test_model_files_without_config_and_freq():
    f = pp.model_files("/path/to/my_run/", "", "")
    assert f["ptrc"] == "/path/to/my_run/*ptrc_T.nc" and f["mesh"] == "/path/to/my_run/mesh_mask.nc"
    assert pp.model_files("/r", None, None)["gridT"] == "/r/*grid_T.nc"
    assert pp.model_files("/r/", "ORCA2", "1m")["ptrc"] == "/r/ORCA2_1m_*_ptrc_T.nc"
    assert pp.model_files("/r", "ORCA1", "")["ptrc"] == "/r/ORCA1_*_ptrc_T.nc"


def test_machine_config(monkeypatch):
    monkeypatch.delenv("PYPISCES_MACHINE", raising=False)
    from pypisces.datasets import machine_config
    m = machine_config(host="sxest.cnrm.meteo.fr")
    assert m["name"] == "cnrm_ioga" and m["mesh"].endswith("mesh_mask_eORCA1.nc")
    assert machine_config(host="sxioga3") is not None and machine_config(host="mylaptop") is None
    monkeypatch.setenv("PYPISCES_MACHINE", "cnrm_ioga")
    f = pp.model_files()
    assert f["ptrc"] == "/cnrm/ioga/Users/oziell/model_outputs/Arctic_seaice_v1/*ptrc_T.nc"
    assert f["mesh"] == "/cnrm/ioga/Users/oziell/mesh_mask_eORCA1.nc"
    monkeypatch.setenv("PYPISCES_MACHINE", "none")
    assert machine_config(host="sxest") is None


def test_eliminated_land_coordinates(tmp_path):
    """Land-processor elimination leaves lon = lat = 0 on land: rebuilt, and maps stay clean."""
    import warnings
    from pypisces.grid import invalid_lonlat, repair_lonlat
    mesh = synthetic.make_tripolar_meshmask(dlon=2.0, nz=5)
    t = mesh.tmask.values[0, 0].astype(bool)
    true_lon, true_lat = mesh.glamt.values[0].copy(), mesh.gphit.values[0].copy()
    bad = np.zeros_like(t)
    for j0 in range(0, t.shape[0], 6):
        for i0 in range(0, t.shape[1], 6):
            if not t[j0:j0 + 6, i0:i0 + 6].any():
                bad[j0:j0 + 6, i0:i0 + 6] = True
    assert bad.sum() > 100
    for v in [k for k in mesh.data_vars if k[:4] in ("glam", "gphi")]:
        a = mesh[v].values.copy(); a[0][bad] = 0; mesh[v].values = a
    assert (invalid_lonlat(mesh.glamt.values[0], mesh.gphit.values[0], ~t) == bad).all()
    lo, la = repair_lonlat(mesh.glamt.values[0], mesh.gphit.values[0], bad)
    south = bad & (true_lat < 0)
    part = south & ~bad.all(axis=1)[:, None]                                # rows with a valid cell: exact
    np.testing.assert_allclose(la[part], true_lat[part], atol=1e-6)
    np.testing.assert_allclose(pp.wrap_lon(lo[south]), pp.wrap_lon(true_lon[south]), atol=1e-6)
    np.testing.assert_allclose(la[south], true_lat[south], atol=0.5)       # empty rows: Mercator extrapolation
    path = tmp_path / "mesh_elim.nc"
    mesh.to_netcdf(path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = pp.ORCAGrid.from_meshmask(str(path))
    assert any("land-processor" in str(x.message) for x in w)
    assert np.isfinite(g.lon.values).all() and not ((g.lon.values == 0) & (g.lat.values == 0)).any()
    from pypisces.plotting import _far_cells
    assert not _far_cells(g.lon.values, g.lat.values, dilate=False).any()
    assert _far_cells(mesh.glamt.values[0], mesh.gphit.values[0], dilate=False).any()


def test_plot_map_natural_land(grid, ds):
    import matplotlib.pyplot as plt
    f = ds.NO3.isel(time=0, depth=0)
    fig, ax, pm = pp.plot_map(f, land="natural", scale="110m", land_mask=grid)
    z = [c.get_zorder() for c in ax.collections if type(c).__name__ == "FeatureArtist"]
    n_mesh = sum(type(c).__name__ in ("QuadMesh", "GeoQuadMesh") for c in ax.collections)
    assert n_mesh == 1                                  # no model-land layer
    assert not z or min(z) > pm.get_zorder()            # Natural Earth land over the data (when on disk)
    plt.close(fig)


def test_plot_map_land_is_surface_land_on_top(grid, ds):
    import matplotlib.pyplot as plt
    from pypisces.plotting import _land_mask_values
    k = int(np.argmax((grid.mask2d & ~grid.mask).sum(("y", "x")).values > 0))   # first level with shelf
    f = ds.NO3.isel(time=0, depth=k)
    lm = _land_mask_values(grid, f)
    assert (lm == ~grid.mask2d.values).all()                     # surface land, not the land at that depth
    fig, ax, pm = pp.plot_map(f, land="mask", land_mask=grid)
    others = [c for c in ax.collections if c is not pm]
    assert others and all(c.get_zorder() > pm.get_zorder() for c in others)    # land over the data
    plt.close(fig)
    rg = pp.RegularRegridder(grid, dlon=5, dlat=5)
    fr = rg(f)
    lon, lat = np.meshgrid(fr.lon.values, fr.lat.values)
    lr = _land_mask_values(grid, fr, lon, lat)
    assert lr.shape == fr.shape and 0.1 < lr.mean() < 0.6


def test_regrid_leaves_shelf_empty(grid, ds):
    k = int(np.argmax((grid.mask2d & ~grid.mask).sum(("y", "x")).values > 0))   # first level with shelf
    f = ds.NO3.isel(time=0, depth=k)
    a = pp.RegularRegridder(grid, dlon=2, dlat=2)(f)
    b = pp.RegularRegridder(grid, dlon=2, dlat=2, nearest_mask=False)(f)
    assert int(np.isfinite(a).sum()) < int(np.isfinite(b).sum())               # shelf points no longer filled
    both = np.isfinite(a)
    np.testing.assert_allclose(a.values[both], b.values[both])


def test_plot_map_auto_land_is_natural_110m(grid, ds):
    import matplotlib.pyplot as plt
    from pypisces import naturalearth as ne
    f = ds.NO3.isel(time=0, depth=0)
    fig, ax, pm = pp.plot_map(f, land="auto", land_mask=grid)
    meshes = [c for c in ax.collections if type(c).__name__ in ("QuadMesh", "GeoQuadMesh")]
    if ne.choose_scale("land", None, "110m") is not None:
        assert len(meshes) == 1                                                  # no model-land layer
    else:
        assert len(meshes) == 2                                                  # model land as fallback
    plt.close(fig)


def test_plot_map_land_at_depth_without_settings(grid, ds, monkeypatch):
    """Land is drawn at depth even with no land_mask and Natural Earth missing or not at 110m."""
    import matplotlib.pyplot as plt
    from pypisces import naturalearth as ne
    monkeypatch.setitem(pp.plotting.MAP_DEFAULTS, "land_mask", None)
    f = ds.NO3.isel(time=0, depth=5)
    for avail in ([], ["50m"]):
        monkeypatch.setattr(ne, "natural_earth_available", lambda name="land", scales=None, a=avail: list(a))
        fig, ax, pm = pp.plot_map(f, extent=[-80, 10, 20, 70])
        drawn = [c for c in ax.collections if c is not pm]
        assert drawn, f"no land drawn with Natural Earth {avail}"
        plt.close(fig)


def test_open_rapid_repository_file(tmp_path, monkeypatch):
    import pandas as pd
    from pypisces import synthetic as sy
    t = pd.date_range("2004-04-15", periods=30, freq="MS") + pd.Timedelta(days=14)
    amoc = xr.DataArray(17 + np.sin(np.arange(30)), dims="time", coords={"time": t})
    f = sy.make_rapid_transports_like(str(tmp_path / "pypisces_data" / "amoc" / "RAPID_transports_v2024-2.nc"),
                                      amoc, bias=0.0)
    r = pp.open_rapid(f)
    assert r.rapid_variable == "amoc_depth_1m" and r.moc.sizes["time"] == 30
    assert (pd.DatetimeIndex(r.time.values).day == 15).all()
    assert abs(float(r.moc.mean()) - float(amoc.mean())) < 1.0
    monkeypatch.setenv("PYPISCES_DATA_DIR", str(tmp_path.parent / tmp_path.name / "data"))
    import os
    os.makedirs(tmp_path / "data" / "obs" / "pypisces_data" / "amoc", exist_ok=True)
    os.replace(f, tmp_path / "data" / "obs" / "pypisces_data" / "amoc" / "RAPID_transports_v2024-2.nc")
    assert pp.open_rapid().rapid_variable == "amoc_depth_1m"          # default location
    assert pp.obs_files()["rapid"].endswith(os.path.join("pypisces_data", "amoc", "RAPID_transports_v2024-2.nc"))


def test_rapid_in_download_list():
    src = {s.name: s for s in pp.datarepo.repo_sources()}
    r = src["rapid_transports"]
    assert r.url == ("https://fichiers.numerique.gouv.fr/media/item/52769ce4-e99d-4a0b-a6f0-ba6a88bbe54b/"
                     "RAPID_transports_v2024-2.nc")
    assert r.filename.replace("\\", "/").endswith("pypisces_data/amoc/RAPID_transports_v2024-2.nc")
    assert "amoc" in pp.download_settings()["pypisces_data"]
    st = pp.observation_status()
    assert "rapid_transports" in set(st.name)


# ------------------------------------------------------------------ general assessment
def test_oxygen_solubility_aou_potential_temperature():
    lat = xr.DataArray([0.0, 60.0], dims="lat")
    lon = xr.DataArray([0.0], dims="lon")
    F = lambda da: float(da.squeeze())                              # noqa: E731
    depth = xr.DataArray([0.0, 1000.0], dims="depth")
    coords = {"depth": depth, "lat": lat, "lon": lon}
    t = xr.DataArray(np.array([[[25.0], [5.0]], [[5.0], [3.0]]]), dims=("depth", "lat", "lon"), coords=coords,
                     attrs={"standard_name": "sea_water_temperature"})
    s = xr.full_like(t, 35.0).assign_attrs(standard_name="sea_water_salinity")
    sat = pp.oxygen_solubility(t, s)
    assert 190 < F(sat.isel(depth=0, lat=0)) < 215 and 300 < F(sat.isel(depth=0, lat=1)) < 340
    o2 = (sat * 1.025).assign_attrs(units="mmol/m3")               # ~saturated, per volume
    a = pp.aou(o2, t, s)
    assert a.attrs["units"] == "mmol/m3" and float(abs(a.isel(depth=0)).max()) < 2.0
    th = pp.potential_temperature(t, s)
    assert F(th.isel(depth=1, lat=0)) < 5.0 and np.isclose(F(th.isel(depth=0, lat=0)), 25.0, atol=1e-6)


def _regular(values, lat, lon, name="x"):
    return xr.DataArray(values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name=name)


def test_map_comparison_and_zonal_regular():
    lat, lon = np.arange(-89.5, 90, 1.0), np.arange(-179.5, 180, 1.0)
    base = np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size)
    o = _regular(10 * base, lat, lon).assign_attrs(units="u")
    m = (o + 1.0).assign_attrs(units="u")
    fig, axes, st = pp.map_comparison(m, o, name="test")
    assert len(axes) == 3 and np.isclose(st["bias"], 1.0) and st["corr"] > 0.999
    z = pp.zonal_comparison(m, o)
    assert np.allclose((z.model - z.obs).values, 1.0)
    fig, axes, st = pp.map_comparison(m, o, log=True)
    assert np.isclose(st["bias"], float(np.log10(m / o).where(o > 0.01).median()), atol=0.5)
    import matplotlib.pyplot as plt
    plt.close("all")


def test_zonal_comparison_2d_grid_bins():
    y, x = np.meshgrid(np.arange(20), np.arange(30), indexing="ij")
    lat = 50 + y * 2.0 + 0.1 * x
    lon = -180 + x * 12.0
    o = xr.DataArray(np.ones((20, 30)), dims=("y", "x"), coords={"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)})
    m = o * 3
    z = pp.zonal_comparison(m, o)
    good = z.n > 0
    assert np.allclose(z.model.where(good, drop=True), 3.0) and np.allclose(z.obs.where(good, drop=True), 1.0)


def test_on_obs_grid_area_series_and_series_plot(grid, ds, files):
    woa = pp.open_woa(files["woa_n"], "n")
    on = pp.on_obs_grid(ds.NO3.mean("time"), grid, woa)
    assert on.dims == woa.dims and int(on.notnull().sum()) <= int(woa.notnull().sum())
    clim = woa.isel(depth=0).expand_dims(month=np.arange(1, 13))
    ms, os_ = pp.area_series(ds.NO3.isel(depth=0), grid, clim)
    assert ms.dims == ("time",) and os_.dims == ("month",) and np.isfinite(ms).all()
    fig, axes, st = pp.plot_series_comparison(ms, os_)
    assert "seasonal_corr" in st
    t = pd.date_range("2000-01-15", periods=36, freq="MS")
    a = xr.DataArray(np.sin(np.arange(36)), dims="time", coords={"time": t})
    fig, axes, st = pp.plot_series_comparison(a + 1, a.isel(time=slice(12, None)))
    assert st["n_months"] == 24 and np.isclose(st["bias"], 1.0) and np.isclose(st["corr"], 1.0)
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.mark.skipif(not os.path.exists(RECCAP), reason="RECCAP2 file not available")
def test_assess_field_and_summary(grid, ds, files):
    woa = pp.to_model_units(pp.open_woa(files["woa_n"], "n"), density=1025.0)
    res = pp.assess_field(ds.NO3.mean("time"), woa, grid, "Nitrate", depths=(0,), show=False)
    assert {"on_obs", "taylor", "profiles", "transects", "transect_taylor", "stats"} <= set(res)
    assert "zonal" not in res                                        # 3-D field: sections instead
    assert len(res["transects"]) == len(pp.assessment.TRANSECTS) + 2   # + Atlantic and Pacific zonal means
    assert set(res["profiles"].region.values) >= {"Atlantic", "Pacific"} or res["profiles"].sizes["region"] == 5
    tab = pp.summary_table({"NO3": res})
    assert list(tab.index) == ["Nitrate"] and abs(tab.loc["Nitrate", "bias"]) < 5
    import matplotlib.pyplot as plt
    plt.close("all")


def test_section_on_obs_and_transect_comparison():
    lat, lon, z = np.arange(-89.5, 90, 1.0), np.arange(-179.5, 180, 1.0), np.array([0.0, 100.0, 500.0, 2000.0])
    f = np.cos(np.deg2rad(lat))[None, :, None] * np.exp(-z / 1000)[:, None, None] * np.ones(lon.size)
    o = xr.DataArray(10 * f, dims=("depth", "lat", "lon"), coords={"depth": z, "lat": lat, "lon": lon},
                     attrs={"units": "u"})
    m = o * 1.1
    sec = pp.section_on_obs(o, [(-25, -60), (-25, 60)])
    assert sec.dims == ("depth", "point") and np.isclose(float(sec.lat[0]), -60) and float(sec.distance[-1]) > 13000
    fig, axes, st, (ms, os_) = pp.transect_comparison(m, o, [(-25, -60), (-25, 60)], upper=300)
    assert len(axes) == 3 and len(axes[0]) == 2 and np.isclose(st["corr"], 1.0) and np.isclose(st["std_ratio"], 1.1)
    zm = pp.section_on_obs(o, xr.DataArray(np.ones((lat.size, lon.size), bool), dims=("lat", "lon")))
    assert zm.dims == ("depth", "lat")
    fig, dia, df = pp.plot_transect_taylor({"a": (ms, os_), "zm": (zm * 1.1, zm)})
    assert list(df.index) == ["a", "zm"] and np.allclose(df["corr"].astype(float), 1.0)
    import matplotlib.pyplot as plt
    plt.close("all")


def test_takahashi2009_and_chau_repo_file(grid, tmp_path):
    from pypisces import synthetic as sy
    t_path = sy.make_takahashi2009_like(tmp_path / "CO2flux2018Takahashi2009.txt")
    t = pp.open_takahashi2009(t_path)
    assert t.fgco2.dims == ("lat", "lon") and t.sizes["lon"] == 72 and np.isclose(float(t.lat[1] - t.lat[0]), 4.0)
    raw = pd.read_csv(t_path, sep=r"\s+", skiprows=8)
    row = raw.iloc[0]
    lonw = (row.LON + 180) % 360 - 180
    v = float(t.fgco2.sel(lat=row.LAT, lon=lonw))
    assert np.isclose(v, -row.FLUXM2SW06, atol=1e-6)                 # sea-to-air in the file -> into the ocean
    assert np.isclose(t.attrs["global_flux_PgC_yr"], -raw.TFLUXSW06.sum() * 1e-3)
    assert np.isclose(float(pp.co2_flux_budget(t.fgco2).flux.sel(region="global")), t.attrs["global_flux_PgC_yr"],
                      rtol=0.02)
    assert np.isclose(float(pp.open_takahashi2009(t_path, positive="out_of_ocean").fgco2.sel(lat=row.LAT, lon=lonw)),
                      row.FLUXM2SW06, atol=1e-6)
    # Chau file of the repository: other variable names, sea-to-air sign detected
    c_path = sy.make_chau2022_like(tmp_path / "c.nc", "2000-01", "2000-12", resolution=2.0)
    d = xr.open_dataset(c_path).rename(fgco2="flux", spco2="pco2", latitude="lat", longitude="lon")
    d["flux"] = -d["flux"]
    d.to_netcdf(tmp_path / "variant.nc")
    with pytest.warns(UserWarning, match="net global SOURCE"):
        c = pp.open_chau2022(tmp_path / "variant.nc")
    assert {"fgco2", "spco2"} <= set(c.data_vars)
    c2 = pp.open_chau2022(tmp_path / "variant.nc", positive="out_of_ocean")
    ref = pp.open_chau2022(c_path)
    assert np.allclose(c2.fgco2.values, ref.fgco2.values, equal_nan=True)
    assert pp.open_chau2022(sy.make_chau2022_like(tmp_path / "q.nc", "2000-01", "2000-02", resolution=0.25),
                            ).sizes["lat"] == 180                     # "auto": 0.25° -> 1°
    # budget table, model vs both products over the same coverage
    diad = sy.make_diad_co2(_mesh_like(grid), start="2000-01-01", nyears=1)
    model = pp.to_chau_units(diad.Cflx.rename(time_counter="time"), "fgco2")
    if True:
        tab = pp.co2_flux_budget_table(model, grid, {"Chau": ref.fgco2, "Takahashi": t.fgco2}, verbose=False)
        assert list(tab.columns) == ["model (whole ocean)", "Chau", "model on Chau coverage", "Takahashi",
                                     "model on Takahashi coverage"]
        assert list(tab.index)[0] == "global" and np.isfinite(tab.values).all()
        fig, ax = pp.plot_co2_flux_budget_bars(tab)
        import matplotlib.pyplot as plt
        plt.close("all")


def test_time_series_plotted_without_overlap():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tm = pd.date_range("1995-01-15", periods=36, freq="MS")
    to = pd.date_range("2010-01-15", periods=48, freq="MS")
    cyc = lambda t: np.sin(2 * np.pi * (t.month - 1) / 12)                                   # noqa: E731
    m = xr.DataArray(10 + cyc(tm), dims="time", coords={"time": tm})
    o = xr.DataArray(12 + cyc(to), dims="time", coords={"time": to})
    with pytest.warns(pp.periods.NoOverlapWarning, match="no month in common"):
        fig, (a1, a2), st = pp.plot_series_comparison(m, o)
    assert len(a1.get_lines()) >= 4 and len(a2.get_lines()) == 2              # both records, both cycles
    lo, hi = a1.get_xlim()                                                     # x-axis spans both records
    assert lo <= matplotlib.dates.date2num(tm[0]) and hi >= matplotlib.dates.date2num(to[-1])
    assert "n_months" not in st and st["seasonal_corr"] > 0.99 and np.isclose(st["seasonal_bias"], -2.0)
    # CO2 budgets and sea ice: still drawn
    reg = ["global"]
    bm = xr.Dataset({"flux": m.expand_dims(region=reg)})
    bo = xr.Dataset({"flux": o.expand_dims(region=reg)})
    with pytest.warns(pp.periods.NoOverlapWarning):
        fig, axes = pp.plot_co2_flux_budget(bm, bo)
    assert fig is not None and len(axes[0][0].get_lines()) >= 2          # model, product (+ zero line)
    hemi = ["north", "south"]
    si_m = xr.Dataset({"extent": m.expand_dims(hemisphere=hemi), "area": m.expand_dims(hemisphere=hemi)})
    si_o = xr.Dataset({"extent": o.expand_dims(hemisphere=hemi), "area": o.expand_dims(hemisphere=hemi)})
    with pytest.warns(pp.periods.NoOverlapWarning):
        fig, axes = pp.plot_sea_ice({"model": si_m}, si_o, variables=("extent",))
    assert fig is not None and len(axes[0][0].get_lines()) >= 2
    plt.close("all")


def test_plot_nsidc0051_land_without_false_warning(tmp_path, monkeypatch):
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pypisces import synthetic as sy, plotting, naturalearth as ne
    sy.make_nsidc0051_like(tmp_path, ("north",), "monthly", "2000-01-01", "2000-03-31")
    obs = pp.open_nsidc0051(tmp_path / "north" / "monthly", "north")
    clim = pp.nsidc0051_climatology(obs, period=None, stats=("mean",))
    f = clim.siconc_mean.sel(month=1)
    assert "land" in f.coords and "coast" in f.coords                     # masks carried by the field
    monkeypatch.setattr(ne, "natural_earth_path", lambda *a, **k: None)   # no Natural Earth on disk
    monkeypatch.setattr(ne, "natural_earth_available", lambda *a, **k: [])
    plotting._WARNED_NO_LAND.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                     # NSIDC land drawn: no warning
        pp.plot_nsidc0051(f, "north")
    plotting._WARNED_NO_LAND.clear()
    with pytest.warns(UserWarning, match="no Natural Earth land on disk"):
        pp.plot_nsidc0051(f.drop_vars(["land", "coast"]), "north")         # nothing to draw land from: warned
    plotting._WARNED_NO_LAND.clear()
    plt.close("all")


def test_nsidc0051_download_from_repository(tmp_path, monkeypatch):
    import io
    import json
    import urllib.request
    from pypisces import datarepo, observations as ob
    names = [f"NSIDC0051_SEAICE_PS_N25km_{y}{m:02d}_v2.0.nc" for y in (1999, 2000) for m in range(1, 13)]
    items = [{"id": f"id{i}", "type": "file", "upload_state": "ready", "filename": n, "title": n, "size": 10,
              "url": f"https://fichiers.numerique.gouv.fr/media/item/id{i}/{n}"} for i, n in enumerate(names)]
    pages = {"p1": {"count": 24, "next": "https://x/p2", "results": items[:15]},
             "p2": {"count": 24, "next": None, "results": items[15:]}}

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None, context=None):
        url = req.full_url if hasattr(req, "full_url") else req
        return R(json.dumps(pages["p2" if url.endswith("p2") else "p1"]).encode())
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    got = []

    def fake_download(url, dest, **kw):
        got.append(url)
        with open(dest, "wb") as fh:
            fh.write(b"0123456789")
        return [dest]
    monkeypatch.setattr(ob, "download_file", fake_download)
    assert len(datarepo.list_repo_folder("nsidc0051/north/monthly")) == 24           # both pages
    out = pp.download_nsidc0051("north", start="2000-01-01", end="2000-06-30", directory=tmp_path, verbose=False)
    assert len(out["north"]) == 6 and len(got) == 6 and all("_2000" in p for p in out["north"])
    assert os.path.dirname(out["north"][0]) == str(tmp_path / "north" / "monthly")
    got.clear()
    pp.download_nsidc0051("north", start="2000-01-01", end="2000-06-30", directory=tmp_path, verbose=False)
    assert got == []                                                                  # already there: skipped
    with pytest.raises(ValueError, match="earthdata"):
        pp.download_nsidc0051("north", frequency="daily", directory=tmp_path)
    assert pp.download_settings()["nsidc0051"] is True


def test_poc_flux_reader_units_and_offline_flux(tmp_path):
    from pypisces import synthetic
    from pypisces.pocflux import to_mgc_m2_d
    path = synthetic.make_poc_flux_like(str(tmp_path / "poc.csv"), n=400)
    obs = pp.open_poc_flux(path, verbose=False)
    assert {"lon", "lat", "depth", "poc_flux", "time", "kind", "date_start", "date_end"} <= set(obs.columns)
    assert set(obs.kind) == {"sediment trap", "thorium", "ctd/rosette"}           # default: water column only
    every = pp.open_poc_flux(path, kinds="all", verbose=False)
    assert {"sediment core", "trawl/dredge"} <= set(every.kind) and len(every) > len(obs) > 300
    assert set(pp.open_poc_flux(path, kinds="traps", verbose=False).kind) == {"sediment trap"}
    assert set(pp.open_poc_flux(path, kinds=["th234", "CTD"], verbose=False).kind) == {"thorium", "ctd/rosette"}
    moored = pp.open_poc_flux(path, kinds="traps", trap_types="moored", verbose=False)
    assert set(moored.trap_type) == {"moored"} and set(moored.instrument) == {"Mooring (long time)"}
    assert set(every.loc[every.instrument.str.startswith("Drifter"), "trap_type"]) == {"drifting"}
    with pytest.raises(ValueError):
        pp.open_poc_flux(path, kinds="plankton net", verbose=False)
    inv = pp.poc_flux_inventory(every)
    assert inv["n"].sum() == len(every)
    from pypisces.pocflux import _kind
    assert _kind("Sediment trap", "Mooring") == "sediment trap" and _kind("", "Drifter, daily") == "sediment trap"
    assert _kind("Thorium", "CTD/Rosette") == "thorium" and _kind("CTD/Rosette", "CTD/Rosette") == "ctd/rosette"
    assert _kind("Corer", "Core/grab") == "sediment core" and _kind("Trawl/sledge/dredge", "") == "trawl/dredge"
    tr = obs[obs.kind == "sediment trap"].iloc[0]
    assert tr.time == tr.date_start + (tr.date_end - tr.date_start) / 2
    assert obs.lon.between(-180, 180).all()
    one = xr.DataArray([1.0])
    for u, f in (("mol/m2/s", 12.011e3 * 86400), ("mol m-2 s-1", 12.011e3 * 86400), ("mmol m-2 d-1", 12.011),
                 ("mg/m**2/day", 1.0), ("g C m-2 yr-1", 1e3 / 365.25), ("kg m-2 s-1", 1e6 * 86400)):
        assert np.isclose(float(to_mgc_m2_d(one.assign_attrs(units=u))[0]), f), u
    # offline flux: ws_POC POC + ws_GOC GOC
    d = xr.Dataset({"POC": (("depth",), [1.0, 2.0], {"units": "mmol/m3"}),
                    "GOC": (("depth",), [0.1, 0.2], {"units": "mmol/m3"})}, coords={"depth": [10.0, 1000.0]})
    f = pp.model_poc_flux(d, method="offline")
    assert np.allclose(f.values, (2 * d.POC + 50 * d.GOC).values * 12.011)
    f2 = pp.model_poc_flux(d, method="offline", ws_goc=50, ws_goc_max=150, ws_goc_scale=1000)
    assert np.isclose(float(f2[1]), (2 * 2.0 + (50 + 100 * 1.0) * 0.2) * 12.011)
    with pytest.raises(KeyError):
        pp.model_poc_flux(d, method="online")


def test_poc_flux_matchup_in_space_and_time():
    times = pd.date_range("2000-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
    lat, lon, z = np.arange(-89, 90, 2.0), np.arange(-179, 180, 2.0), np.array([50.0, 500.0, 3000.0])
    val = np.broadcast_to(np.arange(1, 13, dtype=float)[:, None, None, None], (12, 3, lat.size, lon.size)).copy()
    model = xr.DataArray(val, dims=("time", "depth", "lat", "lon"),
                         coords={"time": times, "depth": z, "lat": lat, "lon": lon}, name="poc_flux",
                         attrs={"units": "mg C m-2 d-1"})
    obs = pd.DataFrame({"lon": [10.0, 10.0, 10.0], "lat": [0.0, 0.0, 0.0], "depth": [500.0, 500.0, 500.0],
                        "poc_flux": [2.0, 2.0, 2.0],
                        "time": pd.to_datetime(["2000-02-14", "1990-06-01", "2000-06-10"]),
                        "date_start": pd.to_datetime(["2000-01-20", None, None]),
                        "date_end": pd.to_datetime(["2000-03-10", None, None]), "duration_days": [50, np.nan, np.nan],
                        "kind": ["sediment trap", "thorium", "thorium"], "category": "", "ocean": "", "reference": ""})
    only_th = pp.poc_flux_matchup(model, None, obs, kinds="thorium", verbose=False)
    assert len(only_th) == 2 and set(only_th.kind) == {"thorium"}
    mu = pp.poc_flux_matchup(model, None, obs, verbose=False)
    # trap window: 12 days of January (1), 29 of February (2), 9 of March (3)
    assert np.isclose(mu.model[0], (12 * 1 + 29 * 2 + 9 * 3) / 50) and mu.n_months[0] == 3
    assert mu.reason[1] == "no model time" and np.isnan(mu.model[1])
    assert mu.model[2] == 6
    mo = pp.poc_flux_matchup(model, None, obs, time="month", verbose=False)
    assert mo.model[0] == 2
    cl = pp.poc_flux_matchup(model, None, obs, time="climatology", verbose=False)
    assert cl.model[1] == 6 and cl.attrs["n_matched"] == 3
    st = pp.poc_flux_stats(mu)
    assert st.loc["all", "n"] == 2
    b = pp.martin_b([100, 200, 400, 800], [10 * (x / 100) ** -0.86 for x in (100, 200, 400, 800)])
    assert np.isclose(b["b"], 0.86) and np.isclose(b["f_ref"], 10)


def test_plot_style():
    import matplotlib as mpl
    pp.set_style()
    assert mpl.rcParams["font.size"] == pp.PLOT_STYLE["font.size"] and mpl.rcParams["axes.grid"]
    pp.set_style(scale=1.5, grid=False)
    assert mpl.rcParams["lines.linewidth"] == 1.5 * pp.PLOT_STYLE["lines.linewidth"] and not mpl.rcParams["axes.grid"]
    pp.set_style("matplotlib")
    assert mpl.rcParams["font.size"] == 10 and mpl.rcParams["lines.linewidth"] == 1.5
    pp.set_style(axes__titlesize=20)
    assert mpl.rcParams["axes.titlesize"] == 20
    with pytest.raises(ValueError):
        pp.set_style("seaborn")
    pp.set_style()


def test_plot_map_uv_points(grid):
    import matplotlib.pyplot as plt
    raw = (grid.lon * 0 + 1.0).drop_vars(list((grid.lon * 0).coords))
    for pt, mask in (("U", grid.umask), ("V", grid.vmask), ("T", grid.mask)):
        fig, ax, *_ = pp.plot_map(raw, grid=grid, point=pt)
        on = pp.plotting._on_point(raw, grid, pt)
        assert on.attrs["grid_point"] == pt
        np.testing.assert_allclose(on.lon, grid.lonlat(pt)[0])
        assert int(on.notnull().sum()) == int(mask.isel(depth=0).sum())
        plt.close(fig)
    with pytest.raises(ValueError):
        pp.plotting._on_point(raw, grid, "W")


def test_orca_regridder_roundtrip(grid, files):
    woa = pp.open_woa(files["woa_n"], "n")
    og = pp.OrcaRegridder(woa.lon, woa.lat, grid)
    o = og(woa)
    assert o.dims == ("depth", "y", "x") and o.attrs["grid_point"] == "T"
    assert int(o.isel(depth=0).notnull().sum()) == int(grid.mask2d.sum())
    back = pp.regrid_like(o, grid, woa).isel(depth=0)
    d = (back - woa.isel(depth=0))
    assert float(np.sqrt((d ** 2).mean())) < 0.3 * float(woa.isel(depth=0).std())
    assert og(woa.isel(depth=0), depth=False).dims == ("y", "x")


def test_inventory_search(capsys):
    tab = pp.functions()
    assert {"OrcaRegridder", "plot_map", "search"} <= set(tab.index)
    assert (tab["summary"].str.len() > 0).all()          # every public function is documented
    hits = pp.search("regrid", "orca")
    assert "OrcaRegridder" in hits and "pp.OrcaRegridder(" in capsys.readouterr().out
    assert pp.search("no-such-keyword-xyz", show=False) == []


def test_limitation_terms(grid):
    import numpy as np
    import pandas as pd
    import xarray as xr
    shape = (3, 4) + grid.lon.shape
    t = pd.date_range("2000-01-15", periods=3, freq="MS")
    d4, d3 = ("time", "depth", "y", "x"), ("time", "y", "x")
    rng = np.random.default_rng(0)
    depth = grid.depth.values[:4]
    coords = {"time": t, "depth": depth, "lon": (("y", "x"), grid.lon.values), "lat": (("y", "x"), grid.lat.values)}
    ptrc = xr.Dataset({k: (d4, rng.uniform(lo, hi, shape)) for k, lo, hi in
                       (("NO3", 0.01, 20), ("NH4", 0, 0.5), ("PO4", 0.01, 2), ("Si", 0.1, 50), ("PHY2", 0.1, 3))},
                      coords=coords)
    diad = xr.Dataset({"LDlight": (d3, rng.uniform(0, 1, shape[:1] + shape[2:])),
                       "LDFe": (d3, rng.uniform(0, 1, shape[:1] + shape[2:])),
                       "Mumax": (d3, 0.8 / 86400 * np.exp(0.063913 * rng.uniform(0, 30, shape[:1] + shape[2:])))},
                      coords={k: v for k, v in coords.items() if k != "depth"})
    terms = pp.limitation_terms("diatoms", diad, ptrc, verbose=False)
    assert set(terms.data_vars) == {"light", "nitrogen", "phosphate", "silicate", "iron", "temperature"}
    for k in terms.data_vars:
        assert float(terms[k].min()) >= 0 and float(terms[k].max()) <= 1 + 1e-6
    # nitrogen: Michaelis-Menten of NO3 + NH4 with biomass-scaled constants (p4zlim)
    b, c = ptrc.PHY2, pp.PISCES_LIM["diatoms"]
    sc = (np.minimum(b, 1.0) + 3.0 * (b - 1.0).clip(min=0)) / b
    kn, ka = c["no3"] * sc, c["nh4"] * sc
    exp = (ptrc.NO3 * ka + ptrc.NH4 * kn) / (kn * ka + ka * ptrc.NO3 + kn * ptrc.NH4)
    np.testing.assert_allclose(terms.nitrogen, exp, rtol=1e-5)
    lay = pp.limitation_layer(terms, grid, zmax=50, biomass=ptrc.PHY2)
    assert set(lay.dims) == {"y", "x"}
    code, val = pp.most_limiting(lay)
    names = code.attrs["factors"]
    assert "temperature" not in names
    ok = code.notnull().values
    stack = np.stack([lay[n].values for n in names])
    np.testing.assert_array_equal(code.values[ok].astype(int), np.nanargmin(stack, 0)[ok])
    assert "temperature" in pp.most_limiting(lay, include_temperature=True)[0].attrs["factors"]
    fig, axes = pp.plot_limitation(lay, grid)
    assert len(fig.axes) >= 7


def test_read_namelist(tmp_path):
    ref = tmp_path / "namelist_pisces_ref"
    ref.write_text("""
&namp4zlim     !   parameters for nutrient limitations
   concnno3    =  1.e-6    ! Nitrate half saturation of nanophytoplankton
   concdno3    =  3.E-6
   concdnh4    =  3.d-7
   xksi1       =  2.E-6
   xsizerd     =  3.0
/
&namp4zsink
   wsbio = 2., wsbio2 = 50.
   wsbio2max   =  50.
   ln_x = .true.
   sn_tem = 'votemper', -1., 'votemper', .true., .false., 'yearly', '', '', ''
   rn_vals = 3*0.5
/
""")
    cfg = tmp_path / "namelist_pisces_cfg"
    cfg.write_text("&namp4zsink\n  wsbio2max = 200.  ! faster\n/\n&nameos\n ln_teos10 = .true.\n/\n")
    nml = pp.read_namelist(ref, cfg)
    assert nml["namp4zsink"]["wsbio2max"] == 200.0 and nml["namp4zsink"]["wsbio2"] == 50.0
    assert nml["namp4zsink"]["ln_x"] is True and nml["namp4zsink"]["rn_vals"] == [0.5, 0.5, 0.5]
    assert nml["namp4zsink"]["sn_tem"][0] == "votemper" and nml["namp4zsink"]["sn_tem"][3] is True
    st = pp.pisces_settings([ref, cfg], verbose=False)
    d = st["limitation"]["diatoms"]
    assert abs(d["no3"] - 3.0) < 1e-9 and abs(d["nh4"] - 0.3) < 1e-9 and abs(d["po4"] - 0.3) < 1e-9
    assert d["si"] == 2.0 and d["xsizer"] == 3.0
    assert st["sinking"] == {"ws_poc": 2.0, "ws_goc": 50.0, "ws_goc_max": 200.0}
    assert st["eos"] == {"temp_kind": "conservative", "sal_kind": "absolute"}


def test_check_limitation(grid):
    import numpy as np
    import pandas as pd
    import xarray as xr
    t = pd.date_range("2000-01-15", periods=2, freq="MS")
    shape = (2, 3) + grid.lon.shape
    rng = np.random.default_rng(1)
    coords = {"time": t, "depth": grid.depth.values[:3], "lon": (("y", "x"), grid.lon.values),
              "lat": (("y", "x"), grid.lat.values)}
    ptrc = xr.Dataset({k: (("time", "depth", "y", "x"), rng.uniform(lo, hi, shape)) for k, lo, hi in
                       (("NO3", 0.01, 10), ("PO4", 0.01, 1), ("PHY", 0.1, 2))}, coords=coords)
    terms = pp.limitation_terms("nano", None, ptrc, verbose=False, factors=("nitrogen", "phosphate"))
    online = np.minimum(terms.nitrogen, terms.phosphate)          # an online term that matches exactly
    terms["online_nut"] = online
    tab = pp.check_limitation(terms, grid, plot=False, depth=0)
    row = tab.iloc[0]
    assert row["rmse"] < 1e-6 and row["r"] > 0.999


def test_phenology():
    import numpy as np
    import xarray as xr
    month = np.arange(1, 13)
    peaks = np.array([4.0, 11.6, 1.0])                         # April, late November, January (wraps)
    x = np.stack([np.maximum(np.cos(2 * np.pi * (month - p) / 12), 0) ** 2 + 0.1 for p in peaks])
    flat = np.full(12, 2.0)
    data = np.vstack([x, flat, np.r_[x[0][:5], [np.nan] * 7]])  # flat cycle; only 5 valid months
    da = xr.DataArray(data, dims=("pt", "month"), coords={"month": month}, attrs={"units": "mg/m3"})
    ph = pp.phenology(da)
    np.testing.assert_allclose(ph.peak.values[:3], peaks, atol=0.15)
    assert np.isnan(ph.peak.values[3]) and np.isnan(ph.peak.values[4])        # no cycle; too few months
    # symmetric bloom: start and end equally far from the peak, duration = end - start
    s, e, p = ph.start.values[0], ph.end.values[0], ph.peak.values[0]
    np.testing.assert_allclose(p - s, e - p, atol=0.2)
    np.testing.assert_allclose(ph.duration.values[0], (e - s) % 12, atol=1e-6)
    assert abs(pp.circular_diff(12.5, 0.5)) == 0 or abs(pp.circular_diff(12.0, 1.0)) == 1
    assert pp.circular_diff(1.0, 12.0) == 1.0 and pp.circular_diff(12.0, 1.0) == -1.0
    # wrap across the year end for the January bloom
    assert ph.start.values[2] > 9 and ph.end.values[2] < 4


def test_phenology_comparison_and_pft(grid):
    import numpy as np
    import pandas as pd
    import xarray as xr
    t = pd.date_range("2000-01-15", periods=24, freq="MS")
    lat = grid.lat.values
    mo = t.month.values[:, None, None]
    shift = np.where(lat >= 0, 5.0, 11.0)[None]
    npp_n = (100 + 50 * np.cos(2 * np.pi * (mo - shift) / 12)) * np.ones((24,) + lat.shape)
    npp_d = (50 + 40 * np.cos(2 * np.pi * (mo - shift + 1) / 12)) * np.ones((24,) + lat.shape)
    f = 1 / (12011.0 * 86400)                                   # mg C m-2 d-1 -> mol m-2 s-1
    diad = xr.Dataset({"INTPPPHYN": (("time", "y", "x"), npp_n * f, {"units": "mol/m2/s"}),
                       "INTPPPHYD": (("time", "y", "x"), npp_d * f, {"units": "mol/m2/s"})},
                      coords={"time": t, "lon": (("y", "x"), grid.lon.values), "lat": (("y", "x"), grid.lat.values)})
    npp = pp.pft_npp(diad, grid=grid)
    assert list(npp.data_vars) == ["total", "nano", "diatoms"]
    np.testing.assert_allclose(npp.total.values, (npp_n + npp_d), rtol=1e-5)
    clim = pp.climatology(npp).compute()
    ph = pp.phenology(clim.diatoms)
    lag = pp.circular_diff(ph.peak, pp.phenology(clim.nano).peak)
    assert float(abs(lag + 1).max()) < 0.2                      # diatoms one month earlier
    obs = pp.regrid_to_regular(clim.total.assign_coords(lon=grid.lon, lat=grid.lat), grid, dlon=5, dlat=5)
    cmp = pp.phenology_comparison(clim.total, obs, grid)
    assert cmp["stats"].loc["peak", "mean |diff|"] < 0.3
    cyc = pp.seasonal_cycles({"total": clim.total}, grid)
    assert cyc.total.dims == ("band", "month") and cyc.total.notnull().sum() > 12


def test_budgets_export_omz_nutricline(grid):
    import numpy as np
    import xarray as xr
    z = grid.depth.values
    ny, nx = grid.lon.shape
    coords = {"depth": z, "lon": (("y", "x"), grid.lon.values), "lat": (("y", "x"), grid.lat.values)}
    # Martin curve, F100 = 100 mg C m-2 d-1, b = 1: F(z) = 100 (z / 100)^-1
    fz = 100.0 * (np.maximum(z, 1.0) / 100.0) ** -1.0
    flux = xr.DataArray(np.broadcast_to(fz[:, None, None], (z.size, ny, nx)).copy(), dims=("depth", "y", "x"),
                        coords=coords).where(grid.mask.values)
    e100 = pp.flux_at_depth(flux, 100.0)
    ok = e100.notnull().values
    np.testing.assert_allclose(e100.values[ok], 100.0, rtol=0.05)
    mld = xr.full_like(e100, 200.0)
    np.testing.assert_allclose(pp.flux_at_depth(flux, mld).values[ok], 50.0, rtol=0.1)   # field of depths
    te = pp.transfer_efficiency(flux)
    assert abs(float(te.median()) - 0.1) < 0.02
    npp = xr.full_like(e100, 500.0).where(grid.mask2d.values)
    caco3 = flux / 12.011 * 0.06                                      # rain ratio 0.06 (molar)
    tab = pp.export_budget(flux, grid, npp=npp, caco3=caco3, opal=caco3)
    g = tab.loc["global"]
    assert abs(g["e-ratio"] - 0.2) < 0.02 and abs(g["CaCO3:POC"] - 0.06) < 1e-3 and abs(g["Si:C"] - 0.06) < 1e-3
    np.testing.assert_allclose(g["NPP"], float((npp.fillna(0) * grid.area).sum()) * 365.25e-18, rtol=1e-6)
    assert "CaCO3 export" in pp.literature_table().index
    # thresholds: O2 decreasing to 10 at 400 m then increasing; NO3 increasing with depth
    o2p = np.interp(z, [0, 400, 1500, 6000], [250, 10, 150, 200])
    o2 = xr.DataArray(np.broadcast_to(o2p[:, None, None], (z.size, ny, nx)).copy(), dims=("depth", "y", "x"),
                      coords=coords).where(grid.mask.values)
    top = pp.depth_of_threshold(o2, 60.0, "below")
    assert abs(float(top.median()) - np.interp(60, [10, 250], [400, 0])) < 5
    th = pp.thickness_below(o2, 60.0, grid)
    assert 250 < float(th.where(grid.bathymetry > 2000).median()) < 900
    no3p = np.interp(z, [0, 50, 150, 1000], [0.1, 0.5, 5, 30])
    no3 = xr.DataArray(np.broadcast_to(no3p[:, None, None], (z.size, ny, nx)).copy(), dims=("depth", "y", "x"),
                       coords=coords).where(grid.mask.values)
    nc = pp.nutricline_depth(no3, 1.0)
    assert abs(float(nc.median()) - (50 + 100 * 0.5 / 4.5)) < 3
    assert 50 <= float(pp.nutricline_depth(no3, method="gradient").median()) <= 150
    # OMZ comparison: identical model and obs -> ratio 1
    obs = pp.regrid_to_regular(o2, grid, dlon=4, dlat=4)
    r = pp.omz_comparison(obs, obs, None, thresholds=(60,))
    np.testing.assert_allclose(r["table"].iloc[0]["model / obs"], 1.0)


def test_cmip6_synthetic(tmp_path, files):
    import numpy as np
    from pypisces import synthetic
    root = synthetic.make_cmip6_like(str(tmp_path / "cmip6"), files["mesh"])
    pp.set_cmip6_root(root)
    try:
        inv = pp.cmip6_inventory(models=["FAKE-ORCA", "FAKE-REG"])
        assert inv.loc["FAKE-ORCA", "no3"] == "r1i1p1f1 gn" and inv.loc["FAKE-REG", "no3"] == "r1i1p1f2 gr"
        assert inv.loc["FAKE-REG", "msftmz"] == ""
        reg = pp.open_cmip6("no3", "FAKE-REG", years=(2000, 2001))
        assert reg.dims == ("time", "depth", "y", "x") and reg.sizes["time"] == 24
        assert reg.attrs["units"] == "mmol/m3" and float(reg.depth[-1]) == 5000.0        # cm -> m, mol -> mmol
        assert 10 < float(reg.max()) < 60
        chl = pp.open_cmip6("chlos", "FAKE-REG", years=(2000, 2001))
        assert chl.attrs["units"] == "mg m-3" and 0.01 < float(chl.mean()) < 5
        orca = pp.open_cmip6("intpp", "FAKE-ORCA", years=(2000, 2001))
        assert orca.lon.ndim == 2 and orca.attrs["units"] == "mg C m-2 d-1" and 50 < float(orca.mean()) < 2000
        woa = pp.to_model_units(pp.open_woa(files["woa_n"], "n"))
        c = pp.cmip6_climatology("no3", "FAKE-ORCA", woa, years=(2000, 2001), kind="mean", cache=False,
                                 verbose=False)
        assert c.dims == ("depth", "lat", "lon") and c.sizes["depth"] == woa.sizes["depth"]
        ok = c.notnull() & woa.notnull()
        assert float(ok.sum()) > 0.8 * float(woa.notnull().sum())
        assert abs(float(c.where(ok).mean()) / float(woa.where(ok).mean()) - 1) < 0.35
        g = pp.cmip6_global("FAKE-ORCA", years=(2000, 2001), cache=False, verbose=False)
        assert 20 < g["npp"] < 120 and 1 < g["export"] < 30 and 10 < g["amoc"] < 20 and g["omz60"] >= 0
        assert np.isnan(pp.cmip6_global("FAKE-REG", metrics=("amoc",), years=(2000, 2001), cache=False,
                                        verbose=False)["amoc"])
        tab = pp.cmip6_global_table(["FAKE-ORCA"], years=(2000, 2001), cache=False, verbose=False,
                                    extra={"run": {"NPP (Pg C/yr)": 40.0}})
        assert tab.loc["run", "NPP (Pg C/yr)"] == 40.0 and tab.columns.is_unique
    finally:
        pp.set_cmip6_root(None)


def test_compare_runs(files, grid, tmp_path):
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    with xr.open_dataset(files["ptrc"]) as ds:                   # run B: half the nitrate of run A
        b = ds.load()
    b["NO3"] = b["NO3"] * 0.5
    b.to_netcdf(tmp_path / "ptrc_B.nc")
    fa = {k: files[k] for k in ("mesh", "ptrc", "gridT", "gridV")}
    fb = dict(fa, ptrc=str(tmp_path / "ptrc_B.nc"))
    ra = pp.Run(files=fa, grid=grid, label="A", cache=False)
    rb = pp.Run(files=fb, grid=grid, label="B", cache=False)
    assert ra.has("ptrc") and not ra.has("diad")
    na, nb = ra.field("no3"), rb.field("no3")
    np.testing.assert_allclose(nb.values, 0.5 * na.values, rtol=1e-5, equal_nan=True)
    assert ra.field("thetao", "month").sizes["month"] == 12
    obs = pp.reference_observations({k: files[k] for k in ("woa_t", "woa_s", "woa_n", "woa_o")})
    assert {"thetao", "so", "no3", "o2"} <= set(obs)
    res = pp.compare_runs([ra, rb], obs, variables=["no3", "thetao"], depths=(0,), show=False)
    sc = res["scores"]
    assert list(sc.columns) == ["A", "B", "best"]
    assert sc.loc[("thetao", "WOA23", "rmse"), "best"] == "tie"              # same temperature
    assert sc.loc[("no3", "WOA23", "bias"), "B"] < sc.loc[("no3", "WOA23", "bias"), "A"]
    bud = res["budgets"]
    assert set(bud.index) == {"A", "B"} and "AMOC 26.5°N (Sv)" in bud.columns
    assert np.isfinite(bud.loc["A", "O2 < 60 µmol/kg (10^6 km3)"])
    plt.close("all")


def test_make_report(tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    import nbformat
    src = tmp_path / "notebooks"
    src.mkdir()
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell("# test"),
                nbformat.v4.new_code_cell(
                    "import os, pandas as pd\n"
                    "assert os.environ['PYPISCES_REPORT_SYNTHETIC'] == '1' and os.environ['PYPISCES_YEARS'] == '2000-2001'\n"
                    "label = os.environ['PYPISCES_LABEL']\n"
                    "df = pd.DataFrame({'observations': ['WOA23'], 'bias': [0.1], 'rmse': [0.5], 'corr': [0.9]},"
                    " index=pd.Index(['Temperature'], name='variable'))\n"
                    "df.to_csv(os.path.join(os.environ['PYPISCES_REPORT_DIR'], "
                    "'summary_' + os.environ['PYPISCES_REPORT_NOTEBOOK'] + '.csv'))\n"
                    "print(label)")]
    nbformat.write(nb, src / "1_physics.ipynb")
    bad = nbformat.v4.new_notebook()
    bad.cells = [nbformat.v4.new_code_cell("raise RuntimeError('boom')")]
    nbformat.write(bad, src / "2_nutrients_oxygen.ipynb")
    out = tmp_path / "report"
    path = pp.make_report(synthetic=True, years=(2000, 2001), label="test run", notebooks=["1", "2"],
                          notebooks_dir=str(src), out=str(out), timeout=120, verbose=False)
    page = open(path).read()
    assert "Assessment of test run" in page and "Statistics against the observations" in page
    assert "Temperature" in page and "boom" in page and "error" in page
    assert (out / "1_physics.html").exists() and (out / "2_nutrients_oxygen.ipynb").exists()
    assert "PYPISCES_REPORT_DIR" not in os.environ
