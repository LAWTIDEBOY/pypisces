"""Surface ocean pCO2 and air-sea CO2 fluxes of Chau et al. (2022).

Copernicus Marine product ``MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008``
(doi:10.48670/moi-00047), the CMEMS-LSCE-FFNN reconstruction: an ensemble of
feed-forward neural networks maps the SOCAT fCO2 data with SSS, SST, SSH,
chlorophyll, mixed-layer depth and atmospheric CO2; fluxes use the
Wanninkhof (2014) transfer velocity. Monthly, 0.25°, global (open and
coastal ocean), from 1985:

* ``cmems_obs-mob_glo_bgc-car_my_irr-i`` (multi-year, to ~2 years before
  present) and ``cmems_obs-mob_glo_bgc-car_nrt_irr-i`` (near real time);
* ``spco2`` (µatm), ``fgco2`` (mol C m-2 yr-1, **positive into the ocean**,
  already scaled by the ice-free fraction, no riverine correction), ``ph``
  (total scale), ``talk`` and ``tco2`` (µmol/kg), ``omega_ar``,
  ``omega_ca``, each with ``<name>_uncertainty`` (one standard deviation).

Download needs a free Copernicus Marine account and the toolbox
(``pip install copernicusmarine``; ``pp.cmems_login()`` once). Files go to
``<data>/obs/cmems/chau2022``.

Reference: Chau, T. T. T., Gehlen, M. and Chevallier, F. (2022). A seamless
ensemble-based reconstruction of surface ocean pCO2 and air-sea CO2 fluxes
over the global coastal and open oceans. Biogeosciences 19, 1087-1109,
doi:10.5194/bg-19-1087-2022.
"""
from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import xarray as xr

PRODUCT_ID = "MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008"
DATASETS = {"my": "cmems_obs-mob_glo_bgc-car_my_irr-i", "nrt": "cmems_obs-mob_glo_bgc-car_nrt_irr-i"}
DOI = "10.48670/moi-00047"
CITATION = ("Chau, T. T. T., Gehlen, M. and Chevallier, F. (2022). A seamless ensemble-based reconstruction of "
            "surface ocean pCO2 and air-sea CO2 fluxes over the global coastal and open oceans. Biogeosciences 19, "
            "1087-1109, doi:10.5194/bg-19-1087-2022; Copernicus Marine product "
            "MULTIOBS_GLO_BGC_CARBON_SURFACE_MYNRT_015_008, doi:10.48670/moi-00047")
#: Variables: name -> (units, long name).
VARIABLES = {
    "spco2": ("uatm", "surface partial pressure of CO2 in sea water"),
    "fgco2": ("mol m-2 yr-1", "air-sea CO2 flux as carbon, positive into the ocean"),
    "ph": ("1", "sea water pH, total scale"),
    "talk": ("umol/kg", "total alkalinity"),
    "tco2": ("umol/kg", "dissolved inorganic carbon"),
    "omega_ar": ("1", "aragonite saturation state"),
    "omega_ca": ("1", "calcite saturation state"),
}
DEFAULT_VARIABLES = ("spco2", "fgco2", "spco2_uncertainty", "fgco2_uncertainty")
MOLAR_MASS_C = 12.011e-3          # kg/mol
SECONDS_PER_YEAR = 365.25 * 86400
PA_TO_UATM = 1e6 / 101325.0



def chau2022_dir(create=True):
    """``<data>/obs/cmems/chau2022``."""
    from .paths import obs_dir
    return obs_dir("cmems", "chau2022", create=create)


def download_chau2022(variables=DEFAULT_VARIABLES, datasets=("my", "nrt"), start="1985-01-01", end=None, bbox=None,
                      directory=None, overwrite=False, dry_run=False, verbose=True):
    """Download the Chau et al. (2022) product (once) with the Copernicus
    Marine toolbox.

    Parameters
    ----------
    variables : default pCO2, flux and their uncertainties; ``"all"`` for
        the 7 variables and their uncertainties.
    datasets : "my" (multi-year, 1985 to ~2 years ago) and/or "nrt".
    start, end : period (``end=None``: up to the latest month).
    bbox : optional (lon_min, lon_max, lat_min, lat_max).

    Returns ``{dataset: path}``. Files already present are kept
    (``overwrite=True`` to download again).
    """
    from .cmems import cmems_subset
    if variables == "all":
        variables = [v for k in VARIABLES for v in (k, f"{k}_uncertainty")]
    directory = chau2022_dir() if directory is None else os.fspath(directory)
    os.makedirs(directory, exist_ok=True)
    tag = "_".join(sorted({v.replace("_uncertainty", "") for v in variables}))
    out = {}
    for kind in (datasets if not isinstance(datasets, str) else (datasets,)):
        s = (start or "")[:7].replace("-", "")
        e = (end or "latest")[:7].replace("-", "")
        fname = f"chau2022_{kind}_{tag}_{s}-{e}" + ("" if bbox is None else "_bbox") + ".nc"
        path = os.path.join(directory, fname)
        if os.path.exists(path) and not overwrite:
            if verbose:
                print("already there:", path)
            out[kind] = path
            continue
        if verbose:
            print(f"Chau et al. (2022) {kind}: {DATASETS[kind]} -> {path}")
        out[kind] = cmems_subset(DATASETS[kind], variables=list(variables), start_datetime=start if kind == "my" else None,
                                 end_datetime=end, bbox=bbox, output_directory=directory, output_filename=fname,
                                 skip_existing=not overwrite, dry_run=dry_run)
    return out


def _standardise(ds):
    ren = {}
    for c in list(ds.coords) + list(ds.dims):
        cl = c.lower()
        if cl in ("latitude", "nav_lat", "y") and "lat" not in ds.variables:
            ren[c] = "lat"
        elif cl in ("longitude", "nav_lon", "x") and "lon" not in ds.variables:
            ren[c] = "lon"
    ds = ds.rename(ren)
    if "depth" in ds.dims and ds.sizes["depth"] == 1:
        ds = ds.isel(depth=0, drop=True)
    ds = ds.assign_coords(lon=(ds["lon"] + 180) % 360 - 180).sortby("lon").sortby("lat")
    return ds


def _area_coarsen(da, factor):
    w = np.cos(np.deg2rad(da["lat"])) * xr.ones_like(da["lon"], dtype=float)
    valid = da.notnull()
    num = (da.fillna(0) * w).coarsen(lat=factor, lon=factor, boundary="trim").sum()
    den = (w * valid).coarsen(lat=factor, lon=factor, boundary="trim").sum()
    return (num / den).where(den > 0).assign_attrs(da.attrs)


def open_chau2022(paths=None, variables=None, coarsen=None, start=None, end=None):
    """Read the Chau et al. (2022) files as one monthly Dataset (time, lat,
    lon), the multi-year dataset first and the near-real-time months after
    it. ``coarsen=4`` averages 4 x 4 cells (0.25° -> 1°, area-weighted),
    which is enough to compare with a 1° or coarser model and 16 times
    lighter. Units and the sign convention are in the attributes."""
    if paths is None:
        files = sorted(glob.glob(os.path.join(chau2022_dir(create=False), "*.nc")))
    elif isinstance(paths, (str, os.PathLike)) and os.path.isdir(paths):
        files = sorted(glob.glob(os.path.join(os.fspath(paths), "*.nc")))
    else:
        files = [os.fspath(p) for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths)]
    if not files:
        raise FileNotFoundError("no Chau et al. (2022) file: run pp.download_chau2022() first "
                                f"(folder {chau2022_dir(create=False)})")
    files.sort(key=lambda f: (0 if "_my" in os.path.basename(f) else 1, f))   # multi-year first
    parts = []
    for f in files:
        d = _standardise(xr.open_dataset(f))
        keep = [v for v in d.data_vars if variables is None or v in variables or v.replace("_uncertainty", "") in variables]
        parts.append(d[keep])
    ds = xr.concat(parts, dim="time", data_vars="all", join="outer") if len(parts) > 1 else parts[0]
    ds = ds.sortby("time")
    ds = ds.isel(time=~ds.indexes["time"].duplicated(keep="first"))
    if start is not None or end is not None:
        ds = ds.sel(time=slice(start, end))
    for v in ds.data_vars:
        base = v.replace("_uncertainty", "")
        if base in VARIABLES:
            units, lname = VARIABLES[base]
            ds[v].attrs.update(units=units, long_name=lname + (" (1-sigma uncertainty)" if v != base else ""))
    if coarsen:
        ds = xr.Dataset({v: _area_coarsen(ds[v], coarsen) for v in ds.data_vars}, attrs=ds.attrs)
    ds.attrs.update(title="Chau et al. (2022) CMEMS-LSCE-FFNN surface carbon", citation=CITATION, doi=DOI,
                    fgco2_sign="positive into the ocean")
    return ds


# ------------------------------------------------------------ model side
MODEL_NAMES = {
    "fgco2": ("fgco2", "Cflx", "co2flux", "fco2", "fgco2_surf"),
    "spco2": ("spco2", "pCO2sea", "spco2_surf", "pco2", "pco2sea", "pCO2"),
}


def find_model_carbon(ds, kind="fgco2"):
    """Name of the model air-sea CO2 flux (``kind="fgco2"``) or surface
    pCO2 (``"spco2"``) in a PISCES/CMIP output (``diad_T``, ``ptrc_T``...)."""
    for n in MODEL_NAMES[kind]:
        if n in ds.data_vars:
            return n
    raise KeyError(f"no {kind} variable among {MODEL_NAMES[kind]} in the dataset: pass the name")


def to_chau_units(da, kind="fgco2", units=None, positive="into_ocean"):
    """Convert a model surface pCO2 or air-sea CO2 flux to the units and
    sign of the Chau et al. product.

    * ``kind="spco2"``: Pa -> µatm (×10⁶/101325); µatm/ppm kept.
    * ``kind="fgco2"``: kg C m-2 s-1 (CMIP ``fgco2``), mol m-2 s-1,
      mmol m-2 d-1, g C m-2 yr-1 or mol m-2 yr-1 -> mol C m-2 yr-1, and
      ``positive``: "into_ocean" (CMIP ``fgco2``, and PISCES ``Cflx`` =
      downward minus upward flux in most versions) or "out_of_ocean"
      (outgassing positive), flipped to into-the-ocean positive.

    ``units`` overrides ``da.attrs["units"]``. Check the sign convention of
    your PISCES version (``p4zflx.F90``) before comparing fluxes.
    """
    u = (units or da.attrs.get("units", "")).replace(" ", "").replace("^", "").replace("**", "").lower()
    if kind == "spco2":
        if u in ("pa",):
            f = PA_TO_UATM
        elif u in ("uatm", "µatm", "microatm", "ppm", "ppmv", ""):
            f = 1.0
        elif u in ("atm",):
            f = 1e6
        else:
            raise ValueError(f"unknown pCO2 units {u!r}: pass units=")
        return (da * f).assign_attrs(da.attrs, units="uatm")
    table = {
        "kgm-2s-1": SECONDS_PER_YEAR / MOLAR_MASS_C, "kgcm-2s-1": SECONDS_PER_YEAR / MOLAR_MASS_C,
        "kg/m2/s": SECONDS_PER_YEAR / MOLAR_MASS_C,
        "molm-2s-1": SECONDS_PER_YEAR, "mol/m2/s": SECONDS_PER_YEAR, "molcm-2s-1": SECONDS_PER_YEAR,
        "mol/m2/s1": SECONDS_PER_YEAR,
        "mmolm-2d-1": 365.25e-3, "mmol/m2/d": 365.25e-3, "mmol/m2/day": 365.25e-3,
        "gcm-2yr-1": 1 / 12.011, "gc/m2/yr": 1 / 12.011,
        "molm-2yr-1": 1.0, "mol/m2/yr": 1.0, "molcm-2yr-1": 1.0,
    }
    if u not in table:
        raise ValueError(f"unknown flux units {u!r}: pass units= (e.g. 'mol/m2/s', 'kg m-2 s-1')")
    sign = {"into_ocean": 1.0, "out_of_ocean": -1.0}[positive]
    out = da * table[u] * sign
    return out.assign_attrs(da.attrs, units="mol m-2 yr-1", positive="into the ocean")


# ----------------------------------------------------------- diagnostics
def co2_flux_budget(fgco2, grid=None, regions=None, ice_free=None):
    """Area-integrated air-sea CO2 flux (Pg C yr-1, positive = ocean sink).

    ``fgco2``: mol C m-2 yr-1 (positive into the ocean), on the ORCA grid
    (``grid``) or a regular grid (``grid=None``). ``regions``: ``{name:
    mask}`` or a :class:`~pypisces.RegionMask` on the same grid (default:
    global, and north / south of 30°N/S and the tropics). Missing values
    count as zero flux. Returns a Dataset with ``flux`` (region, time)."""
    from .diagnostics import regular_area
    from .regions import RegionMask
    if grid is not None:
        area = (grid.area * grid.mask2d).drop_vars(["lon", "lat"], errors="ignore")
        lat = grid.lat.drop_vars(["lon", "lat"], errors="ignore")
        dims = ("y", "x")
        f = fgco2.drop_vars([c for c in ("lon", "lat") if c in fgco2.coords and fgco2[c].ndim > 1])
    else:
        area = regular_area(fgco2.isel({d: 0 for d in fgco2.dims if d not in ("lat", "lon")}))
        lat = fgco2["lat"] * xr.ones_like(fgco2["lon"], dtype=float)
        dims = ("lat", "lon")
        f = fgco2
    if regions is None:
        regions = {"global": lat > -999, "north of 30°N": lat >= 30, "tropics 30°S-30°N": abs(lat) < 30,
                   "south of 30°S": lat <= -30}
    elif isinstance(regions, RegionMask):
        regions = {r: regions.mask(r).drop_vars(["lon", "lat"], errors="ignore") for r in regions.regions}
    out = []
    for name, m in regions.items():
        w = area.where(m, 0.0)
        out.append((f.fillna(0.0) * w).sum(dims) * MOLAR_MASS_C * 1e-12)       # mol/yr * kg/mol -> Pg
    flux = xr.concat(out, dim="region").assign_coords(region=list(regions))
    return xr.Dataset({"flux": flux.assign_attrs(units="PgC/yr", long_name="air-sea CO2 flux (positive: sink)")})


def compare_surface_carbon(model, grid, obs, method="idw", period=None, verbose=True):
    """Compare a model field (pCO2 in µatm or flux in mol C m-2 yr-1,
    converted with :func:`to_chau_units`) with the Chau et al. product.

    The model monthly time series is regridded onto the product grid
    (coarsen the product first, ``open_chau2022(coarsen=4)``) over the
    common months (printed with both periods; with none, a WARNING and
    ``(None, None)``). Returns ``(model_on_obs, stats)``: ``stats`` has the
    area-weighted bias, rmse, corr and std_ratio of the time-mean maps
    (``space``), of the mean seasonal cycle anomalies pooled in space and
    time (``seasonal``), of the monthly anomalies (``interannual``), and the
    correlation of the global-mean series (``corr_global_series``)."""
    from .regrid import RegularRegridder
    from .diagnostics import regular_area
    o = obs
    if period is not None:
        model = model.sel(time=slice(str(period[0]), str(period[1])))
        o = o.sel(time=slice(str(period[0]), str(period[1])))
    rg = RegularRegridder(grid, lon=o["lon"].values, lat=o["lat"].values, method=method)
    m = rg(model)
    mk = m["time"].dt.strftime("%Y-%m").values
    ok_ = o["time"].dt.strftime("%Y-%m").values
    common = sorted(set(mk) & set(ok_))
    from .periods import check_overlap
    check_overlap(model, o, "Chau et al. (2022)", verbose=verbose)
    if not common:                                    # warning printed by check_overlap
        return None, None
    m = m.isel(time=[list(mk).index(c) for c in common])
    o = o.isel(time=[list(ok_).index(c) for c in common])
    m = m.assign_coords(time=o["time"].values)
    valid = m.notnull() & o.notnull()
    m, o = m.where(valid), o.where(valid)
    w = regular_area(o.isel(time=0)) * xr.ones_like(o)

    def stats(a, b, ww):
        ok = a.notnull() & b.notnull()
        a, b, ww = a.where(ok), b.where(ok), ww.where(ok)
        sw = ww.sum()
        am, bm = (a * ww).sum() / sw, (b * ww).sum() / sw
        sa = np.sqrt((((a - am) ** 2) * ww).sum() / sw)
        sb = np.sqrt((((b - bm) ** 2) * ww).sum() / sw)
        c = (((a - am) * (b - bm)) * ww).sum() / sw / (sa * sb)
        return {"bias": float(am - bm), "rmse": float(np.sqrt((((a - b) ** 2) * ww).sum() / sw)),
                "corr": float(c), "std_ratio": float(sa / sb), "model_mean": float(am), "obs_mean": float(bm)}

    w2 = w.isel(time=0)
    res = {"space": stats(m.mean("time"), o.mean("time"), w2)}
    mc, oc = m.groupby("time.month").mean("time"), o.groupby("time.month").mean("time")
    res["seasonal"] = stats(mc - mc.mean("month"), oc - oc.mean("month"), w2 * xr.ones_like(mc))
    ma, oa = m.groupby("time.month") - mc, o.groupby("time.month") - oc
    res["interannual"] = stats(ma, oa, w)
    gm = (m * w).sum(("lat", "lon")) / (w * valid).sum(("lat", "lon"))
    go = (o * w).sum(("lat", "lon")) / (w * valid).sum(("lat", "lon"))
    st = xr.Dataset({k: ("component", [res[c][k] for c in res]) for k in res["space"]},
                    coords={"component": list(res)})
    st["corr_global_series"] = float(np.corrcoef(gm.values, go.values)[0, 1]) if gm.size > 2 else np.nan
    st.attrs["months"] = f"{common[0]} to {common[-1]} ({len(common)})"
    return m.assign_attrs(model.attrs), st


def plot_co2_flux_budget(model=None, obs=None, regions=None, model_label="model", obs_label="Chau et al. (2022)",
                         axes=None, figsize=None, annual=True):
    """Time series (annual means) and mean seasonal cycle of the
    integrated CO2 flux (PgC/yr) from :func:`co2_flux_budget`, for each
    region, model against the product. Returns ``(fig, axes)``; with no
    month in common, a WARNING and ``(None, None)``."""
    import matplotlib.pyplot as plt
    if model is not None and obs is not None:
        from .periods import check_overlap
        if check_overlap(model, obs, "CO2 flux budget").size == 0:
            return None, None                          # warning printed: nothing plotted
    ref = model if model is not None else obs
    regs = list(ref["region"].values) if regions is None else list(regions)
    if axes is None:
        fig, axes = plt.subplots(len(regs), 2, figsize=figsize or (14, 2.9 * len(regs)), squeeze=False,
                                 gridspec_kw={"width_ratios": [3, 1.2]}, constrained_layout=True)
    else:
        fig = np.ravel(axes)[0].figure
    for row, r in zip(axes, regs):
        for data, lab, col in ((model, model_label, "k"), (obs, obs_label, "tab:orange")):
            if data is None:
                continue
            s = data["flux"].sel(region=r)
            ts = s.groupby("time.year").mean("time") if annual else s
            x = ts["year"].values if annual else ts["time"].values
            row[0].plot(x, ts.values, color=col, lw=2 if lab == model_label else 1.5, label=lab)
            row[1].plot(range(1, 13), s.groupby("time.month").mean("time").values, color=col, marker="o", ms=3)
        row[0].set_title(f"{r}: {'annual ' if annual else ''}air-sea CO2 flux (positive: sink)", fontsize=10)
        row[0].set_ylabel("PgC/yr")
        row[1].set_title("mean seasonal cycle", fontsize=10)
        row[1].set_xticks(range(1, 13))
        row[1].set_xticklabels(list("JFMAMJJASOND"))
        for a in row:
            a.axhline(0, color="0.6", lw=0.6)
            a.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    return fig, axes
