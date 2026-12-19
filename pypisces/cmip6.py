"""CMIP6 models next to a NEMO-PISCES run: find, read, put on the
observation grids, benchmark.

**Archive.** Files are read in the CMIP6 directory layout (DRS)::

    <root>/<activity>/<institution>/<model>/<experiment>/<member>/<table>/<variable>/<grid>/<version>/*.nc

``<root>`` is set with :func:`set_cmip6_root`, ``$PYPISCES_CMIP6_ROOT``, the
``cmip6: root:`` entry of ``datasets.yaml``, or found from the host name
(``cmip6: archives:``, e.g. the IPSL ESPRI mirror). Flat folders of CMIP6
files (``<variable>_<table>_<model>_<experiment>_<member>_<grid>_<dates>.nc``)
are found too.

**Homogenisation** (:func:`open_cmip6`): dims ``time, depth, y, x`` (regular
``gr`` grids become ``y, x`` with 2-D ``lon, lat``), depth in m (CESM writes
cm), longitudes in [-180, 180), and the pypisces units: concentrations in
mmol m-3 (CMIP: mol m-3), chlorophyll in mg m-3 (kg m-3), NPP and POC export in
mg C m-2 d-1 (mol m-2 s-1), CaCO3 / opal export in mmol m-2 d-1, ``fgco2`` in
mol C m-2 yr-1 positive into the ocean (kg m-2 s-1), ``spco2`` in µatm (Pa),
stream functions in Sv (kg s-1).

**Processing.** A monthly 3-D field of one model over 20 years takes 10–30 GB:
only its monthly climatology on the observation grid is kept
(:func:`cmip6_climatology`, a few MB, cached in ``data/derived`` and
recomputed only when the files or the options change). Run
``examples/cmip6_preprocess.py`` once (batch job) to fill the cache; the
notebooks then read it in seconds. Global budgets (:func:`cmip6_global`) use
the model cell areas and volumes (``areacello``, ``volcello``).
"""
import glob
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["CMIP6_MODELS", "CMIP6_VARIABLES", "CMIP6_PERIOD", "set_cmip6_root", "cmip6_root", "cmip6_find",
           "cmip6_inventory", "open_cmip6", "open_cmip6_fx", "cmip6_climatology", "cmip6_global",
           "cmip6_global_table", "plot_cmip6_global"]

#: default models (Earth system models with ocean biogeochemistry) and their institution (DRS)
CMIP6_MODELS = {
    "CNRM-ESM2-1": "CNRM-CERFACS", "IPSL-CM6A-LR": "IPSL", "UKESM1-0-LL": "MOHC", "GFDL-ESM4": "NOAA-GFDL",
    "CESM2": "NCAR", "MPI-ESM1-2-LR": "MPI-M", "NorESM2-LM": "NCC", "CanESM5": "CCCma",
    "ACCESS-ESM1-5": "CSIRO", "MIROC-ES2L": "MIROC", "EC-Earth3-CC": "EC-Earth-Consortium",
}

#: default period (last 20 years of the historical experiment)
CMIP6_PERIOD = (1995, 2014)

_MGC = 12.011e3 * 86400.0                       # mol m-2 s-1 -> mg C m-2 d-1
#: variable -> (table, pypisces units, {source units: factor}, long name)
CMIP6_VARIABLES = {
    "thetao": ("Omon", "degC", {}, "potential temperature"),
    "so": ("Omon", "psu", {}, "salinity"),
    "tos": ("Omon", "degC", {}, "sea surface temperature"),
    "no3": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "nitrate"),
    "po4": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "phosphate"),
    "si": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "silicate"),
    "o2": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "dissolved oxygen"),
    "dfe": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "dissolved iron"),
    "nh4": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "ammonium"),
    "dissic": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "dissolved inorganic carbon"),
    "talk": ("Omon", "mmol/m3", {"mol m-3": 1e3}, "alkalinity"),
    "chl": ("Omon", "mg m-3", {"kg m-3": 1e6}, "chlorophyll"),
    "chlos": ("Omon", "mg m-3", {"kg m-3": 1e6}, "surface chlorophyll"),
    "intpp": ("Omon", "mg C m-2 d-1", {"mol m-2 s-1": _MGC}, "net primary production"),
    "epc100": ("Omon", "mg C m-2 d-1", {"mol m-2 s-1": _MGC}, "POC export at 100 m"),
    "expc": ("Omon", "mg C m-2 d-1", {"mol m-2 s-1": _MGC}, "POC sinking flux"),
    "epcalc100": ("Omon", "mmol C m-2 d-1", {"mol m-2 s-1": 1e3 * 86400}, "CaCO3 export at 100 m"),
    "epsi100": ("Omon", "mmol Si m-2 d-1", {"mol m-2 s-1": 1e3 * 86400}, "opal export at 100 m"),
    "fgco2": ("Omon", "mol C m-2 yr-1", {"kg m-2 s-1": 1e3 / 12.011 * 365.25 * 86400}, "air-sea CO2 flux"),
    "spco2": ("Omon", "uatm", {"Pa": 1e6 / 101325.0}, "surface pCO2"),
    "mlotst": ("Omon", "m", {}, "mixed-layer depth (sigma-t)"),
    "zos": ("Omon", "m", {}, "sea surface height"),
    "siconc": ("SImon", "%", {}, "sea-ice concentration"),
    "msftmz": ("Omon", "Sv", {"kg s-1": 1 / 1.025e9}, "overturning stream function (depth)"),
    "msftyz": ("Omon", "Sv", {"kg s-1": 1 / 1.025e9}, "overturning stream function (depth, grid y)"),
    "areacello": ("Ofx", "m2", {}, "cell area"),
    "volcello": ("Ofx", "m3", {}, "cell volume"),
    "thkcello": ("Ofx", "m", {}, "cell thickness"),
    "deptho": ("Ofx", "m", {}, "sea floor depth"),
    "sftof": ("Ofx", "%", {}, "sea fraction"),
}

_ROOT = None


# ------------------------------------------------------------------ archive
def set_cmip6_root(path):
    """Root of the CMIP6 archive for this session (``None`` resets)."""
    global _ROOT
    _ROOT = None if path is None else os.path.expandvars(os.path.expanduser(str(path)))


def cmip6_root(required=False):
    """Root of the CMIP6 archive: :func:`set_cmip6_root` >
    ``$PYPISCES_CMIP6_ROOT`` > ``cmip6: root`` of ``datasets.yaml`` > an
    archive known for this host (``cmip6: archives``). ``None`` when none is
    set (``required=True`` raises)."""
    from .datasets import datasets_config, hostname
    if _ROOT:
        return _ROOT
    env = os.environ.get("PYPISCES_CMIP6_ROOT", "").strip()
    if env:
        return os.path.expandvars(os.path.expanduser(env))
    cfg = datasets_config().get("cmip6") or {}
    if cfg.get("root"):
        return os.path.expandvars(os.path.expanduser(str(cfg["root"])))
    h = hostname().lower()
    for name, a in (cfg.get("archives") or {}).items():
        if any(str(k).lower() in h for k in a.get("hosts", [])) and a.get("root"):
            return os.path.expandvars(str(a["root"]))
    if required:
        raise FileNotFoundError("no CMIP6 archive: pp.set_cmip6_root(path), $PYPISCES_CMIP6_ROOT or "
                                "cmip6: root: in datasets.yaml")
    return None


_FNAME = re.compile(r"^(?P<var>[^_]+)_(?P<table>[^_]+)_(?P<model>[^_]+)_(?P<exp>[^_]+)_(?P<member>[^_]+)_"
                    r"(?P<grid>g[^_.]+)(?:_(?P<dates>[0-9-]+))?\.nc$")


def cmip6_find(variable, models=None, experiment="historical", member=None, table=None, grid=None, root=None,
               latest=True):
    """Files of ``variable`` in the archive: a DataFrame, one row per model
    (first member in sorted order unless ``member`` is given; ``member`` may
    be a glob such as ``"r1i1p1f*"``), with ``member``, ``grid``,
    ``version``, ``files`` (sorted list) and ``path``. Models without the
    variable are left out. ``grid``: ``"gn"`` (native) is preferred to
    ``"gr"`` when both exist, unless given."""
    root = root or cmip6_root(required=True)
    table = table or CMIP6_VARIABLES.get(variable, ("Omon",))[0]
    models = list(CMIP6_MODELS if models is None else models)
    rows = []
    for mdl in models:
        inst = CMIP6_MODELS.get(mdl, "*")
        exp = experiment if table not in ("Ofx", "fx") else "*"
        pats = [os.path.join(root, "*", inst, mdl, exp, member or "*", table, variable, grid or "g*", "*"),
                os.path.join(root, inst, mdl, exp, member or "*", table, variable, grid or "g*", "*")]
        dirs = sorted({d for p in pats for d in glob.glob(p) if os.path.isdir(d)})
        cands = []
        for d in dirs:
            parts = d.rstrip("/").split(os.sep)
            files = sorted(glob.glob(os.path.join(d, "*.nc")))
            if files:
                cands.append({"model": mdl, "experiment": parts[-6], "member": parts[-5], "grid": parts[-2],
                              "version": parts[-1], "files": files, "path": d})
        if not cands:                                            # flat folder of CMIP6 files
            files = sorted(glob.glob(os.path.join(root, f"{variable}_{table}_{mdl}_{exp}_{member or '*'}_"
                                                        f"{grid or 'g*'}*.nc")))
            groups = {}
            for f in files:
                m = _FNAME.match(os.path.basename(f))
                if m:
                    groups.setdefault((m["exp"], m["member"], m["grid"]), []).append(f)
            cands = [{"model": mdl, "experiment": k[0], "member": k[1], "grid": k[2], "version": "",
                      "files": sorted(v), "path": root} for k, v in groups.items()]
        if not cands:
            continue
        df = pd.DataFrame(cands)
        df["_g"] = (df["grid"] != "gn").astype(int) if grid is None else 0
        df["_m"] = df["member"].map(_member_key)
        df = df.sort_values(["_m", "_g", "version"], ascending=[True, True, not latest])
        rows.append(df.iloc[0].drop(["_g", "_m"]))
    out = pd.DataFrame(rows, columns=["model", "experiment", "member", "grid", "version", "files", "path"])
    return out.set_index("model") if len(out) else out


def _member_key(m):
    nums = [int(x) for x in re.findall(r"\d+", m)]
    return tuple(nums) if nums else (99,)


def cmip6_inventory(variables=None, models=None, experiment="historical", root=None):
    """Which variables each model provides: a DataFrame (model × variable)
    holding the member and grid found, empty where missing."""
    variables = list(variables or ["thetao", "so", "no3", "po4", "si", "o2", "dfe", "chl", "intpp", "epc100",
                                   "fgco2", "spco2", "mlotst", "msftmz", "areacello", "volcello"])
    tab = pd.DataFrame(index=list(CMIP6_MODELS if models is None else models), columns=variables, dtype=object)
    for v in variables:
        f = cmip6_find(v, models=list(tab.index), experiment=experiment, root=root)
        for mdl, r in f.iterrows():
            tab.loc[mdl, v] = f"{r['member']} {r['grid']}"
    return tab.fillna("")


# ------------------------------------------------------------------ reading
def _norm_units(u):
    return re.sub(r"\s+", " ", str(u or "").replace("**", "").replace("^", "")).strip()


def _convert(da, variable):
    spec = CMIP6_VARIABLES.get(variable)
    if spec is None:
        return da
    target, table = spec[1], spec[2]
    u = _norm_units(da.attrs.get("units"))
    f = None
    for src, fac in table.items():
        if u == src or u.replace(".", " ") == src or u.replace("/", " ") == src:
            f = fac
            break
    if f is None and table and u not in (target, ""):
        alt = {"mol/m3": "mol m-3", "kg/m3": "kg m-3", "mol m-2 s-1": "mol m-2 s-1", "kg/m2/s": "kg m-2 s-1",
               "kg s-1": "kg s-1", "kg/s": "kg s-1"}.get(u.replace(" ", "") if "/" in u else u)
        f = table.get(alt)
        if f is None:
            raise ValueError(f"{variable}: units {da.attrs.get('units')!r} not understood (expected "
                             f"{list(table)} or {target})")
    if f is None and table and u == "":
        f = next(iter(table.values()))                          # CMIP standard units
    out = da * f if f else da
    out.attrs = dict(da.attrs, units=target, cmip6_units=da.attrs.get("units", ""))
    if variable == "fgco2":
        out.attrs["positive"] = "into the ocean"
    if variable == "siconc" and float(np.nanmax(out.isel({d: 0 for d in out.dims if d == "time"}).values)) <= 1.0:
        out = out * 100
        out.attrs["units"] = "%"
    return out


_LON = ("longitude", "lon", "nav_lon", "glamt", "TLONG", "plon")
_LAT = ("latitude", "lat", "nav_lat", "gphit", "TLAT", "plat")
_Z = ("lev", "olevel", "depth", "z_t", "deptht", "rho", "z_l")


def _standardise(ds, variable):
    da = ds[variable]
    lon = next((ds[n] for n in _LON if n in ds.variables and ds[n].ndim in (1, 2) and n != variable), None)
    lat = next((ds[n] for n in _LAT if n in ds.variables and ds[n].ndim in (1, 2) and n != variable), None)
    zdim = next((d for d in da.dims if d in _Z), None)
    ren = {}
    if zdim and zdim != "depth":
        ren[zdim] = "depth"
    if "time" not in da.dims:
        tdim = next((d for d in da.dims if "time" in d), None)
        if tdim:
            ren[tdim] = "time"
    da = da.rename(ren)
    if "depth" in da.dims:
        z = da["depth"]
        zu = str(z.attrs.get("units", "")).lower()
        zv = np.asarray(z.values, float)
        if zu in ("cm", "centimeters", "centimetres") or (zu == "" and np.nanmax(zv) > 10000):
            da = da.assign_coords(depth=zv / 100.0)
        else:
            da = da.assign_coords(depth=zv)
        da["depth"].attrs.update(units="m", positive="down")
    hdims = [d for d in da.dims if d not in ("time", "depth")]
    if variable in ("msftmz", "msftyz"):
        return da, None, None                                   # (time, basin, depth, lat): kept as is
    if lon is None or lat is None:
        raise ValueError(f"{variable}: no longitude / latitude in the file")
    if lon.ndim == 1 and lat.ndim == 1:                         # regular grid -> (y, x) with 2-D lon/lat
        ydim, xdim = lat.dims[0], lon.dims[0]
        LON, LAT = np.meshgrid(np.asarray(lon.values, float), np.asarray(lat.values, float))
        da = da.rename({ydim: "y", xdim: "x"})
    else:
        if len(hdims) != 2:
            raise ValueError(f"{variable}: horizontal dims {hdims} not understood")
        ydim, xdim = lon.dims if lon.dims[0] in hdims and lon.dims[1] in hdims else hdims
        LON, LAT = np.asarray(lon.values, float), np.asarray(lat.values, float)
        da = da.rename({ydim: "y", xdim: "x"})
        da = da.transpose(*[d for d in ("time", "depth") if d in da.dims], "y", "x")
    LON = ((LON + 180.0) % 360.0) - 180.0
    drop = [c for c in da.coords if c not in ("time", "depth")]
    da = da.drop_vars(drop).assign_coords(lon=(("y", "x"), LON), lat=(("y", "x"), LAT))
    return da, LON, LAT


def open_cmip6(variable, model, experiment="historical", member=None, grid=None, years=None, root=None,
               table=None, chunks="auto", files=None):
    """One CMIP6 variable of one model, homogenised (see the module
    documentation), lazy. ``years``: (first, last) to select (default
    :data:`CMIP6_PERIOD` for time series; ``None`` keeps all). Returns a
    DataArray with ``attrs`` ``model``, ``member``, ``grid``,
    ``experiment``, ``files``."""
    if files is None:
        f = cmip6_find(variable, [model], experiment, member, table, grid, root)
        if model not in f.index:
            raise FileNotFoundError(f"{model}: no {variable} ({experiment}) in {root or cmip6_root()}")
        r = f.loc[model]
        files, member, grid = r["files"], r["member"], r["grid"]
    kw = dict(combine="by_coords", data_vars="minimal", coords="minimal", compat="override", use_cftime=True)
    with_time = (table or CMIP6_VARIABLES.get(variable, ("Omon",))[0]) not in ("Ofx", "fx")
    try:
        ds = xr.open_mfdataset(files, chunks=chunks if with_time else None, **kw) if len(files) > 1 or with_time \
            else xr.open_dataset(files[0], use_cftime=True)
    except (ValueError, TypeError):
        kw.pop("use_cftime")
        ds = xr.open_mfdataset(files, chunks=chunks if with_time else None, **kw)
    if variable not in ds:
        cand = [v for v in ds.data_vars if v.lower() == variable.lower()]
        if not cand:
            raise KeyError(f"{variable} not in {files[0]}")
        ds = ds.rename({cand[0]: variable})
    da, _, _ = _standardise(ds, variable)
    if "time" in da.dims:
        da = _to_datetime(da)
        y0, y1 = CMIP6_PERIOD if years is None else years
        if years is not False:
            sub = da.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
            if sub.sizes["time"] == 0:
                t = da["time"].values
                raise ValueError(f"{model} {variable}: no time step in {y0}-{y1} (file: {str(t[0])[:7]} – "
                                 f"{str(t[-1])[:7]})")
            if sub.sizes["time"] < 12 * (y1 - y0 + 1):
                print(f"[cmip6] {model} {variable}: {sub.sizes['time']} months in {y0}-{y1}")
            da = sub
    da = _convert(da, variable)
    da.name = variable
    da.attrs.update(model=model, member=member or "", grid=grid or "", experiment=experiment,
                    long_name=CMIP6_VARIABLES.get(variable, (None, None, None, variable))[3],
                    files=";".join(files[:3]) + (" ..." if len(files) > 3 else ""))
    return da


def _to_datetime(da):
    """cftime calendars (noleap, 360_day) -> numpy datetimes on the 15th."""
    t = da["time"].values
    if len(t) and not np.issubdtype(np.asarray(t).dtype, np.datetime64):
        idx = pd.to_datetime([f"{x.year:04d}-{x.month:02d}-15" for x in t])
        da = da.assign_coords(time=idx)
    return da


def open_cmip6_fx(variable, model, root=None, grid=None):
    """A fixed field (``areacello``, ``volcello``, ``thkcello``, ``deptho``,
    ``sftof``) of a model, any experiment and member (piControl, historical...),
    homogenised like :func:`open_cmip6`; ``None`` when not in the archive."""
    for exp in ("historical", "piControl", "*"):
        f = cmip6_find(variable, [model], exp, None, "Ofx", grid, root)
        if model in f.index:
            files = f.loc[model, "files"]
            ds = xr.open_mfdataset(files, combine="by_coords") if len(files) > 1 else xr.open_dataset(files[0])
            da, _, _ = _standardise(ds, variable)
            if "time" in da.dims:
                da = da.isel(time=0, drop=True)
            return da.load()
    return None


# ------------------------------------------------------------------ processing
def _obs_tag(obs):
    h = hashlib.md5()
    for c in ("lon", "lat", "depth"):
        if c in obs.coords:
            h.update(np.asarray(obs[c].values, float).round(4).tobytes())
    return h.hexdigest()[:10]


def _spacing_km(lon, lat):
    from .regrid import lonlat_to_xyz
    xyz = lonlat_to_xyz(lon.ravel(), lat.ravel())
    from scipy.spatial import cKDTree
    sub = xyz[np.isfinite(xyz).all(1)][:: max(1, xyz.shape[0] // 5000)]
    d, _ = cKDTree(xyz[np.isfinite(xyz).all(1)]).query(sub, k=2)
    return float(np.median(d[:, 1])) * 6371.0


def _to_obs_grid(da, obs, method="idw", mask=True):
    """A homogenised CMIP6 field (y, x with 2-D lon/lat) on the grid of
    ``obs`` (regular lat/lon, optional depth)."""
    from .regrid import PointInterpolator, interp_depth
    lon, lat = np.asarray(da["lon"].values), np.asarray(da["lat"].values)
    first = da.isel({d: 0 for d in da.dims if d not in ("y", "x")})
    valid = np.isfinite(np.asarray(first.values)) & np.isfinite(lon) & np.isfinite(lat)
    if not valid.any():
        valid = np.isfinite(lon) & np.isfinite(lat)
    olon, olat = np.asarray(obs["lon"].values, float), np.asarray(obs["lat"].values, float)
    LON, LAT = np.meshgrid(olon, olat)
    spacing = max(_spacing_km(lon[valid], lat[valid]), 111.0 * float(np.median(np.abs(np.diff(olat)))))
    pi = PointInterpolator(np.where(valid, lon, 0), np.where(valid, lat, 0), LON, LAT, method=method, k=4,
                           max_dist_km=2.5 * spacing, src_valid=valid, nearest_mask=False)
    out = pi(da.drop_vars(["lon", "lat"]), ("lat", "lon"), {"lat": olat, "lon": olon})
    if "depth" in out.dims and "depth" in obs.dims:
        out = interp_depth(out, obs["depth"].values)
    if mask:
        m = obs.notnull()
        for d in [d for d in m.dims if d not in out.dims]:
            m = m.any(d)
        out = out.where(m)
    out.attrs = dict(da.attrs)
    return out


def cmip6_climatology(variable, model, obs=None, experiment="historical", years=CMIP6_PERIOD, member=None,
                      kind="month", depth=None, root=None, cache=True, overwrite=False, verbose=True):
    """Climatology of a CMIP6 variable of one model, on the grid of ``obs``.

    ``kind``: ``"month"`` (monthly climatology, dim ``month``) or ``"mean"``
    (time mean). ``obs``: observation field on a regular grid (lat, lon,
    optional depth): the model is interpolated horizontally (inverse distance
    of the 4 nearest wet cells, any model grid), vertically to the observed
    levels, and masked where ``obs`` has no data. ``obs=None`` keeps the model
    grid. ``depth``: a level (m) to keep only (e.g. 0 for surface fields).
    The result is cached in ``data/derived`` (``cmip6_<model>_<variable>...``)
    and recomputed only when the files or the options change."""
    from .derived import cached
    f = cmip6_find(variable, [model], experiment, member, None, None, root)
    if model not in f.index:
        raise FileNotFoundError(f"{model}: no {variable} ({experiment})")
    r = f.loc[model]
    tag = _obs_tag(obs) if obs is not None else "native"
    name = f"cmip6_{model}_{variable}_{experiment}_{r['member']}_{years[0]}-{years[1]}_{kind}" \
           f"{'' if depth is None else f'_z{depth:g}'}_{tag}"
    params = {"files": [os.path.basename(x) for x in r["files"]], "kind": kind, "years": list(years),
              "depth": depth, "obs": tag, "v": 1}

    def compute():
        da = open_cmip6(variable, model, experiment, r["member"], r["grid"], years, files=r["files"])
        if depth is not None and "depth" in da.dims:
            da = da.sel(depth=depth, method="nearest", drop=True)
        if kind == "month":
            c = da.groupby("time.month").mean("time")
        else:
            c = da.mean("time")
        c = c.compute()
        if obs is not None:
            c = _to_obs_grid(c, obs)
        c.attrs = dict(da.attrs, period=f"{years[0]}-{years[1]}", climatology=kind)
        return c.rename(variable)

    out = cached(name, compute, sources=r["files"], params=params, overwrite=overwrite, cache=cache,
                 verbose=verbose)
    return out


def _area_of(da, model, root):
    a = open_cmip6_fx("areacello", model, root)
    if a is not None and a.shape == da.isel({d: 0 for d in da.dims if d not in ("y", "x")}).shape:
        return a
    from .regrid import EARTH_RADIUS_KM
    lat = np.deg2rad(np.asarray(da["lat"].values, float))
    lon = np.asarray(da["lon"].values, float)
    if np.allclose(lat, lat[:, :1]) and np.allclose(lon, lon[:1, :]):      # regular grid
        dlat = np.gradient(lat[:, 0])[:, None]
        dlon = np.deg2rad(np.abs(np.gradient(lon[0])))[None, :]
        return xr.DataArray((EARTH_RADIUS_KM * 1e3) ** 2 * np.cos(lat) * np.abs(dlat) * dlon, dims=("y", "x"))
    raise FileNotFoundError(f"{model}: no areacello for a curvilinear grid")


def _volume_of(da, model, root):
    v = open_cmip6_fx("volcello", model, root)
    if v is not None and "depth" in v.dims and v.sizes["depth"] == da.sizes.get("depth"):
        return v.assign_coords(depth=da["depth"])
    a = _area_of(da, model, root)
    t = open_cmip6_fx("thkcello", model, root)
    if t is not None and "depth" in t.dims and t.sizes["depth"] == da.sizes.get("depth"):
        return (a * t).assign_coords(depth=da["depth"])
    z = np.asarray(da["depth"].values, float)
    edges = np.r_[0.0, 0.5 * (z[1:] + z[:-1]), z[-1] + 0.5 * (z[-1] - z[-2])]
    return a * xr.DataArray(np.diff(edges), dims="depth", coords={"depth": da["depth"]})


def cmip6_global(model, metrics=("npp", "export", "fgco2", "caco3", "opal", "omz60", "omz20", "amoc"),
                 experiment="historical", years=CMIP6_PERIOD, root=None, cache=True, overwrite=False, verbose=True):
    """Global budgets of one CMIP6 model over ``years`` (time mean): NPP,
    POC export at 100 m, air-sea CO2 flux (Pg C yr-1, positive into the
    ocean), CaCO3 export (Pg C yr-1), opal export (Tmol Si yr-1), volume of
    the waters with O2 below 60 and 20 µmol/kg (10^6 km3; mol m-3 to µmol/kg
    with 1025 kg m-3) and the AMOC at 26.5°N (Sv, maximum over depth of the
    Atlantic stream function). Metrics whose variables are missing are NaN.
    Cached in ``data/derived`` (``overwrite=True`` after the archive
    changes). Returns a dict."""
    from .derived import cached
    spec = {"npp": ("intpp", 365.25e-18, "Pg C yr-1"), "export": ("epc100", 365.25e-18, "Pg C yr-1"),
            "caco3": ("epcalc100", 365.25e-15 * 12.011e-3, "Pg C yr-1"),
            "opal": ("epsi100", 365.25e-15, "Tmol Si yr-1")}
    out = {}

    def one(metric):
        if metric in spec:
            var, fac, units = spec[metric]
            da = open_cmip6(var, model, experiment, years=years, root=root).mean("time").compute()
            a = _area_of(da, model, root)
            return float((da.fillna(0) * a.drop_vars(["lon", "lat"], errors="ignore")).sum()) * fac
        if metric == "fgco2":
            da = open_cmip6("fgco2", model, experiment, years=years, root=root).mean("time").compute()
            a = _area_of(da, model, root)
            return float((da.fillna(0) * a.drop_vars(["lon", "lat"], errors="ignore")).sum()) * 12.011e-15
        if metric.startswith("omz"):
            thr = float(metric[3:]) * 1.025                        # µmol/kg -> mmol/m3
            da = open_cmip6("o2", model, experiment, years=years, root=root).mean("time").compute()
            v = _volume_of(da, model, root)
            return float((v * ((da < thr) & da.notnull())).sum()) * 1e-15
        if metric == "amoc":
            for var in ("msftmz", "msftyz"):
                try:
                    da = open_cmip6(var, model, experiment, years=years, root=root)
                    break
                except FileNotFoundError:
                    da = None
            if da is None:
                raise FileNotFoundError("no msftmz / msftyz")
            bdim = next((d for d in da.dims if d in ("basin", "sector", "3basin", "region")), None)
            if bdim is not None:
                names = [str(x).lower() for x in da[bdim].values] if da[bdim].dtype.kind in "SUO" else \
                    [str(x).lower() for x in np.ravel(da.coords.get("sector", da[bdim]).values)]
                k = next((i for i, n in enumerate(names) if "atlantic" in n), 0)
                da = da.isel({bdim: k})
            ldim = next(d for d in da.dims if d not in ("time", "depth"))
            lat = da[ldim] if ldim in da.coords else da["lat"]
            psi = da.mean("time").sel({ldim: 26.5}, method="nearest") if ldim in da.coords else \
                da.mean("time").isel({ldim: int(np.argmin(np.abs(np.asarray(lat) - 26.5)))})
            return float(psi.max())
        raise ValueError(metric)

    for metric in metrics:
        name = f"cmip6_global_{model}_{metric}_{experiment}_{years[0]}-{years[1]}"

        def compute(metric=metric):
            try:
                return xr.DataArray(one(metric), name=metric)
            except (FileNotFoundError, KeyError, ValueError) as err:
                if verbose:
                    print(f"[cmip6] {model} {metric}: {err}")
                return xr.DataArray(np.nan, name=metric)

        try:
            val = cached(name, compute, params={"v": 2}, cache=cache, overwrite=overwrite, verbose=False)
        except Exception as err:                                  # noqa: BLE001
            if verbose:
                print(f"[cmip6] {model} {metric}: {err}")
            val = xr.DataArray(np.nan)
        out[metric] = float(val)
    return out


_GLOBAL_LABELS = {"npp": "NPP (Pg C/yr)", "export": "POC export 100 m (Pg C/yr)",
                  "fgco2": "air-sea CO2 flux (Pg C/yr, into the ocean)", "caco3": "CaCO3 export 100 m (Pg C/yr)",
                  "opal": "opal export 100 m (Tmol Si/yr)", "omz60": "O2 < 60 µmol/kg (10^6 km3)",
                  "omz20": "O2 < 20 µmol/kg (10^6 km3)", "amoc": "AMOC 26.5°N (Sv)"}


def cmip6_global_table(models=None, extra=None, **kwargs):
    """:func:`cmip6_global` for several models, as a DataFrame (model ×
    metric, readable column names). ``extra``: ``{label: {metric: value}}``
    rows to add (e.g. the NEMO-PISCES run)."""
    rows = {m: cmip6_global(m, **kwargs) for m in (CMIP6_MODELS if models is None else models)}
    inv = {v: k for k, v in _GLOBAL_LABELS.items()}
    for label, vals in (extra or {}).items():                    # readable or short metric names
        rows[label] = {inv.get(k, k): v for k, v in vals.items()}
    tab = pd.DataFrame(rows).T
    return tab.rename(columns=_GLOBAL_LABELS)


#: published ranges per global metric (from :data:`pypisces.budgets.LITERATURE`), drawn by :func:`plot_cmip6_global`
_RANGES = {"NPP (Pg C/yr)": "NPP", "POC export 100 m (Pg C/yr)": "POC export (base of the euphotic zone / 100 m)",
           "CaCO3 export 100 m (Pg C/yr)": "CaCO3 export"}


def plot_cmip6_global(table, highlight=None, obs=None, ncols=4, figsize=None, title=None):
    """One bar panel per global metric of :func:`cmip6_global_table`: every
    model, ``highlight`` (e.g. the NEMO-PISCES run) in red, observation-based
    values (``obs``: ``{column: value}``) as a dashed line and the published
    ranges (:data:`pypisces.budgets.LITERATURE`) shaded. Returns ``(fig, axes)``."""
    import matplotlib.pyplot as plt
    from .budgets import LITERATURE
    cols = [c for c in table.columns if table[c].notnull().any()]
    n = len(cols)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (4.6 * ncols, 3.6 * nrows + 0.8), squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        v = table[c]
        colors = ["#c0392b" if i == highlight else "#5b7fa3" for i in v.index]
        ax.bar(range(len(v)), v.values, color=colors)
        ax.set_xticks(range(len(v)))
        ax.set_xticklabels(v.index, rotation=70, ha="right", fontsize="x-small")
        ax.set_title(c, fontsize="small")
        key = _RANGES.get(c)
        if key and LITERATURE.get(key, (None, None))[1] is not None:
            lo, hi = LITERATURE[key][1]
            ax.axhspan(lo, hi, color="0.88", zorder=0, label="published range")
        if obs and c in obs and np.isfinite(obs[c]):
            ax.axhline(obs[c], color="k", ls="--", lw=1.5, label="observations")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="x-small")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontsize="large")
    fig.tight_layout()
    return fig, axes
