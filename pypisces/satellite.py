"""Satellite net primary production (NPP) and chlorophyll a: readers of
the pre-processed atlases of the pypisces data repository
(:mod:`pypisces.datarepo`) and the matching model fields.

Datasets
--------
* **CbPM and VGPM global NPP** (``CBPM_CLIM.mat``, ``VGPM_CLIM.mat``):
  monthly climatologies of the Oregon State University "Ocean Productivity"
  standard products computed from MODIS (Aqua) over 2002-2024
  (https://orca.science.oregonstate.edu/carbon2.model.php,
  .../vgpm.model.php), averaged by month and put on a 1° grid. Variable
  ``NPP_CLIM`` (180 latitudes from 89.5°S to 89.5°N, 360 longitudes from
  179.5°W, 12 months), mg C m-2 d-1, NaN where there is no data (land, sea
  ice, polar night). The two algorithms bracket the satellite estimates:
  VGPM (Behrenfeld and Falkowski 1997) derives NPP from chlorophyll and a
  temperature-dependent photosynthetic efficiency; CbPM (Westberry et al.
  2008) from phytoplankton carbon (backscatter) and growth rates (Chl:C).
* **Southern Ocean chlorophyll a, Johnson et al. (2013)**: SeaWiFS
  chlorophyll recomputed with the Southern Ocean algorithm of Johnson et al.
  (2013, JGR Oceans, doi:10.1002/jgrc.20270), which corrects the
  underestimation of the global algorithms (OC4v6) at high chlorophyll in
  the Southern Ocean; mean of 157 monthly maps (1997-2010, see
  ``attrs["time_coverage"]``) south of 30°S, mg m-3, at 1/12°
  (``Johnson2013_MEAN_Chl_mg_m3.npy`` with ``Johnson2013_lat.npy`` and
  ``Johnson2013_lon.npy``) and averaged to 1° (``..._MEAN_1x1_...``,
  stored as (longitude, latitude)).
* **Arctic chlorophyll a, OC-CCI** (Copernicus Marine
  OCEANCOLOUR_ARC_BGC_L4_MY_009_124): May-September mean over 2000-2019,
  bilinearly remapped to a global 0.25° grid (``cdo remapbil,global_0.25``),
  variable ``CHL`` in mg m-3.
* **Arctic NPP** on a 0.25° grid (721 latitudes from 90°S to 90°N, 1437
  longitudes from 179.25°W to 179.75°E; data north of 50°N), mean over
  2003-2018, mg C m-2 d-1:
  ``NPP_ARRIGO_2003_2018_reg.npy``, the Arctic algorithm of Lewis et al.
  (2020a, JGR Oceans, doi:10.1029/2019JC015706; 2020b, Science,
  doi:10.1126/science.aay8380) with regional chlorophyll algorithms, and
  ``NPP_CMEMS_2003_2018_reg.npy``, the Copernicus Marine global OC-CCI
  product (OCEANCOLOUR_GLO_BGC_L4_MY_009_104). Plain NumPy arrays without
  coordinates: the reader builds the axes of :data:`ARCTIC_NPP_GRID`
  (``lon, lat = np.meshgrid(np.arange(-179.25, 180, 0.25),
  np.arange(-90, 90.25, 0.25))``, as used to make the files).

Model side: :func:`model_npp` (vertically integrated NPP from ``INTPP``,
``TPP`` or the production of each phytoplankton group, in mg C m-2 d-1)
and :func:`model_surface_chl` (``CHL``, or the sum of ``NCHL``, ``DCHL``,
``PCHL``).
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["open_npp_satellite", "open_chl_johnson2013", "open_chl_occci_arctic", "open_npp_arctic",
           "model_npp", "model_surface_chl", "npp_total", "NPP_UNITS", "NPP_SATELLITE_PERIOD", "ARCTIC_NPP_GRID", "find_model_npp"]

#: Units of every NPP field of this module.
NPP_UNITS = "mg C m-2 d-1"
#: Years averaged in the CbPM and VGPM climatologies (MODIS).
NPP_SATELLITE_PERIOD = "2002–2024 (MODIS)"
#: Conversion factor from mol C to mg C.
MG_PER_MOL_C = 12011.0
#: Grid of the Arctic NPP NumPy arrays (not stored in the files): rows =
#: latitudes -90..90 every 0.25° (721, south to north), columns = longitudes
#: -179.25..179.75 every 0.25° (1437), i.e. ``np.meshgrid(np.arange(-179.25,
#: 180, 0.25), np.arange(-90, 90.25, 0.25))``; daily rates in mg C m-2 d-1.
ARCTIC_NPP_GRID = {"lat0": -90.0, "dlat": 0.25, "lon0": -179.25, "dlon": 0.25, "units": NPP_UNITS}

_NPP_INFO = {
    "cbpm": ("CBPM_CLIM.mat", "npp_cbpm_clim", "Carbon-based Production Model (CbPM; Westberry et al. 2008)"),
    "vgpm": ("VGPM_CLIM.mat", "npp_vgpm_clim", "Vertically Generalized Production Model (VGPM; Behrenfeld and "
             "Falkowski 1997)"),
}
_ARCTIC_INFO = {
    "lewis": ("NPP_ARRIGO_2003_2018_reg.npy", "npp_arctic_lewis2020",
              "Arctic NPP, Lewis et al. (2020) algorithm (Arrigo group)"),
    "cmems": ("NPP_CMEMS_2003_2018_reg.npy", "npp_arctic_cmems",
              "Arctic NPP, Copernicus Marine OC-CCI global product (OCEANCOLOUR_GLO_BGC_L4_MY_009_104)"),
}


def _resolve(path, filename, name):
    """``path`` may be None (downloaded file), the file, or its folder."""
    from .paths import obs_path
    if path is None:
        path = obs_path(name)
    path = os.fspath(path)
    if os.path.isdir(path):
        path = os.path.join(path, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run pp.download_observations(**pp.download_settings()) (files "
                                "of the pypisces data repository, see pp.datarepo)")
    return path


def _regular(values, lat, lon, name, attrs, dims=("lat", "lon")):
    da = xr.DataArray(np.asarray(values, dtype="f4"), dims=dims, name=name,
                      coords={"lat": ("lat", np.asarray(lat, float), {"units": "degrees_north"}),
                              "lon": ("lon", np.asarray(lon, float), {"units": "degrees_east"})})
    da = da.where(np.isfinite(da) & (da >= 0))
    da = da.assign_coords(lon=(da["lon"] + 180) % 360 - 180).sortby("lon").sortby("lat")
    return da.assign_attrs(attrs)


# ------------------------------------------------------------- global NPP
def open_npp_satellite(algorithm="cbpm", path=None, period=NPP_SATELLITE_PERIOD):
    """Monthly NPP climatology of the CbPM (``algorithm="cbpm"``) or VGPM
    (``"vgpm"``) satellite model, MODIS 2002-2024: DataArray ``npp``
    (month, lat, lon) in mg C m-2 d-1 on the 1° grid (lat -89.5..89.5, lon
    -179.5..179.5). ``period``: the years averaged (not stored in the file;
    default :data:`NPP_SATELLITE_PERIOD`), kept as ``attrs["time_coverage"]``."""
    from .mld import read_mat
    algorithm = algorithm.lower()
    filename, name, desc = _NPP_INFO[algorithm]
    path = _resolve(path, filename, name)
    mat = read_mat(path, names=["NPP_CLIM"])
    key = next((k for k in mat if k.split(".")[-1].lower() == "npp_clim"), None)
    if key is None:
        key = max(mat, key=lambda k: np.size(mat[k]))
    a = np.asarray(mat[key], dtype="f4")
    if a.ndim != 3:
        raise ValueError(f"{path}: expected a (lat, lon, month) array, got shape {a.shape}")
    if a.shape[0] != 180 and a.shape[1] == 180:               # (lon, lat, month) written the other way round
        a = a.transpose(1, 0, 2)
    ny, nx, nm = a.shape
    lat = -90 + 180 / ny * (np.arange(ny) + 0.5)
    lon = -180 + 360 / nx * (np.arange(nx) + 0.5)
    attrs = {"long_name": f"net primary production, {desc}", "units": NPP_UNITS, "algorithm": algorithm.upper(),
             "source_file": path, "source_variable": key,
             "citation": "Oregon State University Ocean Productivity (https://orca.science.oregonstate.edu); "
                         + ("Westberry, T., Behrenfeld, M. J., Siegel, D. A. and Boss, E. (2008), Global "
                            "Biogeochemical Cycles 22, GB2024" if algorithm == "cbpm" else
                            "Behrenfeld, M. J. and Falkowski, P. G. (1997), Limnology and Oceanography 42, 1-20")}
    if period:
        attrs["time_coverage"] = str(period)
        attrs["sensor"] = "MODIS"
    da = xr.DataArray(a.transpose(2, 0, 1), dims=("month", "lat", "lon"), name="npp",
                      coords={"month": np.arange(1, nm + 1), "lat": ("lat", lat, {"units": "degrees_north"}),
                              "lon": ("lon", lon, {"units": "degrees_east"})})
    return da.where(np.isfinite(da) & (da >= 0)).assign_attrs(attrs)


# -------------------------------------------------- Southern Ocean chlorophyll
def _johnson_times(path):
    """Months of the Johnson et al. (2013) mean, read from the pickled
    ``cftime`` objects of ``Johnson2013_timestamps.npy`` *without*
    unpickling (each date is stored as the 10 bytes of a Python datetime
    after the opcode ``C\\n``)."""
    try:
        raw = open(path, "rb").read()
    except OSError:
        return None
    out = []
    for m in re.finditer(rb"C\n(.{10})", raw, re.S):
        b = m.group(1)
        y, mo, d = b[0] * 256 + b[1], b[2], b[3]
        if 1 <= mo <= 12 and 1 <= d <= 31 and 1900 < y < 2100:
            out.append(pd.Timestamp(year=y, month=mo, day=d))
    return pd.DatetimeIndex(sorted(out)) if out else None


def open_chl_johnson2013(path=None, resolution="1x1"):
    """Southern Ocean surface chlorophyll a (mg m-3) of Johnson et al.
    (2013), mean of the monthly SeaWiFS maps: DataArray ``chl`` (lat, lon),
    south of 30°S. ``resolution``: ``"1x1"`` (1°) or ``"high"`` (1/12°,
    720 x 4320). ``path``: the folder of the files or one of them (default:
    the downloaded files). The months averaged are in
    ``attrs["time_coverage"]``."""
    from .paths import obs_path
    if path is None:
        path = os.path.dirname(obs_path("chl_johnson2013_1x1"))
    path = os.fspath(path)
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    f = lambda n: os.path.join(folder, n)                                   # noqa: E731
    if resolution in ("1x1", "1", 1):
        fn = f("Johnson2013_MEAN_1x1_Chl_mg_m3.npy")
        if not os.path.exists(fn):
            raise FileNotFoundError(f"{fn} not found: run pp.download_observations(**pp.download_settings())")
        a = np.load(fn, allow_pickle=False)
        if a.shape[0] == 360:                    # stored as (lon, lat)
            a = a.T
        ny, nx = a.shape
        lat = -90 + np.arange(ny) + 0.5
        lon = -180 + 360 / nx * (np.arange(nx) + 0.5)
    else:
        fn = f("Johnson2013_MEAN_Chl_mg_m3.npy")
        for g in (fn, f("Johnson2013_lat.npy"), f("Johnson2013_lon.npy")):
            if not os.path.exists(g):
                raise FileNotFoundError(f"{g} not found: run pp.download_observations(**pp.download_settings())")
        a = np.load(fn, allow_pickle=False)
        lat = np.load(f("Johnson2013_lat.npy"), allow_pickle=False)
        lon = np.load(f("Johnson2013_lon.npy"), allow_pickle=False)
        if a.shape == (lon.size, lat.size):
            a = a.T
    times = _johnson_times(f("Johnson2013_timestamps.npy"))
    attrs = {"long_name": "surface chlorophyll a, Southern Ocean algorithm of Johnson et al. (2013), mean",
             "units": "mg m-3", "source_file": fn,
             "citation": "Johnson, R., Strutton, P. G., Wright, S. W., McMinn, A. and Meiners, K. M. (2013), Three "
                         "improved satellite chlorophyll algorithms for the Southern Ocean, JGR Oceans 118, "
                         "doi:10.1002/jgrc.20270"}
    if times is not None:
        attrs["time_coverage"] = f"{times.min():%Y-%m} – {times.max():%Y-%m} ({times.size} months)"
        attrs["time_coverage_start"], attrs["time_coverage_end"] = f"{times.min():%Y-%m-%d}", f"{times.max():%Y-%m-%d}"
    return _regular(a, lat, lon, "chl", attrs)


# --------------------------------------------------------- Arctic fields
def open_chl_occci_arctic(path=None):
    """Arctic surface chlorophyll a (mg m-3) of OC-CCI (Copernicus Marine
    OCEANCOLOUR_ARC_BGC_L4_MY_009_124), mean of May to September over
    2000-2019, on the 0.25° grid of the file: DataArray ``chl`` (lat, lon)."""
    path = _resolve(path, "OCCCI_CLIMATOLOGY_2000_2019_May_Sept_Mean_CHL_025deg.nc", "chl_occci_arctic")
    ds = xr.open_dataset(path)
    name = "CHL" if "CHL" in ds else next(v for v in ds.data_vars if ds[v].ndim >= 2)
    da = ds[name].squeeze(drop=True)
    ren = {d: s for d in da.dims for s, c in (("lat", ("lat", "latitude", "y")), ("lon", ("lon", "longitude", "x")))
           if d.lower() in c and d != s}
    da = da.rename(ren)
    da = da.where(np.isfinite(da) & (da >= 0))
    da = da.assign_coords(lon=(da["lon"].astype(float) + 180) % 360 - 180).sortby("lon").sortby("lat")
    rows = da.notnull().any("lon")
    if rows.any():
        da = da.sel(lat=slice(float(da.lat[rows.values].min()), None))
    return da.rename("chl").assign_attrs(
        long_name="surface chlorophyll a, OC-CCI Arctic, May-September mean", units="mg m-3", source_file=path,
        source_variable=name, time_coverage="2000–2019, May–September", months="5,6,7,8,9",
        citation="Copernicus Marine product OCEANCOLOUR_ARC_BGC_L4_MY_009_124 (OC-CCI)")


def open_npp_arctic(product="lewis", path=None, lon=None, lat=None, units=None, lat_min=45.0):
    """Arctic NPP, mean 2003-2018, on its 0.25° grid: DataArray ``npp``
    (lat, lon) north of ``lat_min``. ``product``: ``"lewis"`` (Lewis et al.
    2020 algorithm, ``NPP_ARRIGO_2003_2018_reg.npy``) or ``"cmems"``
    (Copernicus Marine OC-CCI, ``NPP_CMEMS_2003_2018_reg.npy``).

    The files are bare arrays: the axes are those of
    :data:`ARCTIC_NPP_GRID` (rows from 90°S to 90°N, columns from 179.25°W
    to 179.75°E, every 0.25°), the units mg C m-2 d-1. ``lon``, ``lat``
    (1-D arrays) and ``units`` override them."""
    product = product.lower()
    filename, name, desc = _ARCTIC_INFO[product]
    path = _resolve(path, filename, name)
    a = np.load(path, allow_pickle=False)
    ny, nx = a.shape
    g = ARCTIC_NPP_GRID
    lat = g["lat0"] + g["dlat"] * np.arange(ny) if lat is None else np.asarray(lat, float)
    lon = g["lon0"] + g["dlon"] * np.arange(nx) if lon is None else np.asarray(lon, float)
    if lat.size != ny or lon.size != nx:
        raise ValueError(f"{path}: array {a.shape} does not match lat ({lat.size}) and lon ({lon.size})")
    attrs = {"long_name": f"net primary production, {desc}, mean", "units": units or g["units"],
             "time_coverage": "2003–2018", "source_file": path,
             "grid_note": "axes not stored in the file: lon -179.25..179.75, lat -90..90, every 0.25 deg "
                          "(pp.satellite.ARCTIC_NPP_GRID)",
             "citation": ("Lewis, K. M., van Dijken, G. L. and Arrigo, K. R. (2020), Science 369, 198-202, "
                          "doi:10.1126/science.aay8380; Lewis, K. M., Mitchell, B. G., van Dijken, G. L. and Arrigo, "
                          "K. R. (2020), JGR Oceans 125, doi:10.1029/2019JC015706") if product == "lewis" else
                         "Copernicus Marine product OCEANCOLOUR_GLO_BGC_L4_MY_009_104 (OC-CCI)"}
    da = _regular(a, lat, lon, "npp", attrs)
    return da.sel(lat=slice(lat_min, None)) if lat_min is not None else da


# ------------------------------------------------------------------ model
_NPP_NAMES = ("INTPP", "intpp", "TPP", "tpp", "PP", "PPPHY")
_NPP_GROUPS = ("PPPHYN", "PPPHYD", "PPPHYP", "PPNEWN", "PPNEWD")


def find_model_npp(ds):
    """Name(s) of the model production variables: ``INTPP`` (integrated),
    else ``TPP`` (3-D), else the per-group production (``PPPHYN``,
    ``PPPHYD``, ``PPPHYP``). Returns a list (empty if none)."""
    for n in _NPP_NAMES:
        if n in ds:
            return [n]
    return [n for n in ("PPPHYN", "PPPHYD", "PPPHYP") if n in ds]


def _production_factor(units, per_volume=False):
    """Factor converting production ``units`` to mg C m-2 d-1 (for a
    per-volume field, to mg C m-3 d-1, then integrated by the caller)."""
    u = str(units or "").lower().replace(" ", "").replace("µ", "u").replace("**", "").replace("^", "")
    u = u.replace("carbon", "").replace("molc", "mol").replace("mgc", "mg").replace("gc", "g")
    if u.startswith("mmol"):
        amount = 12.011
    elif u.startswith(("umol", "micromol")):
        amount = 0.012011
    elif u.startswith("mol"):
        amount = MG_PER_MOL_C
    elif u.startswith("mg"):
        amount = 1.0
    elif u.startswith("g"):
        amount = 1e3
    else:
        warnings.warn(f"unknown production units {units!r}: assumed mol C m-2 s-1 (m-3 s-1 if 3-D)", stacklevel=3)
        return MG_PER_MOL_C * 86400.0
    if re.search(r"(/|\.)?(s|sec|second)(-1)?$", u) or "/s" in u or "s-1" in u:
        per = 86400.0
    elif re.search(r"(d|day)(-1)?$", u) or "/d" in u or "d-1" in u:
        per = 1.0
    elif re.search(r"(y|yr|year)(-1)?$", u) or "yr" in u or "y-1" in u:
        per = 1 / 365.25
    else:
        per = 86400.0
    if per_volume and ("/l" in u or "l-1" in u):
        amount *= 1e3                                           # per litre -> per m3
    return amount * per


def model_npp(ds, grid=None, var=None, max_depth=None):
    """Vertically integrated net primary production of the model, in
    mg C m-2 d-1 (the units of the satellite products).

    Uses ``INTPP`` if present; otherwise integrates ``TPP`` (or the sum of
    ``PPPHYN``, ``PPPHYD``, ``PPPHYP``) over depth with the cell thickness
    of ``grid`` (needed then), down to ``max_depth`` (m, default all).
    Units are read from the attributes (mol C m-2 s-1 by default, the PISCES
    convention for INTPP; mol C m-3 s-1 for 3-D production)."""
    names = [var] if isinstance(var, str) else list(var) if var else find_model_npp(ds)
    if not names:
        raise KeyError("no primary production in the dataset (INTPP, TPP or PPPHYN/PPPHYD): add them to the "
                       "diad_T outputs (field_def / file_def of XIOS)")
    da = ds[names[0]]
    for n in names[1:]:
        da = da + ds[n]
    da = da.assign_attrs(ds[names[0]].attrs)
    if "depth" in da.dims:
        if grid is None:
            raise ValueError(f"{names} is 3-D: give grid= to integrate it over depth")
        sub = da if max_depth is None else da.where(da["depth"] <= max_depth)
        e3 = grid.e3t if "depth" in grid.e3t.dims else grid.e3t
        integ = (sub.fillna(0) * e3).sum("depth")
        integ = integ.where(grid.mask2d) if hasattr(grid, "mask2d") else integ
        out = integ * _production_factor(da.attrs.get("units"), per_volume=True)
    else:
        out = da * _production_factor(da.attrs.get("units"))
    return out.rename("npp").assign_attrs(long_name="net primary production, vertically integrated",
                                          units=NPP_UNITS, model_variables=",".join(names))


def model_surface_chl(ds):
    """Surface total chlorophyll of the model (mg m-3): ``CHL``, or the sum
    of ``NCHL``, ``DCHL`` (and ``PCHL``), at the first level."""
    names = ["CHL"] if "CHL" in ds else [v for v in ("NCHL", "DCHL", "PCHL") if v in ds]
    if not names:
        raise KeyError("no chlorophyll in the dataset (CHL, or NCHL + DCHL)")
    da = ds[names[0]]
    for n in names[1:]:
        da = da + ds[n]
    if "depth" in da.dims:
        da = da.isel(depth=0, drop=True)
    u = str(ds[names[0]].attrs.get("units", "mg/m3")).replace(" ", "").lower()
    if u in ("kg/m3", "kgm-3", "kg.m-3"):
        da = da * 1e6
    elif u in ("g/l", "gl-1"):
        da = da * 1e6
    elif u in ("mg/l", "mgl-1"):
        da = da * 1e3
    return da.rename("chl").assign_attrs(long_name="surface total chlorophyll", units="mg m-3",
                                         model_variables=",".join(names))


def npp_total(npp, area=None, per="year"):
    """Area integral of an NPP field (mg C m-2 d-1) in Pg C per year
    (``per="year"``) or Tg C per year (``per="year_tg"``). ``area``: cell
    areas (m2) for a model field; regular lon/lat grids are weighted by
    their cell areas. NaN cells are left out."""
    if area is None:
        from .diagnostics import regular_area
        area = regular_area(npp)
    tot = (npp.fillna(0) * area).sum([d for d in npp.dims if d in area.dims]) * 365.25   # mg C / yr
    return tot / (1e18 if per == "year" else 1e15)
