"""PHC3.0 global ocean hydrography with a high-quality Arctic Ocean
(Steele, Morley and Ermold 2001, updated): temperature and salinity, 1° x 1°,
33 WOA depth levels, annual mean and two seasons (winter = March-May,
summer = July-September).

Files (Polar Science Center, University of Washington), both downloaded by
:func:`pypisces.download_observations` (``phc=True``)::

    phc3.0_annual.nc     annual mean
    phc3.0_seasonal.nc   winter (MAM) and summer (JAS)

The variable names and the kind of temperature are not documented on the
download page: :func:`open_phc` finds temperature and salinity by name,
``standard_name`` or ``long_name``, masks fill values (e.g. -99) and prints
what it used. PHC is used as potential temperature (model initialisation); it
is labelled so unless the file says "in situ".
"""
import os
import re

import numpy as np
import xarray as xr

__all__ = ["open_phc", "phc_sources", "PHC_URLS", "PHC_CITATION", "PHC_SEASONS"]

PHC_URLS = {"annual": "https://psc.apl.washington.edu/nonwp_projects/PHC/Data3/phc3.0_annual.nc",
            "seasonal": "https://psc.apl.washington.edu/nonwp_projects/PHC/Data3/phc3.0_seasonal.nc"}
PHC_CITATION = ("PHC 3.0, updated from: Steele, M., R. Morley and W. Ermold (2001), PHC: A global ocean "
                "hydrography with a high quality Arctic Ocean, J. Climate, 14, 2079-2087.")
PHC_SEASONS = ["winter (MAM)", "summer (JAS)"]
#: months of each PHC season, to build the matching model means
PHC_SEASON_MONTHS = {"winter (MAM)": (3, 4, 5), "summer (JAS)": (7, 8, 9)}

_TEMP = re.compile(r"^(temp|t|pt|ptemp|pottemp|pottmp|theta|temperature|potential_temperature|t_an|ptmp)$", re.I)
_SALT = re.compile(r"^(salt|s|sal|salinity|so|s_an|psal)$", re.I)


def phc_sources(periods=("annual", "seasonal")):
    """:class:`~pypisces.observations.ObsSource` entries of the PHC3.0 files."""
    from .observations import ObsSource
    return [ObsSource(name=f"phc3_{p}", url=PHC_URLS[p], filename=os.path.join("phc", f"phc3.0_{p}.nc"),
                      group="PHC3.0", description=f"PHC3.0 temperature and salinity, {p}, 1 deg, 33 levels",
                      citation=PHC_CITATION) for p in periods]


def _pick(ds, names_re, words):
    """A data variable matching the name pattern, else one whose standard_name
    or long_name contains one of ``words``."""
    cands = [v for v in ds.data_vars if ds[v].ndim >= 2]
    for v in cands:
        if names_re.match(v):
            return v
    for v in cands:
        txt = f"{ds[v].attrs.get('standard_name', '')} {ds[v].attrs.get('long_name', '')}".lower()
        if any(w in txt for w in words):
            return v
    return None


def _coord(ds, names, kind):
    for n in list(ds.coords) + list(ds.dims) + list(ds.data_vars):
        if n.lower() in names:
            return n
    for n in list(ds.coords) + list(ds.data_vars):
        u = str(ds[n].attrs.get("units", "")).lower()
        if kind == "lon" and u.startswith("degree") and u.endswith("e"):
            return n
        if kind == "lat" and u.startswith("degree") and u.endswith("n"):
            return n
    return None


def open_phc(period="annual", path=None, temp=None, salt=None, verbose=True):
    """PHC3.0 temperature and salinity as a Dataset ``temp`` (°C), ``salt``
    on ``(depth, lat, lon)``, plus ``season`` ("winter (MAM)", "summer
    (JAS)") for ``period="seasonal"``. Longitudes in [-180, 180), depths
    positive down, fill values (<= -90 or >= 1e10) masked.

    ``temp``, ``salt``: variable names, if the automatic detection is wrong.
    ``temp.attrs["temp_kind"]`` is "potential" unless the file says "in
    situ"; ``standard_name`` is set accordingly, so :func:`pypisces.to_teos10`
    converts it correctly."""
    from .paths import obs_path
    path = obs_path(f"phc3_{period}") if path is None else os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run pp.download_observations(phc=True) first")
    ds = xr.open_dataset(path, decode_times=False)
    tname = temp or _pick(ds, _TEMP, ("temperature",))
    sname = salt or _pick(ds, _SALT, ("salinity",))
    if tname is None or sname is None:
        raise ValueError(f"temperature/salinity not found in {path}; variables: {list(ds.data_vars)} "
                         "(pass temp=..., salt=...)")
    lon = _coord(ds, ("lon", "longitude", "x", "xt", "nav_lon"), "lon")
    lat = _coord(ds, ("lat", "latitude", "y", "yt", "nav_lat"), "lat")
    dep = _coord(ds, ("depth", "z", "lev", "level", "zlev", "deptht", "depth_t"), "depth")
    out = xr.Dataset({"temp": ds[tname], "salt": ds[sname]})
    ren = {}
    for name, std in ((lon, "lon"), (lat, "lat"), (dep, "depth")):
        if name is not None and name != std:
            if name in out.dims:
                ren[name] = std
            elif name in ds.variables and ds[name].ndim == 1 and ds[name].dims[0] in out.dims:
                out = out.assign_coords({ds[name].dims[0]: ds[name].values}).rename({ds[name].dims[0]: std})
    out = out.rename(ren)
    for std, name in (("lon", lon), ("lat", lat), ("depth", dep)):
        if std in out.dims and std not in out.coords and name in ds.variables:
            out = out.assign_coords({std: ds[name].values})
    extra = [d for d in out["temp"].dims if d not in ("depth", "lat", "lon")]
    if period == "seasonal" and extra:
        d = extra[0]
        n = out.sizes[d]
        labels = PHC_SEASONS if n == 2 else [f"season {k + 1}" for k in range(n)]
        out = out.rename({d: "season"}).assign_coords(season=labels)
    elif extra:
        out = out.isel({d: 0 for d in extra}, drop=True)
    for v in ("temp", "salt"):
        a = out[v]
        out[v] = a.where((a > -90) & (a < 1e10))
    if "depth" in out.coords:
        out = out.assign_coords(depth=np.abs(out["depth"].values.astype(float)))
    if "lon" in out.coords:
        out = out.assign_coords(lon=(out["lon"].values.astype(float) + 180) % 360 - 180).sortby("lon")
    if "lat" in out.coords:
        out = out.sortby("lat")
    ln = str(ds[tname].attrs.get("long_name", "")).lower() + " " + str(ds[tname].attrs.get("standard_name", "")).lower()
    insitu = "in situ" in ln or "in-situ" in ln or "insitu" in ln
    kind = "insitu" if insitu else "potential"
    out["temp"].attrs.update(long_name="PHC3.0 temperature", units="degC", temp_kind=kind,
                             standard_name="sea_water_temperature" if insitu else "sea_water_potential_temperature")
    out["salt"].attrs.update(long_name="PHC3.0 salinity", units="1",
                             standard_name="sea_water_practical_salinity")
    out.attrs.update(title=f"PHC3.0 {period}", citation=PHC_CITATION, source_file=path,
                     source_variables=f"{tname}, {sname}")
    if verbose:
        print(f"PHC3.0 {period}: temperature {tname!r} ({kind}"
              f"{'' if insitu or 'potential' in ln else ', assumed'}), salinity {sname!r}, "
              f"{out.sizes.get('depth', '?')} levels" + (f", seasons {[str(v) for v in out.season.values]}" if "season" in out.dims else ""))
    return out
