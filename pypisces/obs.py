"""Observational gridded atlases (World Ocean Atlas...) and model-obs statistics."""
from __future__ import annotations

import glob as _glob

import numpy as np
import xarray as xr

#: WOA variable prefixes for the main PISCES tracers.
WOA_VARIABLES = {"t": "temperature", "s": "salinity", "o": "oxygen", "n": "nitrate",
                 "p": "phosphate", "i": "silicate", "A": "AOU", "O": "oxygen_saturation"}

#: Conversion of PISCES tracers stored in mol/L to WOA units (umol/kg),
#: using a constant density of 1025 kg/m3.  NB: in some PISCES versions /
#: output settings NO3 and PO4 are written in carbon units (mol C/L): divide
#: by the Redfield ratio (C:N = 122/16, C:P = 122) first - check field_def.
MOL_PER_L_TO_UMOL_PER_KG = 1e6 / 1.025
PISCES_TO_WOA = {"NO3": ("n", MOL_PER_L_TO_UMOL_PER_KG), "PO4": ("p", MOL_PER_L_TO_UMOL_PER_KG),
                 "Si": ("i", MOL_PER_L_TO_UMOL_PER_KG), "O2": ("o", MOL_PER_L_TO_UMOL_PER_KG),
                 # GLODAP carbonate system (µmol/kg; alkalinity in µeq/kg)
                 "DIC": ("tco2", MOL_PER_L_TO_UMOL_PER_KG), "Alkalini": ("talk", MOL_PER_L_TO_UMOL_PER_KG)}


def open_woa(paths, var="n", field="an", month=None):
    """Open World Ocean Atlas files (annual, seasonal or monthly).

    Parameters
    ----------
    paths : str or list
        File(s) or glob pattern, e.g. ``"woa23_all_n00_01.nc"`` or the 12
        monthly files ``"woa23_all_n[01][0-9]_01.nc"``, or a catalogue name
        of a downloaded file (``"woa23_n00_01"``, see :func:`pypisces.obs_path`).
    var : str
        WOA prefix ("t", "s", "o", "n", "p", "i") or full variable name.
    field : str
        Statistical field: "an" (objectively analysed), "mn" (mean)...

    Returns
    -------
    DataArray with dims ``([time,] depth, lat, lon)``.
    """
    import os
    from .paths import resolve_obs
    paths = resolve_obs(paths)      # catalogue name ("woa23_n00_01") -> <data>/obs/woa23/...
    files = sorted(_glob.glob(paths)) if isinstance(paths, str) else list(paths)
    files = files or [paths]
    # WOA uses "months since 1955-01-01", which is not CF-decodable
    dss = [xr.open_dataset(f, decode_times=False) for f in files]
    ds = xr.concat(dss, dim="time") if len(dss) > 1 else dss[0]
    name = var if var in ds.data_vars else f"{var}_{field}"
    da = ds[name]
    if "time" in da.dims:
        da = da.squeeze("time", drop=True) if da.sizes["time"] == 1 else da.assign_coords(time=np.arange(1, da.sizes["time"] + 1)).rename(time="month")
    if month is not None and "month" in da.dims:
        da = da.sel(month=month)
    return da.drop_vars([c for c in da.coords if c not in da.dims], errors="ignore")


def to_obs_units(da, name=None, factor=None):
    """Convert a PISCES tracer to WOA units (see :data:`PISCES_TO_WOA`)."""
    if factor is None:
        factor = PISCES_TO_WOA[name or da.name][1]
    return (da * factor).assign_attrs(da.attrs, units="umol/kg")


def _cos_weights(da):
    return np.cos(np.deg2rad(da["lat"])).broadcast_like(da)


def compare(model, obs, dims=("lat", "lon"), region=None):
    """Area-weighted model-observation statistics on a common regular grid.

    Returns a Dataset with ``bias`` (model - obs), ``rmse``, ``corr``
    (Pearson), ``std_ratio`` (model std / obs std) and ``n`` (number of
    valid points), reduced over ``dims`` (so per depth level if a depth
    axis remains).
    """
    model, obs = xr.align(model, obs, join="inner")
    valid = model.notnull() & obs.notnull()
    if region is not None:
        valid = valid & region
    w = _cos_weights(obs).where(valid, 0.0)
    m, o = model.where(valid), obs.where(valid)
    sw = w.sum(dims)
    mm, om = (m.fillna(0) * w).sum(dims) / sw, (o.fillna(0) * w).sum(dims) / sw
    dm, do = (m - mm).fillna(0), (o - om).fillna(0)
    vm, vo = (dm**2 * w).sum(dims) / sw, (do**2 * w).sum(dims) / sw
    cov = (dm * do * w).sum(dims) / sw
    return xr.Dataset({
        "bias": mm - om,
        "rmse": np.sqrt((((m - o).fillna(0)) ** 2 * w).sum(dims) / sw),
        "corr": cov / np.sqrt(vm * vo),
        "std_ratio": np.sqrt(vm / vo),
        "n": valid.sum(dims),
    })
