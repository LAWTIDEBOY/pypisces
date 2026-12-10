"""Monthly dissolved iron climatology from a random forest model (Huang,
Tagliabue and Cassar 2022, Frontiers in Marine Science 9:837183,
doi:10.3389/fmars.2022.837183), version 2 (Zenodo record 6994318).

File ``Monthly_dFe_V2.nc``: variable ``dFe_RF`` in nmol/L on
``Longitude`` (357), ``Latitude`` (147), ``Depth`` (31, m) and ``Month`` (13:
January to December, then the annual mean). The units attributes of the
longitude and latitude are swapped in the file: :func:`open_dfe` goes by the
dimension names.
"""
import os

import numpy as np
import xarray as xr

__all__ = ["open_dfe", "dfe_sources", "DFE_URL", "DFE_CITATION"]

DFE_URL = "https://zenodo.org/records/6994318/files/Monthly_dFe_V2.nc?download=1"
DFE_CITATION = ("Huang, Y., Tagliabue, A. and Cassar, N. (2022), Data-driven modeling of dissolved iron in the "
                "global ocean, Frontiers in Marine Science 9:837183, doi:10.3389/fmars.2022.837183; data: "
                "Zenodo record 6994318 (version 2).")


def dfe_sources():
    """:class:`~pypisces.observations.ObsSource` entry of the dFe climatology."""
    from .observations import ObsSource
    return [ObsSource(name="dfe_huang2022", url=DFE_URL, filename=os.path.join("dfe", "Monthly_dFe_V2.nc"),
                      group="dFe", description="Huang et al. (2022) monthly dissolved iron climatology (random "
                      "forest, V2), nmol/L", citation=DFE_CITATION)]


def _dim(da, *names):
    low = {d.lower(): d for d in da.dims}
    for n in names:
        if n in low:
            return low[n]
    return None


def open_dfe(path=None, annual=False, variable=None):
    """Dissolved iron (nmol/L) as a DataArray ``dFe`` on ``(month, depth,
    lat, lon)`` (months 1-12), or ``(depth, lat, lon)`` for the annual mean
    stored as the 13th month (``annual=True``). Longitudes in [-180, 180).
    Compare with a model with :func:`pypisces.to_model_units` (nmol/L is per
    volume: no density needed)."""
    from .paths import obs_path
    path = obs_path("dfe_huang2022") if path is None else os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run pp.download_observations(dfe=True) first")
    ds = xr.open_dataset(path, decode_times=False)
    name = variable or ("dFe_RF" if "dFe_RF" in ds else next(v for v in ds.data_vars if ds[v].ndim == 4))
    da = ds[name]
    ren = {}
    for std, cands in (("lon", ("longitude", "lon")), ("lat", ("latitude", "lat")),
                       ("depth", ("depth", "z")), ("month", ("month", "time"))):
        d = _dim(da, *cands)
        if d is not None and d != std:
            ren[d] = std
    da = da.rename(ren)
    for c in ("lon", "lat", "depth"):
        if c not in da.coords:
            src = next((k for k, v in ren.items() if v == c), c)
            if src in ds.variables:
                da = da.assign_coords({c: ds[src].values})
    nm = da.sizes.get("month", 0)
    if annual:
        da = da.isel(month=nm - 1, drop=True) if nm == 13 else da.mean("month")
    elif nm:
        da = da.isel(month=slice(0, 12)).assign_coords(month=np.arange(1, min(nm, 12) + 1))
    da = da.assign_coords(lon=(da["lon"].values.astype(float) + 180) % 360 - 180).sortby("lon").sortby("lat")
    da = da.assign_coords(depth=np.abs(da["depth"].values.astype(float)))
    da = da.transpose(*[d for d in ("month", "depth", "lat", "lon") if d in da.dims])
    da = da.where(np.isfinite(da) & (da >= 0)).rename("dFe")
    da.attrs = {"long_name": "dissolved iron (random forest, Huang et al. 2022)", "units": "nmol/L",
                "citation": DFE_CITATION, "source_file": path, "source_variable": name}
    return da
